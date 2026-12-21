import java.net.URI
import java.security.MessageDigest
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)
    id("sk.ainet.dokka")
}

kotlin {
    explicitApi()
    targets.configureEach {
        compilations.configureEach {
            compileTaskProvider.get().compilerOptions {
                freeCompilerArgs.add("-Xexpect-actual-classes")
            }
        }
    }

    jvm()
    android {
        namespace = "sk.ainet.io.onnx"
        compileSdk = libs.versions.android.compileSdk.get().toInt()
        minSdk = libs.versions.android.minSdk.get().toInt()
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_1_8)
        }
    }

    iosArm64()
    iosSimulatorArm64()
    macosArm64()
    linuxX64()
    linuxArm64()

    js {
        browser()
        compilerOptions {
            target.set("es2015")
            freeCompilerArgs.add("-Xes-long-as-bigint")
        }
    }

    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        browser()
    }

    sourceSets {
        val commonMain by getting {
            dependencies {
                implementation(project(":skainet-lang:skainet-lang-core"))
                implementation(project(":skainet-compile:skainet-compile-dag"))
                implementation(project(":skainet-io:skainet-io-core"))
                implementation(libs.kotlinx.io.core)
                implementation(libs.pbandk.runtime)
            }
        }
        val commonTest by getting {
            dependencies {
                implementation(libs.kotlin.test)
            }
        }
        val jvmTest by getting {
            dependencies {
                implementation(libs.junit)
                implementation(libs.kotlinx.coroutines.test)
                // Real CPU ops for import-and-execute tests of the mapped ONNX operations.
                implementation(project(":skainet-backends:skainet-backend-cpu"))
            }
        }

        val jsMain by getting {
            dependencies {
                implementation(libs.kotlinx.coroutines)
            }
        }

        val wasmJsMain by getting {
            dependencies {
                implementation(libs.kotlinx.coroutines)
                implementation(libs.kotlinx.browser)
            }
        }
    }
}

// ============================================================================
// Silero VAD import-gate fixture (#1279): the pinned upstream model is downloaded on demand
// and never committed; SileroVadImportParityTest skips when it is absent.
//   ./gradlew :skainet-io:skainet-io-onnx:downloadSileroVadFixture
// ============================================================================
val downloadSileroVadFixture by tasks.registering {
    group = "verification"
    description = "Download the pinned silero_vad.onnx the import parity test runs against"
    val outDir = layout.buildDirectory.dir("test-fixtures")
    outputs.dir(outDir)
    doLast {
        val dir = outDir.get().asFile.apply { mkdirs() }
        val target = dir.resolve("silero_vad.onnx")
        val sha256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
        fun checksum(file: File): String =
            MessageDigest.getInstance("SHA-256").digest(file.readBytes())
                .joinToString("") { b -> "%02x".format(b) }
        if (target.exists() && checksum(target) == sha256) {
            logger.lifecycle("silero_vad.onnx already present and verified")
            return@doLast
        }
        // silero-vad v6.3 (MIT), pinned by commit.
        val url = "https://raw.githubusercontent.com/snakers4/silero-vad/" +
            "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx"
        logger.lifecycle("downloading $url")
        URI(url).toURL().openStream().use { input ->
            target.outputStream().use { output -> input.copyTo(output) }
        }
        val actual = checksum(target)
        check(actual == sha256) {
            target.delete()
            "silero_vad.onnx checksum mismatch: expected $sha256, got $actual"
        }
        logger.lifecycle("verified silero_vad.onnx ($sha256)")
    }
}

// OnnxOperatorsTest compares the reference page with the list of supported operators, so a
// change of the page must run the test again.
tasks.withType<Test>().configureEach {
    inputs.file(rootProject.file("docs/modules/ROOT/pages/reference/onnx-operators.adoc"))
        .withPropertyName("onnxOperatorsPage")
        .withPathSensitivity(PathSensitivity.RELATIVE)
}

// OnnxCoverageDumpTest writes the ONNX column and table of the ops coverage matrix here;
// declaring it as an output keeps up-to-date checks and the build cache from skipping the dump.
tasks.withType<Test>().matching { it.name == "jvmTest" }.configureEach {
    outputs.dir(layout.buildDirectory.dir("generated/coverage"))
}
