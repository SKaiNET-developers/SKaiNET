import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)
    id("sk.ainet.dokka")
}

kotlin {
    targets.configureEach {
        compilations.configureEach {
            compileTaskProvider.get().compilerOptions {
                freeCompilerArgs.add("-Xexpect-actual-classes")
            }
        }
    }

    jvm()
    android {
        namespace = "sk.ainet.io.irpa"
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

    // `js()` is intentionally omitted: this module depends on
    // :skainet-compile-hlo, which does not publish a JS target. Wasm
    // targets are still compatible — they use `wasm` rather than `js`
    // platform attributes. See issue #527.
    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        browser()
    }

    @OptIn(ExperimentalWasmDsl::class)
    wasmWasi {
        nodejs()
    }

    sourceSets {
        val commonMain by getting {
            dependencies {
                implementation(libs.kotlinx.io.core)
                implementation(project(":skainet-lang:skainet-lang-core"))
                implementation(project(":skainet-compile:skainet-compile-hlo"))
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
            }
        }
    }
}

// The WASI launcher that the Kotlin plugin generates for tests preopens no directory, so a test
// cannot open a file. FileRangeTransferTest reads a temporary file through the wasmWasi actual of
// writeFileRangeBytes; give the launcher the host's temporary directory as "/tmp", which is where
// kotlinx-io puts SystemTemporaryDirectory on WASI.
val wasiTestLauncher = layout.buildDirectory.file(
    "compileSync/wasmWasi/test/testDevelopmentExecutable/kotlin/${rootProject.name}-${project.path.removePrefix(":").replace(':', '-')}-test.mjs"
)
tasks.matching { it.name == "wasmWasiNodeTest" }.configureEach {
    val launcher = wasiTestLauncher
    doFirst {
        val file = launcher.get().asFile
        val text = file.readText()
        val plain = "new WASI({ version: 'preview1', args: argv, env, })"
        check(plain in text || "preopens" in text) { "unexpected WASI launcher, cannot preopen /tmp: $file" }
        if (plain in text) {
            file.writeText(
                text.replace(
                    plain,
                    "new WASI({ version: 'preview1', args: argv, env, preopens: { '/tmp': (await import('node:os')).tmpdir() } })"
                )
            )
        }
    }
}
