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
    android {
        namespace = "sk.ainet.backend.api"
        compileSdk = libs.versions.android.compileSdk.get().toInt()
        minSdk = libs.versions.android.minSdk.get().toInt()
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_11)
        }
    }

    iosArm64()
    iosSimulatorArm64()
    macosArm64()
    linuxX64()
    linuxArm64()

    // Android-native targets, for on-device consumers that link the engine directly
    // (SKaiNET-transformers builds gemma-iree for androidNativeArm32). Unlike
    // skainet-io-core this module has no posix-typed code, so arm32's Int-width
    // ssize_t/size_t needs no separate 64-bit source set here.
    // The default hierarchy template already places Android Native under nativeMain, not linuxMain.
    androidNativeArm64()
    androidNativeArm32()

    jvm()

    js {
        browser()
    }

    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        browser()
    }

    @OptIn(ExperimentalWasmDsl::class)
    wasmWasi {
        nodejs()
    }

    sourceSets {
        commonTest.dependencies {
            // the module declares its targets by hand (no sk.ainet.multiplatform convention plugin),
            // so kotlin-test is wired here
            implementation(libs.kotlin.test)
        }

        commonMain.dependencies {
            // Neutral backend API is an `api` re-export of the tensor op and
            // storage interfaces already defined in skainet-lang-core. Any
            // concrete backend (CPU, IREE, Metal, NPU, ...) should depend on
            // this module instead of pulling in skainet-backend-cpu just to
            // reach TensorOps / TensorDataFactory / TensorData.
            api(project(":skainet-lang:skainet-lang-core"))
        }
    }
}
