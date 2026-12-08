@file:OptIn(ExperimentalWasmDsl::class)

import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)
    alias(libs.plugins.binary.compatibility.validator)
    id("sk.ainet.dokka")
}

// Quantized vector index (#1658): a Kotlin port of the Rust `turbovec` TurboQuant index.
// Depends on skainet-lang-core only (tensor types for the public API); nothing in the engine
// depends on this module. Same target set as skainet-model-identity.
kotlin {
    explicitApi()

    jvm()

    android {
        namespace = "sk.ainet.index.turbovec"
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
    androidNativeArm64()
    androidNativeArm32()

    // Browser tests run under Karma; karma.config.d/ raises Mocha's 2 s limit per test, which the
    // codebook tests exceed on Wasm.
    js {
        browser()
    }

    wasmJs {
        browser()
    }

    wasmWasi {
        nodejs()
    }

    applyDefaultHierarchyTemplate()

    sourceSets {
        val commonMain by getting {
            dependencies {
                api(project(":skainet-lang:skainet-lang-core"))
            }
        }
        val commonTest by getting {
            dependencies {
                implementation(libs.kotlin.test)
            }
        }
    }
}

// The JVM scan kernel uses the Vector API, an incubator module: without this flag the tests
// would run the scalar fallback only.
tasks.withType<Test>().configureEach {
    jvmArgs("--add-modules", "jdk.incubator.vector")
}
