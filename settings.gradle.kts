pluginManagement {
    // In this block, not as a plain includeBuild: then the plugins stay private to this build. A build
    // that includes this repository (SKaiNET-transformers with -PuseLocalSkainet=true) would otherwise
    // get these copies in place of the published sk.ainet.multiplatform version it asked for.
    includeBuild("build-logic")
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}




rootProject.name = "SKaiNET"

// ====== LANG
include("skainet-lang:skainet-lang-core")
include("skainet-lang:skainet-lang-models")
include("skainet-lang:skainet-lang-ksp-annotations")
include("skainet-lang:skainet-lang-ksp-processor")
include("skainet-lang:skainet-lang-dag")


// ====== COMPILE
include("skainet-compile:skainet-compile-core")
include("skainet-compile:skainet-compile-dag")
include("skainet-compile:skainet-compile-opt")
include("skainet-compile:skainet-compile-json")
include("skainet-compile:skainet-compile-hlo")

// ====== BACKENDS
include("skainet-backends:skainet-backend-api")
include("skainet-backends:skainet-backend-cpu")
include("skainet-backends:skainet-backend-native-cpu")
include("skainet-backends:skainet-backend-jni-cpu")
include("skainet-backends:skainet-backend-wasm-simd")

// ====== BENCHMARKS
include("skainet-backends:benchmarks:jvm-cpu-jmh")
include("skainet-backends:benchmarks:jvm-cpu-publish")
include("skainet-backends:benchmarks:wasm-bench")

// ====== DATA
include("skainet-data:skainet-data-api")
include("skainet-data:skainet-data-source")
include("skainet-data:skainet-data-transform")
include("skainet-data:skainet-data-simple")

// ====== PIPELINE
include("skainet-pipeline")

// ====== IO
include("skainet-io:skainet-io-core")
include("skainet-io:skainet-io-gguf")
include("skainet-io:skainet-io-onnx")

// ====== models
include("skainet-models:skainet-model-identity")

// ====== INDEX (vector index, #1658)
include("skainet-index:skainet-index-turbovec")

// ====== FRONT ENDS (SKEEP-006)
include("skainet-frontend:skainet-frontend-core")
include("skainet-frontend:skainet-frontend-text")

// ====== Integrations
//include("skainet-integrations:skainet-simple-cpu")


// ====== BOM
include("skainet-bom")

// ====== TEST
include("skainet-test:skainet-test-groundtruth")
include("skainet-test:skainet-test-java")

// ====== APPS
include("skainet-apps:skainet-tensor-tools")
include("skainet-apps:skainet-plan")
include("skainet-io:skainet-io-safetensors")
include("skainet-io:skainet-io-iree-params")

// ====== DOCS
include("skainet-docs-samples")
