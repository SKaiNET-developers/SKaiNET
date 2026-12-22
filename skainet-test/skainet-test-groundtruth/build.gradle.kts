import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
}

// =============================================================================
// Ground Truth Generation via Docker
// =============================================================================

// Path to the skainet-ground-truth project's `pytorch` subdirectory. Override with
// -PgroundTruthSourceDir=/path/to/pytorch — e.g. once fixture generation moves to a
// numcrux-hosted corpus (https://github.com/numcrux) instead of this SKaiNET-org sibling
// checkout. Defaults to today's convenience: a `skainet-ground-truth` checkout next to
// this repo (../skainet-ground-truth relative to SKaiNET's root), matching the layout
// GroundTruthConfig.findDefaultResultsDir() also assumes on the Kotlin test side.
val groundTruthProjectDir = (findProperty("groundTruthSourceDir") as String?)
    ?.let(::File)
    ?: rootProject.projectDir.parentFile.resolve("skainet-ground-truth/pytorch")
val groundTruthResultsDir = groundTruthProjectDir.resolve("results")

// Docker image name for ground truth generation
val groundTruthDockerImage = "skainet-ground-truth"

/**
 * Build the Docker image for ground truth generation.
 * Only needs to be run once or when Dockerfile changes.
 */
tasks.register<Exec>("buildGroundTruthDocker") {
    group = "ground truth"
    description = "Build the Docker image for PyTorch ground truth generation"

    workingDir = groundTruthProjectDir
    commandLine("docker", "build", "-t", groundTruthDockerImage, ".")

    doFirst {
        println("Building Docker image '$groundTruthDockerImage' from ${groundTruthProjectDir}")
    }
}

/**
 * Generate ground truth GGUF files by running the Docker container.
 * This executes PyTorch operations and stores results in GGUF format.
 */
tasks.register<Exec>("generateGroundTruth") {
    group = "ground truth"
    description = "Generate GGUF ground truth files using PyTorch in Docker"

    workingDir = groundTruthProjectDir

    commandLine(
        "docker", "run", "--rm",
        "-v", "${groundTruthProjectDir.resolve("src")}:/app/src",
        "-v", "${groundTruthResultsDir}:/app/results",
        groundTruthDockerImage
    )

    doFirst {
        println("Generating ground truth GGUF files...")
        println("  Source: ${groundTruthProjectDir.resolve("src")}")
        println("  Output: $groundTruthResultsDir")
    }

    doLast {
        println("Ground truth generation complete.")
        println("GGUF files available at: $groundTruthResultsDir")
    }
}

/**
 * Clean generated ground truth files.
 */
tasks.register<Delete>("cleanGroundTruth") {
    group = "ground truth"
    description = "Delete generated ground truth GGUF files"

    delete(groundTruthResultsDir)

    doLast {
        println("Cleaned ground truth results directory")
    }
}

/**
 * List available ground truth test suites.
 */
tasks.register("listGroundTruth") {
    group = "ground truth"
    description = "List available ground truth test suites and GGUF files"

    doLast {
        if (groundTruthResultsDir.exists()) {
            println("Ground truth GGUF files in: $groundTruthResultsDir")
            groundTruthResultsDir.walkTopDown()
                .filter { it.isFile && it.extension == "gguf" }
                .forEach { println("  - ${it.relativeTo(groundTruthResultsDir)}") }
        } else {
            println("No ground truth files found. Run './gradlew generateGroundTruth' first.")
        }
    }
}

// Make ground truth results available as a system property for tests
tasks.withType<Test> {
    systemProperty("groundtruth.results.dir", groundTruthResultsDir.absolutePath)
    // -PrequireGroundTruth=true (CI) turns missing-ground-truth from a silent skip into a
    // hard failure — see GroundTruthConfig.requireAvailable / TestAssumptions.kt.
    systemProperty("groundtruth.require", (findProperty("requireGroundTruth") as String?) ?: "false")
}

kotlin {
    explicitApi()

    android {
        namespace = "sk.ainet.test.groundtruth"
        compileSdk = libs.versions.android.compileSdk.get().toInt()
        minSdk = libs.versions.android.minSdk.get().toInt()
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_11)
        }
    }

    jvm()

    sourceSets {
        commonMain.dependencies {
            // Core tensor and operations
            api(project(":skainet-lang:skainet-lang-core"))

            // GGUF file reading
            api(project(":skainet-io:skainet-io-gguf"))

            // CPU backend for executing operations
            api(project(":skainet-backends:skainet-backend-cpu"))

            // IO utilities
            implementation(libs.kotlinx.io.core)
        }

        commonTest.dependencies {
            implementation(libs.kotlin.test)
        }

        jvmMain.dependencies {
            // QuantizeCliSamples writes the SafeTensors input of the skainet-quantize readback.
            implementation(project(":skainet-io:skainet-io-safetensors"))
            implementation(project(":skainet-io:skainet-io-core"))
            implementation(libs.kotlinx.serialization.json)
        }

        jvmTest.dependencies {
            implementation(libs.junit)
            // The gradient check needs a context whose tape computes gradients.
            implementation(project(":skainet-compile:skainet-compile-dag"))
        }
    }
}

// =============================================================================
// Kotlin fixtures for the targets that cannot read a GGUF file
// =============================================================================

// The harness above reads the fixtures on the JVM, and only where they were generated. A test
// of another module, on any target, gets the cases of its suite as a Kotlin object:
// "<suite>|<file>|<package>|<object>".
// The suite in skainet-ground-truth stays the one source; the files below are exported from it.
val backendCpuCommonTest = rootProject.projectDir.resolve("skainet-backends/skainet-backend-cpu/src/commonTest/kotlin")
val groundTruthFixtureExports = listOf(
    "TS-010|${backendCpuCommonTest.resolve("sk/ainet/exec/ops/ConvTranspose2dGroundTruth.kt")}|sk.ainet.exec.ops|ConvTranspose2dGroundTruth",
    "TS-011|${backendCpuCommonTest.resolve("sk/ainet/lang/nn/normalization/GroupNormGroundTruth.kt")}|sk.ainet.lang.nn.normalization|GroupNormGroundTruth",
    "TS-018|${backendCpuCommonTest.resolve("sk/ainet/lang/nn/activations/ActivationsGroundTruth.kt")}|sk.ainet.lang.nn.activations|ActivationsGroundTruth",
    "TS-015|${backendCpuCommonTest.resolve("sk/ainet/lang/nn/PoolingGroundTruth.kt")}|sk.ainet.lang.nn|PoolingGroundTruth",
    "TS-024|${backendCpuCommonTest.resolve("sk/ainet/exec/tensor/ops/BoolOpsGroundTruth.kt")}|sk.ainet.exec.tensor.ops|BoolOpsGroundTruth",
    "TS-025|${backendCpuCommonTest.resolve("sk/ainet/exec/tensor/ops/Int64OpsGroundTruth.kt")}|sk.ainet.exec.tensor.ops|Int64OpsGroundTruth",
    "TS-016|${backendCpuCommonTest.resolve("sk/ainet/lang/nn/loss/RegressionLossesGroundTruth.kt")}|sk.ainet.lang.nn.loss|RegressionLossesGroundTruth",
    "TS-017|${backendCpuCommonTest.resolve("sk/ainet/lang/nn/PadCropGroundTruth.kt")}|sk.ainet.lang.nn|PadCropGroundTruth",
    // JVM only, like the test that reads it: the model file is not available on other targets.
    "TS-012|${rootProject.projectDir.resolve("skainet-io/skainet-io-onnx/src/jvmTest/kotlin/sk/ainet/io/onnx/SileroVadGroundTruth.kt")}|sk.ainet.io.onnx|SileroVadGroundTruth",
    // JVM only: the test that reads it runs the models on the CPU backend, a jvmTest dependency there.
    "TS-023|${rootProject.projectDir.resolve("skainet-io/skainet-io-onnx/src/jvmTest/kotlin/sk/ainet/io/onnx/OnnxOperatorsGroundTruth.kt")}|sk.ainet.io.onnx|OnnxOperatorsGroundTruth",
    "TS-026|${rootProject.projectDir.resolve("skainet-io/skainet-io-onnx/src/jvmTest/kotlin/sk/ainet/io/onnx/OnnxExportedModelsGroundTruth.kt")}|sk.ainet.io.onnx|OnnxExportedModelsGroundTruth",
)

fun JavaExec.groundTruthFixtures(mode: String) {
    group = "ground truth"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.GroundTruthFixtureExporter")
    args(listOf(mode, groundTruthResultsDir.absolutePath) + groundTruthFixtureExports)
}

/**
 * Write the Kotlin fixtures from the generated GGUF files. Run after generateGroundTruth
 * when a suite listed above changed, and commit the result.
 */
tasks.register<JavaExec>("exportGroundTruthFixtures") {
    description = "Export ground truth suites as Kotlin fixtures for the tests of other modules"
    groundTruthFixtures("export")
}

/**
 * Fail when a committed Kotlin fixture is not the export of its suite. Numbers are compared
 * with a tolerance, because the reference rounds differently on another CPU.
 */
tasks.register<JavaExec>("checkGroundTruthFixtures") {
    description = "Check that the exported Kotlin fixtures match their ground truth suites"
    groundTruthFixtures("check")
}

// =============================================================================
// llama.cpp dequantization reference of skainet-io-gguf
// =============================================================================

// The `llamacpp` module of skainet-ground-truth, next to its `pytorch` module: suite TS-101
// builds a C harness against llama.cpp's own ggml-quants.c. Override with
// -PdequantReferenceSourceDir=/path/to/llamacpp.
val dequantReferenceProjectDir = (findProperty("dequantReferenceSourceDir") as String?)
    ?.let(::File)
    ?: groundTruthProjectDir.parentFile.resolve("llamacpp")
val dequantReferenceResultsDir = dequantReferenceProjectDir.resolve("results")
val dequantReferenceDockerImage = "skainet-ground-truth-llamacpp"

tasks.register<Exec>("buildDequantReferenceDocker") {
    group = "ground truth"
    description = "Build the Docker image for the llama.cpp dequantization reference"
    workingDir = dequantReferenceProjectDir
    commandLine("docker", "build", "-t", dequantReferenceDockerImage, ".")
}

tasks.register<Exec>("generateDequantFixtures") {
    group = "ground truth"
    description = "Generate the llama.cpp dequantization fixtures (suite TS-101) in Docker"
    workingDir = dequantReferenceProjectDir
    commandLine(
        "docker", "run", "--rm",
        "-v", "${dequantReferenceProjectDir.resolve("src")}:/app/src",
        "-v", "${dequantReferenceResultsDir}:/app/results",
        dequantReferenceDockerImage
    )
}

fun JavaExec.dequantReference(mode: String) {
    group = "ground truth"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.DequantReferenceExporter")
    args(
        mode,
        dequantReferenceResultsDir.absolutePath,
        rootProject.projectDir.resolve("skainet-io/skainet-io-gguf/src").absolutePath,
    )
}

/**
 * Write GgufIqTables.kt (commonMain) and the two dequantization fixtures (commonTest) of
 * skainet-io-gguf from the generated fixtures. Run after generateDequantFixtures when the
 * suite or its llama.cpp commit changed, and commit the result.
 */
tasks.register<JavaExec>("exportDequantReference") {
    description = "Export the llama.cpp dequantization reference as Kotlin into skainet-io-gguf"
    dequantReference("export")
}

/** Fail when the Kotlin files of skainet-io-gguf are not the export of the suite. Exact. */
tasks.register<JavaExec>("checkDequantReference") {
    description = "Check that the dequantization reference in skainet-io-gguf matches its suite"
    dequantReference("check")
}

/**
 * Hold SKaiNET's quantizers to the blocks llama.cpp writes for the same floats (suite TS-102).
 * Run after generateDequantFixtures, which generates every suite of the llamacpp module.
 */
tasks.register<JavaExec>("checkQuantizeReference") {
    group = "ground truth"
    description = "Check SKaiNET's quantizers against llama.cpp's blocks, byte for byte"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.QuantizeReferenceCheck")
    args(dequantReferenceResultsDir.absolutePath)
}

// =============================================================================
// llama.cpp readback of the files GGUFWriter writes
// =============================================================================

// The opposite direction of the checks above: SKaiNET writes, the reference reads. The
// `readback` command of the `llamacpp` module opens every file with gguf-py and with
// llama.cpp's own C reader and holds both to the manifest (#1672).
val ggufWriterSamplesDir = layout.buildDirectory.dir("gguf-writer-samples")

tasks.register<JavaExec>("writeGgufWriterSamples") {
    group = "ground truth"
    description = "Write GGUF files with GGUFWriter, and the manifest of what a reader must find"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.GgufWriterSamples")
    args(ggufWriterSamplesDir.get().asFile.absolutePath)
}

/** Needs buildDequantReferenceDocker (the same image). Fails when a reader disagrees. */
tasks.register<Exec>("checkGgufWriterReadback") {
    group = "ground truth"
    description = "Read the GGUFWriter samples back with gguf-py and llama.cpp's C reader in Docker"
    dependsOn("writeGgufWriterSamples")
    commandLine(
        "docker", "run", "--rm",
        "-v", "${ggufWriterSamplesDir.get().asFile}:/samples:ro",
        dequantReferenceDockerImage,
        "python", "-m", "llamaref.readback", "/samples"
    )
}

// =============================================================================
// llama.cpp readback of the files skainet-quantize writes
// =============================================================================

// The tool runs as its own process, on its own classpath: this module does not depend on an
// application module. The readback quantizes the source tensors itself, with llama.cpp, and the
// tool's output must hold exactly those bytes.
val quantizeCli: Configuration by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
}
dependencies {
    quantizeCli(project(":skainet-apps:skainet-tensor-tools"))
}

val quantizeCliSamplesDir = layout.buildDirectory.dir("quantize-cli-samples")

tasks.register<JavaExec>("writeQuantizeCliSamples") {
    group = "ground truth"
    description = "Write the input of the skainet-quantize readback, and the manifest of its output"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.QuantizeCliSamples")
    args(quantizeCliSamplesDir.get().asFile.absolutePath)
}

// output file -> the arguments of the run, as QuantizeCliSamples lists them in the manifest.
val quantizeCliRuns = mapOf(
    "quantized-q8_0.gguf" to listOf("--encoding", "q8_0"),
    "quantized-q4_0.gguf" to listOf("--encoding", "q4_0"),
    "quantized-q8_0-keep-f32.gguf" to listOf("--encoding", "q8_0", "--keep-f32"),
)
val runQuantizeCli = quantizeCliRuns.entries.mapIndexed { index, (output, runArgs) ->
    tasks.register<JavaExec>("runQuantizeCli$index") {
        group = "ground truth"
        description = "Run skainet-quantize on the readback input: $output"
        dependsOn("writeQuantizeCliSamples")
        classpath = quantizeCli
        mainClass.set("sk.ainet.apps.tool.quantize.QuantizeCliKt")
        jvmArgs("--add-modules=jdk.incubator.vector")
        val dir = quantizeCliSamplesDir.get().asFile
        args(
            listOf("--in", dir.resolve("source.safetensors").absolutePath, "--out", dir.resolve(output).absolutePath, "--keep", "tok_embeddings") + runArgs
        )
    }
}

/** Needs buildDequantReferenceDocker (the same image). Fails when a reader disagrees. */
tasks.register<Exec>("checkQuantizeCliReadback") {
    group = "ground truth"
    description = "Read the skainet-quantize output back with gguf-py and llama.cpp's C reader in Docker"
    dependsOn(runQuantizeCli)
    commandLine(
        "docker", "run", "--rm",
        "-v", "${quantizeCliSamplesDir.get().asFile}:/samples:ro",
        dequantReferenceDockerImage,
        "python", "-m", "llamaref.readback", "/samples"
    )
}

// SafeTensors: the `safetensors` library as the other side, in both directions
// =============================================================================

// The `stref` commands of the `pytorch` module, in the image buildGroundTruthDocker builds.
// SKaiNET writes and `safetensors` and PyTorch read; `safetensors` writes and SKaiNET reads.
val safeTensorsWriterSamplesDir = layout.buildDirectory.dir("safetensors-writer-samples")
val safeTensorsReferenceDir = layout.buildDirectory.dir("safetensors-reference")

tasks.register<JavaExec>("writeSafeTensorsWriterSamples") {
    group = "ground truth"
    description = "Write SafeTensors files with SafeTensorsWriter, and the manifest of what a reader must find"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.SafeTensorsWriterSamples")
    args(safeTensorsWriterSamplesDir.get().asFile.absolutePath)
}

/** Needs buildGroundTruthDocker. Fails when a reader disagrees. */
tasks.register<Exec>("checkSafeTensorsWriterReadback") {
    group = "ground truth"
    description = "Read the SafeTensorsWriter samples back with the safetensors library and PyTorch in Docker"
    dependsOn("writeSafeTensorsWriterSamples")
    commandLine(
        "docker", "run", "--rm",
        "-v", "${safeTensorsWriterSamplesDir.get().asFile}:/samples:ro",
        groundTruthDockerImage,
        ".venv/bin/python", "-m", "stref.readback", "/samples"
    )
}

/** Needs buildGroundTruthDocker. */
tasks.register<Exec>("generateSafeTensorsReference") {
    group = "ground truth"
    description = "Write the SafeTensors reference files with the safetensors library in Docker"
    val dir = safeTensorsReferenceDir.get().asFile
    doFirst { dir.mkdirs() }
    commandLine(
        "docker", "run", "--rm",
        "-v", "$dir:/reference",
        groundTruthDockerImage,
        // The container writes as root, and safetensors creates its files for their owner only:
        // open them for the user who reads them next.
        "sh", "-c", ".venv/bin/python -m stref.write /reference && chmod -R a+rX /reference"
    )
}

tasks.register<JavaExec>("checkSafeTensorsReference") {
    group = "ground truth"
    description = "Read the SafeTensors reference files with StreamingSafeTensorsReader and compare with their manifest"
    dependsOn("generateSafeTensorsReference")
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.test.groundtruth.SafeTensorsReferenceCheck")
    args(safeTensorsReferenceDir.get().asFile.absolutePath)
}
