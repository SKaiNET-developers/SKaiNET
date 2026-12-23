[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENCE)
[![Maven Central](https://img.shields.io/maven-central/v/sk.ainet.core/skainet-lang-core.svg)](https://central.sonatype.com/artifact/sk.ainet.core/skainet-lang-core)
[![REUSE status](https://api.reuse.software/badge/github.com/SKaiNET-developers/SKaiNET)](https://api.reuse.software/badge/github.com/SKaiNET-developers/SKaiNET)
[![OpenSSF Scorecard Score](https://api.scorecard.dev/projects/github.com/SKaiNET-developers/SKaiNET/badge)](https://scorecard.dev/viewer/?uri=github.com/SKaiNET-developers/SKaiNET)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/14004/badge)](https://www.bestpractices.dev/projects/14004)


<img src="docs/modules/ROOT/images/SKaiNET-logo.png" alt="SKaiNET logo" width="150">

<a href="https://skainet-developers.github.io/SKaiNET/skainet/reference/architecture.html" title="Open the full architecture reference">
  <img src="docs/modules/ROOT/images/SKaiNET-architecture.svg" alt="SKaiNET Core architecture: Kotlin tensor operations run eagerly or are recorded as a graph for execution and StableHLO export — click for the full architecture reference" width="640">
</a>

_Click the diagram for the full [architecture reference](https://skainet-developers.github.io/SKaiNET/skainet/reference/architecture.html), or read the short [ARCHITECTURE.md](ARCHITECTURE.md)._

---

## Start in 5 minutes

Build, train and run neural networks in Kotlin and Java. SKaiNET is a Kotlin
Multiplatform library: the same code runs on the JVM, on Android, on iOS and
macOS, on Linux, in the browser and on WASI.

Choose the line that says what you want to do first.

<!-- The docs homepage (docs/modules/ROOT/pages/index.adoc) has the same table.
     StartPathsTest in skainet-docs-samples fails when the goals differ. -->
<!-- tag::start[] -->
| I want to | Start here |
|---|---|
| Use SKaiNET from Kotlin | [Kotlin getting started](https://skainet-developers.github.io/SKaiNET/skainet/tutorials/kotlin-getting-started.html), or the [Quickstart](#quickstart) below |
| Use SKaiNET from Java | [Java getting started](https://skainet-developers.github.io/SKaiNET/skainet/tutorials/java-getting-started.html) |
| Calculate with tensors | [Apply tensor operations](https://skainet-developers.github.io/SKaiNET/skainet/how-to/tensor-ops.html) |
| Train a neural network | [Train your first network](https://skainet-developers.github.io/SKaiNET/skainet/tutorials/training-getting-started.html) |
| Run a language model from a GGUF file | [SKaiNET-transformers](https://github.com/SKaiNET-developers/SKaiNET-transformers#start-in-5-minutes) |
| Read weights of 4 bits and less | [Weights at 1.7 bits](https://skainet-developers.github.io/SKaiNET/skainet/tutorials/low-bit-weights-getting-started.html) |
| Run on a board or a microcontroller | [Embedded targets](https://skainet-developers.github.io/SKaiNET/skainet/reference/ecosystem.html#_embedded_targets) |
<!-- end::start[] -->

> [!NOTE]
> **Looking for LLM inference?** Llama, Qwen, Gemma, Apertus, BERT embeddings and
> GGUF chat models live in
> [**SKaiNET-transformers**](https://github.com/SKaiNET-developers/SKaiNET-transformers) —
> this repository is the engine underneath it (tensors, NN DSL, compiler, CPU/native
> backends, GGUF/SafeTensors IO). Depend on the `sk.ainet.transformers` artifacts,
> pinned together by the
> [transformers BOM](https://central.sonatype.com/artifact/sk.ainet.transformers/skainet-transformers-bom).

The version in the snippets below and the version on the documentation site are the
same: a test in the build compares them.

### Core concept: the execution context

A model is written once. The execution context it is given decides how it runs: where
it calculates, whether it is recorded, in which phase, with which random numbers, on how
many cores and in which memory.

```kotlin
val cpu = CpuExecutionContext()     // calculates
val ctx = cpu.forTraining()         // on top of it: training phase and gradients
```

Build and train the model on `ctx`, then run it on `cpu`. Read
[Execution contexts](https://skainet-developers.github.io/SKaiNET/skainet/explanation/execution-contexts.html)
for the concept, and
[Choose an execution context](https://skainet-developers.github.io/SKaiNET/skainet/how-to/choose-execution-context.html)
for the one call for each task, in Kotlin and in Java.

---

## Quickstart

Add the core dependencies (Gradle Kotlin DSL):

```kotlin
dependencies {
    // Recommended: import the umbrella BOM and drop versions on the engine modules.
    implementation(platform("sk.ainet:skainet-bom:0.69.0"))

    implementation("sk.ainet.core:skainet-lang-core")
    implementation("sk.ainet.core:skainet-backend-cpu")
}
```

### Hello Neural Net

```kotlin
val model = sequential<FP32, Float> {
    input(28 * 28)
    dense(128)
    activation { it.relu() }
    dense(10)
}
```

### Core Tensor Ops

```kotlin
val ctx = CpuExecutionContext()
val a = ctx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(1f, 2f, 3f, 4f))
val b = ctx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(5f, 6f, 7f, 8f))

val c = a.matmul(b)
val d = c.relu()
```

### GGUF Model Loading

```kotlin
// Recommended: streaming reader — memory-efficient, supports quantized types
val source = JvmRandomAccessSource.open("model.gguf")
StreamingGGUFReader.open(source).use { reader ->
    println("Tensors: ${reader.tensorCount}")

    // Load specific tensor on demand (no whole-file loading)
    val bytes = reader.loadTensor("token_embd.weight")

    // Or get a view over the tensor's bytes: its format, and values decoded on read
    val view = reader.loadTensorView("token_embd.weight")
}
```

> **Full ggml 1.0 type coverage:** every quantization type a ggml writer can put into a GGUF file
> loads — legacy and K-quants kept packed, the IQ/MXFP4/NVFP4/ternary codebook formats decoded
> bit-identical to llama.cpp — and the tokenizer vocabulary is read from the same file.
> See [How SKaiNET handles GGUF](https://skainet-developers.github.io/SKaiNET/skainet/explanation/gguf-handling.html).

> **More examples:** [SKaiNET-examples](https://github.com/SKaiNET-developers/SKaiNET-examples) | [SKaiNET-notebook](https://github.com/SKaiNET-developers/SKaiNET-notebook)

---

## Ecosystem

This repository is the general core: tensors and networks, and nothing about a particular kind of model or data. Work for one kind of model or data is built on it and has its own repository:

| Project | Description |
|---|---|
| [SKaiNET-transformers](https://github.com/SKaiNET-developers/SKaiNET-transformers) | Language models: Llama, Qwen, Gemma, BERT embeddings, chat with a GGUF file |
| [SKaiNET-vision](https://github.com/SKaiNET-developers/SKaiNET-vision) | Images: reading, resize, crop, letterbox, bounding boxes |
| [SKaiNET-audio](https://github.com/SKaiNET-developers/SKaiNET-audio) | Audio: WAV, resampling, mel spectrograms, voice activity detection |
| [SKaiNET-labs](https://github.com/SKaiNET-developers/SKaiNET-labs) | Experimental exporters, for example Minerva for microcontrollers |
| [SKaiNET-examples](https://github.com/SKaiNET-developers/SKaiNET-examples) | Sample projects and integration demos |

---

## Explore

| Goal | Start here |
|---|---|
| Examples and sample projects | [SKaiNET-examples](https://github.com/SKaiNET-developers/SKaiNET-examples) |
| Interactive notebooks | [SKaiNET-notebook](https://github.com/SKaiNET-developers/SKaiNET-notebook) |
| Eager backends & kernels (what runs where) | [Backends & kernels map](docs/modules/ROOT/pages/explanation/eager-execution.adoc) |
| Design proposals and long-lived API decisions | [SKEEP proposals](docs/modules/skeep/pages/index.adoc) |
| Memory & storage architecture (storage, views, scopes, planning) | [The memory model](docs/modules/ROOT/pages/explanation/memory-model.adoc) · [Packed weight layout](docs/modules/ROOT/pages/explanation/packed-weight-layout.adoc) |

---

## Contributing and Design Proposals

**First time here?** Three links are all you need:

- 🚀 [Getting started as a contributor](https://skainet-developers.github.io/SKaiNET/skainet/contributing/getting-started.html) — the two workflows in one page, and how to claim a task.
- 🟣 [Open good first issues](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3A%22good+first+issue%22) — filter further by what you know: [`skill:android`](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3Askill%3Aandroid), [`skill:numerics` (no Kotlin)](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3Askill%3Anumerics), [`skill:docs`](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3Askill%3Adocs), or by size: [`size:xs`](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3Asize%3Axs).
- 🏷️ [Issue taxonomy](https://skainet-developers.github.io/SKaiNET/skainet/contributing/issue-taxonomy.html) — what every label and `[Lane N · skill]` title prefix means.

Small fixes can go straight through the normal contribution flow described in
[CONTRIBUTING.md](CONTRIBUTING.md) and [GITFLOW.adoc](GITFLOW.adoc).

Non-trivial work goes through one of two processes:

- **DARC** (Document / Assess / Research / Code) for *one feature* — a new
  operator, metric, layer, format reader, or kernel strategy. A feature is one
  parent issue plus skill-labelled sub-issues ("lanes"). See the
  [DARC workflow](https://skainet-developers.github.io/SKaiNET/skainet/contributing/darc-workflow.html).
- **SKEEP** (SKaiNET Evolution and Enhancement Process) for *one architectural
  decision* — public APIs, DSL syntax, tensor semantics, compiler/runtime
  integration, storage behavior, compatibility policy. SKEEP files live under
  `docs/modules/skeep/pages/` with three-digit numbering. See the
  [SKEEP index](https://skainet-developers.github.io/SKaiNET/skainet/skeep/index.html).

---

## Official Benchmarks

SKaiNET ships an official Phoronix-Test-Suite-compatible benchmark
program for the compute engine. See the
[methodology and replay docs](docs/modules/ROOT/pages/contributing/benchmarks.adoc),
the [release manifest](benchmarks/manifests/engine-release.yml), and the
[CI workflow](.github/workflows/engine-benchmarks.yml). Smoke runs fire
on every PR via `ubuntu-latest`; full publishable runs fire on a
self-hosted Linux x86 runner on release.

Quick local replay:

```bash
./gradlew :skainet-backends:benchmarks:jvm-cpu-publish:shadowJar
./scripts/run_engine_smoke.sh
```

---

## Architecture goal

SKaiNET is built around one path: **a model is defined once in the Kotlin DSL,
then either compiled or executed eagerly — without rewriting it.**

1. **Define** the model with the DSL (`sequential { }` / `dag { }`).
2. **Capture** it as a *tape* (traced execution) or a *DAG* (explicit graph) — a `ComputeGraph`.
3. **Run** it one of two ways:
   - **Compile** — lower the captured `ComputeGraph` through a **code-generation
     backend**. Backends are siblings: each emits code for a different target from the
     *same* graph.
     - **StableHLO / MLIR** (`HloGenerator`) → IREE-compilable, for native / edge /
       accelerator targets and the wider MLIR ecosystem. This is the backend in core.
   - **Eager** — execute directly on an available backend. On the **JVM this is
     the primary, go-to path.**

StableHLO/MLIR is therefore **one code-generation backend among siblings**, not a
separate pipeline. The microcontroller backends are incubating outside core, in
[SKaiNET-labs](https://github.com/SKaiNET-developers/SKaiNET-labs).

```mermaid
flowchart LR
    DSL["Model — Kotlin DSL"] --> Graph["Tape / DAG (ComputeGraph)"]
    Graph --> Eager["Eager backend (JVM, …)"]
    Graph -->|code generation| HLO["StableHLO / MLIR"]
    Graph -.->|"code generation (SKaiNET-labs)"| MCU["Microcontroller: Arduino C/C++, Minerva"]
    HLO --> Native["IREE → native / edge / accelerator"]
```

The same DSL model feeds every path: eager execution for development and JVM
deployment, and StableHLO/MLIR (→ IREE) for native and edge targets. Two
microcontroller backends are incubating outside core in SKaiNET-labs:
[Minerva secure-MCU export](https://github.com/SKaiNET-developers/SKaiNET-labs/tree/main/minerva)
and [Arduino C/C++ generation](https://github.com/SKaiNET-developers/SKaiNET-labs/tree/main/arduino). Its last
release in core is `sk.ainet.core:skainet-compile-c:0.68.0`.

---

## Features

### Kotlin Multiplatform

- Targets: JVM, macOS (Native), JS, WASM (Browser + WasmWasi)
- Single codebase shared across all platforms via Kotlin Multiplatform

### Optimized Execution

- **ComputeGraphExecutor**: Optimized engine with fusion passes and trace-to-DAG bridging.
- **SDPA & Gather**: High-performance Scaled Dot-Product Attention and indexing operations.
- **TurboQuant**: A runtime vector compression codec (`TurboQuantCodec`: rotation, 3/4/8-bit quantization, bit-packing). SKaiNET-transformers builds its compressed KV cache on it.
- **Vector index**: `TurboQuantIndex` in `skainet-index-turbovec` stores embeddings in 2 to 4 bits per coordinate and searches them by inner product; file-compatible with the Rust library turbovec.

### Neural Network DSL

- **Sequential**: `sequential<FP32, Float> { input(784); dense(128); activation { it.relu() }; dense(10) }`
- **DAG / Graph**: arbitrary wiring with `dag { }` for ResNet-style skip connections and multi-scale detector heads
- Layers: Dense, Conv1d/2d/3d, MaxPool, AvgPool, BatchNorm, Dropout, LeakyReLU, ELU
- KAN (Kolmogorov–Arnold Networks) layer (experimental)
- Autograd engine with reverse-mode gradients, SGD and Adam/AdamW optimizers

### Data and I/O

- Built-in loaders: MNIST, Fashion-MNIST, CIFAR-10, Iris
- URI-backed data sources: `file://`, `https://`, `hf+https://`, and `hf://...`
- Dataset operations: deterministic shuffle/split, stratified split, filter/map/transform views, batch flows, and epoch flows
- Raw dataset parsers: CSV, TSV, JSON arrays/objects, JSON Lines (`.jsonl`, `.ndjson`)
- Type-safe transform DSLs: image/tensor transforms plus suspendable raw data pipelines
- Formats: GGUF, ONNX, SafeTensors, JSON, Image (JPEG, PNG)
- GGUF: streaming reads with metadata-only inspection, full ggml 1.0 quantization type coverage (bit-identical to llama.cpp), in-file tokenizer vocabulary

```kotlin
val raw = JvmDataSourceResolver().rawDataset {
    from("hf://datasets/org/repo@main/train.jsonl")
    format(DataFormat.JSON_LINES)
    cachePolicy(CachePolicy.Use)
}

val withoutLabel = dataPipeline<RawDataset>()
    .stage(
        dataTransformer(
            name = "drop-label",
            outputSchema = { schema -> DataSchema(schema.columns - "label") }
        ) { dataset ->
            val columns = dataset.schema.columns - "label"
            dataset.copy(
                schema = DataSchema(columns),
                rows = dataset.rows.map { row ->
                    RawDataRow(row.values.filterKeys { key -> key in columns })
                }
            )
        }
    )
    .execute(raw)
```

- Start with the [data sources getting started guide](docs/modules/ROOT/pages/tutorials/data-sources-getting-started.adoc)

### Compiler: MLIR / StableHLO

- Lower Kotlin DSL to MLIR StableHLO dialect
- Optimization passes: constant folding, operation fusion, dead code elimination
- Valid IREE-compilable output with streaming API and public `HloGenerator`

### Choosing an Export Path

- Use **StableHLO** when you want portable MLIR/IREE-compatible graphs for native, accelerator, or ecosystem compiler flows.
- Generated C for microcontrollers is not part of core: Arduino C/C++ generation [moved to SKaiNET-labs](https://github.com/SKaiNET-developers/SKaiNET-labs/tree/main/arduino).

---

## What's New in 0.69.0

A core without use-case code, and much more of ONNX. This release has breaking changes: four modules left the
core, and `argMax` returns `Int64` indices; the changelog gives the migration.

- **Image and audio code live in their own libraries** — image I/O, image transforms and the image value types are
  in [SKaiNET-vision](https://github.com/SKaiNET-developers/SKaiNET-vision), `Audio` and `ChannelLayout` in
  [SKaiNET-audio](https://github.com/SKaiNET-developers/SKaiNET-audio). The C and Minerva exporters are in
  [SKaiNET-labs](https://github.com/SKaiNET-developers/SKaiNET-labs). Core keeps the general transform pipeline.
- **ONNX import: 94 operators** — up from 57, with integer and bool tensors, the operators of image classifiers,
  transformer blocks and detection heads, and networks exported from PyTorch. 87 of the operators are checked
  against ONNX Runtime, and a model that can not run is refused at import.
- **`Bool` and exact `Int64`** — `Bool` is the element type of a mask, with comparisons, logic and `where`.
  `Int64` tensors hold exact 64-bit integers, in memory and in SafeTensors and GGUF files.
- **Operations for detection models** — `topK`, `gatherElements`, `gatherNd`, `scatterNd`, `nonMaxSuppression`
  and `roiAlign`, with gradients and StableHLO export; also `floor`, `ceil`, `round`, `argMin`, `prod`, `cumSum`,
  `remainder` and `fmod`.
- **More for training** — checkpoints in memory and as files, seeds for initial weights, named initializers,
  forward hooks that intervene, 3D pooling and transposed convolution, the FTRL optimizer.
- **Layers are found by role and name** — `model.select(".block[0] .norm")` gives the normalization layers of the
  first block; forward hooks take such a selection.
- **Kotlin/Native uses the C kernels** — after `installNativeKernels()`, matrix products, softmax, normalization,
  attention and convolution of the CPU operations run on the kernels of `skainet-backend-native-cpu`.
- **Files that other tools read** — tensors written by `GGUFWriter` follow the dimension order of the format, and
  the quantizers write the bytes llama.cpp writes. Files written by 0.68.0 or earlier keep their old
  dimension order; write them again to correct them.
- **Also** — the build uses Kotlin 2.5.0, and MNIST, Fashion-MNIST and CIFAR-10 load from their compressed files
  on every target.

See [CHANGELOG.md](CHANGELOG.md) for full release notes, including every prior release.

---

## Roadmap

- **Q1 2026**: Comprehensive documentation ✅
- **Q2 2026**: TurboQuant KV-cache compression ✅ (shipped in 0.18.0); Qwen/LLaMA tokenizers ✅ (shipped in 0.20.0)
- **Q3 2026**: Missing ML features: metrics, optimizers, and training utilities. 
- **Q4 2026**: On-Device AI, small LLMs improvements

---


## Contributing & Community

We love contributions! Whether it's a new operator, documentation, or a bug fix:

1. Read [Getting started as a contributor](https://skainet-developers.github.io/SKaiNET/skainet/contributing/getting-started.html) (five minutes), then the [Contribution Guide](CONTRIBUTING.md) when you need the procedure.
2. Pick an [open good first issue](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3A%22good+first+issue%22) — every one names the file to copy the pattern from and the exact Gradle task to run. Comment on it to claim it.
3. Open a discussion or issue on [GitHub](https://github.com/SKaiNET-developers/SKaiNET/issues); the issue chooser has templates for DARC features, lane tasks and SKEEP proposals.

Browse the full codebase documentation on [DeepWiki](https://deepwiki.com/SKaiNET-developers/SKaiNET).

### Contributors (0.69.0)

- **Michal Harakal** ([@michalharakal](https://github.com/michalharakal)) — the move of image and audio code out
  of core, the ONNX importer, `Bool` and `Int64`, the detection operations, checkpoints, layer selection, the
  native kernels, and the release
- **Jay** ([@jay23606](https://github.com/jay23606)) — IRPA: file ranges above 2 GiB, and file ranges on
  Kotlin/Native through `mmap`
- **Miro Hudak** ([@mocarancan](https://github.com/mocarancan)) — the first-convolution tutorial and the image
  tensor helpers, which continue in SKaiNET-vision

---

## Citing

If you use SKaiNET in your research, please cite it. Citation metadata lives in
[`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository* button exports BibTeX and APA
from it). Ready-to-paste BibTeX:

```bibtex
@misc{skainet,
  author       = {Harakal, Michal and {SKaiNET-developers contributors}},
  title        = {{SKaiNET}: A {Kotlin} Multiplatform {AI} Framework},
  year         = {2026},
  note         = {Version 0.69.0. MIT License},
  howpublished = {\url{https://github.com/SKaiNET-developers/SKaiNET}}
}
```

Please include the version you used (each release is tagged).

## License

MIT — see [LICENCE](LICENCE).
