[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENCE)
[![Maven Central](https://img.shields.io/maven-central/v/sk.ainet.core/skainet-lang-core.svg)](https://central.sonatype.com/artifact/sk.ainet.core/skainet-lang-core)
[![REUSE status](https://api.reuse.software/badge/github.com/SKaiNET-developers/SKaiNET)](https://api.reuse.software/badge/github.com/SKaiNET-developers/SKaiNET)
[![OpenSSF Scorecard Score](https://api.scorecard.dev/projects/github.com/SKaiNET-developers/SKaiNET/badge)](https://scorecard.dev/viewer/?uri=github.com/SKaiNET-developers/SKaiNET)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/14004/badge)](https://www.bestpractices.dev/projects/14004)
[![Stability: beta](https://img.shields.io/badge/stability-beta-yellow)](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html)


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

A tensor is data and does not compute. `a + b` runs on the execution context in scope, so the
same expression gives a result, a gradient or an exported graph. Read
[Data, operations and the execution context](https://skainet-developers.github.io/SKaiNET/skainet/explanation/data-operations-context.html).

---

## Quickstart

Add the core dependencies (Gradle Kotlin DSL):

```kotlin
dependencies {
    // Recommended: import the umbrella BOM and drop versions on the engine modules.
    implementation(platform("sk.ainet:skainet-bom:1.0.0-beta02"))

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

// A tensor is data. The context in scope decides which operations run.
val d = data<FP32, Float>(ctx) {
    val a = tensor { shape(2, 2) { from(1f, 2f, 3f, 4f) } }
    val b = tensor { shape(2, 2) { from(5f, 6f, 7f, 8f) } }
    context(ctx) { a.matmul(b).relu() }
}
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

## Stability

SKaiNET Core is in **beta** from `1.0.0-beta01` on. For the modules named as beta that means: you can build on
them, and a change that breaks your code comes with a deprecation warning one release before.

- **Beta:** the language and model modules, the CPU backend, the compiler modules, `skainet-io-core`, the
  pipeline, the frontends and model identity.
- **Alpha:** the model loaders (GGUF, ONNX, SafeTensors), the data modules and the platform backends. They work
  and are tested; their API may still change.
- Inside a beta module, API marked `@ExperimentalSkainetApi` or `@InternalSkainetApi` is outside the promise. The
  compiler tells you when you use it.

A build tool does not pick a beta by itself: ask for it by its full version, `1.0.0-beta02`. The
[stability page](https://skainet-developers.github.io/SKaiNET/skainet/reference/stability.html) has the level of
every module and the rules.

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
| What official, incubator, alpha, beta and stable mean | [Stability levels and project status](docs/modules/ROOT/pages/reference/stability.adoc) |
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

## What's New in 1.0.0-beta02

Quantized GGUF models decode faster on the CPU, and a backend can keep state between forward steps. Nothing breaks
against 1.0.0-beta01; the changelog has the details.

- **Twice the tokens per second on x86-64** — the native Q4_K, Q6_K and Q8_0 kernels have an AVX2 lane, chosen at
  run time. On a Core i7-9750H a Qwen3-1.7B `Q4_K_M` file goes from 8.6 to 19 tokens per second.
- **A faster Q4_K kernel on ARM** — on processors with dot-product instructions, 1.3 to 1.5 times as fast on one
  Cortex-A55 core, with the same bits.
- **Resident tensors** — `ResidentTensorOps` is an optional interface of a backend: a tensor that lives between
  forward steps in the memory the backend calculates in, for state such as a KV cache that should not travel to
  the host and back. It is `@InternalSkainetApi`, for backends and model libraries.
- **Seeded models are reproducible** — an explicit `randn`, `uniform` or `randomInit` in a `weights { }` or
  `bias { }` block follows the seed of the model or the context.
- **`skainet-data-simple` in an Android app** — the module has its own Android namespace and passes on the
  modules its API uses.
- **A clear message for a dataset download in a browser** — the MNIST loaders on JS and Wasm name the address
  and the cross-origin cause.

---

## Roadmap

- **Q1 2026**: Comprehensive documentation ✅
- **Q2 2026**: TurboQuant KV-cache compression ✅ (shipped in 0.18.0); Qwen/LLaMA tokenizers ✅ (shipped in 0.20.0)
- **Q3 2026**: Missing ML features: metrics, optimizers, and training utilities ✅
- **Q4 2026**: On-Device AI, small LLMs improvements ✅ (shown at conferences as
  [HomeEvenSmarter](https://github.com/michalharakal/2026-11-MLCon-app/tree/main/HomeEvenSmarter): a voice pipeline
  with speech recognition and a language model, both running on the phone); first beta of Core ✅ (1.0.0-beta01)
- **Q1 2027**: Focus on the JVM
- **Q2 2027**: Focus on Apple Silicon

---


## Contributing & Community

We love contributions! Whether it's a new operator, documentation, or a bug fix:

1. Read [Getting started as a contributor](https://skainet-developers.github.io/SKaiNET/skainet/contributing/getting-started.html) (five minutes), then the [Contribution Guide](CONTRIBUTING.md) when you need the procedure.
2. Pick an [open good first issue](https://github.com/SKaiNET-developers/SKaiNET/issues?q=is%3Aopen+label%3A%22good+first+issue%22) — every one names the file to copy the pattern from and the exact Gradle task to run. Comment on it to claim it.
3. Open a discussion or issue on [GitHub](https://github.com/SKaiNET-developers/SKaiNET/issues); the issue chooser has templates for DARC features, lane tasks and SKEEP proposals.

Browse the full codebase documentation on [DeepWiki](https://deepwiki.com/SKaiNET-developers/SKaiNET).

### Contributors (1.0.0-beta02)

- **Michal Harakal** ([@michalharakal](https://github.com/michalharakal)) — the AVX2 and ARM kernels for quantized
  weights, resident tensors, the fixes for seeded initializers and `skainet-data-simple`, and the release
- **Shad Adman** ([@ShadAdman](https://github.com/ShadAdman)) — the default Kotlin Multiplatform source set
  hierarchy in `skainet-backend-api` and `skainet-backend-cpu`
- **Miro Hudak** ([@mocarancan](https://github.com/mocarancan)) — the SKaiNET media kit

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
  note         = {Version 1.0.0-beta02. MIT License},
  howpublished = {\url{https://github.com/SKaiNET-developers/SKaiNET}}
}
```

Please include the version you used (each release is tagged).

## License

MIT — see [LICENCE](LICENCE).
