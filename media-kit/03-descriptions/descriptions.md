# SKaiNET — Ready-to-Use Project Descriptions

> **Draft status:** Prepared for the SKaiNET media kit (Step 3) and not yet approved by the maintainers. Before publishing, Michal may want to confirm the tagline choice ("Deep learning framework for Kotlin Multiplatform"), the framing of companion repositories, and whether the FAQ note on "SKaiNET" being a working project name should appear in every public tier.

---

## 1. One-sentence description

SKaiNET is an open-source Kotlin Multiplatform AI framework for building, training, and running neural networks on-device across JVM, Android, iOS, macOS, Linux, browsers, and WASI.

---

## 2. One-paragraph description

SKaiNET is an open-source, MIT-licensed Kotlin Multiplatform framework for building, training, and running AI models directly on-device. Usable from both Kotlin and Java, its core engine provides tensors, a type-safe neural-network DSL, reverse-mode autograd, model loaders for GGUF, ONNX, and SafeTensors, CPU and native backends, and a StableHLO/MLIR compiler path targeting IREE. One model definition runs across JVM, Android, iOS, macOS, Linux, browsers, and WASI, without Python glue code or cloud dependencies. Companion libraries add local LLM inference (SKaiNET-transformers), vision, audio, local RAG, and embedded targets. SKaiNET Core reached its first beta (1.0.0-beta01) in December 2026.

---

## 3. One-page overview

### What SKaiNET is

SKaiNET is an open-source AI and deep learning framework written in Kotlin Multiplatform, created by Michal Harakal and the SKaiNET Developers community. It lets Kotlin and Java teams define, train, load, and run neural networks directly on the devices where their applications run, without leaving the Kotlin/JVM toolchain. The core repository provides the general compute engine, while dedicated companion repositories build on it for local LLMs (SKaiNET-transformers), computer vision (SKaiNET-vision), audio preprocessing (SKaiNET-audio), local retrieval-augmented generation (SKaiNET-rag), and embedded hardware compilation (SKaiNET-embedded).

### Why it exists

Most machine learning tooling is Python-first and built around cloud GPUs, while native on-device runtimes are often tied to a single hardware vendor or operating system. SKaiNET addresses the gap between model development and production app stacks. It does not aim to replace PyTorch for research; it gives application developers a single, type-safe, cross-platform codebase for private, low-latency, offline-capable AI, prototyping and deploying under real device constraints from day one.

### Core capabilities

- **Write once, run eagerly or compile:** Models are defined once with a type-safe Kotlin DSL (`sequential { }` and `dag { }`) and captured as a `ComputeGraph`. An execution context decides how and where the graph runs: eagerly on CPU/native backends, or lowered through `HloGenerator` to MLIR StableHLO for IREE-compilable native and edge targets.
- **Training and diagnostics:** Reverse-mode autograd, SGD and Adam/AdamW optimizers, readable tensor printing (`println(tensor)`), `model.summary()`, and live training-step monitoring.
- **Model formats and low-bit weights:** Streaming GGUF reader with full ggml 1.0 quantization coverage (checked against llama.cpp), plus ONNX and SafeTensors loaders, TurboQuant vector compression, and a compact vector index.
- **Data pipelines:** URI-backed datasets (`file://`, `https://`, `hf://`), CSV/JSON/JSONL parsers, and type-safe transform pipelines.

### Supported platforms & licence

SKaiNET targets the JVM, Android, iOS, macOS, Linux, browsers (JS/Wasm), and WASI from a single Kotlin Multiplatform codebase, and integrates with Gradle and Maven via Maven Central (`sk.ainet:skainet-bom:1.0.0-beta01`). The project is released under the MIT licence. Per the project FAQ, "SKaiNET" is a working open-source project name rather than a commercial brand.

### Current status & links

SKaiNET Core entered beta with `1.0.0-beta01` on 25 December 2026, introducing a deprecation-before-breaking-change promise across 13 beta core modules (model loaders, data modules, and platform backends remain alpha). Roadmap priorities are JVM focus in Q1 2027 and Apple Silicon in Q2 2027. The SKaiNET documentation sites also use SKaiNET itself: their search runs entirely in the visitor's browser on a Kotlin/Wasm engine of about 155 KB compressed, combining BM25 keyword matching with SKaiNET vectors and loading only when the search box is first used.

- **Website:** https://skainet.sk
- **Documentation:** https://skainet-developers.github.io/SKaiNET/
- **GitHub:** https://github.com/SKaiNET-developers/SKaiNET
- **Live examples:** https://examples.skainet.sk/
- **Hugging Face:** https://huggingface.co/SKaiNET-developers
