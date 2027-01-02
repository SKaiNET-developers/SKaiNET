# SKaiNET — Fact Sheet

> **Draft status:** Prepared for the SKaiNET media kit (Step 4) and not yet approved by the maintainers. Public GitHub and Hugging Face counts are a point-in-time snapshot as of 28 December 2026.

---

## Quick facts

| Field | Detail |
|---|---|
| **Project name** | SKaiNET |
| **Category** | Open-source Kotlin Multiplatform AI / deep learning framework (on-device) |
| **Creator & maintainers** | Michal Harakal and the SKaiNET Developers community |
| **Licence** | MIT |
| **Latest version** | `1.0.0-beta01` (tagged 25 December 2026) |
| **Languages & APIs** | Kotlin Multiplatform — usable from both Kotlin and Java |
| **Distribution** | Maven Central BOM: `sk.ainet:skainet-bom:1.0.0-beta01` |
| **Citation** | `CITATION.cff` in the core repository (BibTeX and APA export on GitHub) |
| **Project status note** | Per the project FAQ, "SKaiNET" is a working open-source project name rather than a commercial brand (may change if a naming conflict arises) |

---

## Supported platforms

Single Kotlin Multiplatform codebase targeting:

- **JVM** (Kotlin and Java)
- **Android**
- **iOS** and **macOS**
- **Linux**
- **Browsers** (JS / Wasm)
- **WASI**

---

## Beta & stability status (`1.0.0-beta01`)

- **Beta (13 core modules):** language and model modules, CPU backend, compiler modules, `skainet-io-core`, pipeline, frontends, and model identity. Breaking changes (source, binary, and behaviour) carry a deprecation warning one release before.
- **Alpha:** model loaders (GGUF, ONNX, SafeTensors), data modules, and platform backends. Tested and usable; APIs may still change.
- **Opt-in boundaries:** APIs inside beta modules marked `@ExperimentalSkainetApi` or `@InternalSkainetApi` sit outside the beta promise and trigger compiler warnings.

---

## Technical capabilities & formats

- **Core engine:** tensors, type-safe neural-network DSL (`sequential { }`, `dag { }`) captured as a `ComputeGraph`, execution contexts, and CPU/native backends.
- **Training & diagnostics:** reverse-mode autograd, SGD and Adam/AdamW optimizers, readable tensor printing (`println(tensor)`), `model.summary()`, `tensor.stats()`, and live training-step monitoring.
- **Compiler path:** lowers Kotlin DSL graphs via `HloGenerator` to MLIR StableHLO, emitting IREE-compilable output for native, edge, and accelerator targets.
- **Model formats & compression:** streaming GGUF reader with full ggml 1.0 quantization coverage (checked against llama.cpp), ONNX and SafeTensors loaders, TurboQuant vector compression (3/4/8-bit), and `TurboQuantIndex` (2–4 bits per coordinate, compatible with Rust `turbovec`).

---

## Ecosystem & proof points

- **Companion repositories:**
  - `SKaiNET-transformers` — local LLM inference (Llama, Qwen, Gemma, BERT embeddings, GGUF chat) and agentic tool calling
  - `SKaiNET-vision` — image IO, transforms (resize, crop, letterbox), and bounding boxes
  - `SKaiNET-audio` — WAV, resampling, mel spectrograms, and voice activity detection
  - `SKaiNET-rag` — local retrieval-augmented generation in pure Kotlin Multiplatform
  - `SKaiNET-embedded` — compiling and running SKaiNET models on embedded hardware via MLIR/IREE
  - `SKaiNET-examples` — Compose Multiplatform sample apps for Android, iOS, desktop, and web
  - `SKaiNET-labs` — experimental exporters and incubator projects
- **Hugging Face models:** 2 public quantized models under `SKaiNET-developers` — `Qwen3-1.7B-FITQ-3bit` and `Qwen3-1.7B-FITQ-4bit` (SafeTensors, Apache 2.0).
- **In-browser SKaiNET-powered docs search:** `skainet-docs-ui` paired with `SKaiNET-rag/site-search` (`@skainet/antora-site-search`) runs client-side hybrid search (BM25 + 256-d SKaiNET `skainet-hrp-v1` vectors) inside the visitor's browser via a ~155 KB compressed Kotlin/Wasm engine, lazy-loaded only when the search box is first used.

---

## Public snapshot (as of December 2026)

Point-in-time figures recorded on 28 December 2026; verify live before publication:

- **22** public repositories in the `SKaiNET-developers` GitHub organisation
- **60** GitHub stars on `SKaiNET-developers/SKaiNET`
- **19** forks on `SKaiNET-developers/SKaiNET`
- **14** GitHub contributors listed on `SKaiNET-developers/SKaiNET` (including automated/bot accounts)

---

## Official links

- **Website:** https://skainet.sk
- **Documentation:** https://skainet-developers.github.io/SKaiNET/
- **GitHub organisation:** https://github.com/SKaiNET-developers
- **Core repository:** https://github.com/SKaiNET-developers/SKaiNET
- **Live examples:** https://examples.skainet.sk/
- **Hugging Face:** https://huggingface.co/SKaiNET-developers
