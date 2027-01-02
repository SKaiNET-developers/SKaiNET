# SKaiNET Media Kit — Step 5: Curated Visuals

> **Draft · not yet approved by the maintainers.**  
> All assets below are preserved at their original source resolution (or rendered directly from official vector SVGs). Do not upscale raster images beyond 100%.

---

## Folder Structure

- `diagrams/` — 4 official architecture, ecosystem, MLOps, and execution-context diagrams (vector `.svg` + crisp high-resolution `.png` exports where SVG source exists).
- `screenshots/` — 6 sharp, representative screenshots across Android, Desktop (JVM), and Browser (WebAssembly), including a live capture of SKaiNET's in-browser documentation search.
- `benchmarks/` — 2 measured performance charts from `SKaiNET-labs/tinyllama-arm`.
- `visuals-contact-sheet.png` — Visual index of all 12 curated visuals grouped by category.

---

## 1. Diagrams (`diagrams/`)

| File(s) | Format & Dimensions | Suggested One-Line Caption | Recommended Use | Source URL |
|---|---|---|---|---|
| `SKaiNET-architecture.svg`<br>`SKaiNET-architecture.png` | SVG (1680×964 viewBox)<br>PNG 2400×1376 | SKaiNET Core architecture: Kotlin DSL feeding eager execution, reverse-mode training, and graph export to StableHLO/MLIR. | Conference slides, technical press, architecture posts | https://github.com/SKaiNET-developers/SKaiNET/blob/develop/docs/modules/ROOT/images/SKaiNET-architecture.svg |
| `SKaiNET-ecosystem.svg`<br>`SKaiNET-ecosystem.png` | SVG (1680×1239 viewBox)<br>PNG 2400×1770 | SKaiNET ecosystem map connecting Core, transformers, IREE/embedded compilers, Labs, and Cartridge model packaging. | Conference slides, press overview, README | https://github.com/SKaiNET-developers/SKaiNET/blob/develop/docs/modules/ROOT/images/SKaiNET-ecosystem.svg |
| `skainet-mlops-ecosystem.png` | PNG 3360×2100 | Dark-theme lifecycle view ("From Model to On-Device Intelligence") mapping SKaiNET repositories across Explore, Validate, Develop, Package & Compile, and Deploy. | Keynote hero slide (dark theme), press feature, social post | https://github.com/SKaiNET-developers/.github/blob/main/profile/assets/skainet-mlops-ecosystem.png |
| `same-expression-four-contexts.svg`<br>`same-expression-four-contexts.png` | SVG (960×385 viewBox)<br>PNG 1920×770 | One Kotlin tensor expression (`a + b`) executing across four SKaiNET contexts: eager evaluation, training tape, StableHLO export, and symbolic shape recording. | Developer talks, blog posts, documentation | https://github.com/SKaiNET-developers/SKaiNET/blob/develop/docs/modules/ROOT/images/same-expression-four-contexts-light.svg |

---

## 2. Screenshots (`screenshots/`)

| File | Format & Dimensions | Suggested One-Line Caption | Recommended Use | Source URL |
|---|---|---|---|---|
| `vision-detections.png` | PNG 1080×720 | Vision Demo on Android: on-device YOLOv8n object detection compiled via IREE from a SKaiNET Cartridge (~57 ms/frame on Pixel 8a GPU). | Press article hero, conference slide, social post | https://github.com/SKaiNET-developers/SKaiNET-examples/blob/develop/VisionDemo/docs/screenshots/detections.png |
| `glove-embeddings.png` | PNG 1824×1424 | GloVe Embeddings Explorer on macOS (Compose Desktop): offline vector analogy (`king - man + woman ≈ queen`) running on SKaiNET. | Press article, README, social post | https://github.com/SKaiNET-developers/SKaiNET-examples/blob/develop/GloVeEmbeddings/docs/screenshots/glove.png |
| `semantic-emoji-filter.png` | PNG 1200×757 | Semantic Emoji Filter in the browser (Wasm SIMD128): live on-device sentence-embedding search ranking emoji as you type. | Web/Wasm demo post, conference slide | https://github.com/SKaiNET-developers/SKaiNET-examples/blob/develop/SemanticEmojiFilter/docs/screenshots/grid.png |
| `kernel-race-android.png` | PNG 1080×2400 | Kernel Race on Android: side-by-side on-device LLM inference comparing SKaiNET ARM NEON (44.7 tok/s) against scalar fallback (9.3 tok/s). | Mobile/performance slide, social post | https://github.com/SKaiNET-developers/SKaiNET-examples/blob/develop/KernelRace/docs/screenshots/split_race.png |
| `tiny-transformer-wasm.png` | PNG 1000×2279 | Tiny Transformer (KI-ENNA port) training a decoder-only transformer live in WebAssembly with an attention heatmap and loss curve. | Educational/AI talk, social post, README | https://github.com/SKaiNET-developers/SKaiNET-examples/blob/develop/TinyTransformer/docs/screenshots/wasm.png |
| `docs-search-live.png` | PNG 2880×1800 | Live SKaiNET documentation site running SKaiNET's own ~155 KB Kotlin/Wasm hybrid search engine (BM25 + `skainet-hrp-v1` embeddings) in the browser for query `GGUF`. | "Eating our own dog food" press callout, blog post, conference slide | https://skainet-developers.github.io/SKaiNET/ (captured 28 Dec 2026) |

---

## 3. Benchmarks (`benchmarks/`)

| File | Format & Dimensions | Suggested One-Line Caption | Recommended Use | Source URL |
|---|---|---|---|---|
| `tinyllama-arm-board-progression.png` | PNG 1800×1200 | TinyLlama-1.1B (GGUF Q4_K_M) decode progression on a 1.92 GB Synaptics Astra SL2619 (2× Cortex-A55, no swap): 51 → 8.1 → 5.4 s/token (9.4× faster). | Embedded/edge AI slide, technical press | https://github.com/SKaiNET-developers/SKaiNET-labs/blob/main/tinyllama-arm/docs/gallery/01-board-ledger-progression.png |
| `tinyllama-arm-host-vs-board.png` | PNG 2384×1589 | Measured TinyLlama-1.1B optimization tracks with separate yardsticks: Apple Silicon host (0.17 → 10.6 tok/s, 62× faster, 3.7× less RAM) and SL2619 board (OOM-killed → 0.185 tok/s). | Technical press, engineering blog, conference slide | https://github.com/SKaiNET-developers/SKaiNET-labs/blob/main/tinyllama-arm/docs/gallery/02-host-vs-board.png |

---

## Usage Guidelines & Maintainer Notes

- **Vector vs. Raster:** Prefer the `.svg` diagrams for print, keynote decks, and high-DPI web pages; use the 2400 px / 1920 px `.png` exports where SVG is not supported (e.g. X/LinkedIn, CMS uploads, Google Slides).
- **Benchmark framing:** Always keep the HOST (Apple Silicon) and BOARD (Synaptics Astra SL2619, 2× Cortex-A55, 1.92 GB RAM, no swap) numbers separate with their respective `llama.cpp` yardsticks (98.9 tok/s on host; 2.8 tok/s on board). Full methodology and tagged runs live in `SKaiNET-labs/tinyllama-arm`.
- **Items for maintainer review:**
  - `kernel-race-android.png` shows pre-beta version `SKaiNET 0.39.1` in the header and brief small-model output text; consider recapturing on `1.0.0-beta01+` if an updated version badge is preferred.
  - `semantic-emoji-filter.png` shows `SKaiNET 0.61.0` in its subtitle and `System 2: off (not built in)`.
  - `tiny-transformer-wasm.png` uses the German KI-ENNA sample corpus (`"Der Hund bellt laut"`); an English-toggle capture can be substituted if an English-only press pack is preferred.
  - `tinyllama-arm-host-vs-board.png` has a minor x-axis tick overlap (`100` vs. `llama.cpp host reference: 98.9`) in the upstream PNG.
  - Additional Qwen3-1.7B quantization evaluation tables exist in `SKaiNET-labs/fitq/results/qwen3-1.7b/report.pdf` (full 3-page PDF report, not included here as a standalone chart).
