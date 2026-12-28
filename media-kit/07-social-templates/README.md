# SKaiNET Media Kit — Step 7: Social Image Templates

> **Draft · not yet approved by the maintainers.**

Editable HTML sources are in `src/`. Rendered PNGs sit next to this README at the exact pixel sizes below.

## Templates

| File | Size | Theme | Use |
|---|---|---|---|
| `skainet-social-banner-dark-1200x630.png` | 1200×630 | Dark | Open Graph image, LinkedIn link preview, X card, GitHub social preview |
| `skainet-social-banner-light-1200x630.png` | 1200×630 | Light | Press, blog and conference card |
| `skainet-header-banner-1500x500.png` | 1500×500 | Dark | Profile, organisation or event header |
| `skainet-social-square-announcement-1080x1080.png` | 1080×1080 | Dark | Square release or announcement post |
| `skainet-social-square-talk-1080x1080.png` | 1080×1080 | Light | Square talk or event post |

Preview of all five: `social-templates-preview.png`.

## Copy on the templates

- Banners and header use the tagline **Deep learning framework for Kotlin Multiplatform**.
- Dark banner subtitle: “Build, train and run neural networks on-device.”
- Light banner subtitle: “Local AI, practical for developers — simple to build with, multiplatform by design.”
- Platform line: JVM · Android · iOS · macOS · Linux · Wasm · WASI.
- Announcement square: **SKaiNET 1.0.0-beta01**, “On-device AI for Kotlin Multiplatform”, MIT Licence, skainet.sk.
- Talk square: **LLVM Social Darmstadt · 27 Jan 2027**, “From Kotlin to IREE: Model as Code with MLIR and StableHLO”, Michal Harakal, TU Darmstadt, Darmstadt, Germany.

The templates themselves do not carry the draft footer, so an approved version can be posted as rendered. The preview sheet does carry “Draft · not yet approved by the maintainers”.

## Edit and re-render

Change the text in the matching file under `src/`, then render that file at its pixel size. Example for the dark banner:

```bash
cd /workspace/skainet-media-kit-v1/07-social-templates
google-chrome --headless=new --no-sandbox --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=1 --window-size=1200,630 \
  --screenshot="$PWD/skainet-social-banner-dark-1200x630.png" \
  "file://$PWD/src/skainet-social-banner-dark-1200x630.html"
```

Use the width and height from the filename for the other templates: `1200,630`, `1500,500`, or `1080,1080`.

Logo paths in the HTML are relative (`../../01-logos/`), so keep `src/` inside this folder.
