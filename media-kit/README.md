# SKaiNET Media Kit

> **Draft · not yet approved by the maintainers.** Nothing in this kit has been pushed, sent, or published.

Prepared for Michal Harakal as a review pack for SKaiNET, the open-source Kotlin Multiplatform framework for on-device AI. Each step is in its own folder. Review and approve with Michal before any public use.

## Contents

| Folder | What it contains | Main files |
|---|---|---|
| [`01-logos/`](01-logos/) | Logo pack: light and dark lockups, symbol, mono black and white, traced SVGs, usage notes | `skainet-logo-light-bg.png`, `skainet-logo-dark-bg.png`, `skainet-symbol.png`, SVG versions, `README.md` |
| [`02-brand-sheet/`](02-brand-sheet/) | One-page brand sheet: logo variants, tagline, colours, type, logo rules | `skainet-brand-sheet.pdf`, `.png`, `.html` |
| [`03-descriptions/`](03-descriptions/) | Ready-to-use descriptions: one sentence, one paragraph, and a one-page overview | `descriptions.md`, `skainet-one-page-overview.pdf` |
| [`04-fact-sheet/`](04-fact-sheet/) | Fact sheet: licence, beta status, platforms, capabilities, ecosystem, links | `fact-sheet.md`, `skainet-fact-sheet.pdf` |
| [`05-visuals/`](05-visuals/) | Curated diagrams, screenshots and benchmark charts, with sources and captions | `README.md`, `visuals-contact-sheet.png` |
| [`06-talks-links-contact/`](06-talks-links-contact/) | Recorded talks and videos, upcoming talks, official links, contact channels | `talks-links-contact.md`, `skainet-talks-links-contact.pdf` |
| [`07-social-templates/`](07-social-templates/) | Editable social templates: dark and light 1200×630 cards, 1500×500 header, two 1080×1080 squares | `README.md`, `social-templates-preview.png`, `src/` |

## How to use the kit

- **Press or blog:** start with the one-paragraph description in `03-descriptions/`, the fact sheet, and a diagram or screenshot from `05-visuals/`. Use the light 1200×630 card when a link image is needed.
- **Conference or talk:** use the talks list in `06-talks-links-contact/`, the architecture or ecosystem diagram, and the light talk square as a starting layout.
- **Social post:** use the dark banner or one of the square templates. Edit the HTML in `07-social-templates/src/` and re-render as described in that folder’s README.
- **Logo:** use `skainet-logo-light-bg` on light backgrounds and `skainet-logo-dark-bg` on dark backgrounds. Do not recolour the logo. Prefer SVG when scaling up.
- **Colours and type:** UI red `#DC2626`, logo red `#C33A32`, dark background `#0A0B0D`, light background `#FAFAFA`. Headings Orbitron, body Inter, code Fira Code.

## Checklist for Michal before publishing

1. **Logo and red.** Confirm the logo pack, including the traced SVGs, and whether the official brand red is the logo red `#C33A32` or the UI red `#DC2626`. An original vector logo would be better than the traces if one exists.
2. **Tagline.** Confirm “Deep learning framework for Kotlin Multiplatform”, used on the brand sheet and the social templates.
3. **Working-name note.** The FAQ describes “SKaiNET” as a working project name, not a commercial brand. Decide whether that note belongs in public kit materials.
4. **Snapshot stats.** Star, fork, repository and contributor counts in the fact sheet are a 28 December 2026 snapshot. Refresh them before publishing, or drop the dated counts.
5. **Press email.** No dedicated SKaiNET press or media email is published. Confirm the preferred press or speaking contact. `contact@harakal.de` appears on Michal’s personal imprint and is not labelled for press.
6. **Pre-beta screenshot badges.** `kernel-race-android.png` shows `SKaiNET 0.39.1`, and `semantic-emoji-filter.png` shows `SKaiNET 0.61.0`. Decide whether to recapture them on `1.0.0-beta01` or later.
7. **Other visual notes.** The Tiny Transformer screenshot uses German sample text, and the host-vs-board benchmark chart has a small x-axis label overlap in the upstream image.
8. **Talk listing.** Confirm whether the unrecorded 2026 ML Conference and VibeKode talks should be presented as SKaiNET talks, and recheck upcoming dates on https://harakal.de/talks before publishing.
