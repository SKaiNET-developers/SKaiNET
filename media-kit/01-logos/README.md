# SKaiNET logo pack

Draft for review. Nothing here has been published.

## Files

| File | Size | Format | Use |
|---|---|---|---|
| `skainet-logo-light-bg.png` | 2317×834 | PNG, transparent | Original horizontal lockup, unchanged copy of the repo logo. Black wordmark, for white and light backgrounds. |
| `skainet-logo-dark-bg.png` | 2317×834 | PNG, transparent | Lockup for dark backgrounds. Only the black wordmark ("SK", "NET") was recoloured to white (#FFFFFF). Symbol and red "ai" are unchanged, and the alpha channel is identical to the original. |
| `skainet-symbol.png` | 869×794 | PNG, transparent | Original symbol only, unchanged copy of the website logo/favicon. For app icons, avatars, favicons and small spaces. |
| `skainet-logo-mono-black.png` | 2317×834 | PNG, transparent, pure black | One-colour printing, light sponsor walls and slides. |
| `skainet-logo-mono-white.png` | 2317×834 | PNG, transparent, pure white | One-colour use on dark or coloured backgrounds, dark sponsor walls and slides. |
| `skainet-symbol.svg` | 869×794 viewBox | SVG, traced | Scalable symbol. |
| `skainet-logo-light-bg.svg` | 2317×834 viewBox | SVG, traced | Scalable lockup with black wordmark. |
| `skainet-logo-dark-bg.svg` | 2317×834 viewBox | SVG, traced | Scalable lockup with white wordmark. |
| `logo-pack-preview.png` | 1800×2200 | PNG | Contact sheet of all variants on white and dark (#111827), with an SVG-vs-PNG comparison. |

## Sources

- Lockup: https://github.com/SKaiNET-developers/SKaiNET/blob/develop/docs/modules/ROOT/images/SKaiNET-logo.png
- Symbol: https://skainet.sk/assets/neuroskai-logo-C7b7Oq_O.png (identical file to https://skainet.sk/favicon.png)

## Colours

| Element | Hex | RGB |
|---|---|---|
| Red (ring, right node, "ai") | `#C33A32` | 195, 58, 50 |
| Dark grey (nodes, bars) | `#3B403C` | 59, 64, 60 |
| Wordmark, light version | `#000000` | 0, 0, 0 |
| Wordmark, dark version | `#FFFFFF` | 255, 255, 255 |

The original PNGs also have a soft black drop shadow behind the symbol (and a very faint one behind the wordmark). It is kept in the colour PNGs. It was removed from the monochrome PNGs so they stay clean one-colour artwork, and it is not in the SVGs.

**Red difference:** the logo red is `#C33A32`. The website and docs UI use a brighter red, `#DC2626` (CSS `hsl(0 72% 51%)`). Use the logo red for the logo itself. Whether `#C33A32` or `#DC2626` becomes the official brand red is a decision for Michal.

## Clear space

Keep free space around the logo of at least the diameter of the dot above the "i". In the full-size lockup that dot is about 52 px, roughly 1/14 of the lockup's artwork width. Scale this with the logo. Don't put text, other logos or image edges inside that space.

## Minimum size

- Lockup (PNG or SVG): at least 120 px wide on screen, or 30 mm wide in print. Below that the wordmark gets hard to read.
- Symbol: at least 24 px on screen, or 8 mm in print. Use the symbol, not the lockup, for favicons and small avatars.

These are suggested starting values, not official rules.

## Usage

- Don't stretch, rotate, recolour or add effects to the logo.
- Use the light-background version on white or light backgrounds and the dark-background version on dark backgrounds. On mid-tone or busy photos, use the mono version that gives the best contrast, or place the logo on a solid tile.
- Prefer SVG when the logo is scaled up (banners, posters, slides).

## About the SVGs

No vector source was found in the SKaiNET repositories, so the SVGs were traced from the PNGs with potrace 1.16. Each colour was separated first (red, dark grey, black wordmark), traced, and then combined. Rendered back to PNG and compared with the originals, the shapes, letter forms and colours match closely, with clean curves and no visible artefacts.

Limits:
- They are traces, not the original design files. Curves are fitted to pixels, so at very large sizes tiny differences from a native vector are possible.
- The drop shadow behind the symbol is not included.
- It is still worth asking Michal for the original vector logo (SVG, AI, Figma or similar), especially for print.

## Name note

The project's FAQ.md describes "SKaiNET" as a working project name, "not a commercial brand", which may change if a naming conflict arises. Worth confirming with Michal before the logo pack is published.
