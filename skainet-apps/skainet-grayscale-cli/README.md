# SKaiNET grayscale CLI

Convert one image to an 8-bit, single-channel PNG on the CPU. The output keeps
the input dimensions. Transparent pixels are blended over white.

## Run

From the repository root, build the launcher with a configured SKaiNET development environment.
See [Build from source](../../docs/modules/ROOT/pages/contributing/build-from-source.adoc).
The repository build also needs the Android SDK location even for this JVM app.

```sh
./gradlew :skainet-apps:skainet-grayscale-cli:installDist
cli=./skainet-apps/skainet-grayscale-cli/build/install/skainet-grayscale-cli/bin/skainet-grayscale-cli
"$cli" "input photo.jpg" "gray.png"
```

Choose a new output path ending in `.png` in an existing directory.
Java ImageIO decodes the input, including JPEG and PNG.
Use `--help` for the syntax. Exit codes are 0 for success, 1 for file or image errors
and 2 for invalid arguments.

## Migrating from the previous CLI

The named form `--input photo.jpg --output gray.png` and its `-i` and `-o`
aliases still work. Both paths are now required. The CLI no longer generates
output names or accepts directories. Run it once per image.
The previous batch, model selection, backend selection, verbose logging and
HLO export options have been removed.

## How it works

The [six-pixel tutorial](../../docs/modules/ROOT/pages/tutorials/grayscale-getting-started.adoc)
shows the same 1×1 convolution. The image helpers composite over white before the
`Rgb2GrayScale` model runs and round its output to the nearest byte.
Blending before filtering can shift a value near a rounding boundary by one
gray level compared with blending after filtering.
It processes one row at a time because no neighboring pixels contribute.
ImageIO still holds the decoded image and output in memory.

## Test

```sh
./gradlew :skainet-apps:skainet-grayscale-cli:test
```

The tests generate their own inputs and cover the tutorial pixels, transparency,
rounding, JPEG decoding, invalid input and existing output protection.
