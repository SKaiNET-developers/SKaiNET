#!/usr/bin/env python3
"""ONNX Runtime golden for the Silero VAD import gate (#1279).

Runs the pinned silero_vad.onnx over deterministic synthetic audio and records the speech
probability of every frame, with the [2, 1, 128] state carried across frames exactly like the
upstream streaming wrapper (64 samples of context prepended to each 512-sample frame at 16 kHz).

The Kotlin side (SileroVadImportParityTest) regenerates the identical samples from the same
LCG, imports the model through OnnxToComputeGraphImporter with `sr` pinned to 16000, and must
match these probabilities within 1e-4.

Pinned model: silero-vad v6.3, commit 63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01,
src/silero_vad/data/silero_vad.onnx,
sha256 f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31.

Usage:
    python3 generate_silero_vad_golden.py --model <silero_vad.onnx> \
        --out ../../..//skainet-io/skainet-io-onnx/src/jvmTest/resources/silero_vad_golden.txt

onnxruntime is a generation-time dependency only; neither the model nor ORT enter the build.
"""

import argparse


import numpy as np
import onnxruntime as ort

FRAME = 512
CONTEXT = 64
SR = 16000
CLIPS = [(1, 350), (2, 350), (3, 350)]  # (seed, frames) — 1050 consecutive frames in all


class Lcg:
    """Deterministic 31-bit LCG, reproduced bit-for-bit on the Kotlin side."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0x7FFFFFFF

    def next_sample(self) -> np.float32:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return np.float32(self.state / float(1 << 30) - 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])

    clips = []
    for seed, frames in CLIPS:
        rng = Lcg(seed)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros(CONTEXT, dtype=np.float32)
        probs = []
        for _ in range(frames):
            frame = np.array([rng.next_sample() for _ in range(FRAME)], dtype=np.float32)
            inp = np.concatenate([context, frame]).reshape(1, CONTEXT + FRAME)
            out, state = sess.run(
                None,
                {"input": inp, "state": state, "sr": np.array(SR, dtype=np.int64)},
            )
            probs.append(float(out[0, 0]))
            context = frame[-CONTEXT:]
        clips.append({"seed": seed, "frames": frames, "probs": probs})

    # Plain text so the Kotlin test needs no JSON dependency:
    #   header:  sr frame context
    #   per clip: "clip <seed> <frames>" then one probability per line (repr precision).
    with open(args.out, "w") as f:
        f.write(f"{SR} {FRAME} {CONTEXT}\n")
        for clip in clips:
            f.write(f"clip {clip['seed']} {clip['frames']}\n")
            for p in clip["probs"]:
                f.write(f"{p!r}\n")
    print(f"wrote {args.out}: {sum(c['frames'] for c in clips)} frames")


if __name__ == "__main__":
    main()
