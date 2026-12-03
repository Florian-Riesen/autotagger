"""Phase 1/2: convert the genre head to ONNX and check all ONNX models against Essentia.

Runs in the WSL `convert` env (TensorFlow 2.15 + tf2onnx + onnxruntime).
Usage: python convert_and_check.py MODELS_DIR REFERENCE_DIR UPSTREAM_MODEL_DIR

MODELS_DIR must already contain the published ONNX files (see fetch_models.sh);
the converted genre head is written there as genre_discogs400-discogs-effnet-1.onnx.
Comparisons use Essentia's own mel frames (mel.npy), so this checks patching and
the models only -- not our mel implementation (that is Phase 3).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

PATCH, HOP = 128, 62


def patches(mel: np.ndarray) -> np.ndarray:
    n = 1 + (len(mel) - PATCH) // HOP if len(mel) >= PATCH else 0
    return np.stack([mel[i * HOP : i * HOP + PATCH] for i in range(n)]).astype(np.float32)


def describe(sess: ort.InferenceSession, name: str) -> None:
    print(f"  {name}")
    for t in sess.get_inputs():
        print(f"    in : {t.name} {t.shape} {t.type}")
    for t in sess.get_outputs():
        print(f"    out: {t.name} {t.shape} {t.type}")


def main() -> None:
    models, ref, up_models = (Path(a) for a in sys.argv[1:4])
    genre_onnx = models / "genre_discogs400-discogs-effnet-1.onnx"
    if not genre_onnx.exists():
        subprocess.run(
            [sys.executable, "-m", "tf2onnx.convert",
             "--graphdef", str(up_models / "genre_discogs400-discogs-effnet-1.pb"),
             "--inputs", "serving_default_model_Placeholder:0",
             "--outputs", "PartitionedCall:0",
             "--opset", "17",
             "--output", str(genre_onnx)],
            check=True,
        )

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    eff = ort.InferenceSession(str(models / "discogs-effnet-bsdynamic-1.onnx"), opts)
    gen = ort.InferenceSession(str(genre_onnx), opts)
    mood = ort.InferenceSession(str(models / "mtg_jamendo_moodtheme-discogs-effnet-1.onnx"), opts)
    print("ONNX model I/O:")
    for s, n in ((eff, "effnet"), (gen, "genre"), (mood, "mood")):
        describe(s, n)

    manifest = json.loads((ref / "manifest.json").read_text(encoding="utf-8"))
    eff_in = eff.get_inputs()[0]
    eff_outs = [o.name for o in eff.get_outputs()]
    print("\nper-track max |diff| (effnet output chosen by best match):")
    for tid, info in manifest.items():
        d = ref / tid
        mel, emb_ref = np.load(d / "mel.npy"), np.load(d / "emb.npy")
        g_ref, m_ref = np.load(d / "genre_act.npy"), np.load(d / "mood_act.npy")

        x = patches(mel)
        if len(eff_in.shape) == 4:
            x = x[:, None, :, :]
        outs = eff.run(eff_outs, {eff_in.name: x})
        # pick the output whose shape matches the 1280-d embeddings
        cands = [(name, o) for name, o in zip(eff_outs, outs) if o.shape == emb_ref.shape]
        best_name, emb = min(cands, key=lambda c: np.abs(c[1] - emb_ref).max())

        g = gen.run(None, {gen.get_inputs()[0].name: emb_ref})[0]
        m = mood.run(None, {mood.get_inputs()[0].name: emb_ref})[0]
        g_full = gen.run(None, {gen.get_inputs()[0].name: emb})[0]

        top_ref = np.argsort(g_ref.mean(0))[::-1][:3]
        top_new = np.argsort(g_full.mean(0))[::-1][:3]
        print(
            f"  {tid} patches={len(x):3d} emb[{best_name}]={np.abs(emb - emb_ref).max():.2e} "
            f"genre={np.abs(g - g_ref).max():.2e} mood={np.abs(m - m_ref).max():.2e} "
            f"genre(onnx chain) mean-diff={np.abs(g_full.mean(0) - g_ref.mean(0)).max():.2e} "
            f"top3 same={list(top_ref) == list(top_new)}  {info['file'][:40]}"
        )


if __name__ == "__main__":
    main()
