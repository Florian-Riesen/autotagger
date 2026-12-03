"""Phase 3b check: our mel -> patches -> ORT, vs Essentia's embeddings/activations.

Run with the Windows venv:
    .\\.venv\\Scripts\\python.exe tools\\reference\\check_inference.py [testdata\\reference] [models] [threads]
Pass criterion: identical top-3 genres, and mean-activation diff <= 1e-3
(genres and moods) on every track.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from essentia_autotagger.features import log_mel_frames
from essentia_autotagger.inference import Models

ROOT = Path(__file__).resolve().parents[2]  # repo root

TOLERANCE = 1e-3


def top(act: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(act.mean(0))[::-1][:k]]


def main() -> int:
    ref_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "testdata/reference"
    model_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models"
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    models = Models(model_dir, threads=threads)
    print(f"sessions loaded in {time.perf_counter() - t0:.2f} s (threads={threads})")
    ok = True
    total = 0.0
    for tid in sorted(manifest):
        d = ref_dir / tid
        mel = log_mel_frames(np.load(d / "audio.npy"))
        ref_emb, ref_g, ref_m = (np.load(d / f) for f in ("emb.npy", "genre_act.npy", "mood_act.npy"))
        t0 = time.perf_counter()
        out = models.run_effnet(mel)
        mood = models.run_mood(out.embeddings)
        dt = time.perf_counter() - t0
        total += dt
        if out.genres.shape != ref_g.shape or mood.shape != ref_m.shape:
            print(
                f"{tid}: SHAPE MISMATCH genres {out.genres.shape} vs {ref_g.shape}, moods {mood.shape} vs {ref_m.shape}"
            )
            ok = False
            continue
        emb_diff = np.abs(out.embeddings - ref_emb).max()
        g_mean = np.abs(out.genres.mean(0) - ref_g.mean(0)).max()
        m_mean = np.abs(mood.mean(0) - ref_m.mean(0)).max()
        g_patch = np.abs(out.genres - ref_g).max()
        same3 = top(out.genres, 3) == top(ref_g, 3)
        same_m3 = top(mood, 3) == top(ref_m, 3)
        good = same3 and g_mean <= TOLERANCE and m_mean <= TOLERANCE
        ok &= good
        print(
            f"{tid}: patches={out.genres.shape[0]:3d} emb max={emb_diff:.1e} genre patch max={g_patch:.1e} "
            f"mean={g_mean:.1e} mood mean={m_mean:.1e} top3 genre={same3} mood={same_m3} "
            f"{dt:5.2f} s {'ok' if good else 'FAIL'}"
        )
    print(f"total inference {total:.1f} s -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
