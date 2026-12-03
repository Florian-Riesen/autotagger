"""Phase 3a check: our log-mel frames vs Essentia's, from the reference audio.

Run with the Windows venv:
    .\\.venv\\Scripts\\python.exe tools\\reference\\check_mel.py [testdata\\reference]
Pass criterion: max |diff| <= 1e-4 on every track.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from essentia_autotagger.features import log_mel_frames

ROOT = Path(__file__).resolve().parents[2]  # repo root

TOLERANCE = 1e-4


def main() -> int:
    ref_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "testdata/reference"
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    worst = 0.0
    ok = True
    for tid in sorted(manifest):
        audio = np.load(ref_dir / tid / "audio.npy")
        ref = np.load(ref_dir / tid / "mel.npy")
        t0 = time.perf_counter()
        mel = log_mel_frames(audio)
        dt = time.perf_counter() - t0
        if mel.shape != ref.shape:
            print(f"{tid}: SHAPE MISMATCH ours={mel.shape} ref={ref.shape}")
            ok = False
            continue
        diff = np.abs(mel.astype(np.float64) - ref)
        worst = max(worst, float(diff.max()))
        status = "ok" if diff.max() <= TOLERANCE else "FAIL"
        ok &= status == "ok"
        print(
            f"{tid}: frames={ref.shape[0]:6d} max={diff.max():.2e} mean={diff.mean():.2e} "
            f"p99.9={np.quantile(diff, 0.999):.2e} argmax={np.unravel_index(diff.argmax(), diff.shape)} "
            f"{dt * 1000:6.0f} ms {status}"
        )
    print(f"worst max |diff| = {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
