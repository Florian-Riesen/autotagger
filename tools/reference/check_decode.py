"""Phase 3c check: our decode (PyAV + libsamplerate) vs Essentia's MonoLoader.

Run with the Windows venv:
    .\\.venv\\Scripts\\python.exe tools\\reference\\check_decode.py [testdata] [models]
Reports, per track: length difference, best alignment lag, waveform max/RMS
diff after alignment, and the effect on the final mean activations (via 3a+3b).
There is no hard waveform criterion; the end result is judged in 3e.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from essentia_autotagger.audio import load_audio
from essentia_autotagger.features import log_mel_frames
from essentia_autotagger.inference import Models

ROOT = Path(__file__).resolve().parents[2]  # repo root

MAX_LAG = 4000


def best_lag(ours: np.ndarray, ref: np.ndarray) -> int:
    """Lag L (samples, |L| <= MAX_LAG) maximising correlation of ours[i + L] with ref[i].

    Uses the loudest 8 s of the reference (per-second block energies) and an FFT
    cross-correlation, so it costs milliseconds.
    """
    seg = 16000 * 8
    n = min(ours.size, ref.size)
    if n < seg + 2 * MAX_LAG:
        seg = max(1024, n - 2 * MAX_LAG)
    if seg <= 0 or n < seg + 2 * MAX_LAG:
        return 0
    block = 16000
    usable = (n - seg - 2 * MAX_LAG) // block + 1
    energy = (ref[: usable * block].astype(np.float64) ** 2).reshape(usable, block).sum(1)
    start = int(np.argmax(energy)) * block + MAX_LAG
    r = ref[start : start + seg].astype(np.float64)
    o = ours[start - MAX_LAG : start + seg + MAX_LAG].astype(np.float64)
    size = 1 << int(np.ceil(np.log2(o.size + r.size)))
    corr = np.fft.irfft(np.fft.rfft(o, size) * np.conj(np.fft.rfft(r, size)), size)[: 2 * MAX_LAG + 1]
    return int(np.argmax(corr)) - MAX_LAG


def main() -> int:
    test_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "testdata"
    model_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models"
    ref_dir = test_dir / "reference"
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    models = Models(model_dir)
    worst_g = worst_m = 0.0
    all_top = True
    for tid in sorted(manifest):
        path = test_dir / "tracks" / manifest[tid]["file"]
        ref = np.load(ref_dir / tid / "audio.npy")
        t0 = time.perf_counter()
        ours = load_audio(path)
        dt = time.perf_counter() - t0
        lag = best_lag(ours, ref)
        a0, b0 = max(lag, 0), max(-lag, 0)
        n = min(ours.size - a0, ref.size - b0)
        d = ours[a0 : a0 + n].astype(np.float64) - ref[b0 : b0 + n]
        rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
        d0 = ours[: min(ours.size, ref.size)].astype(np.float64) - ref[: min(ours.size, ref.size)]

        out = models.run_effnet(log_mel_frames(ours))
        mood = models.run_mood(out.embeddings)
        ref_g, ref_m = np.load(ref_dir / tid / "genre_act.npy"), np.load(ref_dir / tid / "mood_act.npy")
        g = np.abs(out.genres.mean(0) - ref_g.mean(0)).max() if out.genres.size else np.nan
        m = np.abs(mood.mean(0) - ref_m.mean(0)).max() if mood.size else np.nan
        top = list(np.argsort(out.genres.mean(0))[::-1][:3]) == list(np.argsort(ref_g.mean(0))[::-1][:3])
        worst_g, worst_m, all_top = max(worst_g, g), max(worst_m, m), all_top and top
        print(
            f"{tid} {path.suffix:5s} len ours-ref={ours.size - ref.size:+6d} lag={lag:+5d} "
            f"unaligned rms={np.sqrt(np.mean(d0**2)) / rms_ref:.1e} aligned max={np.abs(d).max():.1e} "
            f"rms={np.sqrt(np.mean(d**2)) / rms_ref:.1e} (rel) | genre mean diff={g:.1e} mood={m:.1e} "
            f"top3={top} | decode {dt:.2f} s"
        )
    print(f"worst genre mean diff={worst_g:.2e}, mood={worst_m:.2e}, all top-3 same={all_top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
