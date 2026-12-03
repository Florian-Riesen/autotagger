from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from essentia_autotagger.features import N_BANDS, log_mel_frames, mel_filterbank, n_frames

REF_DIR = Path(__file__).resolve().parents[1] / "testdata" / "reference"


@pytest.mark.parametrize(
    ("n", "expected"),
    [(0, 0), (1, 2), (256, 2), (257, 3), (512, 3), (4_800_000, 18_751), (3_475_889, 13_579)],
)
def test_frame_count_matches_essentia_framecutter(n: int, expected: int) -> None:
    assert n_frames(n) == expected


def test_filterbank_is_unit_area_triangles() -> None:
    fb = mel_filterbank()
    assert fb.shape == (257, N_BANDS)
    assert (fb >= 0).all()
    assert (fb.sum(axis=0) > 0).all()
    # unit_tri: weights * bin width (31.25 Hz) integrate to ~1 per band.
    assert np.allclose(fb.sum(axis=0) * 31.25, 1.0, atol=0.15)


def test_shapes_and_silence() -> None:
    assert log_mel_frames(np.zeros(0, dtype=np.float32)).shape == (0, N_BANDS)
    mel = log_mel_frames(np.zeros(16000, dtype=np.float32))
    assert mel.shape == (n_frames(16000), N_BANDS)
    assert mel.dtype == np.float32
    assert not mel.any()


@pytest.mark.skipif(not (REF_DIR / "manifest.json").exists(), reason="reference data not present")
def test_matches_essentia_reference() -> None:
    manifest = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
    for tid in manifest:
        ref = np.load(REF_DIR / tid / "mel.npy")
        mel = log_mel_frames(np.load(REF_DIR / tid / "audio.npy"))
        assert mel.shape == ref.shape, tid
        assert np.abs(mel - ref).max() <= 1e-4, tid
