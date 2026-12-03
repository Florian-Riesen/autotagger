from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from essentia_autotagger.inference import EFFNET_FILE, MOOD_FILE, Models, make_patches, n_patches

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "testdata" / "reference"
MODEL_DIR = ROOT / "models"
HAVE_MODELS = (MODEL_DIR / EFFNET_FILE).is_file() and (MODEL_DIR / MOOD_FILE).is_file()


@pytest.mark.parametrize(
    ("frames", "expected"),
    [(0, 0), (127, 0), (128, 1), (189, 1), (190, 2), (18_751, 301), (13_579, 217), (1_984, 30)],
)
def test_patch_count(frames: int, expected: int) -> None:
    assert n_patches(frames) == expected


def test_make_patches_matches_naive_slicing() -> None:
    mel = np.random.default_rng(0).standard_normal((500, 96)).astype(np.float32)
    patches = make_patches(mel)
    assert patches.shape == (n_patches(500), 128, 96)
    assert patches.flags.c_contiguous
    for i, patch in enumerate(patches):
        np.testing.assert_array_equal(patch, mel[i * 62 : i * 62 + 128])


def test_make_patches_too_short() -> None:
    assert make_patches(np.zeros((100, 96), dtype=np.float32)).shape == (0, 128, 96)


@pytest.mark.skipif(not HAVE_MODELS, reason="ONNX models not present")
def test_models_handle_zero_patches() -> None:
    models = Models(MODEL_DIR, threads=1)
    out = models.run_effnet(np.zeros((50, 96), dtype=np.float32))
    assert out.embeddings.shape == (0, 1280)
    assert out.genres.shape == (0, 400)
    assert models.run_mood(out.embeddings).shape == (0, 56)


@pytest.mark.skipif(
    not (HAVE_MODELS and (REF_DIR / "manifest.json").exists()), reason="models or reference data not present"
)
def test_matches_essentia_reference() -> None:
    models = Models(MODEL_DIR, threads=1)
    manifest = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
    tid = min(manifest, key=lambda t: manifest[t]["patches"])  # the shortest track keeps this fast
    mel = np.load(REF_DIR / tid / "mel.npy")
    out = models.run_effnet(mel)
    mood = models.run_mood(out.embeddings)
    np.testing.assert_allclose(out.embeddings, np.load(REF_DIR / tid / "emb.npy"), atol=1e-4)
    np.testing.assert_allclose(out.genres, np.load(REF_DIR / tid / "genre_act.npy"), atol=1e-4)
    np.testing.assert_allclose(mood, np.load(REF_DIR / tid / "mood_act.npy"), atol=1e-4)
