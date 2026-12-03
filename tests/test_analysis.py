"""Phase 3d: the ONNX-backed analysis, model loading and pipeline integration."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
from mutagen.flac import FLAC

from essentia_autotagger import paths, pipeline
from essentia_autotagger.analysis import Prediction, analyze, predict_genres, predict_moods
from essentia_autotagger.config import Config
from essentia_autotagger.models import ModelBundle, load_bundle, missing_models

MODEL_DIR = paths.bundled_model_dir()
needs_models = pytest.mark.skipif(MODEL_DIR is None, reason="bundled models not present")


def _flac(path: Path, seconds: float, rate: int = 44100) -> Path:
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * rate)) / rate
    sig = 0.3 * np.sin(2 * np.pi * 110 * t) * (np.sin(2 * np.pi * 2 * t) > 0) + 0.05 * rng.standard_normal(t.size)
    pcm = (np.clip(np.stack([sig, sig]), -1, 1) * 32767).astype(np.int16)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("flac", rate=rate, layout="stereo")
        frame = av.AudioFrame.from_ndarray(pcm.T.reshape(1, -1).copy(), format="s16", layout="stereo")
        frame.sample_rate = rate
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return path


def _fake_bundle(genres: list[str] | None, moods: list[str] | None) -> ModelBundle:
    return ModelBundle(models=None, genre_labels=genres, mood_labels=moods)  # type: ignore[arg-type]


def test_predict_genres_top_n_threshold_and_fallback() -> None:
    bundle = _fake_bundle(["a", "b", "c", "d"], None)
    acts = np.array([[0.1, 0.6, 0.3, 0.2], [0.1, 0.4, 0.3, 0.0]], dtype=np.float32)  # mean .1 .5 .3 .1
    assert predict_genres(bundle, acts, top_n=2, threshold=0.15) == [
        ("b", pytest.approx(0.5)),
        ("c", pytest.approx(0.3)),
    ]
    # Nothing above the threshold: still the single best genre.
    assert [g for g, _ in predict_genres(bundle, acts, top_n=3, threshold=0.9)] == ["b"]


def test_predict_moods_threshold_sorted() -> None:
    bundle = _fake_bundle(None, ["x", "y", "z"])
    acts = np.array([[0.01, 0.2, 0.001]], dtype=np.float32)
    assert [m for m, _ in predict_moods(bundle, acts, threshold=0.005)] == ["y", "x"]


def test_resolve_model_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_MODEL_DIR, str(tmp_path / "env"))
    assert paths.resolve_model_dir(tmp_path / "cli") == tmp_path / "cli"
    assert paths.resolve_model_dir() == tmp_path / "env"
    monkeypatch.delenv(paths.ENV_MODEL_DIR)
    assert paths.resolve_model_dir() == (paths.bundled_model_dir() or paths.default_model_dir())


@needs_models
def test_bundled_models_complete() -> None:
    assert missing_models(MODEL_DIR) == []


@needs_models
def test_analyze_short_file_is_empty(tmp_path: Path) -> None:
    bundle = load_bundle(MODEL_DIR, threads=1)
    assert analyze(bundle, _flac(tmp_path / "short.flac", 1.0)) == Prediction()


@needs_models
def test_analyze_returns_genres_and_moods(tmp_path: Path) -> None:
    bundle = load_bundle(MODEL_DIR, threads=1)
    pred = analyze(bundle, _flac(tmp_path / "long.flac", 6.0))
    assert 1 <= len(pred.genres) <= 3
    assert all(0.0 <= c <= 1.0 for _, c in pred.genres + pred.moods)
    assert [c for _, c in pred.moods] == sorted((c for _, c in pred.moods), reverse=True)


@needs_models
def test_analyze_with_moods_disabled(tmp_path: Path) -> None:
    bundle = load_bundle(MODEL_DIR, enable_moods=False, threads=1)
    assert bundle.models.mood is None
    pred = analyze(bundle, _flac(tmp_path / "long.flac", 3.0))
    assert pred.genres and pred.moods == []


@needs_models
@pytest.mark.parametrize("n_long", [0, 1])
def test_pipeline_live_run_skips_short_files(tmp_path: Path, n_long: int) -> None:
    """n_long=0: one file, sequential path. n_long=1: two files, spawn worker pool."""
    short = _flac(tmp_path / "short.flac", 1.0)
    longs = [_flac(tmp_path / f"long{i}.flac", 4.0) for i in range(n_long)]
    counters = pipeline.run([tmp_path], Config(workers=2), model_dir=MODEL_DIR)
    assert counters.errors == 0
    assert counters.written == n_long
    assert "genre" not in FLAC(short) and "mood" not in FLAC(short)
    for path in longs:
        assert FLAC(path)["genre"]


@needs_models
@pytest.mark.parametrize("n_files", [1, 3])
def test_pipeline_progress_hook(tmp_path: Path, n_files: int) -> None:
    for i in range(n_files):
        _flac(tmp_path / f"t{i}.flac", 3.0)
    ticks: list[tuple[int, int]] = []
    hooks = pipeline.RunHooks(progress=lambda done, total: ticks.append((done, total)))
    counters = pipeline.run([tmp_path], Config(dry_run=True, workers=2), model_dir=MODEL_DIR, hooks=hooks)
    assert counters.processed == n_files and not counters.cancelled
    assert ticks[-1] == (n_files, n_files)
    assert [d for d, _ in ticks] == sorted(d for d, _ in ticks)


@needs_models
@pytest.mark.parametrize("n_files", [1, 3])
def test_pipeline_cancel_before_start(tmp_path: Path, n_files: int) -> None:
    import threading

    for i in range(n_files):
        _flac(tmp_path / f"t{i}.flac", 3.0)
    cancel = threading.Event()
    cancel.set()
    counters = pipeline.run([tmp_path], Config(workers=2), model_dir=MODEL_DIR, hooks=pipeline.RunHooks(cancel=cancel))
    assert counters.cancelled and counters.processed == 0 and counters.written == 0


@needs_models
def test_pipeline_cancel_midway_parallel(tmp_path: Path) -> None:
    import threading

    for i in range(6):
        _flac(tmp_path / f"t{i}.flac", 3.0)
    cancel = threading.Event()
    hooks = pipeline.RunHooks(progress=lambda done, total: cancel.set() if done >= 1 else None, cancel=cancel)
    counters = pipeline.run([tmp_path], Config(dry_run=True, workers=1), model_dir=MODEL_DIR, hooks=hooks)
    assert counters.cancelled
    assert 1 <= counters.processed < 6


def test_config_next_to_frozen_exe_is_searched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    monkeypatch.delenv(paths.ENV_CONFIG, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Autotagger.exe"))
    candidates = paths.candidate_config_paths()
    assert candidates[0] == tmp_path.resolve() / "config.toml"
