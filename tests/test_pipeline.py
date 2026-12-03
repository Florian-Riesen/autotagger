"""Unit tests for pipeline._to_values and the JSON report writer."""

import json
from pathlib import Path

from essentia_autotagger import pipeline
from essentia_autotagger.analysis import Prediction
from essentia_autotagger.config import Config


def _prediction():
    return Prediction(
        genres=[("Rock---Alternative Rock", 0.5), ("Rock---Indie Rock", 0.3)],
        moods=[("happy", 0.10), ("dark", 0.05), ("calm", 0.02), ("warm", 0.01)],
    )


def test_genre_dedup_parent_plus_leaf():
    genres, _ = pipeline._to_values(_prediction(), Config())
    assert genres == ["Rock", "Alternative Rock", "Indie Rock"]


def test_leaf_only():
    genres, _ = pipeline._to_values(_prediction(), Config(leaf_only=True))
    assert genres == ["Alternative Rock", "Indie Rock"]


def test_max_moods_cap_and_titlecase():
    _, moods = pipeline._to_values(_prediction(), Config(max_moods=3))
    assert moods == ["Happy", "Dark", "Calm"]


def test_max_genres_cap():
    genres, _ = pipeline._to_values(_prediction(), Config(max_genres=2))
    assert genres == ["Rock", "Alternative Rock"]


def test_exclude_genres_and_moods_case_insensitive():
    cfg = Config(exclude_genres=["rock"], exclude_moods=["Dark"])
    genres, moods = pipeline._to_values(_prediction(), cfg)
    assert genres == ["Alternative Rock", "Indie Rock"]
    assert moods == ["Happy", "Calm", "Warm"]  # 'Dark' dropped before the cap


def test_genre_map_merges():
    cfg = Config(genre_map={"alternative rock": "Alt Rock", "indie rock": "Alt Rock"})
    genres, _ = pipeline._to_values(_prediction(), cfg)
    assert genres == ["Rock", "Alt Rock"]


def test_disabled_outputs_are_empty():
    genres, moods = pipeline._to_values(_prediction(), Config(enable_genres=False, enable_moods=False))
    assert genres == []
    assert moods == []


def test_write_report(tmp_path):
    records = [_prediction_record()]
    out = tmp_path / "sub" / "report.json"  # parent dir does not exist yet
    pipeline._write_report(out, records)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data[0]["path"].endswith("song.flac")
    assert data[0]["written_genres"] == ["Rock", "Alternative Rock"]
    assert data[0]["genres"][0] == {"label": "Rock---Alternative Rock", "confidence": 0.5}


def _prediction_record():
    return pipeline._record(
        Path("/music/song.flac"),
        _prediction(),
        ["Rock", "Alternative Rock"],
        ["Happy"],
    )


def test_join_separator_resolution():
    assert Config().resolved_join_separator() is None
    assert Config(join_values=True).resolved_join_separator() == "; "
    assert Config(join_values=True, join_separator=" / ").resolved_join_separator() == " / "


def test_join_values_needs_separator():
    import pytest

    with pytest.raises(ValueError):
        Config(join_values=True, join_separator="").validate()


def test_collect_files_recursive_toggle(tmp_path):
    (tmp_path / "sub").mkdir()
    for rel in ("a.mp3", "notes.txt", "sub/b.flac"):
        (tmp_path / rel).write_bytes(b"x")
    names = lambda files: sorted(p.name for p in files)  # noqa: E731
    assert names(pipeline.collect_files([tmp_path])) == ["a.mp3", "b.flac"]
    assert names(pipeline.collect_files([tmp_path], recursive=False)) == ["a.mp3"]
    # Explicitly given files are always included, recursive or not.
    assert names(pipeline.collect_files([tmp_path / "sub" / "b.flac"], recursive=False)) == ["b.flac"]
