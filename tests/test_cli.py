"""Tests for CLI argument handling and the percent->fraction conversion."""

import pytest

from essentia_autotagger import cli
from essentia_autotagger.config import Config


def _cfg(tmp_path, extra):
    # Point --config at a non-existent file so no real user config leaks in.
    args = cli._build_run_parser().parse_args(["--config", str(tmp_path / "none.toml"), *extra])
    return cli._config_from_args(args)


def test_threshold_percent_to_fraction(tmp_path):
    cfg = _cfg(tmp_path, ["--genre-threshold", "15", "--mood-threshold", "0.5"])
    assert cfg.genre_threshold == pytest.approx(0.15)
    assert cfg.mood_threshold == pytest.approx(0.005)


def test_omitted_flags_keep_defaults(tmp_path):
    cfg = _cfg(tmp_path, [])
    defaults = Config()
    assert cfg.genre_threshold == defaults.genre_threshold
    assert cfg.mood_threshold == defaults.mood_threshold
    assert cfg.top_n_genres == defaults.top_n_genres
    assert cfg.enable_genres and cfg.enable_moods
    assert cfg.dry_run is False


def test_disable_moods(tmp_path):
    cfg = _cfg(tmp_path, ["--no-moods"])
    assert cfg.enable_moods is False
    assert cfg.enable_genres is True


def test_behaviour_flags(tmp_path):
    cfg = _cfg(tmp_path, ["--overwrite", "--leaf-only", "--dry-run", "--top-genres", "5"])
    assert cfg.overwrite_existing is True
    assert cfg.leaf_only is True
    assert cfg.dry_run is True
    assert cfg.top_n_genres == 5


def test_output_caps_and_report(tmp_path):
    cfg = _cfg(tmp_path, ["--top-genres", "5", "--max-genres", "2", "--max-moods", "4", "--report", "out.json"])
    assert cfg.top_n_genres == 5
    assert cfg.max_genres == 2
    assert cfg.max_moods == 4
    assert cfg.report == "out.json"


def test_version_flag(capsys):
    rc = cli.main(["--version"])
    assert rc == 0
    assert "essentia-autotagger" in capsys.readouterr().out
