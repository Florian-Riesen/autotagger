"""Tests for config loading and override precedence."""

from essentia_autotagger.config import Config, apply_overrides, load_config


def test_defaults():
    cfg = Config()
    assert cfg.enable_genres and cfg.enable_moods
    assert cfg.top_n_genres == 3
    assert cfg.max_genres == 5
    assert cfg.max_moods == 3
    assert cfg.dry_run is False


def test_load_toml_table(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[tagger]\ntop_n_genres = 5\ngenre_threshold = 0.3\nleaf_only = true\ndry_run = true\n")
    cfg = load_config(path)
    assert cfg.top_n_genres == 5
    assert cfg.genre_threshold == 0.3
    assert cfg.leaf_only is True
    assert cfg.dry_run is True
    # untouched keys keep defaults
    assert cfg.max_moods == 3


def test_load_lists_and_genre_map(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[tagger]\n"
        'exclude_genres = ["Non-Music", "Field Recording"]\n'
        "max_genres = 2\n"
        "[tagger.genre_map]\n"
        '"Hip Hop" = "Hip-Hop"\n'
    )
    cfg = load_config(path)
    assert cfg.exclude_genres == ["Non-Music", "Field Recording"]
    assert cfg.max_genres == 2
    assert cfg.genre_map == {"Hip Hop": "Hip-Hop"}


def test_load_toml_flat(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("workers = 4\n")
    cfg = load_config(path)
    assert cfg.workers == 4


def test_overrides_only_apply_non_none():
    cfg = Config(top_n_genres=3, workers=2)
    apply_overrides(cfg, {"top_n_genres": 7, "workers": None})
    assert cfg.top_n_genres == 7
    assert cfg.workers == 2  # None override ignored


def test_resolved_workers_auto():
    cfg = Config(workers=0)
    assert cfg.resolved_workers() >= 1


def test_max_seconds_zero_means_unlimited():
    assert Config(max_audio_duration=0).max_seconds() is None
    assert Config(max_audio_duration=120).max_seconds() == 120
