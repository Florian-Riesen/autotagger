"""The tkinter window: settings mapping, persistence, and real runs driven programmatically."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import pytest
from mutagen.flac import FLAC

from essentia_autotagger import gui, paths
from essentia_autotagger.config import Config

tk = pytest.importorskip("tkinter")
MODEL_DIR = paths.bundled_model_dir()
needs_models = pytest.mark.skipif(MODEL_DIR is None, reason="bundled models not present")


@pytest.fixture(scope="module")
def tk_root():
    # One Tcl interpreter for the whole module: creating many tk.Tk() instances
    # in one process intermittently fails on Windows ("couldn't read init.tcl").
    try:
        root = tk.Tk()
    except tk.TclError as exc:  # no display
        pytest.skip(f"Tk not available: {exc}")
    root.withdraw()
    yield root
    with contextlib.suppress(tk.TclError):
        root.destroy()


@pytest.fixture
def app(tk_root, tmp_path):
    window = tk.Toplevel(tk_root)
    window.withdraw()
    application = gui.App(window, settings_file=tmp_path / "gui_settings.json")
    yield application
    application.close()
    with contextlib.suppress(tk.TclError):
        window.destroy()


def _flac(path: Path, seconds: float) -> Path:
    from test_analysis import _flac as make

    return make(path, seconds)


def test_settings_roundtrip(tmp_path: Path) -> None:
    cfg = Config(
        recursive=False,
        dry_run=False,
        overwrite_existing=True,
        join_values=True,
        top_n_genres=5,
        genre_threshold=0.2,
        max_genres=2,
        leaf_only=True,
        exclude_genres=["Pop"],
        enable_moods=False,
        mood_threshold=0.01,
        max_moods=1,
        exclude_moods=["dark"],
    )
    gui.save_settings(cfg, tmp_path / "s.json")
    loaded = gui.load_settings(Config(), tmp_path / "s.json")
    for key in gui.GUI_FIELDS:
        assert getattr(loaded, key) == getattr(cfg, key), key


def test_load_settings_ignores_bad_or_missing(tmp_path: Path) -> None:
    assert gui.load_settings(Config(), tmp_path / "missing.json") == Config()
    bad = tmp_path / "bad.json"
    bad.write_text('{"max_genres": "lots", "dry_run": 1, "exclude_genres": [3], "workers": 99}', encoding="utf-8")
    assert gui.load_settings(Config(), bad) == Config()


def test_defaults_start_in_preview_mode(app) -> None:
    cfg = app.config_from_widgets()
    assert cfg.dry_run is True
    assert cfg.recursive is True and cfg.join_values is False and cfg.overwrite_existing is False


def test_widgets_map_to_config(app) -> None:
    app.v["genre_threshold"].set("20")
    app.v["mood_threshold"].set("0,7")  # decimal comma accepted
    app.v["max_genres"].set("2")
    app.v["exclude_genres"].set("Pop, Schlager; Rock")
    app.v["recursive"].set(False)
    cfg = app.config_from_widgets()
    assert cfg.genre_threshold == pytest.approx(0.20)
    assert cfg.mood_threshold == pytest.approx(0.007)
    assert cfg.max_genres == 2
    assert cfg.exclude_genres == ["Pop", "Schlager", "Rock"]
    assert cfg.recursive is False


@pytest.mark.parametrize(("key", "value"), [("max_genres", "x"), ("genre_threshold", "150"), ("top_n_genres", "0")])
def test_invalid_input_rejected(app, key: str, value: str) -> None:
    app.v[key].set(value)
    with pytest.raises(ValueError):
        app.config_from_widgets()


def test_both_outputs_disabled_rejected(app) -> None:
    app.v["enable_genres"].set(False)
    app.v["enable_moods"].set(False)
    with pytest.raises(ValueError):
        app.config_from_widgets()


def _run_to_completion(app, timeout: float = 120.0) -> None:
    assert app._start(confirm=False)
    deadline = time.monotonic() + timeout
    while app.worker is not None:
        assert time.monotonic() < deadline, "run did not finish"
        app.root.update()
        time.sleep(0.02)


def _log_text(app) -> str:
    return app.log_box.get("1.0", "end")


@needs_models
def test_preview_run_changes_nothing(app, tmp_path: Path) -> None:
    music = tmp_path / "music"
    (music / "sub").mkdir(parents=True)
    a = _flac(music / "a.flac", 4.0)
    b = _flac(music / "sub" / "b.flac", 4.0)
    app._add_target(music)
    app.v["recursive"].set(False)
    _run_to_completion(app)
    assert app.last_counters is not None and app.last_counters.processed == 1  # subfolder excluded
    assert "Done." in _log_text(app) and app.status.get().startswith("Done:")
    assert "genre" not in FLAC(a) and "genre" not in FLAC(b)
    assert (tmp_path / "gui_settings.json").is_file()  # settings remembered on Start


@needs_models
def test_write_run_with_joined_values(app, tmp_path: Path) -> None:
    files = [_flac(tmp_path / f"t{i}.flac", 4.0) for i in range(2)]
    for f in files:
        app._add_target(f)
    app.v["dry_run"].set(False)
    app.v["join_values"].set(True)
    app.v["max_moods"].set("2")
    _run_to_completion(app)
    assert app.last_counters.written == 2 and app.last_counters.errors == 0
    for f in files:
        tags = FLAC(f)
        assert len(tags["genre"]) == 1 and len(tags["mood"]) == 1
        assert tags["mood"][0].count("; ") <= 1  # at most 2 moods, joined
    assert int(app.progress["value"]) == 2


def test_about_dialog_has_legal_notices(app) -> None:
    text = gui.about_text()
    for needed in ("GNU General Public License", "NO WARRANTY", "CC BY-NC-SA 4.0", "Source code:"):
        assert needed in text
    win = app.show_about()
    win.update()
    labels = [w for w in win.winfo_children()[0].winfo_children() if isinstance(w, tk.ttk.Label)]
    assert any("Autotagger" in str(w.cget("text")) for w in labels)
    win.destroy()


def test_licenses_dir_found_after_collect() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "packaging" / "collect_licenses.py")], check=True, capture_output=True)
    lic = paths.licenses_dir()
    assert lic is not None
    for rel in (
        "NOTICE.md",
        "THIRD-PARTY-NOTICES.md",
        "SOURCE.txt",
        "texts/GPL-3.0.txt",
        "packages/mutagen-COPYING.txt",
    ):
        assert (lic / rel).is_file(), rel
