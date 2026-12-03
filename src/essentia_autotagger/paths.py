"""Resolve the tool's per-user directories (models, config, logs).

The tagger runs on Linux/WSL (Essentia is Linux-only). There, ``platformdirs``
resolves the XDG base directories - honouring ``$XDG_DATA_HOME`` /
``$XDG_CONFIG_HOME`` / ``$XDG_STATE_HOME`` and falling back to ``~/.local/share``,
``~/.config`` and ``~/.local/state`` - each with a ``essentia-autotagger`` sub-folder
appended. So the models land in ``~/.local/share/essentia-autotagger/models``.

(``platformdirs`` resolves sensible locations on macOS/Windows too, which keeps
the pure-Python parts importable there, but end-to-end analysis still needs Linux.)

The model directory can be overridden (highest priority first) by an explicit
argument, the ``ESSENTIA_AUTOTAGGER_MODEL_DIR`` env var, then the default; the config
file likewise via ``ESSENTIA_AUTOTAGGER_CONFIG`` or a ``config.toml`` in the cwd.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import platformdirs

APP_NAME = "essentia-autotagger"
# No vendor/author sub-folder: keeps the Windows path %LOCALAPPDATA%\essentia-autotagger
# rather than the platformdirs default %LOCALAPPDATA%\essentia-autotagger\essentia-autotagger.
APP_AUTHOR = False

ENV_MODEL_DIR = "ESSENTIA_AUTOTAGGER_MODEL_DIR"
ENV_CONFIG = "ESSENTIA_AUTOTAGGER_CONFIG"


def data_dir() -> Path:
    """Per-user data directory; holds the ``models`` sub-folder."""
    return Path(platformdirs.user_data_dir(APP_NAME, APP_AUTHOR))


def config_dir() -> Path:
    """Per-user configuration directory (searched for ``config.toml``)."""
    return Path(platformdirs.user_config_dir(APP_NAME, APP_AUTHOR))


def state_dir() -> Path:
    """Per-user state directory (a sensible default for run logs)."""
    return Path(platformdirs.user_state_dir(APP_NAME, APP_AUTHOR))


def default_model_dir() -> Path:
    return data_dir() / "models"


_MARKER_MODEL = "discogs-effnet-bsdynamic-1.onnx"


def bundled_model_dir() -> Path | None:
    """Models shipped with the program, if present.

    In the PyInstaller exe they are unpacked to ``sys._MEIPASS/models``; in a
    source checkout they live in ``<repo>/models``.
    """
    frozen_root = getattr(sys, "_MEIPASS", None)
    root = Path(frozen_root) if frozen_root else Path(__file__).resolve().parents[2]
    candidate = root / "models"
    return candidate if (candidate / _MARKER_MODEL).is_file() else None


def licenses_dir() -> Path | None:
    """The licences/notices folder: bundled in the exe, else ``build/licenses`` from
    ``packaging/collect_licenses.py`` in a source checkout."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    candidate = (
        Path(frozen_root) / "licenses" if frozen_root else Path(__file__).resolve().parents[2] / "build" / "licenses"
    )
    return candidate if (candidate / "NOTICE.md").is_file() else None


def resolve_model_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Model dir: explicit override > env var > bundled models > per-user data dir."""
    if override:
        return Path(override).expanduser()
    env = os.environ.get(ENV_MODEL_DIR)
    if env:
        return Path(env).expanduser()
    return bundled_model_dir() or default_model_dir()


def candidate_config_paths(override: str | os.PathLike[str] | None = None) -> list[Path]:
    """Config file search order (first existing one wins)."""
    if override:
        return [Path(override).expanduser()]
    out: list[Path] = []
    env = os.environ.get(ENV_CONFIG)
    if env:
        out.append(Path(env).expanduser())
    if getattr(sys, "frozen", False):
        # Portable exe: a config.toml next to Autotagger.exe wins over the per-user one.
        out.append(Path(sys.executable).resolve().parent / "config.toml")
    out.append(config_dir() / "config.toml")
    out.append(Path.cwd() / "config.toml")
    return out
