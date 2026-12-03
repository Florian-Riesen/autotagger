"""Runtime configuration: built-in defaults -> TOML file -> CLI overrides.

All defaults live here in one place (no duplication between a config class and
argparse). The TOML loader reads either a top-level ``[tagger]`` table or flat
keys, and only known fields are applied.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from typing import Any

from . import paths


@dataclass
class Config:
    # what to analyse
    enable_genres: bool = True
    enable_moods: bool = True

    # genre output
    top_n_genres: int = 3  # how many top predictions to consider
    genre_threshold: float = 0.15
    leaf_only: bool = False
    max_genres: int = 5  # cap on genre values written (parent+leaf expands; 0 = no cap)
    exclude_genres: list[str] = field(default_factory=list)  # drop these (case-insensitive)
    genre_map: dict[str, str] = field(default_factory=dict)  # canonicalize/merge labels

    # mood output
    mood_threshold: float = 0.005
    max_moods: int = 3  # cap on mood values written (0 = no cap)
    exclude_moods: list[str] = field(default_factory=list)

    # analysis
    max_audio_duration: int = 300  # seconds; 0 = whole track

    # behaviour
    recursive: bool = True  # include audio files in subfolders of a given folder
    dry_run: bool = False
    overwrite_existing: bool = False
    # Write each field as ONE value joined with join_separator (ID3 saved as v2.3),
    # instead of separate values (ID3v2.4). Joined reads better in e.g. Mixxx.
    join_values: bool = False
    join_separator: str = "; "
    workers: int = 0  # 0 = auto (half the CPU cores)
    report: str | None = None  # write a JSON predictions sidecar to this path

    # paths (optional)
    model_dir: str | None = None
    library_path: str | None = None
    log_dir: str | None = None

    def resolved_workers(self) -> int:
        if self.workers and self.workers > 0:
            return self.workers
        return max(1, (os.cpu_count() or 2) // 2)

    def max_seconds(self) -> int | None:
        return self.max_audio_duration if self.max_audio_duration and self.max_audio_duration > 0 else None

    def resolved_join_separator(self) -> str | None:
        return self.join_separator if self.join_values and self.join_separator else None

    def validate(self) -> None:
        if not self.enable_genres and not self.enable_moods:
            raise ValueError("Nothing to do: both genres and moods are disabled.")
        if self.join_values and not self.join_separator:
            raise ValueError("join_values is on but join_separator is empty.")


_FIELD_NAMES = {f.name for f in fields(Config)}


def _apply(cfg: Config, data: dict[str, Any]) -> None:
    for key, value in data.items():
        if key in _FIELD_NAMES and value is not None:
            setattr(cfg, key, value)


def load_config(config_path: str | os.PathLike[str] | None = None) -> Config:
    """Build a Config from defaults, overlaying the first config file found."""
    cfg = Config()
    for candidate in paths.candidate_config_paths(config_path):
        if candidate.is_file():
            with open(candidate, "rb") as fh:
                data = tomllib.load(fh)
            section = data.get("tagger", data)
            if isinstance(section, dict):
                _apply(cfg, section)
            break
    return cfg


def apply_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """Overlay non-None CLI overrides onto an existing Config (in place)."""
    _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
    return cfg
