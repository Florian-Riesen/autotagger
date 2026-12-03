"""Model files: locate, (optionally) download, and load.

Windows/ONNX port: the Essentia TensorFlow graphs are replaced by two ONNX
models run with ONNX Runtime (see :mod:`essentia_autotagger.inference`). The
Discogs-EffNet ONNX model already outputs the genre_discogs400 activations, so
no separate genre head is needed.

A single :func:`load_bundle` is the only place models are loaded, used by both
the sequential path and the multiprocessing workers, so the two can never drift.
"""

from __future__ import annotations

import json
import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .inference import EFFNET_FILE, MOOD_FILE, Models

log = logging.getLogger("essentia_autotagger.models")

_BASE = "https://essentia.upf.edu/models"


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str


EMBEDDING = ModelFile(EFFNET_FILE, f"{_BASE}/feature-extractors/discogs-effnet/{EFFNET_FILE}")
# The EffNet metadata lists the genre_discogs400 classes (identical to the genre head's JSON).
GENRE_META = ModelFile(
    "discogs-effnet-bsdynamic-1.json",
    f"{_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json",
)
MOOD_GRAPH = ModelFile(MOOD_FILE, f"{_BASE}/classification-heads/mtg_jamendo_moodtheme/{MOOD_FILE}")
MOOD_META = ModelFile(
    "mtg_jamendo_moodtheme-discogs-effnet-1.json",
    f"{_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json",
)

ALL_MODEL_FILES: tuple[ModelFile, ...] = (EMBEDDING, GENRE_META, MOOD_GRAPH, MOOD_META)


class ModelsNotFoundError(RuntimeError):
    """Raised when required model files are missing from the model directory."""


def missing_models(model_dir: Path) -> list[ModelFile]:
    return [m for m in ALL_MODEL_FILES if not (model_dir / m.filename).is_file()]


def ensure_models(model_dir: Path) -> None:
    """Raise a helpful error if any model file is missing."""
    missing = missing_models(model_dir)
    if missing:
        names = ", ".join(m.filename for m in missing)
        raise ModelsNotFoundError(
            f"Missing model files in {model_dir}: {names}\nRun 'essentia-autotagger download-models' to fetch them."
        )


def download_models(
    model_dir: Path,
    *,
    force: bool = False,
    from_dir: Path | None = None,
) -> None:
    """Populate ``model_dir`` with all model files.

    Each file is copied from ``from_dir`` if available there, otherwise downloaded.
    (The packaged exe bundles the models, so this is only needed for development
    or a custom model directory.)
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    for spec in ALL_MODEL_FILES:
        dest = model_dir / spec.filename
        if dest.is_file() and not force:
            log.info("✓ %s already present", spec.filename)
            continue

        if from_dir is not None:
            source = Path(from_dir).expanduser() / spec.filename
            if source.is_file():
                shutil.copy2(source, dest)
                log.info("Copied %s from %s", spec.filename, from_dir)
                continue

        log.info("Downloading %s ...", spec.filename)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(spec.url, timeout=60) as response, open(tmp, "wb") as fh:
                shutil.copyfileobj(response, fh)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        log.info("✓ %s", spec.filename)


@dataclass
class ModelBundle:
    """Loaded ONNX Runtime sessions + label lists for one process.

    ``genre_labels`` / ``mood_labels`` are None when that output is disabled.
    """

    models: Models
    genre_labels: list[str] | None
    mood_labels: list[str] | None


def _load_labels(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["classes"]


def load_bundle(
    model_dir: Path,
    *,
    enable_genres: bool = True,
    enable_moods: bool = True,
    threads: int = 0,
) -> ModelBundle:
    """Load the EffNet session (always needed: it yields the embeddings) and,
    if enabled, the mood session. ``threads`` = ORT intra-op threads (0 = default)."""
    ensure_models(model_dir)
    models = Models(model_dir, enable_moods=enable_moods, threads=threads)
    return ModelBundle(
        models=models,
        genre_labels=_load_labels(model_dir / GENRE_META.filename) if enable_genres else None,
        mood_labels=_load_labels(model_dir / MOOD_META.filename) if enable_moods else None,
    )
