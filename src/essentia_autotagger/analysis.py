"""Audio -> genre/mood predictions.

This is the single source of truth for analysis, shared by the sequential and
parallel pipelines. Functions take a :class:`~essentia_autotagger.models.ModelBundle`
and return raw ``(label, confidence)`` pairs; turning labels into tag strings is
:mod:`essentia_autotagger.formatting`'s job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE, load_audio
from .features import log_mel_frames
from .models import ModelBundle

__all__ = ["SAMPLE_RATE", "Prediction", "analyze", "load_audio", "predict_genres", "predict_moods"]


@dataclass
class Prediction:
    genres: list[tuple[str, float]] = field(default_factory=list)
    moods: list[tuple[str, float]] = field(default_factory=list)


def predict_genres(
    bundle: ModelBundle,
    patch_activations: np.ndarray,
    *,
    top_n: int,
    threshold: float,
) -> list[tuple[str, float]]:
    """``patch_activations``: [patches, 400] genre activations (at least one patch)."""
    assert bundle.genre_labels is not None
    activations = np.mean(patch_activations, axis=0)

    # Top-k via argpartition (cheap), then sort just those k by confidence.
    k = min(max(top_n * 2, top_n), len(activations))
    candidates = np.argpartition(activations, -k)[-k:]
    candidates = candidates[np.argsort(activations[candidates])[::-1]]

    out: list[tuple[str, float]] = []
    for idx in candidates:
        if len(out) >= top_n:
            break
        if activations[idx] >= threshold:
            out.append((bundle.genre_labels[idx], float(activations[idx])))

    # Always return at least the single best genre.
    if not out:
        best = int(np.argmax(activations))
        out.append((bundle.genre_labels[best], float(activations[best])))
    return out


def predict_moods(
    bundle: ModelBundle,
    patch_activations: np.ndarray,
    *,
    threshold: float,
) -> list[tuple[str, float]]:
    """All moods above ``threshold``, sorted by confidence.

    Output capping is intentionally not done here: it belongs to the output
    layer (``pipeline._to_values`` via ``config.max_moods``), so excludes apply
    to the full pool before the cap.
    """
    assert bundle.mood_labels is not None
    activations = np.mean(patch_activations, axis=0)
    out = [
        (bundle.mood_labels[idx], float(activation))
        for idx, activation in enumerate(activations)
        if activation >= threshold
    ]
    out.sort(key=lambda item: item[1], reverse=True)
    return out


def analyze(
    bundle: ModelBundle,
    path: str | Path,
    *,
    top_n_genres: int = 3,
    genre_threshold: float = 0.15,
    mood_threshold: float = 0.005,
    max_seconds: int | None = 300,
) -> Prediction:
    """Run the full pipeline for one file.

    A file too short for a single 128-frame patch (under ~2 s) yields an empty
    :class:`Prediction`, so nothing is written for it.
    """
    audio = load_audio(path, max_seconds=max_seconds)
    effnet = bundle.models.run_effnet(log_mel_frames(audio))

    prediction = Prediction()
    if effnet.genres.shape[0] == 0:
        return prediction
    if bundle.genre_labels is not None:
        prediction.genres = predict_genres(bundle, effnet.genres, top_n=top_n_genres, threshold=genre_threshold)
    if bundle.mood_labels is not None:
        moods = bundle.models.run_mood(effnet.embeddings)
        prediction.moods = predict_moods(bundle, moods, threshold=mood_threshold)
    return prediction
