"""ONNX Runtime inference: log-mel patches -> genre activations, embeddings, moods.

Replaces Essentia's ``TensorflowPredictEffnetDiscogs`` (patching + EffNet) and
``TensorflowPredict2D`` (classification heads). The ``discogs-effnet-bsdynamic``
ONNX model already contains the Discogs-400 genre head (its ``activations``
output), so only two models are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PATCH_FRAMES = 128
PATCH_HOP = 62
N_BANDS = 96
EMBEDDING_SIZE = 1280
N_GENRES = 400
N_MOODS = 56

EFFNET_FILE = "discogs-effnet-bsdynamic-1.onnx"
MOOD_FILE = "mtg_jamendo_moodtheme-discogs-effnet-1.onnx"

_BATCH = 64  # patches per EffNet run; bounds memory on long tracks


def n_patches(n_frames: int) -> int:
    """Patches as cut by Essentia's ``VectorRealToTensor(lastPatchMode="discard")``."""
    if n_frames < PATCH_FRAMES:
        return 0
    return 1 + (n_frames - PATCH_FRAMES) // PATCH_HOP


def make_patches(mel: np.ndarray) -> np.ndarray:
    """Cut [frames, 96] log-mel into [patches, 128, 96] float32 (a copy)."""
    mel = np.ascontiguousarray(mel, dtype=np.float32)
    count = n_patches(mel.shape[0])
    if count == 0:
        return np.zeros((0, PATCH_FRAMES, N_BANDS), dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(mel, PATCH_FRAMES, axis=0)[::PATCH_HOP][:count]
    # sliding_window_view puts the window axis last: [patches, 96, 128].
    return np.ascontiguousarray(windows.transpose(0, 2, 1))


@dataclass
class EffnetOutput:
    embeddings: np.ndarray  # [patches, 1280]
    genres: np.ndarray  # [patches, 400]


def _session_options(threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 0 = ORT default (all physical cores)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    return opts


class Models:
    """The two ORT sessions. The mood session is optional."""

    def __init__(self, model_dir: Path, *, enable_moods: bool = True, threads: int = 0) -> None:
        import onnxruntime as ort

        opts = _session_options(threads)
        providers = ["CPUExecutionProvider"]
        self.effnet = ort.InferenceSession(str(model_dir / EFFNET_FILE), opts, providers=providers)
        self.mood = (
            ort.InferenceSession(str(model_dir / MOOD_FILE), opts, providers=providers) if enable_moods else None
        )

    def run_effnet(self, mel: np.ndarray) -> EffnetOutput:
        patches = make_patches(mel)
        if patches.shape[0] == 0:
            return EffnetOutput(
                embeddings=np.zeros((0, EMBEDDING_SIZE), dtype=np.float32),
                genres=np.zeros((0, N_GENRES), dtype=np.float32),
            )
        embs, acts = [], []
        for start in range(0, patches.shape[0], _BATCH):
            emb, act = self.effnet.run(
                ["embeddings", "activations"], {"melspectrogram": patches[start : start + _BATCH]}
            )
            embs.append(emb)
            acts.append(act)
        return EffnetOutput(embeddings=np.concatenate(embs), genres=np.concatenate(acts))

    def run_mood(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mood is None:
            raise RuntimeError("mood model not loaded")
        if embeddings.shape[0] == 0:
            return np.zeros((0, N_MOODS), dtype=np.float32)
        return self.mood.run(["activations"], {"embeddings": np.ascontiguousarray(embeddings, np.float32)})[0]
