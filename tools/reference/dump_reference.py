"""Dump upstream (Essentia) intermediate results for each test track.

Runs in the WSL `essentia-autotagger` env. For every audio file in IN_DIR it
writes OUT_DIR/<id>/ with:
  audio.npy      16 kHz mono float32, exactly as upstream loads it (MonoLoader q=1, 300 s cap)
  mel.npy        [frames, 96] TensorflowInputMusiCNN bands, standard FrameCutter(512, 256)
  emb.npy        [patches, 1280] TensorflowPredictEffnetDiscogs (PartitionedCall:1), as upstream
  genre_act.npy  [patches, 400] genre head activations (before the mean)
  mood_act.npy   [patches, 56]  mood head activations (before the mean)
and OUT_DIR/manifest.json mapping ids to file names.

Usage: python dump_reference.py IN_DIR OUT_DIR [MODEL_DIR]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import essentia  # noqa: E402
import numpy as np  # noqa: E402

essentia.log.warningActive = False
essentia.log.infoActive = False
import essentia.standard as es  # noqa: E402

from essentia_autotagger.analysis import load_audio  # noqa: E402
from essentia_autotagger.models import load_bundle  # noqa: E402

AUDIO_EXT = {".mp3", ".flac", ".m4a", ".wma", ".ogg", ".opus", ".wav"}


def mel_frames(audio: np.ndarray) -> np.ndarray:
    # FrameGenerator uses FrameCutter defaults: first frame centred on sample 0
    # (zero-padded), last partial frame zero-padded -- same as the streaming
    # FrameCutter inside TensorflowPredictEffnetDiscogs, except that one adds
    # -100 dB noise to fully silent frames (negligible after log compression).
    musicnn = es.TensorflowInputMusiCNN()
    frames = [musicnn(frame) for frame in es.FrameGenerator(audio, frameSize=512, hopSize=256)]
    return np.asarray(frames, dtype=np.float32)


def main() -> None:
    in_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    model_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / ".local/share/essentia-autotagger/models"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(model_dir)
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)
    manifest = {}
    for i, path in enumerate(files, 1):
        tid = f"t{i:02d}"
        tdir = out_dir / tid
        tdir.mkdir(exist_ok=True)
        print(f"[{tid}] {path.name}", flush=True)

        audio = load_audio(path, max_seconds=300)
        emb = np.asarray(bundle.embedding(audio), dtype=np.float32)
        genre_act = np.asarray(bundle.genre(emb), dtype=np.float32)
        mood_act = np.asarray(bundle.mood(emb), dtype=np.float32)

        np.save(tdir / "audio.npy", np.asarray(audio, dtype=np.float32))
        np.save(tdir / "mel.npy", mel_frames(audio))
        np.save(tdir / "emb.npy", emb)
        np.save(tdir / "genre_act.npy", genre_act)
        np.save(tdir / "mood_act.npy", mood_act)
        manifest[tid] = {
            "file": path.name,
            "samples": int(len(audio)),
            "patches": int(emb.shape[0]),
        }
        print(f"      samples={len(audio)} mel={tuple(np.load(tdir / 'mel.npy').shape)} emb={emb.shape}", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
