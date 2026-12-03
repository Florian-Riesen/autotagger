from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from essentia_autotagger.audio import SAMPLE_RATE, _leading_gap, load_audio

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "testdata" / "reference"
TRACK_DIR = ROOT / "testdata" / "tracks"


def _write(path: Path, data: np.ndarray, rate: int, codec: str) -> Path:
    """Write [channels, n] float32 audio with PyAV."""
    layout = "mono" if data.shape[0] == 1 else "stereo"
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=rate, layout=layout)
        pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm.T.reshape(1, -1).copy(), format="s16", layout=layout)
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path


def _sine(freq: float, seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_stereo_44k_is_downmixed_and_resampled(tmp_path: Path) -> None:
    s = _sine(440, 3, 44100)
    path = _write(tmp_path / "s.flac", np.stack([s, s]), 44100, "flac")
    audio = load_audio(path)
    assert audio.dtype == np.float32
    assert abs(audio.size - 3 * SAMPLE_RATE) <= 2
    assert np.abs(audio[2000:-2000]).max() == pytest.approx(0.5, abs=0.01)


def test_opposite_channels_cancel(tmp_path: Path) -> None:
    s = _sine(440, 1, 16000)
    audio = load_audio(_write(tmp_path / "c.wav", np.stack([s, -s]), 16000, "pcm_s16le"))
    assert np.abs(audio).max() < 1e-3


def test_16k_mono_passes_through_unchanged(tmp_path: Path) -> None:
    s = _sine(1000, 1, 16000)
    audio = load_audio(_write(tmp_path / "m.wav", s[None], 16000, "pcm_s16le"))
    np.testing.assert_allclose(audio, np.round(s * 32767) / 32768, atol=1e-4)


def test_max_seconds_truncates(tmp_path: Path) -> None:
    path = _write(tmp_path / "long.flac", _sine(220, 6, 44100)[None], 44100, "flac")
    assert load_audio(path, max_seconds=2).size == 2 * SAMPLE_RATE
    assert abs(load_audio(path, max_seconds=None).size - 6 * SAMPLE_RATE) <= 2


def test_leading_gap_snaps_coarse_timestamps() -> None:
    stream = SimpleNamespace(start_time=0)
    # WMA/ASF: 93 ms in a 1/1000 time base is really 4096 samples at 44.1 kHz.
    assert _leading_gap(SimpleNamespace(pts=93, time_base=Fraction(1, 1000)), stream, 44100) == 4096
    assert _leading_gap(SimpleNamespace(pts=0, time_base=Fraction(1, 1000)), stream, 44100) == 0
    # Sample-accurate time base: exact, no snapping.
    assert _leading_gap(SimpleNamespace(pts=1000, time_base=Fraction(1, 44100)), stream, 44100) == 1000
    assert _leading_gap(SimpleNamespace(pts=None, time_base=None), stream, 44100) == 0


@pytest.mark.skipif(not (REF_DIR / "manifest.json").exists(), reason="reference data not present")
def test_matches_essentia_monoloader() -> None:
    manifest = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
    for tid, entry in manifest.items():
        path = TRACK_DIR / entry["file"]
        if path.suffix.lower() not in {".flac", ".m4a", ".wma"} or not path.exists():
            continue  # lossless/AAC/WMA decode near bit-exact; mp3 is checked by tools/reference/check_decode.py
        ref = np.load(REF_DIR / tid / "audio.npy")
        ours = load_audio(path)
        n = min(ours.size, ref.size)
        assert abs(ours.size - ref.size) < 1000, tid
        rel = np.sqrt(np.mean((ours[:n] - ref[:n]) ** 2) / np.mean(ref[:n] ** 2))
        assert rel < 1e-3, (tid, rel)
