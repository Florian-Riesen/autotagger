"""Shared test fixtures.

Audio fixtures are synthesized with PyAV (1 second of silence per container),
so we don't commit binary files and don't need an ffmpeg executable. Formats
that fail to generate are skipped individually rather than failing the whole suite.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import av
import numpy as np
import pytest

# extension -> candidate encoders (first that works wins). Chosen to exercise
# every tag-writer family: Vorbis (flac/ogg/opus), ID3 (mp3/wav), MP4 (m4a),
# ASF (wma), APEv2 (wv). PyAV's wheels have no libvorbis; FFmpeg's native
# "vorbis" encoder is experimental but fine for a fixture.
CODECS = {
    "flac": ["flac"],
    "mp3": ["libmp3lame"],
    "ogg": ["libvorbis", "vorbis"],
    "opus": ["libopus", "opus"],
    "m4a": ["aac"],
    "wav": ["pcm_s16le"],
    "wma": ["wmav2"],
    "wv": ["wavpack"],
}
_RATES = {"opus": 48000}


def _encode(out: Path, codec: str, rate: int) -> None:
    with av.open(str(out), "w") as container:
        stream = container.add_stream(codec, rate=rate, layout="stereo")
        stream.codec_context.options = {"strict": "experimental"}
        if codec not in ("flac", "pcm_s16le", "wavpack"):
            stream.bit_rate = 128_000  # the ffmpeg CLI default; wmav2 refuses to open without one
        silence = np.zeros((1, 2 * rate), dtype=np.int16)  # 1 s, packed stereo s16
        frame = av.AudioFrame.from_ndarray(silence, format="s16", layout="stereo")
        frame.sample_rate = rate
        # PyAV converts to the encoder's sample format and frame size itself.
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)


def _generate(out: Path, ext: str) -> bool:
    for codec in CODECS[ext]:
        try:
            _encode(out, codec, _RATES.get(ext, 44100))
        except Exception:
            out.unlink(missing_ok=True)
            continue
        if out.is_file() and out.stat().st_size > 0:
            return True
    return False


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("audio_src")
    for ext in CODECS:
        _generate(directory / f"silence.{ext}", ext)
    return directory


@pytest.fixture
def audio_file(fixture_dir, tmp_path, request) -> Path:
    """A writable copy of a generated fixture, parametrized by extension."""
    ext = request.param
    src = fixture_dir / f"silence.{ext}"
    if not src.is_file():
        pytest.skip(f"could not generate a .{ext} fixture")
    dst = tmp_path / f"track.{ext}"
    shutil.copy(src, dst)
    return dst
