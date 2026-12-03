"""Decode an audio file to 16 kHz mono float32, like Essentia's ``MonoLoader``.

Essentia's ``MonoLoader(sampleRate=16000, resampleQuality=1)`` is:

* ``AudioLoader``: FFmpeg decode, converted to float (no rate change).
* ``MonoMixer(type="mix")``: ``0.5 * (L + R)``; mono passes through.
* ``Resample(quality=1)``: libsamplerate ``SRC_SINC_MEDIUM_QUALITY``; skipped
  when the file is already at 16 kHz.

We use PyAV (FFmpeg) for decoding and the ``samplerate`` package (libsamplerate
bindings) for resampling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
_RESAMPLE_MARGIN_S = 1.0  # extra input decoded past max_seconds so the sinc filter tail is exact
_SNAP = 256  # see _leading_gap


def _decode(path: str | Path, max_input_seconds: float | None) -> tuple[np.ndarray, int]:
    """Return (mono float32 at the native rate, native rate)."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        # Convert every frame to planar float, keeping the channel layout.
        resampler = av.AudioResampler(format="fltp")
        rate = None
        limit = None
        chunks: list[np.ndarray] = []
        have = 0
        for frame in container.decode(stream):
            if rate is None:
                rate = frame.sample_rate
                if max_input_seconds is not None:
                    limit = int(max_input_seconds * rate)
                lead = _leading_gap(frame, stream, rate)
                if lead:
                    chunks.append(np.zeros(lead, dtype=np.float32))
                    have += lead
            for out in resampler.resample(frame):
                chunks.append(_downmix(out.to_ndarray()))
                have += chunks[-1].size
            if limit is not None and have >= limit:
                break
        else:
            for out in resampler.resample(None):
                chunks.append(_downmix(out.to_ndarray()))
    if rate is None:
        raise ValueError(f"no audio decoded from {path}")
    mono = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if limit is not None:
        mono = mono[:limit]
    return mono, rate


def _leading_gap(frame, stream, rate: int) -> int:
    """Samples of silence before the first decoded frame, from its timestamp.

    Some formats (seen with WMA: first frame at pts 93 ms = 4096 samples) start
    the audio after the stream's start time. The FFmpeg build in Essentia's
    reference output had that gap as leading silence, so keep it, which also
    keeps the 128-frame patch grid aligned with upstream.

    ASF timestamps only have millisecond resolution (93 ms, not 4096/44100 s),
    so when the time base is coarser than a sample, snap the gap to a multiple of
    256 samples: the true gap is a whole number of codec blocks (powers of two
    >= 256), and the rounding error is under 0.5 ms (about 24 samples at 48 kHz).
    """
    if frame.pts is None or frame.time_base is None:
        return 0
    start = stream.start_time if stream.start_time is not None else 0
    gap = float((frame.pts - start) * frame.time_base) * rate
    if gap <= 0:
        return 0
    if float(frame.time_base) * rate > 1.0:
        return _SNAP * round(gap / _SNAP)
    return round(gap)


def _downmix(planes: np.ndarray) -> np.ndarray:
    """[channels, n] float32 -> [n] float32, as MonoMixer: 0.5 * (L + R)."""
    if planes.shape[0] == 1:
        return np.ascontiguousarray(planes[0], dtype=np.float32)
    # Essentia only handles 1 or 2 channels; average the first two (L, R).
    return ((planes[0].astype(np.float64) + planes[1]) * 0.5).astype(np.float32)


def resample(mono: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return mono
    import samplerate

    # Essentia's streaming Resample computes the ratio in single precision
    # (`Real factor = out / in`). The float32 rounding error (~1e-8) accumulates
    # to a ~0.1-sample drift over 5 minutes, which is clearly measurable, so match it.
    ratio = float(np.float32(SAMPLE_RATE) / np.float32(rate))
    return samplerate.resample(mono, ratio, "sinc_medium").astype(np.float32, copy=False)


def load_audio(path: str | Path, *, max_seconds: float | None = 300) -> np.ndarray:
    """Decode to 16 kHz mono float32, truncated to ``max_seconds`` (None/0 = all)."""
    limited = bool(max_seconds and max_seconds > 0)
    mono, rate = _decode(path, max_seconds + _RESAMPLE_MARGIN_S if limited else None)
    audio = resample(mono, rate)
    if limited:
        audio = audio[: int(max_seconds * SAMPLE_RATE)]
    return audio
