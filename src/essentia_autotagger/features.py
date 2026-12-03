"""Numpy reimplementation of Essentia's ``TensorflowInputMusiCNN`` front end.

Reproduces, for 16 kHz mono audio, the log-mel frames that Essentia feeds to the
Discogs-EffNet model:

* ``FrameCutter(frameSize=512, hopSize=256, startFromZero=False)``: the first
  frame is centred on sample 0 (256 leading zeros), the last partial frame is
  zero-padded.
* ``Windowing(type="hann", normalized=False, zeroPhase=True)``: symmetric Hann.
  Zero-phase rotation does not change the magnitude spectrum, so it is skipped.
* ``Spectrum(size=512)``: magnitude of the real FFT, 257 bins.
* ``MelBands(numberBands=96, sampleRate=16000, 0-8000 Hz, warpingFormula=slaneyMel,
  weighting=linear, normalize=unit_tri, type=power)``: the *squared* magnitude
  is weighted by triangular filters.
* ``UnaryOperator(shift=1, scale=10000)`` then ``log10``.

Only the algorithm (public maths) is reimplemented here; no Essentia code is used.
"""

from __future__ import annotations

import math

import numpy as np

SAMPLE_RATE = 16000
FRAME_SIZE = 512
HOP_SIZE = 256
N_BANDS = 96

_BLOCK = 4096  # frames per FFT block, bounds peak memory on long tracks


# Essentia computes the band edges in single precision (Real = float, float
# log/exp, mel step accumulated by repeated addition). Some edges sit within a
# fraction of a Hz of an FFT bin (e.g. edge 68 is 0.15 Hz above bin 101), where
# the tiny triangle weight of that bin is sensitive to the last ulp of the edge,
# so mirror the float32 arithmetic exactly. glibc's logf/expf are correctly
# rounded, i.e. equal to the double result rounded to float; numpy's float32
# log/exp are not always, so use math.log/math.exp and round. Note the separate
# roundings of expf(...) and of the "* 1000" (checked against reference data).
_F32 = np.float32
_LOG_STEP = _F32(math.log(6.4) / 27.0)
_LIN_SLOPE = _F32(3 / 200.0)
_MIN_LOG_HZ = _F32(1000.0)
_MIN_LOG_MEL = _F32(15.0)


def _hz_to_mel_slaney(hz: float) -> np.float32:
    hz = _F32(hz)
    if hz < _MIN_LOG_HZ:
        return _F32(hz * _LIN_SLOPE)
    log = _F32(math.log(float(_F32(hz / _MIN_LOG_HZ))))
    return _F32(_MIN_LOG_MEL + _F32(log / _LOG_STEP))


def _mel_to_hz_slaney(mel: np.float32) -> np.float32:
    mel = _F32(mel)
    if mel < _MIN_LOG_MEL:
        return _F32(mel / _LIN_SLOPE)
    exp = _F32(math.exp(float(_F32((mel - _MIN_LOG_MEL) * _LOG_STEP))))
    return _F32(_MIN_LOG_HZ * exp)


def _band_frequencies() -> np.ndarray:
    low = _hz_to_mel_slaney(0.0)
    high = _hz_to_mel_slaney(SAMPLE_RATE / 2)
    step = _F32((high - low) / _F32(N_BANDS + 1))
    freqs = np.empty(N_BANDS + 2, dtype=np.float32)
    mel = low
    for i in range(N_BANDS + 2):
        freqs[i] = _mel_to_hz_slaney(mel)
        mel = _F32(mel + step)
    return freqs


def mel_filterbank() -> np.ndarray:
    """Return the [257, 96] filter matrix (``unit_tri`` normalised, linear weighting)."""
    n_bins = FRAME_SIZE // 2 + 1
    edges = _band_frequencies().astype(np.float64)
    scale = (SAMPLE_RATE / 2.0) / (n_bins - 1)
    fb = np.zeros((n_bins, N_BANDS), dtype=np.float64)
    for i in range(N_BANDS):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        step1, step2 = mid - lo, hi - mid
        for j in range(math.ceil(lo / scale), math.floor(hi / scale) + 1):
            f = j * scale
            fb[j, i] = (f - lo) / step1 if f < mid else (hi - f) / step2
        fb[:, i] /= (step1 + step2) / 2.0
    return fb


def _hann() -> np.ndarray:
    n = np.arange(FRAME_SIZE, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (FRAME_SIZE - 1))


_WINDOW = _hann()
_FILTERBANK = mel_filterbank()


def n_frames(n_samples: int) -> int:
    """Frame k is centred on sample k*HOP_SIZE; FrameCutter stops after the first
    zero-padded frame whose centre is at or past the end of the signal."""
    if n_samples <= 0:
        return 0
    return 1 + -(-n_samples // HOP_SIZE)


def log_mel_frames(audio: np.ndarray) -> np.ndarray:
    """Compute [frames, 96] float32 log-mel bands from 16 kHz mono audio."""
    audio = np.asarray(audio, dtype=np.float32).ravel()
    count = n_frames(audio.size)
    if count == 0:
        return np.zeros((0, N_BANDS), dtype=np.float32)
    half = FRAME_SIZE // 2
    total = (count - 1) * HOP_SIZE + FRAME_SIZE
    padded = np.zeros(total, dtype=np.float64)
    padded[half : half + audio.size] = audio[: total - half]
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME_SIZE)[::HOP_SIZE]

    out = np.empty((count, N_BANDS), dtype=np.float32)
    for start in range(0, count, _BLOCK):
        block = frames[start : start + _BLOCK] * _WINDOW
        power = np.abs(np.fft.rfft(block, axis=1)) ** 2
        out[start : start + _BLOCK] = np.log10(power @ _FILTERBANK * 10000.0 + 1.0)
    return out
