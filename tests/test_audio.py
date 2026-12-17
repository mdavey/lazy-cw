from __future__ import annotations

import wave

import numpy as np
import pytest

from lazy_cw.audio import FloatRing, Monitor, read_wav_mono


def test_ring_round_trip() -> None:
    ring = FloatRing(8)
    ring.write(np.arange(5, dtype=np.float32))
    assert np.array_equal(ring.read(3), np.arange(3, dtype=np.float32))
    ring.write(np.arange(5, 8, dtype=np.float32))
    assert np.array_equal(ring.read(4), np.arange(3, 7, dtype=np.float32))


def test_ring_overwrite_drops_oldest() -> None:
    ring = FloatRing(4)
    ring.write(np.array([1, 2, 3, 4], np.float32))
    ring.write(np.array([5, 6], np.float32))
    assert np.array_equal(ring.read(4), np.array([3, 4, 5, 6], np.float32))


def test_ring_short_read_is_zero_padded() -> None:
    ring = FloatRing(4)
    ring.write(np.array([1, 2], np.float32))
    assert np.array_equal(ring.read(4), np.array([1, 2, 0, 0], np.float32))
    assert np.array_equal(ring.read(2), np.array([0, 0], np.float32))


def test_ring_clear() -> None:
    ring = FloatRing(4)
    ring.write(np.ones(3, np.float32))
    ring.clear()
    assert np.array_equal(ring.read(3), np.zeros(3, np.float32))


def test_monitor_mixes_rx_and_local_sidetone() -> None:
    monitor = Monitor(rate=1000, capacity_seconds=0.01)
    monitor._fade_left = 0
    monitor.ring.write(np.full(4, 0.5, np.float32))
    monitor.write_tx(np.full(4, 0.25, np.float32))
    out = np.zeros((4, 1), np.float32)
    monitor._callback(out, 4, None, None)
    assert np.allclose(out[:, 0], 0.75)


def test_monitor_fades_in_first_audio() -> None:
    monitor = Monitor(rate=1000, capacity_seconds=0.01)
    monitor._fade_left = monitor._fade_total
    out = np.zeros((4, 1), np.float32)
    monitor._callback(out, 4, None, None)
    assert np.allclose(out, 0)
    assert monitor._fade_left == monitor._fade_total

    monitor.write_tx(np.full(4, 0.5, np.float32))
    monitor._callback(out, 4, None, None)
    assert 0 < out[0, 0] < out[-1, 0] <= 0.5


def _write_wav(path, samples: np.ndarray, rate: int, width: int = 2) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def test_read_wav_mono_resamples(tmp_path) -> None:
    rate = 20250
    tone = (0.5 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate) * 32767)
    path = tmp_path / "tone.wav"
    _write_wav(path, tone.astype("<i2"), rate)

    samples = read_wav_mono(path, 48000)
    assert abs(samples.size - 48000) <= 2
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    peak = np.fft.rfftfreq(samples.size, 1 / 48000)[np.argmax(spectrum)]
    assert peak == pytest.approx(1000.0, abs=5.0)


def test_read_wav_mono_rejects_8_bit(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    _write_wav(path, np.zeros(100, dtype=np.uint8), 8000, width=1)
    with pytest.raises(ValueError, match="16-bit"):
        read_wav_mono(path)
