"""Small audio helpers: a lock-protected float ring and speaker monitor."""

from __future__ import annotations

import threading

import numpy as np


class FloatRing:
    """Fixed-size mono ring; writes drop the oldest samples when full."""

    def __init__(self, capacity: int) -> None:
        self._buffer = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._start = 0
        self._size = 0
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).ravel()
        if samples.size == 0:
            return
        with self._lock:
            if samples.size >= self._capacity:
                self._buffer[:] = samples[-self._capacity:]
                self._start = 0
                self._size = self._capacity
                return
            overflow = self._size + samples.size - self._capacity
            if overflow > 0:
                self._start = (self._start + overflow) % self._capacity
                self._size -= overflow
            end = (self._start + self._size) % self._capacity
            first = min(samples.size, self._capacity - end)
            self._buffer[end:end + first] = samples[:first]
            if first < samples.size:
                self._buffer[:samples.size - first] = samples[first:]
            self._size += samples.size

    def read(self, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        with self._lock:
            take = min(count, self._size)
            if take:
                end = (self._start + take) % self._capacity
                if end > self._start:
                    out[:take] = self._buffer[self._start:end]
                else:
                    first = self._capacity - self._start
                    out[:first] = self._buffer[self._start:]
                    out[first:take] = self._buffer[:end]
                self._start = end
                self._size -= take
        return out

    def clear(self) -> None:
        with self._lock:
            self._start = 0
            self._size = 0


def read_wav_mono(path, target_rate: int = 48000) -> np.ndarray:
    """Read a 16-bit PCM WAV as mono float32, linearly resampled if needed.

    Only 16-bit PCM is supported; that is what web SDRs and the project's own
    fixtures produce.
    """
    import wave

    with wave.open(str(path), "rb") as wav:
        if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        channels = wav.getnchannels()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != target_rate and samples.size:
        count = int(round(samples.size * target_rate / rate))
        samples = np.interp(
            np.arange(count) * rate / target_rate,
            np.arange(samples.size),
            samples,
        ).astype(np.float32)
    return samples


class Monitor:
    """Optional speaker output for the selected (filtered) audio."""

    FADE_SECONDS = 0.01

    def __init__(self, rate: int = 48000, capacity_seconds: float = 0.3) -> None:
        self.rate = rate
        self.ring = FloatRing(int(rate * capacity_seconds))
        self._tx_ring = FloatRing(int(rate * capacity_seconds))
        self._fade_total = max(1, int(rate * self.FADE_SECONDS))
        self._fade_left = 0
        self._stream = None

    @property
    def running(self) -> bool:
        return self._stream is not None

    def write_tx(self, samples: np.ndarray) -> None:
        self._tx_ring.write(samples)

    def clear_tx(self) -> None:
        self._tx_ring.clear()

    def open(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd

        stream = sd.OutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            blocksize=512,
            callback=self._callback,
        )
        self._fade_left = self._fade_total
        stream.start()
        self._stream = stream

    def _callback(self, outdata, frames, _time, _status) -> None:
        mixed = self.ring.read(frames) + self._tx_ring.read(frames)
        if self._fade_left > 0 and np.any(mixed):
            count = min(frames, self._fade_left)
            start = self._fade_total - self._fade_left
            ramp = (start + np.arange(1, count + 1, dtype=np.float32))
            mixed[:count] *= ramp / self._fade_total
            self._fade_left -= count
        outdata[:, 0] = np.clip(mixed, -1.0, 1.0)

    def close(self) -> None:
        stream, self._stream = self._stream, None
        self._fade_left = 0
        if stream is not None:
            stream.stop()
            stream.close()
        self.ring.clear()
        self._tx_ring.clear()
