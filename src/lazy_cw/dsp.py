"""RX signal chain: waterfall spectrum and bandpass/shift/decimate for DeepCW."""

from __future__ import annotations

import numpy as np

WATERFALL_FMAX = 3200.0
WATERFALL_BINS = 256

#: model name -> (tone the model expects, displayed half-band, filter half-band).
#: Both models are shifted to 800 Hz, the centre of their analysis bands:
#: narrow 787.5–812.5 Hz (25 Hz), full 400–1200 Hz (800 Hz). The wider filter
#: keeps strong neighbours and the conjugate image out of the spectrogram.
MODEL_PROFILES = {
    "narrow": (800.0, 12.5, 100.0),
    "full": (800.0, 400.0, 400.0),
}


class WaterfallAnalyzer:
    """Accumulates RX audio and produces normalised spectrum rows."""

    def __init__(
        self,
        rate: int = 48000,
        fmax: float = WATERFALL_FMAX,
        bins: int = WATERFALL_BINS,
        window: int = 8192,
        interval: float = 0.1,
    ) -> None:
        self.rate = rate
        self.fmax = fmax
        self.interval_samples = max(1, int(rate * interval))
        self._pending = 0
        self._buffer = np.zeros(window, dtype=np.float32)
        self._window = np.hanning(window).astype(np.float32)
        self._norm = 2.0 / float(self._window.sum())

        freqs = np.fft.rfftfreq(window, 1.0 / rate)
        self._mask = freqs <= fmax
        self._freqs = freqs[self._mask]
        self._centers = np.linspace(0.0, fmax, bins)
        self._noise_db: float | None = None

    def add(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float32)
        if block.size >= self._buffer.size:
            self._buffer[:] = block[-self._buffer.size:]
        else:
            self._buffer = np.concatenate((self._buffer[block.size:], block))
        self._pending += block.size

    def ready(self) -> bool:
        return self._pending >= self.interval_samples

    def analyse(self) -> list[float]:
        self._pending = 0
        magnitude = np.abs(np.fft.rfft(self._buffer * self._window)) * self._norm
        db = 20.0 * np.log10(magnitude + 1e-9)
        masked = db[self._mask]

        # Track the noise floor so the background stays dark whatever the
        # receiver's audio gain is; signals stand out above it. Clamp the range
        # so synthetic or very quiet input cannot turn whole rows white.
        floor = float(np.percentile(masked, 30.0))
        floor = max(floor, float(masked.max()) - 50.0)
        if self._noise_db is None:
            self._noise_db = floor
        else:
            self._noise_db += 0.2 * (floor - self._noise_db)

        values = np.interp(self._centers, self._freqs, masked)
        return np.clip((values - (self._noise_db + 3.0)) / 26.0, 0.0, 1.0).tolist()


def _lowpass(taps: int, cutoff: float, rate: int) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2.0
    h = np.sinc(2.0 * cutoff * n / rate) * np.kaiser(taps, 8.0)
    return (h / h.sum()).astype(np.float32)


class Selector:
    """Mixes the selected audio offset to the model tone, filters and decimates.

    ``process`` returns (monitor at input rate, decoder audio at 3200 Hz).
    """

    TAPS = 1023

    def __init__(
        self, model: str = "narrow", rate: int = 48000, out_rate: int = 3200
    ) -> None:
        if model not in MODEL_PROFILES:
            raise ValueError(f"unknown model {model!r}")
        if rate % out_rate:
            raise ValueError(f"{rate} Hz is not a multiple of {out_rate} Hz")
        self.rate = rate
        self.out_rate = out_rate
        self.decim = rate // out_rate
        self.model = model
        self.f_model, self.model_width, self.filter_width = MODEL_PROFILES[model]
        self._h = _lowpass(self.TAPS, self.filter_width, rate)
        self.f_sel = 700.0
        self.reset()

    def reset(self) -> None:
        self._hist = np.zeros(self.TAPS - 1, dtype=np.complex64)
        self._n_in = 0
        self._n_out = 0

    def set_frequency(self, frequency: float) -> None:
        # Stay a filter width away from DC so the conjugate image is rejected.
        self.f_sel = float(
            np.clip(
                frequency,
                self.filter_width,
                WATERFALL_FMAX - self.filter_width,
            )
        )
        self.reset()

    def process(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        block = np.ascontiguousarray(block, dtype=np.float32).ravel()
        if block.size == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)

        n = self._n_in
        index = np.arange(n, n + block.size, dtype=np.float64)
        mixed = block * np.exp(-2j * np.pi * self.f_sel * index / self.rate)

        data = np.concatenate((self._hist, mixed.astype(np.complex64)))
        filtered = np.convolve(data, self._h, mode="valid")
        self._hist = data[-(self.TAPS - 1):].astype(np.complex64)
        self._n_in += block.size

        monitor = 2.0 * (filtered * np.exp(2j * np.pi * self.f_model * index / self.rate)).real

        offset = (-n) % self.decim
        decimated = filtered[offset::self.decim]
        m = self._n_out
        out_index = np.arange(m, m + decimated.size, dtype=np.float64)
        out = 2.0 * (
            decimated
            * np.exp(2j * np.pi * self.f_model * out_index / self.out_rate)
        ).real
        self._n_out += decimated.size

        return monitor.astype(np.float32), out.astype(np.float32)
