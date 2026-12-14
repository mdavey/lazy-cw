from __future__ import annotations

import json

import numpy as np
import pytest

from lazy_cw.deepcw import ENGINE_DIR
from lazy_cw.dsp import MODEL_PROFILES, WATERFALL_BINS, Selector, WaterfallAnalyzer


def _tone(frequency: float, seconds: float, rate: int = 48000) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (0.5 * np.cos(2 * np.pi * frequency * t)).astype(np.float32)


def _run(selector: Selector, audio: np.ndarray, chunk: int) -> np.ndarray:
    outputs = [
        selector.process(audio[i:i + chunk])[1]
        for i in range(0, audio.size, chunk)
    ]
    return np.concatenate(outputs)


def _peak_hz(audio: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    return np.fft.rfftfreq(audio.size, 1 / rate)[np.argmax(spectrum)]


@pytest.mark.parametrize("model,target", [("narrow", 800.0), ("full", 800.0)])
def test_selected_tone_lands_on_model_frequency(model: str, target: float) -> None:
    selector = Selector(model)
    selector.set_frequency(1500)
    output = _run(selector, _tone(1500, 1.0), 512)
    assert output.size == 3200
    assert _peak_hz(output[640:], 3200) == pytest.approx(target, abs=15.0)


def test_adjacent_tone_is_filtered() -> None:
    selector = Selector("narrow")
    selector.set_frequency(1500)
    wanted = _run(selector, _tone(1500, 1.0), 512)
    selector = Selector("narrow")
    selector.set_frequency(1500)
    adjacent = _run(selector, _tone(500, 1.0), 512)
    wanted_rms = np.sqrt(np.mean(wanted[640:] ** 2))
    adjacent_rms = np.sqrt(np.mean(adjacent[640:] ** 2))
    assert adjacent_rms < wanted_rms * 0.01  # better than 40 dB down


def test_chunking_does_not_change_output() -> None:
    audio = _tone(1234, 0.5)
    small = _run(Selector("narrow"), audio, 512)
    large = _run(Selector("narrow"), audio, 4800)
    assert small.size == large.size
    assert np.allclose(small, large, atol=1e-4)


def test_monitor_tracks_selected_tone() -> None:
    selector = Selector("narrow")
    selector.set_frequency(1500)
    monitors = [
        selector.process(_tone(1500, 1.0)[i:i + 512])[0]
        for i in range(0, 48000, 512)
    ]
    monitor = np.concatenate(monitors)
    assert _peak_hz(monitor[9600:], 48000) == pytest.approx(800.0, abs=10.0)


def test_selection_is_clamped_to_display() -> None:
    selector = Selector("narrow")
    selector.set_frequency(-50)
    assert selector.f_sel == pytest.approx(100.0)
    selector.set_frequency(9999)
    assert selector.f_sel == pytest.approx(3100.0)


def test_waterfall_peak_bin_matches_tone() -> None:
    analyzer = WaterfallAnalyzer()
    rng = np.random.default_rng(3)
    noise = (0.02 * rng.standard_normal(9600)).astype(np.float32)
    analyzer.add(_tone(1600, 0.2) + noise)
    assert analyzer.ready()
    row = analyzer.analyse()
    assert len(row) == WATERFALL_BINS
    peak_hz = int(np.argmax(row)) * 3200 / (len(row) - 1)
    assert peak_hz == pytest.approx(1600.0, abs=70.0)


def test_waterfall_noise_floor_stays_dark() -> None:
    analyzer = WaterfallAnalyzer()
    rng = np.random.default_rng(7)
    analyzer.add((0.1 * rng.standard_normal(4800)).astype(np.float32))
    row = analyzer.analyse()
    assert float(np.median(row)) < 0.35
    assert max(row) < 0.9


@pytest.mark.parametrize(
    "model,metadata",
    [("narrow", "model_narrow.onnx.json"), ("full", "model.onnx.json")],
)
def test_profile_matches_model_metadata(model: str, metadata: str) -> None:
    meta = json.loads((ENGINE_DIR / metadata).read_text())
    low = meta["spectrogram_min_freq_hz"]
    high = meta["spectrogram_max_freq_hz"]
    tone, half_width, _filter_width = MODEL_PROFILES[model]
    assert (high - low) / 2 == pytest.approx(half_width)
    assert low <= tone <= high
    if model == "narrow":
        # The narrow model's tone is at the centre of its 3 bins.
        assert tone - half_width == pytest.approx(low)
        assert tone + half_width == pytest.approx(high)
