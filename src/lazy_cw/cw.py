"""Morse timing and CW audio generation for the TX side."""

from __future__ import annotations

import threading

import numpy as np

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ",": "--..--", ".": ".-.-.-", "/": "-..-.", "?": "..--..",
}

DIT_SECONDS_PER_WPM = 1.2
EDGE_SECONDS = 0.005
TAIL_SECONDS = 0.25
AMPLITUDE = 0.7


def supported(text: str) -> str:
    """Keep only characters the decoder's alphabet can send."""
    return "".join(ch for ch in text.upper() if ch in MORSE or ch.isspace())


def _events(text: str) -> list[tuple[bool, int]]:
    """Element sequence as (is_tone, duration in dit units)."""
    words = text.upper().split()
    events: list[tuple[bool, int]] = []
    for word_index, word in enumerate(words):
        letters = [ch for ch in word if ch in MORSE]
        for letter_index, ch in enumerate(letters):
            pattern = MORSE[ch]
            for element_index, element in enumerate(pattern):
                events.append((True, 1 if element == "." else 3))
                if element_index < len(pattern) - 1:
                    events.append((False, 1))
            if letter_index < len(letters) - 1:
                events.append((False, 3))
        if word_index < len(words) - 1:
            events.append((False, 7))
    return events


def _tone(samples: int, tone_hz: float, rate: int) -> np.ndarray:
    t = np.arange(samples) / rate
    audio = np.sin(2.0 * np.pi * tone_hz * t).astype(np.float32)
    ramp = min(int(EDGE_SECONDS * rate), samples // 2)
    if ramp > 0:
        envelope = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
        audio[:ramp] *= envelope
        audio[-ramp:] *= envelope[::-1]
    return audio * AMPLITUDE


def build_timeline(
    text: str, wpm: float = 20.0, tone_hz: float = 700.0, rate: int = 48000
) -> np.ndarray:
    """Render the message as keyed audio, ending with a short silent tail."""
    unit = DIT_SECONDS_PER_WPM / max(1.0, wpm)
    segments: list[np.ndarray] = []
    for on, units in _events(text):
        samples = max(1, int(round(units * unit * rate)))
        segments.append(_tone(samples, tone_hz, rate) if on else np.zeros(samples, np.float32))
    segments.append(np.zeros(int(TAIL_SECONDS * rate), np.float32))
    if not segments:
        return np.zeros(0, np.float32)
    return np.concatenate(segments)


class CwSender:
    """A message timeline that the TCI chrono handler pulls from on demand."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._audio = np.zeros(0, np.float32)
        self._position = 0

    def start(self, text: str, wpm: float, tone_hz: float, rate: int = 48000) -> int:
        """Build the message; returns the number of audio frames."""
        audio = build_timeline(text, wpm, tone_hz, rate)
        with self._lock:
            self._audio = audio
            self._position = 0
        return audio.size

    def next(self, length: int) -> np.ndarray | None:
        with self._lock:
            if self._position >= self._audio.size:
                return None
            chunk = self._audio[self._position:self._position + length]
            self._position += chunk.size
            if chunk.size < length:
                chunk = np.concatenate(
                    (chunk, np.zeros(length - chunk.size, np.float32))
                )
            return np.ascontiguousarray(chunk, dtype=np.float32)

    def stop(self) -> None:
        with self._lock:
            self._audio = np.zeros(0, np.float32)
            self._position = 0

    @property
    def sending(self) -> bool:
        with self._lock:
            return self._position < self._audio.size
