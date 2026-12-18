"""Morse timing and CW audio generation for the TX side."""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable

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
AMPLITUDE = 0.7
SIDETONE_HZ = 700.0
HANG_SECONDS = 0.5
LETTER_GAP_UNITS = 3
SPACE_GAP_UNITS = 4  # letter gap + space = 7 dit word gap

DirectEvent = Callable[[str, int], None]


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


def _render_events(
    events: list[tuple[bool, int]], wpm: float, tone_hz: float, rate: int
) -> np.ndarray:
    unit = DIT_SECONDS_PER_WPM / max(1.0, wpm)
    segments: list[np.ndarray] = []
    for on, units in events:
        samples = max(1, int(round(units * unit * rate)))
        segments.append(
            _tone(samples, tone_hz, rate) if on else np.zeros(samples, np.float32)
        )
    return np.concatenate(segments) if segments else np.zeros(0, np.float32)


def _render_direct(
    char: str, wpm: float, tone_hz: float, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    unit = DIT_SECONDS_PER_WPM / max(1.0, wpm)
    if char == " ":
        silence = np.zeros(
            max(1, int(round(SPACE_GAP_UNITS * unit * rate))), np.float32
        )
        return silence, silence.copy()
    events = _events(char)
    rf = _render_events(events, wpm, tone_hz, rate)
    side = _render_events(events, wpm, SIDETONE_HZ, rate)
    gap = np.zeros(max(1, int(round(LETTER_GAP_UNITS * unit * rate))), np.float32)
    return np.concatenate((rf, gap)), np.concatenate((side, gap))


class CwSender:
    """Direct per-character queue for the TCI source."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.on_event: DirectEvent | None = None
        self._queue: deque[tuple[int, str, float, float, int]] = deque()
        self._rf = np.zeros(0, np.float32)
        self._side = np.zeros(0, np.float32)
        self._pos = 0
        self._current: int | None = None
        self._rate = 48000
        self._hang_left = 0
        self._active = False
        self._staged_side: np.ndarray | None = None

    def _clear(self) -> None:
        self._queue.clear()
        self._rf = np.zeros(0, np.float32)
        self._side = np.zeros(0, np.float32)
        self._pos = 0
        self._current = None
        self._hang_left = 0
        self._active = False
        self._staged_side = None

    def enqueue(
        self, ident: int, char: str, wpm: float, tone_hz: float, rate: int
    ) -> bool:
        """Queue one character; return True when TX needs starting."""
        with self._lock:
            was_active = self._active
            self._rate = rate
            self._queue.append((ident, char, wpm, tone_hz, rate))
            self._hang_left = 0
            self._active = True
            return not was_active

    def cancel_last_queued(self) -> int | None:
        with self._lock:
            if not self._queue:
                return None
            ident, *_ = self._queue.pop()
            return ident

    @property
    def current_direct_id(self) -> int | None:
        with self._lock:
            return self._current

    def _emit(self, events: list[tuple[str, int]]) -> None:
        listener = self.on_event
        if listener is not None:
            for kind, ident in events:
                listener(kind, ident)

    def next(self, length: int) -> np.ndarray | None:
        events: list[tuple[str, int]] = []
        with self._lock:
            result = self._next_direct(length, events)
        self._emit(events)
        return result

    def _next_direct(
        self, length: int, events: list[tuple[str, int]]
    ) -> np.ndarray | None:
        out = np.zeros(length, np.float32)
        side = np.zeros(length, np.float32)
        filled = 0
        while filled < length:
            if self._pos >= self._rf.size:
                if self._current is not None:
                    events.append(("sent", self._current))
                    self._current = None
                    if not self._queue:
                        self._hang_left = int(self._rate * HANG_SECONDS)
                if self._queue:
                    ident, char, wpm, tone_hz, rate = self._queue.popleft()
                    self._current = ident
                    self._rf, self._side = _render_direct(
                        char, wpm, tone_hz, rate
                    )
                    self._pos = 0
                    self._hang_left = 0
                    events.append(("sending", ident))
                    continue
                if self._hang_left > 0:
                    take = min(length - filled, self._hang_left)
                    self._hang_left -= take
                    filled += take
                    if self._hang_left == 0:
                        break
                    continue
                if self._active:
                    self._active = False
                    events.append(("idle", 0))
                if filled == 0:
                    self._staged_side = None
                    return None
                break
            take = min(length - filled, self._rf.size - self._pos)
            out[filled:filled + take] = self._rf[self._pos:self._pos + take]
            side[filled:filled + take] = self._side[self._pos:self._pos + take]
            self._pos += take
            filled += take
        self._staged_side = side
        return out

    def next_side(self, length: int) -> np.ndarray | None:
        with self._lock:
            side, self._staged_side = self._staged_side, None
            return side

    def stop(self) -> None:
        with self._lock:
            self._clear()

    @property
    def sending(self) -> bool:
        with self._lock:
            return self._active
