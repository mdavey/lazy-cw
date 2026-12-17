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
TAIL_SECONDS = 0.25
AMPLITUDE = 0.7
SIDETONE_HZ = 700.0
HANG_SECONDS = 0.5
LETTER_GAP_UNITS = 3
SPACE_GAP_UNITS = 4  # letter gap + space = 7 dit word gap

DirectEvent = Callable[[str, int], None]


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


def build_timeline(
    text: str, wpm: float = 20.0, tone_hz: float = 700.0, rate: int = 48000
) -> np.ndarray:
    """Render the message as keyed audio, ending with a short silent tail."""
    audio = _render_events(_events(text), wpm, tone_hz, rate)
    tail = np.zeros(int(TAIL_SECONDS * rate), np.float32)
    return np.concatenate((audio, tail))


class CwSender:
    """Message timelines plus a direct per-character queue for the TCI source."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.on_event: DirectEvent | None = None
        self._audio = np.zeros(0, np.float32)
        self._side = np.zeros(0, np.float32)
        self._position = 0
        self._side_position = 0

        self._direct = False
        self._direct_queue: deque[tuple[int, str, float, float, int]] = deque()
        self._direct_rf = np.zeros(0, np.float32)
        self._direct_side = np.zeros(0, np.float32)
        self._direct_pos = 0
        self._direct_current: int | None = None
        self._direct_rate = 48000
        self._direct_hang_left = 0
        self._direct_active = False
        self._direct_staged_side: np.ndarray | None = None

    def _clear_direct(self) -> None:
        self._direct_queue.clear()
        self._direct_rf = np.zeros(0, np.float32)
        self._direct_side = np.zeros(0, np.float32)
        self._direct_pos = 0
        self._direct_current = None
        self._direct_hang_left = 0
        self._direct_active = False
        self._direct_staged_side = None

    def start(self, text: str, wpm: float, tone_hz: float, rate: int = 48000) -> int:
        """Build the RF and local sidetone messages; return the frame count."""
        audio = build_timeline(text, wpm, tone_hz, rate)
        side = build_timeline(text, wpm, SIDETONE_HZ, rate)
        with self._lock:
            self._direct = False
            self._clear_direct()
            self._audio = audio
            self._side = side
            self._position = 0
            self._side_position = 0
        return audio.size

    def enqueue(
        self, ident: int, char: str, wpm: float, tone_hz: float, rate: int
    ) -> bool:
        """Queue one direct character; return True when TX needs starting."""
        with self._lock:
            was_active = self._direct and self._direct_active
            if not self._direct:
                self._clear_direct()
            self._direct = True
            self._audio = np.zeros(0, np.float32)
            self._position = 0
            self._direct_rate = rate
            self._direct_queue.append((ident, char, wpm, tone_hz, rate))
            self._direct_hang_left = 0
            self._direct_active = True
            return not was_active

    def cancel_last_queued(self) -> int | None:
        with self._lock:
            if not self._direct_queue:
                return None
            ident, *_ = self._direct_queue.pop()
            return ident

    @property
    def current_direct_id(self) -> int | None:
        with self._lock:
            return self._direct_current

    def _emit(self, events: list[tuple[str, int]]) -> None:
        listener = self.on_event
        if listener is not None:
            for kind, ident in events:
                listener(kind, ident)

    def next(self, length: int) -> np.ndarray | None:
        events: list[tuple[str, int]] = []
        with self._lock:
            if self._direct:
                result = self._next_direct(length, events)
            else:
                if self._position >= self._audio.size:
                    result = None
                else:
                    chunk = self._audio[self._position:self._position + length]
                    self._position += chunk.size
                    if chunk.size < length:
                        chunk = np.concatenate(
                            (chunk, np.zeros(length - chunk.size, np.float32))
                        )
                    result = np.ascontiguousarray(chunk, dtype=np.float32)
        self._emit(events)
        return result

    def _next_direct(
        self, length: int, events: list[tuple[str, int]]
    ) -> np.ndarray | None:
        out = np.zeros(length, np.float32)
        side = np.zeros(length, np.float32)
        filled = 0
        while filled < length:
            if self._direct_pos >= self._direct_rf.size:
                if self._direct_current is not None:
                    events.append(("sent", self._direct_current))
                    self._direct_current = None
                    if not self._direct_queue:
                        self._direct_hang_left = int(
                            self._direct_rate * HANG_SECONDS
                        )
                if self._direct_queue:
                    ident, char, wpm, tone_hz, rate = self._direct_queue.popleft()
                    self._direct_current = ident
                    self._direct_rf, self._direct_side = _render_direct(
                        char, wpm, tone_hz, rate
                    )
                    self._direct_pos = 0
                    self._direct_hang_left = 0
                    events.append(("sending", ident))
                    continue
                if self._direct_hang_left > 0:
                    take = min(length - filled, self._direct_hang_left)
                    self._direct_hang_left -= take
                    filled += take
                    if self._direct_hang_left == 0:
                        break
                    continue
                if self._direct_active:
                    self._direct_active = False
                    events.append(("idle", 0))
                if filled == 0:
                    self._direct_staged_side = None
                    return None
                break
            take = min(length - filled, self._direct_rf.size - self._direct_pos)
            out[filled:filled + take] = self._direct_rf[
                self._direct_pos:self._direct_pos + take
            ]
            side[filled:filled + take] = self._direct_side[
                self._direct_pos:self._direct_pos + take
            ]
            self._direct_pos += take
            filled += take
        self._direct_staged_side = side
        return out

    def next_side(self, length: int) -> np.ndarray | None:
        with self._lock:
            if self._direct:
                side, self._direct_staged_side = self._direct_staged_side, None
                return side
            if self._side_position >= self._side.size:
                return None
            chunk = self._side[self._side_position:self._side_position + length]
            self._side_position += chunk.size
            if chunk.size < length:
                chunk = np.concatenate(
                    (chunk, np.zeros(length - chunk.size, np.float32))
                )
            return np.ascontiguousarray(chunk, dtype=np.float32)

    def stop(self) -> None:
        with self._lock:
            self._audio = np.zeros(0, np.float32)
            self._side = np.zeros(0, np.float32)
            self._position = 0
            self._side_position = 0
            self._clear_direct()

    @property
    def sending(self) -> bool:
        with self._lock:
            if self._direct:
                return self._direct_active
            return self._position < self._audio.size
