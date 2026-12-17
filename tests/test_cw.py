from __future__ import annotations

import numpy as np
import pytest

from lazy_cw.cw import CwSender, _events, build_timeline, supported


def test_letter_timing_in_dit_units() -> None:
    assert _events("ET") == [(True, 1), (False, 3), (True, 3)]
    assert _events("E E") == [(True, 1), (False, 7), (True, 1)]
    assert _events("S") == [(True, 1), (False, 1), (True, 1), (False, 1), (True, 1)]


def test_unsupported_characters_are_dropped() -> None:
    assert supported("hi there!") == "HI THERE"
    assert _events("A!B") == _events("AB")


def test_timeline_length_follows_wpm() -> None:
    rate = 48000
    timeline = build_timeline("E", wpm=20, tone_hz=700, rate=rate)
    # 1 dit (60 ms) + 250 ms tail
    assert timeline.size == pytest.approx(0.31 * rate, abs=2)


def test_tone_starts_and_ends_at_zero() -> None:
    timeline = build_timeline("T", wpm=20, tone_hz=700)
    assert abs(float(timeline[0])) < 1e-6
    assert abs(float(timeline[-1])) < 1e-6


def test_sender_drains_then_reports_done() -> None:
    sender = CwSender()
    frames = sender.start("E", 20, 700)
    assert frames > 0
    assert sender.sending
    chunks = []
    while (chunk := sender.next(512)) is not None:
        assert chunk.size == 512
        chunks.append(chunk)
    assert not sender.sending
    total = sum(chunk.size for chunk in chunks)
    assert total >= frames
    assert total == pytest.approx(-(-frames // 512) * 512)


def test_direct_queue_order_events_and_sidetone() -> None:
    rate = 48000
    sender = CwSender()
    events: list[tuple[str, int]] = []
    sender.on_event = lambda kind, ident: events.append((kind, ident))
    assert sender.enqueue(1, "T", 20, 1500, rate)
    assert not sender.enqueue(2, "E", 20, 1500, rate)
    rf: list[np.ndarray] = []
    side: list[np.ndarray] = []
    while (chunk := sender.next(512)) is not None:
        rf.append(chunk)
        local = sender.next_side(512)
        assert local is not None
        side.append(local)
    assert not sender.sending
    assert events == [
        ("sending", 1), ("sent", 1),
        ("sending", 2), ("sent", 2),
        ("idle", 0),
    ]
    rf_audio = np.concatenate(rf)
    side_audio = np.concatenate(side)
    assert side_audio.size == rf_audio.size
    # T + E + letter gaps = 0.6 s at 20 WPM, then 0.5 s hang before unkey.
    assert rf_audio.size >= int(1.1 * rate)

    def peak(audio: np.ndarray) -> float:
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
        return float(np.fft.rfftfreq(audio.size, 1 / rate)[np.argmax(spectrum)])

    assert peak(rf_audio) == pytest.approx(1500.0, abs=10.0)
    assert peak(side_audio) == pytest.approx(700.0, abs=10.0)


def test_direct_cancel_only_removes_queued_characters() -> None:
    sender = CwSender()
    sender.enqueue(1, "A", 20, 700, 48000)
    sender.enqueue(2, "B", 20, 700, 48000)
    assert sender.next(512) is not None
    assert sender.next_side(512) is not None
    assert sender.current_direct_id == 1
    assert sender.cancel_last_queued() == 2
    assert sender.cancel_last_queued() is None
    sender.stop()
    assert not sender.sending


def test_local_sidetone_is_700_hz() -> None:
    sender = CwSender()
    rate = 48000
    sender.start("E", 20, 1500, rate)
    rf: list[np.ndarray] = []
    side: list[np.ndarray] = []
    while (chunk := sender.next(512)) is not None:
        rf.append(chunk)
        local = sender.next_side(512)
        assert local is not None
        side.append(local)
    rf_audio = np.concatenate(rf)
    side_audio = np.concatenate(side)
    assert side_audio.size == rf_audio.size

    def peak(audio: np.ndarray) -> float:
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
        return float(np.fft.rfftfreq(audio.size, 1 / rate)[np.argmax(spectrum)])

    assert peak(rf_audio) == pytest.approx(1500.0, abs=10.0)
    assert peak(side_audio) == pytest.approx(700.0, abs=10.0)


def test_generated_cw_decodes() -> None:
    from lazy_cw.deepcw import Decoder

    audio = build_timeline("CQ CQ DE N0CALL K", wpm=20, tone_hz=800, rate=3200)
    text: list[str] = []
    with Decoder("narrow") as decoder:
        for i in range(0, audio.size, 320):
            decoder.feed(audio[i:i + 320], 3200, 1, False, text.append)
        decoder.feed(np.zeros(0, np.float32), 3200, 1, True, text.append)
    assert "CQ" in "".join(text)
