from lazy_cw.app import (
    _format_frequency,
    _step_frequency,
    _step_wpm,
    _zero_frequency,
    _HIGHLIGHT,
)


def test_highlights_prefix_cq_and_callsigns() -> None:
    text = "\n[2026-12-14 18:20:11  7,030 Hz] CQ CQ DE K1ABC K1ABC"
    assert [(m.lastgroup, m.group()) for m in _HIGHLIGHT.finditer(text)] == [
        ("prefix", "[2026-12-14 18:20:11  7,030 Hz] "),
        ("cq", "CQ"),
        ("cq", "CQ"),
        ("call", "K1ABC"),
        ("call", "K1ABC"),
    ]


def test_callsign_bounds_are_line_start_and_end() -> None:
    assert [m.group() for m in _HIGHLIGHT.finditer("K1ABC\n[ts  1 Hz] K1ABC")] == [
        "K1ABC",
        "[ts  1 Hz] ",
        "K1ABC",
    ]


def test_frequency_format_is_nine_digits_with_separators() -> None:
    assert _format_frequency(0) == "000.000,000"
    assert _format_frequency(7_100_000) == "007.100,000"
    assert _format_frequency(999_999_999) == "999.999,999"


def test_frequency_step_carries_borrows_and_clamps() -> None:
    assert _step_frequency(7_100_000, 0, 1) == 7_100_001
    assert _step_frequency(7_099_999, 0, 1) == 7_100_000
    assert _step_frequency(7_100_000, 3, -1) == 7_099_000
    assert _step_frequency(0, 0, -1) == 0
    assert _step_frequency(999_999_999, 8, 1) == 999_999_999


def test_frequency_middle_click_zeroes_suffix() -> None:
    assert _zero_frequency(7_123_456, 0) == 7_123_450
    assert _zero_frequency(7_123_456, 3) == 7_120_000
    assert _zero_frequency(7_123_456, 8) == 0


def test_wpm_step_uses_menu_values_and_clamps() -> None:
    assert _step_wpm("20", 1) == "23"
    assert _step_wpm("20", -1) == "18"
    assert _step_wpm("50", 1) == "50"
    assert _step_wpm("5", -1) == "5"
    assert _step_wpm("18", 1) == "20"
    assert _step_wpm("18", -1) == "15"
    assert _step_wpm("bogus", 1) == "20"
