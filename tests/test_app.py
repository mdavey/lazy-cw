from lazy_cw.app import _HIGHLIGHT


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
