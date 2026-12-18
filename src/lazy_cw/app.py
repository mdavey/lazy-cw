"""customtkinter UI for Lazy CW."""

from __future__ import annotations

import queue
import re
import tkinter as tk
import tkinter.font as tkfont
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import customtkinter as ctk

from . import tci
from .audio import Monitor
from .config import DEFAULT_WPM, WPM_VALUES, Settings, save as save_settings
from .cw import MORSE, CwSender
from .dsp import MODEL_PROFILES, WATERFALL_BINS, WATERFALL_FMAX
from .tci_client import TciClient

_PALETTE_STOPS = [
    (0.00, (3, 3, 10)),
    (0.20, (25, 8, 60)),
    (0.40, (85, 15, 109)),
    (0.60, (187, 55, 84)),
    (0.75, (249, 142, 9)),
    (0.88, (252, 220, 60)),
    (1.00, (255, 255, 230)),
]


def _make_palette(size: int = 64) -> list[str]:
    palette = []
    for i in range(size):
        t = i / (size - 1)
        for (t0, c0), (t1, c1) in zip(_PALETTE_STOPS, _PALETTE_STOPS[1:]):
            if t <= t1:
                fraction = (t - t0) / (t1 - t0)
                rgb = tuple(round(a + (b - a) * fraction) for a, b in zip(c0, c1))
                palette.append("#%02x%02x%02x" % rgb)
                break
    return palette


PALETTE = _make_palette()
ROW_HEIGHT = 2

FREQ_MAX = 999_999_999
_FREQ_POWERS = (8, 7, 6, None, 5, 4, 3, None, 2, 1, 0)


def _step_wpm(value: str, delta: int) -> str:
    try:
        current = float(value)
    except ValueError:
        current = float(DEFAULT_WPM)
    steps = [float(step) for step in WPM_VALUES]
    if delta > 0:
        higher = [step for step in steps if step > current]
        return f"{(higher[0] if higher else steps[-1]):g}"
    lower = [step for step in steps if step < current]
    return f"{(lower[-1] if lower else steps[0]):g}"


def _format_frequency(frequency: int) -> str:
    digits = f"{frequency:09d}"
    return f"{digits[:3]}.{digits[3:6]},{digits[6:]}"


def _step_frequency(frequency: int, power: int, delta: int) -> int:
    return min(FREQ_MAX, max(0, frequency + delta * 10**power))


def _zero_frequency(frequency: int, power: int) -> int:
    step = 10 ** (power + 1)
    return frequency - frequency % step

# Prefix is the "[timestamp  freq Hz] " heading; callsigns are a rough
# space-delimited guess, since real ones need callsign-prefix context.
_HIGHLIGHT = re.compile(
    r"(?P<prefix>^\[[^\]]*\] )|(?P<cq>CQ)|"
    r"(?P<call>(?<!\S)[A-Za-z]+\d+[A-Za-z]+(?!\S))",
    re.MULTILINE,
)


@dataclass
class RadioState:
    """Written by the TCI and DSP threads, read by the UI."""

    vfo: int = 0
    modulation: str = ""
    filter_band: tuple[int, int] | None = None
    force_heading: bool = True


@dataclass
class DirectEntry:
    char: str
    ident: int
    state: str = "queued"


class DirectPanel(tk.Canvas):
    """Fixed-caret, right-aligned display for live direct CW input."""

    COLORS = {
        "queued": "#e6e6e6",
        "sending": "#ffd23f",
        "sent": "#6b7280",
        "aborted": "#ef6b6b",
    }
    BG = "#17181c"
    BG_FOCUS = "#20242c"

    def __init__(self, master, **kwargs) -> None:
        super().__init__(
            master,
            height=64,  # + 2px focus border = 68, matching the textbox
            bg=self.BG,
            takefocus=1,
            highlightthickness=2,
            highlightbackground="#33343a",
            highlightcolor="#7fd1ff",
            bd=0,
            **kwargs,
        )
        self._font = tkfont.nametofont("TkFixedFont").copy()
        self._font.configure(size=16)
        self._entries: list[DirectEntry] = []
        self.bind("<Button-1>", lambda _event: self.focus_set())
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<FocusIn>", lambda _event: self.configure(bg=self.BG_FOCUS))
        self.bind("<FocusOut>", lambda _event: self.configure(bg=self.BG))

    def show(self, entries: list[DirectEntry]) -> None:
        self._entries = entries
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width < 30 or height < 10:
            return
        char_w = max(1, self._font.measure("M"))
        line_h = self._font.metrics("linespace")
        cy = height / 2
        caret_x = width - 18
        self.create_line(
            caret_x, cy - line_h / 2, caret_x, cy + line_h / 2,
            fill="#ffd23f", width=2,
        )
        visible = max(0, int((caret_x - 18) // char_w))
        shown = self._entries[-visible:] if visible else []
        for index, entry in enumerate(reversed(shown)):
            x = caret_x - 8 - char_w / 2 - index * char_w
            text = "·" if entry.char == " " else entry.char
            self.create_text(
                x, cy, text=text,
                fill=self.COLORS.get(entry.state, "#ffffff"),
                font=self._font, anchor="center",
            )


class FrequencyControl(tk.Canvas):
    """Nine-digit clickable VFO display, one digit per place value."""

    BG = "#17181c"
    HOVER = "#2a303b"
    FG = "#e6e6e6"
    SEP = "#8a8f98"

    def __init__(self, master, on_change=None, **kwargs) -> None:
        super().__init__(
            master, bg=self.BG, highlightthickness=0, bd=0, **kwargs
        )
        self.on_change = on_change
        self._font = tkfont.nametofont("TkFixedFont").copy()
        self._font.configure(size=14)
        self._frequency = 0
        self._hover: int | None = None
        self._char_w = max(1, self._font.measure("0"))
        self._height = self._font.metrics("linespace") + 10
        self._pad_x = 8
        self.configure(
            width=self._pad_x * 2 + self._char_w * len(_FREQ_POWERS),
            height=self._height,
        )
        self._items: dict[int, int] = {}
        for slot, power in enumerate(_FREQ_POWERS):
            x = self._pad_x + (slot + 0.5) * self._char_w
            cy = self._height / 2
            if power is None:
                self.create_text(
                    x, cy, text="." if slot == 3 else ",", fill=self.SEP,
                    font=self._font, anchor="center",
                )
            else:
                self._items[slot] = self.create_text(
                    x, cy, text="0", fill=self.FG,
                    font=self._font, anchor="center",
                )
        self._draw_digits()
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _event: self._set_hover(None))
        self.bind("<Button-1>", self._on_left)
        self.bind("<Button-3>", self._on_right)
        self.bind("<Button-2>", self._on_middle)
        self.bind("<Button-4>", lambda event: self._on_wheel(event.x, 1))
        self.bind("<Button-5>", lambda event: self._on_wheel(event.x, -1))
        self.bind("<MouseWheel>", self._on_mouse_wheel)

    def set_frequency(self, frequency: int) -> None:
        frequency = min(FREQ_MAX, max(0, int(frequency)))
        if frequency != self._frequency:
            self._frequency = frequency
            self._draw_digits()

    def _draw_digits(self) -> None:
        formatted = _format_frequency(self._frequency)
        for slot, item in self._items.items():
            self.itemconfigure(item, text=formatted[slot])

    def step(self, delta: int) -> None:
        self._emit(_step_frequency(self._frequency, 3, delta))

    def _slot_at(self, x: int) -> int | None:
        slot = int((x - self._pad_x) // self._char_w)
        if 0 <= slot < len(_FREQ_POWERS) and _FREQ_POWERS[slot] is not None:
            return slot
        return None

    def _power_at(self, x: int) -> int | None:
        slot = self._slot_at(x)
        return None if slot is None else _FREQ_POWERS[slot]

    def _set_hover(self, slot: int | None) -> None:
        if slot == self._hover:
            return
        self._hover = slot
        self.delete("hover")
        if slot is None:
            return
        x0 = self._pad_x + slot * self._char_w
        self.create_rectangle(
            x0, 4, x0 + self._char_w, self._height - 4,
            fill=self.HOVER, width=0, tags=("hover",),
        )
        self.tag_lower("hover")

    def _on_motion(self, event) -> None:
        self._set_hover(self._slot_at(event.x))

    def _on_left(self, event) -> str:
        self._change_at(event.x, 1)
        return "break"

    def _on_right(self, event) -> str:
        self._change_at(event.x, -1)
        return "break"

    def _on_middle(self, event) -> str:
        power = self._power_at(event.x)
        if power is not None:
            self._emit(_zero_frequency(self._frequency, power))
        return "break"

    def _on_wheel(self, x: int, delta: int) -> str:
        self._change_at(x, delta)
        return "break"

    def _on_mouse_wheel(self, event) -> str:
        if event.delta:
            self._change_at(event.x, 1 if event.delta > 0 else -1)
        return "break"

    def _change_at(self, x: int, delta: int) -> None:
        power = self._power_at(x)
        if power is not None:
            self._emit(_step_frequency(self._frequency, power, delta))

    def _emit(self, frequency: int) -> None:
        if frequency == self._frequency:
            return
        self._frequency = frequency
        self._draw_digits()
        if self.on_change is not None:
            self.on_change(frequency)


class App:
    def __init__(
        self,
        root: ctk.CTk,
        client: TciClient,
        sender: CwSender,
        monitor: Monitor,
        state: RadioState,
        ui_queue: queue.Queue,
        control_queue: queue.Queue,
        model: str = "narrow",
        wpm: int | None = None,
        settings: Settings | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.root = root
        self.client = client
        self.sender = sender
        self.monitor = monitor
        self.state = state
        self.ui_queue = ui_queue
        self.control_queue = control_queue
        self.settings = settings or Settings()
        self.config_path = config_path

        self.model_width = MODEL_PROFILES[model][1]
        self.filter_width = MODEL_PROFILES[model][2]

        self.sender.on_event = self._on_direct_event

        self.selected = 700.0
        self._closing = False
        self._polling = True
        self._sending = False
        self._wf_geom: tuple[float, float, float, float] | None = None
        self._wf_rows: deque[str] = deque()
        self._wf_tag = 0
        self._direct_entries: list[DirectEntry] = []
        self._next_direct_id = 0
        self._direct_burst_open = False

        self._build(self.settings.wpm if wpm is None else wpm)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.bind("<Return>", self._focus_input)
        root.bind("<KP_Enter>", self._focus_input)
        root.bind("<Escape>", self._escape)
        root.bind("<Left>", self._audio_down)
        root.bind("<Right>", self._audio_up)
        root.bind("<Shift-Left>", self._audio_down_10)
        root.bind("<Shift-Right>", self._audio_up_10)
        root.bind("<Up>", self._vfo_up)
        root.bind("<Down>", self._vfo_down)
        root.bind("<Control-minus>", self._wpm_down)
        root.bind("<Control-equal>", self._wpm_up)
        root.bind("<Control-plus>", self._wpm_up)
        root.bind("<Control-m>", self._toggle_monitor_key)
        root.bind("<Control-M>", self._toggle_monitor_key)
        root.bind("<Control-l>", self._clear_key)
        root.bind("<Control-L>", self._clear_key)
        if self.monitor_var.get():
            self._toggle_monitor(save=False)
        self._refresh_signal()
        self._poll()

    # -- construction ------------------------------------------------------

    def _build(self, wpm: int) -> None:
        # ctk.DrawEngine.preferred_drawing_method = "circle_shapes"
        self.root.title("Lazy CW")
        self.root.geometry("1100x840")
        self.root.minsize(760, 620)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=0)
        self.root.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self.root)
        header.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        header.grid_columnconfigure(4, weight=1)

        ctk.CTkLabel(header, text="VFO", font=("TkDefaultFont", 13, "bold")).grid(
            row=0, column=0, padx=(10, 4), pady=8
        )
        self.freq_control = FrequencyControl(
            header, on_change=self._on_frequency
        )
        self.freq_control.grid(row=0, column=1, padx=(4, 14), pady=8)
        self.signal_var = tk.StringVar(value="Signal —")
        ctk.CTkLabel(header, textvariable=self.signal_var).grid(
            row=0, column=2, padx=8, pady=8
        )
        self.radio_var = tk.StringVar(value="")
        ctk.CTkLabel(
            header, textvariable=self.radio_var, text_color="#9aa0a8"
        ).grid(row=0, column=3, padx=8, pady=8)
        self.info_var = tk.StringVar(value="ready")
        ctk.CTkLabel(
            header, textvariable=self.info_var, text_color="#9aa0a8"
        ).grid(row=0, column=5, padx=(8, 10), pady=8, sticky="e")

        wf_frame = ctk.CTkFrame(self.root)
        wf_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        wf_frame.grid_columnconfigure(0, weight=1)
        self.wf = tk.Canvas(
            wf_frame, height=240, background="#08080c",
            highlightthickness=0, bd=0,
        )
        self.wf.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.wf.bind("<Configure>", self._layout_waterfall)
        self.wf.bind("<Button-1>", self._click_waterfall)
        self.wf.bind("<Button-4>", lambda _event: self._wheel(1.0))
        self.wf.bind("<Button-5>", lambda _event: self._wheel(-1.0))
        self.wf.bind("<MouseWheel>", self._mouse_wheel)

        text_frame = ctk.CTkFrame(self.root)
        text_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)
        text_frame.grid_columnconfigure(0, weight=1)
        text_frame.grid_rowconfigure(1, weight=1)
        text_header = ctk.CTkFrame(text_frame, fg_color="transparent")
        text_header.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 0))
        ctk.CTkLabel(text_header, text="Decoded", font=("TkDefaultFont", 13, "bold")).pack(
            side="left"
        )
        ctk.CTkButton(
            text_header, text="Clear", width=70, command=self._clear_text
        ).pack(side="right")
        self.wpm_var = tk.StringVar(value=str(wpm))
        ctk.CTkOptionMenu(
            text_header,
            values=[str(value) for value in WPM_VALUES],
            variable=self.wpm_var,
            command=self._wpm_selected,
            width=70,
        ).pack(side="right", padx=(8, 12))
        ctk.CTkLabel(text_header, text="WPM").pack(side="right")
        self.monitor_var = tk.BooleanVar(value=self.settings.monitor)
        ctk.CTkCheckBox(
            text_header, text="Monitor", variable=self.monitor_var,
            command=self._toggle_monitor,
        ).pack(side="right", padx=(0, 12))
        self.text = ctk.CTkTextbox(text_frame, wrap="word", font=("TkFixedFont", 13))
        self.text.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        self.text.configure(state="disabled")
        self.text.tag_config("prefix", foreground="#8a8f98")
        # Tk tags can't switch with ctk's appearance mode, so these are tuned
        # for the dark textbox (both fade against a light-mode background).
        self.text.tag_config("cq", foreground="#c87800")
        self.text.tag_config("call", foreground="#7fd1ff")
        self.text.tag_config("tx", foreground="#7ee787")

        send_frame = ctk.CTkFrame(self.root)
        send_frame.grid(row=3, column=0, sticky="ew", padx=8, pady=4)
        send_frame.grid_columnconfigure(0, weight=1)
        self.direct_panel = DirectPanel(send_frame)
        self.direct_panel.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.direct_panel.show(self._direct_entries)
        self.direct_panel.bind("<KeyPress>", self._direct_key)

        help_bar = ctk.CTkFrame(self.root, fg_color="transparent")
        help_bar.grid(row=4, column=0, sticky="ew", padx=8, pady=(0, 6))
        ctk.CTkLabel(
            help_bar,
            text=(
                "[Enter] Focus Input  [Esc] Stop  [←] Audio Down  "
                "[→] Audio Up  [↑/↓] VFO  [Ctrl+-/+] WPM  "
                "[Ctrl+M] Monitor  [Ctrl+L] Clear"
            ),
            text_color="#8a8f98",
            font=("TkDefaultFont", 10),
            anchor="w",
        ).pack(side="left", padx=(6, 0))

    # -- UI events ---------------------------------------------------------

    def _on_frequency(self, frequency: int) -> None:
        self.state.vfo = frequency
        self._refresh_signal()
        self.client.send(tci.build_vfo(0, 0, frequency))
        self.info_var.set(f"tuning to {frequency:,} Hz")

    def _click_waterfall(self, event) -> None:
        if not self._wf_geom:
            return
        left, _top, plot_w, _plot_h = self._wf_geom
        fraction = min(1.0, max(0.0, (event.x - left) / plot_w))
        self._select(fraction * WATERFALL_FMAX)

    def _mouse_wheel(self, event) -> str:
        self._wheel(1.0 if event.delta > 0 else -1.0)
        return "break"

    def _wheel(self, step: float) -> str:
        self._select(self.selected + step)
        return "break"

    def _audio_down(self, _event=None) -> str:
        return self._wheel(-1.0)

    def _audio_up(self, _event=None) -> str:
        return self._wheel(1.0)

    def _audio_down_10(self, _event=None) -> str:
        return self._wheel(-10.0)

    def _audio_up_10(self, _event=None) -> str:
        return self._wheel(10.0)

    def _vfo_up(self, _event=None) -> str:
        self.freq_control.step(1)
        return "break"

    def _vfo_down(self, _event=None) -> str:
        self.freq_control.step(-1)
        return "break"

    def _focus_input(self, _event=None) -> str:
        self.direct_panel.focus_set()
        return "break"

    def _wpm_selected(self, value: str) -> None:
        try:
            wpm = int(value)
        except ValueError:
            return
        self.settings.wpm = wpm
        self._save_settings()

    def _step_wpm(self, delta: int) -> str:
        value = _step_wpm(self.wpm_var.get(), delta)
        self.wpm_var.set(value)
        self.info_var.set(f"WPM {value}")
        self.settings.wpm = int(value)
        self._save_settings()
        return "break"

    def _wpm_down(self, _event=None) -> str:
        return self._step_wpm(-1)

    def _wpm_up(self, _event=None) -> str:
        return self._step_wpm(1)

    def _select(self, frequency: float) -> None:
        self.selected = float(
            min(
                max(frequency, self.filter_width),
                WATERFALL_FMAX - self.filter_width,
            )
        )
        self.control_queue.put(("select", self.selected))
        self._draw_markers()
        self._refresh_signal()
        self.info_var.set(f"decoding at audio offset {self.selected:.0f} Hz")

    def _current_wpm(self) -> float:
        try:
            return float(self.wpm_var.get())
        except ValueError:
            return float(DEFAULT_WPM)

    def _next_tx(self, length: int):
        samples = self.sender.next(length)
        side = self.sender.next_side(length)
        if samples is not None and side is not None and self.monitor.running:
            self.monitor.write_tx(side)
        return samples

    def _stop_tx(self) -> int | None:
        current = self.sender.current_direct_id
        self.sender.stop()
        self.client.stop_tx()
        self.monitor.clear_tx()
        self._sending = False
        return current

    def _stop_send(self) -> None:
        current = self._stop_tx()
        self._abort_direct_ui(current)
        self.info_var.set("transmission stopped")

    def _escape(self, _event=None) -> str:
        self._stop_send()
        self.root.focus_set()
        return "break"

    # -- direct input ------------------------------------------------------

    def _direct_key(self, event) -> str | None:
        if event.state & 0x4:  # Control: leave global shortcuts alone.
            return None
        if event.keysym == "BackSpace":
            self._direct_backspace()
            return "break"
        if len(event.char) == 1:
            char = event.char.upper()
            if char in MORSE or char == " ":
                self._direct_type(char)
                return "break"
        return None

    def _direct_type(self, char: str) -> None:
        ident = self._next_direct_id
        self._next_direct_id += 1
        entry = DirectEntry(char, ident)
        self._direct_entries.append(entry)
        self.direct_panel.redraw()
        wpm = self._current_wpm()
        need_key = self.sender.enqueue(
            ident, char, wpm, self.selected, self.client.config.sample_rate
        )
        if not need_key:
            self._sending = True
            return
        if not self.client.start_tx(self._next_tx):
            self.sender.stop()
            entry.state = "aborted"
            self.direct_panel.redraw()
            self.info_var.set("not connected; cannot key the radio")
            return
        self._sending = True
        self.info_var.set(
            f"direct sending at {wpm:g} WPM on {self.selected:.0f} Hz"
        )

    def _direct_backspace(self) -> None:
        if not self._direct_entries:
            return
        last = self._direct_entries[-1]
        if last.state != "queued":
            return
        if self.sender.cancel_last_queued() == last.ident:
            self._direct_entries.pop()
            self.direct_panel.redraw()

    def _on_direct_event(self, kind: str, ident: int) -> None:
        self.ui_queue.put(("direct", kind, ident))

    def _handle_direct_event(self, kind: str, ident: int) -> None:
        entry = next(
            (e for e in reversed(self._direct_entries) if e.ident == ident), None
        )
        if kind == "sending" and entry is not None and entry.state == "queued":
            entry.state = "sending"
            self._log_direct_char(entry.char)
            self.direct_panel.redraw()
        elif kind == "sent" and entry is not None and entry.state == "sending":
            entry.state = "sent"
            self.direct_panel.redraw()
        elif kind == "idle":
            self._direct_burst_open = False

    def _log_direct_char(self, char: str) -> None:
        if self._direct_burst_open:
            self._append(char, tag="tx")
            return
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        frequency = (self.state.vfo + self.selected) if self.state.vfo else self.selected
        self._append(f"\n[{stamp}  {frequency:,.0f} Hz] {char}", tag="tx")
        self.state.force_heading = True
        self._direct_burst_open = True

    def _abort_direct_ui(self, current_id: int | None) -> None:
        for entry in self._direct_entries:
            if entry.ident == current_id and entry.state != "sent":
                entry.state = "aborted"
        self._direct_entries[:] = [
            entry for entry in self._direct_entries if entry.state != "queued"
        ]
        self._direct_burst_open = False
        self.direct_panel.redraw()

    def _toggle_monitor_key(self, _event=None) -> str:
        self.monitor_var.set(not self.monitor_var.get())
        self._toggle_monitor()
        return "break"

    def _clear_key(self, _event=None) -> str:
        self._clear_text()
        return "break"

    def _toggle_monitor(self, save: bool = True) -> None:
        if self.monitor_var.get():
            try:
                self.monitor.open()
                self.info_var.set("monitor on")
            except Exception as exc:
                self.monitor_var.set(False)
                self.info_var.set(f"monitor: {exc}")
                return
        else:
            self.monitor.close()
            self.info_var.set("monitor off")
        if save:
            self.settings.monitor = bool(self.monitor_var.get())
            self._save_settings()

    def _save_settings(self) -> None:
        if self.config_path is None:
            return
        try:
            save_settings(self.config_path, self.settings)
        except OSError as exc:
            self.info_var.set(f"config: {exc}")

    def _clear_text(self) -> None:
        self._append("", clear=True)
        # Same flag the DSP loop uses on retune: next text gets a fresh heading.
        self.state.force_heading = True

    # -- display -----------------------------------------------------------

    def _append(self, text: str, clear: bool = False, tag: str | None = None) -> None:
        self.text.configure(state="normal")
        if clear:
            self.text.delete("1.0", "end")
        if text:
            start = self.text.index("end-1c")
            line = start.split(".")[0]
            self.text.insert("end", text)
            # The decoder appends a few chars at a time, so match the whole
            # line, not this chunk, or "C" and "Q" arrive as separate words.
            visible = self.text.get(f"{line}.0", "end-1c")
            self.text.tag_remove("prefix", f"{line}.0", "end")
            self.text.tag_remove("cq", f"{line}.0", "end")
            self.text.tag_remove("call", f"{line}.0", "end")
            for match in _HIGHLIGHT.finditer(visible):
                self.text.tag_add(
                    match.lastgroup,
                    f"{line}.0+{match.start()}c",
                    f"{line}.0+{match.end()}c",
                )
            if tag:
                self.text.tag_add(tag, start, "end-1c")
            self.text.see("end")
        self.text.configure(state="disabled")

    def _refresh_signal(self) -> None:
        frequency = (self.state.vfo + self.selected) if self.state.vfo else self.selected
        self.signal_var.set(
            f"Signal {frequency:,.0f} Hz   (audio {self.selected:.0f} Hz)"
        )

    def _refresh_radio(self) -> None:
        mode = self.state.modulation or "?"
        band = self.state.filter_band
        suffix = f" · filter {band[0]}–{band[1]} Hz" if band else ""
        self.radio_var.set(f"{mode}{suffix}")

    def _layout_waterfall(self, _event=None) -> None:
        width = self.wf.winfo_width()
        height = self.wf.winfo_height()
        if width < 100 or height < 80:
            return
        left, right, top, bottom = 44, 8, 16, 18
        plot_w = width - left - right
        plot_h = height - top - bottom
        self._wf_geom = (left, top, plot_w, plot_h)
        self.wf.delete("all")
        self._wf_rows.clear()

        for frequency in range(0, int(WATERFALL_FMAX) + 1, 800):
            x = left + frequency / WATERFALL_FMAX * plot_w
            self.wf.create_text(
                x, top + plot_h + 3, text=str(frequency), anchor="n",
                fill="#8a8f98", font=("TkDefaultFont", 8),
            )
        self._draw_markers()

    def _draw_markers(self) -> None:
        if not self._wf_geom:
            return
        left, top, plot_w, plot_h = self._wf_geom
        self.wf.delete("marker")

        def x_of(frequency: float) -> float:
            return left + frequency / WATERFALL_FMAX * plot_w

        low, high = self.selected - self.model_width, self.selected + self.model_width
        for frequency in (low, high):
            x = x_of(frequency)
            self.wf.create_line(
                x, top, x, top + plot_h, fill="#ffd23f", width=1,
                tags=("marker",),
            )
        self.wf.tag_raise("marker")

    def _add_row(self, levels: list[float]) -> None:
        if not self._wf_geom:
            return
        left, top, plot_w, plot_h = self._wf_geom
        column_width = plot_w / WATERFALL_BINS
        max_rows = max(1, int(plot_h // ROW_HEIGHT))
        self._wf_tag += 1
        tag = f"row{self._wf_tag}"
        y1 = top - ROW_HEIGHT
        y2 = y1 + ROW_HEIGHT
        last = len(PALETTE) - 1
        for index, level in enumerate(levels):
            color = PALETTE[min(last, max(0, int(level * last)))]
            x1 = left + index * column_width
            self.wf.create_rectangle(
                x1, y1, x1 + column_width + 0.5, y2,
                fill=color, width=0, tags=("wf", tag),
            )
        self.wf.move("wf", 0, ROW_HEIGHT)
        self.wf.tag_raise("marker")
        self._wf_rows.append(tag)
        while len(self._wf_rows) > max_rows:
            self.wf.delete(self._wf_rows.popleft())

    # -- event pump --------------------------------------------------------

    def _poll(self) -> None:
        for _ in range(400):
            try:
                event = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "waterfall":
                self._add_row(event[1])
            elif kind == "text":
                self._append(event[1])
            elif kind == "status":
                self.info_var.set(event[1])
                if "disconnected" in event[1] and self._sending:
                    current = self._stop_tx()
                    self._abort_direct_ui(current)
                    self._sending = False
                    self.info_var.set("send aborted: TCI disconnected")
            elif kind == "direct":
                self._handle_direct_event(event[1], event[2])
            elif kind == "vfo":
                self.state.vfo = event[1]
                self.freq_control.set_frequency(event[1])
                self._refresh_signal()
            elif kind == "radio":
                self._refresh_radio()

        if self._sending and not self.sender.sending:
            self._sending = False
            self._direct_burst_open = False
            self.info_var.set("direct idle")

        if self._polling:
            self.root.after(50, self._poll)

    def _close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._polling = False
        self._save_settings()
        self.info_var.set("shutting down…")
        try:
            self.root.update_idletasks()
        except tk.TclError:
            pass
        self.sender.stop()
        self.client.stop_tx()
        self.client.stop()
        self.monitor.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass
