"""Lazy CW entry point: CLI arguments, worker threads and the Tk mainloop."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import customtkinter as ctk
import numpy as np

from .app import App, RadioState
from .audio import Monitor, read_wav_mono
from .config import (
    DEFAULT_WPM,
    WPM_VALUES,
    ConfigError,
    Settings,
    default_path,
    ensure_config,
    load,
)
from .cw import CwSender
from .deepcw import Decoder
from .dsp import Selector, WaterfallAnalyzer
from .tci_client import TciClient, TciConfig

TEXT_GAP_SECONDS = 5.0
RX_QUEUE_SECONDS = 4.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lazy-cw",
        description="Decode and send CW through an ExpertSDR3 TCI connection.",
    )
    parser.add_argument("--config", type=Path, help="config file (default ~/.config/lazy-cw/config.toml)")
    parser.add_argument("--host", help="TCI server host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="TCI server port (default 50001)")
    parser.add_argument(
        "--model", choices=("narrow", "full"), default="narrow",
        help="DeepCW model (default narrow, a 25 Hz window; full covers 400-1200 Hz)",
    )
    parser.add_argument(
        "--no-setup-radio", action="store_true",
        help="do not set DIGU mode and a 3 kHz RX filter on connect",
    )
    parser.add_argument(
        "--wpm", type=int, choices=WPM_VALUES,
        help=f"default sending speed (default {DEFAULT_WPM})",
    )
    parser.add_argument(
        "--wav", type=Path, help="decode a WAV file to stdout and exit (diagnostic)",
    )
    parser.add_argument(
        "--wav-offset", type=float, metavar="HZ",
        help="CW tone offset in --wav; runs the file through the selector chain",
    )
    args = parser.parse_args(argv)
    if args.wav_offset is not None and args.wav is None:
        parser.error("--wav-offset requires --wav")
    return args


def dsp_loop(
    rx_queue: queue.Queue,
    control_queue: queue.Queue,
    ui_queue: queue.Queue,
    selector: Selector,
    analyzer: WaterfallAnalyzer,
    decoder: Decoder,
    monitor: Monitor,
    state: RadioState,
) -> None:
    last_text: float | None = None

    def emit(text: str) -> None:
        nonlocal last_text
        now = time.monotonic()
        force = state.force_heading
        state.force_heading = False
        if force or last_text is None or now - last_text >= TEXT_GAP_SECONDS:
            frequency = (state.vfo + selector.f_sel) if state.vfo else selector.f_sel
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            text = f"\n[{stamp}  {frequency:,.0f} Hz] {text.lstrip(' ')}"
        last_text = now
        ui_queue.put(("text", text))

    while True:
        while True:
            try:
                command = control_queue.get_nowait()
            except queue.Empty:
                break
            if command is None:
                return
            if command[0] == "select":
                selector.set_frequency(command[1])
                decoder.reset()
                monitor.ring.clear()
                state.force_heading = True

        try:
            block = rx_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if block is None:
            return

        monitor_audio, audio = selector.process(block)
        if monitor.running:
            monitor.ring.write(monitor_audio)
        analyzer.add(block)
        if analyzer.ready():
            ui_queue.put(("waterfall", analyzer.analyse()))
        if audio.size:
            try:
                decoder.feed(audio, selector.out_rate, 1, False, emit)
            except RuntimeError as exc:
                ui_queue.put(("status", f"decoder: {exc}"))
                decoder.reset()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        decoder = Decoder(args.model)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.wav is not None:
        try:
            if args.wav_offset is None:
                decoder.decode_wav(
                    args.wav, lambda text: print(text, end="", flush=True)
                )
            else:
                emit = lambda text: print(text, end="", flush=True)
                samples = read_wav_mono(args.wav)
                selector = Selector(args.model)
                selector.set_frequency(args.wav_offset)
                for start in range(0, samples.size, 512):
                    _monitor, audio = selector.process(samples[start:start + 512])
                    if audio.size:
                        decoder.feed(audio, selector.out_rate, 1, False, emit)
                decoder.feed(
                    np.zeros(0, np.float32), selector.out_rate, 1, True, emit
                )
            print()
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        finally:
            decoder.close()
        return 0

    config_path = args.config.expanduser() if args.config else default_path()
    if args.config is not None and not config_path.exists():
        print(f"error: config file not found: {config_path}", file=sys.stderr)
        return 1
    try:
        if args.config is not None:
            settings = load(config_path)
        else:
            try:
                settings = ensure_config(config_path)
            except OSError as exc:
                print(
                    f"warning: cannot create {config_path}: {exc}", file=sys.stderr
                )
                settings = Settings()
    except ConfigError as exc:
        print(f"error: {config_path}: {exc}", file=sys.stderr)
        return 1
    config = TciConfig(
        host=args.host or settings.tci_host,
        port=args.port or settings.tci_port,
        setup_radio=not args.no_setup_radio,
    )
    state = RadioState()
    selector = Selector(args.model, config.sample_rate)
    analyzer = WaterfallAnalyzer(config.sample_rate)
    monitor = Monitor(config.sample_rate)
    sender = CwSender()

    ui_queue: queue.Queue = queue.Queue()
    control_queue: queue.Queue = queue.Queue()
    rx_queue: queue.Queue = queue.Queue(
        maxsize=max(8, int(config.sample_rate * RX_QUEUE_SECONDS / config.packet_samples))
    )

    def on_status(text: str) -> None:
        ui_queue.put(("status", text))

    def on_state(name: str, values: list[str]) -> None:
        if name == "VFO" and len(values) >= 3:
            try:
                if int(values[0]) != config.receiver or int(values[1]) != 0:
                    return
                state.vfo = int(values[2])
            except ValueError:
                return
            ui_queue.put(("vfo", state.vfo))
        elif name == "MODULATION" and len(values) >= 2:
            try:
                if int(values[0]) != config.receiver:
                    return
            except ValueError:
                return
            state.modulation = values[1].upper()
            ui_queue.put(("radio", 0))
        elif name == "RX_FILTER_BAND" and len(values) >= 3:
            try:
                if int(values[0]) != config.receiver:
                    return
                state.filter_band = (int(values[1]), int(values[2]))
            except ValueError:
                return
            ui_queue.put(("radio", 0))

    def on_rx(block) -> None:
        try:
            rx_queue.put_nowait(block)
        except queue.Full:
            try:
                rx_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                rx_queue.put_nowait(block)
            except queue.Full:
                pass

    client = TciClient(config, on_status, on_state, on_rx)

    dsp = threading.Thread(
        target=dsp_loop,
        args=(
            rx_queue, control_queue, ui_queue, selector, analyzer, decoder,
            monitor, state,
        ),
        name="dsp",
        daemon=True,
    )
    dsp.start()
    client.start()

    try:
        root = ctk.CTk()
    except Exception as exc:
        print(f"error: cannot open a window: {exc}", file=sys.stderr)
        client.stop()
        rx_queue.put(None)
        dsp.join(timeout=3.0)
        decoder.close()
        return 1

    App(
        root, client, sender, monitor, state, ui_queue, control_queue,
        model=args.model, wpm=args.wpm,
        settings=settings, config_path=config_path,
    )
    try:
        root.mainloop()
    finally:
        client.stop()
        monitor.close()
        rx_queue.put(None)
        dsp.join(timeout=3.0)
        decoder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
