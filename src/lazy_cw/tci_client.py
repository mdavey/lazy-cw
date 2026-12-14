"""Asyncio TCI client thread: RX audio, CAT commands, and TX_CHRONO answers.

Adapted from references/tci_audio_router/router.py. Callbacks run on the client
thread; the UI must only hand work to its own queue.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from . import tci

CONNECT_TIMEOUT = 5.0
READY_TIMEOUT = 5.0
RECONNECT_DELAY = 3.0


@dataclass(frozen=True)
class TciConfig:
    host: str = "127.0.0.1"
    port: int = 50001
    sample_rate: int = tci.DEFAULT_SAMPLE_RATE
    channels: int = tci.DEFAULT_CHANNELS
    packet_samples: int = tci.DEFAULT_PACKET_SAMPLES
    tx_buffering_ms: int = tci.DEFAULT_TX_BUFFERING_MS
    receiver: int = 0
    setup_radio: bool = True

    @property
    def uri(self) -> str:
        return f"ws://{self.host}:{self.port}/"

    @property
    def frame_bytes(self) -> int:
        return self.channels * 4


#: Returns exactly `length` mono float32 samples, or None when the message is
#: finished and the client should unkey.
TxSource = Callable[[int], np.ndarray | None]

StatusFn = Callable[[str], None]
StateFn = Callable[[str, list[str]], None]
RxFn = Callable[[np.ndarray], None]


class TciClient:
    def __init__(
        self,
        config: TciConfig,
        on_status: StatusFn,
        on_state: StateFn,
        on_rx: RxFn,
    ) -> None:
        self.config = config
        self._on_status = on_status
        self._on_state = on_state
        self._on_rx = on_rx

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._ws = None
        self._tx_source: TxSource | None = None
        self._keyed = False
        self._tx_count = 0
        self._bad_rx = 0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._thread_main, name="tci-client", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and self._stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._stop = asyncio.Event()
        try:
            loop.run_until_complete(self._run())
        finally:
            loop.close()
            self._loop = None
            self._stop = None

    async def _run(self) -> None:
        stop = self._stop
        assert stop is not None
        while not stop.is_set():
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep trying; the radio may come back
                self._on_status(f"error: {exc}")
            if stop.is_set():
                break
            self._on_status("disconnected; retrying")
            try:
                await asyncio.wait_for(stop.wait(), RECONNECT_DELAY)
            except asyncio.TimeoutError:
                pass

    async def _session(self) -> None:
        config = self.config
        stop = self._stop
        assert stop is not None
        if stop.is_set():
            return
        self._on_status(f"connecting to {config.uri}")
        async with connect(
            config.uri,
            ping_interval=None,
            open_timeout=CONNECT_TIMEOUT,
            close_timeout=2,
            max_size=2**20,
        ) as websocket:
            self._ws = websocket
            ready = asyncio.Event()
            reader = asyncio.create_task(self._reader(websocket, ready))
            stop_task = asyncio.create_task(stop.wait())
            try:
                ready_task = asyncio.create_task(ready.wait())
                done, _ = await asyncio.wait(
                    {reader, ready_task, stop_task},
                    timeout=READY_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                ready_task.cancel()
                if stop.is_set():
                    return
                if reader in done and not ready.is_set():
                    return
                if not ready.is_set():
                    self._on_status("no READY; configuring anyway")

                for command in tci.build_audio_config(
                    sample_rate=config.sample_rate,
                    channels=config.channels,
                    packet_samples=config.packet_samples,
                    tx_buffering_ms=config.tx_buffering_ms,
                    receiver=config.receiver,
                ):
                    await websocket.send(command)
                if config.setup_radio:
                    await websocket.send(
                        tci.build_modulation(config.receiver, "DIGU")
                    )
                    await websocket.send(
                        tci.build_rx_filter_band(config.receiver, 100, 3100)
                    )
                self._on_status("ready")
                await asyncio.wait(
                    {reader, stop_task}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                if self._keyed:
                    self._keyed = False
                    self._tx_source = None
                    try:
                        await websocket.send(
                            tci.build_trx(config.receiver, False)
                        )
                    except Exception:
                        pass
                if stop.is_set():
                    try:
                        await websocket.send(tci.build_audio_stop(config.receiver))
                    except Exception:
                        pass
                reader.cancel()
                stop_task.cancel()
                for task in (reader, stop_task):
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                self._ws = None
                self._on_status("disconnected")

    # -- commands ----------------------------------------------------------

    def send(self, command: str) -> None:
        loop = self._loop
        websocket = self._ws
        if (
            loop is None or websocket is None
            or loop.is_closed() or not loop.is_running()
        ):
            return
        asyncio.run_coroutine_threadsafe(self._send(websocket, command), loop)

    async def _send(self, websocket, command: str) -> None:
        try:
            await websocket.send(command)
        except ConnectionClosed:
            pass

    def start_tx(self, source: TxSource) -> bool:
        loop = self._loop
        websocket = self._ws
        if (
            loop is None or websocket is None
            or loop.is_closed() or not loop.is_running()
        ):
            return False
        asyncio.run_coroutine_threadsafe(self._begin_tx(websocket, source), loop)
        return True

    async def _begin_tx(self, websocket, source: TxSource) -> None:
        self._tx_source = source
        self._keyed = True
        self._tx_count = 0
        await self._send(websocket, tci.build_trx(self.config.receiver, True))

    def stop_tx(self) -> None:
        loop = self._loop
        websocket = self._ws
        if (
            loop is None or websocket is None
            or loop.is_closed() or not loop.is_running()
        ):
            return
        asyncio.run_coroutine_threadsafe(self._end_tx(websocket), loop)

    async def _end_tx(self, websocket) -> None:
        self._tx_source = None
        if self._keyed:
            self._keyed = False
            await self._send(websocket, tci.build_trx(self.config.receiver, False))

    # -- receive -----------------------------------------------------------

    async def _reader(self, websocket, ready: asyncio.Event) -> None:
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    await self._handle_binary(websocket, message)
                else:
                    self._handle_text(message, ready)
        except ConnectionClosed:
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._on_status(f"TCI reader: {exc}")

    def _handle_text(self, message: str, ready: asyncio.Event) -> None:
        for raw_line in message.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                name, args = tci.parse_command(line)
            except ValueError:
                continue
            if name == "READY":
                ready.set()
                continue
            self._on_state(name, args)

    async def _handle_binary(self, websocket, message: bytes) -> None:
        try:
            header, payload = tci.parse_stream(message)
        except ValueError:
            return

        if header.type == tci.StreamType.RX_AUDIO_STREAM:
            self._handle_rx(header, payload)
        elif header.type == tci.StreamType.TX_CHRONO:
            await self._answer_chrono(websocket, header.length)

    def _handle_rx(self, header: tci.StreamHeader, payload: memoryview) -> None:
        config = self.config
        if (
            header.receiver != config.receiver
            or header.sample_rate != config.sample_rate
            or header.format != tci.SampleType.FLOAT32
            or header.channels != config.channels
        ):
            self._bad_rx += 1
            if self._bad_rx == 1:
                self._on_status(
                    "unexpected RX format: "
                    f"rate={header.sample_rate} format={header.format} "
                    f"channels={header.channels}"
                )
            return
        expected = header.length * header.sample_size
        if header.length <= 0 or len(payload) < expected:
            return
        samples = np.frombuffer(payload[:expected], dtype="<f4")
        if samples.size % config.channels:
            return
        if config.channels > 1:
            samples = samples.reshape(-1, config.channels).mean(axis=1)
        self._on_rx(samples)

    async def _answer_chrono(self, websocket, length: int) -> None:
        if length <= 0:
            return
        samples = None
        if self._keyed and self._tx_source is not None:
            samples = self._tx_source(length)

        if samples is None:
            if self._keyed:
                # End of the CW message: unkey and answer with a zero packet.
                self._keyed = False
                self._tx_source = None
                await self._send(
                    websocket, tci.build_trx(self.config.receiver, False)
                )
            payload = b""
            out_length = 0
        else:
            payload = np.ascontiguousarray(samples, dtype="<f4").tobytes()
            out_length = samples.size

        header = tci.StreamHeader(
            receiver=self.config.receiver,
            sample_rate=self.config.sample_rate,
            format=tci.SampleType.FLOAT32,
            codec=0,
            crc=0,
            length=out_length,
            type=tci.StreamType.TX_AUDIO_STREAM,
            channels=self.config.channels,
            count=self._tx_count,
        )
        self._tx_count = (self._tx_count + 1) & 0xFFFFFFFF
        try:
            await websocket.send(tci.build_stream(header, payload))
        except ConnectionClosed:
            pass
