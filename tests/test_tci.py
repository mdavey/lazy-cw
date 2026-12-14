from __future__ import annotations

import asyncio

import numpy as np

from lazy_cw import tci
from lazy_cw.tci_client import TciClient, TciConfig


def test_commands_round_trip() -> None:
    assert tci.build_vfo(0, 0, 7_172_000) == "VFO:0,0,7172000;"
    assert tci.build_trx(0, True) == "TRX:0,true,tci;"
    assert tci.build_rx_filter_band(0, 100, 3100) == "RX_FILTER_BAND:0,100,3100;"
    assert tci.parse_command("vfo:0,0,7172000;") == ("VFO", ["0", "0", "7172000"])
    assert tci.parse_command("READY;") == ("READY", [])


def test_audio_config_requests_float32_mono() -> None:
    commands = tci.build_audio_config(sample_rate=48000, channels=1)
    assert "AUDIO_STREAM_SAMPLE_TYPE:float32;" in commands
    assert "AUDIO_STREAM_CHANNELS:1;" in commands
    assert commands[-1] == "AUDIO_START:0;"


def test_stream_header_round_trip() -> None:
    header = tci.StreamHeader(
        receiver=0, sample_rate=48000, format=tci.SampleType.FLOAT32,
        codec=0, crc=0, length=512, type=tci.StreamType.TX_AUDIO_STREAM,
        channels=1, count=7,
    )
    payload = np.arange(512, dtype="<f4").tobytes()
    parsed, parsed_payload = tci.parse_stream(tci.build_stream(header, payload))
    assert parsed == header
    assert bytes(parsed_payload) == payload


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list = []

    async def send(self, data) -> None:
        self.sent.append(data)


def test_chrono_answers_exact_length_then_unkeys() -> None:
    client = TciClient(TciConfig(), lambda _s: None, lambda _n, _a: None, lambda _b: None)
    chunks = [np.full(512, 0.5, np.float32), None]
    client._tx_source = lambda _length: chunks.pop(0)
    client._keyed = True
    socket = _FakeSocket()

    asyncio.run(client._answer_chrono(socket, 512))
    header, payload = tci.parse_stream(socket.sent[0])
    assert header.length == 512
    assert header.type == tci.StreamType.TX_AUDIO_STREAM
    assert len(payload) == 512 * 4

    asyncio.run(client._answer_chrono(socket, 512))
    assert socket.sent[1] == tci.build_trx(0, False)
    header, payload = tci.parse_stream(socket.sent[2])
    assert header.length == 0
    assert payload == b""


def test_chrono_without_key_sends_zero_packet() -> None:
    client = TciClient(TciConfig(), lambda _s: None, lambda _n, _a: None, lambda _b: None)
    socket = _FakeSocket()
    asyncio.run(client._answer_chrono(socket, 512))
    header, payload = tci.parse_stream(socket.sent[0])
    assert header.length == 0
    assert payload == b""
