"""TCI 2.x text and binary protocol primitives.

Copied from references/tci_audio_router/tci.py (proven against ExpertSDR3
1.0.12); trimmed to the commands Lazy CW uses and extended with
RX_FILTER_BAND. No I/O in this module.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

HEADER_STRUCT = struct.Struct("<16I")
HEADER_SIZE = HEADER_STRUCT.size
RESERVED_WORDS = 7

DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 1
DEFAULT_PACKET_SAMPLES = 512
DEFAULT_TX_BUFFERING_MS = 100

SUPPORTED_SAMPLE_RATES = (8000, 12000, 24000, 48000)
MIN_PACKET_SAMPLES = 100
MAX_PACKET_SAMPLES = 2048
MIN_TX_BUFFERING_MS = 50
MAX_TX_BUFFERING_MS = 500


class StreamType(IntEnum):
    IQ_STREAM = 0
    RX_AUDIO_STREAM = 1
    TX_AUDIO_STREAM = 2
    TX_CHRONO = 3
    LINEOUT_STREAM = 4


class SampleType(IntEnum):
    INT16 = 0
    INT24 = 1
    INT32 = 2
    FLOAT32 = 3


SAMPLE_SIZES = {
    SampleType.INT16: 2,
    SampleType.INT24: 3,
    SampleType.INT32: 4,
    SampleType.FLOAT32: 4,
}

SAMPLE_TYPE_NAMES = {
    SampleType.INT16: "int16",
    SampleType.INT24: "int24",
    SampleType.INT32: "int32",
    SampleType.FLOAT32: "float32",
}


@dataclass(frozen=True, slots=True)
class StreamHeader:
    receiver: int
    sample_rate: int
    format: int
    codec: int
    crc: int
    length: int
    type: int
    channels: int
    count: int
    reserv: tuple[int, ...] = (0,) * RESERVED_WORDS

    @property
    def sample_size(self) -> int:
        return sample_size(self.format)

    @property
    def payload_length(self) -> int:
        return self.length * self.sample_size


def sample_size(sample_format: int) -> int:
    try:
        return SAMPLE_SIZES[SampleType(sample_format)]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unknown TCI sample format {sample_format!r}") from exc


def parse_stream(data: bytes | memoryview) -> tuple[StreamHeader, memoryview]:
    if len(data) < HEADER_SIZE:
        raise ValueError(f"TCI stream is {len(data)} bytes; need {HEADER_SIZE}")
    words = HEADER_STRUCT.unpack_from(data, 0)
    header = StreamHeader(
        receiver=words[0],
        sample_rate=words[1],
        format=words[2],
        codec=words[3],
        crc=words[4],
        length=words[5],
        type=words[6],
        channels=words[7],
        count=words[8],
        reserv=tuple(words[9:16]),
    )
    return header, memoryview(data)[HEADER_SIZE:]


def build_stream(header: StreamHeader, data: bytes = b"") -> bytes:
    if len(header.reserv) != RESERVED_WORDS:
        raise ValueError(f"TCI header needs {RESERVED_WORDS} reserved words")
    words = (
        header.receiver, header.sample_rate, header.format, header.codec,
        header.crc, header.length, header.type, header.channels, header.count,
        *header.reserv,
    )
    return HEADER_STRUCT.pack(*words) + bytes(data)


RESERVED_COMMAND_CHARS = frozenset(":,;")


def _check_command_atom(value: str) -> None:
    if not value:
        raise ValueError("empty command field")
    if any(char in RESERVED_COMMAND_CHARS for char in value):
        raise ValueError(f"reserved character in command field {value!r}")


def build_command(name: str, *args: object) -> str:
    name = name.strip().upper()
    _check_command_atom(name)
    parts = []
    for arg in args:
        text = ("true" if arg else "false") if isinstance(arg, bool) else str(arg)
        _check_command_atom(text)
        parts.append(text)
    return f"{name}:{','.join(parts)};" if parts else f"{name};"


def parse_command(message: str) -> tuple[str, list[str]]:
    text = message.strip()
    if text.endswith(";"):
        text = text[:-1]
    if not text:
        raise ValueError("empty TCI command")
    name, separator, argument_text = text.partition(":")
    name = name.strip().upper()
    if not name:
        raise ValueError("empty TCI command name")
    if not separator:
        return name, []
    return name, [arg.strip() for arg in argument_text.split(",")]


def parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "on", "yes"):
        return True
    if lowered in ("false", "0", "off", "no"):
        return False
    raise ValueError(f"not a TCI boolean: {value!r}")


def validate_audio_config(
    sample_rate: int, channels: int, packet_samples: int, tx_buffering_ms: int
) -> None:
    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise ValueError(f"sample rate must be one of {SUPPORTED_SAMPLE_RATES}")
    if not 1 <= channels <= 2:
        raise ValueError(f"channels must be 1 or 2, got {channels}")
    if not MIN_PACKET_SAMPLES <= packet_samples <= MAX_PACKET_SAMPLES:
        raise ValueError(f"packet samples must be {MIN_PACKET_SAMPLES}-{MAX_PACKET_SAMPLES}")
    if not MIN_TX_BUFFERING_MS <= tx_buffering_ms <= MAX_TX_BUFFERING_MS:
        raise ValueError(f"TX buffering must be {MIN_TX_BUFFERING_MS}-{MAX_TX_BUFFERING_MS} ms")


def build_audio_config(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    packet_samples: int = DEFAULT_PACKET_SAMPLES,
    tx_buffering_ms: int = DEFAULT_TX_BUFFERING_MS,
    receiver: int = 0,
) -> list[str]:
    validate_audio_config(sample_rate, channels, packet_samples, tx_buffering_ms)
    return [
        build_command("AUDIO_SAMPLERATE", sample_rate),
        build_command("AUDIO_STREAM_SAMPLE_TYPE", SAMPLE_TYPE_NAMES[SampleType.FLOAT32]),
        build_command("AUDIO_STREAM_CHANNELS", channels),
        build_command("AUDIO_STREAM_SAMPLES", packet_samples),
        build_command("TX_STREAM_AUDIO_BUFFERING", tx_buffering_ms),
        build_command("AUDIO_START", receiver),
    ]


def build_audio_stop(receiver: int = 0) -> str:
    return build_command("AUDIO_STOP", receiver)


def build_vfo(receiver: int, channel: int, frequency: int) -> str:
    if channel not in (0, 1):
        raise ValueError(f"VFO channel must be 0 or 1, got {channel}")
    if frequency < 0:
        raise ValueError(f"frequency must be non-negative, got {frequency}")
    return build_command("VFO", receiver, channel, frequency)


def build_modulation(receiver: int, mode: str) -> str:
    return build_command("MODULATION", receiver, mode)


def build_rx_filter_band(receiver: int, low: int, high: int) -> str:
    if high <= low:
        raise ValueError(f"filter high ({high}) must exceed low ({low})")
    return build_command("RX_FILTER_BAND", receiver, low, high)


def build_trx(receiver: int, enabled: bool) -> str:
    return build_command("TRX", receiver, enabled, "tci")
