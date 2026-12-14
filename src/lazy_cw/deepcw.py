"""ctypes binding for deepcw-engine's streaming C decoder."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = PROJECT_ROOT / "deepcw-engine"
LIB_PATH = ENGINE_DIR / "example" / "build" / "libdeepcw.so"

MODELS = {
    "narrow": (ENGINE_DIR / "model_narrow.onnx", ENGINE_DIR / "model_narrow.onnx.json"),
    "full": (ENGINE_DIR / "model.onnx", ENGINE_DIR / "model.onnx.json"),
}

TEXT_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
FLOAT_P = ctypes.POINTER(ctypes.c_float)
PCM16_P = ctypes.POINTER(ctypes.c_int16)


class Decoder:
    """One deepcw decoder instance. Single-threaded, like the C library."""

    def __init__(self, model: str = "narrow", lib_path: Path = LIB_PATH) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
        self.model_path, self.metadata_path = MODELS[model]
        if not lib_path.is_file():
            raise RuntimeError(
                f"{lib_path} is missing; build it with: make -C deepcw-engine/example"
            )
        if not self.model_path.is_file():
            raise RuntimeError(f"model not found: {self.model_path}")

        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.deepcw_decoder_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        self.lib.deepcw_decoder_create.restype = ctypes.c_void_p
        self.lib.deepcw_decoder_destroy.argtypes = [ctypes.c_void_p]
        self.lib.deepcw_decoder_destroy.restype = None
        self.lib.deepcw_decoder_reset.argtypes = [ctypes.c_void_p]
        self.lib.deepcw_decoder_reset.restype = None
        self.lib.deepcw_feed.argtypes = [
            ctypes.c_void_p, FLOAT_P, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, TEXT_CALLBACK, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        self.lib.deepcw_feed.restype = ctypes.c_int
        self.lib.deepcw_decode_wav.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, TEXT_CALLBACK, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        self.lib.deepcw_decode_wav.restype = ctypes.c_int

        err = ctypes.create_string_buffer(1024)
        self._handle = self.lib.deepcw_decoder_create(
            bytes(self.model_path), bytes(self.metadata_path), err, len(err)
        )
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", "replace"))

    def _callback(self, on_text: Callable[[str], None]):
        def receive(text, _user) -> None:
            if text:
                on_text(text.decode("utf-8", "replace"))
        return TEXT_CALLBACK(receive)

    def feed(
        self,
        samples: np.ndarray,
        rate: int = 3200,
        channels: int = 1,
        final: bool = False,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        callback = self._callback(on_text or (lambda _text: None))
        err = ctypes.create_string_buffer(1024)
        rc = self.lib.deepcw_feed(
            self._handle, samples.ctypes.data_as(FLOAT_P), len(samples),
            rate, channels, int(bool(final)), callback, None, err, len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", "replace"))

    def decode_wav(self, path: Path, on_text: Callable[[str], None]) -> None:
        callback = self._callback(on_text)
        err = ctypes.create_string_buffer(1024)
        rc = self.lib.deepcw_decode_wav(
            self._handle, bytes(Path(path)), callback, None, err, len(err)
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", "replace"))

    def reset(self) -> None:
        self.lib.deepcw_decoder_reset(self._handle)

    def close(self) -> None:
        if self._handle:
            self.lib.deepcw_decoder_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> Decoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
