"""User settings stored in ~/.config/lazy-cw/config.toml."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WPM = 18
WPM_VALUES = (5, 8, 10, 12, 15, 18, 20, 23, 25, 28, 30, 35, 40, 45, 50)
_KEYS = ("tci_host", "tci_port", "monitor", "wpm")


class ConfigError(Exception):
    pass


@dataclass
class Settings:
    tci_host: str = "127.0.0.1"
    tci_port: int = 50001
    monitor: bool = True
    wpm: int = DEFAULT_WPM


def default_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "lazy-cw" / "config.toml"


def render(settings: Settings) -> str:
    steps = ", ".join(str(value) for value in WPM_VALUES)
    host = json.dumps(settings.tci_host)
    return (
        "# Lazy CW settings\n"
        "\n"
        "# TCI server host\n"
        f"tci_host = {host}\n"
        "\n"
        "# TCI server port\n"
        f"tci_port = {settings.tci_port}\n"
        "\n"
        "# Open the audio monitor on startup\n"
        f"monitor = {'true' if settings.monitor else 'false'}\n"
        "\n"
        f"# Sending speed in WPM; one of: {steps}\n"
        f"wpm = {settings.wpm}\n"
    )


def _validate(data: dict) -> Settings:
    unknown = sorted(set(data) - set(_KEYS))
    if unknown:
        raise ConfigError(f"unknown key(s): {', '.join(unknown)}")
    settings = Settings()
    if "tci_host" in data:
        value = data["tci_host"]
        if not isinstance(value, str) or not value:
            raise ConfigError("tci_host must be a non-empty string")
        settings.tci_host = value
    if "tci_port" in data:
        value = data["tci_port"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError("tci_port must be an integer")
        if not 1 <= value <= 65535:
            raise ConfigError("tci_port must be between 1 and 65535")
        settings.tci_port = value
    if "monitor" in data:
        value = data["monitor"]
        if not isinstance(value, bool):
            raise ConfigError("monitor must be true or false")
        settings.monitor = value
    if "wpm" in data:
        value = data["wpm"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value not in WPM_VALUES
        ):
            choices = ", ".join(str(step) for step in WPM_VALUES)
            raise ConfigError(f"wpm must be one of: {choices}")
        settings.wpm = int(value)
    return settings


def load(path: Path) -> Settings:
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(str(exc)) from exc
    return _validate(data)


def save(path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(render(settings), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_config(path: Path) -> Settings:
    if path.exists():
        return load(path)
    settings = Settings()
    save(path, settings)
    return settings
