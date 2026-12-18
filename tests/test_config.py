from __future__ import annotations

from pathlib import Path

import pytest

from lazy_cw import config
from lazy_cw.config import ConfigError, Settings, default_path, ensure_config, load, save


def test_default_path_uses_xdg(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert default_path() == tmp_path / "lazy-cw" / "config.toml"


def test_first_run_creates_commented_template(tmp_path: Path) -> None:
    path = tmp_path / "lazy-cw" / "config.toml"
    settings = ensure_config(path)
    assert settings == Settings()
    text = path.read_text()
    assert "# TCI server host" in text
    assert "monitor = true" in text
    assert "wpm = 18" in text
    assert load(path) == settings


def test_load_reads_overrides_and_save_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        'tci_host = "radio.local"\ntci_port = 40001\nmonitor = false\nwpm = 25\n'
    )
    settings = load(path)
    assert settings == Settings("radio.local", 40001, False, 25)
    save(path, Settings("192.168.1.5", 50002, True, 30))
    assert load(path) == Settings("192.168.1.5", 50002, True, 30)
    assert "wpm = 30" in path.read_text()


@pytest.mark.parametrize(
    "text",
    [
        "bogus = 1\n",
        'tci_host = ""\n',
        "tci_port = true\n",
        "tci_port = 0\n",
        "monitor = 1\n",
        "wpm = 20.5\n",
        "wpm = 21\n",
        "wpm = true\n",
        "not toml [",
    ],
)
def test_load_rejects_bad_config(tmp_path: Path, text: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load(path)


def test_defaults_are_monitor_on_and_18_wpm() -> None:
    assert config.Settings().monitor is True
    assert config.Settings().wpm == 18
