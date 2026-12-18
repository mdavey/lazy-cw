# Lazy CW

A Python desktop CW station for an ExpertSDR3/SunSDR radio.

- Uses TCI for audio and CAT commands, and DeepCW Engine for decoding ([C Port](https://github.com/mdavey/deepcw-engine) forked from [e04/deepcw-engine](https://github.com/e04/deepcw-engine)).

![Lazy CW screenshot](screenshot.png)


## Requirements

- Linux, Python 3.13+ and Tk 8.6+
- PortAudio runtime for the monitor (`libportaudio2` on Debian/Ubuntu; not needed when `monitor = false` or with `--wav`)
- a C compiler and GNU make, for the DeepCW shared library
- [uv](https://docs.astral.sh/uv/)


## Setup

```bash
git clone --recurse-submodules https://github.com/mdavey/lazy-cw.git

# If you cloned without submodules, run:
# git submodule update --init --recursive

uv sync
make -C deepcw-engine
```

## Run

```bash
uv run lazy-cw
```

Start ExpertSDR3/SunSDR with its TCI server enabled (default endpoint `127.0.0.1:50001`).

Options:

```text
--config FILE            config file (default ~/.config/lazy-cw/config.toml)
--host HOST              TCI server host (default 127.0.0.1)
--port PORT              TCI server port (default 50001)
--model narrow|full      DeepCW model (default narrow; full covers 400-1200 Hz)
--no-setup-radio         do not set DIGU / 100–3100 Hz filter on connect
--wpm N                  default sending speed (default 18)
--wav FILE               decode a WAV to stdout and exit (no GUI)
--wav-offset HZ          CW tone offset in the WAV; runs the same bandpass/shift chain as the live app
```

### Settings

On first run, `~/.config/lazy-cw/config.toml` is created:

```toml
tci_host = "127.0.0.1"
tci_port = 50001
monitor = true
wpm = 18
```

> `wpm` must be one of: 5, 8, 10, 12, 15, 18, 20, 23, 25, 28, 30, 35, 40, 45, 50.

Command-line options override the config file. A custom `--config` file must already exist; the default file is created on first run.


## Using Lazy CW

1. Tune the radio by clicking on the VFO or using the mouse wheel to select a frequency.
2. Click on the waterfall to select a CW signal.  You can nudge the bandpass using the mouse wheel or the left/right arrow keys.
3. Click on the entry box, or press `Enter`, to enter Tx mode.  Entering text will immediately start sending CW.
4. Press `Esc` to leave Tx mode (it will also immediately stop transmitting).

### Keyboard shortcuts

- Enter focuses the input
- Esc stops and unfocuses it
- Left/Right arrows move the audio offset (Shift+Left/Right moves by 10 Hz)
- Up/Down arrows tune the VFO by 1 kHz
- Ctrl+-/Ctrl+= adjusts WPM
- Ctrl+M toggles Monitor
- Ctrl+L clears the decoded text


## Troubleshooting

- If the fonts look weird, your virtual environment was probably created with `uv`'s managed Python, which ships Tk without TrueType support.  Try recreating the virtual environment using your system Python.

```bash
rm -rf .venv
uv venv --no-managed-python
uv sync --no-managed-python
```


## Notes

- The yellow lines mark the band the model actually analyses: 25 Hz for the narrow model (787.5–812.5 Hz after shifting) and 800 Hz for the full model (400–1200 Hz).
- Why use the C version of DeepCW-Engine?  I hate the Python ML library ecosystem.  Is that a good reason?  Nope.


## Development

```bash
uv run pytest        # DSP, timing, ring buffer and TCI framing tests
uv run ty check      # type check
```

The `--wav` option is a quick decoder check:

```bash
uv run lazy-cw --model full --wav deepcw-engine/tests/fixtures/cq_700_8k_mono16.wav
uv run lazy-cw --model narrow --wav deepcw-engine/tests/fixtures/message_800_3200_narrow16.wav
```

Recordings from a web SDR usually have the CW tone at an arbitrary audio offset,
outside the model's 400–1200 Hz window. Add `--wav-offset` to run the file
through the same bandpass/shift chain as the live app:

```bash
uv run lazy-cw --wav path/to/recording.wav --wav-offset 1600
```


## AI Disclaimer

This project was created with the assistance of LLMs.


## License

MIT. See [LICENSE](LICENSE).
