# Lazy CW

A desktop CW station for an ExpertSDR3/SunSDR radio, built on TCI:

- live waterfall of the demodulated SSB audio (0–3200 Hz, newest at the top)
- click a signal to bandpass and shift it to the DeepCW model's tone, then decode
- decoded text with timestamps and the signal's RF frequency
- type a reply; it is keyed as audio on the same offset, so the radio never retunes
- optional speaker monitor of the audio sent to the decoder, plus a 700 Hz local sidetone while sending

The radio stays in a 3 kHz SSB mode (`DIGU`), which makes several CW signals
visible at once. Selecting one is a click, and the reply lands on that same RF
frequency because the TX sidetone uses the same audio offset.

## Requirements

- Linux desktop with system Python 3.14 and Tk 8.6 (`python3-tk` on Debian/Ubuntu)
- PortAudio runtime for the monitor (`libportaudio2` on Debian/Ubuntu)
- a C compiler and GNU make, for the DeepCW shared library
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
make -C deepcw-engine                 # builds libdeepcw.so, libdeepcw.a, CLI
```

`deepcw-engine` is a git submodule (the `c-port` branch of the forked DeepCW
engine). A fresh checkout needs:

```bash
git clone --recurse-submodules <lazy-cw-url>
```

The project pins Python 3.14 and `python-preference = "system"` in
`pyproject.toml`. uv's downloadable Pythons ship Tk 9.0 built without Xft, so
Tk sees only the `fixed` bitmap font and all text renders badly. The system
Python here has Tk 8.6 with TrueType fonts. Check it with:

```bash
uv run python -c 'import tkinter as tk; from tkinter import font; r=tk.Tk(); print(len(font.families(r)))'
```

A healthy Tk reports hundreds of font families, not `1`.

The app uses the narrow model (`deepcw-engine/model_narrow.onnx`) by default:
a 25 Hz analysis band shifted to 800 Hz. `--model full` selects
`model.onnx`, whose 400–1200 Hz band is more forgiving when clicking.

## Run

```bash
uv run lazy-cw
```

Options:

```text
--host / --port          TCI endpoint (default 127.0.0.1:50001)
--model narrow|full      DeepCW model (default narrow; full covers 400-1200 Hz)
--no-setup-radio         do not set DIGU / 100-3100 Hz filter on connect
--wpm N                  default sending speed (default 20)
--wav FILE               decode a WAV to stdout and exit (no GUI)
--wav-offset HZ          CW tone offset in the WAV; runs the selector chain
```

On connect the app sends the TCI audio configuration (48 kHz, float32, mono,
512 samples) and, unless `--no-setup-radio` is given, `MODULATION:0,DIGU;` and
`RX_FILTER_BAND:0,100,3100;`.

## Using it

- **Tune** — type a frequency in Hz (or kHz when you include a decimal point)
  and press Tune or Enter. The app sends `VFO:0,0,<hz>;`.
- **Waterfall** — click a CW trace. The yellow lines mark the selected audio
  offset and the model's analysis band. Scroll over the waterfall to nudge the
  offset by 1 Hz.
- **Decoded** — Clear wipes the text. A new heading (timestamp + RF frequency)
  starts when text resumes after 5 seconds, or after you retune or press Clear.
- **Send** — click the input panel and type; each character is keyed immediately
  and queued characters wait their turn. Backspace removes the newest queued
  character, Escape stops transmission and drops the queue. A short hang keeps
  TX keyed between slow keystrokes, and sent characters are logged above with
  the usual timestamp heading. Supported characters are A–Z, 0–9, `, . / ?`
  and spaces.
- **Monitor** — plays the filtered audio that the decoder hears, and mixes in a
  700 Hz sidetone while sending. Default off.
- **Keyboard shortcuts** — shown in the footer:
  Enter focuses the input, Esc stops and unfocuses it, Left/Right moves the
  audio offset (Shift+Left/Right moves by 10 Hz), Up/Down tunes the VFO by 1 kHz,
  Ctrl+-/Ctrl+= adjusts WPM, Ctrl+M toggles Monitor, and Ctrl+L clears the
  decoded text.

PTT is only ever keyed by typing a character; the transmitter is unkeyed on
Escape, window close and TCI disconnect.

## How it works

```text
TCI RX audio (48 kHz)
├─ waterfall: 8192-point Hann FFT, 256 bins, 0–3200 Hz
└─ mix to baseband at the clicked offset
   └─ 1023-tap lowpass (narrow ±100 Hz, full ±400 Hz)
      ├─ shifted to 800 Hz → optional speakers
      └─ decimated to 3200 Hz → deepcw_feed() → text
```

The yellow lines mark the band the model actually analyses: 25 Hz for the
narrow model (787.5–812.5 Hz after shifting) and 800 Hz for the full model
(400–1200 Hz). The lowpass before the decimator is wider so strong neighbours
and the mixer image stay out of the model's spectrogram.
The C decoder runs in a DSP thread; the TCI client, DSP and Tk UI communicate
through queues, and the decoder is reset on every retune.

Sending renders each queued character on demand and answers each TCI
`TX_CHRONO` with exactly the requested number of samples. The keyed tone uses
the selected audio offset, with 5 ms raised-cosine edges.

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

## Troubleshooting

- **Nothing decodes**: the signal must be inside the selected band and the radio
  must be in a wide SSB mode. In narrow CW mode there is only one signal and no
  passband to click through.
- **Garbage or nothing on the full model**: it analyses 400–1200 Hz and the app
  shifts the clicked offset to 800 Hz. Check the click landed on the trace
  rather than beside it.
- **Monitor errors**: no output device, or PortAudio cannot open 48 kHz. The
  decode path keeps working with the monitor off.
- **Library missing**: run `make -C deepcw-engine`.
- **No TCI connection**: the status line shows the error and retries every
  3 seconds.

## Limitations

- One receiver (receiver 0, VFO A) and one decoder model per run.
- The waterfall is the demodulated audio (0–3200 Hz), not an RF panadapter.
- No settings file, recording, or spectrum zoom.

## AI Disclaimer

This project was created with the assistance of LLMs.
