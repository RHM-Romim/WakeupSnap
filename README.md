# WakeupSnap

[![CI](https://github.com/RHM-Romim/WakeupSnap/actions/workflows/ci.yml/badge.svg)](https://github.com/RHM-Romim/WakeupSnap/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/RHM-Romim/WakeupSnap?color=0284c7)](https://github.com/RHM-Romim/WakeupSnap/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-0f766e)](https://github.com/RHM-Romim/WakeupSnap)
[![Python](https://img.shields.io/badge/python-3.11%2B-38bdf8)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981)](LICENSE)

A modern Windows desktop application that listens for your **finger snap** in real time and instantly launches (or focuses) **Antigravity** or any configured Windows application — featuring a guided **8-snap + 15-second voice calibration** so normal conversation never triggers false launches.

## Key Features

- **High-Pass (>1.2 kHz) Onset Detection & Scale-Invariant DSP**: Uses a zero-allocation circular ring buffer and 15 scale-invariant acoustic shape features (crest factor, high-frequency crest factor, attack sharpness, 40 ms & 90 ms decay ratios, energy concentration, spectral band ratios, HF-to-LF log ratio, centroid, flatness, and zero-crossing rate) so loud speech cannot masquerade as a snap while quiet desk-distance snaps still trigger.
- **4-Step Personalized Calibration Wizard**:
  1. **Mic Check** — live waveform preview before recording.
  2. **8-Snap Training** — records 8 finger snaps from your normal desk distance with live `Hz` & snap-band feedback and automatic low-frequency rejection.
  3. **15-Second Voice Training** — learns your speaking voice, plosives, and room acoustics to build a class-balanced L2-regularized classifier + Mahalanobis snap envelope guard.
  4. **Summary Report** — displays snap-vs-voice separation quality and auto-calibrated threshold.
- **Single-Snap & Double-Snap Trigger Modes**: Instant single-snap launch or ultra-safe double-snap mode with configurable double-snap window, echo debounce, and launch cooldown.
- **Smart Windows App Launcher**: Auto-discovers **Antigravity**, VS Code, Windows Terminal, Chrome, and Notepad, or browse for any `.exe`, `.lnk`, script, or command — with Win32 window focusing when the app is already open.
- **Modern PySide6 Dark UI**: 3-tab Windows 11-styled interface (**Dashboard**, **App & Settings**, **Activity Log**), live 52-bar waveform visualizer, system tray background listening, **auto-listen on open**, and **Launch with Windows** startup toggle.

## Download (Windows Portable)

Download the latest ready-to-run Windows build from the [Releases page](https://github.com/RHM-Romim/WakeupSnap/releases):

1. Download `WakeupSnap-v1.0.0-win64.zip`.
2. Extract it anywhere and run `WakeupSnap.exe`.
3. Click **Calibrate (8 Snaps + 15s Voice)** once, then click **Start Listening**.

## Quick Start (From Source)

```powershell
# 1. Clone the repository
git clone https://github.com/RHM-Romim/WakeupSnap.git
cd WakeupSnap

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 4. Run WakeupSnap
python -m wakeupsnap
```

## Running Tests

```powershell
pytest -v
```

## Building the Standalone Windows `.exe`

```powershell
.\scripts\build_exe.ps1
```

The standalone bundle is output to `dist\WakeupSnap\WakeupSnap.exe`.

## Laptop Microphone Tip (Lenovo / Realtek)

Many Windows laptops enable **Audio Enhancements / AI Noise Cancellation** on built-in microphone arrays, which actively filters out sharp non-voice sounds like finger snaps. If your snaps barely register on the live waveform:

1. Click **Mic Settings** inside WakeupSnap (opens Windows Sound Settings).
2. Select your microphone → set **Audio enhancements** to **Off**.
3. Ensure **Input volume** is set around **80–100%**, then run Calibration.

## Project Structure

```text
WakeupSnap/
├── .github/
│   ├── ISSUE_TEMPLATE/        # Bug report & feature request templates
│   └── workflows/ci.yml       # Windows GitHub Actions pytest CI
├── LICENSE                    # MIT License
├── pyproject.toml             # Package metadata & dependencies
├── scripts/
│   ├── build_exe.ps1          # PyInstaller standalone Windows .exe builder
│   ├── generate_icon.py       # Multi-resolution .ico generator
│   └── run.ps1                # Quick windowless dev launcher
├── src/
│   └── wakeupsnap/
│       ├── __main__.py
│       ├── app.py
│       ├── assets/            # Application .ico icon
│       ├── core/              # Typed models, paths, atomic JSON config
│       ├── audio/             # Mic capture, DSP features, classifier, calibration, trigger
│       ├── launcher/          # Windows app launcher, window focusing, presets, startup
│       └── ui/                # PySide6 dark theme, widgets, calibration wizard, dashboard
└── tests/                     # Automated DSP, classifier, calibration, trigger, config & UI tests
```

## License

Released under the [MIT License](LICENSE).
