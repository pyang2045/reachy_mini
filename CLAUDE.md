# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Reachy Mini is an open-source Python SDK and daemon for controlling the Reachy Mini expressive robot (6-DOF head via Stewart platform, body rotation, 2 antenna motors). Hardware variants: **Lite** (USB to laptop) and **Wireless** (onboard CM4, WiFi). Read `AGENTS.md` for full app development guidance and AI agent instructions.

## Build & Install

```bash
# Install in development mode (use venv or uv)
pip install -e . --group dev

# Install with optional extras
pip install -e ".[mujoco,placo_kinematics]" --group dev
```

## Linting & Type Checking

```bash
# Ruff linter (matches CI and pre-commit)
ruff check --select I --select D --ignore D203 --ignore D213 src/
ruff format src/

# Type checking
mypy --install-types --non-interactive
```

Ruff version is pinned to `0.12.0` across pre-commit, CI, and pyproject.toml — keep them in sync. Pre-commit hooks run `ruff-check` and `ruff-format` automatically.

## Testing

```bash
# Run unit tests (default — no hardware needed)
pytest -vv -m 'not audio and not video and not audio_gstreamer and not video_gstreamer and not wireless and not wireless_gstreamer' --tb=short

# Run a single test file
pytest tests/unit_tests/test_collision.py -vv

# Run a single test
pytest tests/unit_tests/test_collision.py::test_name -vv
```

Tests requiring hardware are marked: `audio`, `video`, `audio_gstreamer`, `video_gstreamer`, `wireless`, `wireless_gstreamer`. CI runs on Python 3.10 across Ubuntu and macOS with `MUJOCO_GL=disable`.

## Architecture

```
src/reachy_mini/
├── reachy_mini.py          # Main SDK class (ReachyMini) — user-facing API
├── daemon/                 # REST/WebSocket daemon (FastAPI + uvicorn)
│   ├── app/                # FastAPI app, routers, services, dashboard
│   │   └── main.py         # Entry point: `reachy-mini-daemon`
│   ├── backend/            # Hardware abstraction: robot/, mujoco/, mockup_sim/
│   └── daemon.py           # Daemon orchestration
├── io/                     # Communication layer (Zenoh pub/sub)
│   ├── zenoh_client.py     # Client side (SDK → daemon)
│   └── zenoh_server.py     # Server side (daemon → hardware)
├── kinematics/             # Stewart platform IK: analytical, placo, neural net
├── motion/                 # Motion primitives: goto interpolation, moves, recorded moves
├── media/                  # Audio (sounddevice/GStreamer) and camera (OpenCV/GStreamer/WebRTC)
├── apps/                   # App assistant CLI: `reachy-mini-app-assistant`
│   ├── templates/          # Jinja2 app scaffolding templates
│   └── sources/            # App sources (HF Spaces, local venv)
├── tools/                  # Motor flashing, scanning, setup utilities
└── utils/                  # Constants, interpolation, hardware config, URDF parsing
```

**Key data flow:** `ReachyMini` (SDK client) → Zenoh pub/sub → Daemon → Backend (robot/mujoco/mockup) → Hardware.

**CLI entry points** (defined in `pyproject.toml [project.scripts]`):
- `reachy-mini-daemon` — starts the daemon (FastAPI at port 8000)
- `reachy-mini-app-assistant` — scaffolds new apps
- `reachy-mini-reflash-motors` — motor firmware tool

## CI Workflows

- **lint.yml**: Ruff + mypy on push/PR to `src/`, `tests/`, `pyproject.toml`
- **pytest.yml**: Unit tests on PR (Ubuntu + macOS, Python 3.10)
- **uv-lock-check.yml**: Validates `uv.lock` stays in sync with `pyproject.toml`
- **wheels.yml**: Builds distribution packages
- **build_documentation.yml**: Builds docs on changes to `docs/`

## Key Conventions

- Python >=3.10, source layout in `src/`
- Motion API: `goto_target()` for smooth interpolation (>=0.5s), `set_target()` for real-time control loops (10Hz+)
- Apps must be created via `reachy-mini-app-assistant`, never manually
- `agents.local.md` stores per-user robot config (gitignored); `agents.local.md.template` is the reference
- Docs live in `docs/source/` (Sphinx/Markdown), published to HuggingFace
