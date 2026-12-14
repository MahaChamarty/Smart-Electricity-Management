# Smart Electricity Management

Software-only smart electricity management platform for organisations (offices, college campuses, hostels, and commercial buildings). Monitors electricity use by building, floor, zone, and load (AC, lighting, plug loads, pumps, lifts), forecasts expected load on 15-minute completed bins, flags wasteful or abnormal behaviour with plain-language explanations, and supports safe human-approved or policy-gated control actions.

## Environment Setup (Windows / Python 3.11)

1. Install **Python 3.11** and **Eclipse Mosquitto** (`EclipseFoundation.Mosquitto`) if not already present.
2. Create and activate the virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install pinned dependencies and verify workspace directories:
   ```powershell
   python tasks.py setup
   ```

## Common Commands

Because `make` is not installed by default on Windows, use `tasks.py` as the task runner:

- **Run unit tests**: `python tasks.py test`
- **Run linter**: `python tasks.py lint`
- **Run smoke test** (Parquet + MQTT + headless Streamlit): `python tasks.py smoke`
- **Run pipeline** (placeholder until later milestones): `python tasks.py run`

## Project Layout

- `config/` — YAML configuration files (`settings.yaml`, `tariff.yaml`, `registry.yaml`)
- `src/emgmt/` — Core Python package (`io`, `data`, `features`, `models`, `detect`, `stream`, `control`, `savings`, `occupancy`, `config.py`, `units.py`)
- `scripts/` — Operational and smoke-test scripts
- `tests/` — `pytest` unit and verification tests
- `dashboard/` — Streamlit + Plotly UI (upcoming milestone)
- `docs/` — Progress checklist (`PROGRESS.md`) and milestone logs (`docs/milestones/`)
