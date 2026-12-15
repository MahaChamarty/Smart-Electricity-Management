# Smart Electricity Management

Software-only smart electricity monitoring, forecasting, anomaly explanation, and safety-gated control platform for **facility and energy managers** in offices, college campuses, hostels, and commercial buildings. Built for the **ML Empowerment Build Challenge 4.0**.

---

## Key Capabilities
- **15-Minute Completed-Bin Forecasting:** Per-class LightGBM + Optuna models across 120 submetered loads (`0.0458` bottom-up whole-building WAPE, beating baselines on `113/120` loads) plus I-BLEND unmetered residual (`0.0879` WAPE) and 4-tier zero-shot BDG2 onboarding (`0.3449` WAPE).
- **Calibrated Detection & Plain-Language Triage:** Training-fitted thresholds (5-tier fallback), 2-bin persistence, CUSUM creeping-draw alerts, Isolation Forests, outage/recovery suppression, and `waste` vs `check this` classification (`0.94` clean test FA/day, `88.0%` injected fault recall / `100.0%` non-rule Group B recall).
- **Safe Digital-Twin Control Loop:** MQTT `QoS=1` (`paho-mqtt` + Eclipse Mosquitto) + SQLite (`data/processed/events.db`) running a parallel simulated `'with action'` stream beside untouched recorded telemetry, with global kill switch, manual override pauses, cooldowns, ACK/retries, undo, and hard bans on critical areas (server rooms, labs, medical, lifts, fire/emergency).
- **Facility Manager Console & Weekly Reports:** 6-tab Streamlit + Plotly dashboard (**Overview**, **Zones and loads**, **Alerts**, **Savings and budget**, **Occupancy**, **Settings**), offline-safe live weather panel, training-period budget tracker, and HTML/PDF report export.

---

## System Architecture

```mermaid
flowchart LR
    A["Real Recorded Datasets<br/>(CU-BEMS, I-BLEND, BDG2, LEAD1.0)"] --> B["Ingestion & Quality<br/>(W / Wh, 15-min Bins, ok/suspect/outage)"]
    B --> C["Leak-Free Features & Models<br/>(LightGBM + Baselines + Drift)"]
    W["Open-Meteo Weather<br/>(Live / Cached Offline)"] --> UI

    subgraph Runtime ["One-Command Runtime (`tasks.py run` / `tasks.py demo`)"]
      R["ScenarioReplayer<br/>(Single Simulated Clock)"] -->|"MQTT QoS=1"| M["Mosquitto Broker<br/>(localhost:1883)"]
      CAM["Local YOLO Occupancy<br/>(Opted-In Only, 1 Int Count)"] -->|"emgmt/occupancy/*"| M
      M --> S["ModelService + ReorderBuffer<br/>(M4 Detectors + Occupancy Gate)"]
      S --> E["ActionEngine<br/>(suggest_only / Kill Switch / Overrides)"]
      E --> V["VirtualLoadManager<br/>(Recorded vs Simulated 'With Action')"]
      S & E & V --> DB[("SQLite WAL<br/>events.db")]
      DB --> UI["Streamlit + Plotly Console<br/>(127.0.0.1:8501)"]
    end
```

---

## Setup (Fresh Clone on Windows / Python 3.11)

> Note: `make` is not installed by default on Windows, so cross-platform [tasks.py](tasks.py) implements `setup`, `test`, `lint`, `smoke`, `run`, `demo`, `run-backend`, and `stop`.

1. **Install prerequisites** (once per machine):
   - **Python 3.11**: `winget install Python.Python.3.11`
   - **Eclipse Mosquitto MQTT broker**: `winget install EclipseFoundation.Mosquitto`
2. **Clone and create virtual environment:**
   ```powershell
   git clone <your-repo-url>
   cd "Smart Electricity Management"
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe tasks.py setup
   ```
3. **Verify environment, tests, and smoke check:**
   ```powershell
   .\.venv\Scripts\python.exe tasks.py test
   .\.venv\Scripts\python.exe tasks.py smoke
   ```
   *(On a fresh clone before downloading datasets, broker/data-dependent integration checks skip cleanly while offline unit checks pass; `smoke` verifies Parquet, live Mosquitto MQTT pub/sub, and headless Streamlit.)*

---

## How to Run

### Quick Launch (Works Immediately on a Fresh Clone)
```powershell
# Launch Mosquitto check + backend (if data/models exist, else prototype mode) + Streamlit dashboard
.\.venv\Scripts\python.exe tasks.py run
```
Open **`http://127.0.0.1:8501`**. Stop everything cleanly with `Ctrl+C` or from a second terminal:
```powershell
.\.venv\Scripts\python.exe tasks.py stop
```

### Hero Demo Mode (Real CU-BEMS Day `2019-09-20`)
After reproducing the datasets and models below:
```powershell
.\.venv\Scripts\python.exe tasks.py demo
```
For standalone backend scenario replay directly to SQLite + `reports/m5_backend_demo.json`:
```powershell
.\.venv\Scripts\python.exe tasks.py run-backend
```

---

## Reproducing Full Results from Raw Datasets

If starting from a fresh clone (`data/` and `models/` excluded via `.gitignore`):
```powershell
# 1. Download CU-BEMS, I-BLEND, BDG2, LEAD1.0, and Open-Meteo archive weather (~1.6 GB)
.\.venv\Scripts\python.exe scripts/download_data.py

# 2. Inspect, clean, flag quality, build 15-min bins & leak-free features
.\.venv\Scripts\python.exe scripts/inspect_data.py
.\.venv\Scripts\python.exe scripts/build_features.py

# 3. Train per-class LightGBM + Optuna models, baselines, residual & BDG2 onboarding
.\.venv\Scripts\python.exe scripts/train_forecasts.py

# 4. Generate clean-day list, inject deterministic synthetic faults, evaluate M4 + LEAD1.0
.\.venv\Scripts\python.exe scripts/generate_clean_days.py
.\.venv\Scripts\python.exe scripts/run_detection_eval.py

# 5. Compute full 109-day test-set savings ranges & training budget comparison
.\.venv\Scripts\python.exe scripts/compute_full_test_savings.py
```
Key outputs are consolidated in [reports/results_summary.md](reports/results_summary.md).

---

## Data Sources & Licences

| Dataset | Scope | Licence / Citation |
|---|---|---|
| **CU-BEMS** (Main) | Chulalongkorn Univ. Bangkok (120 loads, 33 zones, 1-min kW, Jul 2018–Dec 2019) | Academic research archive (`10.1038/s41597-020-00582-3`) |
| **I-BLEND** | IIIT-Delhi campus (7 buildings, 1-min power, UPS meters, 10-min occupancy) | **CC0 1.0** (`10.1038/sdata.2019.15`) |
| **BDG2** | 1,636 buildings hourly meters & metadata | **CC BY 4.0** / CC BY-SA 4.0 (`10.5281/zenodo.3887306`) |
| **LEAD1.0** | 200 hourly commercial meters with labelled anomalies | Open academic release (`10.1145/3538637.3539761`) |
| **Open-Meteo** | Bangkok & Delhi hourly historical archive + live panel API | **CC BY 4.0** (Copernicus ERA5) |

---

## Privacy Design
- **Zero video recording & zero face recognition:** Optional local OpenCV + Ultralytics YOLO (`classes=[0]` person-only) discards every frame immediately and emits a single integer count per zone per interval (live preview supports box blurring `--blur`).
- **Opt-in & sensitive-area protection:** Camera counting is **off by default** (`camera_enabled: false` in [config/settings.yaml](config/settings.yaml)); washrooms, changing rooms, private offices, and medical areas are excluded at configuration validation time.
- **Serve-time gating only:** Live counts follow a 3-tier trust order (`camera` → `aggregate` → `schedule`) with 2-bin debounce and TTL expiry, and never enter CU-BEMS model features.

---

## Limitations & Disclosures
- Recorded historical telemetry cannot physically actuate, so all savings use a parallel simulated `'with action'` stream beside untouched recorded values.
- Hero day **`2019-09-20`** was deliberately chosen via the largest natural after-hours waste rule; full 109-day test-split metrics (`512.88 – 2,051.56 kWh` net savings) are always reported alongside it.
- Tariff calculations (`Maharashtra, India` commercial HT ToD + `INR 350/kVA` demand charge at `0.90` PF in [config/tariff.yaml](config/tariff.yaml)) produce **illustrative INR amounts** for a Bangkok office (`kWh` and `peak kW` are primary outputs), and `+2 °C` setback savings (`12%`) assume the US DOE / ASHRAE commercial rule of thumb.
- Full details live in [docs/limits_slide.md](docs/limits_slide.md).

---

## Project Structure

```text
config/           # settings.yaml, tariff.yaml, registry.yaml (120 loads), split.json
dashboard/        # Streamlit + Plotly 6-tab facility manager console (app.py)
docs/             # PROGRESS.md, data_note.md, demo_script.md, limits_slide.md, milestones/, screenshots/
reports/          # results_summary.md, forecast_metrics.csv, detection_metrics.csv, full_test_savings.json
scripts/          # download, inspect, features, train, eval, run_backend, run_all, live_daemon, stop_all
src/emgmt/        # Core package (io, data, features, models, detect, stream, control, savings, occupancy, dashboard)
tests/            # pytest suites (units, config, quality, binning, schedules, leakage, M3, M5, M6)
tasks.py          # Cross-platform task runner (setup, test, lint, smoke, run, demo, run-backend, stop)
```

---

## Team

<!-- Fill in team members, roles, and links before Devpost submission -->
- **Member 1:** `<Name>` — `<Role>`
- **Member 2:** `<Name>` — `<Role>`
