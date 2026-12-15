# Anomaly-to-Action Energy Guardian

Software-only smart electricity monitoring, leak-free 15-minute load forecasting, explainable anomaly detection, and safety-gated control platform for offices, college campuses, and hostels. Trained and evaluated on real recorded telemetry (**CU-BEMS** main office building, plus **I-BLEND**, **BDG2**, **LEAD1.0**, and **Open-Meteo** weather), it pairs per-class LightGBM forecasters (`0.0458` whole-building WAPE) and calibrated `waste` vs `check this` alerting with an MQTT + SQLite digital twin simulating `'with action'` energy savings beside untouched recorded data.

## Key Capabilities
- **Forecasting & Drift (`src/emgmt/models/`):** Strict chronological 60/20/20 splits (`config/split.json`), zero-leakage lags/rolling features, per-class LightGBM + Optuna (falling back to 4-week seasonal or OLS baselines), I-BLEND unmetered residual (`0.0879` WAPE), and BDG2 zero-shot onboarding.
- **Detection & Explainability (`src/emgmt/detect/`):** Calibrated 5-tier thresholds (`0.94` clean FA/day), 2-bin persistence, CUSUM creeping draw, Isolation Forests, operational rules, templated reasons, and `waste` vs `check this` classification.
- **Safety-Gated Control & Dashboard (`dashboard/app.py`, `src/emgmt/control/`):** `suggest_only` default, restricted-zone bans (servers, labs, medical, lifts, fire/emergency), manual override pauses, kill switch, QoS-1 MQTT (`Mosquitto`) + SQLite WAL logging, 6-tab Streamlit/Plotly console, and privacy-first optional YOLO occupancy counts (frames discarded immediately).

## Folder Structure
```text
config/                  # settings.yaml, tariff.yaml, registry.yaml, split.json
dashboard/               # Streamlit + Plotly facility manager console (app.py)
data/                    # Local datasets (gitignored; see data/README.md + scripts/download_data.py)
docs/                    # Architecture/data notes, guides, milestone logs, screenshots
models/                  # JSON configs & <25 MB trained .joblib bundles
reports/                 # Forecast, detection, and 109-day test-split savings reports
sandbox/boptest_demo/    # Throwaway BOPTEST closed-loop demo & evidence (outputs/, panel.py)
scripts/                 # download_data.py, build_features.py, train_forecasts.py, retrain.py, eval
src/emgmt/               # Core Python package (io, data, features, models, detect, stream, control, savings, occupancy)
tests/                   # Automated pytest verification suite
tasks.py                 # Cross-platform task runner (setup, test, lint, smoke, run, demo, stop)
```

## Setup & Installation
Prerequisites: **Python 3.11** and **Eclipse Mosquitto** (`localhost:1883` for MQTT integration checks).
```powershell
git clone <https://github.com/MahaChamarty/Smart-Electricity-Management/>
cd "Smart Electricity Management"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the Dashboard & Tests
- **Launch Main Facility Dashboard (`http://127.0.0.1:8501`):**
  ```powershell
  .\.venv\Scripts\python.exe tasks.py run      # or: tasks.py demo (held-out day 2019-09-20)
  .\.venv\Scripts\python.exe tasks.py stop     # stop background services cleanly
  ```
- **Run Closed-Loop BOPTEST Demo Panel (`http://127.0.0.1:8502`):**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run sandbox/boptest_demo/panel.py --server.port 8502
  ```
- **Run Tests & Smoke Check:**
  ```powershell
  .\.venv\Scripts\python.exe tasks.py test
  .\.venv\Scripts\python.exe tasks.py smoke
  ```

## Reproducing Data & Models
Raw datasets are excluded from Git. To re-download **CU-BEMS** (Bangkok office, *Scientific Data* 2020, `10.1038/s41597-020-00582-3`) and support datasets (**I-BLEND**, **BDG2**, **LEAD1.0**, **Open-Meteo**), inspect [data/README.md](data/README.md) and run:
```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/inspect_data.py
.\.venv\Scripts\python.exe scripts/build_features.py
```
To regenerate or retrain the `.joblib` model binaries under `models/` from processed features:
```powershell
.\.venv\Scripts\python.exe scripts/train_forecasts.py
.\.venv\Scripts\python.exe scripts/retrain.py
```

## Limits & Disclosures
- **BOPTEST Demo Sandbox:** The closed-loop sandbox (`sandbox/boptest_demo/`) runs against a **simulated building (BOPTEST `bestest_air`, not real data)** under TMY3 weather, with **HVAC-only** controllable actuators (`lighting`/`plug` non-controllable) and **scripted approval** (`auto_after_hours`) on an **injected, synthetic** fault.
- **Recorded Telemetry Stream:** CU-BEMS hardware does not accept commands; savings compare untouched recorded data against a parallel simulated `'with action'` stream (`1.72–6.87 kWh` on chosen hero day `2019-09-20`; `512.88–2,051.56 kWh` across all 109 held-out test days under 25%–100% acceptance with `15%` rebound).
- **Tariff & Setpoints:** Currency figures apply an illustrative Maharashtra HT tariff ([config/tariff.yaml](config/tariff.yaml)) to a Bangkok building; working-hour `+2 °C` cooling setback savings (`12%`) assume the US DOE / ASHRAE commercial rule of thumb.

## Team
- **Member 1:** `<Ch.Sri Mahalakshmi>`
- **Member 2:** `<B.Teja Sri Durga>`
- **Member 2:** `<V.Hasmitha>`
- 
