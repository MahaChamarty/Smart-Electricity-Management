# Transparency, Scope & Limitations (`docs/limits_slide.md`)

Everything shown in the console is explicitly labelled as **recorded**, **simulated 'with action'**, **injected/synthetic**, or **`demo-only`**.

## 1. Data Sources, APIs & Occupancy Feeds

| Role | Source | Coverage & Granularity | Usage in Pipeline |
|---|---|---|---|
| Main building telemetry | **CU-BEMS** (Chamchuri 5, Bangkok) | 1-min kW → 15-min W/Wh; 7 floors, 33 zones, 120 loads; `2018-07-01`–`2019-12-31` | Training/val/test forecasts, anomaly detection, MQTT scenario replay |
| Campus residual & occupancy | **I-BLEND** (IIIT-Delhi, India) | 1-min meters + UPS backup + 10-min occupancy + calendar; `2013–2017` | Unmetered residual model (`0.0879` WAPE), schedule/aggregate occupancy validation |
| Cross-building onboarding | **BDG2** (Building Data Genome 2) | Hourly kWh + metadata; `2016–2017` | Zero-shot cold-start onboarding (`Panther_office_Karla`, `0.3449` WAPE) |
| External anomaly benchmark | **LEAD1.0** | 200 hourly commercial meters (`6,610` anomalies) | External precision/recall check (`49.0%` 2h recall) |
| Historical & live weather | **Open-Meteo API** | Bangkok (`13.7384, 100.5320`) & Delhi (`28.5459, 77.2732`) | Archive for lagged weather features; live panel kept **separate from ML model** (`CACHED` offline) |
| Live occupancy override | Local OpenCV + YOLO (`person` only) / schedule / I-BLEND | Opted-in `Floor6_z1` integer count only | Serve-time gating & scripted **`demo-only`** live override; **never a CU-BEMS model feature** |

## 2. Natural vs. Injected vs. Demo-Only Separation

- **Natural Alerts (`102` episodes on CU-BEMS test split; `54` actionable `waste`, `48` `check this`):** Real events in recorded telemetry. **Only natural `waste` alerts count towards savings.**
- **Synthetic / Injected Faults (`25` deterministic events in `scripts/inject_faults.py`):** Tagged `is_synthetic=True` and **`injected`** strictly to measure detector recall (`88.0%` overall, `100.0%` non-rule Group B, `78.6%` Group A); **never included in dashboard KPIs or savings**.
- **Demo-Only Items:** Local camera people-count gating and scripted `Floor6_z1` `LIVE OVERRIDE` are tagged **`demo-only`** because CU-BEMS contains schedules only, with no recorded occupancy ground truth.

## 3. Tariff & Currency Assumptions (`config/tariff.yaml`)

- **Tariff Region & Category:** `Maharashtra, India (Illustrative Commercial HT)` / `HT-II Commercial (Illustrative)` (`INR 6.80` off-peak, `8.50` normal, `10.50` peak; `INR 500/month` fixed; `INR 350/kVA` demand charge; **`0.90` power factor**).
- **Cross-Region Honesty Disclosure:** Applying an Indian commercial HT tariff to a Bangkok office building (`CU-BEMS`) produces **illustrative rupee numbers only**. **`kWh` and `peak kW` are the primary engineering outputs.**

## 4. Savings Simulation Assumptions (`src/emgmt/savings/calculator.py`)

- **Parallel Virtual Stream:** Historical CSVs cannot react to MQTT switches; therefore recorded usage stays untouched beside a labelled simulated `'with action'` stream.
- **No Extrapolation:** Savings apply only over the evaluated recorded test days (`109` days) or hero scenario (`2019-09-20`).
- **Acceptance & Rebound Ranges:** Evaluated at **`100%`**, **`50%`**, and **`25%`** operator acceptance with **`15%` rebound share** (`rebound_share: 0.15`) and **`1`-bin (`15`-minute)** control response delay.
- **AC Setpoint Rule of Thumb:** Working-hour `+2 °C` cooling setback uses an assumed **`12%` power reduction** (`~6% per °C`), citing **US DOE / ASHRAE commercial programmable thermostat setback guidelines** (`https://www.energy.gov/energysaver/programmable-thermostats`).
- **No Monthly Peak Reduction Observed on CU-BEMS Test Split:** Natural waste happened after closing rather than during daytime peaks (`799.29 kW`), so `peak_kw_reduction = 0.0 kW` is reported honestly.
