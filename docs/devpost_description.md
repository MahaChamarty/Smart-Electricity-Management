# Devpost Submission Description (`docs/devpost_description.md`)

## Problem Statement
Facility and energy managers in offices, college campuses, and hostels rarely know *where* electricity is wasted until monthly utility bills arrive. Even sub-metered buildings generate millions of noisy readings with spikes, dropouts, and outages, leaving operators unsure whether a load spike represents avoidable after-hours waste or normal daytime demand—and reluctant to hand control to unverified automation.

## Solution Overview
We built a software-only, privacy-first **Smart Electricity Management** platform that monitors building, floor, zone, and individual load telemetry on completed 15-minute bins, forecasts expected usage leak-free, detects and explains anomalies in plain language, and gates safe suggestions or actions through a simulated `'with action'` digital twin over MQTT and SQLite.

## Key Features
- **Leak-Free Multi-Dataset Forecasting:** Per-class LightGBM + Optuna models across 120 CU-BEMS loads (beating baselines on **113/120 loads**; **0.0458 whole-building WAPE** vs 0.1787 baseline, and **0.0879 WAPE** on I-BLEND's unmetered campus residual), automatic baseline fallback, drift monitoring, and 4-tier zero-shot BDG2 building onboarding (`0.3449` WAPE).
- **Calibrated Detection & Waste Classification:** Combines training-calibrated thresholds (5-tier fallback), 2-bin persistence, CUSUM creeping-draw detection, Isolation Forests, and rules—achieving **0.94 false alarms/day** on 106 clean test days (target <= 2.0) and **88.0% recall** on 25 injected faults (**100.0%** on non-rule Group B faults), while filtering outages/recovery and splitting alerts into actionable `waste` vs `check this` notices with templated reasons.
- **Safety-Gated Control & Parallel Simulation:** Enforces `suggest_only` default mode, restricted-load bans (servers, labs, medical, lifts, emergency), cooldowns, ACK/retries, undo, manual override pauses, and a global kill switch, logging untouched recorded kW alongside simulated `'with action'` kW over QoS-1 MQTT and SQLite.
- **Facility Manager Console & Reports:** 6-tab Streamlit/Plotly dashboard featuring whole-building/zone/load drilldowns, all 109 test days beside hero scenario `2019-09-20` (`1.72–6.87 kWh` daily and **`512.88–2,051.56 kWh`** test-split savings across 25%–100% acceptance with 15% rebound), a training-baseline budget tracker, Open-Meteo live/cached weather, and one-click HTML/PDF weekly waste reports.

## Technologies Used
Python 3.11, LightGBM, Optuna, scikit-learn, pandas, PyArrow/Parquet, Eclipse Mosquitto (`paho-mqtt`), SQLite, Streamlit, Plotly, OpenCV, Ultralytics YOLO, Pydantic, Matplotlib, and pytest/ruff.

## Target Users
Facility managers, campus sustainability teams, hostel engineers, and commercial energy auditors seeking explainable anomaly triage and low-risk automation without replacing existing BMS hardware.

## Privacy & Limits
**Privacy:** Cameras are **off by default**, hard-blocked in sensitive areas (washrooms, changing rooms, private offices, medical areas), run locally with `person`-only detection (optional box blur), discard frames immediately without video storage or face recognition, and publish one integer count per zone at serve time only (never a model feature without history).  
**Limits:** All hardware actions are simulated in a parallel `'with action'` stream; our demo day (`2019-09-20`) was deliberately chosen alongside full 109-day test results; CU-BEMS INR figures apply an illustrative Indian commercial tariff to a Bangkok office; natural test waste occurred after hours (`0.0 kW` peak reduction); and Group A boundary fault recall reached `78.6%` vs our `80%` target.
