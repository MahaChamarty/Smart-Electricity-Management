# Project Progress

Checklist of milestones M1 to M7. Updated after every milestone.

- [x] **M1**: Working environment setup (Windows Python 3.11 `.venv`, pinned `requirements.txt`, Mosquitto MQTT broker, project layout, placeholder YAML configs, Pydantic config loader, W/Wh unit conversions & tests, `scripts/smoke_test.py`, `tasks.py`, `.gitignore`, `README.md`, initial git commit)
- [x] **M2**: Real dataset download & ingestion, data quality flagging (`ok`, `filled`, `suspect`, `missing`), 15-minute completed-bin aggregation, chronological 60/20/20 splits, leak-free feature engineering, schedule tables, populated `config/registry.yaml`, fast Parquet export, and mandatory leakage & unit tests
- [x] **M3**: Baseline and ML load forecasting (LightGBM + Optuna per load class, direct whole-building & I-BLEND unmetered residual, drift monitoring & versioned retraining, BDG2 onboarding ladder) with WAPE, sMAPE, and bias evaluation
- [x] **M4**: Anomaly detection (calibrated thresholds with 5-tier fallback, 2-bin persistence, CUSUM creeping draw, per-class Isolation Forest, operational rules, outage/recovery suppression), waste vs. unusual-but-plausible classifier, plain-language reason templates, synthetic fault benchmark, LEAD1.0 evaluation, and blind two-reviewer tools
- [x] **M5**: Control safety engine, approval modes, kill switch, manual override, MQTT streaming (`paho-mqtt` / Mosquitto) with simulated 'with action' stream and SQLite persistence
- [x] **M6**: Privacy-preserving occupancy gating (schedules, aggregate counts, optional local YOLO people-counts) and Streamlit + Plotly facility manager dashboard
- [ ] **M7**: Single-command reproducibility, full test-set savings range reporting (100% / 50% / 25% acceptance with rebound), end-to-end verification, and documentation
