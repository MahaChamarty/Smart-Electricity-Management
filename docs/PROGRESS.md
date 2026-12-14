# Project Progress

Checklist of milestones M1 to M7. Updated after every milestone.

- [x] **M1**: Working environment setup (Windows Python 3.11 `.venv`, pinned `requirements.txt`, Mosquitto MQTT broker, project layout, placeholder YAML configs, Pydantic config loader, W/Wh unit conversions & tests, `scripts/smoke_test.py`, `tasks.py`, `.gitignore`, `README.md`, initial git commit)
- [ ] **M2**: Real dataset download & ingestion, data quality flagging (`ok`, `filled`, `suspect`, `missing`), 15-minute completed-bin aggregation, chronological 60/20/20 splits, leak-free feature engineering, and mandatory leakage & unit tests
- [ ] **M3**: Baseline and ML load forecasting (LightGBM / XGBoost) with WAPE, sMAPE, and bias evaluation per load, load type, whole building, and unmetered residual
- [ ] **M4**: Anomaly detection, waste vs. unusual-but-plausible alert classification, templated plain-language explanations, and separate evaluation of natural vs. injected faults
- [ ] **M5**: Control safety engine, approval modes, kill switch, manual override, MQTT streaming (`paho-mqtt` / Mosquitto) with simulated 'with action' stream and SQLite persistence
- [ ] **M6**: Privacy-preserving occupancy gating (schedules, aggregate counts, optional local YOLO people-counts) and Streamlit + Plotly facility manager dashboard
- [ ] **M7**: Single-command reproducibility, full test-set savings range reporting (100% / 50% / 25% acceptance with rebound), end-to-end verification, and documentation
