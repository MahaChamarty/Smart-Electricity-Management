# Throwaway BOPTEST Closed-Loop Sandbox (`sandbox/boptest_demo/`)

Isolated test-and-demo sandbox validating our main project's leak-free forecasting, anomaly detection, templated reasons, and safety-gated action engine (`src/emgmt/`) against a locally hosted simulated building (`ibpsa/project1-boptest` `v0.9.0` on `http://127.0.0.1:8000`).

> **Disclaimer:** Every result and chart here is from a **Simulated building (BOPTEST), not real data**.

## Structure (Strictly Isolated)
- `vendor/project1-boptest/` — Cloned official IBPSA BOPTEST repo (`v0.9.0`, gitignored).
- `docker-compose.boptest-override.yml` + `minio_build/` — Local-only override binding `127.0.0.1:8000` and building MinIO/MC from source tags without modifying `vendor/`.
- `client.py`, `run.py`, `panel.py` — BOPTEST REST client, end-to-end gate runner (`g1`–`g6`/`all`), and standalone Streamlit panel (`127.0.0.1:8502`).
- `logs/`, `models/`, `outputs/` — Sandbox artifacts only (all gitignored).

## Quick Run
```powershell
# Run single gates or full pipeline (from main repo root, using main .venv)
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g1
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g2
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g3
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g4
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g5
.\.venv\Scripts\python.exe sandbox\boptest_demo\run.py g6

# Launch standalone demo panel on http://127.0.0.1:8502
.\.venv\Scripts\python.exe -m streamlit run sandbox\boptest_demo\panel.py --server.port 8502
```

## Complete Removal
Because zero files outside `sandbox/boptest_demo/` were modified:
1. Stop containers:
   ```powershell
   docker compose --project-directory sandbox\boptest_demo\vendor\project1-boptest -f sandbox\boptest_demo\vendor\project1-boptest\docker-compose.yml -f sandbox\boptest_demo\docker-compose.boptest-override.yml down --volumes --remove-orphans
   ```
2. Delete the folder completely:
   ```powershell
   Remove-Item -Recurse -Force sandbox\boptest_demo
   ```
