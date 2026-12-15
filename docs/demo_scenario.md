# Demo Scenario Specification (`2019-09-20`)

> **Transparency Disclosure:** The demo day **`2019-09-20`** was **deliberately chosen** by a fixed analytical rule rather than claimed as a typical day. Full results across all **109 held-out test days** are reported in [reports/results_summary.md](../reports/results_summary.md) and shown inside the dashboard.

## 1. Selection Rule

We rank all actionable natural `waste` episodes on the chronological test split (`2019-09-15` to `2020-01-01`, [reports/natural_alerts_test.csv](../reports/natural_alerts_test.csv)) for allow-listed loads (`auto_control_allowed: true`) and pick the day containing the single largest unscheduled after-hours excess-energy episode (`Wh`):

- **Chosen Hero Day:** `2019-09-20` (Friday)
- **Primary Episode:** `Floor6_z1_AC1` (`Floor6 / Floor6_z1`), `after_hours_load`, `18:00:00+07:00` to `00:45+07:00` (`28` 15-min bins = `7` hours), `29,456 Wh` (`29.46 kWh`) excess energy.

## 2. How to Launch the Demo

```powershell
.\.venv\Scripts\python.exe tasks.py demo
```

This checks/starts the Mosquitto MQTT broker (`localhost:1883`), starts `ModelService` + `VirtualLoadManager` + `ActionEngine` (`approval_mode: suggest_only`) + `ScenarioReplayer` pinned to `2019-09-20` (`scenario_id: cubems_20190920_live`), emits an initial `demo-only` local camera count on opted-in `Floor6_z1`, and opens Streamlit at `http://127.0.0.1:8501`.

Stop everything cleanly with:

```powershell
.\.venv\Scripts\python.exe tasks.py stop
```

## 3. Fixed Seeds & Replay Settings

- **Random Seed:** `42` (`config/settings.yaml`, `ScenarioReplayer`, LightGBM, Isolation Forest, Optuna)
- **Single Simulated Clock:** `ScenarioReplayer` timestamp (`Asia/Bangkok`), replay speed `0.080s` per 15-min bin on catch-up and user-adjustable `0.5x–4.0x` in Scenario Controls
- **Approval Mode at Startup:** `suggest_only` (default safety policy)

## 4. Expected Alerts & Scripted Walkthrough

1. **Alerts Tab (`2019-09-20`):**
   - `Floor3_z1_Plug` (`CHECK THIS (unusual)`, `natural`, `0.17 kWh` — working-hour excess spike)
   - `Floor6_z1_AC1` at `20:15` (`WASTE (actionable)`, `natural`, `3.06 kWh` — `18.49 kW` vs `6.27 kW` expected, `+195%` after-hours)
   - `Floor6_z1_AC1` at `20:30` (`WASTE (actionable)`, `natural`, `2.99 kWh`)
   - `Floor6_z1_AC1` at `20:45` (`WASTE (actionable)`, `natural`, `1.83 kWh`)
2. **Approval & `'With Action'` Simulation:** Click **Approve** on `Floor6_z1_AC1` (`20:15`), then open **Zones and loads** (`Floor6` → `Floor6_z1` → `Floor6_z1_AC1`). The simulated green `'If the action had been taken'` line diverges below the recorded blue line (`1.72 – 6.87 kWh` saved across `25%–100%` acceptance with `15%` rebound).
3. **Scripted Occupancy Live Override:** Open **Occupancy** and click **"Trigger Scripted Demo 'Live Override' (Floor6_z1 Camera Count = 2)"**. Opted-in `Floor6_z1` transitions from empty (`schedule`) to **`LIVE OVERRIDE (demo-only)`** (`Count: 2`, `Occupied Now: Yes`), gating automation without touching any saved video or model features.
