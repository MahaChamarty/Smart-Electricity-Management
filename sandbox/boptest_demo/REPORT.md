# BOPTEST Closed-Loop Throwaway Sandbox Report

> **Disclaimer:** Every measurement, chart, forecast, alert, and saving here comes from a **Simulated building (BOPTEST), not real data** (`ibpsa/project1-boptest`, release `v0.9.0`, commit `9b1610bf7a108826bb3d22c72bffd2d71d7bb0a9`). All fault runs are explicitly labelled **`injected, synthetic`**, and closed-loop actuation runs under **`scripted approval`** (`auto_after_hours`).

## 1. Gate Summary

| Gate | Status | Key Verified Evidence |
| :--- | :--- | :--- |
| **G0** Preflight | **PASS** | Docker `29.10.1`, Compose `v5.8.1`, Git, Python `3.11.9`, `176.66 GB` free, ports `8000` & `8502` free, main tests baseline `57 passed` (`exit code 0`). |
| **G1** Start BOPTEST | **PASS** | Official `ibpsa/project1-boptest` cloned into `sandbox/boptest_demo/vendor/project1-boptest/` (`v0.9.0` @ `9b1610bf`), bound to `127.0.0.1:8000`, `12` test cases live; selected `bestest_air` (`48.0 m²`). |
| **G2** API Smoke Test | **PASS** | `31` measurements, `8` inputs, `0.0108 s / 15-min step` (`8` steps in `0.09 s`); `logs/api_smoke.json`. |
| **G3** Baseline Data | **PASS** | `35` days (`day 165..199`, `13,440` rows across `4` loads, `3,360` 15-min bins/load) collected in `74.8 s`; Parquet under `outputs/`. |
| **G4** Onboard & Fit | **PASS** | `fcu_cool` `0.0314` (`lgbm`, vs `0.2097` `seasonal_4w` / `0.6492` `temp_ols`), `fcu_fan` `0.0321` (`lgbm`, vs `0.2621` / `0.6339`), `lighting` & `plug` `0.0000` (`seasonal_4w` retained); effective thresholds `>= 200.0 W`. |
| **G5** Closed Loop | **PASS** | Repeatability `0.00 W`; delay `2` bins (`30 min`, `scripted approval`); fault-window HVAC: `(a) 4680.69 Wh`, `(b) 385.67 Wh`, `(c) 0.00 Wh` (saved `4295.03 Wh` / `91.76%`); `/kpi tdis_tot`: `0.9599 -> 1.0175 Kh` (`no_fault 1.0232`). |
| **G6** Demo Panel | **PASS** | Standalone `sandbox/boptest_demo/panel.py` verified HTTP `200` on `127.0.0.1:8502` showing 3 runs, `/kpi tdis_tot`, and `scripted approval`; `3` PNG charts in `outputs/`; `tests_sandbox.py`: `3 passed`. |
| **G7** Finish | **PASS** | Main project tests re-run `57 passed` (matches `G0` baseline); `docker compose down` clean; zero files modified outside `sandbox/boptest_demo/`. |

---

## 2. G4 Per-Load Forecast WAPE & Non-Zero Threshold Check

| Load ID | Class | Chosen | Chosen Test WAPE | LGBM WAPE | `seasonal_4w` WAPE | `temp_ols` WAPE | Effective Threshold (`W`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `BOPTEST_bestest_air__Zone1__fcu_cool` | `ac_inverter` | `lgbm` | `0.0314` | `0.0314` | `0.2097` | `0.6492` | `200.0` (non-zero floor) |
| `BOPTEST_bestest_air__Zone1__fcu_fan` | `ac_inverter` | `lgbm` | `0.0321` | `0.0321` | `0.2621` | `0.6339` | `200.0` (non-zero floor) |
| `BOPTEST_bestest_air__Zone1__lighting` | `lighting` | `seasonal_4w` | `0.0000` | `0.0030` | `0.0000` | `0.6129` | `200.0` (non-zero floor) |
| `BOPTEST_bestest_air__Zone1__plug` | `plug` | `seasonal_4w` | `0.0000` | `0.0030` | `0.0000` | `0.6129` | `200.0` (non-zero floor) |

On deterministic `lighting` and `plug` schedules, raw validation quantiles are `0.0 W`, so `ThresholdDetector.lookup_thresholds` enforces `min_excess_w = 200.0 W` (effective threshold `200.0 W`, and rule excess floors stay `>= 350.0 W`), ensuring thresholds are **not zero-width**.

---

## 3. G5 Three-Run Comparison, Rebound & Discomfort Audit

Held-out 48h window: `2024-07-15 00:00` – `2024-07-17 00:00` (simulation days `196–197`). Fault (`injected, synthetic`): `con_oveTSetCoo_activate=1`, `con_oveTSetCoo_u=293.15 K (20.0 °C)` forced during unoccupied hours `2024-07-15 20:15` – `2024-07-16 06:00` (`40` bins = `10 h`).

| Run | Fault-Window HVAC (`Wh`) | 48h HVAC Measured (`kWh`) | 48h `/kpi ener_tot` (`kWh`) | Peak HVAC (`W`) | `/kpi tdis_tot` (`Kh`) | Discrete 15m Est (`Kh`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **(a) Fault, No Action** (`a1`/`a2` diff `0.00 W`) | `4680.69` | `18.5508` | `18.5508` | `981.72` | `0.9599` | `1.8429` |
| **(b) Fault, With Action (`scripted approval`)** | `385.67` | `15.3805` | `15.3805` | `981.72` | `1.0175` | `1.9058` |
| **(c) No Fault, No Action** (clean reference) | `0.00` | `15.1127` | `15.1127` | `981.72` | `1.0232` | `1.9122` |

### Why 48h Net Saving (`3.170 kWh`) < Fault-Window Saving (`4.295 kWh`)
- Full hourly table is saved in `outputs/g5_hourly_hvac_wh.csv`.
- **Overnight fault window (`2024-07-15 20:00 – 2024-07-16 06:00`)**: `(b)` saves `4,295.03 Wh` (`4.295 kWh`) by stopping the `20 °C` over-cooling; zone temperature settles at `24.3–27.2 °C` instead of `21.7–24.9 °C`.
- **Daytime thermal-mass rebound (`2024-07-16 08:00 – 18:00`)**: Starting the morning warmer, `(b)` draws **`+1,126.04 Wh` (`+1.126 kWh`)** more daytime cooling than `(a)` (`+121.3 Wh` at `08:00`, `+140.3 Wh` at `09:00`, `+137.3 Wh` at `10:00`, `+132.2 Wh` at `11:00`, `+124.6 Wh` at `12:00`, `+114.4 Wh` at `13:00`, `+102.7 Wh` at `14:00`, `+89.9 Wh` at `15:00`, `+78.0 Wh` at `16:00`, `+69.0 Wh` at `17:00`, `+16.3 Wh` at `18:00`), closely tracking clean baseline `(c)`. Net 48h saving = `4.295 - 1.125 = 3.170 kWh`.

### Why Discrete Occupied Discomfort (`1.8429 -> 1.9058 Kh`) ≈ 2× `/kpi tdis_tot` (`0.9599 -> 1.0175 Kh`)
- **BOPTEST `/kpi tdis_tot` (`0.9599 -> 1.0175 Kh`)**: Continuous `30s` trapezoidal integral over the entire `48h` window on `Zone 1` (`AirZoneTemperature[1]`, `1` zone) against instantaneous `LowerSetp[1]` (`15–20 °C`) and `UpperSetp[1]` (`24.0 °C` strictly during `(08:00, 18:00]`, stepping immediately to `30.0 °C` at `18:00:00`).
- **Discrete 15m bin estimate (`1.8429 -> 1.9058 Kh`)**: Evaluated `bin_end` `indoor_temp_c` against `bin_start` `UpperSetp[1]` whenever `Occupancy[1] > 0`. The `18:00–18:15` coast-up bin paired post-close `18:15` zone temp (`27.73 / 26.91 °C` when AC was already off) against `18:00`'s `24.0 °C` bound, adding `(3.73 + 2.91) * 0.25 = 1.66 K·h` artifact absent from continuous BOPTEST integration. `panel.py` displays **`/kpi tdis_tot`** cleanly as the primary thermal discomfort KPI.

---

## 4. Limits & Complete Removal

- **Limits**: Simulated `bestest_air` Modelica FMU (`48 m²`), HVAC-only actuation (`lighting`/`plug` non-controllable, `plug` safety-restricted), TMY3 typical-year weather, deterministic daily `08:00–18:00` schedule, **`injected, synthetic`** fault under **`scripted approval`**. Not real building data.
- **Removal**:
  ```powershell
  docker compose --project-directory sandbox\boptest_demo\vendor\project1-boptest -f sandbox\boptest_demo\vendor\project1-boptest\docker-compose.yml -f sandbox\boptest_demo\docker-compose.boptest-override.yml down --volumes --remove-orphans
  Remove-Item -Recurse -Force sandbox\boptest_demo
  ```
