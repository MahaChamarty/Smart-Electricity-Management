# Comprehensive Results Summary (`reports/results_summary.md`)

Consolidated empirical results across all evaluation splits, baselines, anomaly benchmarks, and safety-gated savings simulations.

---

## 1. Chronological Dataset Splits (`config/split.json`)

- **CU-BEMS (Bangkok Office, 7 Floors, 33 Zones, 120 Submetered Loads, 15-min bins):**
  - **Train:** `47` weeks (`2018-07-01` to `2019-05-26`, `330` days)
  - **Validation:** `16` weeks (`2019-05-26` to `2019-09-15`)
  - **Test:** `16` weeks (`2019-09-15` to `2020-01-01`, `109` evaluated days)
- **I-BLEND (IIIT-Delhi Campus, 7 Buildings + Residual):** `137` train / `46` val / `46` test weeks (`2013-08-10` to `2018-01-01`).
- **BDG2 (Support Cross-Building Onboarding):** `Panther_office_Karla` (`2,508 m²`, Office).
- **LEAD1.0 (Support Labelled Anomaly Benchmark):** `200` buildings, hourly meter readings (`6,610` labelled anomaly hours).

---

## 2. Forecasting Results (`reports/forecast_metrics.csv`)

Every load was evaluated strictly on held-out test weeks with WAPE, sMAPE, and bias. Any load whose LightGBM model did not beat its strongest validation baseline (`seasonal_mean_4w` or `temp_regression`) reverted to its baseline:
- **113 / 120** CU-BEMS loads beat their strongest baseline and use LightGBM; **7 / 120** kept their baseline (`Floor7_z3_Plug`, `Floor2_z2_AC11`, `Floor2_z2_AC14`, `Floor7_z1_AC1`, `Floor2_z4_Plug`, `Floor4_z1_AC1`, `Floor4_z1_AC3`).

| Scope / Load Class | Count / Samples | Strongest Baseline WAPE | Model WAPE | Selected WAPE | Selected sMAPE | Selected Bias |
|---|---:|---:|---:|---:|---:|---:|
| `ac_cyclic` | 15 loads / 153,909 | 0.4831 | 0.1196 | 0.1196 | 0.1488 | +0.0035 |
| `ac_inverter` | 22 loads / 197,820 | 0.2917 | 0.1395 | 0.1395 | 0.7120 | +0.0073 |
| `always_on` | 6 loads / 49,665 | 0.1971 | 0.1153 | 0.1153 | 0.0675 | -0.0001 |
| `event_driven` | 19 loads / 166,565 | 1.4661 | 0.4617 | 0.5349 | 0.2262 | -0.1739 |
| `lighting` | 32 loads / 290,111 | 0.3049 | 0.0635 | 0.0635 | 0.2130 | -0.0015 |
| `plug` | 26 loads / 222,917 | 0.3134 | 0.1386 | 0.1385 | 0.2538 | +0.0103 |
| **Whole Building (Bottom-Up Sum)** | 120 loads / 10,331 | 0.1787 | 0.0458 | **0.0458** | **0.0539** | **+0.0028** |
| **Whole Building (Direct Sanity Model)** | 1 / 10,331 | 0.1787 | 0.0582 | 0.0582 | 0.0618 | -0.0049 |
| **I-BLEND Unmetered Residual** | 1 / 30,275 | 0.3208 | 0.0879 | **0.0879** | **0.0822** | -0.0238 |
| **BDG2 Zero-Shot Onboarding (`Panther_office_Karla`)** | 1 / 17,544 | — | 0.3449 | 0.3449 | 0.3635 | +0.1331 |

---

## 3. Anomaly Detection & Waste Classification (`reports/detection_metrics.csv`)

Natural alerts, synthetic injected faults, and LEAD1.0 external benchmarks are reported separately (injected faults never count toward savings):

| Benchmark / Scope | Sample / Events | Recall | Precision | FA / Day | Mean Delay (bins / min) |
|---|---:|---:|---:|---:|---:|
| Clean validation calibration (`cubems_clean_val_days`) | 111 days (30 ep.) | — | — | 0.27 | — |
| **Clean held-out test days** (`cubems_clean_test_days`) | 106 days (100 ep.) | — | — | **0.94** | — |
| **Natural test alerts** (`cubems_natural_test_alerts`) | 102 ep. (**54** `waste`, **48** `check this`) | — | — | 0.94 | — |
| **Injected Group A (rule-targeted)** | 14 events (11 hit) | 78.6% | — | — | 0.00 (0m) |
| **Injected Group B (non-rule: stuck-on, drift, odd-hours)** | 11 events (11 hit) | **100.0%** | — | — | 2.27 (34m) |
| **Injected Overall** | 25 events (22 hit) | **88.0%** | — | — | 1.14 (17m) |
| **LEAD1.0 Hourly (2h persistence)** | 6,610 anomalies (200 bldgs) | 49.0% | 9.3% | — | — |
| **LEAD1.0 Hourly (1h point)** | 6,610 anomalies (200 bldgs) | 50.6% | 8.8% | — | — |

- **Templated reason coverage:** **100%** of fired alerts carry a structured plain-language explanation.
- **Proposed Targets Assessment (Honest Accounting):**
  - `Clean-day false alarms <= 2.0/day`: **MET** (`0.94/day` across all 120 loads on 106 clean test days; `0.59/day` threshold-only).
  - `Overall injected fault recall >= 80%`: **MET** (`88.0%`, `22/25`).
  - `Non-rule Group B injected fault recall >= 80%`: **MET** (`100.0%`, `11/11`).
  - `Per-subgroup >= 80% (Group A note)`: **NOT MET on Group A alone** (`78.6%`, `11/14`). Three boundary `floor_or_step` injections (`INJ_A_01`, `INJ_A_06_AC`, `INJ_A_07_LT`) coincided with already-running loads so the injected increment was only 5–13% of rated power.
  - `Human two-reviewer Cohen's kappa`: Tooling & blind CSVs (`reports/review_sheet_reviewer_a.csv`, `reports/review_sheet_reviewer_b.csv`, `80` rows) are generated and tested; human labelling awaits manual reviewer sign-off.

---

## 4. Savings Ranges & Budget Comparison (`reports/full_test_savings.json`)

Only **natural actionable waste alerts** (never injected faults or `check this` notices) are eligible. All simulations compare untouched recorded streams beside a simulated `'with action'` stream with `1`-bin (`15`-min) response delay, `15%` post-action rebound, cooldowns, and `+2 °C` AC setback (`12%` power reduction citing US DOE / ASHRAE commercial thermostat setback rule of thumb). Illustrative currency applies `Maharashtra, India (Illustrative Commercial HT)` ToD rates + `INR 350/kVA` demand charge (`0.90` PF) to a Bangkok office building (`CU-BEMS`).

### 4.1 Full Held-Out Test Split (109 Days: `2019-09-15` to `2020-01-01`)
- **Recorded baseline:** `559,724.06 kWh`, simultaneous peak `799.29 kW`, illustrative bill `INR 5,893,060.20` (`33` automatic commands issued across `169` actionable waste alert bins; identical under `auto_after_hours` and `auto_allow_listed` because natural waste occurred outside working hours; `86` non-allow-listed/plug suggestions emitted separately).
- **100% Acceptance:** `2,051.56 kWh` saved (`0.37%`), `0.0 kW` peak change, illustrative bill savings **`INR 16,523.92`**.
- **50% Acceptance:** `1,025.75 kWh` saved (`0.18%`), `0.0 kW` peak change, illustrative bill savings **`INR 8,261.96`**.
- **25% Acceptance:** `512.88 kWh` saved (`0.09%`), `0.0 kW` peak change, illustrative bill savings **`INR 4,130.98`**.
- **Peak Demand Finding:** Because CU-BEMS natural waste occurred primarily after evening closing (`18:00+`) or on weekends rather than during the weekday afternoon peak (`799.29 kW`), automated waste switching saved energy (`kWh`) without reducing monthly billing peak `kW`.

### 4.2 Chosen Hero Demo Day (`2019-09-20` — `Floor6_z1_AC1` After-Hours Waste)
- Selected by deterministic rule: highest single natural after-hours waste excess among allow-listed loads (`Floor6_z1_AC1` starting `18:00`, `28` bins / `7` hrs, `29,456 Wh` excess). **This day was chosen; full 109-day test results are shown above.**
- **Recorded (`events.db` `run-backend` full-day replay):** `6,279.564 kWh`, peak `625.036 kW`, illustrative bill `INR 297,561.31` (`5` alerts, `3` natural waste alerts).
- **Savings Ranges:** **100%:** `6.87 kWh` (`0.11%`) / `INR 72.13` | **50%:** `3.435 kWh` (`0.05%`) / `INR 36.06` | **25%:** `1.718 kWh` (`0.03%`) / `INR 18.03`.

### 4.3 Budget Tracker vs Earlier Training Period (`2018-07-01` to `2019-05-26`, 330 Days)
- **Earlier Training Baseline:** `5,824.79 kWh/day`, peak `891.62 kW`, mean monthly illustrative bill `INR 1,783,021.97`.
- **Full Test Period (`111` aggregate days):** `5,134.83 kWh/day` (`-11.85%` vs training daily mean), peak `799.29 kW` (`-10.36%` vs training peak).
