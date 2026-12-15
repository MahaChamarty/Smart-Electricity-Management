# M4 Anomaly Detection & Waste Classification Summary

- **Target — Clean-Day False Alarms (<= 2.0 / day across 120 loads)**: Validation clean-day calibrated rate = **0.27/day**; Test clean-day total episode rate = **0.94/day** (threshold-only = 0.59/day).
- **Target — Injected Fault Recall (>= 80% including Group B non-rule)**: Group A (rule-targeted) = **78.6%**, Group B (non-rule: stuck-on, slow drift, odd-hours) = **100.0%**, Overall = **88.0%**.
- **Natural Test-Split Alerts (Reported Separately)**: **102** episodes (`waste` = **54** actionable, `unusual_but_plausible` = **48** `check this` notices). All fired alerts have non-empty templated reasons: **True**.
- **LEAD1.0 Hourly Benchmark (200 buildings)**: 2h-persistence precision=**0.0932**, recall=**0.4905**; 1h-point precision=**0.0884**, recall=**0.5064**.

## Detection Metrics Table

| Scope | Events / Days | Detected | Recall | Precision | FA / Day | Mean Delay (bins / min) |
|---|---:|---:|---:|---:|---:|---:|
| `cubems_clean_val_days` | 111 | 30 | — | — | 0.27 | — |
| `cubems_clean_test_days` | 106 | 100 | — | — | 0.94 | — |
| `cubems_natural_test_alerts` | 102 | 54 | — | — | 0.94 | — |
| `cubems_injected_group_a_rule_targeted` | 14 | 11 | 0.786 | — | — | 0.00 (0m) |
| `cubems_injected_group_b_non_rule` | 11 | 11 | 1.000 | — | — | 2.27 (34m) |
| `cubems_injected_all` | 25 | 22 | 0.880 | — | — | 1.14 (17m) |
| `lead1_hourly_2h_persistence` | 6610 | 3242 | 0.490 | 0.093 | — | — |
| `lead1_hourly_1h_point` | 6610 | 3347 | 0.506 | 0.088 | — | — |

## Top Natural Waste Episodes on Test Split (Candidate Hero Cases)

| Load | Start | Duration (bins) | Excess (Wh) | Rule | Reason |
|---|---|---:|---:|---|---|
| `Floor6_z1_AC1` | 2019-09-20 18:00:00+07:00 | 28 | 29456 | `after_hours_load` | Floor6_z1_AC1 (Floor6_z1) is drawing 18.49 kW (+195% above expected 6.27 kW) at Fri 20:15 (after-hours / unscheduled) [schedule-based occupancy; count check demo-only]. |
| `Floor1_z4_Light` | 2019-10-13 18:15:00+07:00 | 2 | 11657 | `iforest_anomaly` | Floor1_z4_Light (Floor1_z4) shows an unusual consumption pattern of 28.12 kW (+1079% above expected 2.38 kW) at Sun 18:15 (public holiday / non-working schedule) [schedule-based occupancy; count check demo-only]. |
| `Floor2_z1_AC1` | 2019-09-29 09:00:00+07:00 | 2 | 9366 | `iforest_anomaly` | Floor2_z1_AC1 (Floor2_z1) shows an unusual consumption pattern of 38.56 kW (+254% above expected 10.89 kW) at Sun 09:00 (weekend / unscheduled hours) [schedule-based occupancy; count check demo-only]. |
| `Floor1_z1_Plug` | 2019-09-29 08:15:00+07:00 | 4 | 7768 | `weekend_load` | Floor1_z1_Plug (Floor1_z1) is running at 16.11 kW (+247% above expected 4.64 kW) during Sun 08:30 (weekend / unscheduled hours) [schedule-based occupancy; count check demo-only]. |
| `Floor1_z1_Plug` | 2019-11-30 08:30:00+07:00 | 4 | 7514 | `weekend_load` | Floor1_z1_Plug (Floor1_z1) is running at 14.00 kW (+224% above expected 4.33 kW) during Sat 08:45 (weekend / unscheduled hours) [schedule-based occupancy; count check demo-only]. |
