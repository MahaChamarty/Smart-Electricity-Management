# Synthetic Fault Injection Protocol (`docs/injection_protocol.md`)

All injected faults are **explicitly synthetic (`is_synthetic = true`)**, confined strictly to **clean held-out test days** (never training or validation days), and generated deterministically with random seed `42` (`config/settings.yaml`) via `scripts/inject_faults.py`. Injected faults are used solely to benchmark detector recall and detection delay and **never count toward energy savings**.

---

## 1. Selection & Boundaries

- **Eligibility**: Only dates in `reports/val_test_days.csv` where `split == "test"` and `is_clean == True`.
- **Non-overlap**: At most one injected fault per `(load_id, date)` pair, spaced across distinct test weeks so events never overlap or corrupt each other's baselines.
- **Scale & Duration Sweep**:
  - **Durations**: `2` bins (30 minutes — right at the persistence boundary) up to `24` bins (6 hours).
  - **Magnitudes**: Small / near-boundary (`+1.25×` to `+1.8×` load threshold or `15–25%` rated power) through medium (`35–55%` rated) and large (`65–85%` rated).

---

## 2. Two Evaluation Groups (Reported Separately)

### Group A — Rule-Targeted Faults (`group_a_rule_targeted`)
Faults corresponding directly to the operational rules in `src/emgmt/detect/rules.py`:
1. **`after_hours_ac_on`**: Controllable AC unit left active on a weekday night (`21:00–23:30`) for `3–8` bins across small-to-large magnitudes.
2. **`after_hours_lighting_on`**: Zone lighting circuit left on after hours (`20:30–23:30`) for `2–6` bins.
3. **`weekend_zone_ac_light_combo`**: AC and lighting turned on together in the same zone on a weekend afternoon (`13:00–16:00`) for `4–8` bins.
4. **`overnight_standby_high`**: Elevated standby floor (`00:30–03:30`) on a plug or lighting circuit for `4–10` bins.

### Group B — Non-Rule / Subtle Faults (`group_b_non_rule`)
Faults that after-hours rules were **not** designed to catch, testing the calibrated residual threshold, CUSUM slow-increase detector, and Isolation Forest:
1. **`stuck_on_load_mid`**: Load stays flat at moderate/boundary power (`20–40%` rated) across afternoon into early evening (`16:00–20:00`, `8–16` bins).
2. **`slow_drift_creeping`**: Gradual linear ramp (`+12%` to `+45%` rated power over `16–24` bins = `4–6` hours) during daytime/evening hours.
3. **`odd_hours_working_shift`**: Unexpected working-hour surge (`10:00–14:00`, `2–6` bins, `2.0×–3.5×` calibrated threshold) where after-hours rules do not fire.

---

## 3. Detection & Delay Metrics

- **Event-level Recall**: Fraction of injected events where `alert_fired == True` on at least one bin within `[start_bin, end_bin + 2 bins]` (allowing up to 2 bins lag for CUSUM accumulation).
- **Detection Delay**: `first_alert_bin - start_bin` measured in completed 15-minute bins (`0` = alerted on the first bin of the fault; `1` = alerted on the second bin after persistence filter; `delay_minutes = delay_bins × 15`).
