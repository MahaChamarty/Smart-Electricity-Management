# 3-Minute Demo Script (`docs/demo_script.md`)

**Target Runtime:** ~3 minutes (`180` seconds)  
**Target Audience:** Devpost Judges & Facility / Energy Managers  

---

## 0:00 – 0:20 | 1. Problem & Target Users
- **Narration:** Commercial buildings and college campuses routinely waste electricity when HVAC and lighting stay running in empty rooms after hours or when creeping faults go unnoticed across dozens of submeters. Raw kilowatt spreadsheets tell facility and energy managers *how much* was used last month, never *which load is wasting power right now, why, or how safely to act*.
- **On Screen:** Start on `http://127.0.0.1:8501` (**Overview** tab, launched via `python tasks.py demo`).

## 0:20 – 0:40 | 2. Dashboard on Real Recorded Data in Scenario Mode
- **Narration:** Because we cannot wire live switches into a 7-floor office building for a hackathon, we built an end-to-end MQTT digital twin running on **18 months of real recorded telemetry** from CU-BEMS (a 7-floor Bangkok office building with 120 zone loads). Notice our sidebar scenario controls — we can pick any held-out day from the 109 test days, jump, play, pause, or change speed, driven by a single simulated clock. We explicitly disclose that our hero demo day, **2019-09-20**, was chosen as the day with the largest after-hours AC waste episode.
- **On Screen:** Point to the sidebar (`Live / Recorded Data`, Day `2019-09-20`, Jump/Play/Pause/Speed) and the disclosure caption.

## 0:40 – 1:00 | 3. Predicted vs Actual
- **Narration:** Forecasting and anomaly detection run strictly on completed 15-minute bins in chronological order with zero future leakage. Per-class LightGBM models beat baselines on **113 of 120 loads** — reaching **0.0458 whole-building WAPE** — while loads that do not beat their baseline keep the baseline. We also track unmetered load gaps separately on the I-BLEND campus dataset (**0.0879 residual WAPE**).
- **On Screen:** Show the **Whole Building Electricity Use (kW)** dashed forecast vs solid recorded line and the **Unmetered Load Gap** chart.

## 1:00 – 1:20 | 4. Alert with Plain-Language Reason
- **Narration:** Switching to **Alerts**, every anomaly requires 2-bin persistence (`0.94` false alarms/day on clean test days) and is classified into actionable **`WASTE`** versus **`CHECK THIS`** notices so non-avoidable spikes never trigger auto-controls or inflate savings. Every alert carries a plain-language reason: here `Floor6_z1_AC1` is drawing `18.49 kW` at `20:15` — `195%` above expected after hours.
- **On Screen:** Switch to **Alerts** (`Floor3_z1_Plug CHECK THIS` vs `Floor6_z1_AC1 WASTE (actionable)`).

## 1:20 – 1:45 | 5. Approval & Savings Range
- **Narration:** By default, our safety engine runs in `suggest_only` mode, and critical systems — servers, labs, medical equipment, lifts, emergency circuits — can never be auto-controlled. When we click **Approve**, virtual loads follow a parallel simulated stream beside the untouched recorded data. Under **Zones and loads**, you see both **What actually happened (Recorded)** in blue and **If the action had been taken (Simulated)** in green, yielding **`1.72 – 6.87 kWh`** saved for `25%–100%` acceptance after a 1-bin delay and `15%` rebound.
- **On Screen:** Click **Approve** on `Floor6_z1_AC1`, switch to **Zones and loads** (`Floor6 / Floor6_z1 / Floor6_z1_AC1`).

## 1:45 – 2:05 | 6. Budget & Peak Tracker
- **Narration:** In **Savings and budget**, held-out test usage (`5,134.8 kWh/day`, peak `799.3 kW`) is compared strictly against an earlier **330-day training baseline** (`5,824.8 kWh/day`, peak `891.6 kW`), never test days. Monthly Time-of-Day and kVA demand charges apply `config/tariff.yaml`, and facility managers can export one-click **HTML or PDF** weekly waste reports.
- **On Screen:** Switch to **Savings and budget**, highlight the baseline comparison, 25%–100% range table, and HTML/PDF export buttons.

## 2:05 – 2:25 | 7. Live Weather & Privacy-Preserving Occupancy Panel
- **Narration:** Live Open-Meteo temperature (`33.0 °C`) sits cleanly in a display-only card separate from the ML model, falling back to a `CACHED` badge offline. In **Occupancy**, zone gating follows a strict three-tier trust order: opted-in camera integer count → aggregate zone count → schedule. Watch as we trigger a scripted **Live Override**: if 2 people stay late in `Floor6_z1`, the count immediately overrides the empty schedule and blocks shutoff.
- **On Screen:** Switch to **Occupancy**, click **"Trigger Scripted Demo 'Live Override'"**, point to `LIVE OVERRIDE (demo-only)`.

## 2:25 – 2:45 | 8. Results Across All Test Days & Limits
- **Narration:** Looking across all **109 held-out test days**, we don't cherry-pick one day: natural waste episodes save **`512.88 – 2,051.56 kWh`** (`0.09% – 0.37%` of total building energy) with **`0.0 kW`** monthly peak reduction because waste occurs after daytime peaks. Because CU-BEMS is a Bangkok office, INR currency numbers are illustrative only, synthetic injected faults (`88.0%` overall recall, `100.0%` non-rule Group B) never count toward savings, and our Group A boundary step faults scored `78.6%` just shy of `80%`.
- **On Screen:** Switch briefly to **Overview** test-days table / `reports/results_summary.md` highlights.

## 2:45 – 3:00 | 9 & 10. Privacy Design & Closing
- **Narration:** Finally, privacy by architecture: camera counting is off by default, sensitive areas (washrooms, changing rooms, private offices, medical areas) are hard-blocked in config, YOLO runs locally with person-only bounding boxes (optional blur), frames are immediately discarded, zero video or faces are ever stored, and counts gate control at serve time only. Thank you!
