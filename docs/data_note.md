# Dataset Inspection & Go/No-Go Report (`docs/data_note.md`)

Generated from quantitative inspection of the raw datasets (`reports/data_inspection_summary.json`). To re-download raw datasets on a fresh clone, run `python scripts/download_data.py`; full source URLs, CU-BEMS research archive licence, and citations (`10.1038/s41597-020-00582-3`) are documented in [data/README.md](../data/README.md).

---

## 1. Per-Dataset Inspection Findings

### 1.1 CU-BEMS (Main Dataset — Chamchuri 5 Office Building, Bangkok)
- **Time Range**: `2018-07-01 00:00:00` to `2019-12-31 23:59:00` (18 months).
- **Time Zone**: `Asia/Bangkok` (UTC+07:00). Timestamps are naive local time, confirmed by weekday load profile peaking around `08:00` local and troughing at `03:00` local.
- **Sampling Interval**: **1 minute** (`790,560` expected timestamps per floor; Floor 6 ends earlier at `689,128` rows and contains `1` corrupted timestamp `"2"` which is dropped on ingestion).
- **Columns & Units**:
  - **120 electrical load submeters** across **7 floors / 33 zones**: power reported in **kW** (`*(kW)`), converted once on load to **W** (`× 1000`).
  - **72 indoor environmental sensor columns** on Floors 2–7: temperature (`degC`), relative humidity (`RH%`), illuminance (`lux`).
- **Metering Level & AC Coverage**:
  - Zone- and load-level submetering: `AC` (`55` individual split/VRF AC unit meters across 24 zones), `Light` (`33` zone lighting circuits across all 33 zones), `Plug` (`32` zone plug circuits across 32 zones; Floor 1 Zone 4 has lighting only).
  - **No whole-building main meter** is published in CU-BEMS; total building load (~11,700 m² floor area) is the sum of the 120 zone submeters. Lifts, central pumps, and fire/emergency feeders are not separately metered in the CSVs.
- **Data Quality & Missingness**:
  - `0` duplicate timestamps, `0` negative power values, `1` corrupted timestamp on Floor 6.
  - Overall missing cell rate across the 120 load columns: **3.329%** (Floors 1, 2, 6, 7 are `< 1.3%`; Floors 3 & 4 are `9.17%` & `8.59%`; Floor 5 is `2.54%`).
  - Whole-building simultaneous zero minutes: **773 minutes** (`~0.10%`).
  - **Telemetry Spike Outliers**: `23` load columns exhibit isolated 1-minute sensor spikes far above physical rating (e.g., `F1_z3_Light(kW)` max `4,762.43 kW` vs p99.9 `93.27 kW`; `F1_z2_AC2(kW)` max `798.72 kW` vs p99.9 `44.49 kW`). These must be flagged `suspect` via training-fitted upper thresholds.
- **Backup Power / Voltage**: None in CU-BEMS.

### 1.2 I-BLEND (Support Dataset — IIIT-Delhi Campus, India)
- **Time Range**:
  - Building power (`all_buildings_power.csv`): `2013-08-10 00:00:00+05:30` to `2017-12-31 23:59:00+05:30` (52 months).
  - Transformers (`all_transformer_power.csv`): `2013-11-26 00:00:00+05:30` to `2017-12-31 23:59:00+05:30`.
  - Occupancy (`IIITD_occupancy_dataset`): `2014-02-16` to `2017-11-03`.
  - Calendar (`iiitd_calender_schedule`): `2013-08-01` to `2017-12-31` (`1,614` days; activity labels `L`: 913, `H`: 701).
- **Time Zone**: `Asia/Kolkata` (UTC+05:30, stored as UNIX epoch seconds).
- **Sampling Interval**: **1 minute** for power/electrical parameters; **10 minutes** for occupancy counts (`ACB`, `BH`, `DB`, `GH`, `LB`, `LCB`, `SRB`).
- **Columns & Units**:
  - `power` in **W** (already canonical Watts), plus `current` (`A`), `voltage` (`V`), `frequency` (`Hz`), `power_factor` (unitless) in per-building/transformer files.
- **Metering Level & Backup Power**:
  - Building-level mains meters for 7 buildings (`Academic`, `Boys_main`, `Facilities`, `Girls_main`, `Lecture`, `Library`, `Mess`) **plus separate UPS backup meters** (`Boys_backup` / `boys_hostel_ups.csv`, `Girls_backup` / `girls_hostel_ups.csv`) and 3 campus incomer transformers (`transfomer_1`, `transfomer_2`, `transfomer_3`).
  - Missingness varies by meter: `Academic` `1.78%`, `Lecture` `1.79%`, `Girls_backup` `0.43%`, `Facilities` `11.32%`, `Mess` `12.87%`, `Library` `25.83%`, `Boys_backup` `26.94%`, `Boys_main` `27.66%`, `Girls_main` `28.46%`.
- **Unmetered Campus Residual**:
  - Over `2,031,118` overlapping transformer/building minutes: mean total transformer power = **235,832 W (235.83 kW)**; mean sum of the 9 metered building feeds = **99,658 W (99.66 kW)**; **mean unmetered campus residual = 136,174 W (136.17 kW, ~57.74% of transformer total)** (central HVAC plant, campus street lighting, auxiliary loads).

### 1.3 BDG2 (Support Dataset — Building Data Genome Project 2)
- **Time Range**: `2016-01-01 00:00:00` to `2017-12-31 23:00:00` (2 years).
- **Time Zone**: Local site time per `site_id` (`metadata.csv` has 19 sites and `lat`/`lng`/`timezone`).
- **Sampling Interval**: **1 hour**.
- **Columns & Units**: `1,578` electricity meters (`electricity_cleaned.csv`, `electricity.csv`) in **kWh per hourly bin** (= average kW), `metadata.csv` (`1,636` buildings, 100% `sqm` coverage, primary space usages led by Education `617`, Office `307`, Assembly `204`, Lodging `168`), and `weather.csv` (`331,166` rows).
- **Missingness**: `4.74%` in raw `electricity.csv`; `8.93%` in `electricity_cleaned.csv` (outliers/flatlines removed).

### 1.4 LEAD1.0 (Support Dataset — Labelled Anomaly Benchmark)
- **Time Range**: `2016-01-01 00:00:00` to `2016-12-31 23:00:00` (1 year).
- **Sampling Interval**: **1 hour**.
- **Size & Labels**: `1,749,494` rows across `200` buildings; `meter_reading` in **kWh**, `6.15%` missing readings, and **`37,296` labelled anomaly hours (`2.132%` positive rate)** for benchmarking anomaly detectors.

### 1.5 Open-Meteo Historical Weather
- **Bangkok (Chulalongkorn Univ, `13.7384, 100.5321`, `Asia/Bangkok`)**: `13,176` hourly rows (`2018-07-01T00:00` to `2019-12-31T23:00`), `0` missing values, temperature range `16.7 °C` to `38.8 °C`.
- **IIIT Delhi (`28.5456, 77.2732`, `Asia/Kolkata`)**: `38,520` hourly rows (`2013-08-10T00:00` to `2017-12-31T23:00`), `0` missing values, temperature range `3.2 °C` to `44.8 °C`.

---

## 2. Go / No-Go Check & Automatic Policy Decisions

| # | Check Question | Answer & Evidence |
|---|---|---|
| 1 | **Is load-level data usable per zone?** | **YES.** CU-BEMS provides 120 load submeters across 33 zones and 7 floors separated into AC (`55`), lighting (`33`), and plug (`32`) loads, with only `3.33%` missing cells overall. |
| 2 | **Is there a working-hours pattern with real after-hours load?** | **YES.** CU-BEMS weekday working hours (`08:00–18:00`) average **451.38 kW** vs after-hours (`20:00–06:00` & weekends) averaging **139.03 kW**, with clear natural high after-hours weekday nights (e.g., `2018-08-17` at `233.55 kW`, `2018-08-16` at `216.82 kW`). |
| 3 | **What is the gap rate?** | **3.329%** missing cells across CU-BEMS 1-minute load series (0 missing timestamps; 1 invalid timestamp on Floor 6). I-BLEND building missingness ranges from `0.43%` (`Girls_backup`) and `1.78%` (`Academic`) up to `28.46%` (`Girls_main`). BDG2 cleaned is `8.93%`; LEAD1.0 is `6.15%`. |
| 4 | **Is the interval fine enough to show load cycling?** | **YES.** Both CU-BEMS and I-BLEND record at **1-minute** resolution, capturing individual AC compressor cycling and short spikes before aggregating to completed 15-minute bins. |
| 5 | **Is outside temperature available for those dates?** | **YES.** Open-Meteo archive hourly temperature has `0` missing hours for both CU-BEMS (`2018-07-01`–`2019-12-31`) and I-BLEND (`2013-08-10`–`2017-12-31`), plus BDG2 `weather.csv`. |
| 6 | **Is there recorded occupancy or only schedules?** | **CU-BEMS (main): schedules only (no recorded occupancy).** **I-BLEND (support): recorded 10-minute occupancy** for all 7 buildings (`2014-02-16`–`2017-11-03`) plus institute calendar (`2013–2017`). |
| 7 | **Is there any sign of generator or UPS changeover?** | **CU-BEMS: No** (no backup/voltage meters). **I-BLEND: Yes** — separate `Boys_backup` (`boys_hostel_ups.csv`) and `Girls_backup` (`girls_hostel_ups.csv`) meters plus `voltage`, `frequency`, and `power_factor` telemetry. |
| 8 | **How much load is unmetered?** | **CU-BEMS: No whole-building main meter exists**, so building total equals the sum of the 120 zone submeters (unmetered residual = `0` within metered loads; central plant/lifts are outside submetering). **I-BLEND: 136,174 W (`57.74%`)** mean unmetered campus residual between the 3 campus transformers (`235.83 kW`) and the 9 metered building feeds (`99.66 kW`). |

### Automatic Rules Applied (Hard Rules 6, 8, 9)
1. **Occupancy Policy (Rule 8)**: Because CU-BEMS (the main building) has **no recorded occupancy**, occupancy for CU-BEMS comes from the **zone schedule table** (weekday working hours + Thailand public holidays), and any **camera / people-count gated alerts are labelled `demo-only`** (never used as CU-BEMS model features). Recorded 10-minute occupancy features are built exclusively for **I-BLEND** where real occupancy history exists.
2. **After-Hours Hero vs Synthetic Fault Policy (Rule 5 & 9)**: Because CU-BEMS has genuine natural after-hours load, the **hero waste case** will use the most visible natural after-hours load event on the chronological test split. Any injected faults used to benchmark anomaly-detection recall will be **explicitly labelled `synthetic`** and reported separately from natural faults (never counted toward savings).
