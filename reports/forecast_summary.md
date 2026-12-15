# M3 Forecasting Evaluation Summary

- **Chronological Week Splits (CU-BEMS)**: train=47w, val=16w, test=16w
- **Total CU-BEMS Loads Evaluated**: 120 (113 beat strongest baseline & use LightGBM; 7 kept baseline)
- **Whole-Building Bottom-Up (Sum of 120 Selected Loads)**: WAPE=0.0458, sMAPE=0.0539, bias=+0.0028 (vs sum of baselines WAPE=0.1787)
- **Whole-Building Direct LightGBM Sanity Check**: WAPE=0.0582, sMAPE=0.0618, bias=-0.0049
- **I-BLEND Unmetered Residual**: model WAPE=0.0879, sMAPE=0.0822, bias=-0.0238 (vs seasonal_4w WAPE=0.3208)
- **BDG2 Zero-Shot Onboarding Demo (`Panther_office_Karla`, Office, 2508 m²)**: WAPE=0.3449, sMAPE=0.3635, bias=+0.1331 (strategy=`bdg2_pretrained`, tag=`learning`)

## Per-Load-Class Test Metrics

| Load Class | Samples | Strongest Baseline WAPE | Model WAPE | Selected WAPE | Selected sMAPE | Selected Bias |
|---|---:|---:|---:|---:|---:|---:|
| ac_cyclic | 153,909 | 0.4831 | 0.1196 | 0.1196 | 0.1488 | +0.0035 |
| ac_inverter | 197,820 | 0.2917 | 0.1395 | 0.1395 | 0.7120 | +0.0073 |
| always_on | 49,665 | 0.1971 | 0.1153 | 0.1153 | 0.0675 | -0.0001 |
| event_driven | 166,565 | 1.4661 | 0.4617 | 0.5349 | 0.2262 | -0.1739 |
| lighting | 290,111 | 0.3049 | 0.0635 | 0.0635 | 0.2130 | -0.0015 |
| plug | 222,917 | 0.3134 | 0.1386 | 0.1385 | 0.2538 | +0.0103 |

## Loads Keeping Baseline (7 of 120)

| Load | Class | Kept Baseline | Baseline WAPE | Model WAPE |
|---|---|---|---:|---:|
| Floor2_z2_AC11 | event_driven | seasonal_mean_4w | 0.0000 | 0.0000 |
| Floor2_z2_AC14 | event_driven | seasonal_mean_4w | 0.0000 | 0.0000 |
| Floor2_z4_Plug | event_driven | seasonal_mean_4w | 0.7558 | 0.2565 |
| Floor4_z1_AC1 | event_driven | temp_regression | 1.1573 | 0.2538 |
| Floor4_z1_AC3 | event_driven | temp_regression | 1.1781 | 0.5146 |
| Floor7_z1_AC1 | event_driven | seasonal_mean_4w | 0.0000 | 0.0000 |
| Floor7_z3_Plug | plug | seasonal_mean_4w | 0.0522 | 0.0620 |
