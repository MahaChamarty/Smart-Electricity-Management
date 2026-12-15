# Dataset Provenance (`data/`)

All datasets were downloaded directly from official public archives on **2026-12-14 (UTC)** using [scripts/download_data.py](../scripts/download_data.py). Raw data, archives, and processed Parquet files remain local and are excluded from Git via `.gitignore` (`/data/`).

## 1. Sources, Licences & Citations

### CU-BEMS (Main Dataset)
- **Source URLs**: https://sgrudata.github.io/ and Figshare archive https://doi.org/10.6084/m9.figshare.11726517.v6
- **Licence**: Open-access research archive (Figshare item does not attach a separate SPDX tag; published for academic/research use in *Scientific Data*).
- **Citation**: Pipattanasomporn, M., Chitalia, G., Songsiri, J., Aswakul, C., Pora, W., Suwankawin, S., Audomvongseree, K., & Hoonchareon, N. (2020). *CU-BEMS, smart building electricity consumption and indoor environmental sensor datasets*. *Scientific Data*, 7, 241. https://doi.org/10.1038/s41597-020-00582-3
- **Date Accessed**: `2026-12-14T13:53:43Z`
- **Skipped**: `Sentron-manuaali-englanti.pdf` (5,634,347 bytes) and `@heyi.catalog_kct.pdf` (2,982,810 bytes) — equipment datasheet PDFs not needed for time-series modelling.

### I-BLEND (Support Dataset — Indian Campus, Occupancy, Calendar, Backup Power)
- **Source URL**: Figshare Collection https://doi.org/10.6084/m9.figshare.c.3893581.v1 (articles `6007637`, `6007652`, `6007634`, `6007649`)
- **Licence**: **CC0 1.0** (Public Domain Dedication, as published on Figshare)
- **Citation**: Rashid, H., Singh, P., & Singh, A. (2019). *I-BLEND, a campus-scale commercial and residential buildings electrical energy dataset*. *Scientific Data*, 6, 190015. https://doi.org/10.1038/sdata.2019.15
- **Date Accessed**: `2026-12-14T13:53:43Z`

### BDG2 — Building Data Genome Project 2 (Support Dataset — Hourly Benchmarking)
- **Source URLs**: Zenodo https://doi.org/10.5281/zenodo.3887306 and official GitHub/LFS repository https://github.com/buds-lab/building-data-genome-project-2
- **Licence**: **CC BY 4.0** (Zenodo metadata) / CC BY-SA 4.0 (`LICENSE` in GitHub repo)
- **Citation**: Miller, C., Kathirgamanathan, A., Picchetti, B., Arjunan, P., Park, J. Y., Nagy, Z., Raftery, P., Hobson, B. W., Shi, Z., & Meggers, F. (2020). *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. *Scientific Data*, 7, 368. https://arxiv.org/abs/2006.02273
- **Date Accessed**: `2026-12-14T13:53:43Z`
- **Skipped**: Non-electricity meter files (`chilledwater`, `gas`, `hotwater`, `irrigation`, `solar`, `steam`, `water`) and `kaggle/` competition submission files, keeping only electricity meters (`electricity.csv`, `electricity_cleaned.csv`), `weather.csv`, and `metadata.csv`.

### LEAD1.0 (Support Dataset — Labelled Anomaly Benchmark)
- **Source URL**: Official GitHub repository https://github.com/samy101/lead-dataset (`data/lead1.0-small.zip`, 200 buildings with hourly readings and anomaly labels)
- **Licence**: Open academic release accompanying the ACM BuildSys / arXiv publication (derived from ASHRAE GEPIII / BDG2)
- **Citation**: Gulati, M., & Arjunan, P. (2022). *LEAD1.0: A Large-scale Annotated Dataset for Energy Anomaly Detection in Commercial Buildings*. ACM e-Energy / arXiv:2203.17256. https://doi.org/10.1145/3538637.3539761
- **Date Accessed**: `2026-12-14T13:53:43Z`

### Open-Meteo Historical Archive Weather API
- **Source URL**: https://archive-api.open-meteo.com/v1/archive
- **Licence**: Open-Meteo weather API data under CC BY 4.0 (ERA5 / Copernicus reanalysis attribution)
- **Citation**: Open-Meteo Historical Weather API (ERA5 hourly reanalysis). https://open-meteo.com/en/docs/historical-weather-api
- **Date Accessed**: `2026-12-14T13:53:43Z`

---

## 2. Downloaded Files, Sizes & Checksums

Full machine-readable manifest: `data/raw/manifest.json`.

| Dataset | File | Size (bytes) | Published MD5 Verified | Computed MD5 |
|---|---|---:|---:|---|
| CU-BEMS | `data/raw/cu_bems/2018Floor1.csv` | 20,552,951 | Yes | `3ae4902c359a74167963dff758406487` |
| CU-BEMS | `data/raw/cu_bems/2018Floor2.csv` | 41,231,957 | Yes | `c0fb626a0149c29fd00a0d0d06e3472d` |
| CU-BEMS | `data/raw/cu_bems/2018Floor3.csv` | 30,189,495 | Yes | `e1f2385af5dabefd63b1f98caf44fe18` |
| CU-BEMS | `data/raw/cu_bems/2018Floor4.csv` | 31,728,415 | Yes | `1397b807889337451bc0deba79dd5333` |
| CU-BEMS | `data/raw/cu_bems/2018Floor5.csv` | 33,624,983 | Yes | `b394e07b6f9245becc0dbc34544334c8` |
| CU-BEMS | `data/raw/cu_bems/2018Floor6.csv` | 34,206,724 | Yes | `e4074802fd7973a87e620a9ea1a381b6` |
| CU-BEMS | `data/raw/cu_bems/2018Floor7.csv` | 34,463,915 | Yes | `9ff3859e4b0fd74e142b81ddfaac50a9` |
| CU-BEMS | `data/raw/cu_bems/2019Floor1.csv` | 40,487,855 | Yes | `e51d1cbf5642c53656e6a4e6d997ff18` |
| CU-BEMS | `data/raw/cu_bems/2019Floor2.csv` | 95,782,259 | Yes | `2fa6b68e788afaf55f4395a6b918092b` |
| CU-BEMS | `data/raw/cu_bems/2019Floor3.csv` | 77,311,428 | Yes | `f34d43850bcb042355495b0275b5428c` |
| CU-BEMS | `data/raw/cu_bems/2019Floor4.csv` | 76,454,851 | Yes | `4b9d738c05555edcaadd9173c7b2e1cc` |
| CU-BEMS | `data/raw/cu_bems/2019Floor5.csv` | 75,491,946 | Yes | `2422f2d7864ac6889c2ad2d68a086a28` |
| CU-BEMS | `data/raw/cu_bems/2019Floor6.csv` | 62,710,879 | Yes | `4f2446b38b566f2c1a07bf0e44587b42` |
| CU-BEMS | `data/raw/cu_bems/2019Floor7.csv` | 78,867,512 | Yes | `05b7920ed3dc3c478fbc172571ef8cca` |
| I-BLEND | `data/raw/i_blend/energy_dataset.zip` | 589,226,996 | Yes | `754d5c8549fd4907a7566b3b82c849ca` |
| I-BLEND | `data/raw/i_blend/IIITD_occupancy_dataset.zip` | 4,364,867 | Yes | `13902a20d9405f2fad95bd18a08a0803` |
| I-BLEND | `data/raw/i_blend/weather_comparison.zip` | 47,862 | Yes | `8be6cdb6ed18413336fd56d91b358a10` |
| I-BLEND | `data/raw/i_blend/iiitd_calender_schedule.zip` | 8,206 | Yes | `efdcc0a64ea1e412447c89a251e42a9a` |
| BDG2 | `data/raw/bdg2/electricity_cleaned.csv` | 174,977,911 | N/A (LFS) | `4228f640f6df8d04c41f4db7a483bfcc` |
| BDG2 | `data/raw/bdg2/electricity.csv` | 174,239,039 | N/A (LFS) | `a8ae0fabda4d8f686692f097f6a9d98e` |
| BDG2 | `data/raw/bdg2/weather.csv` | 19,457,782 | N/A (LFS) | `87f72fcb3ea4ec2814cf9d8c77abd576` |
| BDG2 | `data/raw/bdg2/metadata.csv` | 272,024 | N/A (LFS) | `fa54175eb4715187adeb51140afb8410` |
| LEAD1.0 | `data/raw/lead1/lead1.0-small.zip` | 10,027,589 | N/A (GitHub) | `139d7424f7f57b5f00c39c76dc2c6da6` |
| Weather | `data/raw/weather/bangkok_open_meteo_2018_2019.json` | 552,868 | N/A (API) | `5e72f5e932cf4500994acd6e3beda437` |
| Weather | `data/raw/weather/delhi_open_meteo_iblend.json` | 1,611,542 | N/A (API) | `51f46168ef7941db49043450c3189123` |
