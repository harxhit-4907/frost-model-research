# Data Card: `india_tier3.csv.gz`

Tier 3 dataset for next-day cold-night prediction in India. One row per station-day from NOAA GSOD records of 19 stations in the Indo-Gangetic plains and central India, with features for day D, the next day's minimum temperature as the target, and rule-derived cold-night labels.

> **Derived dataset, non-commercial use only.** This file is not original NOAA data. It is derived from NOAA NCEI Global Surface Summary of the Day (GSOD) records of 19 stations in India, which NCEI shares under WMO Resolution 40 conditions. It is released under CC BY-NC 4.0 for non-commercial research and education. See section 12 before reusing or redistributing it.

The only item marked **[TODO]** is the GSOD download date, which is not recorded in the code or the data.

## 1. Files in this folder

| File | What it is |
|---|---|
| `india_tier3.csv.gz` | The dataset (62,665 rows x 46 columns) |
| `README.md` | This data card |
| `data_dictionary.csv` | Definition, unit, range and missing % for all 46 columns |

`train.csv`, `val.csv` and `test.csv` in `data/processed/` are the Tier 1 (Europe) tables from notebook 04. They are unrelated to this file. The same build also writes a generated summary to `reports/india_dataset_card.md`.

## 2. At a glance

| | |
|---|---|
| Rows x columns | 62,665 x 46 |
| Row unit | one station-day. Features describe day D, the target is day D + 1 |
| Stations | 19, no duplicate (`STATION`, `DATE`) pairs |
| Coverage | `DATE` 1990-11-04 to 2025-03-30, November to March only |
| Seasons | 35 winters, ids 1990 to 2024 |
| Primary label | `label_le4` (next-day Tmin <= 4 C), 3.13% positive |
| Load | `pd.read_csv("india_tier3.csv.gz", parse_dates=["DATE", "target_date"], dtype={"STATION": str})` |

## 3. Intended use

Use it for:
- forecasting skill on the rule's conditions: next-day Tmin at or below 3, 4 or 5 C
- ablations over sensor sets (core temperature and humidity, plus pressure, plus wind)
- testing how the Tier 1 pipeline behaves on rare-event Indian data

Do not use it for:
- claims about observed frost or crop damage. The labels are computed from air temperature.
- station identity features. `STATION`, `name` and `role` are grouping columns only.
- conclusions about Warora or Vidarbha. The data is pooled across stations and not validated for any single site.

## 4. Source and how it was built

**Source:** NOAA Global Summary of the Day (GSOD) station-year files from NCEI, downloaded by `scripts/gsod_download.py`. Winter months (Nov to Mar) of seasons 1990 to 2024 are kept. The source citation and the conditions attached to this data are in section 12.

**Pipeline**

1. `gsod_download.py stations`, `download`, `summarize` pick stations, fetch the files and write `winter_data.csv.gz` and `station_summary.csv`. GSOD missing codes are masked (for example STP uses 999.9, not 9999.9), and Fahrenheit is converted to Celsius and rounded to 2 decimals so exact-threshold nights are not lost to float error.
2. `scripts/build_india_dataset.py` calls `src/india_dataset.py`, which builds the rows below and writes this file.

**Design rules in the build code that affect how you should use the data**

- **Targets use explicit-minimum days only.** GSOD flags a minimum with `*` in `MIN_ATTRIBUTES` when it was derived from the available observations instead of an explicit minimum report. Derived minima run warm, so they are excluded as targets.
- **Each station-season is reindexed to the full Nov 1 to Mar 31 calendar before any lag, rolling or shift.** A missing day becomes a NaN row, so lags never silently shift and nothing leaks across seasons or stations.
- **Required features:** a row exists only if all 29 core temperature and humidity features are present. Pressure and wind are optional and can be NaN.
- **No station-identity features:** no one-hot station, no lat/lon/elevation, no absolute pressure (pressure changes only).
- **`check_feature_variance()`** fails the build if a feature is constant or near-constant, which is how a wrong missing-value code was caught before.

**Station selection** (`gsod_download.py`)
- Keep a station with at least 20 seasons of data, at least 75% coverage over its active seasons and at most 50% derived minima. Ganganagar is the one waived exception: it is the closest station to Abohar and 56% of its minima are derived.
- Region: Indo-Gangetic plains box (lat 24 to 32.5, lon 69 to 88) capped at 500 m, plus a priority list that is always included.

## 5. Stations and roles

`role` comes from `station_summary.csv`:
- `negative_control`: fixed list (Patna, Kota, Gorakhpur, Nagpur), expected to have few cold nights
- `event_station`: a kept station with at least 3 nights <= 4 C in 10 or more winters
- `low_event`: any other kept station

| Station | Role | Lat | Lon | Elev (m) | Rows | Seasons | `le4` events | % winter days with derived Tmin | `slp_change` available |
|---|---|---|---|---|---|---|---|---|---|
| Amritsar | event_station | 31.71 | 74.80 | 230 | 2,902 | 35 | 699 | 41.0 | 9% |
| Hissar | event_station | 29.18 | 75.76 | 213 | 3,391 | 34 | 279 | 33.1 | 100% |
| Patiala | event_station | 30.33 | 76.47 | 251 | 3,926 | 35 | 192 | 17.5 | 100% |
| Gwalior | event_station | 26.29 | 78.23 | 188 | 3,730 | 35 | 129 | 19.2 | 98% |
| Safdarjung | event_station | 28.58 | 77.21 | 215 | 4,400 | 35 | 121 | 12.4 | 99% |
| Bikaner | event_station | 28.00 | 73.30 | 224 | 2,520 | 30 | 109 | 37.1 | 100% |
| Lucknow | event_station | 26.76 | 80.89 | 125 | 3,316 | 35 | 84 | 34.1 | 17% |
| Ganganagar | event_station | 29.92 | 73.92 | 177 | 1,317 | 11 | 71 | 56.4 | 100% |
| Jaipur | event_station | 26.82 | 75.81 | 385 | 3,224 | 35 | 67 | 34.9 | 31% |
| Gaya | low_event | 24.74 | 84.95 | 116 | 2,932 | 33 | 42 | 30.2 | 92% |
| Bareilly | low_event | 28.42 | 79.45 | 177 | 3,313 | 33 | 32 | 11.0 | 99% |
| Jaisalmer | low_event | 26.90 | 70.92 | 231 | 3,836 | 34 | 29 | 10.9 | 97% |
| Satna | low_event | 24.57 | 80.83 | 317 | 3,261 | 34 | 29 | 20.2 | 100% |
| Guna | low_event | 24.65 | 77.32 | 478 | 3,225 | 34 | 28 | 16.5 | 100% |
| Jodhpur | low_event | 26.25 | 73.05 | 219 | 3,518 | 35 | 6 | 27.5 | 98% |
| Gorakhpur | negative_control | 26.74 | 83.45 | 79 | 3,324 | 34 | 17 | 14.6 | 98% |
| Patna | negative_control | 25.59 | 85.09 | 52 | 3,749 | 35 | 14 | 25.6 | 67% |
| Kota | negative_control | 25.16 | 75.85 | 273 | 3,367 | 35 | 10 | 28.3 | 100% |
| Dr Ambedkar International | negative_control | 21.09 | 79.05 | 315 | 3,414 | 35 | 1 | 30.6 | 45% |

Station coordinates come from `station_summary.csv`, not from this file. `% winter days with derived Tmin` is measured over all winter days a station has in GSOD, while the dataset keeps only rows whose next day is explicit. The last column shows how much of each station's `slp_change_1d` is present.

## 6. Targets and labels

Labels are computed from `target_tmin_c` (and `target_td_c` for the strict variant). They are not observed frost or crop damage.

| Column | Rule | Positives | Rate |
|---|---|---|---|
| `label_le3` | `target_tmin_c <= 3` | 1,028 | 1.64% |
| **`label_le4`** (primary) | `target_tmin_c <= 4` | 1,959 | 3.13% |
| `label_le5` | `target_tmin_c <= 5` | 3,677 | 5.87% |
| `label_strict_le4` | `target_tmin_c <= 4` and `target_td_c < 0` | 1,467 | 2.34% |

- The primary threshold of 4 C follows the IMD plains Cold Wave criterion and the Attri et al. 2020 frost-day definition. Counts are inclusive (`<=`).
- `target_td_c` is the next day's dew point from that day's Tmin and daily-mean RH (Omazic et al. 2024 form). The daily-mean RH is itself computed from GSOD mean temperature and mean dew point, so the strict label is an approximation. It is missing for 21 rows, and the strict label is 0 there.
- A crop-specific threshold (for example Kinnow) is not sourced yet.

## 7. Splits

By winter season, in time order. No season appears in two splits.

| Split | Seasons | Rows | `le3` | `le4` | `le5` | `strict_le4` | `le4` rate |
|---|---|---|---|---|---|---|---|
| train | 1990 to 2013 (24) | 39,465 | 720 | 1,269 | 2,295 | 999 | 3.22% |
| val | 2014 to 2017 (4) | 8,402 | 107 | 246 | 480 | 180 | 2.93% |
| test | 2018 to 2024 (7) | 14,798 | 201 | 444 | 902 | 288 | 3.00% |

## 8. Features (see `data_dictionary.csv` for each column)

- **Core, 29** (temperature and humidity sensor): `tmin_c`, `tmax_c`, `tmean_c`, `rh_mean_pct`, `dew_point_c`, `dew_point_depression_c`, `diurnal_range_c`, `tmean_dewp_depression_c`, lags 1 to 3 and 3/7-day rolling min, mean and max of `tmin_c` and `rh_mean_pct`, `tmin_c_roc1`, `doy_sin`, `doy_cos`
- **Plus pressure, 2:** `slp_change_1d`, `slp_change_3d` (sea-level pressure changes, optional)
- **Plus wind, 1:** `wdsp_ms` (optional)
- **Never features:** `STATION`, `name`, `role`, `DATE`, `target_date`, `season`, `split`, `today_min_derived`, `target_tmin_c`, `target_td_c` and all `label_*` columns

Feature names and construction follow `src/features.py`, the cross-repo contract with the edge system.

## 9. Data quality

**Missing values**

| Column | Missing |
|---|---|
| `slp_change_1d` | 18.22% |
| `slp_change_3d` | 18.36% |
| `wdsp_ms` | 0.27% |
| `target_td_c` | 0.03% (21 rows) |

All other columns are complete. Pressure missingness is concentrated: only 9% of Amritsar rows have `slp_change_1d`, so it is not missing at random.

**Derived minima in the features.** `today_min_derived` is True for 8,797 rows (14.0%). It was about 29% of rows in the early 1990s and roughly 10 to 13% since 2005. Features, lags and rolling stats can include derived minima even though targets never do.

**Rows are not a continuous daily series.** 84.5% of consecutive rows within a station are one day apart. A row is absent when the next day has no explicit minimum, when any of the 29 core features is missing (including lags 1 to 3), or at the start of a season (the first three days). That is why each season starts on Nov 4 and why a few thousand rows are separated by 2 to 7 days. The 219-day gaps are the March to November breaks.

**Uneven coverage.** Ganganagar has only 11 seasons (from 2001-02-25). Patna ends 2025-03-27. Bareilly starts in 1992, and Gaya, Jaisalmer, Satna and Gorakhpur in 1991.

**Value checks passed:** `tmin_c <= tmean_c <= tmax_c` everywhere, `rh_mean_pct` stays within 0 to 100, `target_tmin_c` equals the next row's `tmin_c` in all 52,938 consecutive-day pairs, and `diurnal_range_c`, `dew_point_depression_c` and `tmin_c_roc1` reproduce exactly.

**Worth a second look.** 62 rows have `tmin_c >= 25` between November and March (for example Bikaner and Jaisalmer in March), 3 rows have `wdsp_ms > 8`, and 1 row has an absolute 1-day pressure change above 10 hPa. They may be real or reporting artifacts.

## 10. Limitations

1. **Rule-derived labels.** No observed frost or damage. Results measure skill at the rule's conditions, not damage prediction.
2. **Concentrated events.** Amritsar supplies 36% of all `label_le4` nights (699 of 1,959), so pooled metrics are dominated by it. Always check per-station results.
3. **Vidarbha has almost no cold nights.** Nagpur (Dr Ambedkar International) has 1 night <= 4 C across 35 winters. It is a negative control, not training signal.
4. **Station series have breaks.** Cold-night rates at Hisar and Amritsar shift over time in ways the gridded products do not. See `reports/india_dataset_card.md` and `reports/india_feasibility_findings.md`. Treat station labels as an imperfect reference.
5. **Derived minima are excluded as targets,** which leaves the 1990s almost empty for some stations. Amritsar, Bikaner, Hissar and Kota have only 40 to 66 rows in that decade, against roughly 800 to 1,400 in each later decade. Their effective record is about 2000 to 2024.
6. **Thin north-west coverage.** No station sits at Abohar itself. The nearest, Ganganagar, has 11 seasons and 56% derived minima.
7. **Not validated for Warora/Vidarbha or any single deployment site.**
8. **Winter months only.** Nothing here speaks to heat or drought risk.

## 11. Reproduce

```bash
python scripts/gsod_download.py stations
python scripts/gsod_download.py download
python scripts/gsod_download.py summarize
python scripts/build_india_dataset.py     # writes this file and reports/india_dataset_card.md
pytest tests/test_india_dataset.py -v
```

## 12. License and source-data notice

**License.** This dataset and its documentation are released under **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International). Reuse needs attribution and is for non-commercial purposes only. The code in the repository is licensed separately from the dataset.

**This is a derived product, not original NOAA data.** Every weather value comes from NOAA NCEI GSOD records of 19 stations in India. The build changed them in these ways:
- converted units (Fahrenheit to Celsius, knots to m/s)
- computed relative humidity and dew point
- added lag, rolling, trend and calendar features
- added next-day targets and rule-derived cold-night labels
- filtered and selected rows (explicit-minimum targets only, complete core features, winter months only)

Do not present it as original or unaltered NOAA data. Use of this dataset does not imply endorsement by NOAA, NCEI, WMO or any national meteorological service.

**Source conditions.** GSOD is built from data exchanged under WMO Resolution 40. For stations outside the U.S., NCEI states that the data is free for research, education and other non-commercial use. It also states that the data or any derived product must not be provided on to other users or used for the re-export of commercial services. All 19 stations here are in India, so this dataset is for non-commercial research and education only. Anyone who redistributes it should pass this notice on. Read the full conditions in the NCEI readme before reuse: https://www.ncei.noaa.gov/data/global-summary-of-the-day/doc/readme.txt

**Source citation.** NOAA National Centers for Environmental Information (1999). Global Surface Summary of the Day (GSOD), version 1.0. Subset used: 19 stations in India, November to March, 1990 to 2025. Accessed **[TODO: download date]**.

## 13. Citation and contact

Repository: https://github.com/PushkarOM/frost-model-research

To cite this dataset, cite the repository and the GSOD source in section 12.