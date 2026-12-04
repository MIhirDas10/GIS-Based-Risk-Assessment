# PROJECT CONTEXT — Dengue Risk Prediction, Bangladesh

> **Master context document.** Everything needed to understand where this project is, how it got here, what the data actually contains, what's been decided and why, and where it's going. Read this first.

**Repo:** `H:\dengue-risk-bd` · **Branch:** `develop` · **Last updated:** 2026-10-01

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [Current state at a glance](#2-current-state-at-a-glance)
3. [System architecture](#3-system-architecture)
4. [Data assets — full inventory](#4-data-assets--full-inventory)
5. [The new dataset (critical — parsed, quality review needed)](#5-the-new-dataset--critical--parsed-not-yet-loaded)
6. [Model state](#6-model-state)
6a. [Why the prototype metrics are void](#6a--why-the-prototype-metrics-are-void-verified-2026-12-04)
7. [What's done / not done](#7-whats-done--not-done)
8. [Bugs found and fixed (16)](#8-bugs-found-and-fixed-16)
9. [Research positioning & literature findings](#9-research-positioning--literature-findings)
10. [Business model](#10-business-model)
11. [Key decisions and rationale](#11-key-decisions-and-rationale)
12. [Known issues, gotchas, ops notes](#12-known-issues-gotchas-ops-notes)
13. [Command reference](#13-command-reference)
14. [Next steps](#14-next-steps)
14a. [Getting 2026 data](#14a-getting-2026-data-verified-2026-10-01)
15. [Related documents](#15-related-documents)

---

## 1. What this project is

District-level dengue outbreak forecasting for Bangladesh. Ingests climate reanalysis, population rasters, administrative boundaries, and historical dengue case counts; engineers features in SQL; trains and registers ML models; serves weekly risk-tier maps and 1–4 week forecasts through a REST API and a Streamlit dashboard.

**Originally scoped** as a 12-day portfolio project. **Now being repositioned** as a thesis/publication-grade research project plus a potentially sustainable product (see §9 and §10).

**The research direction:** test probabilistic 7–28-day forecasts of reported dengue inpatient census using occupancy, admissions/exits, and reporting-quality information. Lead time and planning value must be demonstrated; see §9 and [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

---

## 2. Current state at a glance

| Dimension | Status |
|---|---|
| Pipeline | ✅ End-to-end working on real data |
| Containers | 8 services, all `restart: always` |
| Tests | ✅ 118 passing |
| Lint | ✅ ruff clean |
| Model | XGBoost v1 in MLflow **Production** |
| Model quality | ⛔ **No valid measurement exists.** Prototype figures void — the features they were measured on are mislabelled (§6a) |
| Dashboard | ✅ Live, shows current-week (2026-W09) predictions for all 64 districts |
| Git | ✅ All work committed; `develop` merged to `main` via PR #2 |
| CI | ✅ Fixed — Python 3.11, real dependencies, lint/test split |
| Day 10 (monitoring) | ❌ Not started |
| New DGHS data | 🟡 **47,125 records parsed; quality review needed.** Loader and synthetic-fixture tests not written — see §5.8 |
| Research claim | ⚠️ **Research proposal, not publication-ready.** Broad priority claims withdrawn; occupancy + reporting-gap evaluation is the recommended candidate contribution (§9). |

---

## 3. System architecture

```
                        ┌─────────────────────┐
                        │   Copernicus CDS    │  real ERA5-Land, parallel monthly pulls
                        └─────────┬───────────┘
                                  │
   CSV  ──→ ingest_disease   ┐    │
   SHP  ──→ ingest_boundaries│    │
   TIF  ──→ ingest_population├────┼─────→ ┌──────────────────┐
   NC4  ←── ingest_era5      ┘    │       │   PostgreSQL 15  │
                                  │       │   + PostGIS 3.4  │
                                  │       └────────┬─────────┘
                                  │                │ build_features.py
                                  │                ├──→ features.mart          (training; INNER JOIN on cases)
                                  │                └──→ features.forecast_mart (serving; INNER JOIN on weather only)
                                  │                                  │
                                  │                            train.py → 4 models → MLflow
                                  │                                  │
                                  │                            Production model
                                  │                                  │
                                  │                            predict.py
                                  │                       ┌──────────┴──────────┐
                                  │                       ↓                     ↓
                                  │                  Redis cache         GeoJSON files
                                  └───────────────────────┴──────────┬──────────┘
                                                                     ↓
                                                            FastAPI  :8000
                                                                     ↓
                                                        Streamlit dashboard :8501
```

### Containers

| Container | Image | Port | Role |
|---|---|---|---|
| `dengue_postgres` | postgis/postgis:15-3.4 | 5432 | Data warehouse + spatial ops |
| `dengue_redis` | redis:7.2-alpine | 6379 | Hot cache for GeoJSON |
| `dengue_mlflow` | python:3.11-slim | 5001→5000 | Tracking + model registry (`--serve-artifacts`) |
| `dengue_airflow_init` | dengue-airflow:latest | — | One-shot: db migrate + create admin user |
| `dengue_airflow_webserver` | dengue-airflow:latest | 8080 | DAG UI (`admin`/`admin`) |
| `dengue_airflow_scheduler` | dengue-airflow:latest | — | Executes DAGs; also our general-purpose Python runner |
| `dengue_api` | dengue-risk-bd-api | 8000 | FastAPI REST |
| `dengue_dashboard` | dengue-risk-bd-dashboard | 8501 | Streamlit UI |

### Database layout

**Databases:** `dengue_db` (application), `mlflow_db` (MLflow backend store)

| Schema | Table | Rows | Notes |
|---|---|---|---|
| `geo` | `districts` | 64 | MultiPolygon EPSG:4326, from HDX `bgd_admin2.shp` |
| `geo` | `district_population` | 64 | WorldPop 2020; avg density 1392/km², total 175M |
| `disease` | `dengue_cases` | 856 | **Weekly**, 8 divisions only, 2019→2023 |
| `weather` | `era5_district_weekly` | ~17,216 | Real ERA5-Land, 64 districts, 2019→2026-W09 |
| `features` | `mart` | 736 | Training set — INNER JOIN on cases caps it at 2023-W52 |
| `features` | `forecast_mart` | 17,280 | Serving set — weather-only join, extends to 2026-W09 |
| `monitoring` | `prediction_log` | — | Prediction audit trail; `UNIQUE(district_id, year, week)` |

### Repo structure

```
src/
├── db.py                       # Shared psycopg2 + SQLAlchemy connection helpers
├── api/main.py                 # FastAPI, 7 endpoints
├── ingestion/
│   ├── ingest_boundaries.py    # bgd_admin2.shp → geo.districts
│   ├── ingest_disease.py       # dengue_cases.csv → disease.dengue_cases
│   ├── ingest_population.py    # WorldPop 1km → geo.district_population
│   ├── ingest_era5.py          # Copernicus → weather.era5_district_weekly
│   ├── dghs_districts.py       # Bangla → English district alias map (§5.8)
│   └── parse_dghs.py           # DGHS day-sheets → district-day records (§5.8)
├── features/build_features.py  # 7-step CTE → mart + forecast_mart
├── models/
│   ├── train.py                # 4 models → MLflow → auto-promote
│   └── predict.py              # MLflow → GeoJSON + Redis + prediction_log
└── monitoring/                 # EMPTY — Day 10 not started

airflow/dags/                   # 5 DAGs (ingest ×4, build_features ×1)
dashboard/app.py                # Streamlit, 571 lines, user-redesigned
tests/                          # 118 tests across 8 files
scripts/                        # Utility scripts (screenshots, smoke tests, seeding)
├── dghs_dry_run.py             # DGHS extraction validation checkpoint (§5.8)
new dataset/                    # NEW DGHS data — see §5. GITIGNORED, no second copy
```

---

## 4. Data assets — full inventory

### 4.1 Currently loaded in Postgres

| Source | Coverage | Granularity | Notes |
|---|---|---|---|
| **ERA5-Land** (Copernicus) | 2019-01 → 2026-W09, 64 districts | Weekly (6-hourly sampled) | Real reanalysis. ~3-month publication lag. |
| **Dengue cases** (Kaggle CSV) | 2019 → 2023-W52, 8 divisions | Weekly | **This is the binding constraint on training.** |
| **WorldPop** | 2020 snapshot, 64 districts | Static | Total 175M, avg density 1392/km² |
| **HDX boundaries** | `bgd_admin2.shp` | Static | 64 districts, EPSG:4326 |

### 4.2 The constraint that shaped everything

`features.mart` INNER JOINs `disease.dengue_cases`, so it can only cover weeks where **both** case data and weather exist. Cases stop at 2023-W52 → **the training mart stops at 2023-W52**, even though ERA5 runs to 2026.

This is why `features.forecast_mart` was created (weather-only join, last-year spatial-lag stand-in) so the dashboard could show *current* predictions. See §11.

### 4.3 ERA5 ingestion specifics

- **6-hourly sampling** (00/06/12/18 UTC), not hourly — 4× cheaper at CDS, statistically equivalent for weekly aggregates
- **Parallel monthly downloads**, semaphore bounded at 4 concurrent
- **Per-month NetCDF cache** at `data/raw/era5_cache/{year}/` — crash-safe, retries skip completed months
- **Vectorized zonal stats** — pre-rasterized district masks + numpy indexing, ~100× faster than the original per-hour-per-district rasterio loop
- Full 5-year ingest completed in **~1 hour**
- Current-year requests capped at `today.month - 3` to respect ERA5-Land publication lag

---

## 5. The new dataset — CRITICAL — parsed, not yet loaded

Location: `new dataset/`

> ⚠️ **Not in version control.** These workbooks are large binaries and are gitignored, so a fresh clone will not contain them. Copy the folder in manually before running any extraction. Source: DGHS daily situation reports.

### 5.1 Structure

```
new dataset/
├── Dengue data/
│   ├── 2024/
│   │   ├── 2. Daily Dengue Dhaka City 2024 (1).xlsx
│   │   └── 3. Daily Dengue Bangladesh 2024 (1).xlsx   ← 360 daily sheets
│   ├── 2025/
│   │   ├── 2. Daily Dengue Dhaka City 2025.xlsx
│   │   └── 3. Daily Dengue Bangladesh 2025.xlsx       ← 365 daily sheets
│   ├── all_csv/                                        ← arranger output
│   └── data_arranger.py                                ← extracts only ~8%
└── External data/
    └── 2024_Dhaka.csv                                  ← Meteostat, low value
```

### 5.2 ⭐ The big finding: the raw DGHS files contain 64 districts daily

`3. Daily Dengue Bangladesh 20XX.xlsx` has **one sheet per day** (360 for 2024, 365 for 2025), each ~137 rows × 19–21 cols, covering **all 64 districts plus Dhaka City**.

**Per district, per day, the sheets contain:**

| Col | Bangla | Meaning |
|---|---|---|
| 5 | সরকারী | New admissions — **government** hospitals (24h) |
| 6 | বেসরকারী | New admissions — **private** hospitals (24h) |
| 7 | মোট | Total new admissions (24h) ← *only this was extracted before 2026-10-01* |
| 8 | সর্বমোট / সর্বমোট ভর্তি | Cumulative admissions YTD |
| 9 | **মৃত্যু** | **Deaths** (cumulative YTD) |
| 10 | ছাড়পত্র প্রাপ্ত রোগী | Discharged (cumulative YTD) |
| 11 | **বর্তমানে ভর্তি রোগী** | **Currently hospitalized** (live occupancy) |
| 12 | ২৪ ঘন্টায় ছাড়পত্র প্রাপ্ত | Discharged in last 24h |
| 18–20 | *(Bijoy-encoded headers)* | Deaths in last 24h — gov / private / total. **21-col sheets only** |

**Scale (measured, not estimated):** 725 day-sheets × 65 entities = **47,125 district-day records × up to 10 metrics**.

**Superseded extraction:** `data_arranger.py` pulls only 5 division totals + Dhaka city, total column only — roughly 8%. Replaced by `src/ingestion/parse_dghs.py` (§5.8).

### 5.2a ⚠️ Four layout traps — each one is silent data loss

Confirmed by scanning all 725 sheets on 2026-10-01. The docs previously described the sheets as one row per district; they are not.

**1. Rows are facility-level, not district-level.** A district gets one "district general" row plus one row per named medical college hospital (Faridpur, Gazipur, Tangail and others have two). 83 facility rows resolve to 65 entities. Summing every row double-counts; reading one row per district drops the hospitals. **Aggregate facility rows by district.**

**2. District subtotal rows exist on only 434 of 725 sheets (60%).** `<district> জেলার মোটঃ` rows are absent from most of 2024. They cannot be the source of truth — use them as a cross-check only.

**3. Column count changes mid-corpus.** 296 sheets have 19 columns, 429 have 21; the three extra are the 24h death splits, added partway through 2024. Header text also drifts (`সর্বমোট` vs `সর্বমোট ভর্তি`). **Resolve columns by normalised header match per sheet, never by fixed index.**

**4. District spelling drifts between years.** Munshiganj is `মুন্সিগিঞ্জ` in 2024 (399 sheets) and `মুন্সিগঞ্জ` in 2025 (326 sheets). Unhandled, that is a phantom 65th district and a year of lost rows. The scan found exactly 65 distinct district strings for 64 districts — this is the only variant, and `src/ingestion/dghs_districts.py` maps all 65 explicitly, raising on anything unknown.

**Also:** `ঢাকা মহানগর` (Dhaka City) leads every sheet as its own row and is **not** an admin-2 district — the Dhaka district row below it is explicitly `(ঢাকা মহানগর ব্যাতিত)`, excluding the city. It has no shapefile geometry and is stored as a separate entity. Every sheet also carries `বিভাগের সর্বমোট` / `বিভাগের মোট` (division) and `সারাদেশের সর্বমোট` (national) aggregate rows that must be excluded from district parsing.

### 5.3 Why this matters enormously

1. **64 districts instead of 8** — the model currently predicts for 8 divisions only
2. **Daily instead of weekly** — ~7× more training rows
3. **2024–2025 ground truth** — closes the gap that caps training at 2023
4. **Deaths + occupancy** — enables *burden* forecasting, not just case counts
5. **Gov/private split** — permits testing incremental predictive information; positive reported private admissions occur in only 4.4% of non-null records, and coverage needs auditing (§9).
6. **Dated reports with annotations** — useful provenance, but not an event-date × publication-date revision corpus. The available admission reconciliation found no discrepancies; this does not establish that revisions never occur (§5.9).

### 5.4 The arranged files (`all_csv/`)

| File | Date range | Cases end | Weather end | Total cases |
|---|---|---|---|---|
| `Daily_Dengue_Climate_PollutionDataDhakaCity_2016_2024_updated.xlsx` | 2016-01-01 → 2025-12-31 | **2025-12-31** | 2024-09-30 | 316,861 |
| `ctg_daily_21_24.xlsx` | 2021-01-01 → 2025-12-31 | 2025-12-31 | 2024-11-25 | 14,052 |
| `khulna_daily_21_24.xlsx` | same | 2025-12-31 | 2024-06-30 | 8,931 |
| `raj_daily_21_24.xlsx` | same | 2025-12-31 | 2024-11-25 | 8,078 |
| `rangpur_daily_21_24.xlsx` | same | 2025-12-31 | 2024-11-25 | 1,274 |
| `sylhet_daily_21_24.xlsx` | same | 2025-12-31 | 2024-11-25 | 627 |

**Note:** the weather columns in these files are stale, but that doesn't matter — real ERA5 through 2026 is already in Postgres for all 64 districts. **Only the case counts are needed from these files.**

Regional files have 8 missing days each. Sylhet has a typo column: `DengeuCases`.

### 5.5 Dhaka yearly case totals (sanity-check against reality)

| Year | Cases | Note |
|---|---|---|
| 2016 | 5,776 | |
| 2017 | 2,653 | |
| 2018 | 10,143 | |
| 2019 | 51,803 | First major epidemic |
| 2020 | 1,224 | COVID — suppressed reporting and/or transmission |
| 2021 | 23,615 | |
| 2022 | 39,220 | |
| 2023 | **110,008** | Record year — matches known national total of ~321k / 1,705 deaths |
| 2024 | 40,765 | |
| 2025 | 31,654 | |

Totals align with published figures, so the extraction logic is trustworthy.

> **These figures are the external anchor for the new extractor** (§5.8). Independently re-deriving them from the *national* workbook gives **2025: 31,654 — exact**, and **2024: 40,422 (−343)**. The 2024 shortfall is the six missing days of 2024-07-18 → 07-23, not an extraction error: sum-of-daily equals year-end cumulative exactly in both years.

### 5.6 Pollution data — limited use

The Dhaka workbook has `SolarRad, SO2, NO2, CO, O3, PM2.5, PM10, HI` but **only for 2016-01-01 → 2018-07-31 (943 days)**.

This does **not overlap** the current 2019+ training window. To use pollution features, training would need to start from 2016 — and even then pollution would cover only ~26% of rows. Better to source fresh pollution data (OpenAQ, Copernicus CAMS) than to rely on this.

### 5.7 External data verdict: ❌ not useful as-is

`2024_Dhaka.csv` is a **Meteostat daily export** (schema `date,tavg,tmin,tmax,prcp,snow,wdir,wspd,wpgt,pres,tsun` is Meteostat's exact format).

| Problem | Detail |
|---|---|
| Coverage | 1 year (2024), 1 city (Dhaka) |
| Empty columns | `snow`, `wdir`, `wpgt`, `tsun` — 100% null |
| **No humidity** | Meteostat *daily* omits RH entirely. Humidity is one of 4 core model inputs. |
| Redundant | ERA5 already covers 64 districts, 2019–2026, better quality |

**The empty columns are NOT the problem** — `snow` is irrelevant in Bangladesh; `wdir`/`wpgt` have no established dengue link; `tsun` is minor.

**The real problem is missing humidity.** Meteostat's **hourly** endpoint includes `rhum` and `dwpt`; the daily endpoint does not. If pursuing Meteostat, pull hourly and aggregate.

**But the source has one real virtue:** ~1-day lag vs ERA5's ~3 months. That's the fix for stale predictions — though **Open-Meteo is the better tool** for that job (see §14).

⚠️ **Train/serve skew warning:** ERA5 is a grid-cell average from a reanalysis model; Meteostat is a point station observation. They systematically disagree. A model trained on ERA5 will be miscalibrated on Meteostat input. Bias correction (using the 2024–2026 overlap) would be mandatory.

---

### 5.8 ✅ The extractor (built 2026-10-01)

| File | Role |
|---|---|
| `src/ingestion/dghs_districts.py` | Bangla → `geo.districts.district_name` alias map, 65 strings → 64 districts. Raises `UnknownDistrictError` on anything unmapped. |
| `src/ingestion/parse_dghs.py` | Pure parser — no DB, no network. Header-resolved columns, facility-row aggregation, row classification. Unit-testable without the workbooks or Docker. |
| `scripts/dghs_dry_run.py` | Validation checkpoint. Parses all 725 sheets, reconciles four ways, writes nothing. |

The alias map is **exactly closed in both directions**: every one of the 65 district strings occurring in the workbooks maps to one of the 64 shapefile names, with no unmapped strings and no unused entries.

```bash
python scripts/dghs_dry_run.py --out report.json   # full run, ~2 min
python scripts/dghs_dry_run.py --limit 30          # quick pass
```

**Dry-run result over all 725 sheets:**

| Check | Result |
|---|---|
| Records parsed | **47,125** (725 × 65), **0 parse errors** |
| Coverage gaps | **0** — every entity present on every sheet |
| District subtotals | 62,496 checks, **0 mismatches** |
| National totals | 5,800 checks, 23 mismatches — **all in discharge columns**, all within 2024-10-25 → 11-05 |
| Dhaka City 2025 vs §5.5 | **31,654 — exact** |
| Dhaka City 2024 vs §5.5 | 40,422 vs 40,765 (−343) |

**The 2024 −343 remains unresolved against the stated reference.** Six dates are absent, **2024-07-18 → 07-23**, and 2025 has no calendar gaps. This establishes archive incompleteness, but neither the shutdown explanation nor attribution of the entire discrepancy to those dates was independently verified. The year-end cumulative total also differs; internal arithmetic agreement is not independent epidemiological validation.

**Fresh research audit (2026-10-01):** the dry run returned **NEEDS REVIEW (exit 1)**. Additional checks found 3 null and 1 negative occupancy records; 370 negative cumulative-discharge and 261 negative daily-discharge records; 93 violations of `occupancy = cumulative admissions − cumulative discharges − cumulative deaths` among 47,122 complete records. Preserve raw values and investigate correction/carry-over definitions before cleaning. The parser currently extracts **eight metrics**, not the 24h death columns described in §5.2. See [`RESEARCH_PLAN.md` §4](RESEARCH_PLAN.md#4-fresh-data-and-implementation-audit) for the full audit and implications.

**Still to build:** the Postgres schema and loader, and unit tests against a small synthetic fixture (the real workbooks are gitignored, so CI cannot read them).

### 5.9 ⚠️ The revision finding — original revision claim unsupported

The dry run tested the original revision-corpus premise by differencing each entity's cumulative admissions across successive available snapshots and comparing to the 24-hour figure reported on the same sheet.

**Result: zero detected discrepancies across the available report sequence.** The script compares successive available cumulative totals with the current report's 24-hour figure; it does not enforce consecutive calendar dates. This establishes an arithmetic property of these workbooks, not that DGHS never revises admissions.

Late-arriving cases could be absorbed into reporting-day totals, but this cannot be identified from these aggregate fields. Event/admission dates and multiple publication versions would be needed to estimate that process. One sheet per day does not provide a revision triangle for historical event dates.

**What does survive, and is real:**

| Evidence | Count |
|---|---|
| Non-monotonic `discharged_cumulative` (a YTD total that fell) | 58 |
| Non-monotonic `deaths_cumulative` | 1 |
| Free-text annotation rows (including non-reporting and a split note) | 6 |

The annotations are the strongest material, because the source states the correction in writing rather than leaving it to be inferred:

- **2024-10-11** — *"Rajshahi division did not provide today's dengue data. The above report is provided without Rajshahi division's data."* → a **documented missingness event**
- **2024-11-14** — *"7 previous deaths from Mymensingh, Rajshahi and Barisal divisions have been updated into the main report."*
- **2024-11-15** — *"12 previous deaths from Dhaka division updated into the main report."*
- **2025-06-13** — 4 deaths in Barguna dated `12/06/2026` (a DGHS typo for 2025) plus 1 at Dhaka Medical, added to that day's report
- **2025-09-21** — *"3 deaths dated 20/09/2025 have been added to today's report."*

**Net:** the archive contains 59 falling cumulative **transitions**, not 59 independent series, and written reporting/correction notes. These are useful quality evidence; they do not establish a full vintage corpus or guarantee a standalone paper (§9).

---

## 6. Model state

### Production model

| Field | Value |
|---|---|
| Registry name | `dengue_risk_model` |
| Version | 1 |
| Stage | **Production** |
| Algorithm | XGBoost (`max_depth=6, lr=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, min_child_weight=3`) |
| Train / validate / test | 2019–2021 (224 rows) / 2022 (232) / 2023 (280) |
| Split strategy | **Temporal — no random shuffling**, but feature leakage and test-based model selection were found; not a leakage-free forecast evaluation |

### Test-set results (2023)

| Model | RMSE | MAE | R² | Outbreak F1 |
|---|---|---|---|---|
| Seasonal Naive (baseline) | 1349 | 353 | −0.019 | 0.218 |
| Ridge (Pipeline w/ scaler) | 1169 | 378 | 0.235 | 0.662 |
| **XGBoost (Production)** | **1129** | 480 | **0.286** | 0.634 |
| LightGBM | 1137 | 544 | 0.276 | 0.626 |

Improvement over baseline: **+16.3%** (auto-promotion threshold is 15%).

### The 18 features

```
Direct weather:  temp_mean_c, temp_max_c, rainfall_mm, humidity_pct
Lag (2/4 wk):    rainfall_lag_2w, rainfall_lag_4w, temp_lag_2w, humidity_lag_2w
Rolling (4 wk):  temp_rolling_4w, rainfall_rolling_4w
Interactions:    humidity_x_temp, rainfall_x_density
Spatial:         cases_spatial_lag
Cyclical/cal:    week_sin, week_cos, month
Static:          population_density, hotspot_rank
```

### ⚠️ Honest assessment

⛔ **Void — see §6a.** The reported R² 0.286 and Outbreak F1 0.634 are not weak measurements but absent ones: F1 alone does not tell us the fraction of outbreak weeks missed or false-alarmed; report precision, recall, and the confusion matrix separately. These numbers concern contemporaneous case prediction and do not validate occupancy or 1–4-week forecasts.

**Code-level evaluation concerns:** all-history `hotspot_rank` includes held-out target information; neighboring target-week counts and contemporaneous weather are not automatically available at a forecast issue date; `register_best_model` chooses the winner on test RMSE. Row-based weather lags after the case join can skip calendar gaps. `predict.py` shifts a contemporaneous regressor rather than fitting horizon-specific targets, and feature-noise intervals are not calibrated predictive intervals. Correct these in a new research evaluation before making skill claims. A distinctive target does not excuse weak evidence (§9).

**Why performance is limited:**
- Only 8 districts with case data (56 districts contribute nothing to training)
- Weekly granularity, 736 training rows
- 2020–2021 are COVID-distorted (1,224 and 23,615 cases vs 51,803 in 2019)
- No mosquito-control, serotype, immunity, or mobility data
- Single severe-outbreak year (2023) in test

---

## 6a. ⛔ Why the prototype metrics are void (verified 2026-12-04)

Four defects, each confirmed directly against the code and the exported mart. One is fixed; three are superseded by the move to the DGHS panel and will not be repaired in the old pipeline. Full write-up in [`MODEL_CARD.md`](MODEL_CARD.md).

**1. The mart is sparse, so the lag and rolling features are mislabelled.** *(fatal)*

| Year | Weeks present | Shape |
|---|---|---|
| 2019 | 19 | week 1, then a 34-week hole, then 35–52 |
| 2020 | 5 | weeks 1–5 only |
| 2021 | 4 | weeks 5, 50, 51, 52 — a 45-week hole |
| 2022 | 29 | 1–5, hole, 26–27, hole, 31–52 |
| 2023 | 35 | 1–34, hole, 52 |

`LAG(rainfall_mm, 2) OVER (PARTITION BY district_id ORDER BY year, week)` counts **rows, not weeks**. `rainfall_lag_2w` is blank in only 16 of 736 rows (two per district), so nearly every row got a value — at 2021 week 50 the "two-week lag" reaches 2021 week 5, a 45-week gap. `temp_rolling_4w` has zero NULLs: four rows, never four weeks. The 2–4 week rainfall-to-symptom lag is the stated rationale for the whole feature set, and these columns do not implement it.

Root cause is the source. `data/raw/dengue_cases.csv` holds 597 distinct dates across five years and 8 districts — an outbreak-period scrape. The effective training set is ~28 week-slots, not three years.

**2. `cases_spatial_lag` leaks and is defined differently in each mart.** *(fatal)* Training joins neighbours on the target week (`cw_n.year = e.year AND cw_n.week = e.week`); serving joins on `e.year - 1`. The model learns a contemporaneous signal and is served climatology under one name.

**3. Year keys disagree between ingesters.** *(moderate)* `ingest_disease.py:83` pairs the calendar year with the ISO week; `ingest_era5.py:406` uses the ISO year. They diverge on 13 dates across 2019–2026.

**4. `hotspot_rank` spans all history including the test year.** *(moderate)* Target information from the evaluation period enters a predictor of that period.

**Fixed:** model selection read the test year and reported that same score. Selection and the promotion gate now read the 2022 validation year; test is read once, afterwards. See `select_winner()` in `src/models/train.py`.

**Not repairing 1–4.** All four belong to the Kaggle-derived mart, now superseded by the DGHS daily panel (47,125 records, 64 districts, 2024–2025, dense daily). Calendar-correct lags on a year holding four weeks buy nothing, and defect 3 lives in a module the new pipeline does not use. The fixes land on the new mart.

---

## 7. What's done / not done

### ✅ Done

**Days 1–7 — pipeline**
- 8-container Docker stack, all with restart policies
- PostGIS schema, auto-bootstrapped via `init_db.sql`
- 4 ingestion modules, all working
- 5 Airflow DAGs
- 7-step CTE feature pipeline in pure SQL
- 4 models + MLflow registry with auto-promotion
- Prediction → GeoJSON + Redis + DB log
- **Real ERA5 ingested**, 2019→2026, 64 districts

**Day 8 — API**
- `src/api/main.py`, 7 endpoints
- 3-tier fallback for GeoJSON: Redis → disk → live Postgres reconstruction
- Model loaded at startup via lifespan handler
- 20 tests

**Day 9 — dashboard**
- `dashboard/app.py`, 571 lines, editorial UI (user-redesigned)
- 3 tabs: Risk Map (Folium choropleth), District Detail, Model
- 22 tests

**Enhancement — `forecast_mart`**
- Current-week predictions for all 64 districts (2026-W09)

**Docs & quality**
- 118 tests, ruff clean, `pyproject.toml` config
- README, MODEL_CARD, DATA_DICTIONARY, STATUS_REPORT, ROADMAP_AND_BUSINESS

**Git & CI (2026-10-01)**
- Everything committed; `develop` merged to `main` via PR #2
- CI fixed — Python 3.11, real `requirements.txt`, lint and test split, integration tests excluded

**DGHS extractor (2026-10-01)**
- Parser, alias map and validation dry run — 47,125 records verified, 0 parse errors (§5.8)
- Niche 1 premise tested and largely disconfirmed (§5.9)

### ❌ Not done

**Day 10 — monitoring (nothing exists)**
- `src/monitoring/monitor.py` — Evidently drift detection
- `airflow/dags/dag_monitor.py`
- `airflow/dags/dag_retrain.py`
- `evidently==0.4.16` is in requirements but unused

**Day 11–12 remainder**
- `IMPACT.md`

**Orchestration gaps**
- `forecast_mart` build not wired into any DAG (manual `--forecast`)
- No prediction DAG (`predict.py` runs manually despite its docstring referencing one)

**The big one**
- **Postgres schema + loader for the 47,125 extracted DGHS records** — parser is done (§5.8), persistence is not
- **The occupancy experiment** — the cheapest test of the central research claim (§9.7, §14)

---

## 8. Bugs found and fixed (16)

Found during verification of "Days 1–7 done but untested."

| # | File | Bug | Fix |
|---|---|---|---|
| 1 | `init_db.sql` | `features.mart` schema stale, missing 5 columns | Removed DDL; `build_features.py` owns it |
| 2 | `init_db.sql` | `mlflow_db` never created | Added `CREATE DATABASE mlflow_db` |
| 3 | `init_db.sql` | No UNIQUE on disease cases | `UNIQUE(district_id, year, month, week)` |
| 4 | `ingest_boundaries.py` | **File was a stub** — DAG imported nonexistent `run()` | Wrote the implementation |
| 5 | `ingest_disease.py` | CSV is daily, not aggregated → UNIQUE violation | Aggregate to weekly before insert |
| 6 | `ingest_disease.py` | INSERT non-idempotent | `ON CONFLICT DO UPDATE` |
| 7 | `ingest_population.py` | WorldPop URL 404 | Corrected bucket path |
| 8 | `ingest_era5/population.py` | Wrong shapefile column (`ADM2_EN`) | Added `adm2_name` |
| 9 | `build_features.py` | Weeks crossing month boundaries duplicated PK | Added `cases_weekly` aggregating CTE |
| 10 | `train.py` | **Ridge scaler not logged** → predictions 1000× inflated (9M cases!) | Wrapped in sklearn `Pipeline` |
| 11 | `docker-compose.yml` | MLflow artifact uploads failed | `--serve-artifacts` |
| 12 | `ingest_era5.py` | CDS-beta returns ZIP-wrapped NetCDF | `_is_zip` + `_unwrap_zip_to_nc` |
| 13 | `ingest_era5.py` | CDS-beta renamed `time` → `valid_time` | Accept either |
| 14 | `docker-compose.yml` | Airflow tasks defaulted `POSTGRES_HOST=localhost` | Added env vars to `airflow-common` |
| 15 | `ingest_era5.py` | Future-month requests → `MultiAdaptorNoDataError` | Cap at `today.month - 3` |
| 16 | `docker-compose.yml` | postgres/redis/mlflow had no restart policy | `restart: always` |

**Most dangerous:** #10 (silent 1000× prediction inflation) and #4 (a stub file that would have blocked everything). There's now a regression test asserting `preds.max() < 50000`.

---

## 9. Research positioning & literature findings

**Assessment refreshed 2026-10-01.** The project is a strong engineering starting point, but it is **not yet a submission-ready thesis/journal study**. The earlier novelty rankings are withdrawn, including the revisions preserved as “superseded” claims: occupancy forecasting, aggregate mortality forecasting, and surveillance-aware evaluation all have related prior work. A new target or a globally-first claim is not a substitute for sound evidence.

The detailed assessment, source comparison, multiple approaches, experiment protocol, and publication gates are in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md). No new forecasting experiment has been run in this assessment.

### 9.1 What the literature check establishes

- **Bangladesh district prediction already exists:** [published EWS study, 2026](https://pubmed.ncbi.nlm.nih.gov/41893409/). Adding districts, SHAP, or another model is insufficient differentiation.
- **Dengue hospital-burden forecasting already exists:** [Brazil hospitalization forecasts with reporting delays](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0001206), published **May 29, 2026**, rather than January as previously stated. This predicts admission flows; our proposed target is the reported inpatient stock.
- **Dengue occupancy is already an active project aim:** [DART in Vietnam](https://www.dartdengue.org/) explicitly lists hospital-occupancy forecast engines. This is project-level prior work, not verification of a published result. Direct bed forecasting is also established, including [2008 work using dengue predictors](https://shu.elsevierpure.com/en/publications/predicting-bed-requirement-for-a-hospital-using-regression-models/).
- **Population-level dengue mortality forecasts exist:** [India case/death time-series forecasting, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007755/). Withdraw “all mortality prediction is patient-level.”
- **Reporting-aware dengue evaluation is established:** [Thailand real-time forecast study, 2016](https://journals.plos.org/plosntds/article?id=10.1371/journal.pntd.0004761). Robustness to specific report interruptions remains a candidate extension to test, not a proven untouched field.

This was a targeted scoping check. A reproducible full-text closest-work review, including DART outputs and datasets, remains required before any priority claim. “Not found in our search” does not mean “never done.”

### 9.2 Claims to retire and measurement limits

| Earlier statement | Current assessment |
|---|---|
| First public dengue revision corpus | No event-date × publication-date history; zero admission reconciliation discrepancies do not prove revisions never happen |
| Direct occupancy eliminates LOS assumptions and is inherently novel | Direct prediction avoids an explicit LOS parameter; it does not eliminate assumptions about discharge dynamics or establish novelty |
| Occupancy gives the number of beds a hospital will need | Reported census is treated load, not unmet demand or available staffed capacity; district totals are not a facility forecast |
| Rising CFR establishes system failure | Aggregate deaths/admissions are not linked cohorts; reporting delay, case mix, referral and ascertainment confound the ratio |
| Private share corrects underreporting | Independent ascertainment data are needed; test predictive information only with current fields |
| A weak R² is acceptable because the target is new | A useful result still needs accuracy/calibration, decision value, or a rigorous informative negative finding |

Use **reported dengue inpatient census**, rather than independently measured bed occupancy, until the DGHS measurement process is confirmed. Analyze the 64 district-reporting entities plus Dhaka City without double counting; validate residence versus hospital-location semantics. Sparse reported private admissions and data-quality exceptions (§5.8) are material research constraints.

### 9.3 Multiple viable approaches

| Rank | Approach | Evidence needed and role |
|---|---|---|
| 1 | **Probabilistic hospital-burden benchmark** | Direct census versus strong direct and admission-derived baselines at 7/14/21/28 days; primary applied thesis direction |
| 2 | **Reporting-gap robustness** | Quality-aware stock–flow/state-space extension, controlled masking with known targets, recovery evaluation and calibration; bounded extension to rank 1 |
| 3 | **Public/private service dynamics** | Coverage audit and incremental out-of-year predictive value; stronger health-services claims require capacity/referral data |
| 4 | **Reusable multi-field data resource** | Provenance, source permissions, independent technical validation, correction ledger, public reusable release; valid without a vintage claim |
| 5 | **Aggregate mortality forecasting** | Sufficient events, pooled count models, correction/lag sensitivity and external-year validation; secondary outcome until feasible |

Choose **1 + one focused part of 2**. Treat sector mix as an ablation, the data panel as a research artifact, and mortality as optional. Do not build five disconnected novelty claims into one thesis.

### 9.4 Recommended title and defensible claim

> **“Forecasting reported dengue hospital occupancy under imperfect surveillance in Bangladesh: a probabilistic district-level benchmark.”**
>
> We propose a provenance-aware benchmark to test whether reported occupancy and admission–exit dynamics improve 7–28-day dengue burden forecasts, and whether accounting for reporting gaps improves calibration and planning decisions.

This is a **proposal**, not an achieved result. The potentially distinctive contribution is the specific data/evaluation combination, subject to literature verification. Stock–flow models, uncertainty methods and missingness-aware models are established concepts. If claiming a methodological advance, specify what changes and demonstrate its added value against equivalent-information comparators.

### 9.5 What makes the study research-grade

The existing system supplies infrastructure and partial data extraction. The research package must add:

1. Audited measurement definitions, a provenance-linked raw/clean panel, and an exception ledger; investigate the fresh NEEDS REVIEW result (§5.8).
2. Issue-date-available features, explicit horizon labels, calendar-aware lags, training-only transformations, and validation-based model selection; address §6's leakage concerns.
3. Persistence/seasonal-naive, direct time-series/quantile, and train-only admission-survival comparators. Cases × fixed LOS alone is insufficient.
4. WIS, MAE, interval calibration, per-horizon/district/phase results, paired dependence-aware uncertainty, and pre-specified ablations.
5. Independent-year validation and a genuine prospective archive; historical 2026 predictions remain retrospective.
6. A useful empirical finding and a bounded decision evaluation. Capacity saturation or hospital savings need additional measured data.

A rigorous negative result may be valuable, but weak forecasts plus a different target do not automatically form a publishable paper. See the gates in [`RESEARCH_PLAN.md` §7](RESEARCH_PLAN.md#7-publication-readiness-and-practical-schedule).

### 9.6 Dataset and interruption cautions

The six-day July 2024 gap is observed; its cause and the 343-count Dhaka discrepancy are not independently resolved. The Rajshahi note identifies non-reporting, but validate whether fields were missing or carried forward. Neither event supplies true values during the missing interval. Use controlled masking of observed, audited targets for quantitative robustness tests, and keep it distinct from actual outage evidence.

The dry run's 58 discharge drops and one death drop are **transitions**, and its six annotation rows are not six independent correction events. They support a quality ledger, not a complete revision history. The current parser has eight metrics and does not yet extract daily death columns. Do not fill missing daily deaths with zero or silently clip signed cumulative corrections.

### 9.7 How to proceed and where to publish

Audit/export and the review/protocol come first; then a 7–28-day occupancy feasibility study with strong baselines. A production loader is useful but is not required for an offline backtest. Add the reporting-gap extension only after the core target and evaluation work. Keep the dashboard as a demo and pause cosmetic expansion.

A narrow, well-validated A/B study may suit a health-informatics/public-health conference. A fuller study can fit a digital-health journal; a separate verified reusable resource can fit a data journal. These are plausible audience matches, not acceptance guarantees. A top general ML venue would require stronger methodological novelty and broader evidence. No results or acceptance probabilities should be invented.

---

## 10. Business model

Full detail in [`ROADMAP_AND_BUSINESS.md`](ROADMAP_AND_BUSINESS.md). Summary:

**Recommended sequence — don't pick one buyer, stage them so each funds the next:**

| Phase | Timeline | Model | Rationale |
|---|---|---|---|
| **1. Wedge** | 0–6 mo | Grant-funded pilot (icddr,b, Wellcome, Gates, ADB) | Non-dilutive money + real data + credibility partner. Closes the accuracy gap. |
| **2. Engine** | 6–18 mo | B2B subscription — private hospital chains ("surge planner") + FMCG/pharma data licensing | Hospitals have clearest ROI; FMCG is the cash cow (dengue season = their sales season) |
| **3. Moat** | 18+ mo | Parametric insurance data licensing (reinsurers, ADB) | Highest margin; only credible after a validated multi-year track record |

**Why sustainable:** data network effects (every week compounds and can't be bought retroactively); one engine serves many buyers at near-zero marginal cost; the public-good version *generates the data* that powers the commercial versions.

**The gating item:** demonstrate useful calibrated forecasts and a concrete planning decision. F1 0.634 is not “63% accuracy,” and a backtest alone does not establish willingness to pay. Commercial demand needs partner/user evidence.

**Potential alignment:** reported hospital-burden forecasting (§9) may support surge planning. Facility-level sales claims require catchment, referral, staffed-bed capacity, and validation with a hospital; district census forecasts alone do not establish unmet demand or revenue.

---

## 11. Key decisions and rationale

| Decision | Why |
|---|---|
| **Features built in SQL, not pandas** | Runs inside Postgres; auditable; single source of truth for both training and serving |
| **6-hourly ERA5, not hourly** | 4× cheaper at CDS, 4× faster processing; weekly aggregates don't need diurnal resolution |
| **Parallel CDS submission (sem=4)** | Queue waits dominate; overlapping them cut a multi-hour job to ~1 hour |
| **Per-month NetCDF cache on disk** | Crash/power-cut safe; retries skip completed months (this machine has had repeated power cuts) |
| **Pre-rasterized masks + numpy** | Replaced 138k rasterio calls/month with 64 numpy ops — ~100× faster |
| **MLflow `--serve-artifacts`** | Airflow container can log artifacts over HTTP without sharing a filesystem with MLflow |
| **Separate `forecast_mart`** | Training mart needs the case join (for the target); serving doesn't. Splitting them let the dashboard show 2026 data without polluting the training set. |
| **Last-year spatial-lag stand-in** | For future weeks, neighbour case counts are unknown. Climatology repeats, and the model is already trained to read this signal. Approximation is acknowledged. |
| **`restart: always` everywhere** | Power cuts during development repeatedly killed the stack |
| **Ridge wrapped in `Pipeline`** | The scaler must travel with the model into MLflow — otherwise raw features hit scaled coefficients (bug #10) |

---

## 12. Known issues, gotchas, ops notes

### 🔴 Blocking / important

| Issue | Detail |
|---|---|
| **Docker goes down frequently** | Power cuts on this machine. Data survives (named volumes), but the stack needs `docker compose up -d` after each. |
| **No valid model measurement** | Prototype metrics are void, not merely weak — see §6a. Nothing may be cited until the DGHS mart is built and re-measured. |
| **`new dataset/` exists only on this machine** | Gitignored (correctly — 26 MB of binaries), so a fresh clone cannot run the extractor or its dry run. **There is no second copy. Back it up.** |
| **Research evidence incomplete** | Revision priority claim withdrawn; burden forecasting has related prior work. Target quality and leakage-free evaluation precede novelty/performance claims (§9, §14). |

### 🟡 Minor

| Issue | Detail |
|---|---|
| `psutil` in `Dockerfile.api` | Installed but never imported. Harmless, removable. |
| Model tab bar chart | Plots RMSE (1129) and MAE (480) on the same axis as R² (0.286) and F1 (0.634) — the 0–1 metrics render as invisible lines. Metric cards above already show them. Split or drop the chart. |
| `forecast_mart` not in a DAG | Manual `--forecast` invocation |
| No prediction DAG | `predict.py` docstring references an orchestration DAG that doesn't exist |
| Sylhet column typo | `DengeuCases` in `sylhet_daily_21_24.xlsx` |
| 8 missing days | In each regional arranged file |

### ⚙️ Ops notes

- **Windows console can't print Bangla** — `UnicodeEncodeError` with cp1252. Write output to a UTF-8 file and read it back.
- **Git Bash mangles container paths** — `/opt/airflow/...` becomes `C:/Program Files/Git/opt/airflow/...`. Use PowerShell for `docker exec`, or prefix paths with `//`.
- **`docker cp` into an existing dir nests it** — `docker cp tests container:/opt/airflow/tests` creates `/opt/airflow/tests/tests`. Delete first or copy individual files.
- **User-installed pip packages vanish on container recreate** — `pytest`, `ruff`, `fastapi`, `httpx` were installed with `pip install --user` into the scheduler. Recreating the container loses them. They're now pinned in `Dockerfile.airflow`, but a rebuild is needed for that to take effect.
- **Container file permissions** — the `airflow` user (UID 50000) can't always write to bind-mounted Windows paths. Use `-u root` for `chown`/`rm` operations.
- **Port 5000 was taken** on this machine (a node process), so MLflow maps to **5001** on the host.

### 🔑 Credentials / endpoints

| Service | URL | Credentials |
|---|---|---|
| Airflow | http://localhost:8080 | `admin` / `admin` |
| MLflow | http://localhost:5001 | none |
| API docs | http://localhost:8000/docs | none |
| Dashboard | http://localhost:8501 | none |
| Postgres | `localhost:5432` | `dengue_admin` / `dengue_pass_2024` / db `dengue_db` |
| Copernicus CDS | `.cdsapirc` at repo root | PAT — **licence must be accepted on the CDS website per dataset** |

> ⚠️ These are development credentials committed in plain text. Rotate and externalise before any deployment.

---

## 13. Command reference

```bash
# Bring the whole stack up (after a power cut / reboot)
docker compose up -d

# --- Ingestion ---
docker exec dengue_airflow_scheduler python /opt/airflow/src/ingestion/ingest_boundaries.py
docker exec dengue_airflow_scheduler python /opt/airflow/src/ingestion/ingest_disease.py
docker exec dengue_airflow_scheduler python /opt/airflow/src/ingestion/ingest_population.py --year 2020

# ERA5 (via Airflow — long-running, ~1 hr for 5 years)
docker exec dengue_airflow_scheduler airflow dags unpause ingest_era5_weather
docker exec dengue_airflow_scheduler airflow dags trigger ingest_era5_weather

# --- Features ---
docker exec dengue_airflow_scheduler python /opt/airflow/src/features/build_features.py --export     # training mart
docker exec dengue_airflow_scheduler python /opt/airflow/src/features/build_features.py --forecast    # serving mart

# --- Model ---
docker exec dengue_airflow_scheduler python /opt/airflow/src/models/train.py
docker exec dengue_airflow_scheduler python /opt/airflow/src/models/predict.py --weeks-ahead 4
docker exec dengue_airflow_scheduler python /opt/airflow/src/models/predict.py --use-training-mart   # back-test mode

# --- Quality ---
docker exec -w /opt/airflow -e API_URL=http://api:8000 dengue_airflow_scheduler python -m pytest tests/ -v
docker exec -w /opt/airflow -u airflow dengue_airflow_scheduler python -m ruff check src/ tests/ dashboard/

# --- Screenshots (Playwright + headless Chromium in the scheduler container) ---
docker exec -w /opt/airflow dengue_airflow_scheduler python scripts/screenshot_dashboard.py

# --- DGHS extraction (runs on the HOST, not in a container) ---
# Needs `new dataset/` present; reads the workbooks directly, writes nothing to the DB.
python scripts/dghs_dry_run.py                      # all 725 sheets, ~2 min
python scripts/dghs_dry_run.py --limit 30           # quick pass
python scripts/dghs_dry_run.py --out report.json    # full JSON report
```

> **Note:** Run `docker exec` from **PowerShell**, not Git Bash, to avoid path mangling.

> **Note:** The dry run prints Bangla. It forces UTF-8 on stdout itself, but if you pipe it
> somewhere that re-imposes cp1252 you will get `UnicodeEncodeError` — use `--out` and read
> the JSON instead.

---

## 14. Next steps

**Research takes priority.** Follow [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) for targets, comparators, split rules, quality policies and publication gates. The revised direction has not yet been experimentally validated.

### 1. Audit and freeze the study design (approximately days 1–3)

- Export the parsed district-day panel to a versioned tidy file with original/clean values, quality flags, source hashes and annotation links. Audit negative census/discharges, stock identities, national discharge mismatches, sector reporting, geography and the unresolved Dhaka reference difference.
- Complete the closest-work review and freeze the primary question, 7/14/21/28-day census targets, issue-time availability assumptions and independent validation dates.
- Implement the idempotent Postgres loader and synthetic-fixture tests alongside the export if useful; the scientific feasibility study can run offline first. Store Dhaka City as a separate reporting entity.
- Keep report date, actual acquisition/publication time where known, and extraction version distinct. One calendar sheet per date is not a historical vintage dimension. Daily death columns need a parser extension before claiming they are extracted.

### 2. Run the occupancy feasibility study (approximately days 4–10)

Use a daily calendar and only past/issue-date-available inputs. Compare persistence/seasonal-naive, direct autoregressive/quantile, and admission-derived occupancy with an estimated training-only survival kernel, including existing inpatients. Fit explicit horizon labels; do not reuse shifted contemporaneous case predictions. Compare MAE, WIS and calibration by horizon and entity, including failures. No experiment has been run yet, and a win over a fixed-LOS proxy alone would not establish a thesis or product.

### 3. Build the bounded research extension (weeks 2–4)

Test stock–flow modeling with explicit observation error and report-age/quality inputs against equally informed baselines. Add admissions, exits, sector share and lagged weather through ablations. Test controlled missing-report blocks on known targets and examine actual documented interruption recovery separately. Do not score imputed targets as truth.

### 4. Validate and package the evidence (weeks 4–12+, source-dependent)

Recover comparable 2026 reports for a frozen temporal holdout. Start timestamped prospective forecasts only after locking the protocol; seasonal follow-up takes real elapsed time. Add archived issue-date weather forecasts only when comparing their incremental value. Produce reproducible tables/figures, source/cleaning documentation, code/data releases with appropriate permissions, and a bounded manuscript. Partner review can establish planning thresholds and capacity semantics; no outreach is performed by this plan.

### 5. Resume product infrastructure after the research gate

Drift monitoring, loader orchestration, alerts and dashboard improvements follow a stable evaluation. Keep automatic model promotion out of the held-out experiment. Do not add pollutants, mobility or another architecture unless a stated hypothesis and available data justify them.

---

## 14a. Getting 2026 data (verified 2026-10-01)

The workbooks in `new dataset/` cover 2024–2025 only. 2026 matters for two of three reasons:

| Use | Blocked by the gap? |
|---|---|
| **Prediction** | **No.** The 18 features are weather-driven; there is no lagged-case input. `forecast_mart` already substitutes last year's same-week value for `cases_spatial_lag`. Serving works from ERA5 alone. |
| **Evaluation** | **Yes.** Comparable 2026 targets are needed for a separate year holdout; historical dates are retrospective, and only issue-time-archived future forecasts are prospective. No outbreak-severity claim is required to justify this validation year. |
| **Training** | Partly. More comparable years can improve development coverage, but do not use a reserved validation year for fitting/tuning and then describe its scores as independent. |

**Source — district-level daily press releases as PDF:**

```bash
curl -A "Mozilla/5.0" \
  -e "https://dghs.gov.bd/pages/static-pages/dengue-press-release-gxrgtg-6a9eb4cc7a024513d1b8c896" \
  -O "https://dashboard.dghs.gov.bd/osource/images/docs/vpr/20260903_dengue_all.pdf"
```

- The archive page links **1,882 PDFs back to 2019-08-27**, through 2026-09-03. Files after that date moved to a separate listing (opaque hashed slugs under `/pages/static-pages/`) — **not yet located**.
- ⚠️ **The `Referer` header is required.** Without it the server returns **403**, not 404 — easy to misdiagnose as a wrong URL.
- Same facility-level tables and columns as the workbooks.
- ⚠️ **The Bangla text layer is font-mangled** (`মেডিকেল কলেজ` extracts as `র রিমকল কমলজ`) — a legacy Bijoy/ASCII cmap. Bangla *digits* extract correctly, so numbers are recoverable via row position and serial number, but district names need a cmap repair or positional matching.
- Prior art worth reading before writing ours: [`sps1590/dengue_daily_report`](https://github.com/sps1590/dengue_daily_report), which solves the same parsing problem.
- The [DGHS dashboard](https://dashboard.dghs.gov.bd/pages/heoc_dengue_v1.php) itself is **division-level only**, with no district breakdown and no export. The PDFs are the only district-level route.

### Additional data sources worth adding

| Purpose | Source |
|---|---|
| Recent + forecast weather | [Open-Meteo](https://open-meteo.com) — free, no key, 16-day forecast, ERA5-derived archive |
| Station observations (~1-day lag) | [Meteostat](https://meteostat.net/en/) — use **hourly** endpoint for humidity |
| Solar / met, global | [NASA POWER](https://power.larc.nasa.gov/) |
| Air quality | [OpenAQ](https://openaq.org), [Copernicus CAMS](https://ads.atmosphere.copernicus.eu) |
| Vector habitat (NDVI/NDWI, LST, standing water) | [Google Earth Engine](https://earthengine.google.com) |
| Early behavioural signal | Google Trends via `pytrends` — searches for "ডেঙ্গু"/"dengue"/"platelet" can lead official reports |
| Boundaries, population, facilities | [HDX Bangladesh](https://data.humdata.org/group/bgd) |
| Upstream surveillance | [DGHS](https://dghs.gov.bd), [IEDCR](https://iedcr.gov.bd) |

> ⚠️ Verify exact endpoint paths — organisations and datasets are real, but URL structures change.

---

## 15. Related documents

| File | Contents |
|---|---|
| [`README.md`](README.md) | Setup, quickstart, architecture, API examples, dev workflow |
| [`STATUS_REPORT.md`](STATUS_REPORT.md) | Chronological build narrative, bug-fix log, day-by-day state |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Model purpose, intended use, metrics, training data, ethics, maintenance (Mitchell et al. template) |
| [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | Every column in every table, plus Redis keys and filesystem artifacts |
| [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) | Current research assessment, verified prior work, alternative approaches, audit, experimental protocol and publication gates |
| [`ROADMAP_AND_BUSINESS.md`](ROADMAP_AND_BUSINESS.md) | Technical roadmap tiers, business-model survey, implementation phases, risks |
| **`PROJECT_CONTEXT.md`** | **This file — master context** |

---

## One-paragraph summary for a newcomer

A working Bangladesh dengue engineering prototype with weather ingestion, PostGIS, MLflow, API and dashboard. Its recorded case-model scores are preliminary and do not establish issue-time-valid multi-horizon skill (§6). A local DGHS archive supplies 725 reports and 47,125 records across 64 district-reporting entities plus Dhaka City, with admissions, reported inpatient census, discharges, deaths and sector splits. Extraction works, but the fresh audit returns NEEDS REVIEW, and eight metrics rather than daily death splits are currently recovered. The revision-corpus claim is withdrawn; occupancy, mortality and reporting-aware forecasting have related prior work. The recommended research is a provenance-aware probabilistic hospital-census benchmark with strong direct/admission-derived baselines and one bounded reporting-gap extension. It is a promising thesis proposal, not yet a finished publication or validated planning product. Audit/export, review/protocol and the feasibility backtest come next; see RESEARCH_PLAN.md for the evidence and gates.
