# Model Card — `dengue_risk_model`

*Following the [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) template.*

## Research audit note — 2026-10-01

The model and metrics below describe the existing engineering prototype. They do not establish prospective or leakage-free 1–4-week forecast skill. Code inspection found all-history target information in `hotspot_rank`, target-week neighbor counts, potentially non-calendar SQL lags after the case join, and winning-model selection using test RMSE. The future-serving routine shifts a contemporaneous regressor and persists weather rather than evaluating explicit forecast-horizon targets. Feature-noise intervals have not been calibrated against held-out forecast errors.

These findings are documented, not fixed in this report update. A fresh research evaluation must use issue-date-available inputs, training-only transformations, validation-based selection, explicit horizon labels and an independent test period. The proposed occupancy model is not trained or registered yet. See [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

## ⛔ Measurement verdict — 2026-12-04

**Every metric in this card is void.** Not "uncertain", not "optimistic" — the features they were measured on do not contain what their names say. Do not cite, quote or present any number below. They are retained only as a record of what the prototype reported.

Four defects were verified directly against the code and the exported mart. One was fixed; three are superseded by the move to the DGHS panel and will not be repaired in the old pipeline.

**1. The feature mart is sparse, so the lag and rolling features are mislabelled.** *(fatal, not fixed — superseded)*

Week coverage in `data/processed/features_mart.csv`:

| Year | Weeks present | Shape |
|---|---|---|
| 2019 | 19 | week 1, then a 34-week hole, then 35–52 |
| 2020 | 5 | weeks 1–5 only |
| 2021 | 4 | weeks 5, 50, 51, 52 — a 45-week hole |
| 2022 | 29 | 1–5, hole, 26–27, hole, 31–52 |
| 2023 | 35 | 1–34, hole, 52 |

Lags use `LAG(rainfall_mm, 2) OVER (PARTITION BY district_id ORDER BY year, week)`. **`LAG` counts rows, not weeks.** On a series with holes this size it reaches back to whatever row precedes, regardless of calendar distance. `rainfall_lag_2w` is blank in only 16 of 736 rows — two per district, the first two — so nearly every row received a value. At 2021 week 50 the "2-week lag" reaches 2021 week 5: a 45-week gap. `temp_rolling_4w` has zero NULLs; it is four rows, never four weeks.

The 2–4 week rainfall-to-symptom lag is the stated epidemiological rationale for the feature set. These columns do not implement it. Root cause is the source: `data/raw/dengue_cases.csv` holds 597 distinct dates across five years and 8 districts — an outbreak-period scrape, not a continuous series. The effective training set is roughly 28 week-slots, not three years.

**2. `cases_spatial_lag` leaks, and means different things in the two marts.** *(fatal, not fixed — superseded)*

The training mart joins neighbours on `cw_n.year = e.year AND cw_n.week = e.week` — the target week's own neighbouring counts, unavailable at forecast time. The serving mart joins on `e.year - 1`. The model therefore learns a strong contemporaneous signal and is served weak seasonal climatology under the same feature name.

**3. Disease and weather ingestion disagree on the year key.** *(moderate, not fixed — superseded)*

`ingest_disease.py:83` pairs the **calendar** year with the **ISO** week; `ingest_era5.py:406` uses the **ISO** year. They diverge on 13 dates across 2019–2026 (e.g. 2021-01-01 is ISO 2020-W53 but calendar year 2021), so boundary rows either fail to join or join to a week nearly a year away.

**4. `hotspot_rank` is computed over all history, including the test year.** *(moderate, not fixed — superseded)*

`PERCENT_RANK() OVER (ORDER BY AVG(dengue_cases))` runs across the whole of `disease.dengue_cases`, so test-period target information enters a feature used to predict that period.

**Fixed:** winning-model selection read the test year and then reported that same test score. Selection and the promotion gate now read the 2022 validation year; test is read once, after the winner is fixed. See `select_winner()` in `src/models/train.py` and its regression tests.

**Why 1–4 are not being repaired here.** All four are properties of the Kaggle-derived mart, which is being replaced by the DGHS daily panel: 47,125 records, 64 districts, 2024–2025, dense daily coverage with one six-day gap. Fixing calendar-correct lags on a series where 2021 holds four weeks buys nothing. Defect 3 lives in `ingest_disease.py`, which the new pipeline does not use. The fixes land on the new mart instead.

## Model Details

- **Name:** `dengue_risk_model` (MLflow registry)
- **Current Production version:** v1 (XGBoost), promoted 2026-05-26
- **Type:** Tabular regression (predicting weekly dengue case counts per district)
- **Algorithm:** Gradient-boosted trees (`xgboost.XGBRegressor`, objective `reg:squarederror`)
- **Hyperparameters:** `max_depth=6, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, min_child_weight=3`
- **Training framework:** scikit-learn 1.4.0 + xgboost 2.0.3
- **Tracking:** MLflow 2.10.2
- **Author:** dengue_team (per project metadata)
- **License:** Inherits from the dataset licenses (CC-BY for ERA5-Land, CC-BY-4.0 for WorldPop, Kaggle terms for dengue case CSV)

## Intended Use

### Primary use
- Weekly dengue case forecasting and risk-tier classification (`Low / Moderate / High / Critical`) per Bangladeshi district
- Decision support for public health officers: which districts need surveillance + vector-control resources next week

### Out-of-scope use
- **Not** an individual-risk calculator. Predictions are aggregate counts, not per-person probabilities.
- **Not** a diagnostic tool. Does not replace lab-confirmed case reporting.
- **Not** valid outside Bangladesh — climate and serotype dynamics differ regionally.

## Factors

### Geographic
- Trained only on districts that have historical case reports (the 8 divisional capitals: Dhaka, Chittagong/Chattogram, Khulna, Rajshahi, Barisal/Barishal, Sylhet, Rangpur, Mymensingh)
- Spatial-lag feature uses adjacent-district case counts; districts with no reporting neighbors get `cases_spatial_lag = 0`

### Temporal
- Training data: 2019–2021 (3 years)
- Validation: 2022 (1 year)
- Test: 2023 (used for winning-model selection/registration, so not a fully untouched final evaluation)
- **No random shuffling**, but the temporal split does not protect against the feature/selection concerns above

## Metrics

> ⛔ **Void — do not cite.** See the measurement verdict above. These were produced from features that do not contain what their names describe (`rainfall_lag_2w` is not a two-week lag; `cases_spatial_lag` leaks the target week). The table is kept as a record of what the prototype reported, not as evidence of forecast skill. The caveats beneath it understate the problem: they describe a modest model, where the correct reading is that the quantity was never measured.

Measured on the held-out **2023** test set (280 weekly observations).

| Model | RMSE | MAE | R² | Outbreak F1 (≥20 cases/wk) |
|---|---|---|---|---|
| Seasonal Naive (baseline) | 1349 | 353 | -0.019 | 0.218 |
| Ridge Regression | 1169 | 378 | 0.235 | 0.662 |
| **XGBoost (Production)** | **1129** | 480 | **0.286** | 0.634 |
| LightGBM | 1137 | 544 | 0.276 | 0.626 |

The Production model improves on the seasonal-naive baseline by **16.3%** RMSE. The original automatic-promotion rule (>15% improvement) was met.

### Caveats on these numbers
- R² of 0.286 is modest — the model captures roughly 29% of test-set variance. Real-world dengue is driven by many unobserved factors (mosquito-control campaigns, serotype shifts, household behaviour).
- RMSE exceeding MAE is consistent with some large errors; district/phase-specific analysis is needed to establish performance during typical weeks or outbreak peaks.
- Outbreak F1 of 0.63 does not identify the missed-event or false-alarm fraction. Report precision, recall and counts separately; suitability for triage has not been demonstrated.

## Training Data

| Source | Rows | Coverage | Provenance |
|---|---|---|---|
| `disease.dengue_cases` | 856 weekly | 8 districts × 2019–2023 | Kaggle Bangladesh dengue dataset (daily counts; aggregated weekly) |
| `geo.districts` | 64 polygons | Whole country | [HDX/UN OCHA bgd_admin2 shapefile](https://data.humdata.org/dataset/cod-ab-bgd) |
| `geo.district_population` | 64 | 2020 reference year | [WorldPop 1km Global Mosaic](https://www.worldpop.org/) |
| `weather.era5_district_weekly` | 17,216 weekly | 64 districts × 2019–2026-Q1 | [Copernicus ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) (6-hourly, zonal-aggregated to weekly) |

### Feature set (18 used by the model)
Direct weather: `temp_mean_c`, `temp_max_c`, `rainfall_mm`, `humidity_pct`
Lag (2/4 weeks): `rainfall_lag_2w`, `rainfall_lag_4w`, `temp_lag_2w`, `humidity_lag_2w`
Rolling (4-week): `temp_rolling_4w`, `rainfall_rolling_4w`
Interactions: `humidity_x_temp`, `rainfall_x_density`
Spatial: `cases_spatial_lag`
Cyclical / calendar: `week_sin`, `week_cos`, `month`
Static: `population_density`, `hotspot_rank`

See `DATA_DICTIONARY.md` for definitions.

## Quantitative Analyses

### Per-district performance
The model performs best on Dhaka (largest training signal), worst on Sylhet (smallest case counts). Per-district RMSE was not separately broken out — recommended next step.

### Per-year breakdown
| Year | Total cases | Mean weekly cases |
|---|---|---|
| 2019 | 37,691 | 248 |
| 2020 | 193 | 1.3 |
| 2021 | 450 | 3.0 |
| 2022 | 58,406 | 384 |
| 2023 | 101,312 | 666 |

2020-2021 anomaly likely reflects COVID-era under-reporting + lockdown reducing mosquito-human contact. This creates a non-stationary signal the model cannot fully account for.

## Ethical Considerations

### Risk of misuse
- **Resource allocation bias:** If decision makers route resources solely to districts the model rates "Critical", they may neglect districts where the model has poor coverage (the 56 districts without historical case data).
- **Reporting feedback loop:** Districts that under-report cases will have low historical signal → low predicted risk → less surveillance → less reporting. The hotspot-rank feature can amplify this.
- **Climate-only attribution:** The model treats weather as the primary driver. Public health interventions (e.g. larvicide campaigns) are not in the feature set, so their effects appear as "unexplained variance".

### Privacy
- Disease data is aggregated to district-week. No PII.
- Sources are publicly accessible; redistribution rights for each component have not been established by this research audit.

### Recommendations for safe use
1. **Pair model output with reporting-volume context.** A "Low" tier for a district with zero historical cases means "we don't know", not "safe".
2. **Re-evaluate quarterly.** Climate, mosquito vectors, and reporting infrastructure all drift.
3. **Validate triage usefulness separately.** F1 of 0.63 alone does not establish operational safety, alert utility, or acceptable missed-event rates.

## Caveats & Recommendations

- The model has only ever seen one severe-outbreak year (2023) in its test set. Performance on a 2024+ outbreak cannot be assured.
- The intervals from 5% feature-noise injection are sensitivity ranges, not calibrated prediction intervals or a true posterior. Wide intervals on `Critical` districts deserve human review.
- Population data is fixed at 2020. By 2026+ this is a 6-year lag — population growth in fast-urbanizing districts (Dhaka, Gazipur) is not captured.
- Recommend retraining quarterly via `airflow dags trigger build_feature_mart` followed by a manual `train.py` run, then comparing the new RMSE to the current Production model before promotion.

## Maintenance

- **Owner:** dengue_team
- **Retraining trigger:** Day 10 of the project plan adds a `dag_monitor.py` that compares predictions to actuals with a 4-week lag, and `dag_retrain.py` that fires `train.py` if RMSE degrades by >15%.
- **Rollback:** MLflow keeps all historical versions. `client.transition_model_version_stage(name="dengue_risk_model", version=N, stage="Production")` to swap.
