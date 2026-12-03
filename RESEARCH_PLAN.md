# Research assessment and publication plan

**Assessment date:** 2026-10-01 (Asia/Dhaka). **Status:** research proposal; no new forecasting results have been produced. This report supersedes earlier novelty rankings in `PROJECT_CONTEXT.md` and the publication assumptions in `ROADMAP_AND_BUSINESS.md`.

## 1. Verdict and recommended contribution

The project is a useful engineering prototype and a credible starting point for a thesis. It is **not yet a submission-ready research study or a validated planning tool**. Its strongest assets are the recoverable DGHS hospital-surveillance fields and the working infrastructure. Its missing pieces are a bounded research question, verified measurement definitions, trustworthy forecast evaluation, uncertainty calibration, and an independent validation period. A new neural architecture is not required for an applied research contribution. A claim of being globally first is also not required.

**Recommended title:** *Forecasting reported dengue hospital occupancy under imperfect surveillance in Bangladesh: a probabilistic district-level benchmark.*

**Proposal claim, valid now:**

> We propose a provenance-aware benchmark to test whether reported hospital occupancy and admission–exit dynamics improve 7–28-day dengue burden forecasts, and whether accounting for reporting gaps improves forecast calibration and planning decisions, using Bangladesh DGHS daily reports.

This claim describes work to be done. It does not assert a novel algorithm, superior performance, complete surveillance, or a globally unique dataset. After experiments, replace it with a quantitative result: the horizon, target, strongest comparator, paired uncertainty on the improvement, validation dates, and any horizon where the method failed. If the method loses, report that result and explain what the benchmark establishes; publication still requires a useful, supported finding.

**Potential distinctive contribution:** the evaluated combination of a provenance-linked Bangladesh occupancy panel, admission/discharge information, reporting-quality flags, fair direct-versus-flow-derived comparisons, and operationally relevant probabilistic evaluation. This is a **candidate gap**, not an established first. Determine its distinctiveness against the closest studies before committing the thesis to it.

## 2. What the pasted critique gets right—and what needs correction

| Proposed claim | Assessment | Defensible replacement |
|---|---|---|
| First public dengue revision corpus | Unsupported: these sheets lack repeated observations of the same historical event date at multiple publication dates | A daily report panel with provenance and documented correction notes |
| DGHS never revises admissions | Too strong: zero discrepancies in this archive's cumulative-versus-daily reconciliation cannot prove this universally | No such discrepancies were detected in the available report sequence |
| Late cases must be absorbed into today's count | Plausible, unidentifiable from these fields | Admission/event dates and publication histories are needed to estimate delay |
| Nobody forecasts dengue hospital occupancy | Unsafe: dengue occupancy is explicitly within DART's remit; older bed prediction uses dengue predictors | Evaluate the specific Bangladesh setting and target against related occupancy work |
| All mortality prediction is patient-level | False: population dengue death time-series forecasts exist | Assess whether district-week mortality forecasting adds useful information beyond admission history |
| Rising CFR proves health-system failure | Unsupported: case mix, referral, serotypes, outcome lag, death corrections, and ascertainment also change the ratio | Report an aggregate reported death-to-admission indicator; test associations without a causal interpretation |
| Private share estimates underreporting | Not identifiable without an independent denominator or ascertainment study | Test incremental predictive value of reported private admissions share |
| Occupancy equals beds needed | Occupancy measures treated/reported load; unmet demand and staffed capacity are unobserved | Forecast the reported current inpatient census; validate capacity alerts separately |
| Two days and a win over cases × LOS establishes a thesis/product | A feasibility result only; that comparator alone is weak | A staged study with strong baselines, held-out years, calibration, and decision evaluation |
| Low R² stops mattering when the target is different | A new target does not make poor forecasts useful | Accuracy, calibration, or a rigorous informative failure analysis must support the contribution |

The dashboard remains a demonstration and possible dissemination tool. Keep it, but pause cosmetic expansion while testing the research question. Neither a dashboard nor the choice of XGBoost/LSTM/GNN establishes novelty.

## 3. Literature check: the closest prior work

This is a **targeted scoping search**, not a systematic review or proof of absence. Searches on 2026-10-01 covered dengue occupancy/bed-demand forecasting, mortality forecasting, public/private surveillance, reporting interruptions, and probabilistic evaluation. Broad searches and exact phrases were followed by primary article, author-institution, and project pages. Some publisher/PMC pages were blocked; accessible primary pages and abstracts are identified below. No conclusions about uninspected full methods are made.

| Primary source | What it establishes | Consequence for this project |
|---|---|---|
| [Shiddik et al., district-level Bangladesh EWS, 2026](https://pubmed.ncbi.nlm.nih.gov/41893409/) | Published district-level dengue prediction using climatic and other determinants | Geography plus ML alone is insufficient differentiation; abstract inspected |
| [Palmer et al., dengue hospitalizations in Brazil, 2026](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0001206) | Regional hospitalization forecasts and realistic reporting-delay comparisons | Hospital burden and realistic data latency are already research topics; distinguish the inpatient stock target and explicit interruption evaluation |
| [DART consortium](https://www.dartdengue.org/) | Its project timeline explicitly includes hospital-occupancy forecasting engines in Vietnam | Rules out assuming that dengue occupancy is untouched; a project description is not evidence of a published benchmark or achieved performance |
| [Kumar, Jiao and Shim, 2008](https://shu.elsevierpure.com/en/publications/predicting-bed-requirement-for-a-hospital-using-regression-models/) | Next-week occupied-bed prediction includes dengue cases and rainfall as predictors | Direct bed prediction is longstanding; this is not necessarily dengue-only occupancy |
| [NHS bed-occupancy forecasting study, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8517824/) | Direct time-series occupancy forecasting in a national health system | Direct prediction itself is an established comparator, not a methodological invention |
| [Tripathy et al., dengue cases and deaths in India, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007755/) | Population-level dengue case and death forecasting | Withdraw the claim that all dengue mortality prediction is clinical |
| [Real-time dengue prediction in Thailand, 2016](https://journals.plos.org/plosntds/article?id=10.1371/journal.pntd.0004761) | Forecast evaluation accounts for delayed surveillance | Availability-aware evaluation is established; apply and extend it rather than claim its invention |
| [Bayesian dengue reporting-delay correction, Thailand, 2020](https://link.springer.com/article/10.1186/s12942-020-00199-0) | Nowcasting uses a reporting-delay triangle with uncertainty | Our archive does not supply that triangle; do not pretend missing sheets reveal event-level delay |
| [Malaysia hospitalization estimation, 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6090758/) | Public/private hospital information and separate hospitalization sources inform burden estimation | Sector-aware ascertainment research exists; our ratio alone cannot identify missing incidence |
| [Brazil surveillance/transmission interruption study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11709241/) | Examines surveillance and care changes during COVID-19 | A surveillance interruption alone is not a new research topic |
| [Bracher et al., 2021](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008618) | Weighted interval score evaluates interval forecasts using a proper scoring rule | Use WIS and interval coverage; neither metric is novel |

The Brazil hospitalization article was **published May 29, 2026**, not January 2026 as the previous report stated. Admission counts are a flow; the number currently hospitalized is a stock. That distinction is scientifically useful but does not establish global priority.

Before submission, complete a reproducible review in PubMed and an institutional index such as Scopus/Web of Science, with Scholar/project/repository searches for grey literature. Combine dengue with occupancy/inpatient census/bed-days/admissions/discharges, forecast/prediction, reporting delay/missingness/outage, public/private sector, and Bangladesh/other endemic settings. Record query, database, date, exclusions, and full-text status. Extract target, geography, years, horizon, issue-time input availability, baselines, uncertainty, interruptions, public data/code, and operational evaluation. Search references and citing papers, especially DART publications/code. Keep a closest-work matrix and refresh it before submission. An unsuccessful search warrants “not identified in our search,” never “does not exist.”

## 4. Fresh data and implementation audit

Re-ran `python scripts/dghs_dry_run.py --out data/processed/dghs_research_audit.json --max-show 2` against both local national workbooks. It completed with **exit code 1, NEEDS REVIEW**. The JSON is a local, ignored artifact; the workbooks remain outside version control. A second read through `iter_workbook` counted nulls, negatives, private-admission activity, calendar gaps, and the same-snapshot stock identity. Counts below describe district aggregates, not all underlying cell defects.

| Check | Observed result |
|---|---|
| Reports/entities | 725 dated sheets; 65 reporting entities; 47,125 records |
| Parsing / district subtotals | 0 parse errors; 62,496 subtotal comparisons, 0 mismatches |
| National reconciliation | 23 mismatches: 11 cumulative-discharge and 12 daily-discharge comparisons |
| Calendar coverage | Six absent dates, July 18–23, 2024; no 2025 calendar gaps |
| Admission reconciliation | 0 discrepancies between successive available cumulative totals and same-sheet daily totals; this check does not itself establish one-day spacing |
| Falling cumulative totals | 58 discharge transitions; 1 death transition; these are transitions, not 59 separate series |
| Prose | 6 annotation rows; includes non-reporting and a split multi-row note, so not 6 independent correction events |
| Null district aggregate fields | Occupancy 3; government admissions 12; private admissions 4 |
| Negative district aggregate values | Occupancy 1; cumulative discharges 370; daily discharges 261 |
| Stock identity | `O = cumulative_admissions - cumulative_discharges - cumulative_deaths` fails in 93 of 47,122 complete records |
| Reported private admissions | Positive in 2,074 of 47,121 non-null records (4.4%); 611 positive records are Dhaka City |
| Dhaka City year-end reference | 2025 matches 31,654; 2024 gives 40,422 versus the stated 40,765 reference, difference 343 |
| Current extraction capability | Eight metric fields; 24h death columns are not currently extracted, even on the wider sheets |

The July gap is established. Its attribution to the internet shutdown, and the explanation of the 343-count discrepancy by that gap, require independent source checks. The **year-end cumulative** reference also differs, so missing daily sheets alone do not settle the discrepancy. Source-internal arithmetic agreement is not an independent validation of epidemiological truth.

Negative discharges may involve corrections or year-boundary carry-over; investigate source definitions before treating them as impossible events. A negative current inpatient count cannot represent a physical census. Preserve the original value and attach a quality flag; do not silently clip it. Reported zeros in private admissions cannot be assumed to mean that a district has no private care.

**Measurement limits:** these are reporting entities associated with hospitals, not necessarily patients' districts of residence. Dhaka City is separate from Dhaka excluding the city. Use 65 non-overlapping reporting units for the panel; reconstruct the full administrative Dhaka aggregate only when mapping requires it, without counting the city twice. Do not infer resident incidence from hospital-location counts. Reported occupancy may itself be computed from administrative balances; do not describe it as an independently measured bed census without confirming DGHS practice.

**Code audit:** `build_features.py` computes `hotspot_rank` over all available target history; its spatial predictor uses the target week's neighboring counts, and weather lags are computed after the case join. `train.py` selects/registers the winning model using test RMSE. `predict.py` extrapolates a contemporaneous regressor by shifting calendar fields and persisting weather; its feature-noise intervals are not calibrated prediction intervals. These are documented implementation concerns, not newly measured estimates of their effect. The old R²/F1 numbers cannot establish leakage-free 7–28-day skill. A temporal split alone does not solve these problems.

## 5. Multiple approaches and their requirements

| Route | Research question and prospective contribution | Needed evidence | Assessment |
|---|---|---|---|
| **A. Reported occupancy benchmark** | When does direct occupancy prediction outperform admission-derived occupancy across districts, horizons, and outbreak phases? | Strong baselines; audited targets; year-held-out probabilistic scores; transparent data/code | Best starting route; applied contribution with relatively manageable data needs |
| **B. Reporting-gap resilience** | Does a stock–flow model with explicit observation quality maintain calibration when local or regional reports disappear? | Known-gap flags plus controlled masking on observed targets; fair imputation/availability baselines; ablations | Best extension to A; methods contribution only if the extension and empirical result survive review |
| **C. Public/private service dynamics** | Does reported sector mix predict subsequent occupancy beyond admission totals and seasonality? | Sector coverage audit; denominators and reporting roster; within-district analysis; preferably capacity/referral validation | Exploratory secondary route now; potentially stronger health-services paper with a hospital partner |
| **D. Data resource** | Can a verified, reusable multi-field DGHS report panel lower the cost of hospital-burden research? | Source rights, correction policy, provenance, independent checks, public reusable release and documentation | Valid alternative without a vintage claim; acceptance depends on added reuse value and quality |
| **E. Aggregate mortality** | Do hospital burden and discharge dynamics improve district/division-week reported death forecasts? | Enough nonzero outcomes; delay/correction handling; pooled count models; external-year validation | Highest measurement/sparsity risk; use as a secondary outcome, not the initial flagship |

Choose **A + one bounded B extension** for the thesis. Keep C as a pre-specified ablation, D as a reusable artifact, and E as optional work after a mortality feasibility audit. Five speculative aims in one paper dilute the contribution.

An ambitious B model could combine a nonnegative latent inpatient state, forecast admissions and exits, and a noisy observation model whose uncertainty responds to report age and quality flags. Compare it with a standard state-space model and a direct quantile model given the **same** information. Stock–flow accounting, state-space models, and quantile calibration are established ideas; this combination only becomes a defensible contribution through demonstrated added value or a clearly specified methodological advance.

## 6. Experiment protocol

### 6.1 Targets, information, and data release

Primary target: reported current inpatient count `O[d,t+h]` at `h = 7,14,21,28` days. Secondary planning target: next-week mean census; peaks and bed-days require a coherent daily forecast path, not summing the four horizon endpoints. Weekly admissions are sums; weekly occupancy is an average or defined end-of-week stock, never a sum unless explicitly labelled bed-days.

Create a versioned tidy export before waiting for a production database loader. Include report date, entity type, facility contributors, source file/sheet/row, raw/normalized values, quality flags, annotation links, hash, and extraction version. Capture true acquisition/publication times for new reports. For historical workbooks with unknown publication times, state an assumed availability schedule and test plausible 1/3/7-day latency; call this pseudo-real-time, not observed real-time replay. Keep original and corrected views separate and archive future versions without claiming that historical vintages already exist.

For each issue date `t`, use only data available by that issue. Build explicit `h`-ahead labels; purge training origins whose labels extend beyond the fitting/calibration cutoff. Fit transformations, rankings, imputation, LOS kernels, and calibration within each fold. Reindex the daily calendar before generating lags. Keep masks and time-since-last-report features. No future values in interpolation, neighboring inputs, scaling, feature selection, or calibration. No test-period model selection or exclusion of difficult districts based on their test scores.

### 6.2 Splits and comparators

Use expanding-window origins in 2024 for development and pre-specified validation. Freeze design before scoring 2025 rolling forecasts; any earlier inspection makes that year development evidence rather than a pristine test. Reserve available 2026 data for a separate temporal holdout after freezing the protocol. Past 2026 dates are retrospective; only forecasts archived before their outcomes arrive, after protocol lock, are prospective. Two years and many correlated district rows are not many independent outbreak seasons. Obtain earlier comparable reports or extend to another season if possible; do not mix old division counts with district targets as though their measurement units matched.

Minimum comparators:

1. Last-observed occupancy persistence and a 7-day seasonal-naive forecast; previous-year seasonal naive where available. Use empirical forecast errors for baseline intervals.
2. A direct ETS/ARIMA or simple autoregressive occupancy model.
3. A pooled direct occupancy model with lagged occupancy/admissions and calendar features; quantile regression or quantile boosting for intervals.
4. Admission-derived occupancy using **daily hospital admissions**, existing patients, and a train-only survival/exit kernel. Forecast future daily admissions, retain the survival of patients already hospitalized at `t`, and propagate both admission and kernel uncertainty. Do not compare against an intentionally weak fixed-LOS strawman.
5. A stock–flow model: `O[t+1] = O[t] + A[t+1] - E[t+1] + correction[t+1]`, where exits include discharges/deaths and transfers depend on source definitions. Explicitly model observation error; the audit shows that hard equality on reported values is unsafe.

Cases × assumed LOS is only an illustrative steady-state proxy: incidence is not necessarily admission flow, and mean LOS alone cannot reconstruct changing occupancy. Estimate an aggregate exit kernel within training, or obtain de-identified LOS summaries from hospitals. Without patient-linked data, do not call the aggregate kernel an identified patient LOS distribution. If exits or kernels are unreliable, publish that limitation and retain direct occupancy models.

### 6.3 Ablations and interruption tests

Compare occupancy-only, +admissions, +exits, +sector features, +reporting-quality flags, and +lagged weather with the same training/tuning budget. Lagged observed weather comes first. Future-weather experiments require archived forecasts issued by `t`; realized future reanalysis is an explicitly labelled oracle, not an operational comparator. For a 28-day horizon, a shorter weather forecast cannot silently supply the remaining days; use a stated climatology/ensemble and test its uncertainty.

Compute reported private share over a trailing window as `sum(private)/sum(total)` only when the denominator is positive and the underlying sector cells are sufficiently complete. Otherwise mark it missing. Evaluate incremental out-of-year value and heterogeneity; sparse sector activity argues against treating this as a nationwide correction factor. Do not interpret prediction or SHAP values as a causal capacity effect.

Use the Rajshahi non-reporting note as a documented local event after checking which fields were omitted or carried forward. The July interval is a missing source block; its reason remains unverified here. Neither supplies truth for missing dates. Examine recovery only on later observed, audited outcomes. Separately mask complete historical windows for 1/3/7/14 days, in single entities, regional blocks, and high-burden periods, using fixed seeds and preserved hidden targets. Compare zero-fill, forward-fill, training-only imputation, and quality-aware/state-space handling. Synthetic masking establishes controlled robustness, not the actual effect of a historical outage. Do not score missing targets against their own imputations.

### 6.4 Scores, uncertainty, and decisions

Pre-specify WIS as the primary probabilistic score, with MAE, bias, and 50/80/95% interval coverage/width. Include counts of valid outcomes, equal-entity summaries and burden-weighted summaries, per-horizon scores, peak/rising-phase results, and Dhaka City separately. Avoid MAPE as a main score for zero-heavy districts. Handle undefined scaled errors explicitly. Compare loss differences on paired issue dates using time blocks long enough for serial dependence and overlapping horizons; cluster correlated entities appropriately and show sensitivity to block length. Do not bootstrap 47,125 rows as independent observations. Use one primary hypothesis; label exploratory comparisons and account for multiplicity.

Train/calibrate interval or quantile models on past data; evaluate calibration by horizon, burden, and missingness regime. Conformal methods do not automatically guarantee coverage for dependent, drifting epidemic time series. Report empirical coverage. Propagate uncertainty through derived occupancy, rather than comparing a probabilistic direct model only with a point proxy.

Decision evaluation: choose a planning threshold with a partner or use clearly labelled hypothetical scenarios. Report Brier scores/reliability and lead time for threshold exceedance, false alarms, and missed surge days. For a simple planning scenario, compare `cost = c_under*max(O-B,0) + c_over*max(B-O,0)` across pre-specified cost ratios, where `B` is planned slots. These are simulated costs against reported census, not measured financial savings. A capacity-breach claim needs **staffed available dengue beds**, other-patient occupancy, catchment/referral data, and a suitable facility-level target. A district total cannot tell one hospital exactly how many beds it will need.

## 7. Publication readiness and practical schedule

| Stage | Work and artifact | Gate |
|---|---|---|
| **Days 1–3** | Source/field audit, exception ledger, geographic mapping, raw/clean export, reproducible review matrix, draft protocol | Targets, gaps, and provenance are interpretable; resolve or flag discrepancies |
| **Days 4–10** | Feasibility backtest: persistence, direct autoregression/quantiles, admission-derived model; 7–28-day targets | There is useful signal or a substantive, reproducible finding about why proxies fail |
| **Weeks 2–4** | Frozen development/test design, strong baselines, stock–flow extension, uncertainty, paired comparisons and ablations | Improvement survives strong baselines, or the negative result answers a meaningful question |
| **Weeks 4–8** | 2026 holdout, interruption experiments, data/code package, partner review, figures | Generalization, measurement limits, and planning relevance are clear |
| **Weeks 8–12+** | Manuscript and thesis chapters; prospective forecast archive | Time estimates depend on source recovery and data review; prospective seasonal validation takes actual elapsed time |

Do **not** make a universal 10% improvement or high R² an acceptance guarantee. Determine meaningful forecast/decision tolerances before testing, preferably with users. A direct model that only beats cases × fixed LOS but loses to persistence is not persuasive evidence. If only 7-day predictions work, narrow the claim. If sector features add no value, drop them. If hidden occupancy is not recoverable during outages, demonstrate uncertainty/failure honestly rather than treating an imputed series as truth.

**Minimum thesis package:** a clear gap and literature comparison; documented data; a frozen protocol; reproducible baseline comparisons; uncertainty and ablations; a new-year or genuinely prospective evaluation; a bounded original finding and limitations. The current project supplies infrastructure and partial extraction, not this package yet. Thesis adequacy ultimately depends on the degree and supervisor's requirements.

**Submission paths:** a health-informatics/public-health conference can fit a narrower rigorously evaluated A/B study. Venue-specific novelty and review standards still apply. [PLOS Digital Health](https://journals.plos.org/digitalhealth/s/journal-information) is a plausible journal audience for validated digital decision support. A separate data-resource manuscript could target [Scientific Data](https://www.nature.com/sdata/submission-guidelines) if reuse value, technical validation, repository deposition, and source permissions are established. These are scope matches, not predictions of acceptance. A top general ML venue would require a stronger general method and evidence beyond one two-year disease panel. Journal prestige cannot be inferred from a promising title.

Suggested thesis chapters: measurement and literature; reproducible DGHS panel; direct versus admission-derived burden forecasting; reporting-gap robustness and decision evaluation; limitations and prospective follow-up. Use a data paper only if it stands as a distinct contribution, with cross-references and no duplicated scientific results.

**Proceed now:** audit/export and protocol first, occupancy feasibility next, independent-year validation and the bounded missingness extension after that. Finish the idempotent loader alongside the export if useful, but it is not a scientific prerequisite. Pause dashboard expansion and automatic model promotion until the evaluation is stable. A scraper and additional weather feeds serve the study only when their publication times and quality are documented.
