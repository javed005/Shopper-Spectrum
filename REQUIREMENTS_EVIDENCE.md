# Brief and feedback evidence map

| Requirement or earlier feedback | Evidence | Limitation |
| --- | --- | --- |
| Dataset structure and quality | Notebook; `outputs/data_audit.json`, `cleaning_audit.csv` | ID-missing transactions excluded; legitimate duplicate entries cannot be verified |
| Required preprocessing | `shopper.py` `clean_data` and cleaning table | Returns removed; gross spend is not net revenue |
| Country, product and time EDA | `outputs/figures/01`–`03`, `eda_summary.md`, app Analysis and findings | Numeric findings, implications and limits; historical and UK-heavy |
| Transaction/customer monetary and RFM distributions | `outputs/figures/04` and `05` | Log scale is displayed for readability |
| RFM, standardization, elbow, silhouette, profiles and scatter | `make_rfm`, `train.py`, cluster comparison; figures `06`–`08` | Clusters describe the dataset and are not externally validated |
| Save best model for app | `models/segments.joblib`; app option `Best silhouette model` | Best refers to sampled KMeans silhouette within tested settings |
| Actionable four-group view | Four-cluster option and profile table | Deliberately trades some silhouette for more groups |
| Item-based cosine recommendations and heatmap | `shopper.py`, `models/recommender.joblib`, figure `09`, app | Item-to-item, not personalized; no inventory data |
| Recommendation input and segmentation input | `app.py`; tests exercise actual controls | Section 12 opens a session-scoped app. The project has no permanent public URL. |
| Model evaluation and honest baseline | `outputs/recommendation_metrics.json`, cases and subgroup tables | Chronological offline proxy; no causal sales measurement |
| Repeatable environment and paths | `config.py`, `.env.example`, `launch.py --check`, pinned requirements, data hash | See saved verification for exact checked environment |
| Operational limits and business actions | `MODEL_CARD.md`; guide PDF | Proposed monitoring and pilots are not deployed |

## Pilot actions to discuss

These are proposals, not measured outcomes. Use consented audiences and a randomized control group before acting.

| Segment | Evidence | Proposed action and owner | Metric and review |
| --- | --- | --- | --- |
| High-value / frequent | High median frequency and spend in profile table | Retention lead tests early access or service benefits | Repeat purchase and margin; review after 30 days |
| At-risk / lapsed | Older median last-purchase date, low frequency | CRM lead tests a modest re-engagement message | Return rate and unsubscribe rate; review after 30 days |
| Recent occasional | Recent purchase but low median frequency | CRM lead tests useful complementary product suggestions | Second-purchase rate and opt-out rate; review after 30 days |
| Regular | Intermediate activity and spend | Merchandising lead tests relevant bundles | Repeat purchase and gross margin; review after 30 days |

The data do not establish why any customer stopped buying. Do not use segment names as verified churn labels, and do not promise sales improvements without an experiment.

## Submission acceptance evidence

- Run sections 1 and 12 to use `app.py` in Colab. An independent launcher is also available. See START_HERE.md.
- Both flows use `shopper.py`, the same functions exercised by the notebook and tests.
- Generated numeric interpretation for every figure: `outputs/eda_summary.md`; app Analysis and findings.
- Configured paths, missing/mixed artifact recovery and a manifest are checked before page rendering.
- Actual test outcome: `outputs/verification/verification_status.json` and `tests_run.txt`.
- Fresh-extraction and notebook execution: see `outputs/verification/release_checks.json`.
- The Colab link expires with the runtime. No API key is required. See the verification report for the simulated browser steps.
