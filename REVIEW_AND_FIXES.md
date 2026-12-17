# Google Colab update · 17 December 2026

| Reproduced issue or setup concern | Change | Where to check |
| --- | --- | --- |
| Running a test cell did not open an interactive dashboard in Colab | Section 12 starts Streamlit, waits for the server and displays a session link. It can run after section 1. | `notebook_tools.py` and section 12 |
| Code from a previous extraction could silently win over a new ZIP | Each new upload goes into its own directory. Setup reuses just the selected project until the user chooses another upload. | Section 1 and the saved notebook execution report |
| Installing pinned scientific packages into the running kernel could break imports | The server, model scripts and tests now share a dedicated interpreter outside the exported project. | `project_python` in `notebook_tools.py` |
| Missing subgroup CSV passed the startup check and crashed the Evidence page | Added the report to the manifest and tested missing and changed files. | `runtime.py` and `tests/test_portability.py` |
| An exact search for FIRST AID TIN could select EMERGENCY FIRST AID TIN | Normalize spaces and case, place exact matches first and bind downloads to the search and model version. | Product recommendations page and its tests |
| Large integer products could wrap to negative values | Convert both inputs before multiplication and test a large invoice. Calendar recency requires whole days. | `clean_data`, `predict_segment` and regression tests |
| A new archive could include local archives, secrets or virtual environments | Export filters these files. Colab saves a new run ZIP and preserves the upload. | `package_project.py` and section 13 |
| A chart showed only Hit@5 despite a different conclusion on recall | The Evidence page shows both figures alongside the subgroup data. | Evidence and limitations |

The default customer assignments and recommendation metrics match the original supplied run. Live Colab browser access still depends on the user's session. Test evidence is in `outputs/verification/`.

## Earlier review

This review applies the lessons from the AI Travel Planner feedback to the actual Shopper Spectrum files.
The original Shopper package already included a standalone Streamlit app, both requested flows, shared
inference code, a model card, a temporal popularity baseline and six tests. Those features were retained.

| Finding in the original package | Correction | Verification |
| --- | --- | --- |
| No prominent reviewer entry document; the app was described mainly alongside the notebook | Added START_HERE.md, a preflight check and `python launch.py` | Launcher is tested from a different working directory |
| Paths were hardcoded separately in the app, notebook and training script | Added config.py and .env.example; environment overrides and root-relative paths | Tests cover defaults, relative paths, precedence and invalid settings |
| Only three files were checked at app startup, while other pages used additional unguarded files | Check all required reports/figures and a relative artifact hash manifest; load schemas consistently | Missing/changed artifacts fail with recovery instructions instead of a page traceback |
| Figures were shown without a persistent numeric interpretation for every chart | Added nine generated findings, outputs/eda_summary.md and an Analysis and findings app page | Rebuilt from the supplied CSV; all pages exercised by AppTest |
| A product of two finite numbers could overflow before RFM | Reject non-finite transaction values and customer totals | Independent overflow example and all-invalid-data checks |
| Recommendation count and unknown model keys lacked explicit validation | Positive-integer top-n check and clear invalid-input errors | Tie ordering, input exclusion, invalid n and model-key tests |
| Recommendation split logic had no independent small-data leakage test | Extracted evaluation.py; added training-only and cold-start eligibility examples | Tests inspect the actual training records used to construct item vectors |
| A new download could rerun the app and lose a displayed result | Added request-keyed session results and JSON/CSV downloads | Tests cover result persistence and hiding stale predictions when inputs change |
| The PDF inside the ZIP differed from the separate guide | Rebuilt one guide and included the same bytes in the ZIP | Package consistency check during release |
| Notebook and package could drift after edits | Update the notebook to use current source modules, paths, findings and verification; include it in the ZIP | Fresh notebook execution and fresh-extraction checks are recorded in outputs/verification |

## Evidence and interpretation

The revised default run retains 392,692 cleaned rows, 4,338 customers and 3,853 products.
Best tested KMeans k=2 has sampled silhouette about 0.4284; the deliberate four-group view is about 0.3330.
Cosine Hit@5 is about 31.23% and the popularity baseline about 32.25% on 1,777 eligible customers.
The Hit@5 interval includes zero. The review does not relabel that result as an improvement or invent revenue gains.

Inspect `outputs/verification/verification_status.json`, `tests_run.txt`, the notebook and
`REQUIREMENTS_EVIDENCE.md` for actual execution evidence. A test count is not a grade or a replacement
for showing the requested workflows. Public hosting and the user's own Mac browser session require
separate confirmation.
