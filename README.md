[README.md](https://github.com/user-attachments/files/36481927/README.md)

# Shopper Spectrum
## Customer segmentation and product recommendations

### Start in Google Colab

Open **START_HERE.md** for the complete walkthrough. Upload `Shopper_Spectrum_Complete_Notebook.ipynb` at [Google Colab](https://colab.research.google.com/). A CPU runtime is sufficient. In **section 1**, upload the matching `Shopper_Spectrum_Complete_Project.zip` as a single file.

- **Quick app demo** — run sections **1 and 12**. Click **Open Shopper Spectrum** to use the trained models.
- **Full analysis** — choose **Runtime → Run all**. Cleaning, clustering, evaluation and tests run before the app opens. The notebook and the training script cross-check the input hash, clean rows and customer count.
- **Save your work** — select `EXPORT_PROJECT` in section 13 to download `Shopper_Spectrum_Run.zip`. Save the open notebook separately from Colab's File menu. Stop the server using the last cell when finished.

Colab uses its existing pandas and NumPy for data inspection and an isolated Python environment for model training, prediction, testing and Streamlit. Setup needs internet access for the package installation. The session link uses Colab's own port proxy. It expires when the runtime stops. The app does not require an API key.

### Optional independent Streamlit app

The application also runs outside a notebook. Use Python 3.12 in the extracted project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python launch.py --check
python launch.py
```

Open the printed local URL. Stop the server with Control+C. These shell commands are optional for Colab users.

## Configuration and file checks

The default configuration works without a .env file. The following settings are optional for local runs. To customize, copy `.env.example` to `.env`.
The app, training script and notebook read config.py. Settings are `SHOPPER_DATA_PATH`,
`SHOPPER_MODELS_DIR`, `SHOPPER_OUTPUT_DIR`, `SHOPPER_SEED`, `SHOPPER_HOLDOUT_DAYS`,
`SHOPPER_HOST` and `SHOPPER_PORT`. Environment variables override .env values. Relative paths
are rooted in this project folder. Use the same model/output settings for training and inference.
The models use the bundled historical data. Colab needs a network connection for setup and app access. No API credentials are required.

All files needed by the app are checked before rendering, including model/report hashes and matching
feature, date and catalogue metadata. A mismatch produces a recovery message. Extract the complete
ZIP or run `python train.py` to regenerate models and reports together. Hashes check consistency;
they are not a signature or a claim about model quality.

## What the figures and models mean

The data originally has 541,909 rows. Cleaning retains 392,692 rows and 4,338 customers, with the snapshot dated 2023-12-09. Recency is measured in days **since** the latest purchase: smaller means more recent. Frequency is the number of distinct invoices; monetary is gross positive spend in the dataset's unspecified currency units. `outputs/data_audit.json` records each cleaning step, the source hash, and the exact training date.

RFM features are log-transformed and standardized. KMeans with `k=2` achieves the highest sampled silhouette among the tested KMeans models; the app exposes it under **Best silhouette model**. KMeans `k=4` is also saved as **Four business segments**, a deliberate trade-off: it is easier to use for targeted groups but has a lower silhouette score. Cluster names are interpretations based on medians, not ground-truth labels or churn predictions. `outputs/cluster_comparison.csv` includes a Ward hierarchical reference as well as KMeans.

The recommender uses cosine similarity between binary product-customer purchase vectors. It returns up to five items with positive similarity and excludes the input item. For the offline 60-day holdout, cosine Hit@5 is approximately 31.23% and the training-only popularity baseline is 32.25% on 1,777 eligible returning customers. Cosine mean Recall@5 is approximately 2.91% versus 1.48% for popularity; these different metrics answer different questions. The paired 95% customer-bootstrap interval for the Hit@5 difference includes zero. This is an offline proxy, not proof of better conversion or revenue. The evaluation uses an earlier training snapshot; the app model is then refit on the entire dataset. Read `MODEL_CARD.md` for eligibility, limitations and intended use.

Every one of the nine figures now has a numeric finding, practical implication and limitation in
`outputs/eda_summary.md` and on the app's **Analysis and findings** page. Customer predictions can
be downloaded as JSON and product recommendations as CSV. Displayed results are tied to their inputs.

## File map

| Item | Purpose |
| --- | --- |
| `Shopper_Spectrum_Complete_Notebook.ipynb` | Executed notebook with code, explanations and figures |
| `shopper.py` | Shared cleaning, RFM, similarity and prediction functions |
| `train.py` | Trains models, evaluates recommendations, exports evidence and figures |
| `START_HERE.md` | Colab steps, two app examples, saving and troubleshooting |
| `notebook_tools.py` | Isolated project interpreter, Colab proxy link, server readiness and shutdown |
| `predict.py` | Loads the saved models under the same environment used for training |
| `app.py` | Standalone Streamlit interface using the shared functions and saved models |
| `launch.py` | Preflight and one-command app launcher |
| `config.py`, `.env.example` | Shared optional environment configuration |
| `runtime.py` | Model/report existence, integrity and schema checks |
| `evaluation.py` | Training-only temporal holdout and baseline comparison |
| `analysis.py` | Numeric finding, implication and limitation for every figure |
| `verify_project.py` | Actual verification and saved logs |
| `package_project.py` | Exports all project assets and saved outputs |
| `REVIEW_AND_FIXES.md` | Identified gaps, corrections and evidence |
| `Project_Brief.docx` | Original project requirements supplied for this task |
| `data/online_retail.csv` | User-supplied dataset |
| `models/` | Fitted clustering and recommendation artifacts |
| `outputs/` | Quality audit, RFM, metrics, model comparison, examples, figures and package versions |
| `MODEL_CARD.md` | Assumptions, validation, limitations and proposed monitoring |
| `REQUIREMENTS_EVIDENCE.md` | Brief and earlier-feedback mapping |
| `tests/` | Meaningful cleaning, RFM, recommendation and application checks |

## Verification and release

Run `python verify_project.py` from the project folder. It loads and checks the saved artifacts and
source hash, then runs the real unit and Streamlit widget tests. Results are written to
`outputs/verification/verification_status.json` and `tests_run.txt`. The checks include both model
options, recommendation results, downloads/reruns, blank/unknown items, invalid spend, out-of-range
inputs, all app pages, missing/mixed artifacts, configuration and temporal leakage/eligibility.

Run `python train.py` to rebuild the full pipeline from the supplied CSV. Defaults are read from .env;
explicit `--data`, `--output`, `--models`, `--seed` and `--holdout-days` options override training defaults.
The core requirements are pinned; a full dependency lock from the isolated verification environment is
included as `requirements-lock.txt`. For local Jupyter execution install `requirements-notebook.txt` and open the notebook in the extracted project folder.
Use saved Python model files only from a trusted source.

To download/package the project again, run `python package_project.py`. It includes the source,
notebook on disk, data, models, written findings, figures, tests, docs and saved evidence. It excludes
virtual environments, caches and the local .env file while keeping .env.example. In Colab, download
the current executed notebook through File > Download > Download .ipynb as well; the browser's open
notebook is not automatically the file stored on the runtime disk.

The saved verification reports distinguish actual Streamlit controls, a local server check, notebook execution and the simulated Colab browser calls. The hosted Google Colab session and public deployment have not been verified. The app link is valid only while your current runtime is connected. For a submission, include the matching project files and show both features in your recording.
