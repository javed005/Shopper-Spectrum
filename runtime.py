"""Check the files the app actually needs, including model/report consistency."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
from scipy.sparse import issparse

from shopper import FEATURES, sha256

FIGURES = (
    "01_country_transactions.png", "02_top_products.png", "03_monthly_sales.png",
    "04_monetary_distributions.png", "05_rfm_distributions.png",
    "06_cluster_selection.png", "07_segment_profiles.png", "08_rfm_clusters_3d.png",
    "09_product_similarity.png",
)
MODEL_FILES = ("segments.joblib", "recommender.joblib")
REPORT_FILES = (
    "project_summary.json", "segment_profiles.csv", "recommendation_metrics.json",
    "recommendation_subgroups.csv", "eda_findings.json", "eda_summary.md", "data_audit.json",
    *(f"figures/{name}" for name in FIGURES),
)


class ArtifactError(ValueError):
    """A missing, corrupt or mixed training artifact prevents a reliable app run."""


def artifact_paths(models_dir, output_dir):
    roots = {"models": Path(models_dir), "outputs": Path(output_dir)}
    return {**{f"models/{n}": roots["models"] / n for n in MODEL_FILES},
            **{f"outputs/{n}": roots["outputs"] / n for n in REPORT_FILES}}


def write_manifest(models_dir, output_dir):
    """Hashes detect missing/mixed files; this is not a cryptographic signature."""
    paths = artifact_paths(models_dir, output_dir)
    result = {"schema_version": 1, "files": {name: sha256(path) for name, path in paths.items()}}
    target = Path(output_dir) / "artifact_manifest.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def check_artifacts(models_dir, output_dir):
    paths = artifact_paths(models_dir, output_dir)
    manifest_path = Path(output_dir) / "artifact_manifest.json"
    missing = [name for name, path in paths.items() if not path.is_file()]
    if not manifest_path.is_file():
        missing.append("outputs/artifact_manifest.json")
    if missing:
        raise ArtifactError(
            "Missing project artifacts: " + ", ".join(missing) +
            ". Extract the complete project ZIP or run python train.py with the same configuration."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["files"]
        if manifest["schema_version"] != 1 or set(expected) != set(paths):
            raise ValueError("Unexpected manifest schema")
        mismatches = [name for name, path in paths.items() if sha256(path) != expected[name]]
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ArtifactError("Invalid artifact manifest. Rebuild with python train.py.") from exc
    if mismatches:
        raise ArtifactError("Artifacts do not match the saved run: " + ", ".join(mismatches) +
                            ". Restore the complete ZIP or retrain the models and outputs together.")
    return manifest


def load_artifacts(models_dir, output_dir):
    check_artifacts(models_dir, output_dir)
    try:
        segments = joblib.load(Path(models_dir) / "segments.joblib")
        rec = joblib.load(Path(models_dir) / "recommender.joblib")
        summary = json.loads((Path(output_dir) / "project_summary.json").read_text(encoding="utf-8"))
        if segments["features"] != FEATURES or segments["reference_date"] != summary["reference_date"]:
            raise ValueError("Segment schema or date differs from the report")
        if set(segments["training_max"]) != set(FEATURES):
            raise ValueError("Missing training range metadata")
        for key in ("business", "best"):
            model = segments["models"][key]
            if set(segments["labels"][key]) != set(range(model.n_clusters)):
                raise ValueError("Missing cluster labels")
        if not issparse(rec["matrix"]) or rec["matrix"].shape[0] != len(rec["products"]):
            raise ValueError("Recommendation matrix does not match its product list")
        if len(rec["products"]) != summary["catalogue_size"]:
            raise ValueError("Recommendation catalogue differs from the report")
    except Exception as exc:
        raise ArtifactError(
            "Trained files could not be loaded consistently. Install requirements.txt and rebuild "
            "with python train.py if needed. " + type(exc).__name__
        ) from exc
    return segments, rec, summary
