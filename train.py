"""Train the complete Shopper Spectrum project: python train.py"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

# Keep calculations predictable and avoid oversubscribing small laptops.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from shopper import FEATURES, build_recommender, clean_data, make_rfm, product_rows, recommend
from config import get_settings
from evaluation import evaluate_recommender
from analysis import write_findings
from runtime import write_manifest

ROOT = Path(__file__).resolve().parent
SEED = 42
sns.set_theme(style="whitegrid", palette="deep")


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=145, bbox_inches="tight")
    plt.close()


def charts(df, rfm, products, clusters, models, rec, output):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    country = df.groupby("Country").InvoiceNo.nunique().sort_values(ascending=False).head(10)
    country.sort_values().plot.barh(figsize=(9, 5), color="#3178a0")
    plt.xlabel("Distinct invoices"); plt.ylabel(""); plt.title("Transaction volume by country (top 10)")
    savefig(figures / "01_country_transactions.png")

    top = products.groupby("Product").Quantity.sum().sort_values(ascending=False).head(10)
    top.sort_values().plot.barh(figsize=(10, 5), color="#21867a")
    plt.xlabel("Units sold in cleaned positive transactions"); plt.ylabel(""); plt.title("Top products by quantity")
    savefig(figures / "02_top_products.png")

    monthly = df.set_index("InvoiceDate").Revenue.resample("MS").sum()
    ax = monthly.plot(marker="o", figsize=(9, 4), color="#c56c36")
    ax.set(xlabel="Month", ylabel="Recorded currency units", title="Monthly gross positive transaction value")
    savefig(figures / "03_monthly_sales.png")

    inv = df.groupby("InvoiceNo").Revenue.sum()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(np.log1p(inv), bins=40, ax=axes[0], color="#347ba3")
    sns.histplot(np.log1p(rfm.Monetary), bins=40, ax=axes[1], color="#d4803c")
    axes[0].set(title="Invoice value", xlabel="log(1 + value)")
    axes[1].set(title="Customer spend", xlabel="log(1 + spend)")
    savefig(figures / "04_monetary_distributions.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, name in zip(axes, FEATURES):
        sns.histplot(np.log1p(rfm[name]), bins=35, ax=ax)
        ax.set(xlabel=f"log(1 + {name})", title=name)
    savefig(figures / "05_rfm_distributions.png")

    km = clusters.query("algorithm == 'KMeans'").sort_values("k")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(km.k, km.inertia, marker="o"); axes[0].set(xlabel="k", ylabel="Inertia", title="KMeans elbow")
    for alg, sub in clusters.groupby("algorithm"):
        axes[1].plot(sub.k, sub.silhouette, marker="o", label=alg)
    axes[1].set(xlabel="k", ylabel="Sampled silhouette", title="Clustering comparison")
    axes[1].legend()
    savefig(figures / "06_cluster_selection.png")

    profiles = rfm.groupby("BusinessSegment")[FEATURES].median()
    display = np.log1p(profiles)
    display = (display - display.mean()) / display.std(ddof=0).replace(0, 1)
    plt.figure(figsize=(8, 4))
    sns.heatmap(display, annot=profiles.round(1), fmt="g", cmap="vlag", center=0,
                cbar_kws={"label": "Standardized log-median"})
    plt.title("Business segment profile (numbers are medians)"); plt.ylabel("")
    savefig(figures / "07_segment_profiles.png")

    sample = rfm.sample(min(2200, len(rfm)), random_state=SEED)
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection="3d")
    for name, group in sample.groupby("BusinessSegment"):
        ax.scatter(np.log1p(group.Recency), np.log1p(group.Frequency), np.log1p(group.Monetary),
                   alpha=.58, s=9, label=name)
    ax.set(xlabel="log(1 + recency)", ylabel="log(1 + frequency)", zlabel="log(1 + monetary)",
           title="Customer segments (sample)")
    ax.legend(loc="upper left", fontsize=8)
    savefig(figures / "08_rfm_clusters_3d.png")

    order = np.argsort(-rec["popularity"])[:10]
    subset = rec["matrix"][order]
    sim = (subset @ subset.T).toarray()
    short = [rec["products"][i][:25] for i in order]
    plt.figure(figsize=(10, 8)); sns.heatmap(sim, xticklabels=short, yticklabels=short, cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("Cosine similarity of 10 popular products")
    savefig(figures / "09_product_similarity.png")


def assign_labels(rfm, cluster_ids, k):
    """Human interpretation of clusters, not ground-truth customer labels."""
    profiles = rfm.assign(Cluster=cluster_ids).groupby("Cluster")[FEATURES].median()
    if k == 2:
        high = int(profiles.Monetary.idxmax())
        return {int(i): ("Higher-value / active" if i == high else "Lower-value / less active") for i in profiles.index}
    if k == 4:
        high = int(profiles.Monetary.idxmax())
        remaining = profiles.drop(index=high)
        old = int(remaining.Recency.idxmax())
        remaining = remaining.drop(index=old)
        occasional = int(remaining.Frequency.idxmin())
        regular = int(remaining.drop(index=occasional).index[0])
        return {high: "High-value / frequent", old: "At-risk / lapsed",
                occasional: "Recent occasional", regular: "Regular"}
    ordered = profiles.sort_values("Monetary", ascending=False).index
    return {int(cluster): f"Segment {rank+1} (ranked by median spend)" for rank, cluster in enumerate(ordered)}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings = get_settings()
    parser.add_argument("--data", default=str(settings.data_path))
    parser.add_argument("--output", default=str(settings.output_dir))
    parser.add_argument("--models", default=str(settings.models_dir))
    parser.add_argument("--seed", type=int, default=settings.seed)
    parser.add_argument("--holdout-days", type=int, default=settings.holdout_days)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.holdout_days < 1:
        parser.error("Use a non-negative 32-bit seed and a positive holdout length.")
    global SEED
    SEED = args.seed
    output = Path(args.output).expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models).expanduser().resolve(); models_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print("1/6 Reading and auditing transactions...", flush=True)
    df, audit = clean_data(args.data)
    rfm, reference = make_rfm(df)
    if len(rfm) < 9:
        parser.error("At least 9 cleaned customers are needed for the documented k=2..8 comparison.")
    pd.DataFrame(audit["steps"]).to_csv(output / "cleaning_audit.csv", index=False)
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"   {len(df):,} clean rows; {len(rfm):,} customers. Snapshot: {reference.date()}", flush=True)

    print("2/6 Comparing clustering algorithms and cluster counts...", flush=True)
    scaler = StandardScaler().fit(np.log1p(rfm[FEATURES].to_numpy()))
    x = scaler.transform(np.log1p(rfm[FEATURES].to_numpy()))
    rows = []; fitted = {}
    for k in range(2, 9):
        with threadpool_limits(limits=1):
            model = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit(x)
        fitted[k] = model
        rows.append({"algorithm": "KMeans", "k": k, "inertia": float(model.inertia_),
                     "silhouette": float(silhouette_score(x, model.labels_, sample_size=min(1500, len(x)), random_state=SEED))})
    for k in range(2, 7):
        model = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(x)
        rows.append({"algorithm": "Ward hierarchical", "k": k, "inertia": None,
                     "silhouette": float(silhouette_score(x, model.labels_, sample_size=min(1500, len(x)), random_state=SEED))})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "cluster_comparison.csv", index=False)
    best_k = int(comparison.query("algorithm == 'KMeans'").sort_values("silhouette", ascending=False).iloc[0].k)
    best_labels = assign_labels(rfm, fitted[best_k].labels_, best_k)
    business_labels = assign_labels(rfm, fitted[4].labels_, 4)
    bundle = {"scaler": scaler, "models": {"best": fitted[best_k], "business": fitted[4]},
              "labels": {"best": best_labels, "business": business_labels},
              "features": FEATURES, "reference_date": str(reference.date()), "best_k": best_k,
              "training_max": {name: float(rfm[name].max()) for name in FEATURES}}
    joblib.dump(bundle, models_dir / "segments.joblib", compress=3)
    rfm["BusinessCluster"] = fitted[4].labels_
    rfm["BusinessSegment"] = rfm.BusinessCluster.map(business_labels)
    rfm["BestCluster"] = fitted[best_k].labels_
    rfm["BestSegment"] = rfm.BestCluster.map(best_labels)
    rfm.to_csv(output / "customer_rfm_segments.csv", index=False)
    profiles = rfm.groupby("BusinessSegment").agg(customers=("CustomerID", "size"),
                 recency_mean=("Recency", "mean"), recency_median=("Recency", "median"),
                 frequency_mean=("Frequency", "mean"), frequency_median=("Frequency", "median"),
                 monetary_mean=("Monetary", "mean"), monetary_median=("Monetary", "median"),
                 gross_spend=("Monetary", "sum"))
    profiles.to_csv(output / "segment_profiles.csv")
    print(f"   Best sampled KMeans silhouette is k={best_k}; also saved the business-friendly k=4 model.", flush=True)

    print(f"3/6 Evaluating recommendations using a {args.holdout_days}-day time holdout...", flush=True)
    products = product_rows(df)
    metrics = evaluate_recommender(products, output, args.holdout_days, SEED)
    (output / "recommendation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"   {metrics['eligible_customers']:,} eligible customers; cosine Hit@5 {metrics['cosine_hit_at_5']:.2%}; popularity {metrics['popularity_hit_at_5']:.2%}", flush=True)

    print("4/6 Fitting the final product recommender on the complete cleaned history...", flush=True)
    rec = build_recommender(products)
    joblib.dump(rec, models_dir / "recommender.joblib", compress=3)
    example = "WHITE HANGING HEART T-LIGHT HOLDER"
    if example not in rec["products"]:
        example = rec["products"][int(np.argmax(rec["popularity"]))]
    recommend(rec, example).to_csv(output / "example_recommendations.csv", index=False)

    print("5/6 Creating figures and summary tables...", flush=True)
    charts(df, rfm, products, comparison, bundle, rec, output)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__, "seaborn": sns.__version__, "joblib": joblib.__version__,
                "seed": SEED, "streamlit": importlib.metadata.version("streamlit"), "source_sha256": audit["source_sha256"]}
    (output / "environment_versions.json").write_text(json.dumps(versions, indent=2))
    summary = {"source_sha256": audit["source_sha256"], "holdout_days": args.holdout_days, "clean_rows": len(df), "customers": len(rfm), "invoices": audit["invoices"],
               "reference_date": str(reference.date()), "catalogue_size": len(rec["products"]),
               "best_k": best_k, "best_silhouette": float(comparison.query("algorithm == 'KMeans' and k == @best_k").silhouette.iloc[0]),
               "business_k": 4, "business_silhouette": float(comparison.query("algorithm == 'KMeans' and k == 4").silhouette.iloc[0]),
               "gross_positive_spend": float(df.Revenue.sum()), "example_query": example,
               "duration_seconds": round(time.perf_counter()-started, 2)}
    (output / "project_summary.json").write_text(json.dumps(summary, indent=2))
    write_findings(df, rfm, products, comparison, rec, summary, output, SEED)
    def recorded_path(path):
        resolved = Path(path).resolve()
        if resolved.is_relative_to(ROOT):
            return resolved.relative_to(ROOT).as_posix()
        return f"<external>/{resolved.name}"

    run_config = {"seed": SEED, "holdout_days": args.holdout_days,
                  "data_file": recorded_path(args.data), "models_dir": recorded_path(models_dir),
                  "output_dir": recorded_path(output), "source_sha256": audit["source_sha256"]}
    (output / "run_config.json").write_text(json.dumps(run_config, indent=2))
    write_manifest(models_dir, output)
    print("6/6 Finished. Models, interpreted findings and integrity manifest are saved.", flush=True)


if __name__ == "__main__":
    main()
