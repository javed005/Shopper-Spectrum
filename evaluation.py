"""Chronological item-to-item evaluation using a training-only popularity baseline."""
from pathlib import Path

import numpy as np
import pandas as pd

from shopper import build_recommender, recommend, popular_recommendations


def evaluate_recommender(products, output, holdout_days=60, seed=42):
    """Temporal next-purchase proxy for the item-to-item feature, with a popularity baseline."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if products.empty or holdout_days < 1:
        raise ValueError("Evaluation needs product history and a positive holdout length.")
    last = products.InvoiceDate.max()
    cutoff = last - pd.Timedelta(days=holdout_days)
    train = products.loc[products.InvoiceDate <= cutoff].copy()
    future = products.loc[products.InvoiceDate > cutoff].copy()
    if train.empty or future.empty:
        raise ValueError("Evaluation needs purchases before and after the time cutoff.")
    if not train.InvoiceDate.max() <= cutoff < future.InvoiceDate.min():
        raise ValueError("Invalid chronological split.")
    rec = build_recommender(train)  # all item vectors and popularities use past only
    catalogue = set(rec["products"])
    train_customers = set(train.CustomerID)
    future_customers = set(future.CustomerID)
    query = (train.sort_values(["InvoiceDate", "InvoiceNo", "Product"])
             .groupby("CustomerID", as_index=False).tail(1).set_index("CustomerID"))
    targets = future.groupby("CustomerID").Product.agg(lambda x: set(x))
    cache = {}; records = []; recommended = set(); eligible_customer_count = 0
    for customer in sorted(train_customers & future_customers):
        item = str(query.loc[customer, "Product"])
        relevant = (targets.loc[customer] & catalogue) - {item}
        if not relevant:
            continue
        eligible_customer_count += 1
        if item not in cache:
            cache[item] = (recommend(rec, item, 5).Product.tolist(), popular_recommendations(rec, item, 5))
        model, baseline = cache[item]
        assert item not in model and item not in baseline
        assert set(model).issubset(catalogue) and set(baseline).issubset(catalogue)
        recommended.update(model)
        model_hits = len(set(model) & relevant); baseline_hits = len(set(baseline) & relevant)
        records.append({"CustomerID": str(customer), "query_product": item, "n_eligible_future_items": len(relevant),
                        "model_hit": int(model_hits > 0), "baseline_hit": int(baseline_hits > 0),
                        "model_recall": model_hits / len(relevant), "baseline_recall": baseline_hits / len(relevant),
                        "country": str(query.loc[customer, "Country"])})
    result = pd.DataFrame(records)
    if result.empty:
        raise ValueError("No eligible recommendation evaluation cases; use a dataset with repeat customers.")
    result.to_csv(output / "recommendation_evaluation_cases.csv", index=False)
    rng = np.random.default_rng(seed)
    differences = (result.model_hit - result.baseline_hit).to_numpy()
    # Bootstrap customers, the independent unit used in this evaluation.
    bootstrap = np.array([rng.choice(differences, size=len(differences), replace=True).mean() for _ in range(1000)])
    sub = result.assign(group=np.where(result.country.eq("United Kingdom"), "United Kingdom", "Other countries"))
    sub.groupby("group").agg(customers=("model_hit", "size"), cosine_hit_at_5=("model_hit", "mean"),
                             popularity_hit_at_5=("baseline_hit", "mean")).to_csv(output / "recommendation_subgroups.csv")
    return {"cutoff": str(cutoff), "future_end": str(last), "train_rows": int(len(train)),
            "future_rows": int(len(future)), "train_products": len(catalogue),
            "future_customers": len(future_customers),
            "cold_start_customers_excluded": len(future_customers - train_customers),
            "returning_future_customers": len(train_customers & future_customers),
            "eligible_customers": eligible_customer_count,
            "returning_without_eligible_future_product": len(train_customers & future_customers) - eligible_customer_count,
            "cosine_hit_at_5": float(result.model_hit.mean()), "popularity_hit_at_5": float(result.baseline_hit.mean()),
            "cosine_recall_at_5": float(result.model_recall.mean()), "popularity_recall_at_5": float(result.baseline_recall.mean()),
            "hit_difference_bootstrap_95_ci": [float(v) for v in np.percentile(bootstrap, [2.5, 97.5])],
            "cosine_recommended_catalogue_fraction": len(recommended) / len(catalogue),
            "scope": "Last pre-cutoff product as query; any different in-catalogue future product as target. Repeats allowed.",
            "warning": "This proxy is not an online experiment and does not prove conversion or revenue lift."}

