"""Shared data preparation, customer segmentation and product recommendations.

The notebook, training script and app use these same functions so that the
logic demonstrated during analysis is the logic used by the application.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
            "UnitPrice", "CustomerID", "Country"]
FEATURES = ["Recency", "Frequency", "Monetary"]
# Known non-merchandise codes/descriptions in this file. These still count in
# customer spend, but are excluded from the product recommendation catalogue.
SERVICE_CODES = {"POST", "M", "D", "DOT", "C2", "BANK CHARGES", "CRUK", "S"}
SERVICE_NAMES = {"POSTAGE", "MANUAL", "DISCOUNT", "DOTCOM POSTAGE", "CARRIAGE",
                 "BANK CHARGES", "AMAZON FEE", "SAMPLES", "CRUK COMMISSION"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_data(path):
    """Apply documented rules sequentially; return the cleaned rows and audit."""
    path = Path(path)
    df = pd.read_csv(path, dtype={"InvoiceNo": "string", "StockCode": "string",
                                  "CustomerID": "string", "Description": "string"})
    missing_columns = sorted(set(REQUIRED) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    for column in ("InvoiceNo", "StockCode", "CustomerID", "Description"):
        df[column] = df[column].str.strip().replace("", pd.NA)
    # The CSV can contain both dates and timestamps. Interpret each ISO value.
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="mixed", errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    audit = {"source_name": path.name, "source_sha256": sha256(path),
             "initial_rows": int(len(df)),
             "initial_missing_by_column": {key: int(val) for key, val in df.isna().sum().items()},
             "initial_exact_duplicate_rows": int(df.duplicated().sum()), "steps": []}

    def keep(mask, description):
        nonlocal df
        before = len(df)
        df = df.loc[mask.fillna(False)].copy()
        audit["steps"].append({"rule": description, "removed": int(before - len(df)),
                               "remaining": int(len(df))})

    keep(df.CustomerID.notna(), "Remove missing CustomerID")
    keep(df.InvoiceNo.notna(), "Remove missing invoice number")
    keep(~df.InvoiceNo.str.upper().str.startswith("C", na=False), "Exclude cancelled invoices")
    keep(df.Quantity.gt(0) & np.isfinite(df.Quantity), "Keep positive finite quantities")
    keep(df.UnitPrice.gt(0) & np.isfinite(df.UnitPrice), "Keep positive finite unit prices")
    keep(df.InvoiceDate.notna(), "Keep valid invoice dates")
    with np.errstate(over="ignore", invalid="ignore"):
        # Promote before multiplying so a pair of large integers cannot wrap to a negative sale.
        transaction_value = df.Quantity.astype("float64") * df.UnitPrice.astype("float64")
    keep(np.isfinite(transaction_value) & transaction_value.gt(0), "Keep finite transaction values")
    before = len(df)
    df = df.drop_duplicates().copy()
    audit["steps"].append({"rule": "Remove exact duplicate rows", "removed": int(before-len(df)),
                           "remaining": int(len(df))})
    if df.empty:
        raise ValueError("No transactions remain after cleaning. Check the input file.")
    df["Revenue"] = transaction_value.loc[df.index]
    audit.update({"final_rows": int(len(df)), "customers": int(df.CustomerID.nunique()),
                  "invoices": int(df.InvoiceNo.nunique()), "countries": int(df.Country.nunique()),
                  "first_purchase": str(df.InvoiceDate.min()), "last_purchase": str(df.InvoiceDate.max()),
                  "total_gross_positive_spend": float(df.Revenue.sum()),
                  "missing_product_descriptions_in_cleaned_data": int(df.Description.isna().sum())})
    return df, audit


def make_rfm(df):
    """Use the date of the latest transaction as the snapshot, as in the brief."""
    if df.empty:
        raise ValueError("RFM needs at least one cleaned transaction.")
    reference = df.InvoiceDate.max().normalize()
    rfm = df.groupby("CustomerID").agg(LastPurchase=("InvoiceDate", "max"),
                                      Frequency=("InvoiceNo", "nunique"),
                                      Monetary=("Revenue", "sum"))
    rfm["Recency"] = (reference - rfm.LastPurchase.dt.normalize()).dt.days
    rfm = rfm.reset_index()[["CustomerID", "Recency", "Frequency", "Monetary", "LastPurchase"]]
    if not (np.isfinite(rfm[FEATURES].to_numpy()).all() and (rfm.Recency >= 0).all()
            and (rfm.Frequency >= 1).all() and (rfm.Monetary > 0).all()):
        raise ValueError("RFM contains invalid or non-finite customer totals.")
    return rfm, reference


def product_rows(df):
    """Create consistent description-based product identifiers for the recommender."""
    p = df.loc[df.Description.notna() & df.StockCode.notna()].copy()
    p["Product"] = p.Description.str.replace(r"\s+", " ", regex=True).str.strip().str.upper()
    codes = p.StockCode.str.upper()
    p = p.loc[~codes.isin(SERVICE_CODES) & ~p.Product.isin(SERVICE_NAMES) & p.Product.ne("")].copy()
    return p


def build_recommender(products):
    """Binary product-by-customer matrix; cosine is computed on demand, not densely."""
    from scipy.sparse import csr_matrix
    from sklearn.preprocessing import normalize

    pairs = products[["Product", "CustomerID"]].drop_duplicates()
    if pairs.empty:
        raise ValueError("No product-customer pairs remain for the recommender.")
    item_index = pd.Index(sorted(pairs.Product.astype(str).unique()), name="Product")
    customer_index = pd.Index(sorted(pairs.CustomerID.astype(str).unique()))
    row = item_index.get_indexer(pairs.Product.astype(str))
    col = customer_index.get_indexer(pairs.CustomerID.astype(str))
    matrix = csr_matrix((np.ones(len(pairs), dtype=np.float32), (row, col)),
                        shape=(len(item_index), len(customer_index)))
    popularity = np.asarray(matrix.sum(axis=1)).ravel().astype(int)
    return {"products": item_index.to_list(), "matrix": normalize(matrix, norm="l2", axis=1),
            "popularity": popularity, "n_customers": len(customer_index),
            "method": "binary_customer_product_cosine"}


def product_key(product):
    """Use the same case and whitespace rules for searching and ranking."""
    return re.sub(r"\s+", " ", str(product).strip()).upper()


def matching_products(products, search):
    """Put an exact name first, then preserve the catalogue order for partial matches."""
    key = product_key(search)
    if not key:
        return []
    matches = [name for name in products if key in name]
    if key in matches:
        matches.remove(key)
        matches.insert(0, key)
    return matches


def recommend(recommender, product, n=5):
    """Rank positive-similarity products; exclude the input and break ties by name."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("The number of recommendations must be a positive whole number.")
    names = recommender["products"]
    lookup = {name: i for i, name in enumerate(names)}
    key = product_key(product)
    if key not in lookup:
        return pd.DataFrame(columns=["Product", "Similarity"])
    i = lookup[key]
    matrix = recommender["matrix"]
    scores = (matrix @ matrix[i].T).toarray().ravel()
    scores[i] = 0
    eligible = np.flatnonzero(scores > 0)
    ranked = sorted(eligible, key=lambda j: (-scores[j], names[j]))[:n]
    return pd.DataFrame({"Product": [names[j] for j in ranked],
                         "Similarity": [float(scores[j]) for j in ranked]})


def popular_recommendations(recommender, product, n=5):
    names, counts = recommender["products"], recommender["popularity"]
    key = product_key(product)
    order = sorted(range(len(names)), key=lambda j: (-counts[j], names[j]))
    return [names[j] for j in order if names[j] != key][:n]


def predict_segment(bundle, recency, frequency, monetary, model_key="business"):
    try:
        values = np.array([[recency, frequency, monetary]], dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Recency, frequency and monetary spend must be numeric.") from exc
    r, f, m = values[0]
    if not np.isfinite(values).all() or r < 0 or f < 1 or m <= 0:
        raise ValueError("Recency must be non-negative, frequency at least 1 and monetary greater than 0.")
    if r != int(r):
        raise ValueError("Recency must be a whole number of calendar days.")
    if f != int(f):
        raise ValueError("Frequency must be a whole number of invoices.")
    if model_key not in bundle["models"]:
        raise ValueError(f"Unknown clustering model: {model_key}")
    x = bundle["scaler"].transform(np.log1p(values))
    cluster = int(bundle["models"][model_key].predict(x)[0])
    return cluster, bundle["labels"][model_key][cluster]
