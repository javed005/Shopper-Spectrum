"""Persist a numeric finding and a practical interpretation for every chart."""
import json
import math

import numpy as np
import pandas as pd

from shopper import FEATURES


def write_findings(df, rfm, products, comparison, rec, summary, output, seed=42):
    findings = []

    def add(figure, title, finding, implication, limitation):
        findings.append({"figure": figure, "title": title, "finding": finding,
                         "business_implication": implication, "limitation": limitation})

    countries = df.groupby("Country").InvoiceNo.nunique().sort_values(ascending=False)
    add("01_country_transactions.png", "Country concentration",
        f"{countries.index[0]} accounts for {countries.iloc[0]:,} distinct invoices out of "
        f"{df.InvoiceNo.nunique():,} cleaned invoices ({countries.iloc[0] / df.InvoiceNo.nunique():.1%}).",
        "Validate the dominant market first; review results in smaller countries separately.",
        "Counts exclude missing-ID and cancelled transactions and do not measure total market share.")
    units = products.groupby("Product").Quantity.sum().sort_values(ascending=False)
    add("02_top_products.png", "Top product by quantity",
        f"{units.index[0]} has {units.iloc[0]:,.0f} positive units, or "
        f"{units.iloc[0] / units.sum():.2%} of units in the cleaned merchandise catalogue.",
        "Review historical high-volume items with the merchandising owner before a stock pilot.",
        "This is quantity, not profit or current stock; large orders may affect rankings.")
    monthly = df.set_index("InvoiceDate").Revenue.resample("MS").sum()
    first, last = df.InvoiceDate.min().normalize(), df.InvoiceDate.max().normalize()
    complete = monthly.loc[(monthly.index >= first) & ((monthly.index + pd.offsets.MonthEnd(0)) <= last)]
    peak = complete.idxmax() if len(complete) else monthly.idxmax()
    add("03_monthly_sales.png", "Time coverage and purchase value",
        f"Among {len(complete)} calendar-covered months, {peak:%Y-%m} has the highest gross positive "
        f"value ({monthly.loc[peak]:,.2f} recorded units). The final observed date is {last:%Y-%m-%d}.",
        "Compare complete calendar months and annotate the incomplete final month before planning campaigns.",
        "Recorded spend excludes returns and is not net revenue; currency is unspecified.")
    invoices = df.groupby("InvoiceNo").Revenue.sum()
    top_n = max(1, math.ceil(len(rfm) * .01))
    concentration = rfm.Monetary.nlargest(top_n).sum() / rfm.Monetary.sum()
    add("04_monetary_distributions.png", "Spend concentration",
        f"Median invoice value is {invoices.median():,.2f}; median customer spend is {rfm.Monetary.median():,.2f}. "
        f"The top {top_n} customers (approximately 1%) account for {concentration:.1%} of gross positive spend.",
        "Review extreme values and customer concentration; retain valid wholesale purchases with documented reasoning.",
        "Log plots compress the tail; observational spend does not establish customer profitability.")
    medians = rfm[FEATURES].median()
    add("05_rfm_distributions.png", "RFM feature scale",
        f"Across {len(rfm):,} customers, median recency is {medians.Recency:.0f} days, frequency "
        f"{medians.Frequency:.0f} distinct invoices and monetary spend {medians.Monetary:,.2f}.",
        "Use log transformation and scaling before distance-based clustering so units and skew do not dominate.",
        "Recency is relative to the historical snapshot; smaller recency means a more recent purchase.")
    add("06_cluster_selection.png", "Separation versus business granularity",
        f"Best tested KMeans k={summary['best_k']} has sampled silhouette {summary['best_silhouette']:.4f}; "
        f"k=4 has {summary['business_silhouette']:.4f}. The difference is "
        f"{summary['best_silhouette'] - summary['business_silhouette']:.4f}.",
        "Expose both choices: the strongest sampled KMeans separation and the deliberately more detailed business view.",
        "Silhouette describes separation in this representation, not classification accuracy or business lift.")
    profiles = rfm.groupby("BusinessSegment").agg(customers=("CustomerID", "size"), spend=("Monetary", "sum"))
    valuable = profiles.spend.idxmax()
    add("07_segment_profiles.png", "Segment concentration",
        f"{valuable} contains {profiles.loc[valuable, 'customers']:,} customers "
        f"({profiles.loc[valuable, 'customers'] / len(rfm):.1%}) and "
        f"{profiles.loc[valuable, 'spend'] / rfm.Monetary.sum():.1%} of gross positive spend.",
        "The retention owner can propose a controlled benefits pilot and measure repeat purchases and margin after 30 days.",
        "Names interpret median profiles; an at-risk label is not an observed churn outcome.")
    add("08_rfm_clusters_3d.png", "Visual sample coverage",
        f"The scatter displays {min(2200, len(rfm)):,} of {len(rfm):,} customers, sampled with seed {seed}; "
        "all three axes use log(1 + RFM).",
        "Use the scatter to explain overlap and the full-data profile table to choose business actions.",
        "A sampled visualization is not a separate stability or generalization test.")
    order = np.argsort(-rec["popularity"])[:10]
    sim = (rec["matrix"][order] @ rec["matrix"][order].T).toarray()
    np.fill_diagonal(sim, -1)
    i, j = np.unravel_index(np.argmax(sim), sim.shape)
    add("09_product_similarity.png", "Observed product overlap",
        f"Among the {len(order)} displayed popular products, the largest off-diagonal similarity is "
        f"{sim[i, j]:.3f}, between {rec['products'][order[i]]} and {rec['products'][order[j]]}.",
        "Use related-item suggestions as a pilot hypothesis and compare against popularity on the same eligibility rules.",
        "Customer overlap is not a purchase probability, inventory check or causal cross-sell result.")
    result = {"source_sha256": summary["source_sha256"], "findings": findings}
    (output / "eda_findings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# EDA findings and business implications", "", "All figures use the supplied cleaned historical data."]
    for item in findings:
        lines += ["", f"## {item['title']}", f"![{item['title']}](figures/{item['figure']})", "",
                  item["finding"], "", "**Business implication:** " + item["business_implication"], "",
                  "**Limit:** " + item["limitation"]]
    (output / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
