"""Interactive Shopper Spectrum application. Run: python -m streamlit run app.py"""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from shopper import matching_products, predict_segment, product_key, recommend
from config import get_settings
from runtime import ArtifactError, check_artifacts, load_artifacts

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Shopper Spectrum", page_icon="🛍️", layout="wide")
st.markdown("""<style>
    .block-container {max-width: 1200px; padding-top: 2rem;}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 1rem;}
</style>""", unsafe_allow_html=True)

st.title("🛍️ Shopper Spectrum")
st.caption("Customer segments and products that shoppers tend to buy in common")

try:
    settings = get_settings(ROOT)
    # Check every dependency before any page is rendered, including saved hashes.
    manifest = check_artifacts(settings.models_dir, settings.output_dir)
    run_key = tuple(sorted(manifest["files"].items()))
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.caption("Configuration uses .env or SHOPPER_* environment variables. See START_HERE.md.")
    st.stop()


@st.cache_resource
def cached_artifacts(models_dir, output_dir, run_key):
    return load_artifacts(models_dir, output_dir)


try:
    segments, product_model, summary = cached_artifacts(
        str(settings.models_dir), str(settings.output_dir),
        run_key,
    )
except (ArtifactError, OSError) as exc:
    st.error(str(exc))
    st.stop()

OUTPUTS = settings.output_dir
page = st.sidebar.radio("Explore", ["Overview", "Customer segmentation", "Product recommendations", "Analysis and findings", "Evidence and limitations"])
st.sidebar.caption(f"Historical data snapshot: {summary['reference_date']}")
st.sidebar.caption("Values are based on the supplied dataset, not live store data.")

if page == "Overview":
    st.header("What the data shows")
    a, b, c = st.columns(3)
    a.metric("Clean transaction rows", f"{summary['clean_rows']:,}")
    b.metric("Customers", f"{summary['customers']:,}")
    c.metric("Products in catalogue", f"{summary['catalogue_size']:,}")
    st.info("Use the sidebar to explore customer segments or request similar products.")
    image = OUTPUTS / "figures" / "03_monthly_sales.png"
    if image.exists():
        st.image(str(image), caption="Gross positive transaction value across the available historical period.")
    st.write("These totals exclude cancellations, nonpositive quantities or prices, missing customer IDs and exact duplicate rows.")
    st.caption("The Analysis and findings page connects every chart to a numeric finding and business implication.")

elif page == "Customer segmentation":
    st.header("Predict a customer segment")
    st.write("Enter the customer's purchase history measured up to the same snapshot date.")
    option = st.radio("Cluster model", ["Four business segments", "Best silhouette model"], horizontal=True)
    model_key = "business" if option == "Four business segments" else "best"
    cols = st.columns(3)
    recency = cols[0].number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = cols[1].number_input("Frequency (distinct invoices)", min_value=1, value=4, step=1)
    monetary = cols[2].number_input("Monetary (total spend)", min_value=0.0, value=1300.0, step=10.0, format="%.2f")
    request_key = (run_key, model_key, recency, frequency, monetary)
    if st.button("Predict cluster", type="primary", key="predict_cluster"):
        try:
            cluster, label = predict_segment(segments, recency, frequency, monetary, model_key)
            st.session_state["segment_prediction"] = {
                "request_key": request_key, "cluster": cluster, "label": label,
                "reference_date": summary["reference_date"],
            }
        except ValueError as exc:
            st.session_state.pop("segment_prediction", None)
            st.error(str(exc))
    prediction = st.session_state.get("segment_prediction")
    if prediction and prediction["request_key"] == request_key:
        st.success(f"Predicted segment: **{prediction['label']}** (cluster {prediction['cluster']})")
        st.caption("This label summarizes a cluster; it is not a verified outcome or a diagnosis of churn.")
        maxima = segments["training_max"]
        if recency > maxima["Recency"] or frequency > maxima["Frequency"] or monetary > maxima["Monetary"]:
            st.warning("At least one value exceeds the observed training range; interpret this prediction cautiously.")
        exported = {"model": model_key, "recency": recency, "frequency": frequency,
                    "monetary": monetary, "cluster": prediction["cluster"],
                    "label": prediction["label"], "reference_date": prediction["reference_date"]}
        st.download_button("Download segment prediction", json.dumps(exported, indent=2),
                           "segment_prediction.json", "application/json", key="download_segment")
    st.markdown("**How to interpret recency:** 10 days means a more recent purchase than 100 days.")
    st.caption("The data does not identify its currency; monetary values are in the dataset's recorded units.")
    if model_key == "business":
        profiles = pd.read_csv(OUTPUTS / "segment_profiles.csv")
        st.subheader("Four-segment profile")
        st.dataframe(profiles.round(2), hide_index=True, width="stretch")
    else:
        st.caption(f"The highest sampled silhouette among KMeans models uses {segments['best_k']} clusters. This may give fewer groups than the business view.")

elif page == "Product recommendations":
    st.header("Find related products")
    st.write("Enter part of a product name and choose the matching catalogue item.")
    search = st.text_input("Product name", value="WHITE HANGING HEART T-LIGHT HOLDER")
    matches = matching_products(product_model["products"], search)
    if not search.strip():
        st.info("Enter a product name to search the catalogue.")
    elif not matches:
        st.warning("No catalogue item matches that text. Try a shorter name, such as HEART or BAG.")
    else:
        chosen = st.selectbox("Select a matching product", matches[:100])
        if len(matches) > 100:
            st.caption("Showing the first 100 matches. Refine your search to see more.")
        request_key = (run_key, product_key(search), chosen)
        if st.button("Get recommendations", type="primary", key="get_recommendations"):
            st.session_state["recommendations"] = {
                "request_key": request_key, "query": chosen,
                "result": recommend(product_model, chosen, n=5),
            }
        saved = st.session_state.get("recommendations")
        if saved and saved.get("request_key") == request_key:
            result = saved["result"]
            if result.empty:
                st.info("This product has no positive-similarity neighbours in the current catalogue.")
            else:
                st.subheader("Products purchased by similar customers")
                for row in result.itertuples(index=False):
                    st.markdown(f"- **{row.Product}** · similarity {row.Similarity:.3f}")
                if len(result) < 5:
                    st.caption("Fewer than five products have a positive similarity to this item.")
                st.caption("Cosine similarity measures overlap in customers, not a guarantee that an item is in stock or personally relevant.")
                export = result.copy()
                export.insert(0, "QueryProduct", chosen)
                st.download_button("Download recommendations", export.to_csv(index=False),
                                   "recommendations.csv", "text/csv", key="download_recommendations")

elif page == "Analysis and findings":
    st.header("Analysis and numeric findings")
    analysis = json.loads((OUTPUTS / "eda_findings.json").read_text(encoding="utf-8"))
    st.caption("Every finding refers to the included cleaned historical data. Business actions are proposals.")
    for finding in analysis["findings"]:
        with st.expander(finding["title"], expanded=True):
            st.image(str(OUTPUTS / "figures" / finding["figure"]))
            st.write(finding["finding"])
            st.markdown("**Business implication:** " + finding["business_implication"])
            st.caption("Limit: " + finding["limitation"])
    st.download_button("Download written findings", (OUTPUTS / "eda_summary.md").read_text(encoding="utf-8"),
                       "eda_summary.md", "text/markdown")

else:
    st.header("Evidence and limitations")
    m = json.loads((OUTPUTS / "recommendation_metrics.json").read_text())
    st.write(f"The product model was evaluated on a later {summary.get('holdout_days', 60)}-day period, then refitted on all available data for this app.")
    a, b, c = st.columns(3)
    a.metric("Eligible customers", f"{m['eligible_customers']:,}")
    b.metric("Cosine Hit@5", f"{m['cosine_hit_at_5']:.1%}")
    c.metric("Popularity baseline Hit@5", f"{m['popularity_hit_at_5']:.1%}")
    st.write("Hit@5 counts customers with at least one match. Mean Recall@5 measures the share of each customer's eligible later purchases recovered, averaged across customers.")
    st.dataframe(pd.DataFrame({
        "Method": ["Item cosine", "Popularity"],
        "Hit@5": [f"{m['cosine_hit_at_5']:.2%}", f"{m['popularity_hit_at_5']:.2%}"],
        "Mean Recall@5": [f"{m['cosine_recall_at_5']:.2%}", f"{m['popularity_recall_at_5']:.2%}"],
    }), hide_index=True)
    st.caption("The evaluation uses historical purchases. A sales impact would require a controlled experiment.")
    st.write("New customers, items absent from the training catalogue, returns and transactions without a customer ID are outside this evaluation. The data is historical and its currency is unspecified.")
    lo, hi = m["hit_difference_bootstrap_95_ci"]
    st.write(f"Paired Hit@5 difference, cosine minus popularity: 95% customer-bootstrap interval "
             f"[{lo * 100:.2f}, {hi * 100:.2f}] percentage points.")
    st.caption("An interval containing zero does not establish a clear Hit@5 advantage.")
    st.dataframe(pd.read_csv(OUTPUTS / "recommendation_subgroups.csv"), hide_index=True)
    st.image(str(OUTPUTS / "figures" / "06_cluster_selection.png"))
    st.caption("Artifact file hashes are checked at startup. Model quality and business benefit need separate evaluation.")
