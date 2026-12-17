# Model card and responsible interpretation

## Purpose

This academic prototype summarizes historical transactions as RFM customer groups and finds products purchased by overlapping customers. It is not a live inventory service, an individual churn forecast, a personalized recommender, or evidence of an actual sales increase.

## Data and cleaning

Source: user-supplied `data/online_retail.csv`; original publisher and currency are not verified here. SHA-256 and sequential removal counts are in `outputs/data_audit.json`. The supplied dates cover 2022-12-01 to 2023-12-09. Customer-ID missingness means the analysis does not represent all store transactions. Cancelled invoices, nonpositive quantities/prices and exact duplicate lines are excluded; exact duplicates might include legitimate repeated entries. Unusually large *valid* purchases are retained rather than arbitrarily deleted. The spend is gross positive spend, not net revenue or profit. Shipping and other service lines remain part of monetary totals, but a documented list of service codes and descriptions is excluded from the product catalogue. Currency is unspecified in the supplied file.

## Features and models

As of the latest date in the supplied data, recency is calendar days since the last purchase, frequency counts unique invoices, and monetary is the sum of quantity times unit price. All are transformed with log(1+x) and standardized. KMeans 2–8 and Ward hierarchical 2–6 are compared by sampled silhouette; Ward is a reference, not used for out-of-sample prediction. The highest-silhouette KMeans is saved alongside a four-cluster model chosen for actionable granularity. Four human-readable names reflect median profiles, not verified customer classes. In particular, a customer who purchased long ago could be a one-off buyer rather than someone who has churned. Model evaluation is descriptive; silhouette is not supervised accuracy or a guarantee of stable or useful segments.

The item model constructs a sparse binary product-by-customer matrix and computes cosine similarity at query time. Identical normalized descriptions are merged. It excludes the query item and returns up to five positive-similarity neighbours, sorted deterministically. Similarity indicates overlap in historical customers; it does not check price, stock, inventory, causation or an individual's suitability.

## Offline recommendation evaluation

Use only transactions on or before the cutoff to construct the catalogue, customer-product vectors, query item and popularity. For every returning customer, use one last pre-cutoff product as the query. A different product bought by the customer after the cutoff is an eligible target if it appears in the training catalogue. Previous products can also be targets: this is a related-item/next-purchase proxy, not a test of novel-item discovery. New customers and cases without an eligible target are counted and excluded. Both cosine and popularity use the same eligible cases and query exclusion. Report Hit@5, mean Recall@5, catalogue coverage and a paired customer-bootstrap interval for the Hit@5 difference. This is an offline proxy, not a randomized trial. The final app is refit using the whole history after the holdout evaluation; the evaluation results are not a fresh holdout of the refit model.

## Limitations and possible improvements

- Dates are historical; the app does not receive new transactions automatically. Recency must be calculated relative to the snapshot used to train the model.
- New items without interaction history and unknown product names cannot receive similarity recommendations. Products with few users can have unstable scores. Descriptions can merge distinct stock codes.
- The population is concentrated in the United Kingdom. Non-UK results are smaller and may not generalize. The evaluation file records group sizes and subgroup hit rates.
- Customers or invoices may have missing IDs, returns may change true spend, and transactions are observational. No causal business impact has been measured.
- A KMeans cluster boundary imposes a label even for unusual inputs. The app warns for inputs above the observed training maxima; a warning is not a full out-of-distribution detector.
- Cosine scores can surface popular products; there is no stock, margin, consent, fairness or exposure control. An online A/B experiment is needed before claiming uplift.

## Example operational plan (proposal, not an implemented service)

The retail analytics owner reviews data quality and segment composition monthly, and refreshes the model after a verified new data extract. As an initial review trigger, investigate if missing customer IDs increase by 5 percentage points over the training rate, if a segment's share changes by 10 percentage points, or if measured Hit@5 falls by 5 percentage points versus the current offline baseline. These are provisional thresholds, not validated alerts. Keep the previous version of the pipeline and model files, compare a new version on a later holdout using identical eligibility rules, and revert if checks fail. Data owners must define the refresh schedule, responsible people, retention and monitoring before real deployment.
