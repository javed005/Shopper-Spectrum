"""Use the trained files from the notebook without unpickling them in Colab's kernel."""
import argparse
import json

from config import get_settings
from runtime import load_artifacts
from shopper import matching_products, predict_segment, recommend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--product", help="Exact product description")
    command.add_argument("--customer", nargs=3, type=float, metavar=("DAYS", "INVOICES", "SPEND"))
    args = parser.parse_args()
    settings = get_settings()
    segments, products, _ = load_artifacts(settings.models_dir, settings.output_dir)
    if args.product is not None:
        matches = matching_products(products["products"], args.product)
        result = recommend(products, args.product, n=5)
        print(json.dumps({"matches": matches[:10], "results": result.to_dict("records")}))
    else:
        try:
            result = {}
            for key in ("business", "best"):
                cluster, label = predict_segment(segments, *args.customer, model_key=key)
                result[key] = {"cluster": cluster, "label": label}
            print(json.dumps(result))
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
