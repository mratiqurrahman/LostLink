import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net.inference import MiraNetPredictor
from mira_net.io_utils import to_serializable


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score candidate pairs with a trained MIRA-Net.")
    parser.add_argument("--model-dir", default=os.path.join("outputs", "model"))
    parser.add_argument("--input", required=True, help="JSON file containing a list of pair records")
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    predictor = MiraNetPredictor.load(args.model_dir)
    with open(args.input, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    if isinstance(records, dict):
        records = [records]
    results = predictor.predict(records)
    text = json.dumps(to_serializable(results), indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %d predictions to %s" % (len(results), args.output))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
