import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net.export import export_onnx
from mira_net.model import EnsembleModel


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Export the trained ensemble to ONNX.")
    parser.add_argument("--model-dir", default=os.path.join("outputs", "model"))
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model = EnsembleModel.load(args.model_dir)
    output = args.output or os.path.join(args.model_dir, "mira_net.onnx")
    export_onnx(model, output)
    print("wrote " + output)
    try:
        import onnxruntime
    except ImportError:
        print("onnxruntime is not installed; the file was not verified")
        return 0
    rng = np.random.default_rng(0)
    scalars = rng.normal(size=(64, model.spec.n_scalar))
    categories = rng.integers(0, model.spec.n_categories, size=64)
    session = onnxruntime.InferenceSession(output)
    produced = session.run(["logit"], {"scalars": scalars.astype(np.float32), "categories": categories.astype(np.int64)})[0][:, 0]
    reference = model.predict_logits(scalars, categories)
    difference = float(np.abs(produced - reference).max())
    print("max absolute logit difference against the NumPy forward pass: %.2e" % difference)
    return 0 if difference < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
