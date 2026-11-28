import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mira_net.embeddings import ImageEmbedder, TextEmbedder, build_pair_file, pair_needs_images, pair_needs_text
from mira_net.io_utils import write_json
from mira_net.monitor import validate_pairs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the private pair feature file used by the training monitor.")
    parser.add_argument("--manifest", required=True, help="JSON manifest describing the private pairs")
    parser.add_argument("--output", default="private_pair_features.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-background-removal", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.manifest, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    pairs = manifest["pairs"]
    validate_pairs([{"name": pair["name"], "kind": pair["kind"], "label": pair["label"]} for pair in pairs])
    base_directory = os.path.dirname(os.path.abspath(args.manifest))
    image_embedder = None
    text_embedder = None
    if any(pair_needs_images(pair) for pair in pairs):
        image_embedder = ImageEmbedder(device=args.device, remove_background=not args.no_background_removal)
    if any(pair_needs_text(pair) for pair in pairs):
        text_embedder = TextEmbedder(device=args.device)
    payload = build_pair_file(manifest, base_directory, image_embedder, text_embedder)
    write_json(args.output, payload)
    print("wrote %d pairs to %s" % (len(payload["pairs"]), args.output))
    print("the file contains numeric features only; keep it private together with the manifest and the images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
