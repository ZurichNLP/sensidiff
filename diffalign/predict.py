"""
Run DiffAlign (Vamvas & Sennrich, 2023) for one or more encoder layers.
Needs to be run in the environment of the SwissGov-RSD repository (see diffalign/diffalign.py).
"""
import argparse
from pathlib import Path

import jsonlines

from rsd.recognizers import DiffAlign


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--input_path", type=Path, required=True, help="JSON lines with sample_id, text_a, text_b")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    with jsonlines.open(args.input_path) as f:
        samples = list(f)
    recognizer = DiffAlign(args.model, layer=args.layers[0])
    for layer in args.layers:
        recognizer.layer = layer
        predictions = recognizer.predict_all(
            [sample["text_a"] for sample in samples],
            [sample["text_b"] for sample in samples],
        )
        with jsonlines.open(args.output_dir / f"{layer}.jsonl", "w") as f:
            for sample, prediction in zip(samples, predictions):
                f.write({
                    "sample_id": sample["sample_id"],
                    "labels_a": list(prediction.labels_a),
                    "labels_b": list(prediction.labels_b),
                })


if __name__ == "__main__":
    main()
