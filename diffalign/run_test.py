"""
Predict labels for the test sets with DiffAlign, using the best layer per benchmark according to the layer sweep.
"""
import argparse
import json
from pathlib import Path

from benchmarks import dsd, swissgov
from benchmarks.predictions import save_predictions
from diffalign.diffalign import METHODS, predict, system_name
from diffalign.run_layer_sweep import results_path

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, default="diffalign")
    method = parser.parse_args().method
    with open(results_path(method)) as f:
        best_layers = {benchmark: scores.index(max(scores)) for benchmark, scores in json.load(f).items()}

    layer = best_layers["swissgov"]
    predictions = predict(swissgov.SwissgovDataset().samples("test"), [layer], method)[layer]
    save_predictions(predictions, PREDICTIONS_DIR / "swissgov" / f"{system_name(method)}.jsonl")

    layer = best_layers["dsd"]
    for language in [dsd.ENGLISH] + dsd.LANGUAGES:
        predictions = predict(dsd.DSDDataset(language).samples("test"), [layer], method)[layer]
        save_predictions(predictions, PREDICTIONS_DIR / "dsd" / language / f"{system_name(method)}.jsonl")


if __name__ == "__main__":
    main()
