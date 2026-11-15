"""
Predict labels for the test sets with DiffAlign, using the best layer per benchmark according to the layer sweep.
"""
import json
from pathlib import Path

from benchmarks import dsd, swissgov
from benchmarks.predictions import save_predictions
from diffalign.diffalign import SYSTEM_NAME, predict
from diffalign.run_layer_sweep import RESULTS_PATH

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"


def main():
    with open(RESULTS_PATH) as f:
        best_layers = {benchmark: scores.index(max(scores)) for benchmark, scores in json.load(f).items()}

    layer = best_layers["swissgov"]
    predictions = predict(swissgov.SwissgovDataset().samples("test"), [layer])[layer]
    save_predictions(predictions, PREDICTIONS_DIR / "swissgov" / f"{SYSTEM_NAME}.jsonl")

    layer = best_layers["dsd"]
    for language in [dsd.ENGLISH] + dsd.LANGUAGES:
        predictions = predict(dsd.DSDDataset(language).samples("test"), [layer])[layer]
        save_predictions(predictions, PREDICTIONS_DIR / "dsd" / language / f"{SYSTEM_NAME}.jsonl")


if __name__ == "__main__":
    main()
