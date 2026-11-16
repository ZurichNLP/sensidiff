"""
Evaluate DiffAlign with every layer of the encoder on the English–German dev data of both benchmarks.
"""
import argparse
import json
from pathlib import Path

from benchmarks import dsd, swissgov
from diffalign.diffalign import METHODS, NUM_LAYERS, predict

RESULTS_DIR = Path(__file__).parent.parent / "results"


def results_path(method: str) -> Path:
    return RESULTS_DIR / f"{method}-prompt_layer_sweep.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, default="diffalign")
    method = parser.parse_args().method
    layers = list(range(NUM_LAYERS + 1))

    swissgov_samples = swissgov.SwissgovDataset().samples("dev", "de")
    swissgov_predictions = predict(swissgov_samples, layers, method)
    swissgov_scores = [swissgov.evaluate(swissgov_samples, swissgov_predictions[layer], 0).value for layer in layers]

    dsd_samples = dsd.DSDDataset("de_de").samples("dev")
    dsd_predictions = predict(dsd_samples, layers, method)
    dsd_scores = [dsd.mean_f1(dsd.score_samples(dsd_samples, dsd_predictions[layer])) for layer in layers]

    with open(results_path(method), "w") as f:
        json.dump({"swissgov": swissgov_scores, "dsd": dsd_scores}, f, indent=1)


if __name__ == "__main__":
    main()
