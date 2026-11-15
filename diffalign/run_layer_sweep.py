"""
Evaluate DiffAlign with every layer of the encoder on the English–German dev data of both benchmarks.
"""
import json
from pathlib import Path

from benchmarks import dsd, swissgov
from diffalign.diffalign import NUM_LAYERS, predict

RESULTS_PATH = Path(__file__).parent.parent / "results" / "diffalign_layer_sweep.json"


def main():
    layers = list(range(NUM_LAYERS + 1))

    swissgov_samples = swissgov.SwissgovDataset().samples("dev", "de")
    swissgov_predictions = predict(swissgov_samples, layers)
    swissgov_scores = [swissgov.evaluate(swissgov_samples, swissgov_predictions[layer], 0).value for layer in layers]

    dsd_samples = dsd.DSDDataset("de_de").samples("dev")
    dsd_predictions = predict(dsd_samples, layers)
    dsd_scores = [dsd.mean_f1(dsd.score_samples(dsd_samples, dsd_predictions[layer])) for layer in layers]

    with open(RESULTS_PATH, "w") as f:
        json.dump({"swissgov": swissgov_scores, "dsd": dsd_scores}, f, indent=1)


if __name__ == "__main__":
    main()
