"""
Figure 3: Performance of CTFAlign-based DiffAlign (with instruction prompt) across encoder layers
"""
import json

import matplotlib.pyplot as plt

from scripts.utils import RESULTS_DIR, ROOT

FIGURES = {
    "swissgov": ("SwissGov-RSD (Spearman)", "layer-search-spearman.pdf"),
    "dsd": ("X-DSD (F1)", "layer-search-f1.pdf"),
}


def main():
    with open(RESULTS_DIR / "ctfalign-prompt_layer_sweep.json") as f:
        results = json.load(f)
    (ROOT / "figures").mkdir(exist_ok=True)
    for benchmark, (label, filename) in FIGURES.items():
        scores = [100 * score for score in results[benchmark]]
        best_layer = scores.index(max(scores))
        print(f"{label}: best layer {best_layer} ({scores[best_layer]:.1f}); last layer {scores[-1]:.1f}")
        figure, axis = plt.subplots(figsize=(5, 2.6))
        axis.plot(range(len(scores)), scores)
        axis.plot(best_layer, scores[best_layer], "o", color="C0", clip_on=False, zorder=3)
        axis.set_xlim(0, len(scores) - 1)
        axis.set_ylim(0, 40)
        axis.set_xlabel("Layer")
        axis.set_ylabel(label)
        axis.grid(True)
        figure.savefig(ROOT / "figures" / filename, bbox_inches="tight")


if __name__ == "__main__":
    main()
