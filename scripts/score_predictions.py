"""
Compute sample-level F1 scores from the predictions of a system on DSD/X-DSD and on the WikiMatrix validation set.
The scores are stored in results/ and are the basis for the tables.
"""
import argparse
import json
from pathlib import Path

from benchmarks import dsd, wikimatrix
from benchmarks.predictions import load_predictions

ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("systems", nargs="+", help="Names of the prediction files (without .jsonl)")
    parser.add_argument("--predictions_dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    dsd_samples = {}
    for system in args.systems:
        scores = {}
        for language in [dsd.ENGLISH] + dsd.LANGUAGES:
            predictions_path = args.predictions_dir / "dsd" / language / f"{system}.jsonl"
            if not predictions_path.exists():
                continue
            if language not in dsd_samples:
                dsd_samples[language] = dsd.DSDDataset(language).samples("test")
            scores[language] = dsd.score_samples(dsd_samples[language], load_predictions(predictions_path))
        if scores:
            save_scores(scores, args.results_dir / "dsd" / f"{system}.json")

        predictions_path = args.predictions_dir / "wikimatrix" / f"{system}.jsonl"
        if predictions_path.exists():
            samples = wikimatrix.WikimatrixDataset().samples("valid")
            scores = wikimatrix.score_samples(samples, load_predictions(predictions_path))
            save_scores(scores, args.results_dir / "wikimatrix" / f"{system}.json")


def save_scores(scores, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(scores, f, separators=(",", ":"))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
