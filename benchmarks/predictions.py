from pathlib import Path

import jsonlines

Predictions = dict[str, tuple[list[float], list[float]]]


def load_predictions(path: Path) -> Predictions:
    with jsonlines.open(path) as f:
        return {str(line["sample_id"]): (line["labels_a"], line["labels_b"]) for line in f}


def save_predictions(predictions: Predictions, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, "w") as f:
        for sample_id, (labels_a, labels_b) in predictions.items():
            f.write({"sample_id": sample_id, "labels_a": list(labels_a), "labels_b": list(labels_b)})
