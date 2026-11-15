"""
Create fine-tuning data from the train split of SwissGov-RSD.
"""
import json
from pathlib import Path

from benchmarks.swissgov import SwissgovDataset

DATA_DIR = Path(__file__).parent


def main():
    output_path = DATA_DIR / "swissgov" / "train.jsonl"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        for sample in SwissgovDataset().samples("train"):
            f.write(json.dumps({
                "text_a": sample.text_a,
                "text_b": sample.text_b,
                "tokens_a": sample.tokens_a,
                "tokens_b": sample.tokens_b,
                "labels_a": sample.labels_a,
                "labels_b": sample.labels_b,
                "lang_a": sample.lang_a,
                "lang_b": sample.lang_b,
            }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
