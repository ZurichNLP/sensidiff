"""
Create fine-tuning data from the train split of DSD/X-DSD.
"""
import argparse
import json
from pathlib import Path

from benchmarks import dsd

DATA_DIR = Path(__file__).parent

SETTINGS = {
    "en_de_fr_it": [dsd.ENGLISH, "de_de", "fr_fr", "it_it"],
    "en_en_only": [dsd.ENGLISH],
    "all_languages": [dsd.ENGLISH] + [
        language for language in dsd.LANGUAGES
        if dsd.LANGUAGE_GROUPS[language] != "Zero-shot" and language != "pa_in"
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=SETTINGS, default="en_de_fr_it")
    args = parser.parse_args()

    output_path = DATA_DIR / "dsd" / f"{args.setting}.jsonl"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        for language in SETTINGS[args.setting]:
            for sample in dsd.DSDDataset(language).samples("train"):
                f.write(json.dumps({
                    "text_a": " ".join(sample.tokens_a),
                    "text_b": " ".join(sample.tokens_b),
                    "tokens_a": sample.tokens_a,
                    "tokens_b": sample.tokens_b,
                    "labels_a": sample.labels_a if dsd.is_english(sample.lang_a) else [-1] * len(sample.tokens_a),
                    "labels_b": sample.labels_b if dsd.is_english(sample.lang_b) else [-1] * len(sample.tokens_b),
                    "lang_a": sample.lang_a,
                    "lang_b": sample.lang_b,
                }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
