"""
Select the WikiMatrix sentence pairs that are annotated by the teacher LLM.

Expects the files WikiMatrix.{lang1}-{lang2}.tsv.gz from
https://github.com/facebookresearch/LASER/tree/main/tasks/WikiMatrix
"""
import argparse
import gzip
import json
import unicodedata
from pathlib import Path

import fasttext
from huggingface_hub import hf_hub_download
from tqdm import tqdm

DATA_DIR = Path(__file__).parent

# WikiMatrix language code -> GlotLID language code
LANGUAGES = {
    "ar": "arb", "bg": "bul", "bn": "ben", "ca": "cat", "cs": "ces", "da": "dan", "de": "deu", "el": "ell",
    "es": "spa", "fa": "fas", "fi": "fin", "fr": "fra", "he": "heb", "hi": "hin", "hr": "hrv", "hu": "hun",
    "id": "ind", "it": "ita", "ja": "jpn", "ko": "kor", "lt": "lit", "ml": "mal", "mr": "mar", "nl": "nld",
    "no": "nob", "pa": "pan", "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus", "sk": "slk", "sl": "slv",
    "sr": "srp", "sv": "swe", "sw": "swh", "ta": "tam", "te": "tel", "tr": "tur", "uk": "ukr", "ur": "urd",
    "vi": "vie", "zh": "cmn",
}
ENGLISH = "eng"
MIN_CHARS = 50
NUM_TOP_SAMPLES = 500  # Pairs with the highest WikiMatrix scores
NUM_MIDDLE_SAMPLES = 500  # Pairs from the middle of the list
MIDDLE_WINDOW = 5000


def is_latin(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    num_latin = sum(unicodedata.name(letter, "").startswith("LATIN") for letter in letters)
    return bool(letters) and num_latin >= len(letters) - num_latin


def read_pairs(input_path: Path):
    """
    Yield (line number, score, non-English text, English text), sorted by descending WikiMatrix score
    """
    is_english_first = input_path.name.split(".")[1].startswith("en-")
    with gzip.open(input_path, "rt") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            score, text_a, text_b = parts
            if is_english_first:
                text_a, text_b = text_b, text_a
            yield i, float(score), text_a, text_b


def filter_language(input_path: Path, language: str, language_identifier) -> list[dict]:
    def identify(text: str) -> str:
        labels, _ = language_identifier.predict(text.replace("\n", " "))
        return labels[0].removeprefix("__label__").split("_")[0]

    valid_line_numbers = []
    for i, _, text_a, text_b in tqdm(read_pairs(input_path), desc=language):
        if text_a.strip() == text_b.strip():
            continue
        if is_latin(text_a) and is_latin(text_b) and len(text_a) < MIN_CHARS and len(text_b) < MIN_CHARS:
            continue
        if identify(text_a) != LANGUAGES[language] or identify(text_b) != ENGLISH:
            continue
        valid_line_numbers.append(i)

    middle_start = max(0, (len(valid_line_numbers) - MIDDLE_WINDOW) // 2)
    selected_line_numbers = set(
        valid_line_numbers[:NUM_TOP_SAMPLES] + valid_line_numbers[middle_start:middle_start + NUM_MIDDLE_SAMPLES]
    )
    return [
        {"text_a": text_a, "text_b": text_b, "lang_a": language, "lang_b": "en", "wikimatrix_score": score}
        for i, score, text_a, text_b in read_pairs(input_path)
        if i in selected_line_numbers
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=DATA_DIR / "wikimatrix_filtered")
    args = parser.parse_args()

    language_identifier = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model_v3.bin"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for language in LANGUAGES:
        input_path, = [
            path for path in args.input_dir.glob("WikiMatrix.*.tsv.gz")
            if path.name.split(".")[1] in (f"{language}-en", f"en-{language}")
        ]
        samples = filter_language(input_path, language, language_identifier)
        with open(args.output_dir / f"{language}.jsonl", "w") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
