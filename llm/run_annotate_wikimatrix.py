"""
Annotate the filtered WikiMatrix sentence pairs with the teacher LLM and split them into train.jsonl / valid.jsonl.
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from llm.client import LLMClient, PROVIDERS
from llm.utils import extract_labels, tokenize

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=DATA_DIR / "wikimatrix_filtered")
    parser.add_argument("--output_dir", type=Path, default=DATA_DIR / "wikimatrix")
    parser.add_argument("--provider", choices=PROVIDERS, default="azure")
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--reasoning_effort")
    parser.add_argument("--num_valid", type=int, default=1000)
    parser.add_argument("--num_workers", type=int, default=64)
    args = parser.parse_args()

    client = LLMClient(args.provider, args.model, "wikimatrix", args.reasoning_effort)

    samples = []
    for path in sorted(args.input_dir.glob("*.jsonl")):
        with open(path) as f:
            samples += [json.loads(line) for line in f]

    def mark(sample):
        # One request per direction; a failed request leaves that side unlabeled
        marked_texts = []
        for text, other_text in [(sample["text_a"], sample["text_b"]), (sample["text_b"], sample["text_a"])]:
            try:
                marked_texts.append(client.mark(text, other_text))
            except Exception as e:
                print(e)
                marked_texts.append(None)
        return marked_texts

    with ThreadPoolExecutor(args.num_workers) as executor:
        marked_texts = list(tqdm(executor.map(mark, samples), total=len(samples)))

    for sample, (marked_text_a, marked_text_b) in zip(samples, marked_texts):
        for side, marked_text in [("a", marked_text_a), ("b", marked_text_b)]:
            text, language = sample[f"text_{side}"], sample[f"lang_{side}"]
            sample[f"tokens_{side}"] = tokenize(text, language)
            sample[f"marked_text_{side}"] = marked_text
            sample[f"labels_{side}"] = None
            if marked_text is not None:
                sample[f"labels_{side}"] = extract_labels(text, marked_text, lambda text: tokenize(text, language))

    random.Random(0).shuffle(samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, split_samples in [("valid", samples[:args.num_valid]), ("train", samples[args.num_valid:])]:
        with open(args.output_dir / f"{split}.jsonl", "w") as f:
            for sample in split_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
