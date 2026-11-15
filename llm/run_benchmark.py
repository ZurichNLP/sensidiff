"""
Predict labels for DSD/X-DSD or SwissGov-RSD with an LLM.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from benchmarks import dsd
from benchmarks.predictions import save_predictions
from benchmarks.swissgov import SwissgovDataset
from llm.client import LLMClient, PROVIDERS
from llm.utils import extract_labels, tokenize, tokenize_dsd

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"


def predict_swissgov(client: LLMClient, split: str, num_workers: int):
    samples = SwissgovDataset().samples(split)

    def predict(sample):
        labels_a = extract_labels(sample.text_a, client.mark(sample.text_a, sample.text_b), tokenize)
        labels_b = extract_labels(sample.text_b, client.mark(sample.text_b, sample.text_a), tokenize)
        return labels_a, labels_b

    with ThreadPoolExecutor(num_workers) as executor:
        predictions = dict(zip([sample.id for sample in samples], tqdm(executor.map(predict, samples), total=len(samples))))
    save_predictions(predictions, PREDICTIONS_DIR / "swissgov" / f"{client.name}.jsonl")


def predict_dsd(client: LLMClient, language: str, split: str, num_workers: int):
    samples = dsd.DSDDataset(language).samples(split)

    def predict(sample):
        # Only the English texts have gold labels
        labels_a = [0] * len(sample.tokens_a)
        labels_b = [0] * len(sample.tokens_b)
        if dsd.is_english(sample.lang_a):
            labels_a = extract_labels(sample.text_a, client.mark(sample.text_a, sample.text_b), tokenize_dsd)
        if dsd.is_english(sample.lang_b):
            labels_b = extract_labels(sample.text_b, client.mark(sample.text_b, sample.text_a), tokenize_dsd)
        return labels_a, labels_b

    with ThreadPoolExecutor(num_workers) as executor:
        predictions = dict(zip([sample.id for sample in samples], tqdm(executor.map(predict, samples), total=len(samples), desc=language)))
    save_predictions(predictions, PREDICTIONS_DIR / "dsd" / language / f"{client.name}.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=["dsd", "swissgov"])
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning_effort")
    parser.add_argument("--prompt", help="Default: 'dsd' for DSD, 'xdsd' for X-DSD, 'swissgov' for SwissGov-RSD")
    parser.add_argument("--languages", nargs="+", default=[dsd.ENGLISH] + dsd.LANGUAGES, help="DSD/X-DSD only")
    parser.add_argument("--split", default="test")
    parser.add_argument("--requests_per_minute", type=int)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    def client(prompt: str) -> LLMClient:
        return LLMClient(args.provider, args.model, args.prompt or prompt, args.reasoning_effort, args.requests_per_minute)

    if args.benchmark == "swissgov":
        predict_swissgov(client("swissgov"), args.split, args.num_workers)
    else:
        for language in args.languages:
            prompt = "dsd" if language == dsd.ENGLISH else "xdsd"
            predict_dsd(client(prompt), language, args.split, args.num_workers)


if __name__ == "__main__":
    main()
