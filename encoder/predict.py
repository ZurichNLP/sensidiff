"""
Predict labels for the benchmarks with a trained encoder.
"""
import argparse
from pathlib import Path
from typing import Optional, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer

from benchmarks import dsd
from benchmarks.predictions import Predictions, save_predictions
from benchmarks.swissgov import SwissgovDataset
from benchmarks.wikimatrix import WikimatrixDataset
from encoder.data import align_subwords

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"
DEFAULT_MODEL = "ZurichNLP/sensidiff-base"


class Encoder:

    def __init__(self, model_name_or_path: str = DEFAULT_MODEL):
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name_or_path, num_labels=1).to(device).eval()
        self.two_sided = getattr(self.model.config, "pair_supervision", "one_sided") == "joint"

    def predict(self,
                text_a: str,
                text_b: str,
                tokens_a: Optional[Sequence[str]] = None,
                tokens_b: Optional[Sequence[str]] = None,
                ) -> tuple[list[float], list[float]]:
        """
        :param tokens_a: Tokens of text A that should be labeled. Default: Split on whitespace
        :return: A score in [0, 1] for every token of text A and every token of text B
        """
        tokens_a = tokens_a or text_a.split()
        tokens_b = tokens_b or text_b.split()
        if self.two_sided:
            scores = self._forward(text_a, text_b, {0: tokens_a, 1: tokens_b})
            return scores[0], scores[1]
        scores_a = self._forward(text_b, text_a, {1: tokens_a})[1]
        scores_b = self._forward(text_a, text_b, {1: tokens_b})[1]
        return scores_a, scores_b

    @torch.no_grad()
    def _forward(self, text_a: str, text_b: str, tokens: dict[int, Sequence[str]]) -> dict[int, list[float]]:
        """
        :param tokens: The tokens of the first (0) and/or the second text (1) of the encoded pair
        :return: The token scores (= mean score of the overlapping subwords; 0 if a token has been truncated)
        """
        encoding = self.tokenizer(text_a, text_b, truncation=True, return_offsets_mapping=True)
        logits = self.model(
            input_ids=torch.tensor([encoding["input_ids"]], device=self.model.device),
            attention_mask=torch.tensor([encoding["attention_mask"]], device=self.model.device),
        ).logits[0, :, 0]
        subword_scores = torch.sigmoid(logits.float()).tolist()
        token_scores = {}
        for sequence_id, sequence_tokens in tokens.items():
            text = text_a if sequence_id == 0 else text_b
            scores = [[] for _ in sequence_tokens]
            for subword_score, token_indices in zip(subword_scores, align_subwords(encoding, sequence_id, text, sequence_tokens)):
                for i in token_indices:
                    scores[i].append(subword_score)
            token_scores[sequence_id] = [sum(s) / len(s) if s else 0.0 for s in scores]
        return token_scores


def predict_swissgov(encoder: Encoder, split: str = "test") -> Predictions:
    samples = SwissgovDataset().samples(split)
    return {
        sample.id: encoder.predict(sample.text_a, sample.text_b, sample.tokens_a, sample.tokens_b)
        for sample in tqdm(samples, desc="swissgov")
    }


def predict_dsd(encoder: Encoder, language: str, split: str = "test") -> Predictions:
    predictions = {}
    for sample in tqdm(dsd.DSDDataset(language).samples(split), desc=language):
        text_a = " ".join(sample.tokens_a)
        text_b = " ".join(sample.tokens_b)
        labels_a, labels_b = encoder.predict(text_a, text_b, sample.tokens_a, sample.tokens_b)
        # Only the English texts have gold labels
        if not dsd.is_english(sample.lang_a):
            labels_a = [0.0] * len(sample.tokens_a)
        if not dsd.is_english(sample.lang_b):
            labels_b = [0.0] * len(sample.tokens_b)
        predictions[sample.id] = (labels_a, labels_b)
    return predictions


def predict_wikimatrix(encoder: Encoder, split: str = "valid") -> Predictions:
    samples = WikimatrixDataset().samples(split)
    return {
        sample.id: encoder.predict(sample.text_a, sample.text_b, sample.tokens_a, sample.tokens_b)
        for sample in tqdm(samples, desc="wikimatrix")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model_name_or_path", nargs="?", default=DEFAULT_MODEL,
        help=f"Hugging Face model ID or local checkpoint (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--name", required=True, help="Name of the prediction files")
    parser.add_argument("--benchmarks", nargs="+", choices=["dsd", "swissgov", "wikimatrix"], required=True)
    parser.add_argument("--languages", nargs="+", default=[dsd.ENGLISH] + dsd.LANGUAGES, help="DSD/X-DSD only")
    args = parser.parse_args()

    encoder = Encoder(args.model_name_or_path)
    if "dsd" in args.benchmarks:
        for language in args.languages:
            save_predictions(predict_dsd(encoder, language), PREDICTIONS_DIR / "dsd" / language / f"{args.name}.jsonl")
    if "swissgov" in args.benchmarks:
        save_predictions(predict_swissgov(encoder), PREDICTIONS_DIR / "swissgov" / f"{args.name}.jsonl")
    if "wikimatrix" in args.benchmarks:
        save_predictions(predict_wikimatrix(encoder), PREDICTIONS_DIR / "wikimatrix" / f"{args.name}.jsonl")


if __name__ == "__main__":
    main()
