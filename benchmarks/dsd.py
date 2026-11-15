"""
DSD (Lozano et al., 2026) and its cross-lingual version X-DSD.

The span-level F1 is adapted from the original evaluation code:
https://github.com/dmlls/dissimilar-span-detection/blob/e8cb1e98939a75e077cb380d731d686de90844e3/src/evaluation/evaluation.py

Differences to the original code:
- Gold and predicted spans are aligned with the Hungarian algorithm. The original code enumerates all permutations
  of the spans, which finds an alignment with the same minimal cost but is intractable for texts with many spans.
- Predicted spans are derived from token-level labels: contiguous tokens with a label > 0.5 are merged into one span.
  The original code reads the spans from the {{ }} markers in the system output, so it can distinguish two adjacent
  predicted spans, which are a single span here.
"""
import csv
import re
import string
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Optional, Sequence

import nltk
from datasets import load_dataset
from scipy.optimize import linear_sum_assignment
from tokenizers.pre_tokenizers import Whitespace

from benchmarks.bootstrap import Score, bootstrap, RESAMPLES
from benchmarks.predictions import Predictions

ENGLISH = "en_en"
SPAN_PATTERN = re.compile(r"\{\{(.*?)\}\}")
WHITESPACE_PRE_TOKENIZER = Whitespace()

with open(Path(__file__).parent.parent / "data" / "languages.csv") as f:
    LANGUAGE_GROUPS = {row["code"].lower(): row["group"] for row in csv.DictReader(f)}
LANGUAGES = list(LANGUAGE_GROUPS)


def is_english(language: str) -> bool:
    return language.lower() in ("en", "en_en")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


@dataclass
class DSDSample:
    id: str
    raw_a: str  # Contains {{ }} markers
    raw_b: str
    span_similarity: list[int]  # One value per marked span; 0 = dissimilar
    lang_a: str
    lang_b: str

    @property
    def text_a(self) -> str:
        return SPAN_PATTERN.sub(r"\1", self.raw_a)

    @property
    def text_b(self) -> str:
        return SPAN_PATTERN.sub(r"\1", self.raw_b)

    @property
    def tokens_a(self) -> tuple[str, ...]:
        return tuple(token for token, _ in WHITESPACE_PRE_TOKENIZER.pre_tokenize_str(self.text_a))

    @property
    def tokens_b(self) -> tuple[str, ...]:
        return tuple(token for token, _ in WHITESPACE_PRE_TOKENIZER.pre_tokenize_str(self.text_b))

    @property
    def dissimilar_spans_a(self) -> list[Span]:
        return self._dissimilar_spans(self.raw_a)

    @property
    def dissimilar_spans_b(self) -> list[Span]:
        return self._dissimilar_spans(self.raw_b)

    @property
    def labels_a(self) -> tuple[float, ...]:
        return self._labels(self.text_a, self.dissimilar_spans_a)

    @property
    def labels_b(self) -> tuple[float, ...]:
        return self._labels(self.text_b, self.dissimilar_spans_b)

    def _dissimilar_spans(self, raw: str) -> list[Span]:
        spans = []
        offset = 0  # Number of marker characters before the current span
        for i, match in enumerate(SPAN_PATTERN.finditer(raw)):
            start = match.start() - offset
            end = start + len(match.group(1))
            offset += 4
            if self.span_similarity[i] == 0:
                spans.append(Span(start, end, match.group(1)))
        return spans

    def _labels(self, text: str, dissimilar_spans: list[Span]) -> tuple[float, ...]:
        labels = []
        for token, (start, end) in WHITESPACE_PRE_TOKENIZER.pre_tokenize_str(text):
            if any(start < span.end and end > span.start for span in dissimilar_spans):
                labels.append(1)
            elif token == ".":
                labels.append(-1)
            else:
                labels.append(0)
        return tuple(labels)


class DSDDataset:

    def __init__(self, language: str = ENGLISH):
        """
        :param language: "en_en" for the original DSD, or an X-DSD language (e.g., "de_de")
        """
        self.language = language.lower()
        if self.language == ENGLISH:
            self.dataset = load_dataset("tum-nlp/span-similarity-dataset")
            self.num_dev = 200
        else:
            assert self.language in LANGUAGES
            self.dataset = load_dataset("ZurichNLP/x-span-similarity", self.language)
            self.num_dev = 400  # Each source sample has two translated variants

    def samples(self, split: str) -> list[DSDSample]:
        """
        :param split: "validation" is the split that is called "train" on the Hub (800 DSD samples);
          we use its first quarter as "dev" and the rest as "train".
          "test" combines the files "-eval" and "-test" of the Hub dataset (100 + 100 DSD samples), because
          load_dataset() assigns both of them to the test split.

        Note that this protocol differs from the original evaluation code, which runs a 5-fold cross-validation
        over all 1000 DSD samples. Scores are therefore not directly comparable to Lozano et al. (2026).
        """
        if split == "test":
            return [self._row_to_sample(row, "test", i) for i, row in enumerate(self.dataset["test"])]
        samples = [self._row_to_sample(row, "train", i) for i, row in enumerate(self.dataset["train"])]
        if split == "validation":
            return samples
        if split == "dev":
            return samples[:self.num_dev]
        if split == "train":
            return samples[self.num_dev:4 * self.num_dev]
        raise ValueError(f"Unknown split {split}")

    def _row_to_sample(self, row: dict, split: str, i: int) -> DSDSample:
        span_similarity = row["span_similarity"]
        if isinstance(span_similarity, str):
            span_similarity = span_similarity.strip("[]").split(",")
        return DSDSample(
            id=f"{split}-{i}" if self.language == ENGLISH else f"{split}-{i}-{self.language}",
            raw_a=row["premise"],
            raw_b=row["hypothesis"],
            span_similarity=[int(value) for value in span_similarity],
            lang_a=row.get("lang_premise", "en"),
            lang_b=row.get("lang_hypothesis", "en"),
        )


def token_offsets(text: str, tokens: Optional[Sequence[str]] = None) -> list[tuple[int, int]]:
    if tokens is None:
        return [offsets for _, offsets in WHITESPACE_PRE_TOKENIZER.pre_tokenize_str(text)]
    offsets = []
    position = 0
    for token in tokens:
        start = text.index(token, position)
        position = start + len(token)
        offsets.append((start, position))
    return offsets


def spans_from_labels(text: str, labels: Sequence[float], tokens: Optional[Sequence[str]] = None) -> list[Span]:
    """
    Merge contiguous tokens with a label > 0.5 into spans
    """
    offsets = token_offsets(text, tokens)
    assert len(offsets) == len(labels)
    spans = []
    i = 0
    while i < len(labels):
        if labels[i] > 0.5:
            j = i
            while j < len(labels) and labels[j] > 0.5:
                j += 1
            start, end = offsets[i][0], offsets[j - 1][1]
            spans.append(Span(start, end, text[start:end]))
            i = j
        else:
            i += 1
    return spans


def _unigrams(span: Optional[Span]) -> list[str]:
    if span is None:
        return []
    return [token for token in nltk.tokenize.word_tokenize(span.text) if token not in string.punctuation]


def _align_spans(gold_spans: list[Span], predicted_spans: list[Span]) -> list[tuple[Optional[Span], Optional[Span]]]:
    num_spans = max(len(gold_spans), len(predicted_spans))
    if num_spans == 0:
        return []
    gold_spans = gold_spans + [None] * (num_spans - len(gold_spans))
    predicted_spans = predicted_spans + [None] * (num_spans - len(predicted_spans))

    def cost(gold: Optional[Span], predicted: Optional[Span]) -> int:
        if gold is None and predicted is None:
            return 0
        if gold is None or predicted is None:
            return 999
        return abs(gold.start - predicted.start) + abs(gold.end - predicted.end)

    cost_matrix = [[cost(gold, predicted) for predicted in predicted_spans] for gold in gold_spans]
    gold_indices, predicted_indices = linear_sum_assignment(cost_matrix)
    return [(gold_spans[i], predicted_spans[j]) for i, j in zip(gold_indices, predicted_indices)]


def span_f1(gold_spans: list[Span], predicted_spans: list[Span]) -> float:
    """
    F1 for one text: mean unigram F1 over the aligned pairs of gold and predicted spans
    """
    f1_scores = []
    for gold_span, predicted_span in _align_spans(gold_spans, predicted_spans):
        gold_unigrams = _unigrams(gold_span)
        predicted_unigrams = _unigrams(predicted_span)
        if gold_unigrams and predicted_unigrams:
            num_matches = len([unigram for unigram in predicted_unigrams if unigram in gold_unigrams])
            precision = num_matches / len(predicted_unigrams)
            recall = num_matches / len(gold_unigrams)
        elif not gold_unigrams and not predicted_unigrams:
            precision = recall = 1.0
        else:
            precision = recall = 0.0
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return fsum(f1_scores) / len(f1_scores) if f1_scores else 1.0


def score_samples(samples: list[DSDSample], predictions: Predictions) -> list[list[float]]:
    """
    :return: For every sample (sorted by id), the F1 of each English text. Non-English texts have no gold labels.
    """
    sample_scores = []
    for sample in sorted(samples, key=lambda sample: sample.id):
        predicted_labels_a, predicted_labels_b = predictions[sample.id]
        scores = []
        if is_english(sample.lang_a):
            scores.append(span_f1(sample.dissimilar_spans_a, spans_from_labels(sample.text_a, predicted_labels_a)))
        if is_english(sample.lang_b):
            scores.append(span_f1(sample.dissimilar_spans_b, spans_from_labels(sample.text_b, predicted_labels_b)))
        sample_scores.append(scores)
    return sample_scores


def mean_f1(sample_scores: list[list[float]]) -> float:
    f1_scores = [f1 for scores in sample_scores for f1 in scores]
    return fsum(f1_scores) / len(f1_scores)


def evaluate(sample_scores: list[list[float]], resamples: int = RESAMPLES) -> Score:
    """
    Mean F1 over all texts; bootstrap resampling over samples
    """
    return bootstrap(sample_scores, mean_f1, resamples)
