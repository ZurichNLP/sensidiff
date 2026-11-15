from dataclasses import dataclass
from typing import Optional

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr

from benchmarks.bootstrap import Score, bootstrap, RESAMPLES
from benchmarks.predictions import Predictions

LANGUAGES = ["de", "fr", "it"]


@dataclass
class SwissgovSample:
    id: str
    tokens_a: tuple[str, ...]
    tokens_b: tuple[str, ...]
    labels_a: tuple[float, ...]
    labels_b: tuple[float, ...]
    lang_a: str
    lang_b: str

    @property
    def text_a(self) -> str:
        return " ".join(self.tokens_a)

    @property
    def text_b(self) -> str:
        return " ".join(self.tokens_b)

    @property
    def is_train(self) -> bool:
        return int(self.id.split("_")[-1]) % 2 == 0


class SwissgovDataset:

    def __init__(self):
        self.dataset = load_dataset("ZurichNLP/SwissGov-RSD")

    def samples(self, split: str, language: Optional[str] = None) -> list[SwissgovSample]:
        """
        :param split: "validation" and "test" are the official splits;
          we use the even ids of the validation split as "train" and the odd ids as "dev"
        """
        if split in ("validation", "test"):
            samples = [self._row_to_sample(row) for row in self.dataset[split]]
        elif split == "train":
            samples = [sample for sample in self.samples("validation") if sample.is_train]
        elif split == "dev":
            samples = [sample for sample in self.samples("validation") if not sample.is_train]
        else:
            raise ValueError(f"Unknown split {split}")
        if language is not None:
            assert language in LANGUAGES
            samples = [sample for sample in samples if sample.lang_b == language]
        return samples

    def _row_to_sample(self, row: dict) -> SwissgovSample:
        sample = SwissgovSample(
            id=row["id"],
            tokens_a=tuple(row["text_a"].split()),
            tokens_b=tuple(row["text_b"].split()),
            labels_a=tuple(float(label) for label in row["labels_a"]),
            labels_b=tuple(float(label) for label in row["labels_b"]),
            lang_a="en",
            lang_b=row["subset"].replace("admin_", ""),
        )
        assert len(sample.tokens_a) == len(sample.labels_a)
        assert len(sample.tokens_b) == len(sample.labels_b)
        return sample


def evaluate(samples: list[SwissgovSample], predictions: Predictions, resamples: int = RESAMPLES) -> Score:
    """
    Spearman correlation over all tokens of the samples; bootstrap resampling over tokens
    """
    predicted_labels = []
    gold_labels = []
    for sample in sorted(samples, key=lambda sample: sample.id):
        predicted_labels_a, predicted_labels_b = predictions[sample.id]
        assert len(predicted_labels_a) == len(sample.labels_a)
        assert len(predicted_labels_b) == len(sample.labels_b)
        predicted_labels += list(predicted_labels_a) + list(predicted_labels_b)
        gold_labels += sample.labels_a + sample.labels_b
    predicted_labels = np.array(predicted_labels)
    gold_labels = np.array(gold_labels)
    predicted_labels = predicted_labels[gold_labels != -1]
    gold_labels = gold_labels[gold_labels != -1]

    def spearman(token_indices) -> float:
        return spearmanr(predicted_labels[token_indices], gold_labels[token_indices]).statistic

    return bootstrap(range(len(gold_labels)), spearman, resamples)
