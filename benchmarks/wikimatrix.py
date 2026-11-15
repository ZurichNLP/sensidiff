"""
WikiMatrix sentence pairs annotated by the teacher LLM (= distillation data).
The validation split is used to measure how well an encoder reproduces the teacher's labels.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download

from benchmarks.dsd import span_f1, spans_from_labels
from benchmarks.predictions import Predictions

DATASET_ID = "ZurichNLP/sensidiff-wikimatrix"


def data_path(split: str, data_dir: Optional[Path] = None) -> Path:
    """Resolve a split from an explicit local directory or the Hugging Face cache."""
    if split not in ("train", "valid"):
        raise ValueError(f"Unknown WikiMatrix split: {split}")
    if data_dir is not None:
        return Path(data_dir) / f"{split}.jsonl"
    return Path(hf_hub_download(DATASET_ID, f"{split}.jsonl", repo_type="dataset"))

@dataclass
class WikimatrixSample:
    id: str
    text_a: str
    text_b: str
    tokens_a: tuple[str, ...]
    tokens_b: tuple[str, ...]
    labels_a: Optional[tuple[float, ...]]  # None if the LLM request failed
    labels_b: Optional[tuple[float, ...]]
    lang_a: str
    lang_b: str
    wikimatrix_score: float


class WikimatrixDataset:

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir

    def samples(self, split: str) -> list[WikimatrixSample]:
        assert split in ("train", "valid")
        samples = []
        with open(data_path(split, self.data_dir)) as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                samples.append(WikimatrixSample(
                    id=str(i),
                    text_a=row["text_a"],
                    text_b=row["text_b"],
                    tokens_a=tuple(row["tokens_a"]),
                    tokens_b=tuple(row["tokens_b"]),
                    labels_a=None if row["labels_a"] is None else tuple(row["labels_a"]),
                    labels_b=None if row["labels_b"] is None else tuple(row["labels_b"]),
                    lang_a=row["lang_a"],
                    lang_b=row["lang_b"],
                    wikimatrix_score=row["wikimatrix_score"],
                ))
        return samples


def score_samples(samples: list[WikimatrixSample], predictions: Predictions) -> list[list[float]]:
    """
    :return: For every sample, the DSD-style F1 of both texts. Use benchmarks.dsd.evaluate() to aggregate.
    """
    sample_scores = []
    for sample in samples:
        predicted_labels_a, predicted_labels_b = predictions[sample.id]
        sample_scores.append([
            span_f1(
                spans_from_labels(sample.text_a, sample.labels_a, sample.tokens_a),
                spans_from_labels(sample.text_a, predicted_labels_a, sample.tokens_a),
            ),
            span_f1(
                spans_from_labels(sample.text_b, sample.labels_b, sample.tokens_b),
                spans_from_labels(sample.text_b, predicted_labels_b, sample.tokens_b),
            ),
        ])
    return sample_scores
