import json
from pathlib import Path
from typing import Optional, Sequence

import torch
from datasets import Dataset

from benchmarks.dsd import token_offsets


def align_subwords(encoding, sequence_id: int, text: str, tokens: Sequence[str]) -> list[list[int]]:
    """
    :param encoding: A text pair encoded with return_offsets_mapping=True
    :param sequence_id: 0 for the first text of the pair, 1 for the second text
    :return: For each subword of the encoding, the indices of the overlapping tokens of the text
    """
    offsets = token_offsets(text, tokens)
    alignment = []
    for (start, end), subword_sequence_id in zip(encoding["offset_mapping"], encoding.sequence_ids()):
        if subword_sequence_id != sequence_id or (start == 0 and end == 0):
            alignment.append([])
        else:
            alignment.append([
                i for i, (token_start, token_end) in enumerate(offsets)
                if start < token_end and end > token_start
            ])
    return alignment


def encode_sample(sample: dict, tokenizer, two_sided: bool = False, max_length: Optional[int] = None) -> dict:
    """
    :param sample: Has the fields text_a, text_b, tokens_a, tokens_b, labels_a, labels_b
    :param two_sided: If False, only the subwords of text B are labeled
    """
    encoding = tokenizer(
        sample["text_a"],
        sample["text_b"],
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    labels = [-100.0] * len(encoding["input_ids"])
    for sequence_id, side in enumerate("ab"):
        if side == "a" and not two_sided:
            continue
        token_labels = sample[f"labels_{side}"]
        alignment = align_subwords(encoding, sequence_id, sample[f"text_{side}"], sample[f"tokens_{side}"])
        for i, token_indices in enumerate(alignment):
            subword_labels = [token_labels[j] for j in token_indices if token_labels[j] != -1]
            if subword_labels:
                labels[i] = float(max(subword_labels))
    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "labels": labels,
    }


def swap_sides(sample: dict) -> dict:
    return {
        "text_a": sample["text_b"], "tokens_a": sample["tokens_b"], "labels_a": sample["labels_b"],
        "text_b": sample["text_a"], "tokens_b": sample["tokens_a"], "labels_b": sample["labels_a"],
    }


def has_labels(labels) -> bool:
    """Whether a side contains at least one known token label."""
    return labels is not None and any(label != -1 for label in labels)


def load_training_data(path: Path, tokenizer, two_sided: bool = False, max_length: Optional[int] = None) -> Dataset:
    """
    Fully supervised pairs are used in both directions.
    Partially masked pairs contribute only their supervised direction (or one joint pair).
    Sides without labels are skipped (one-sided) or the whole pair is skipped (two-sided).
    """
    with open(path) as f:
        samples = [json.loads(line) for line in f]
    samples = samples + [
        swap_sides(sample) for sample in samples
        if not two_sided or (has_labels(sample["labels_a"]) and has_labels(sample["labels_b"]))
    ]
    if two_sided:
        samples = [
            sample for sample in samples
            if sample["labels_a"] is not None and sample["labels_b"] is not None
            and (has_labels(sample["labels_a"]) or has_labels(sample["labels_b"]))
        ]
    else:
        samples = [sample for sample in samples if has_labels(sample["labels_b"])]
    return Dataset.from_list([encode_sample(sample, tokenizer, two_sided, max_length) for sample in samples])


class DataCollator:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict:
        batch = self.tokenizer.pad(
            [{"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]} for feature in features],
            return_tensors="pt",
        )
        labels = torch.full(batch["input_ids"].shape, -100.0)
        for i, feature in enumerate(features):
            labels[i, :len(feature["labels"])] = torch.tensor(feature["labels"])
        batch["labels"] = labels
        return batch
