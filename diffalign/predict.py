"""
Run DiffAlign (Vamvas & Sennrich, 2023) for one or more encoder layers.
Needs to be run in the environment of the SwissGov-RSD repository (see diffalign/diffalign.py).
"""
import argparse
from pathlib import Path
from typing import List

import jsonlines
import torch
import torch.nn.functional as F
from ctfalign.align import argmax_align
from ctfalign.encoders.huggingface import HFEncoder
from ctfalign.similarity import get_sim_matrix

from rsd.recognizers import DiffAlign
from rsd.recognizers.base import DifferenceRecognizer
from rsd.recognizers.utils import DifferenceSample


def _argmax_align(coarse):
    return argmax_align(coarse, drop_negative=False)


def _pyramid_mask_lenient2(sim: torch.Tensor, width: int, coarse_fn) -> torch.Tensor:
    """Coarse-to-fine masking with recovery+buffer: rescued cells (intersections of
    empty rows and empty columns) also receive a ±width buffer."""
    m, n = sim.shape
    block_h = max(m // 2, 1)
    block_w = max(n // 2, 1)
    while block_h >= 1 and block_w >= 1:
        n_blocks_h = (m + block_h - 1) // block_h
        n_blocks_w = (n + block_w - 1) // block_w
        coarse = F.avg_pool2d(
            sim[None, None].float(),
            kernel_size=(block_h, block_w),
            stride=(block_h, block_w),
            ceil_mode=True,
            count_include_pad=False,
        ).squeeze(0, 1)
        alignment = coarse_fn(coarse)
        if block_h == 1 and block_w == 1:
            return sim
        coarse_mask = torch.zeros(n_blocks_h, n_blocks_w, device=sim.device)
        for ci, cj in alignment:
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        # Recovery with buffer
        empty_rows = coarse_mask.sum(dim=1) == 0
        empty_cols = coarse_mask.sum(dim=0) == 0
        for ci, cj in (empty_rows[:, None] & empty_cols[None, :]).nonzero(as_tuple=False).tolist():
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        mask = F.interpolate(
            coarse_mask[None, None],
            size=(n_blocks_h * block_h, n_blocks_w * block_w),
            mode='nearest',
        ).squeeze(0, 1)[:m, :n]
        sim = sim * mask
        block_h = max(block_h // 2, 1)
        block_w = max(block_w // 2, 1)
    return sim


class DiffAlignCTFAlign(DifferenceRecognizer):
    """
    Argmax-based CTFAlign with recovery+buffer (pyramid_hard_lenient2).
    Coarse alignment, encoding and token-to-word mapping use the ctfalign package (each text encoded on its own,
    without padding and special tokens; long texts are chunked).
    label = 1 - max similarity within the CTFAlign mask, averaged per word.
    """

    coarse_fn = staticmethod(_argmax_align)

    def __init__(self, model_name_or_path: str, layer: int = -1, width: int = 8):  # 8 = ctfalign default k
        self.encoder = HFEncoder(model_name_or_path, layer=layer)
        self.width = width

    @property
    def layer(self) -> int:
        return self.encoder.layer

    @layer.setter
    def layer(self, layer: int):
        self.encoder.layer = layer

    def __str__(self):
        return f"{type(self).__name__}(model={self.encoder.model_name}, layer={self.layer}, width={self.width})"

    @staticmethod
    def _word_labels(token_labels: torch.Tensor, word_ids: List[int], num_words: int) -> List[float]:
        # Long-document chunking can make word_ids and tokens differ slightly in length; ctfalign truncates too
        n = min(len(word_ids), len(token_labels))
        sums = torch.zeros(num_words).index_add_(0, torch.tensor(word_ids[:n]), token_labels[:n])
        counts = torch.zeros(num_words).index_add_(0, torch.tensor(word_ids[:n]), torch.ones(n))
        # A word without tokens has no similarity within the mask, i.e. label 1
        return torch.where(counts > 0, sums / counts.clamp(min=1), torch.ones(num_words)).tolist()

    @torch.no_grad()
    def predict(self, a: str, b: str, **kwargs) -> DifferenceSample:
        encoded_a = self.encoder.encode(a)
        encoded_b = self.encoder.encode(b)
        sim = get_sim_matrix(encoded_a.embeddings.float(), encoded_b.embeddings.float()).clamp(min=0)
        masked = _pyramid_mask_lenient2(sim, self.width, self.coarse_fn)
        max_a = masked.max(dim=1).values
        max_b = masked.max(dim=0).values
        tokens_a, tokens_b = tuple(a.split()), tuple(b.split())
        return DifferenceSample(
            tokens_a=tokens_a,
            tokens_b=tokens_b,
            labels_a=tuple(self._word_labels(1 - max_a, encoded_a.word_ids, len(tokens_a))),
            labels_b=tuple(self._word_labels(1 - max_b, encoded_b.word_ids, len(tokens_b))),
        )


RECOGNIZERS = {"diffalign": DiffAlign, "ctfalign": DiffAlignCTFAlign}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=RECOGNIZERS, default="diffalign")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--input_path", type=Path, required=True, help="JSON lines with sample_id, text_a, text_b")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    with jsonlines.open(args.input_path) as f:
        samples = list(f)
    recognizer = RECOGNIZERS[args.method](args.model, layer=args.layers[0])
    for layer in args.layers:
        recognizer.layer = layer
        predictions = recognizer.predict_all(
            [sample["text_a"] for sample in samples],
            [sample["text_b"] for sample in samples],
        )
        with jsonlines.open(args.output_dir / f"{layer}.jsonl", "w") as f:
            for sample, prediction in zip(samples, predictions):
                f.write({
                    "sample_id": sample["sample_id"],
                    "labels_a": list(prediction.labels_a),
                    "labels_b": list(prediction.labels_b),
                })


if __name__ == "__main__":
    main()
