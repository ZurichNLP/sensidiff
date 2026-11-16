"""
Run DiffAlign (Vamvas & Sennrich, 2023), or its CTFAlign-based variant, for one or more encoder layers.

Each text is encoded on its own (no padding) with the model's instruction prompt, in one forward pass that yields
all layers. Only the hidden states of the text's own tokens are used: prompt and special tokens are dropped
(same convention as fgtcb's embed.py).
Needs to be run in the environment of the SwissGov-RSD repository (see diffalign/diffalign.py).
"""
import argparse
import re
from pathlib import Path

import jsonlines
import torch
import torch.nn.functional as F
from ctfalign.align import argmax_align
from ctfalign.similarity import get_sim_matrix
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Bitext-mining instruction in Qwen3-Embedding's "Instruct: ...\nQuery:" format (as in fgtcb)
PROMPT = "Instruct: Retrieve parallel sentences\nQuery:"
CTFALIGN_WIDTH = 8  # ctfalign default k


class Encoder:

    def __init__(self, model_name: str, prompt: str = PROMPT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.prompt = prompt
        self.max_length = self.model.config.max_position_embeddings
        # Leading/trailing special tokens, as the tokenizer adds them (Qwen3-Embedding: none / <|endoftext|>)
        encoding = self.tokenizer("a", return_special_tokens_mask=True)
        mask = encoding["special_tokens_mask"]
        first, last = mask.index(0), len(mask) - mask[::-1].index(0)
        self.lead, self.trail = encoding["input_ids"][:first], encoding["input_ids"][last:]

    @torch.no_grad()
    def encode(self, text: str) -> tuple[torch.Tensor, list[list[int]]]:
        """
        :return: hidden states [num_layers + 1, num_text_tokens, dim] of the text's own tokens (layer 0 = embeddings),
          and for each whitespace-separated word the indices of the tokens that overlap it
        """
        prompt_length = len(self.prompt)
        # Prompt and text are tokenized together, so that the text's first token can merge as it would in context
        encoding = self.tokenizer(self.prompt + text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = encoding["input_ids"], encoding["offset_mapping"]
        num_prefix = 0  # Tokens that end inside the prompt
        while num_prefix < len(ids) and offsets[num_prefix][1] <= prompt_length:
            num_prefix += 1
        input_ids = self.lead + ids + self.trail
        assert len(input_ids) <= self.max_length, f"Text too long for the model ({len(input_ids)} tokens)"
        output = self.model(input_ids=torch.tensor([input_ids], device=self.device), output_hidden_states=True)
        start = len(self.lead) + num_prefix
        hidden_states = torch.stack(output.hidden_states)[:, 0, start:len(self.lead) + len(ids)]

        word_of_char = [None] * len(text)
        words = list(re.finditer(r"\S+", text))
        for word_index, word in enumerate(words):
            word_of_char[word.start():word.end()] = [word_index] * (word.end() - word.start())
        tokens_by_word = [[] for _ in words]
        for token_index, (token_start, token_end) in enumerate(offsets[num_prefix:]):
            token_start, token_end = max(token_start - prompt_length, 0), token_end - prompt_length
            for word_index in sorted({word_of_char[c] for c in range(token_start, token_end)} - {None}):
                tokens_by_word[word_index].append(token_index)
        assert all(tokens_by_word), "Word without tokens"
        return hidden_states, tokens_by_word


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


def diffalign(sim: torch.Tensor) -> torch.Tensor:
    """DiffAlign: each token is compared to its most similar token on the other side"""
    return sim


def ctfalign(sim: torch.Tensor) -> torch.Tensor:
    """Argmax-based CTFAlign with recovery+buffer (pyramid_hard_lenient2): max similarity within the CTFAlign mask"""
    return _pyramid_mask_lenient2(sim.clamp(min=0), CTFALIGN_WIDTH, _argmax_align)


METHODS = {"diffalign": diffalign, "ctfalign": ctfalign}


def word_labels(token_labels: torch.Tensor, tokens_by_word: list[list[int]]) -> list[float]:
    return [token_labels[tokens].mean().item() for tokens in tokens_by_word]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=METHODS, default="diffalign")
    parser.add_argument("--layers", type=int, nargs="+", required=True, help="0 is the embedding layer")
    parser.add_argument("--input_path", type=Path, required=True, help="JSON lines with sample_id, text_a, text_b")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    with jsonlines.open(args.input_path) as f:
        samples = list(f)
    encoder = Encoder(args.model)
    writers = {layer: jsonlines.open(args.output_dir / f"{layer}.jsonl", "w") for layer in args.layers}
    for sample in tqdm(samples):
        hidden_states_a, tokens_by_word_a = encoder.encode(sample["text_a"])
        hidden_states_b, tokens_by_word_b = encoder.encode(sample["text_b"])
        for layer, writer in writers.items():
            sim = get_sim_matrix(hidden_states_a[layer].float(), hidden_states_b[layer].float())
            sim = METHODS[args.method](sim)
            writer.write({
                "sample_id": sample["sample_id"],
                "labels_a": word_labels(1 - sim.max(dim=1).values, tokens_by_word_a),
                "labels_b": word_labels(1 - sim.max(dim=0).values, tokens_by_word_b),
            })
    for writer in writers.values():
        writer.close()


if __name__ == "__main__":
    main()
