"""
Utilities for converting LLM responses in the span-marking format into token-level labels.

An LLM is prompted to copy a text and to surround the spans that are dissimilar to the other text with {{ }}.
This module tokenizes the original text and maps the marked spans in the LLM response back onto its tokens,
so that LLM predictions have the same format (one label per token) as the predictions of the encoders.
"""
import re
from functools import lru_cache
from typing import Callable, Optional

from sacrebleu.metrics import BLEU
from tokenizers.pre_tokenizers import Whitespace

SPAN_PATTERN = re.compile(r"\{\{(.*?)\}\}")
ATTACHED_PUNCTUATION_PATTERN = re.compile(r"""([,.;:!?()\[\]{}'"\-_/\\|@#$%^&*+=<>~`])""")
WHITESPACE_PRE_TOKENIZER = Whitespace()
SACREBLEU_LANGUAGES = ("zh", "ja", "ko")

Tokenizer = Callable[[str], tuple[str, ...]]


@lru_cache
def _sacrebleu_tokenizer(language: str):
    return BLEU(trg_lang=language).tokenizer


def tokenize(text: str, language: Optional[str] = None) -> tuple[str, ...]:
    """
    Split on whitespace and punctuation; use sacreBLEU's tokenizers for Chinese, Japanese and Korean
    """
    if language in SACREBLEU_LANGUAGES:
        return tuple(_sacrebleu_tokenizer(language)(text).split())
    text = text.replace(", ", " , ").replace(". ", " . ").replace(";", " ; ").replace(":", " : ")
    tokens = []
    for token in text.split():
        tokens += [part for part in ATTACHED_PUNCTUATION_PATTERN.split(token) if part]
    return tuple(tokens)


def tokenize_dsd(text: str) -> tuple[str, ...]:
    """
    Tokenization of the DSD benchmark
    """
    return tuple(token for token, _ in WHITESPACE_PRE_TOKENIZER.pre_tokenize_str(text))


def is_pass(response: str) -> bool:
    return response.strip().strip("\"'").strip().casefold() == "pass"


def extract_labels(text: str, marked_text: Optional[str], tokenize: Tokenizer = tokenize) -> tuple[int, ...]:
    """
    :param text: The original text
    :param marked_text: The response of the LLM: a copy of the text where dissimilar spans are marked with {{ }}
    :return: A binary label for each token of the original text. If the LLM did not reproduce the tokens of the
      original text, all labels are 0.
    """
    tokens = tokenize(text)
    no_labels = (0,) * len(tokens)
    if marked_text is None or is_pass(marked_text):
        return no_labels

    unmarked_text = ""
    marked_ranges = []
    position = 0
    for match in SPAN_PATTERN.finditer(marked_text):
        unmarked_text += marked_text[position:match.start()]
        marked_ranges.append((len(unmarked_text), len(unmarked_text) + len(match.group(1))))
        unmarked_text += match.group(1)
        position = match.end()
    unmarked_text += marked_text[position:]

    unmarked_tokens = tokenize(unmarked_text)
    if len(unmarked_tokens) != len(tokens):
        return no_labels

    labels = []
    position = 0
    for token in unmarked_tokens:
        start = unmarked_text.find(token, position)
        if start < 0:
            return no_labels
        position = start + len(token)
        labels.append(int(any(start < range_end and position > range_start for range_start, range_end in marked_ranges)))
    return tuple(labels)
