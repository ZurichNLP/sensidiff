import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Optional

from benchmarks import dsd, swissgov
from benchmarks.bootstrap import Score, mean_score
from benchmarks.predictions import load_predictions

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = ROOT / "predictions"

LLMS = {
    "gemma-4-31b-it_minimal": "LLM (Gemma 4 31B IT; \\textit{minimal} reasoning)",
    "deepseek-v4-flash_high": "LLM (DeepSeek V4 Flash; \\textit{high} reasoning)",
    "gemini-3.6-flash_minimal": "LLM (Gemini 3.6 Flash; \\textit{minimal} reasoning)",
    "gemini-3.6-flash_high": "LLM (Gemini 3.6 Flash; \\textit{high} reasoning)",
    "gpt-5.6-terra_none": "LLM (GPT 5.6 Terra; \\textit{no} reasoning)",
    "gpt-5.6-terra_high": "LLM (GPT 5.6 Terra; \\textit{high} reasoning)",
}
TEACHER = "gpt-5.6-terra_none"
ENCODERS = {
    "xlm-r-base": "XLM-R-base",
    "mmbert-small": "mmBERT-small",
    "mmbert-base": "mmBERT-base",
}


@lru_cache(maxsize=None)
def _dsd_language_scores(system: str) -> dict[str, Score]:
    with open(RESULTS_DIR / "dsd" / f"{system}.json") as f:
        return {language: dsd.evaluate(sample_scores) for language, sample_scores in json.load(f).items()}


def dsd_score(system: str, group: str) -> Score:
    """
    :param group: "en_en" (= monolingual DSD), a language group of X-DSD ("HR", "LR" or "Zero-shot"),
      "x-dsd" (= all X-DSD languages), or "all"
    """
    scores = _dsd_language_scores(system)
    if group == dsd.ENGLISH:
        return scores[dsd.ENGLISH]
    languages = [
        language for language in dsd.LANGUAGES
        if group in ("x-dsd", "all", dsd.LANGUAGE_GROUPS[language])
    ]
    if group == "all":
        languages = [dsd.ENGLISH] + languages
    return mean_score([scores[language] for language in languages])


def wikimatrix_score(system: str) -> Score:
    with open(RESULTS_DIR / "wikimatrix" / f"{system}.json") as f:
        return dsd.evaluate(json.load(f))


def _swissgov_language_scores(system: str) -> dict[str, Score]:
    dataset = swissgov.SwissgovDataset()
    predictions = load_predictions(PREDICTIONS_DIR / "swissgov" / f"{system}.jsonl")
    return {
        language: swissgov.evaluate(dataset.samples("test", language), predictions)
        for language in swissgov.LANGUAGES
    }


def swissgov_scores(systems: list[str]) -> dict[str, dict[Optional[str], Score]]:
    """
    :return: For each system, the score per language and the mean score across languages (key: None)
    """
    with ProcessPoolExecutor() as executor:
        all_scores = dict(zip(systems, executor.map(_swissgov_language_scores, systems)))
    for scores in all_scores.values():
        scores[None] = mean_score(list(scores.values()))
    return all_scores


def format_score(score: Score) -> str:
    return f"{100 * score.value:.1f} $\\pm$ {100 * score.margin_of_error:.1f}"


def format_rows(rows: list[tuple[str, list[Optional[Score]]]]) -> list[str]:
    """
    Format a group of table rows and underline the best score of every column
    """
    lines = []
    for label, scores in rows:
        cells = []
        for i, score in enumerate(scores):
            if score is None:
                cells.append("--")
                continue
            best_value = max(round(100 * row_scores[i].value, 1) for _, row_scores in rows if row_scores[i] is not None)
            cell = format_score(score)
            cells.append(f"\\underline{{{cell}}}" if round(100 * score.value, 1) == best_value else cell)
        lines.append(" & ".join([label] + cells) + " \\\\")
    return lines
