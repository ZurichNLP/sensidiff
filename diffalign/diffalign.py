import os
import subprocess
import tempfile
from pathlib import Path

import jsonlines

from benchmarks.predictions import Predictions, load_predictions

ROOT = Path(__file__).parent.parent
SWISSGOV_RSD_DIR = ROOT / "SwissGov-RSD"  # Git submodule of the original DiffAlign implementation
SWISSGOV_RSD_PYTHON = SWISSGOV_RSD_DIR / ".venv" / "bin" / "python"  # Has the requirements of the submodule and ctfalign installed

MODEL = "Qwen/Qwen3-Embedding-4B"
NUM_LAYERS = 36
METHODS = ["diffalign", "ctfalign"]  # see predict.py


def system_name(method: str) -> str:
    return f"{method}-prompt_qwen3-embedding-4b"  # "-prompt": keeps the paper's prompt-free DiffAlign files


def predict(samples: list, layers: list[int], method: str = "diffalign") -> dict[int, Predictions]:
    """
    :param samples: Benchmark samples, which are compared based on their whitespace-separated tokens
    :param layers: 0 is the embedding layer
    :param method: one of METHODS
    """
    with tempfile.TemporaryDirectory() as temporary_dir:
        input_path = Path(temporary_dir) / "input.jsonl"
        with jsonlines.open(input_path, "w") as f:
            for sample in samples:
                f.write({
                    "sample_id": sample.id,
                    "text_a": " ".join(sample.tokens_a),
                    "text_b": " ".join(sample.tokens_b),
                })
        subprocess.run(
            [
                str(SWISSGOV_RSD_PYTHON), str(Path(__file__).parent / "predict.py"),
                "--model", MODEL,
                "--method", method,
                "--layers", *map(str, layers),
                "--input_path", str(input_path),
                "--output_dir", temporary_dir,
            ],
            cwd=SWISSGOV_RSD_DIR,
            env={**os.environ, "PYTHONPATH": str(SWISSGOV_RSD_DIR)},
            check=True,
        )
        return {layer: load_predictions(Path(temporary_dir) / f"{layer}.jsonl") for layer in layers}
