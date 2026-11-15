"""
Train an encoder for a benchmark: optional distillation on WikiMatrix, followed by fine-tuning on the benchmark's
training data. Learning rate and number of epochs are selected on validation data.
"""
import argparse
import csv
from pathlib import Path
from typing import Optional

from benchmarks import dsd, swissgov, wikimatrix
from benchmarks.swissgov import SwissgovDataset
from data.prepare_dsd import SETTINGS as DSD_SETTINGS
from encoder.predict import Encoder, predict_dsd, predict_swissgov
from encoder.train import train

ROOT = Path(__file__).parent.parent
LEARNING_RATES = ["2e-5", "3e-5", "4e-5", "5e-5"]
FINETUNING_EPOCHS = [1, 2, 3, 5, 10, 15, 20]
DISTILLATION_MAX_LENGTH = 512


def validate(checkpoint: Path, benchmark: str, split: str, languages: Optional[list[str]] = None) -> float:
    """
    :param split: Distilled checkpoints are selected on the complete validation split of the benchmark,
      fine-tuned checkpoints on the dev split (since the rest of the validation split is used for fine-tuning)
    :param languages: DSD/X-DSD only
    """
    encoder = Encoder(str(checkpoint))
    if benchmark == "swissgov":
        dataset = SwissgovDataset()
        predictions = predict_swissgov(encoder, split)
        scores = [swissgov.evaluate(dataset.samples(split, language), predictions, 0) for language in swissgov.LANGUAGES]
        return sum(score.value for score in scores) / len(scores)
    sample_scores = []
    for language in languages:
        samples = dsd.DSDDataset(language).samples(split)
        sample_scores.append(dsd.score_samples(samples, predict_dsd(encoder, language, split)))
    # Mean F1 of the languages, weighted by number of samples
    return sum(dsd.mean_f1(scores) * len(scores) for scores in sample_scores) / sum(map(len, sample_scores))


def run(
        model: str,
        train_path: Path,
        output_dir: Path,
        epochs: list[int],
        benchmark: str,
        validation_split: str,
        validation_languages: Optional[list[str]] = None,
        **train_kwargs,
) -> Path:
    """
    :return: The checkpoint with the best validation score across learning rates and epochs
    """
    scores = {}
    rows = []
    for learning_rate in LEARNING_RATES:
        run_dir = output_dir / f"lr{learning_rate}"
        if not run_dir.exists():
            train(model, train_path, run_dir, float(learning_rate), max(epochs), epochs, **train_kwargs)
        checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
        for num_epochs, checkpoint in zip(epochs, checkpoints, strict=True):
            scores[checkpoint] = validate(checkpoint, benchmark, validation_split, validation_languages)
            rows.append([output_dir.name, benchmark, learning_rate, num_epochs, scores[checkpoint]])
    with open(output_dir / f"validation_scores_{benchmark}.csv", "w") as f:
        csv.writer(f).writerows([["system", "benchmark", "learning_rate", "epochs", "score"]] + rows)
    return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="E.g., jhu-clsp/mmBERT-small")
    parser.add_argument("--benchmark", choices=["dsd", "swissgov"], required=True)
    parser.add_argument("--name", required=True, help="Name of the fine-tuned system")
    parser.add_argument("--distillation_epochs", type=int, default=0, help="0 = no distillation")
    parser.add_argument("--dsd_setting", choices=DSD_SETTINGS, default="en_de_fr_it", help="Fine-tuning languages")
    parser.add_argument("--two_sided", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--wikimatrix_dir", type=Path, help="Local distillation data; defaults to Hugging Face")
    args = parser.parse_args()
    train_kwargs = dict(two_sided=args.two_sided, gradient_checkpointing=args.gradient_checkpointing)

    model = args.model
    if args.distillation_epochs:
        # Shared between the benchmarks
        distillation_name = f"{Path(args.model).name}_distillation_{args.distillation_epochs}epochs"
        if args.two_sided:
            distillation_name += "_two_sided"
        model = run(
            model,
            train_path=wikimatrix.data_path("train", args.wikimatrix_dir),
            output_dir=args.output_dir / distillation_name,
            epochs=[args.distillation_epochs],
            benchmark=args.benchmark,
            validation_split="validation",
            validation_languages=DSD_SETTINGS["en_de_fr_it"],
            max_length=DISTILLATION_MAX_LENGTH,
            **train_kwargs,
        )
        print(f"Selected distilled checkpoint: {model}")

    if args.benchmark == "swissgov":
        train_path = ROOT / "data" / "swissgov" / "train.jsonl"
    else:
        train_path = ROOT / "data" / "dsd" / f"{args.dsd_setting}.jsonl"
    checkpoint = run(
        str(model),
        train_path=train_path,
        output_dir=args.output_dir / args.name,
        epochs=FINETUNING_EPOCHS,
        benchmark=args.benchmark,
        validation_split="dev",
        validation_languages=DSD_SETTINGS[args.dsd_setting],
        **train_kwargs,
    )
    print(f"Selected fine-tuned checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
