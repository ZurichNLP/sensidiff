"""
Train an encoder with a token regression head. Used for both distillation and fine-tuning.
"""
import argparse
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from encoder.data import DataCollator, load_training_data


class TokenRegressionTrainer(Trainer):
    """
    Uses binary cross-entropy instead of the token classification loss
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[labels != -100], labels[labels != -100])
        return (loss, outputs) if return_outputs else loss


class SaveAtEpochsCallback(TrainerCallback):

    def __init__(self, epochs: list[int]):
        self.epochs = epochs

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = round(state.epoch) in self.epochs


def train(
        model_name_or_path: str,
        train_path: Path,
        output_dir: Path,
        learning_rate: float,
        num_epochs: int,
        save_epochs: Optional[list[int]] = None,
        two_sided: bool = False,
        max_length: Optional[int] = None,
        gradient_checkpointing: bool = False,
):
    """
    :param save_epochs: Epochs after which a checkpoint is saved to output_dir/checkpoint-{step}. Default: last epoch
    :param two_sided: Predict labels for both texts of a pair at once
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForTokenClassification.from_pretrained(model_name_or_path, num_labels=1)
    model.config.pair_supervision = "joint" if two_sided else "one_sided"
    train_dataset = load_training_data(train_path, tokenizer, two_sided, max_length)

    trainer = TokenRegressionTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir),
            learning_rate=learning_rate,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=32,
            weight_decay=0.01,
            warmup_ratio=0.06,
            bf16=torch.cuda.is_available(),
            train_sampling_strategy="group_by_length",
            gradient_checkpointing=gradient_checkpointing,
            save_strategy="no",
            save_only_model=True,
            logging_steps=25,
            report_to="none",
        ),
        train_dataset=train_dataset,
        data_collator=DataCollator(tokenizer),
        processing_class=tokenizer,
        callbacks=[SaveAtEpochsCallback(save_epochs or [num_epochs])],
    )
    trainer.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--train_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--num_epochs", type=int, required=True)
    parser.add_argument("--save_epochs", type=int, nargs="+")
    parser.add_argument("--two_sided", action="store_true")
    parser.add_argument("--max_length", type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
