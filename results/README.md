# Results

Scores from which the tables and figures of the paper are generated (see `scripts/`).
The SwissGov-RSD scores are not stored here: they are computed directly from the token-level predictions in `predictions/swissgov/`, since Spearman correlation is not defined per sample.

## Files

### `dsd/<system>.json`

Sample-level F1 scores on the test sets of DSD and X-DSD, written by `scripts/score_predictions.py`.

```
{"en_en": [[f1_a, f1_b], ...], "ar_eg": [[f1], ...], ...}
```

- Keys: `en_en` is the monolingual DSD; the other 54 keys are the X-DSD languages (see `data/languages.csv`).
- Values: one entry per test sample, ordered by sample ID (sorted as strings). Each entry lists the F1 of every English text of the sample: two for `en_en` (200 samples), one for X-DSD (400 samples per language, only the English side has gold labels).

### `wikimatrix/<system>.json`

Sample-level F1 scores against the teacher annotations on the WikiMatrix validation set (cross-domain evaluation, Table 3).

```
[[f1_a, f1_b], ...]
```

One entry per validation sample (1000 samples), in the order of `valid.jsonl`, with the F1 of both texts.

### `validation_scores.csv`

Validation scores of every hyperparameter setting that was tried (columns: `system`, `benchmark`, `learning_rate`, `epochs`, `score`), collected from the `validation_scores_<benchmark>.csv` files written by `encoder.run_experiment`.

- `benchmark`: `dsd` (score = F1, averaged over the fine-tuning languages and weighted by number of samples) or `swissgov` (score = Spearman correlation, averaged over the three language pairs).
- Systems ending in `_distillation_only[...]`: selection of the distillation learning rate. `epochs` is the number of distillation epochs, and the score is computed on the complete validation split of the benchmark, without fine-tuning.
- All other systems: selection of the fine-tuning learning rate and number of epochs, with the score computed on the dev split.

### `diffalign_layer_sweep.json`

Scores of DiffAlign for every layer of Qwen3-Embedding-4B on the English–German dev data, as reported in the paper (without an instruction prompt).

`<method>-prompt_layer_sweep.json` (`diffalign`, `ctfalign`) have the same format and are written by `diffalign.run_layer_sweep --method <method>`, which encodes with an instruction prompt.

```
{"swissgov": [spearman_layer_0, ..., spearman_layer_36], "dsd": [f1_layer_0, ..., f1_layer_36]}
```

Index 0 is the embedding layer.

## System names

| Name | Meaning |
| --- | --- |
| `<llm>_<reasoning effort>` | LLM with the given reasoning effort |
| `diffalign_qwen3-embedding-4b` | DiffAlign baseline |
| `diffalign-prompt_qwen3-embedding-4b`, `ctfalign-prompt_qwen3-embedding-4b` | DiffAlign / CTFAlign-based DiffAlign with an instruction prompt |
| `<encoder>` | Encoder fine-tuned on the benchmark, without distillation |
| `<encoder>_with_distillation` | Encoder distilled on WikiMatrix, then fine-tuned on the benchmark |
| `<encoder>_distillation_only` | Distilled encoder without fine-tuning |
| `..._2epochs` | Two distillation epochs instead of one |
| `..._en_en_only`, `..._all_languages` | Other sets of DSD/X-DSD fine-tuning languages (default: English, German, French, Italian) |
| `..._two_sided` | Two-sided instead of one-sided prediction |
| `..._from_dsd`, `..._from_swissgov` | Encoder fine-tuned on the named benchmark and evaluated on another one (cross-domain evaluation) |

A name without a `_from_...` suffix refers to the checkpoint that was fine-tuned for the benchmark at hand. For example, `dsd/mmbert-base.json` and `predictions/swissgov/mmbert-base.jsonl` come from two different checkpoints.
