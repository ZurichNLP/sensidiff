# SensiDiff

Code for the paper "[SensiDiff: Distilling Structured Text Comparison into Encoder Models](https://arxiv.org/abs/2612.05725)".

## Installation

```bash
git clone --recurse-submodules <url>
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```


## Released models

The three released models are distilled on WikiMatrix and selected based on SwissGov validation data, without downstream fine-tuning:

- [SensiDiff-small](https://huggingface.co/ZurichNLP/sensidiff-small)
- [SensiDiff-base](https://huggingface.co/ZurichNLP/sensidiff-base)
- [SensiDiff-XLM-R-base](https://huggingface.co/ZurichNLP/sensidiff-xlm-r-base)

```python
from encoder.predict import Encoder

encoder = Encoder()  # Downloads ZurichNLP/sensidiff-base on first use
scores_a, scores_b = encoder.predict("He now works in London.", "Er lebt jetzt in Berlin.")
# scores_a ≈ [0.051, 0.061, 0.535, 0.184, 0.413]  # He now works in London .
# scores_b ≈ [0.040, 0.253, 0.055, 0.091, 0.437]  # Er lebt jetzt in Berlin .
```

## Reproducing the tables and figures

The commands print LaTeX code, based on the results stored in this repository:

- `results/dsd/` and `results/wikimatrix/`: sample-level F1 scores of every system
- `predictions/swissgov/`: token-level predictions of every system
- `results/validation_scores.csv`: validation scores for all learning rates and numbers of epochs
- `results/diffalign_layer_sweep.json`: validation scores of DiffAlign for all encoder layers

| Paper | Command |
| :-- | :-- |
| Table 1 (DSD/X-DSD) | `python -m scripts.table_dsd` |
| Table 2 (SwissGov-RSD) | `python -m scripts.table_swissgov` |
| Table 3 (cross-domain) | `python -m scripts.table_cross_domain` |
| Table 4 (latency) | see [below](#inference-latency) |
| Table 5 (SwissGov-RSD statistics) | `python -m scripts.table_swissgov_stats` |
| Table 6 (X-DSD languages) | `python -m scripts.table_languages` |
| Table 7 (WikiMatrix statistics) | `python -m scripts.table_wikimatrix_stats` |
| Table 9 (hyperparameters) | `python -m scripts.table_hyperparams` |
| Table 10 (ablations) | `python -m scripts.table_ablations` |
| Table 11 (one-sided vs. two-sided) | `python -m scripts.table_one_vs_two_sided` |
| Figure 2 (resourcedness) | `python -m scripts.figure_resource_distribution` |
| Figure 3 (CTFAlign-based DiffAlign layers) | `python -m scripts.figure_layer_search` |
| Prompts (Appendix E) | `python -m scripts.table_prompts {dsd,xdsd,wikimatrix}` |

## Regenerating the results

Predictions are written to `predictions/{dsd/<language>,swissgov,wikimatrix}/<system>.jsonl`.
For DSD/X-DSD and WikiMatrix, the sample-level scores in `results/` are then computed with:

```bash
python -m scripts.score_predictions <system> [<system> ...]
```

### Distillation data

The published annotations are used by default for distillation, evaluation, scoring, and dataset statistics. To regenerate annotations locally:

```bash
python -m data.filter_wikimatrix --input_dir <directory with WikiMatrix.*.tsv.gz>
python -m llm.run_annotate_wikimatrix --provider azure --model gpt-5.6-terra
```

API access is configured with the environment variables `AZURE_BASE_URL`, `AZURE_API_KEY`, `GEMINI_API_KEY` and `DEEPSEEK_API_KEY`.

Use `--wikimatrix_dir data/wikimatrix` with `encoder.run_experiment` to train on regenerated local annotations. In Python, `WikimatrixDataset(data_dir=Path("data/wikimatrix"))` selects local files instead of the published dataset.

### Encoders

```bash
python -m data.prepare_dsd --setting {en_de_fr_it,en_en_only,all_languages}
python -m data.prepare_swissgov
```

Training with hyperparameter search (`<model>` is `jhu-clsp/mmBERT-small`, `jhu-clsp/mmBERT-base` or `FacebookAI/xlm-roberta-base`; we used `--gradient_checkpointing` for the latter two):

```bash
python -m encoder.run_experiment --model <model> --benchmark {dsd,swissgov} --name <system>
```

| System | Additional arguments |
| --- | --- |
| `<model>` | |
| `<model>_with_distillation` | `--distillation_epochs 1` |
| `<model>_with_distillation_2epochs` | `--distillation_epochs 2` |
| `<model>_en_en_only` | `--dsd_setting en_en_only` |
| `<model>_with_distillation_en_en_only` | `--distillation_epochs 1 --dsd_setting en_en_only` |
| `<model>_all_languages` | `--dsd_setting all_languages` |
| `<model>_with_distillation_all_languages` | `--distillation_epochs 1 --dsd_setting all_languages` |
| `<model>_two_sided` | `--two_sided` |
| `<model>_with_distillation_two_sided` | `--distillation_epochs 1 --two_sided` |

The script prints the selected checkpoint, which is then used for the test predictions:

```bash
python -m encoder.predict <checkpoint> --name <system> --benchmarks {dsd,swissgov}
```

For the cross-domain evaluation, the checkpoints of mmBERT-base are applied to the other benchmarks:

```bash
python -m encoder.predict <DSD checkpoint> --name mmbert-base[_with_distillation]_from_dsd --benchmarks swissgov wikimatrix
python -m encoder.predict <SwissGov checkpoint> --name mmbert-base[_with_distillation]_from_swissgov --benchmarks dsd wikimatrix
python -m encoder.predict <distilled checkpoint selected for DSD> --name mmbert-base_distillation_only --benchmarks dsd wikimatrix
python -m encoder.predict ZurichNLP/sensidiff-base --name mmbert-base_distillation_only --benchmarks swissgov
```

### LLMs

```bash
python -m llm.run_benchmark {dsd,swissgov} --provider <provider> --model <model> [--reasoning_effort high] [--prompt <prompt>]
```

| System | Provider | Model |
| --- | --- | --- |
| `gemma-4-31b-it_minimal` | `google` | `gemma-4-31b-it` |
| `deepseek-v4-flash_high` | `deepseek` | `deepseek-v4-flash` |
| `gemini-3.6-flash_minimal` | `google` | `gemini-3.6-flash` |
| `gemini-3.6-flash_high` | `google` | `gemini-3.6-flash` |
| `gpt-5.6-terra_none` | `azure` | `gpt-5.6-terra` |
| `gpt-5.6-terra_high` | `azure` | `gpt-5.6-terra` |

### DiffAlign<sub>CTF</sub>

DiffAlign<sub>CTF</sub> is run with the code of the `SwissGov-RSD` submodule, which needs its own environment:

```bash
python -m venv SwissGov-RSD/.venv
SwissGov-RSD/.venv/bin/pip install -r SwissGov-RSD/requirements.txt ctfalign
python -m diffalign.run_layer_sweep
python -m diffalign.run_test
```

The CTFAlign-based variant of DiffAlign takes each token's maximum similarity only within the region that the coarse-to-fine masking of [CTFAlign](https://github.com/ZurichNLP/CTFAlign) keeps (recovery, buffer width 8); encoding and coarse alignment use the `ctfalign` package. Run it with `--method ctfalign`; layer scores go to `results/<method>-prompt_layer_sweep.json` and predictions to `predictions/*/<method>-prompt_qwen3-embedding-4b.jsonl`.

### Inference latency

```bash
python -m scripts.benchmark_latency encoder ZurichNLP/sensidiff-base
python -m scripts.benchmark_latency llm --provider <provider> --model <model> [--reasoning_effort high] [--prompt wikimatrix]
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Citation

```bibtex
@misc{vamvas-et-al-2026-sensidiff,
      title={SensiDiff: Distilling Structured Text Comparison into Encoder Models},
      author={Jannis Vamvas and Michelle Wastl and Rico Sennrich},
      year={2026},
      eprint={2612.05725},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.05725},
}
```
