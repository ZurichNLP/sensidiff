"""
Table 10: Ablations of distillation epochs and fine-tuning languages
"""
from scripts.utils import ENCODERS, dsd_score, format_rows, swissgov_scores

MODELS = ["mmbert-small", "mmbert-base"]
ABLATIONS = {
    "_2epochs": "– Distillation for 2 epochs instead of 1 epoch",
    "_en_en_only": "– Fine-tuning on just DSD \\textsc{en}--\\textsc{en} (no cross-lingual training data)",
    "_all_languages": "– Fine-tuning on DSD/X-DSD training data in 44 languages",
}


def main():
    all_swissgov_scores = swissgov_scores([
        f"{model}{suffix}" for model in MODELS for suffix in ("", "_with_distillation", "_with_distillation_2epochs")
    ])

    def scores(system: str):
        swissgov_score = all_swissgov_scores[system][None] if system in all_swissgov_scores else None
        return [dsd_score(system, "en_en"), dsd_score(system, "x-dsd"), swissgov_score]

    print(r"\footnotesize")
    print(r"\begin{tabularx}{\textwidth}{@{}lYYY@{}}")
    print(r"\toprule")
    print(r"\textbf{System} & \textbf{DSD (\textsc{en}--\textsc{en})} & \textbf{X-DSD Avg.} & \textbf{SwissGov Avg.} \\")
    for model in MODELS:
        print(r"\midrule")
        rows = [(f"{ENCODERS[model]} with distillation (SensiDiff)", scores(f"{model}_with_distillation"))]
        rows += [(label, scores(f"{model}_with_distillation{suffix}")) for suffix, label in ABLATIONS.items()]
        rows += [(f"{ENCODERS[model]} without distillation (baseline)", scores(model))]
        rows += [(label, scores(f"{model}{suffix}")) for suffix, label in ABLATIONS.items() if suffix != "_2epochs"]
        lines = format_rows(rows)
        lines[3] += "[0.2em]"
        print("\n".join(lines))
    print(r"\bottomrule")
    print(r"\end{tabularx}")


if __name__ == "__main__":
    main()
