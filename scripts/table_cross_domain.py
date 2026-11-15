"""
Table 3: Cross-domain test results for mmBERT-base
"""
from scripts.utils import dsd_score, format_rows, swissgov_scores, wikimatrix_score

# Training setting -> system evaluated on the WikiMatrix validation set, on DSD/X-DSD, and on SwissGov-RSD
SYSTEMS = {
    "Fine-tuning on DSD/X-DSD (no distillation)": ("mmbert-base_from_dsd", "mmbert-base", "mmbert-base_from_dsd"),
    "Fine-tuning on SwissGov-RSD (no distillation)": ("mmbert-base_from_swissgov", "mmbert-base_from_swissgov", "mmbert-base"),
    "Distillation on Wikimatrix (no fine-tuning)": ("mmbert-base_distillation_only",) * 3,
    "Distillation on Wikimatrix + Fine-tuning on DSD/X-DSD": (
        "mmbert-base_with_distillation_from_dsd", "mmbert-base_with_distillation", "mmbert-base_with_distillation_from_dsd",
    ),
    "Distillation on Wikimatrix + Fine-tuning on SwissGov-RSD": (
        "mmbert-base_with_distillation_from_swissgov", "mmbert-base_with_distillation_from_swissgov", "mmbert-base_with_distillation",
    ),
}


def main():
    all_swissgov_scores = swissgov_scores([swissgov_system for _, _, swissgov_system in SYSTEMS.values()])
    rows = [
        (label, [wikimatrix_score(wikimatrix_system), dsd_score(dsd_system, "all"), all_swissgov_scores[swissgov_system][None]])
        for label, (wikimatrix_system, dsd_system, swissgov_system) in SYSTEMS.items()
    ]
    print(r"\footnotesize")
    print(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}")
    print(r"\toprule")
    print(r" & \multicolumn{3}{c}{\textbf{Evaluation data}} \\")
    print(r"\cmidrule(l){2-4}")
    print(r"\textbf{Training setting} & \textbf{Wikimatrix validation set} & \textbf{DSD/X-DSD} & \textbf{SwissGov-RSD} \\")
    print(r"\midrule")
    print("\n".join(format_rows(rows)))
    print(r"\bottomrule")
    print(r"\end{tabular*}")


if __name__ == "__main__":
    main()
