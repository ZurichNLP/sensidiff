"""
Table 11: One-sided vs. two-sided predictions
"""
from scripts.utils import ENCODERS, dsd_score, format_rows, swissgov_scores

MODELS = ["mmbert-small", "mmbert-base"]


def main():
    systems = [
        f"{model}{distillation}{sides}"
        for sides in ("", "_two_sided") for model in MODELS for distillation in ("", "_with_distillation")
    ]
    all_swissgov_scores = swissgov_scores(systems)
    rows = [
        (
            "– with prior distillation" if "distillation" in system else ENCODERS[system.removesuffix("_two_sided")],
            [dsd_score(system, "en_en"), dsd_score(system, "x-dsd"), all_swissgov_scores[system][None]],
        )
        for system in systems
    ]
    lines = format_rows(rows)

    print(r"\footnotesize")
    print(r"\begin{tabularx}{0.8\textwidth}{@{}lYYY@{}}")
    print(r"\toprule")
    print(r"\textbf{System} & \textbf{DSD (\textsc{en}--\textsc{en})} & \textbf{X-DSD Avg.} & \textbf{SwissGov Avg.} \\")
    print(r"\midrule")
    print(r"\textit{One-sided predictions} & & & \\[0.2em]")
    print(lines[0] + "\n" + lines[1] + "[0.2em]\n" + lines[2] + "\n" + lines[3] + "[0.4em]")
    print(r"\textit{Two-sided predictions} & & & \\[0.2em]")
    print(lines[4] + "\n" + lines[5] + "[0.2em]\n" + lines[6] + "\n" + lines[7])
    print(r"\bottomrule")
    print(r"\end{tabularx}")


if __name__ == "__main__":
    main()
