"""
Table 2: Test results on SwissGov-RSD
"""
from benchmarks import swissgov
from benchmarks.bootstrap import is_significant
from scripts.utils import ENCODERS, LLMS, TEACHER, format_rows, swissgov_scores

COLUMNS = swissgov.LANGUAGES + [None]  # None = mean across languages
ENCODER_SYSTEMS = ["mmbert-small", "mmbert-base"]


def main():
    distilled_systems = [f"{system}_with_distillation" for system in ENCODER_SYSTEMS]
    all_scores = swissgov_scores(["ctfalign-prompt_qwen3-embedding-4b"] + list(LLMS) + ENCODER_SYSTEMS + distilled_systems)

    def scores(system: str):
        return [all_scores[system][column] for column in COLUMNS]

    unsupervised_rows = [(r"DiffAlign\textsubscript{CTF} (Qwen3-Embedding-4B)", scores("ctfalign-prompt_qwen3-embedding-4b"))]
    unsupervised_rows += [(label.replace("\\textit{", "").replace("}", ""), scores(system)) for system, label in LLMS.items()]
    encoder_rows = []
    for system in ENCODER_SYSTEMS:
        encoder_rows.append((ENCODERS[system], scores(system)))
        encoder_rows.append(("– with prior distillation", scores(f"{system}_with_distillation")))

    print(r"\footnotesize")
    print(r"\begin{tabularx}{\textwidth}{lYYYY}")
    print(r"\toprule")
    print(r"\textbf{System} & \textbf{\textsc{en}--\textsc{de}} & \textbf{\textsc{en}--\textsc{fr}} & \textbf{\textsc{en}--\textsc{it}} & \textbf{Mean} \\")
    print(r"\midrule")
    print(r"\textit{Unsupervised approaches} & & & & \\[0.2em]")
    for system, line in zip(["diffalign"] + list(LLMS), format_rows(unsupervised_rows)):
        if system == TEACHER:
            print(r"\rowcolor{whitesmoke}")
        print(line + ("[0.2em]" if system == "diffalign" else ""))
    print(r"\midrule")
    print(r"\textit{Fine-tuned on SwissGov-RSD training data} & & & & \\[0.2em]")
    for (label, _), line in zip(encoder_rows, format_rows(encoder_rows)):
        if label.startswith("–"):
            print(r"\rowcolor{lightblue}")
        print(line)
    print(r"\bottomrule")
    print(r"\end{tabularx}")

    print()
    print("% Paired bootstrap tests (with vs. without distillation):")
    for i in range(0, len(encoder_rows), 2):
        (label, baseline_scores), (_, distilled_scores) = encoder_rows[i:i + 2]
        for column, baseline, distilled in zip(COLUMNS, baseline_scores, distilled_scores):
            significance = "significant" if is_significant(baseline, distilled) else "not significant"
            print(f"% {label}, {column or 'mean'}: {100 * (distilled.value - baseline.value):+.1f} ({significance})")


if __name__ == "__main__":
    main()
