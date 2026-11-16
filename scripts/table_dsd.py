"""
Table 1: Test results on DSD and X-DSD
"""
from benchmarks.bootstrap import is_significant
from scripts.utils import ENCODERS, LLMS, TEACHER, dsd_score, format_rows

COLUMNS = ["en_en", "HR", "LR", "Zero-shot", "all"]


def scores(system: str):
    return [dsd_score(system, column) for column in COLUMNS]


def main():
    unsupervised_rows = [(r"DiffAlign\textsubscript{CTF} (Qwen3-Embedding-4B)", scores("ctfalign-prompt_qwen3-embedding-4b"))]
    unsupervised_rows += [(label, scores(system)) for system, label in LLMS.items()]
    encoder_rows = []
    for system, label in ENCODERS.items():
        encoder_rows.append((label, scores(system)))
        encoder_rows.append(("– with prior distillation", scores(f"{system}_with_distillation")))

    print(r"\footnotesize")
    print(r"\begin{tabularx}{\textwidth}{lYYYYY}")
    print(r"\toprule")
    print(r" & \multicolumn{1}{>{\centering\arraybackslash}Y}{\textbf{Monolingual}} & \multicolumn{3}{c}{\textbf{Cross-lingual (\textsc{en}--\textsc{xx})}} & \\")
    print(r"\cmidrule(lr){2-2} \cmidrule(lr){3-5}")
    print(r"\textbf{System} & \textbf{\textsc{en}--\textsc{en}} & \textbf{HR Lang.} & \textbf{LR Lang.} & \textbf{Zero-shot} & \textbf{Mean} \\")
    print(r"\midrule")
    print(r"\textit{Unsupervised approaches} & & & & & \\[0.2em]")
    for system, line in zip(["diffalign"] + list(LLMS), format_rows(unsupervised_rows)):
        if system == TEACHER:
            print(r"\rowcolor{whitesmoke}")
        print(line + ("[0.2em]" if system == "diffalign" else ""))
    print(r"\midrule")
    print(r"\textit{Fine-tuned on \textsc{en}--\{\textsc{en},\textsc{de},\textsc{fr},\textsc{it}\}} & & & & & \\[0.2em]")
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
            print(f"% {label}, {column}: {100 * (distilled.value - baseline.value):+.1f} ({significance})")


if __name__ == "__main__":
    main()
