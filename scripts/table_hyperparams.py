"""
Table 9: Selected fine-tuning hyperparameters and validation scores
"""
import csv

from scripts.utils import ENCODERS, RESULTS_DIR

BENCHMARKS = {"dsd": "DSD/X-DSD", "swissgov": "SwissGov-RSD"}


def main():
    with open(RESULTS_DIR / "validation_scores.csv") as f:
        rows = list(csv.DictReader(f))

    def print_rows(suffix: str):
        for benchmark, benchmark_label in BENCHMARKS.items():
            for system, system_label in ENCODERS.items():
                candidates = [row for row in rows if row["system"] == system + suffix and row["benchmark"] == benchmark]
                if not candidates:
                    continue
                best = max(candidates, key=lambda row: float(row["score"]))
                mantissa, exponent = best["learning_rate"].split("e")
                learning_rate = f"${mantissa}\\!\\times\\!10^{{{exponent}}}$"
                print(f"{system_label} & {benchmark_label} & {learning_rate} & {best['epochs']} & {100 * float(best['score']):.1f} \\\\")

    print(r"\footnotesize")
    print(r"\begin{tabularx}{0.8\textwidth}{@{}Xlcrr@{}}")
    print(r"\toprule")
    print(r"\textbf{Model} & \textbf{Target} & \textbf{Learning rate} & \textbf{Epochs} & \textbf{Validation score} \\")
    print(r"\midrule")
    print(r"\textit{Without distillation} & & & &  \\[0.2em]")
    print_rows("")
    print(r"\midrule")
    print(r"\textit{With prior distillation} & & & &  \\[0.2em]")
    print_rows("_with_distillation")
    print(r"\bottomrule")
    print(r"\end{tabularx}")

    print()
    print("% Selected learning rates for distillation:")
    for row in rows:
        if row["system"].endswith("_distillation_only"):
            candidates = [r for r in rows if (r["system"], r["benchmark"]) == (row["system"], row["benchmark"])]
            if row == max(candidates, key=lambda r: float(r["score"])):
                print(f"% {row['system']}, {row['benchmark']}: {row['learning_rate']}")


if __name__ == "__main__":
    main()
