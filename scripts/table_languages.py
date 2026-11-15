"""
Table 6: Languages included in X-DSD
"""
import csv

from scripts.utils import ROOT


def main():
    print(r"\small")
    print(r"\begin{tabular}{@{}lllrr@{}}")
    print(r"\toprule")
    print(r"\textbf{Language} & \textbf{Language Code} & \textbf{Script} & \textbf{Resourcedness} & \textbf{Group} \\")
    print(r"\midrule")
    with open(ROOT / "data" / "languages.csv") as f:
        for row in csv.DictReader(f):
            code = row["code"].replace("_", "\\_")
            print(rf"{row['language']} & \textsc{{{code}}} & {row['script']} & {row['resourcedness']} & {row['group']} \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
