"""
Figure 2: Distribution of the level of resourcedness of the languages covered in X-DSD
"""
import csv
from collections import Counter

import matplotlib.pyplot as plt

from scripts.utils import ROOT


def main():
    with open(ROOT / "data" / "languages.csv") as f:
        counts = Counter(int(row["resourcedness"]) for row in csv.DictReader(f))
    print(sorted(counts.items()))
    levels = range(6)
    figure, axis = plt.subplots(figsize=(5, 2.6))
    axis.bar(levels, [counts[level] for level in levels])
    axis.set_xlabel("Language resourcedness")
    axis.set_ylabel("Number of languages")
    axis.grid(True, axis="y")
    axis.set_axisbelow(True)
    (ROOT / "figures").mkdir(exist_ok=True)
    figure.savefig(ROOT / "figures" / "resource-distribution.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
