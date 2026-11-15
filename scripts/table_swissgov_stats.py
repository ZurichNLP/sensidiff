"""
Table 5: Statistics of the SwissGov-RSD splits
"""
from statistics import mean

from transformers import AutoTokenizer

from benchmarks.swissgov import LANGUAGES, SwissgovDataset


def main():
    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    dataset = SwissgovDataset()

    print(r"\small")
    print(r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}")
    print(r"\toprule")
    print(r" & \textbf{Documents} & \textbf{Tokens} & \textbf{Positive labels (\%)} \\")
    for split in ["validation", "test"]:
        print(r"\midrule")
        print(rf"\textit{{{split.capitalize()}}} \\")
        for language in LANGUAGES:
            samples = dataset.samples(split, language)
            num_subwords = [len(tokenizer(sample.text_b, add_special_tokens=False)["input_ids"]) for sample in samples]
            labels = [label for sample in samples for label in sample.labels_a + sample.labels_b if label != -1]
            positive_ratio = sum(label > 0 for label in labels) / len(labels)
            print(rf"\quad \textsc{{en}}--\textsc{{{language}}} & {len(samples)} & {mean(num_subwords):.1f} & {100 * positive_ratio:.1f} \\")
    print(r"\bottomrule")
    print(r"\end{tabular*}")


if __name__ == "__main__":
    main()
