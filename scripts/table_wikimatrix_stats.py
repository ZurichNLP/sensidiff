"""
Table 7: Statistics of the WikiMatrix distillation data
"""
from statistics import mean

from transformers import AutoTokenizer

from benchmarks.wikimatrix import WikimatrixDataset

# Language code -> (name, family)
LANGUAGES = {
    "ar": ("Arabic", "Arabic"), "bg": ("Bulgarian", "Slavic"), "bn": ("Bengali", "Indo-Aryan"),
    "ca": ("Catalan", "Romance"), "cs": ("Czech", "Slavic"), "da": ("Danish", "Germanic"),
    "de": ("German", "Germanic"), "el": ("Greek", "Hellenic"), "es": ("Spanish", "Romance"),
    "fa": ("Farsi", "Iranian"), "fi": ("Finnish", "Uralic"), "fr": ("French", "Romance"),
    "he": ("Hebrew", "Semitic"), "hi": ("Hindi", "Indo-Aryan"), "hr": ("Croatian", "Slavic"),
    "hu": ("Hungarian", "Uralic"), "id": ("Indonesian", "Malayo-Polynesian"), "it": ("Italian", "Romance"),
    "ja": ("Japanese", "Japonic"), "ko": ("Korean", "Koreanic"), "lt": ("Lithuanian", "Baltic"),
    "ml": ("Malayalam", "Dravidian"), "mr": ("Marathi", "Indo-Aryan"), "nl": ("Dutch", "Germanic"),
    "no": ("Norwegian", "Germanic"), "pa": ("Punjabi", "Indo-Aryan"), "pl": ("Polish", "Slavic"),
    "pt": ("Portuguese", "Romance"), "ro": ("Romanian", "Romance"), "ru": ("Russian", "Slavic"),
    "sk": ("Slovak", "Slavic"), "sl": ("Slovenian", "Slavic"), "sr": ("Serbian", "Slavic"),
    "sv": ("Swedish", "Germanic"), "sw": ("Swahili", "Niger-Congo"), "ta": ("Tamil", "Dravidian"),
    "te": ("Telugu", "Dravidian"), "tr": ("Turkish", "Turkic"), "uk": ("Ukrainian", "Slavic"),
    "ur": ("Urdu", "Indo-Aryan"), "vi": ("Vietnamese", "Vietic"), "zh": ("Chinese", "Chinese"),
}


def format_count(count: int) -> str:
    return f"{count:,}".replace(",", "{,}")


def main():
    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    dataset = WikimatrixDataset()
    # Only count pairs that have labels for at least one side
    samples = [
        sample for sample in dataset.samples("train") + dataset.samples("valid")
        if sample.labels_a is not None or sample.labels_b is not None
    ]

    print(r"\small")
    print(r"\begin{tabular}{@{}lllrrrr@{}}")
    print(r"\toprule")
    print(r"\textbf{Language} & \textbf{Code} & \textbf{Family} & \textbf{Pairs} & \textbf{Avg.\ Wikimatrix score} & \textbf{Tokens} & \textbf{Positive labels (\%)} \\")
    print(r"\midrule")
    for language, (name, family) in LANGUAGES.items():
        language_samples = [sample for sample in samples if sample.lang_a == language]
        num_subwords = sum(
            len(tokenizer(" ".join(sample.tokens_a), add_special_tokens=False)["input_ids"])
            for sample in language_samples
        )
        labels = [label for sample in language_samples for label in (sample.labels_a or ()) + (sample.labels_b or ())]
        print(
            rf"{name} & \textsc{{{language}}} & {family} & {format_count(len(language_samples))} & "
            rf"{mean(sample.wikimatrix_score for sample in language_samples):.2f} & {format_count(num_subwords)} & "
            rf"{100 * sum(label > 0 for label in labels) / len(labels):.1f} \\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
