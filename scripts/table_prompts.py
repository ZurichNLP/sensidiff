"""
Appendix E: LLM prompts
"""
import argparse
import re

from llm.client import PROMPTS_DIR

LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def to_latex(line: str) -> str:
    parts = re.split(r"\{(text_[ab])\}", line)  # Odd parts are placeholders
    return "".join(
        "\\promptvar{" + part.replace("_", "\\_") + "}" if i % 2 else "".join(LATEX_ESCAPES.get(c, c) for c in part)
        for i, part in enumerate(parts)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", choices=["dsd", "xdsd", "wikimatrix"])
    args = parser.parse_args()

    prompt_template = (PROMPTS_DIR / f"{args.prompt}.txt").read_text()
    paragraphs = ["\\\\\n".join(map(to_latex, paragraph.split("\n"))) for paragraph in prompt_template.strip("\n").split("\n\n")]
    print(r"\begin{promptbox}")
    print("\n\n".join(paragraphs))
    print(r"\end{promptbox}")


if __name__ == "__main__":
    main()
