"""
Table 4: Inference latency for a bidirectional prediction on a SwissGov-RSD document pair
"""
import argparse
import time
from statistics import mean

from benchmarks.swissgov import SwissgovDataset
from llm.client import PROVIDERS

SAMPLE_ID = "admin_de_44"  # Has the median length among the English–German document pairs of the validation split
NUM_REPEATS = 3


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="system", required=True)
    encoder_parser = subparsers.add_parser("encoder")
    encoder_parser.add_argument("model_name_or_path")
    llm_parser = subparsers.add_parser("llm")
    llm_parser.add_argument("--provider", choices=PROVIDERS, required=True)
    llm_parser.add_argument("--model", required=True)
    llm_parser.add_argument("--reasoning_effort")
    llm_parser.add_argument("--prompt", default="swissgov")
    args = parser.parse_args()

    sample, = [sample for sample in SwissgovDataset().samples("validation") if sample.id == SAMPLE_ID]

    if args.system == "encoder":
        from encoder.predict import Encoder
        encoder = Encoder(args.model_name_or_path)

        def predict():
            encoder.predict(sample.text_a, sample.text_b, sample.tokens_a, sample.tokens_b)
    else:
        from llm.client import LLMClient
        client = LLMClient(args.provider, args.model, args.prompt, args.reasoning_effort, use_cache=False)

        def predict():
            client.mark(sample.text_a, sample.text_b)
            client.mark(sample.text_b, sample.text_a)

    predict()  # Warm-up
    durations = []
    for _ in range(NUM_REPEATS):
        start = time.perf_counter()
        predict()
        durations.append(time.perf_counter() - start)
    print(f"{mean(durations):.2f} s")


if __name__ == "__main__":
    main()
