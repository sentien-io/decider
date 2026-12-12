"""Measure warm CPU latency through the public predict method."""

import argparse
import math
import statistics
import time

import torch
from sentien_decider import Decider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Optional local release snapshot")
    parser.add_argument("--variant", choices=["small", "medium", "default", "modernbert"], default="small")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    classifier = Decider(args.model_dir, variant=args.variant)
    statement = "The museum is closed on Monday."
    sentence = "The town museum is closed every Monday and opens at noon on Tuesday. "
    print("PyTorch", torch.__version__)
    limit = classifier.model.config.decision_max_length
    repetitions_list = (1, 8, 40) if limit == 256 else (1, 8, 17, 40)
    for repetitions in repetitions_list:
        evidence = sentence * repetitions
        tokens = classifier.tokenizer(
            evidence, statement, truncation="only_first", max_length=limit
        )["input_ids"]
        for _ in range(20):
            classifier.predict(evidence, statement)
        elapsed = []
        for _ in range(100):
            start = time.perf_counter_ns()
            classifier.predict(evidence, statement)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        p95 = sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1]
        print(f"{len(tokens)} tokens: median {statistics.median(elapsed):.2f} ms, p95 {p95:.2f} ms")


if __name__ == "__main__":
    main()
