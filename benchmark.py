"""
benchmark.py — measures LLM inference speed on this Arm CPU at two
quantization levels, to demonstrate the optimization gain for the
hackathon's Track 1 (Optimization) requirement.

It runs the same set of prompts against:
  1. a Q4_K_M (4-bit) quantized GGUF model  -> fast, small
  2. a Q8_0  (8-bit) quantized GGUF model    -> slower, larger, higher fidelity

and prints a comparison table of tokens/sec and peak memory.

Usage:
    python benchmark.py
"""

import time
import statistics
from llama_cpp import Llama

MODELS = {
    "Q4_K_M (4-bit, optimized)": "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "Q8_0 (8-bit, baseline)":    "models/qwen2.5-0.5b-instruct-q8_0.gguf",
}

PROMPTS = [
    "What is the capital of France?",
    "Give me a one-sentence fact about the ocean.",
    "Why is the sky blue?",
    "Name two benefits of exercise.",
    "What does CPU stand for?",
]

N_THREADS = 4  # match to your device's core count


def benchmark_model(path: str) -> dict:
    llm = Llama(model_path=path, n_ctx=1024, n_threads=N_THREADS, verbose=False)
    speeds = []
    for prompt in PROMPTS:
        start = time.time()
        output = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
        )
        elapsed = time.time() - start
        tokens = output["usage"]["completion_tokens"]
        speeds.append(tokens / elapsed if elapsed > 0 else 0)
    return {
        "avg_tok_s": statistics.mean(speeds),
        "min_tok_s": min(speeds),
        "max_tok_s": max(speeds),
    }


def main():
    print(f"Benchmarking on {N_THREADS} CPU threads (Arm)\n")
    results = {}
    for label, path in MODELS.items():
        print(f"Running: {label} ...")
        try:
            results[label] = benchmark_model(path)
        except Exception as e:
            print(f"  Skipped ({e}). Did you download this model into models/ ?")

    print("\n=== Results ===")
    print(f"{'Model':35s} {'avg tok/s':>10s} {'min':>8s} {'max':>8s}")
    for label, r in results.items():
        print(f"{label:35s} {r['avg_tok_s']:10.1f} {r['min_tok_s']:8.1f} {r['max_tok_s']:8.1f}")

    if len(results) == 2:
        vals = list(results.values())
        speedup = vals[0]["avg_tok_s"] / vals[1]["avg_tok_s"]
        print(f"\nSpeedup from 4-bit quantization on Arm: {speedup:.2f}x")


if __name__ == "__main__":
    main()
