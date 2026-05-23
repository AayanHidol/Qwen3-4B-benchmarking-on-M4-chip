"""
Qwen3-4B TTFT/TPOT benchmark on Apple Silicon via MLX.

Measures:
  - TTFT: time from generate-start to first token (prefill latency)
  - TPOT: mean time per output token after the first (decode latency)
  - Prefill throughput: input_tokens / prefill_time  (tok/s, compute-bound for long prompts)
  - Decode throughput: 1 / TPOT  (tok/s, memory-bandwidth-bound)

Run:
  python qwen3_4b_benchmark.py
"""

import time
import json
import statistics
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.generate import generate_step

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MAX_TOKENS = 128          # decode budget per run
WARMUP_RUNS = 1           # discarded; first run pays kernel-compile cost
MEASURED_RUNS = 3         # averaged

# Prompts chosen to span prefill regimes:
#   - tiny  (~10 tokens):  decode-dominated; TTFT ≈ launch overhead
#   - short (~100):        transitional
#   - medium (~500):       prefill starts to matter
#   - long  (~2000):       prefill clearly compute-bound
PROMPTS = {
    "tiny":   "What is 2+2?",
    "short":  "Explain the difference between MHA and GQA attention "
              "in a single paragraph, focusing on KV cache implications "
              "during autoregressive decoding.",
    "medium": ("Write a detailed technical explanation of how prefill "
               "and decode phases differ in transformer inference. Cover: "
               "(1) arithmetic intensity of each phase, (2) why prefill "
               "is typically compute-bound while decode is memory-bound, "
               "(3) how KV cache size grows and what that implies for "
               "long-context generation, (4) the role of batching in "
               "shifting decode toward the compute-bound regime, and "
               "(5) why memory bandwidth utilization is the key metric "
               "for single-stream decode performance on accelerators "
               "like Apple Silicon's unified memory architecture. "
               "Be concrete and quantitative where possible." * 2),
    "long":   ("Below is a transcript of a technical discussion. "
               "Summarize the key arguments.\n\n"
               + ("Speaker A argues that tensor parallelism scales poorly "
                  "across ICI links because of the all-reduce required "
                  "after each attention and MLP block, and that sequence "
                  "parallelism is preferable for activations. Speaker B "
                  "counters that with MQA or GQA the KV all-to-all cost "
                  "becomes manageable and tensor parallelism remains "
                  "viable up to 8-way on TPU v5e pods. " * 20)),
}


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text))


def run_once(model, tokenizer, prompt, max_tokens):
    """One generation pass; returns (input_tokens, ttft_s, decode_times_s)."""
    # Apply chat template — Qwen3 instruct models expect this.
    messages = [{"role": "user", "content": prompt}]
    prompt_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True
    )
    input_tokens = len(prompt_ids)
    prompt_arr = mx.array(prompt_ids)

    sampler = make_sampler(temp=0.0)  # greedy for reproducibility

    decode_times = []
    t_start = time.perf_counter()
    t_prev = t_start

    for i, (token, _logprobs) in enumerate(
        generate_step(prompt_arr, model, max_tokens=max_tokens, sampler=sampler)
    ):
        mx.eval(token)            # force materialization — critical for honest timing
        t_now = time.perf_counter()
        if i == 0:
            ttft = t_now - t_start
        else:
            decode_times.append(t_now - t_prev)
        t_prev = t_now
        if token == tokenizer.eos_token_id:
            break

    return input_tokens, ttft, decode_times


def benchmark_prompt(model, tokenizer, label, prompt):
    print(f"\n--- {label} ---")

    # Warmup (discard)
    for _ in range(WARMUP_RUNS):
        run_once(model, tokenizer, prompt, max_tokens=16)

    ttfts, tpots, prefill_tps, decode_tps, in_toks = [], [], [], [], None
    for r in range(MEASURED_RUNS):
        n_in, ttft, decode_times = run_once(
            model, tokenizer, prompt, MAX_TOKENS
        )
        in_toks = n_in
        if not decode_times:
            print(f"  run {r}: only 1 token generated, skipping TPOT")
            continue
        tpot = statistics.mean(decode_times)
        ttfts.append(ttft)
        tpots.append(tpot)
        prefill_tps.append(n_in / ttft)
        decode_tps.append(1.0 / tpot)
        print(f"  run {r}: in={n_in} tok | TTFT={ttft*1000:.1f} ms "
              f"| TPOT={tpot*1000:.2f} ms | decode={1/tpot:.1f} tok/s")

    return {
        "label": label,
        "input_tokens": in_toks,
        "ttft_ms_mean":      statistics.mean(ttfts) * 1000,
        "ttft_ms_stdev":     statistics.stdev(ttfts) * 1000 if len(ttfts) > 1 else 0,
        "tpot_ms_mean":      statistics.mean(tpots) * 1000,
        "tpot_ms_stdev":     statistics.stdev(tpots) * 1000 if len(tpots) > 1 else 0,
        "prefill_tps_mean":  statistics.mean(prefill_tps),
        "decode_tps_mean":   statistics.mean(decode_tps),
    }


def main():
    print(f"Loading {MODEL_ID} ...")
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL_ID)
    print(f"Loaded in {time.perf_counter()-t0:.1f}s")

    results = []
    for label, prompt in PROMPTS.items():
        results.append(benchmark_prompt(model, tokenizer, label, prompt))

    print("\n\n=== SUMMARY ===")
    print(f"{'prompt':<8} {'in_tok':>7} {'TTFT(ms)':>12} {'TPOT(ms)':>12} "
          f"{'prefill_tps':>13} {'decode_tps':>12}")
    for r in results:
        print(f"{r['label']:<8} {r['input_tokens']:>7} "
              f"{r['ttft_ms_mean']:>9.1f}±{r['ttft_ms_stdev']:>3.0f} "
              f"{r['tpot_ms_mean']:>9.2f}±{r['tpot_ms_stdev']:>3.0f} "
              f"{r['prefill_tps_mean']:>13.1f} "
              f"{r['decode_tps_mean']:>12.1f}")

    out = Path("qwen3_4b_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")



if __name__ == "__main__":
    main()