#!/usr/bin/env python3
"""Measure per-example decoding time and project it to full-dataset runtime
(paper Table 9).

For every dataset, retrieval depth and method, the same random sample of
examples is decoded one at a time on a single GPU, with only the streams the
method needs (``minimal_streams``) and the released defaults otherwise. The
mean time per example is scaled by the dataset size to give minutes per run.

    python scripts/measure_runtime.py --model Qwen/Qwen3.5-2B --n_examples 20 \
        --out results/runtime.json

Run one process per GPU (``CUDA_VISIBLE_DEVICES``) and split the work with
``--datasets`` / ``--modes``; finished settings in ``--out`` are skipped.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dccd.data import load_dataset
from dccd.decoding import GenConfig, generate
from dccd.models import load_model_and_tokenizer

DATA_FILES = {
    "drqa": "data/DRQA/drqa_at{k}.jsonl",
    "retrievalqa": "data/RetrievalQA/eval_all.json",
    "nq": "data/NQ/test.json",
    "popqa": "data/PopQA/test.json",
    "tqa": "data/TQA/test.json",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--datasets", nargs="+", default=list(DATA_FILES), choices=list(DATA_FILES))
    p.add_argument("--depths", nargs="+", type=int, default=[5, 10])
    p.add_argument("--modes", nargs="+",
                   default=["full", "cad", "adacad", "cocoa", "dvd", "dccd"])
    p.add_argument("--n_examples", type=int, default=20,
                   help="examples timed per setting (same sample for every method and depth)")
    p.add_argument("--warmup", type=int, default=2, help="untimed examples before each setting")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--all_streams", action="store_true",
                   help="time the default (n+2)-stream batch instead of minimal streams")
    p.add_argument("--no_stop_first_sentence", action="store_true",
                   help="generate all 60 tokens instead of stopping at the first sentence")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", default="results/runtime.json")
    return p.parse_args()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    args = parse_args()
    results = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype)
    env = {
        "model": args.model,
        "dtype": args.dtype,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "minimal_streams": not args.all_streams,
        "stop_first_sentence": not args.no_stop_first_sentence,
    }
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except Exception:
        pass
    print(json.dumps(env), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    for ds in args.datasets:
        for k in args.depths:
            examples = load_dataset(DATA_FILES[ds].format(k=k), ds)
            total = len(examples)
            picked = sorted(random.Random(args.seed).sample(range(total),
                                                            min(args.n_examples, total)))
            sample = [examples[i] for i in picked]
            for mode in args.modes:
                key = f"{ds}@{k}/{mode}"
                if key in results:
                    continue
                cfg = GenConfig(mode=mode, doc_num=k,
                                stop_first_sentence=not args.no_stop_first_sentence,
                                minimal_streams=not args.all_streams)
                for ex in sample[:args.warmup]:
                    generate(model, tokenizer, ex, cfg)
                times, new_tokens = [], []
                for ex in sample:
                    sync()
                    t0 = time.perf_counter()
                    rec = generate(model, tokenizer, ex, cfg)
                    sync()
                    times.append(time.perf_counter() - t0)
                    new_tokens.append(len(tokenizer(rec["prediction"],
                                                    add_special_tokens=False)["input_ids"]))
                mean_s = statistics.fmean(times)
                results[key] = {
                    "dataset": ds, "depth": k, "mode": mode,
                    "dataset_size": total, "n_timed": len(times), "qids": picked,
                    "mean_s": mean_s, "median_s": statistics.median(times),
                    "stdev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                    "mean_new_tokens": statistics.fmean(new_tokens),
                    "projected_minutes": mean_s * total / 60.0,
                    "times_s": times, "env": env,
                }
                print(f"{key:<24} {mean_s:6.3f} s/example  x {total:>6} = "
                      f"{mean_s * total / 60.0:7.1f} min  ({statistics.fmean(new_tokens):.1f} tokens)",
                      flush=True)
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=1)
    print(f"Wrote {len(results)} settings to {args.out}")


if __name__ == "__main__":
    main()
