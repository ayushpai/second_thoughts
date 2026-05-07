#!/usr/bin/env python3
"""Ablation sweep over masking threshold, strategy, and diffusion steps."""

import argparse
import csv
import itertools
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.pipeline import SecondThoughtsPipeline


SWEEP = {
    "tau": [0.03, 0.05, 0.10, 0.15, 0.25],
    "num_diffusion_steps": [25, 50, 100, 200],
}


def all_configs(base: Config) -> list[tuple[dict, Config]]:
    keys = list(SWEEP.keys())
    configs = []
    for values in itertools.product(*[SWEEP[k] for k in keys]):
        overrides = dict(zip(keys, values))
        cfg = Config(
            gpt2_model=base.gpt2_model,
            scorer_model=base.scorer_model,
            prompt_len=base.prompt_len,
            gen_len=base.gen_len,
            batch_size=base.batch_size,
            temperature=base.temperature,
            masking_strategy="threshold",
            wikitext_split=base.wikitext_split,
            num_eval_batches=base.num_eval_batches,
            device=base.device,
            seed=base.seed,
            **overrides,
        )
        configs.append((overrides, cfg))
    return configs


def config_key(overrides: dict) -> str:
    return "|".join(f"{k}={v}" for k, v in sorted(overrides.items()))


def load_done(csv_path: str) -> set[str]:
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        return {row["config_key"] for row in reader}


def main():
    p = argparse.ArgumentParser(description="Ablation sweep for Second Thoughts")
    p.add_argument("--output", default="results/ablation.csv")
    p.add_argument("--num-eval-batches", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--scorer-model", default="gpt2-large")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    base = Config(
        num_eval_batches=args.num_eval_batches,
        batch_size=args.batch_size,
        scorer_model=args.scorer_model,
        device=args.device,
    )
    configs = all_configs(base)
    done = load_done(args.output)

    fieldnames = [
        "config_key", "tau", "num_diffusion_steps",
        "draft_full_ppl", "full_ppl", "ppl_delta",
        "masked_ppl", "improvement_fraction", "mean_mask_fraction",
    ]
    write_header = not os.path.exists(args.output)

    with open(args.output, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for i, (overrides, cfg) in enumerate(configs):
            key = config_key(overrides)
            if key in done:
                print(f"[{i+1}/{len(configs)}] Skipping (already done): {key}")
                continue

            print(f"\n[{i+1}/{len(configs)}] Running: {key}")
            pipeline = SecondThoughtsPipeline(cfg)
            metrics = pipeline.run()

            row = {
                "config_key": key,
                **overrides,
                "draft_full_ppl": f"{metrics.draft_full_ppl:.4f}",
                "full_ppl": f"{metrics.full_ppl:.4f}",
                "ppl_delta": f"{metrics.ppl_delta:.4f}",
                "masked_ppl": f"{metrics.masked_ppl:.4f}",
                "improvement_fraction": f"{metrics.mean_improvement_fraction:.4f}",
                "mean_mask_fraction": f"{metrics.mean_mask_fraction:.4f}",
            }
            writer.writerow(row)
            f.flush()
            print(f"  -> draft_ppl={metrics.draft_full_ppl:.4f}  refined_ppl={metrics.full_ppl:.4f}  delta={metrics.ppl_delta:.4f}  impr={metrics.mean_improvement_fraction:.4f}")

    print(f"\nDone. Results written to {args.output}")


if __name__ == "__main__":
    main()
