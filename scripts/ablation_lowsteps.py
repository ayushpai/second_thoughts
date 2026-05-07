#!/usr/bin/env python3
"""Sweep low diffusion step counts at the optimal tau=0.03 to find the speed/quality tradeoff."""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.pipeline import SecondThoughtsPipeline


STEPS = [1, 2, 3, 5, 8, 12, 16, 20]


def load_done(csv_path: str) -> set[str]:
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        return {row["config_key"] for row in reader}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/ablation_lowsteps.csv")
    p.add_argument("--num-eval-batches", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--scorer-model", default="gpt2-large")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    done = load_done(args.output)

    fieldnames = [
        "config_key", "tau", "num_diffusion_steps",
        "draft_full_ppl", "full_ppl", "ppl_delta",
        "masked_ppl", "improvement_fraction", "mean_mask_fraction",
        "wallclock_seconds",
    ]
    write_header = not os.path.exists(args.output)

    with open(args.output, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for i, steps in enumerate(STEPS):
            key = f"tau={args.tau}|num_diffusion_steps={steps}"
            if key in done:
                print(f"[{i+1}/{len(STEPS)}] Skipping: {key}")
                continue

            print(f"\n[{i+1}/{len(STEPS)}] Running: {key}")
            cfg = Config(
                masking_strategy="threshold",
                tau=args.tau,
                num_diffusion_steps=steps,
                scorer_model=args.scorer_model,
                num_eval_batches=args.num_eval_batches,
                batch_size=args.batch_size,
                device=args.device,
            )
            pipeline = SecondThoughtsPipeline(cfg)

            t0 = time.time()
            metrics = pipeline.run()
            elapsed = time.time() - t0

            row = {
                "config_key": key,
                "tau": args.tau,
                "num_diffusion_steps": steps,
                "draft_full_ppl": f"{metrics.draft_full_ppl:.4f}",
                "full_ppl": f"{metrics.full_ppl:.4f}",
                "ppl_delta": f"{metrics.ppl_delta:.4f}",
                "masked_ppl": f"{metrics.masked_ppl:.4f}",
                "improvement_fraction": f"{metrics.mean_improvement_fraction:.4f}",
                "mean_mask_fraction": f"{metrics.mean_mask_fraction:.4f}",
                "wallclock_seconds": f"{elapsed:.2f}",
            }
            writer.writerow(row)
            f.flush()
            print(f"  -> delta={metrics.ppl_delta:.4f}  impr={metrics.mean_improvement_fraction:.4f}  time={elapsed:.1f}s")

    print(f"\nDone. Results in {args.output}")


if __name__ == "__main__":
    main()
