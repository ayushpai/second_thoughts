#!/usr/bin/env python3
"""Run the Second Thoughts pipeline and print aggregate metrics."""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.pipeline import SecondThoughtsPipeline


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Second Thoughts pipeline")

    # Generation
    p.add_argument("--gpt2-model", default="gpt2")
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--gen-len", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)

    # Masking
    p.add_argument("--masking-strategy", default="threshold",
                   choices=["threshold", "entropy", "topk"])
    p.add_argument("--tau", type=float, default=0.15)
    p.add_argument("--entropy-threshold", type=float, default=2.0)
    p.add_argument("--topk-fraction", type=float, default=0.2)

    # Refinement
    p.add_argument("--num-diffusion-steps", type=int, default=50)
    p.add_argument("--mdlm-sampler", default="ddpm_cache",
                   choices=["ddpm", "ddpm_cache", "analytic"])

    # Evaluation
    p.add_argument("--scorer-model", default="gpt2")
    p.add_argument("--wikitext-split", default="test",
                   choices=["train", "validation", "test"])
    p.add_argument("--num-eval-batches", type=int, default=100)

    # Hardware
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    return Config(
        gpt2_model=args.gpt2_model,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        batch_size=args.batch_size,
        temperature=args.temperature,
        masking_strategy=args.masking_strategy,
        tau=args.tau,
        entropy_threshold=args.entropy_threshold,
        topk_fraction=args.topk_fraction,
        num_diffusion_steps=args.num_diffusion_steps,
        mdlm_sampler=args.mdlm_sampler,
        wikitext_split=args.wikitext_split,
        scorer_model=args.scorer_model,
        num_eval_batches=args.num_eval_batches,
        device=args.device,
        seed=args.seed,
    )


def main():
    config = parse_args()
    print(f"Config: {config}\n")

    pipeline = SecondThoughtsPipeline(config)
    metrics = pipeline.run()

    print("\n=== Results ===")
    print(f"  draft_full_ppl       : {metrics.draft_full_ppl:.4f}")
    print(f"  refined_full_ppl     : {metrics.full_ppl:.4f}")
    print(f"  ppl_delta            : {metrics.ppl_delta:.4f}  (draft - refined, positive = better)")
    print(f"  masked_ppl           : {metrics.masked_ppl:.4f}")
    print(f"  improvement_fraction : {metrics.mean_improvement_fraction:.4f}")
    print(f"  mean_mask_fraction   : {metrics.mean_mask_fraction:.4f}")


if __name__ == "__main__":
    main()
