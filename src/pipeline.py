from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import make_dataloader
from .generator import DraftGenerator
from .masker import SequenceMasker
from .refiner import MDLMRefiner
from .evaluator import PipelineEvaluator, BatchMetrics, AggregateMetrics


class SecondThoughtsPipeline:
    """Orchestrates: generate → mask → refine → evaluate."""

    def __init__(self, config: Config):
        self.config = config
        torch.manual_seed(config.seed)

        print("Loading GPT-2 draft generator...")
        self.generator = DraftGenerator(config)
        self.masker = SequenceMasker(config)

        print("Loading MDLM refiner...")
        self.refiner = MDLMRefiner(config)

        print("Loading evaluator...")
        self.evaluator = PipelineEvaluator(config)

    def run(self, dataloader: DataLoader | None = None) -> AggregateMetrics:
        """Run the full pipeline over num_eval_batches batches.

        If dataloader is None, creates one from the config.
        """
        if dataloader is None:
            dataloader = make_dataloader(self.config)

        all_metrics: list[BatchMetrics] = []
        n = self.config.num_eval_batches

        for batch_idx, prompt_ids in enumerate(dataloader):
            if batch_idx >= n:
                break

            prompt_ids = prompt_ids.to(self.config.device)

            draft = self.generator.generate(prompt_ids)
            masked = self.masker.mask(draft)
            refined = self.refiner.refine(masked)
            metrics = self.evaluator.evaluate_batch(draft, masked, refined)
            all_metrics.append(metrics)

            if (batch_idx + 1) % 10 == 0:
                interim = PipelineEvaluator.aggregate(all_metrics)
                print(
                    f"  batch {batch_idx+1}/{n} | "
                    f"mask_frac={metrics.mask_fraction:.3f} | "
                    f"draft_ppl={interim.draft_full_ppl:.2f} | "
                    f"refined_ppl={interim.full_ppl:.2f} | "
                    f"ppl_delta={interim.ppl_delta:.2f} | "
                    f"masked_ppl={interim.masked_ppl:.2f} | "
                    f"impr={interim.mean_improvement_fraction:.3f}"
                )

        return PipelineEvaluator.aggregate(all_metrics)
