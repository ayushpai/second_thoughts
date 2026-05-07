from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Config
from .generator import DraftOutput
from .masker import MaskedDraft
from .refiner import RefinedOutput


@dataclass
class BatchMetrics:
    full_nll: float          # mean NLL over entire refined sequence
    draft_full_nll: float    # mean NLL over entire draft sequence
    masked_nll: float        # mean NLL at originally-masked positions only
    improvement_fraction: float  # fraction of masked tokens where refined > draft
    mask_fraction: float     # fraction of generated tokens that were masked
    n_masked_tokens: int     # absolute count of masked tokens in this batch


@dataclass
class AggregateMetrics:
    full_ppl: float
    draft_full_ppl: float
    ppl_delta: float         # draft_ppl - refined_ppl (positive = refinement helps)
    masked_ppl: float
    mean_improvement_fraction: float
    mean_mask_fraction: float


class PipelineEvaluator:
    """Score pipeline outputs using GPT-2 in teacher-forcing mode.

    Note: Using the same GPT-2 as both generator and scorer introduces a bias —
    GPT-2 will assign higher probability to its own draft tokens than to MDLM's
    replacements, making improvement_fraction a conservative lower bound.
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)

        self.tokenizer = AutoTokenizer.from_pretrained(config.gpt2_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(config.scorer_model)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def evaluate_batch(
        self,
        draft: DraftOutput,
        masked: MaskedDraft,
        refined: RefinedOutput,
    ) -> BatchMetrics:
        """Compute all three metrics for one batch."""
        gpt2_vocab = self.model.config.vocab_size  # 50257
        refined_ids = refined.token_ids.to(self.device).clamp(max=gpt2_vocab - 1)
        draft_ids = draft.token_ids.to(self.device).clamp(max=gpt2_vocab - 1)
        gen_mask = masked.mask.to(self.device)  # [B, L] — True at masked positions

        # --- NLL of refined sequence under scorer (teacher-forcing) ---
        # scorer is causal: logits[t] predicts token at position t+1
        refined_logits = self.model(refined_ids).logits  # [B, L, vocab]

        # Shift: predict positions 1..L using logits 0..L-1
        shift_logits = refined_logits[:, :-1].contiguous()  # [B, L-1, vocab]
        shift_labels = refined_ids[:, 1:].contiguous()      # [B, L-1]
        shift_mask = gen_mask[:, 1:]                         # [B, L-1]

        token_nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(refined_ids.shape[0], -1)  # [B, L-1]

        full_nll = token_nll.mean().item()
        masked_nll = (
            (token_nll * shift_mask.float()).sum() / shift_mask.float().sum().clamp(min=1)
        ).item()

        # --- NLL of original draft sequence ---
        draft_shift_labels = draft_ids[:, 1:].contiguous()
        draft_token_nll = F.cross_entropy(
            self.model(draft_ids).logits[:, :-1].contiguous().view(-1, shift_logits.size(-1)),
            draft_shift_labels.view(-1),
            reduction="none",
        ).view(draft_ids.shape[0], -1)
        draft_full_nll = draft_token_nll.mean().item()

        # --- Improvement fraction ---
        # Score draft tokens under GPT-2 at masked positions
        draft_logits = self.model(draft_ids).logits  # [B, L, vocab]
        draft_shift = draft_logits[:, :-1]
        draft_labels = draft_ids[:, 1:]

        draft_log_probs = F.log_softmax(draft_shift, dim=-1)
        refined_log_probs = F.log_softmax(shift_logits, dim=-1)

        # p(draft token) vs p(refined token) at each position
        draft_token_lp = draft_log_probs.gather(
            -1, draft_labels.unsqueeze(-1)
        ).squeeze(-1)   # [B, L-1]
        refined_token_lp = refined_log_probs.gather(
            -1, shift_labels.unsqueeze(-1)
        ).squeeze(-1)   # [B, L-1]

        improved = (refined_token_lp > draft_token_lp) & shift_mask
        n_masked = shift_mask.sum().item()
        improvement_fraction = (
            improved.sum().item() / n_masked if n_masked > 0 else 0.0
        )

        return BatchMetrics(
            full_nll=full_nll,
            draft_full_nll=draft_full_nll,
            masked_nll=masked_nll,
            improvement_fraction=improvement_fraction,
            mask_fraction=masked.mask_fraction,
            n_masked_tokens=int(n_masked),
        )

    @staticmethod
    def aggregate(batch_metrics: list[BatchMetrics]) -> AggregateMetrics:
        """Aggregate per-batch metrics into dataset-level summaries."""
        full_ppl = torch.tensor([m.full_nll for m in batch_metrics]).mean().exp().item()
        draft_full_ppl = torch.tensor([m.draft_full_nll for m in batch_metrics]).mean().exp().item()
        masked_ppl = torch.tensor([m.masked_nll for m in batch_metrics]).mean().exp().item()
        mean_impr = sum(m.improvement_fraction for m in batch_metrics) / len(batch_metrics)
        mean_mask = sum(m.mask_fraction for m in batch_metrics) / len(batch_metrics)

        return AggregateMetrics(
            full_ppl=full_ppl,
            draft_full_ppl=draft_full_ppl,
            ppl_delta=draft_full_ppl - full_ppl,
            masked_ppl=masked_ppl,
            mean_improvement_fraction=mean_impr,
            mean_mask_fraction=mean_mask,
        )
