from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import Config
from .generator import DraftOutput


@dataclass
class MaskedDraft:
    token_ids: torch.LongTensor         # [B, L] — masked positions replaced with mask_id
    mask: torch.BoolTensor              # [B, L] — True at masked positions
    original_ids_at_mask: torch.LongTensor  # [B, L] — original ids (0 at unmasked positions)
    mask_fraction: float                # mean fraction of generated tokens masked


class SequenceMasker:
    def __init__(self, config: Config):
        self.config = config

    def mask(self, draft: DraftOutput) -> MaskedDraft:
        """Apply the configured masking strategy to the generated suffix.

        The prompt prefix is never masked — only positions in [prompt_len:] are eligible.
        """
        strategy = self.config.masking_strategy
        if strategy == "threshold":
            gen_mask = draft.token_probs < self.config.tau
        elif strategy == "entropy":
            gen_mask = draft.token_entropies > self.config.entropy_threshold
        elif strategy == "topk":
            gen_mask = self._topk_mask(draft.token_probs)
        else:
            raise ValueError(f"Unknown masking strategy: {strategy!r}")

        B, gen_len = gen_mask.shape
        prompt_len = draft.prompt_len
        L = draft.token_ids.shape[1]

        full_mask = torch.zeros(B, L, dtype=torch.bool, device=draft.token_ids.device)
        full_mask[:, prompt_len:] = gen_mask

        original_ids_at_mask = draft.token_ids * full_mask

        token_ids = draft.token_ids.clone()
        token_ids[full_mask] = self.config.mdlm_mask_id

        return MaskedDraft(
            token_ids=token_ids,
            mask=full_mask,
            original_ids_at_mask=original_ids_at_mask,
            mask_fraction=gen_mask.float().mean().item(),
        )

    def _topk_mask(self, token_probs: torch.FloatTensor) -> torch.BoolTensor:
        B, gen_len = token_probs.shape
        k = max(1, int(gen_len * self.config.topk_fraction))
        indices = token_probs.argsort(dim=-1)
        mask = torch.zeros_like(token_probs, dtype=torch.bool)
        mask.scatter_(1, indices[:, :k], True)
        return mask
