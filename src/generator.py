from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Config


@dataclass
class DraftOutput:
    token_ids: torch.LongTensor      # [B, prompt_len + gen_len]
    token_probs: torch.FloatTensor   # [B, gen_len]  p(x_t | x_{<t}) for sampled token
    token_entropies: torch.FloatTensor  # [B, gen_len]  H[p(· | x_{<t})]
    prompt_len: int


class DraftGenerator:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)

        self.tokenizer = AutoTokenizer.from_pretrained(config.gpt2_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(config.gpt2_model)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.LongTensor) -> DraftOutput:
        """Generate a draft continuation and collect per-token confidence scores.

        Args:
            prompt_ids: [B, prompt_len] — token ids for the conditioning prefix

        Returns:
            DraftOutput with full sequences and per-generated-token statistics
        """
        prompt_ids = prompt_ids.to(self.device)

        output = self.model.generate(
            prompt_ids,
            max_new_tokens=self.config.gen_len,
            output_scores=True,
            return_dict_in_generate=True,
            do_sample=True,
            temperature=self.config.temperature,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # output.scores: tuple of gen_len tensors, each [B, vocab_size]
        scores = torch.stack(output.scores, dim=1)  # [B, gen_len, vocab_size]
        probs = F.softmax(scores, dim=-1)           # [B, gen_len, vocab_size]

        # Generated token ids (suffix only)
        full_ids = output.sequences                 # [B, prompt_len + gen_len]
        gen_ids = full_ids[:, prompt_ids.shape[1]:]  # [B, gen_len]

        # p(x_t | x_{<t}) for the token that was actually sampled
        token_probs = probs.gather(
            dim=-1, index=gen_ids.unsqueeze(-1)
        ).squeeze(-1)  # [B, gen_len]

        # Shannon entropy of each distribution
        token_entropies = -(probs * (probs + 1e-10).log()).sum(dim=-1)  # [B, gen_len]

        return DraftOutput(
            token_ids=full_ids,
            token_probs=token_probs,
            token_entropies=token_entropies,
            prompt_len=prompt_ids.shape[1],
        )
