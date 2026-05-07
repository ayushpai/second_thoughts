from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMaskedLM

from .config import Config
from .masker import MaskedDraft
from .mdlm_local.configuration_mdlm import MDLMConfig
from .mdlm_local.modeling_mdlm import MDLM

AutoConfig.register("mdlm", MDLMConfig)
AutoModelForMaskedLM.register(MDLMConfig, MDLM)


@dataclass
class RefinedOutput:
    token_ids: torch.LongTensor  # [B, L]


# ---------------------------------------------------------------------------
# LogLinear noise schedule (MDLM-OWT default)
#   sigma(t)      = -log(1 - (1 - eps)*t)
#   move_chance(t) = 1 - exp(-sigma(t)) = (1 - eps)*t
#   inverse:       t(m) = m / (1 - eps)   where m = move_chance = mask fraction
# ---------------------------------------------------------------------------

_LOG_LINEAR_EPS = 1e-3


def _sigma(t: torch.Tensor) -> torch.Tensor:
    return -torch.log1p(-(1 - _LOG_LINEAR_EPS) * t)


def _move_chance(t: torch.Tensor) -> torch.Tensor:
    return (1 - _LOG_LINEAR_EPS) * t


def _t_from_mask_fraction(m: float) -> float:
    """Invert move_chance(t) = (1-eps)*t to find the timestep matching mask fraction m."""
    return m / (1 - _LOG_LINEAR_EPS)


def _sample_categorical(probs: torch.Tensor) -> torch.LongTensor:
    """Gumbel-max trick for sampling from an unnormalized categorical."""
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(probs) + 1e-10) + 1e-10)
    return (probs.log() + gumbel_noise).argmax(dim=-1)


class MDLMRefiner:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        self.mask_id = config.mdlm_mask_id  # 50257

        self.model = AutoModelForMaskedLM.from_pretrained(
            config.mdlm_model,
        )
        self.model.eval().to(self.device)

    @torch.no_grad()
    def refine(self, masked_draft: MaskedDraft) -> RefinedOutput:
        """Run MDLM reverse diffusion starting from the partially masked draft.

        Always starts at t=1 (matching MDLM training distribution) and runs the
        full reverse chain. Unmasked positions are clamped at every step via
        copy_flag so they never change regardless of starting timestep.
        """
        x = masked_draft.token_ids.clone().to(self.device)
        B = x.shape[0]
        mask_fraction = masked_draft.mask_fraction

        # Guard: if nothing is masked, skip refinement
        if mask_fraction == 0.0:
            return RefinedOutput(token_ids=x)

        # Always start at t=1 — matches MDLM training. copy_flag protects unmasked tokens.
        eps = _LOG_LINEAR_EPS
        n = self.config.num_diffusion_steps
        timesteps = torch.linspace(1.0 - eps, eps, n + 1, device=self.device)

        for i in range(n):
            t = timesteps[i].expand(B)   # [B]
            dt = (timesteps[i] - timesteps[i + 1]).item()
            x = self._ddpm_update(x, t, dt)

        return RefinedOutput(token_ids=x)

    def _ddpm_update(
        self,
        x: torch.LongTensor,    # [B, L]
        t: torch.FloatTensor,   # [B]
        dt: float,
    ) -> torch.LongTensor:
        """One reverse DDPM step.

        Mirrors the training-repo _ddpm_update, using the HF model for the
        x_0 prediction. The HF model returns raw logits, so we apply the subs
        parameterization (set mask-token logit to -inf, then log_softmax).
        """
        sigma_t = _sigma(t)          # [B]
        sigma_s = _sigma(t - dt)     # [B]  (s = t - dt, i.e. less noisy)

        move_chance_t = _move_chance(t)[:, None, None]   # [B,1,1]
        move_chance_s = _move_chance(t - dt)[:, None, None]

        # x_0 prediction via HF model (raw logits → log probs)
        logits = self.model(input_ids=x, timesteps=sigma_t)  # [B, L, vocab_size+1]

        # Subs parameterization: never predict the mask token as x_0
        logits[:, :, self.mask_id] = float("-inf")
        log_p_x0 = F.log_softmax(logits, dim=-1)  # [B, L, vocab_size+1]

        # Reverse transition: probability of each token at timestep s
        p_x0 = log_p_x0.exp()
        q_xs = p_x0 * (move_chance_t - move_chance_s)   # [B, L, vocab_size+1]
        q_xs[:, :, self.mask_id] = move_chance_s[:, :, 0]  # prob of staying masked

        _x = _sample_categorical(q_xs)  # [B, L]

        # Keep already-unmasked tokens fixed
        copy_flag = (x != self.mask_id).to(x.dtype)
        return copy_flag * x + (1 - copy_flag) * _x
