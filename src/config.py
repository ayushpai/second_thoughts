from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Generation ---
    gpt2_model: str = "gpt2"
    prompt_len: int = 64
    gen_len: int = 192
    batch_size: int = 8
    temperature: float = 1.0

    # --- Masking ---
    masking_strategy: str = "threshold"  # threshold | entropy | topk
    tau: float = 0.15                    # threshold strategy: mask if p < tau
    entropy_threshold: float = 2.0       # entropy strategy: mask if H > threshold
    topk_fraction: float = 0.2          # topk strategy: mask lowest-confidence fraction

    # --- Refinement ---
    mdlm_model: str = "kuleshov-group/mdlm-owt"
    num_diffusion_steps: int = 50
    mdlm_sampler: str = "ddpm_cache"    # ddpm | ddpm_cache | analytic
    mdlm_mask_id: int = 50257           # GPT-2 vocab_size; MDLM appends mask here

    # --- Evaluation ---
    scorer_model: str = "gpt2"   # model used to score outputs; set to gpt2-large for unbiased eval
    wikitext_split: str = "test"
    num_eval_batches: int = 100

    # --- Hardware ---
    device: str = "cuda"
    seed: int = 42
