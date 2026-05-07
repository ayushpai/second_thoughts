# Second Thoughts: Hybrid AR–Diffusion Text Refinement

A post-hoc refinement pipeline that combines autoregressive (AR) generation with masked diffusion language modeling (MDLM). GPT-2 generates a draft; low-confidence tokens are masked and inpainted by MDLM via reverse diffusion.

---

## Method

**1. Draft Generation.**
GPT-2 generates a continuation $\mathbf{x} = (x_1, \ldots, x_L)$ autoregressively. At each position $t$, the confidence is defined as:

$$
c_t = p_{\text{GPT-2}}(x_t \mid x_{<t})
$$

**2. Selective Masking.**
Positions where $c_t < \tau$ are replaced with the mask token $\mathbf{m}$:

$$\tilde{x}_t = \begin{cases} \mathbf{m} & \text{if } c_t < \tau \\ x_t & \text{otherwise} \end{cases}$$

The prompt prefix is never masked. With $\tau = 0.03$, approximately 31% of generated tokens are masked.

**3. MDLM Inpainting.**
The masked sequence $\tilde{\mathbf{x}}$ is refined via the reverse diffusion process of `kuleshov-group/mdlm-owt`. The reverse chain starts at $t=1$ (full noise) and runs for $T$ steps. At each step, a copy flag preserves unmasked tokens:

$$x_t^{(\ell)} = \mathbb{1}[\tilde{x}^{(\ell)} \neq \mathbf{m}] \cdot \tilde{x}^{(\ell)} + \mathbb{1}[\tilde{x}^{(\ell)} = \mathbf{m}] \cdot \hat{x}_\theta^{(\ell)}$$

where $\hat{x}_\theta$ is the MDLM denoising network prediction. Masked positions iteratively unmask over $T$ steps using bidirectional context from both fixed and previously unmasked tokens.

**Key design choice:** Starting at $t=1$ matches MDLM's training distribution. Analytically inverting the noise schedule to match the mask fraction (the naive approach) underperforms.

---

## Results

All results use $\tau = 0.03$, $T = 50$ diffusion steps.

### HellaSwag Accuracy (1000 examples, GPT-2 scorer)

| Condition | Accuracy |
|-----------|----------|
| GPT-2 draft only | 25.6% |
| MDLM only ($\tau=1.0$) | 23.5% |
| **GPT-2 + MDLM hybrid** | **28.8%** |

### WikiText-103 Perplexity (GPT-Neo-125M scorer)

| Condition | PPL |
|-----------|-----|
| GPT-2 draft | 36.79 |
| **GPT-2 + MDLM hybrid** | **33.89** |

### MAUVE vs. Human WikiText-103 (500 docs)

| Condition | MAUVE |
|-----------|-------|
| GPT-2 draft | 0.851 |
| MDLM only, 50 steps | 0.811 |
| MDLM only, 200 steps | 0.837 |
| **GPT-2 + MDLM hybrid** | **0.909** |

### Ablation: Mask Fraction vs. PPL Delta

Refinement only improves output when mask fraction is below ~35%. Beyond this, MDLM lacks sufficient context for accurate inpainting.

| $\tau$ | Mask Fraction | PPL $\Delta$ |
|--------|---------------|-------------|
| 0.03 | 31% | **+1.92** |
| 0.05 | 38% | +0.34 |
| 0.10 | 49% | −3.50 |
| 0.15 | 55% | −7.00 |
| 0.25 | 63% | −12.56 |

---

## Reproduce

```bash
conda activate second_thoughts

# WikiText-103 PPL
python scripts/run_pipeline.py --tau 0.03 --num-diffusion-steps 50 --scorer-model EleutherAI/gpt-neo-125m

# HellaSwag
python scripts/hellaswag_eval.py --tau 0.03 --num-diffusion-steps 50 --max-examples 1000

# MAUVE
python scripts/mauve_eval.py --tau 0.03 --hybrid-steps 50 --num-docs 500

# Ablation (tau x steps)
python scripts/ablation.py --scorer-model gpt2-large
```
