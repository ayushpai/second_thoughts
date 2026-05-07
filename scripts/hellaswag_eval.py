#!/usr/bin/env python3
"""Evaluate the Second Thoughts pipeline on HellaSwag.

For each example:
  1. Score all 4 endings with GPT-2 (teacher-forcing) to get per-token probs.
  2. Mask low-confidence tokens in each ending.
  3. Refine masked tokens with MDLM.
  4. Re-score refined endings with GPT-2-large.
  5. Compare accuracy: draft-only vs refined.
"""

import argparse
import sys
import os

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.generator import DraftOutput
from src.masker import SequenceMasker
from src.refiner import MDLMRefiner


def score_endings(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompt_ids: torch.LongTensor,   # [num_endings, prompt_len]
    ending_ids: torch.LongTensor,   # [num_endings, end_len]
    device: torch.device,
) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Score each ending under model. Returns (total_log_prob, per_token_probs, per_token_entropies).

    total_log_prob: [num_endings] — sum of log p(token | context) over ending tokens
    per_token_probs: [num_endings, end_len]
    per_token_entropies: [num_endings, end_len]
    """
    prompt_ids = prompt_ids.to(device)
    ending_ids = ending_ids.to(device)
    full_ids = torch.cat([prompt_ids, ending_ids], dim=1)  # [num_endings, prompt_len + end_len]

    with torch.no_grad():
        logits = model(full_ids).logits  # [num_endings, L, vocab]

    prompt_len = prompt_ids.shape[1]
    end_len = ending_ids.shape[1]

    # Logits that predict ending tokens: positions [prompt_len-1 .. prompt_len+end_len-2]
    end_logits = logits[:, prompt_len - 1: prompt_len + end_len - 1, :]  # [num_endings, end_len, vocab]

    probs = F.softmax(end_logits, dim=-1)
    token_probs = probs.gather(-1, ending_ids.unsqueeze(-1)).squeeze(-1)  # [num_endings, end_len]
    token_entropies = -(probs * (probs + 1e-10).log()).sum(dim=-1)        # [num_endings, end_len]
    total_log_prob = token_probs.log().sum(dim=-1)                         # [num_endings]

    return total_log_prob, token_probs, token_entropies


def score_refined(
    scorer: torch.nn.Module,
    prompt_ids: torch.LongTensor,   # [num_endings, prompt_len]
    refined_ids: torch.LongTensor,  # [num_endings, prompt_len + end_len]
    prompt_len: int,
    device: torch.device,
) -> torch.FloatTensor:
    """Score refined endings under scorer model. Returns total_log_prob [num_endings]."""
    refined_ids = refined_ids.to(device)
    prompt_ids = prompt_ids.to(device)
    end_len = refined_ids.shape[1] - prompt_len

    with torch.no_grad():
        logits = scorer(refined_ids).logits  # [num_endings, L, vocab]

    end_logits = logits[:, prompt_len - 1: prompt_len + end_len - 1, :]
    end_ids = refined_ids[:, prompt_len:]
    scorer_vocab = logits.shape[-1]
    end_ids = end_ids.clamp(max=scorer_vocab - 1)

    token_probs = F.softmax(end_logits, dim=-1).gather(-1, end_ids.unsqueeze(-1)).squeeze(-1)
    return token_probs.log().sum(dim=-1)


def build_draft_output(
    prompt_ids: torch.LongTensor,   # [num_endings, prompt_len]
    ending_ids: torch.LongTensor,   # [num_endings, end_len]
    token_probs: torch.FloatTensor, # [num_endings, end_len]
    token_entropies: torch.FloatTensor,
) -> DraftOutput:
    full_ids = torch.cat([prompt_ids, ending_ids], dim=1)
    return DraftOutput(
        token_ids=full_ids,
        token_probs=token_probs,
        token_entropies=token_entropies,
        prompt_len=prompt_ids.shape[1],
    )


def tokenize_example(
    tokenizer: AutoTokenizer,
    ctx: str,
    endings: list[str],
    max_prompt_len: int,
    device: torch.device,
) -> tuple[torch.LongTensor, torch.LongTensor, int] | None:
    """Tokenize context and endings. Returns (prompt_ids, ending_ids, end_len) or None if too long."""
    prompt_enc = tokenizer(ctx, return_tensors="pt", truncation=True, max_length=max_prompt_len)
    prompt_ids = prompt_enc.input_ids  # [1, prompt_len]

    end_encs = [tokenizer(e, return_tensors="pt") for e in endings]
    end_len = max(e.input_ids.shape[1] for e in end_encs)
    if end_len == 0:
        return None

    # Pad endings to same length
    padded = torch.full((len(endings), end_len), tokenizer.eos_token_id, dtype=torch.long)
    for i, enc in enumerate(end_encs):
        l = enc.input_ids.shape[1]
        padded[i, :l] = enc.input_ids[0]

    # Repeat prompt for each ending
    prompt_rep = prompt_ids.expand(len(endings), -1)  # [num_endings, prompt_len]
    return prompt_rep, padded, end_len


def main():
    p = argparse.ArgumentParser(description="HellaSwag evaluation")
    p.add_argument("--draft-model", default="gpt2")
    p.add_argument("--scorer-model", default="gpt2-large")
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--num-diffusion-steps", type=int, default=50)
    p.add_argument("--max-examples", type=int, default=1000)
    p.add_argument("--max-prompt-len", type=int, default=128)
    p.add_argument("--split", default="validation")
    p.add_argument("--no-refine", action="store_true", help="Score draft with scorer model only, no MDLM refinement")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    print(f"Loading draft model ({args.draft_model})...")
    draft_tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
    draft_tokenizer.pad_token = draft_tokenizer.eos_token
    draft_model = AutoModelForCausalLM.from_pretrained(args.draft_model).eval().to(device)

    print(f"Loading scorer ({args.scorer_model})...")
    scorer_model = AutoModelForCausalLM.from_pretrained(args.scorer_model).eval().to(device)

    print("Loading MDLM refiner...")
    cfg = Config(
        gpt2_model=args.draft_model,
        tau=args.tau,
        masking_strategy="threshold",
        num_diffusion_steps=args.num_diffusion_steps,
        device=args.device,
    )
    masker = SequenceMasker(cfg)
    refiner = MDLMRefiner(cfg)

    print("Loading HellaSwag...")
    dataset = load_dataset("Rowan/hellaswag", split=args.split, trust_remote_code=True)

    draft_correct = 0
    refined_correct = 0
    skipped = 0
    total = 0

    for ex in tqdm(dataset, total=min(args.max_examples, len(dataset))):
        if total >= args.max_examples:
            break

        ctx = ex["activity_label"] + ": " + ex["ctx"]
        endings = ex["endings"]
        label = int(ex["label"])

        result = tokenize_example(draft_tokenizer, ctx, endings, args.max_prompt_len, device)
        if result is None:
            skipped += 1
            continue

        prompt_ids, ending_ids, end_len = result
        prompt_len = prompt_ids.shape[1]

        # Score endings with draft model
        draft_lp, token_probs, token_entropies = score_endings(
            draft_model, draft_tokenizer, prompt_ids, ending_ids, device
        )
        draft_pred = draft_lp.argmax().item()
        draft_correct += int(draft_pred == label)

        if args.no_refine:
            # Score original endings with scorer model directly (no refinement)
            scorer_vocab = scorer_model.config.vocab_size
            full_ids = torch.cat([prompt_ids, ending_ids], dim=1).clamp(max=scorer_vocab - 1)
            refined_lp = score_refined(scorer_model, prompt_ids, full_ids, prompt_len, device)
        else:
            # Build DraftOutput, mask, refine
            draft_out = build_draft_output(prompt_ids, ending_ids, token_probs, token_entropies)
            masked = masker.mask(draft_out)
            refined = refiner.refine(masked)

            # Score refined endings with scorer model
            scorer_vocab = scorer_model.config.vocab_size
            refined_ids = refined.token_ids.clamp(max=scorer_vocab - 1)
            refined_lp = score_refined(scorer_model, prompt_ids, refined_ids, prompt_len, device)

        refined_pred = refined_lp.argmax().item()
        refined_correct += int(refined_pred == label)

        total += 1

    mode = "no-refine (scorer only)" if args.no_refine else "GPT-2 + MDLM + scorer"
    print(f"\n=== HellaSwag Results ({total} examples, {skipped} skipped) ===")
    print(f"  Draft model : {args.draft_model}")
    print(f"  Scorer model: {args.scorer_model}")
    print(f"  Draft accuracy   : {draft_correct/total:.4f}  ({draft_correct}/{total})")
    print(f"  Refined accuracy : {refined_correct/total:.4f}  ({refined_correct}/{total})  [{mode}]")
    print(f"  Delta            : {(refined_correct - draft_correct)/total:+.4f}")


if __name__ == "__main__":
    main()
