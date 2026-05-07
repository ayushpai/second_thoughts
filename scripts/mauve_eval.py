#!/usr/bin/env python3
"""MAUVE evaluation for Second Thoughts pipeline with full per-document logging.

Compares 4 conditions against human WikiText-103 continuations:
  1. GPT-2 draft only
  2. Hybrid: GPT-2 + MDLM refine (50 steps)
  3. MDLM only (50 steps)
  4. MDLM only (200 steps)

Saves per-document outputs (texts + timings + FLOP estimates) to JSON.
Use --from-json to recompute MAUVE from a saved JSON without re-running generation.
"""

import argparse
import json
import os
import sys
import time
from argparse import Namespace

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import mauve as mauve_lib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.generator import DraftOutput
from src.masker import SequenceMasker
from src.refiner import MDLMRefiner


# --------------------------------------------------------------------------- #
# FLOP estimation (Kaplan 2N approximation)
# --------------------------------------------------------------------------- #

def gpt2_generation_flops(num_params, prompt_len, gen_len):
    return 2.0 * num_params * gen_len * (prompt_len + gen_len / 2)


def mdlm_diffusion_flops(num_params, seq_len, num_steps):
    return 2.0 * num_params * seq_len * num_steps


# --------------------------------------------------------------------------- #
# Generation helpers
# --------------------------------------------------------------------------- #

def generate_draft(model, tokenizer, prompt_ids, gen_len, device):
    prompt_ids = prompt_ids.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    output = model.generate(
        prompt_ids,
        max_new_tokens=gen_len,
        output_scores=True,
        return_dict_in_generate=True,
        do_sample=True,
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    scores = torch.stack(output.scores, dim=1)
    probs = F.softmax(scores, dim=-1)
    full_ids = output.sequences
    gen_ids = full_ids[:, prompt_ids.shape[1]:]
    token_probs = probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
    token_entropies = -(probs * (probs + 1e-10).log()).sum(dim=-1)
    return full_ids, token_probs, token_entropies, elapsed


def refine(masker, refiner, draft_out, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    masked = masker.mask(draft_out)
    refined = refiner.refine(masked)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return refined.token_ids, masked.mask_fraction, elapsed


# --------------------------------------------------------------------------- #
# MAUVE computation
# --------------------------------------------------------------------------- #

def compute_all_mauve(human_texts, draft_texts, hybrid_texts, mdlm_only_texts, gen_len, mdlm_steps):
    results = {}

    print("  MAUVE: human vs GPT-2 draft...")
    results["draft"] = mauve_lib.compute_mauve(
        p_text=human_texts, q_text=draft_texts,
        featurize_model_name="gpt2", max_text_length=gen_len, verbose=False,
    ).mauve

    print("  MAUVE: human vs hybrid refined...")
    results["hybrid"] = mauve_lib.compute_mauve(
        p_text=human_texts, q_text=hybrid_texts,
        featurize_model_name="gpt2", max_text_length=gen_len, verbose=False,
    ).mauve

    mdlm_only_scores = {}
    for steps in mdlm_steps:
        print(f"  MAUVE: human vs MDLM-only ({steps} steps)...")
        mdlm_only_scores[str(steps)] = mauve_lib.compute_mauve(
            p_text=human_texts, q_text=mdlm_only_texts[steps],
            featurize_model_name="gpt2", max_text_length=gen_len, verbose=False,
        ).mauve
    results["mdlm_only"] = mdlm_only_scores
    return results


# --------------------------------------------------------------------------- #
# Result persistence
# --------------------------------------------------------------------------- #

def tensor_to_list(x):
    return x.detach().cpu().tolist()


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def build_aggregate(
    per_doc_records,
    args,
    gpt2_params,
    mdlm_params,
    chunk_len,
    mauve_results=None,
):
    draft_times = [r["draft"]["time_seconds"] for r in per_doc_records]
    hybrid_times = [r["hybrid"]["total_time_seconds"] for r in per_doc_records]
    hybrid_refine_times = [r["hybrid"]["refine_time_seconds"] for r in per_doc_records]
    mdlm_only_times_agg = {
        str(s): [r["mdlm_only"][str(s)]["time_seconds"] for r in per_doc_records]
        for s in args.mdlm_only_steps
    }

    aggregate = {
        "num_documents": len(per_doc_records),
        "config": {
            "gpt2_model": args.gpt2_model,
            "tau": args.tau,
            "prompt_len": args.prompt_len,
            "gen_len": args.gen_len,
            "min_doc_len": args.min_doc_len,
            "hybrid_steps": args.hybrid_steps,
            "mdlm_only_steps": args.mdlm_only_steps,
            "gpt2_params": gpt2_params,
            "mdlm_params": mdlm_params,
            "seed": args.seed,
            "device": args.device,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
        },
        "timing_seconds": {
            "draft_mean": mean(draft_times),
            "hybrid_total_mean": mean(hybrid_times),
            "hybrid_refine_only_mean": mean(hybrid_refine_times),
            "mdlm_only_mean": {str(s): mean(ts) for s, ts in mdlm_only_times_agg.items()},
        },
        "flops_per_doc": {
            "draft": gpt2_generation_flops(gpt2_params, args.prompt_len, args.gen_len),
            "hybrid": gpt2_generation_flops(gpt2_params, args.prompt_len, args.gen_len)
                      + mdlm_diffusion_flops(mdlm_params, chunk_len, args.hybrid_steps),
            "mdlm_only": {
                str(s): mdlm_diffusion_flops(mdlm_params, chunk_len, s)
                for s in args.mdlm_only_steps
            },
        },
        "hybrid_mask_fraction_mean": mean([r["hybrid"]["mask_fraction"] for r in per_doc_records]),
        "mdlm_only_mask_fraction_mean": {
            str(s): mean([r["mdlm_only"][str(s)]["mask_fraction"] for r in per_doc_records])
            for s in args.mdlm_only_steps
        },
    }

    if mauve_results is not None:
        aggregate["mauve"] = {
            "draft": mauve_results["draft"],
            "hybrid": mauve_results["hybrid"],
            "hybrid_minus_draft": mauve_results["hybrid"] - mauve_results["draft"],
            "mdlm_only": mauve_results["mdlm_only"],
        }

    return aggregate


def save_results(path, aggregate, per_doc_records, status):
    output = {
        "status": status,
        "aggregate": aggregate,
        "per_document": per_doc_records,
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(output, f, indent=2)
    os.replace(tmp_path, path)


def compact_record(record):
    return {
        "sample_idx": record.get("sample_idx"),
        "doc_idx": record["doc_idx"],
        "draft": {
            "time_seconds": record["draft"]["time_seconds"],
            "flops": record["draft"]["flops"],
        },
        "hybrid": {
            "draft_time_seconds": record["hybrid"]["draft_time_seconds"],
            "refine_time_seconds": record["hybrid"]["refine_time_seconds"],
            "total_time_seconds": record["hybrid"]["total_time_seconds"],
            "total_flops": record["hybrid"]["total_flops"],
            "mask_fraction": record["hybrid"]["mask_fraction"],
        },
        "mdlm_only": {
            str(steps): {
                "time_seconds": values["time_seconds"],
                "flops": values["flops"],
                "mask_fraction": values["mask_fraction"],
            }
            for steps, values in record["mdlm_only"].items()
        },
    }


def sample_record(record):
    return {
        "sample_idx": record.get("sample_idx"),
        "doc_idx": record["doc_idx"],
        "prompt": record["prompt"],
        "human": record["human"],
        "draft": record["draft"]["text"],
        "hybrid": record["hybrid"]["text"],
        "mdlm_only": {
            str(steps): values["text"]
            for steps, values in record["mdlm_only"].items()
        },
    }


def save_compact_results(path, aggregate, per_doc_records, status, num_samples):
    output = {
        "status": status,
        "aggregate": aggregate,
        "samples": [sample_record(r) for r in per_doc_records[:num_samples]],
        "per_document_metrics": [compact_record(r) for r in per_doc_records],
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(output, f, indent=2)
    os.replace(tmp_path, path)


def save_output(path, aggregate, per_doc_records, status, args):
    if args.compact_output:
        save_compact_results(path, aggregate, per_doc_records, status, args.num_saved_samples)
    else:
        save_results(path, aggregate, per_doc_records, status)


def load_resume_records(path, args):
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        saved = json.load(f)
    records = saved.get("per_document", [])
    if not records:
        return []

    config = saved.get("aggregate", {}).get("config", {})
    checks = {
        "gpt2_model": args.gpt2_model,
        "tau": args.tau,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "hybrid_steps": args.hybrid_steps,
        "mdlm_only_steps": args.mdlm_only_steps,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
    }
    mismatches = {
        k: (config.get(k), v)
        for k, v in checks.items()
        if k in config and config.get(k) != v
    }
    if mismatches:
        details = ", ".join(f"{k}: saved={old!r} current={new!r}" for k, (old, new) in mismatches.items())
        raise ValueError(
            f"Refusing to resume from {path} because config differs ({details}). "
            "Use a different --output-json or pass --no-resume to start over."
        )

    required_mdlm_steps = {str(s) for s in args.mdlm_only_steps}
    usable_records = []
    for record in records:
        if required_mdlm_steps.issubset(set(record.get("mdlm_only", {}).keys())):
            usable_records.append(record)
    return usable_records[:args.num_docs]


def records_to_text_lists(per_doc_records, mdlm_steps):
    human_texts = [r["human"] for r in per_doc_records]
    draft_texts = [r["draft"]["text"] for r in per_doc_records]
    hybrid_texts = [r["hybrid"]["text"] for r in per_doc_records]
    mdlm_only_texts = {
        s: [r["mdlm_only"][str(s)]["text"] for r in per_doc_records]
        for s in mdlm_steps
    }
    return human_texts, draft_texts, hybrid_texts, mdlm_only_texts


def merge_json_outputs(paths):
    records_by_key = {}
    config = None
    for path in paths:
        with open(path) as f:
            saved = json.load(f)
        shard_config = saved.get("aggregate", {}).get("config", {})
        if config is None:
            config = dict(shard_config)
        for record in saved.get("per_document", []):
            key = record.get("sample_idx", record["doc_idx"])
            records_by_key[key] = record

    per_doc_records = [
        records_by_key[k]
        for k in sorted(records_by_key)
    ]
    if not per_doc_records:
        raise ValueError("No per-document records found in merge inputs")

    config = config or {}
    mdlm_steps = sorted(int(s) for s in per_doc_records[0]["mdlm_only"].keys())
    args = Namespace(
        gpt2_model=config.get("gpt2_model", "gpt2"),
        tau=config.get("tau", 0.03),
        prompt_len=config.get("prompt_len", 32),
        gen_len=config.get("gen_len", 128),
        min_doc_len=config.get("min_doc_len", 64),
        hybrid_steps=config.get("hybrid_steps", 50),
        mdlm_only_steps=mdlm_steps,
        seed=config.get("seed", 42),
        device=config.get("device", "cuda"),
        num_shards=1,
        shard_index=0,
    )
    chunk_len = args.prompt_len + args.gen_len
    gpt2_params = config.get("gpt2_params") or 0
    mdlm_params = config.get("mdlm_params") or 0
    return per_doc_records, args, gpt2_params, mdlm_params, chunk_len


# --------------------------------------------------------------------------- #
# Summary printing
# --------------------------------------------------------------------------- #

def resolve_device(device_arg):
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def print_summary(aggregate, mauve_results, per_doc_records):
    n = aggregate["num_documents"]
    cfg = aggregate["config"]
    flops = aggregate["flops_per_doc"]
    timing = aggregate["timing_seconds"]
    mdlm_steps = cfg["mdlm_only_steps"]

    print(f"\n=== Aggregate Results ({n} docs) ===")

    print(f"\nMAUVE scores (higher = closer to human text):")
    print(f"  GPT-2 draft         : {mauve_results['draft']:.4f}")
    print(f"  Hybrid (GPT-2+MDLM) : {mauve_results['hybrid']:.4f}  (delta {mauve_results['hybrid'] - mauve_results['draft']:+.4f})")
    for s in mdlm_steps:
        print(f"  MDLM-only {s:>3} steps  : {mauve_results['mdlm_only'][str(s)]:.4f}")

    print(f"\nMean wallclock per document (seconds):")
    print(f"  GPT-2 draft         : {timing['draft_mean']:.3f}s")
    print(f"  Hybrid total        : {timing['hybrid_total_mean']:.3f}s  (refine only: {timing['hybrid_refine_only_mean']:.3f}s)")
    for s in mdlm_steps:
        print(f"  MDLM-only {s:>3} steps  : {timing['mdlm_only_mean'][str(s)]:.3f}s")

    print(f"\nFLOPs per document (Kaplan 2N approx):")
    print(f"  GPT-2 draft         : {flops['draft']/1e9:.2f} GFLOPs")
    print(f"  Hybrid              : {flops['hybrid']/1e9:.2f} GFLOPs")
    for s in mdlm_steps:
        print(f"  MDLM-only {s:>3} steps  : {flops['mdlm_only'][str(s)]/1e9:.2f} GFLOPs")

    hybrid_mf = [r["hybrid"]["mask_fraction"] for r in per_doc_records]
    print(f"\nHybrid mask fraction (mean): {mean(hybrid_mf):.3f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt2-model", default="gpt2")
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument("--min-doc-len", type=int, default=64)
    p.add_argument("--num-docs", type=int, default=500)
    p.add_argument("--hybrid-steps", type=int, default=50)
    p.add_argument("--mdlm-only-steps", type=int, nargs="+", default=[50, 200])
    p.add_argument("--num-shards", type=int, default=1,
                   help="Split generation across this many independent processes")
    p.add_argument("--shard-index", type=int, default=0,
                   help="Shard index for this process, in [0, num_shards)")
    p.add_argument("--output-json", default="results/mauve_full.json")
    p.add_argument("--save-every", type=int, default=1,
                   help="Save partial JSON after this many collected docs during generation")
    p.add_argument("--resume", dest="resume", action="store_true", default=True,
                   help="Resume generation from --output-json if it already has per-document records")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="Ignore existing --output-json and start generation from scratch")
    p.add_argument("--from-json", default=None,
                   help="Skip generation, reload from this JSON and recompute MAUVE only")
    p.add_argument("--merge-jsons", nargs="+", default=None,
                   help="Merge sharded JSON outputs, recompute MAUVE, and save --output-json")
    p.add_argument("--skip-mauve", action="store_true",
                   help="Stop after generation/checkpointing without computing MAUVE")
    p.add_argument("--compact-output", action="store_true",
                   help="Save aggregate metrics plus samples, not every generation/token array")
    p.add_argument("--num-saved-samples", type=int, default=1,
                   help="Number of example generations to save when --compact-output is set")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")

    output_dir = os.path.dirname(args.output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)

    device_str = str(device)

    # ------------------------------------------------------------------ #
    # Merge path: combine sharded JSONs, then compute MAUVE once
    # ------------------------------------------------------------------ #
    if args.merge_jsons:
        print(f"Merging {len(args.merge_jsons)} JSON files...")
        per_doc_records, merge_args, gpt2_params, mdlm_params, chunk_len = merge_json_outputs(
            args.merge_jsons
        )
        human_texts, draft_texts, hybrid_texts, mdlm_only_texts = records_to_text_lists(
            per_doc_records, merge_args.mdlm_only_steps
        )
        print(f"Merged {len(per_doc_records)} documents. Computing MAUVE scores...")
        mauve_results = compute_all_mauve(
            human_texts,
            draft_texts,
            hybrid_texts,
            mdlm_only_texts,
            merge_args.gen_len,
            merge_args.mdlm_only_steps,
        )
        aggregate = build_aggregate(
            per_doc_records,
            merge_args,
            gpt2_params,
            mdlm_params,
            chunk_len,
            mauve_results=mauve_results,
        )
        save_output(args.output_json, aggregate, per_doc_records, "complete", args)
        print(f"\nMerged results saved to {args.output_json}")
        print_summary(aggregate, mauve_results, per_doc_records)
        return

    # ------------------------------------------------------------------ #
    # Fast path: reload from saved JSON, recompute MAUVE only (~10 min)
    # ------------------------------------------------------------------ #
    if args.from_json:
        print(f"Loading texts from {args.from_json}...")
        with open(args.from_json) as f:
            saved = json.load(f)
        per_doc_records = saved.get("per_document", [])
        if not per_doc_records:
            raise ValueError(f"No per-document records found in {args.from_json}")
        mdlm_steps = sorted(int(s) for s in per_doc_records[0]["mdlm_only"].keys())
        saved_gen_len = saved.get("aggregate", {}).get("config", {}).get("gen_len", args.gen_len)
        human_texts, draft_texts, hybrid_texts, mdlm_only_texts = records_to_text_lists(
            per_doc_records, mdlm_steps
        )
        print(f"Loaded {len(per_doc_records)} documents. Computing MAUVE scores...")
        mauve_results = compute_all_mauve(
            human_texts, draft_texts, hybrid_texts, mdlm_only_texts, saved_gen_len, mdlm_steps
        )
        saved.setdefault("aggregate", {})["mauve"] = {
            "draft": mauve_results["draft"],
            "hybrid": mauve_results["hybrid"],
            "hybrid_minus_draft": mauve_results["hybrid"] - mauve_results["draft"],
            "mdlm_only": mauve_results["mdlm_only"],
        }
        if args.output_json:
            save_output(args.output_json, saved["aggregate"], per_doc_records, "complete", args)
            print(f"\nUpdated results saved to {args.output_json}")
        print_summary(saved["aggregate"], mauve_results, per_doc_records)
        return

    # ------------------------------------------------------------------ #
    # Full run: generate then compute MAUVE
    # ------------------------------------------------------------------ #
    print(f"Loading GPT-2 ({args.gpt2_model})...")
    tokenizer = AutoTokenizer.from_pretrained(args.gpt2_model)
    tokenizer.pad_token = tokenizer.eos_token
    gpt2 = AutoModelForCausalLM.from_pretrained(args.gpt2_model).eval().to(device)
    gpt2_params = sum(p_.numel() for p_ in gpt2.parameters())

    print(f"Loading MDLM refiner (hybrid: tau={args.tau}, steps={args.hybrid_steps})...")
    cfg_hybrid = Config(
        gpt2_model=args.gpt2_model,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        tau=args.tau,
        masking_strategy="threshold",
        num_diffusion_steps=args.hybrid_steps,
        device=device_str,
        seed=args.seed,
    )
    masker_hybrid = SequenceMasker(cfg_hybrid)
    refiner_hybrid = MDLMRefiner(cfg_hybrid)
    mdlm_params = sum(p_.numel() for p_ in refiner_hybrid.model.parameters())

    # MDLM-only refiners share weights, differ only in num_steps and tau=1.0
    mdlm_only_maskers, mdlm_only_refiners = {}, {}
    for steps in args.mdlm_only_steps:
        cfg_only = Config(
            gpt2_model=args.gpt2_model,
            prompt_len=args.prompt_len,
            gen_len=args.gen_len,
            tau=1.0,
            masking_strategy="threshold",
            num_diffusion_steps=steps,
            device=device_str,
            seed=args.seed,
        )
        mdlm_only_maskers[steps] = SequenceMasker(cfg_only)
        r = MDLMRefiner.__new__(MDLMRefiner)
        r.config = cfg_only
        r.device = device
        r.mask_id = cfg_only.mdlm_mask_id
        r.model = refiner_hybrid.model
        mdlm_only_refiners[steps] = r

    print(f"GPT-2 params: {gpt2_params/1e6:.1f}M  |  MDLM params: {mdlm_params/1e6:.1f}M")

    print("Loading WikiText-103 test split...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    chunk_len = args.prompt_len + args.gen_len

    per_doc_records = load_resume_records(args.output_json, args) if args.resume else []
    if per_doc_records:
        print(f"Resuming from {args.output_json}: loaded {len(per_doc_records)} saved documents.")
    human_texts, draft_texts, hybrid_texts, mdlm_only_texts = records_to_text_lists(
        per_doc_records, args.mdlm_only_steps
    )
    completed_sample_idxs = {
        r["sample_idx"] for r in per_doc_records
        if "sample_idx" in r
    }
    completed_doc_idxs = {r["doc_idx"] for r in per_doc_records}

    collected = len(per_doc_records)
    shard_total = sum(
        1 for sample_idx in range(args.num_docs)
        if sample_idx % args.num_shards == args.shard_index
    )
    pbar = tqdm(total=shard_total, initial=collected, desc="Generating")

    eligible_idx = 0
    for doc_idx, doc in enumerate(dataset):
        if collected >= shard_total:
            break
        text = doc["text"].strip()
        if not text:
            continue
        enc = tokenizer(text, return_tensors="pt", truncation=False, add_special_tokens=False)
        ids = enc.input_ids.squeeze(0)
        if len(ids) < args.min_doc_len:
            continue
        human_ids = ids[args.prompt_len: chunk_len]
        if len(human_ids) < args.gen_len:
            continue
        sample_idx = eligible_idx
        eligible_idx += 1
        if sample_idx >= args.num_docs:
            break
        if sample_idx % args.num_shards != args.shard_index:
            continue
        if sample_idx in completed_sample_idxs or doc_idx in completed_doc_idxs:
            continue

        human_text = tokenizer.decode(human_ids[:args.gen_len], skip_special_tokens=True)
        prompt_ids = ids[:args.prompt_len].unsqueeze(0)

        # GPT-2 draft
        with torch.no_grad():
            full_ids, token_probs, token_entropies, draft_time = generate_draft(
                gpt2, tokenizer, prompt_ids, args.gen_len, device
            )
        draft_text = tokenizer.decode(full_ids[0, args.prompt_len:], skip_special_tokens=True)
        draft_flops = gpt2_generation_flops(gpt2_params, args.prompt_len, args.gen_len)

        draft_out = DraftOutput(
            token_ids=full_ids,
            token_probs=token_probs,
            token_entropies=token_entropies,
            prompt_len=args.prompt_len,
        )

        # Hybrid
        refined_ids, hybrid_mf, hybrid_refine_time = refine(
            masker_hybrid, refiner_hybrid, draft_out, device
        )
        hybrid_text = tokenizer.decode(
            refined_ids[0, args.prompt_len:].clamp(max=tokenizer.vocab_size - 1),
            skip_special_tokens=True,
        )
        hybrid_total_time = draft_time + hybrid_refine_time
        hybrid_total_flops = draft_flops + mdlm_diffusion_flops(
            mdlm_params, chunk_len, args.hybrid_steps
        )

        # MDLM-only (each step count)
        mdlm_only_records = {}
        for steps in args.mdlm_only_steps:
            mo_ids, mo_mf, mo_time = refine(
                mdlm_only_maskers[steps], mdlm_only_refiners[steps], draft_out, device
            )
            mo_text = tokenizer.decode(
                mo_ids[0, args.prompt_len:].clamp(max=tokenizer.vocab_size - 1),
                skip_special_tokens=True,
            )
            mo_flops = mdlm_diffusion_flops(mdlm_params, chunk_len, steps)
            mdlm_only_texts[steps].append(mo_text)
            mdlm_only_records[str(steps)] = {
                "text": mo_text,
                "generated_token_ids": tensor_to_list(mo_ids[0, args.prompt_len:]),
                "full_token_ids": tensor_to_list(mo_ids[0]),
                "time_seconds": mo_time,
                "flops": mo_flops,
                "mask_fraction": mo_mf,
            }

        human_texts.append(human_text)
        draft_texts.append(draft_text)
        hybrid_texts.append(hybrid_text)

        per_doc_records.append({
            "sample_idx": sample_idx,
            "doc_idx": doc_idx,
            "prompt": tokenizer.decode(prompt_ids[0], skip_special_tokens=True),
            "prompt_token_ids": tensor_to_list(prompt_ids[0]),
            "human": human_text,
            "human_token_ids": tensor_to_list(human_ids[:args.gen_len]),
            "draft": {
                "text": draft_text,
                "generated_token_ids": tensor_to_list(full_ids[0, args.prompt_len:]),
                "full_token_ids": tensor_to_list(full_ids[0]),
                "token_probs": tensor_to_list(token_probs[0]),
                "token_entropies": tensor_to_list(token_entropies[0]),
                "time_seconds": draft_time,
                "flops": draft_flops,
            },
            "hybrid": {
                "text": hybrid_text,
                "generated_token_ids": tensor_to_list(refined_ids[0, args.prompt_len:]),
                "full_token_ids": tensor_to_list(refined_ids[0]),
                "draft_time_seconds": draft_time,
                "refine_time_seconds": hybrid_refine_time,
                "total_time_seconds": hybrid_total_time,
                "total_flops": hybrid_total_flops,
                "mask_fraction": hybrid_mf,
            },
            "mdlm_only": mdlm_only_records,
        })
        collected += 1
        pbar.update(1)
        if args.save_every > 0 and collected % args.save_every == 0:
            aggregate = build_aggregate(
                per_doc_records,
                args,
                gpt2_params,
                mdlm_params,
                chunk_len,
            )
            save_output(args.output_json, aggregate, per_doc_records, "generation_in_progress", args)
    pbar.close()

    if collected == 0:
        raise RuntimeError(
            "No documents collected. Try lowering --min-doc-len / --prompt-len / --gen-len "
            "or reducing --num-docs."
        )

    aggregate = build_aggregate(
        per_doc_records,
        args,
        gpt2_params,
        mdlm_params,
        chunk_len,
    )
    save_output(args.output_json, aggregate, per_doc_records, "generation_complete_pending_mauve", args)
    print(f"\nGeneration results saved to {args.output_json}")
    if args.skip_mauve:
        return

    print(f"\nCollected {collected} documents. Computing MAUVE scores...")
    mauve_results = compute_all_mauve(
        human_texts, draft_texts, hybrid_texts, mdlm_only_texts,
        args.gen_len, args.mdlm_only_steps
    )

    aggregate = build_aggregate(
        per_doc_records,
        args,
        gpt2_params,
        mdlm_params,
        chunk_len,
        mauve_results=mauve_results,
    )
    save_output(args.output_json, aggregate, per_doc_records, "complete", args)
    print(f"\nFull results saved to {args.output_json}")
    print_summary(aggregate, mauve_results, per_doc_records)


if __name__ == "__main__":
    main()
