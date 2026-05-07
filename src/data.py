from __future__ import annotations

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset

from .config import Config


class WikiTextDataset(Dataset):
    """Non-overlapping chunks of WikiText-103.

    Each item is a LongTensor of shape (prompt_len,) — the prompt tokens
    that GPT-2 will condition on. The corresponding generated continuation
    lives outside this dataset; GPT-2 generates it freely.
    """

    def __init__(self, config: Config):
        self.prompt_len = config.prompt_len
        self.chunk_len = config.prompt_len + config.gen_len

        tokenizer = AutoTokenizer.from_pretrained(config.gpt2_model)
        tokenizer.pad_token = tokenizer.eos_token

        raw = load_dataset("wikitext", "wikitext-103-raw-v1", split=config.wikitext_split)

        # Concatenate all text, tokenize once, then chunk
        full_text = "\n\n".join(
            doc for doc in raw["text"] if doc.strip()
        )
        token_ids = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=False,
        ).input_ids.squeeze(0)  # [total_tokens]

        # Drop the incomplete tail chunk
        n_chunks = len(token_ids) // self.chunk_len
        self.chunks = token_ids[: n_chunks * self.chunk_len].view(n_chunks, self.chunk_len)

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> torch.LongTensor:
        return self.chunks[idx, : self.prompt_len]


def make_dataloader(config: Config) -> DataLoader:
    dataset = WikiTextDataset(config)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
