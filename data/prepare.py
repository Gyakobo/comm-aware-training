"""Tokenize TinyStories with the GPT-2 tokenizer into train.bin / val.bin (uint16).

  python data/prepare.py                      # full dataset (~470M train tokens)
  python data/prepare.py --max_docs 50000     # small subset for laptop development
"""
import argparse
import os

import numpy as np
import tiktoken
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "tinystories"))
p.add_argument("--max_docs", type=int, default=None)
p.add_argument("--num_proc", type=int, default=max(1, os.cpu_count() // 2))
a = p.parse_args()

enc = tiktoken.get_encoding("gpt2")
os.makedirs(a.out, exist_ok=True)

for split, hf_split in [("train", "train"), ("val", "validation")]:
    ds = load_dataset("roneneldan/TinyStories", split=hf_split)
    if a.max_docs:
        ds = ds.select(range(min(a.max_docs if split == "train" else a.max_docs // 20, len(ds))))
    ds = ds.map(lambda ex: {"ids": enc.encode_ordinary(ex["text"]) + [enc.eot_token]},
                remove_columns=ds.column_names, num_proc=a.num_proc, desc=f"tokenizing {split}")
    n = sum(len(x) for x in ds["ids"])
    arr = np.memmap(os.path.join(a.out, f"{split}.bin"), dtype=np.uint16, mode="w+", shape=(n,))
    i = 0
    for ids in ds["ids"]:
        arr[i:i + len(ids)] = ids
        i += len(ids)
    arr.flush()
    print(f"{split}: {n:,} tokens -> {a.out}/{split}.bin")
