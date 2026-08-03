#!/usr/bin/env python3
"""
Convert HuggingFace GPT-2 weights to Infera .bin format.

Usage:
  pip install torch transformers
  python scripts/convert_gpt2_to_bin.py --out weights/gpt2_124m.bin --tokenizer-dir tokenizer/

Exports:
  - weights/gpt2_124m.bin
  - tokenizer/vocab.json
  - tokenizer/merges.txt
"""

import argparse
import json
import struct
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel


MAGIC = 0x32425447  # 'GPT2'
VERSION = 1


def write_header(f, cfg):
    f.write(
        struct.pack(
            "<IIiiiii",
            MAGIC,
            VERSION,
            cfg["vocab_size"],
            cfg["n_ctx"],
            cfg["n_embd"],
            cfg["n_layer"],
            cfg["n_head"],
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out", default="weights/gpt2_124m.bin")
    ap.add_argument("--tokenizer-dir", default="tokenizer")
    args = ap.parse_args()

    print(f"Loading {args.model}...")
    model = GPT2LMHeadModel.from_pretrained(args.model)
    sd = model.state_dict()
    cfg = model.config

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok_dir = Path(args.tokenizer_dir)
    tok_dir.mkdir(parents=True, exist_ok=True)

    vocab = model.config.vocab_size
    with open(tok_dir / "vocab.json", "w", encoding="utf-8") as vf:
        json.dump(model.tokenizer.get_vocab(), vf, ensure_ascii=False)

    merges = model.tokenizer.bpe_ranks
    items = sorted(merges.items(), key=lambda kv: kv[1])
    with open(tok_dir / "merges.txt", "w", encoding="utf-8") as mf:
        mf.write("#version: 0.2\n")
        for pair, _ in items:
            mf.write(pair[0] + " " + pair[1] + "\n")

    with out_path.open("wb") as f:
        write_header(
            f,
            {
                "vocab_size": cfg.vocab_size,
                "n_ctx": cfg.n_positions,
                "n_embd": cfg.n_embd,
                "n_layer": cfg.n_layer,
                "n_head": cfg.n_head,
            },
        )

        tensors = []
        tensors.append(sd["transformer.wte.weight"])  # [V, C]
        tensors.append(sd["transformer.wpe.weight"])  # [T, C]
        tensors.append(sd["transformer.ln_f.weight"])
        tensors.append(sd["transformer.ln_f.bias"])

        for i in range(cfg.n_layer):
            p = f"transformer.h.{i}."
            tensors.append(sd[p + "ln_1.weight"])
            tensors.append(sd[p + "ln_1.bias"])
            tensors.append(sd[p + "attn.c_attn.weight"])
            tensors.append(sd[p + "attn.c_attn.bias"])
            tensors.append(sd[p + "attn.c_proj.weight"])
            tensors.append(sd[p + "attn.c_proj.bias"])
            tensors.append(sd[p + "ln_2.weight"])
            tensors.append(sd[p + "ln_2.bias"])
            tensors.append(sd[p + "mlp.c_fc.weight"])
            tensors.append(sd[p + "mlp.c_fc.bias"])
            tensors.append(sd[p + "mlp.c_proj.weight"])
            tensors.append(sd[p + "mlp.c_proj.bias"])

        for t in tensors:
            f.write(t.detach().cpu().float().numpy().tobytes())

    nbytes = out_path.stat().st_size
    print(f"Wrote {out_path} ({nbytes / 1e6:.1f} MB)")
    print(f"Tokenizer files in {tok_dir}/")


if __name__ == "__main__":
    main()
