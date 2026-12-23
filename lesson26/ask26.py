"""Lesson 26: ask your Lesson 20 model and your DPO model the same thing, side by side.

    python ask26.py 'Give three tips for staying healthy.'
    python ask26.py 'Rewrite the sentence in passive voice.' 'The cat chased the mouse.'

The first argument is the instruction; the second, if you give one, is the input.
Put each one in single quotes: zsh treats ! inside double quotes specially.
Add --cpu to use the CPU instead of your Mac's GPU. Run demo26.py first: it trains and saves the DPO model.
"""
import sys
from pathlib import Path

import torch

import lesson26          # puts lessons 17, 18 and 20 on the path
from lesson20 import answer, format_input, load_finetuned

HERE = Path(__file__).resolve().parent
pairs = [(HERE.parent / "lesson20" / f"gpt2-{size}-sft.pth", HERE / f"gpt2-{size}-dpo.pth") for size in ("medium", "small")]
found = [(sft, dpo) for sft, dpo in pairs if sft.exists() and dpo.exists()]
args = [a for a in sys.argv[1:] if a != "--cpu"]
if not found:
    raise SystemExit("No DPO model yet: run demo26.py first, it trains one and saves it.")
if not args:
    raise SystemExit(__doc__)

device = "mps" if torch.backends.mps.is_available() and "--cpu" not in sys.argv else "cpu"
sft_path, dpo_path = found[0]
entry = {"instruction": args[0], "input": args[1] if len(args) > 1 else ""}
print(format_input(entry) + "\n")
for label, path in (("Lesson 20 (instruction-tuned)", sft_path), ("Lesson 26 (+ DPO)", dpo_path)):
    model, tokenizer = load_finetuned(path, device)
    print(f"{label}:\n   {answer(model, tokenizer, entry, device)}")
    del model
