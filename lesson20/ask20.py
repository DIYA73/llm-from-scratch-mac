"""Lesson 20: ask your instruction-tuned GPT-2 anything.

    python ask20.py 'Give three tips for staying healthy.'
    python ask20.py 'Translate the sentence into French.' 'Where is the station?'

The first argument is the instruction; the second, if you give one, is the input.
Put each one in single quotes: zsh treats ! inside double quotes specially.
Add --cpu to use the CPU instead of your Mac's GPU.
Run demo20.py first: it fine-tunes the model and saves it.
"""
import sys
from pathlib import Path

import torch

from lesson20 import answer, format_input, load_finetuned

HERE = Path(__file__).resolve().parent
saved = [p for p in (HERE / "gpt2-medium-sft.pth", HERE / "gpt2-small-sft.pth") if p.exists()]
args = [a for a in sys.argv[1:] if a != "--cpu"]
if not saved:
    raise SystemExit("No fine-tuned model yet: run demo20.py first, it trains one and saves it.")
if not args:
    raise SystemExit(__doc__)

device = "mps" if torch.backends.mps.is_available() and "--cpu" not in sys.argv else "cpu"
model, tokenizer = load_finetuned(saved[0], device)
entry = {"instruction": args[0], "input": args[1] if len(args) > 1 else ""}
print(format_input(entry) + "\n\n### Response:")
print(answer(model, tokenizer, entry, device))
