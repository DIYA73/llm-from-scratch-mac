"""Lesson 21: your LoRA spam detector next to Lesson 19's, on any message you type.

    python classify21.py 'Free entry to win a holiday, text WIN to 80086'
    python classify21.py 'Running late, start without me' 'Another message'

Put each message in single quotes: zsh treats ! inside double quotes specially.
Run demo21.py first: it trains the LoRA adapter and saves spam_lora.pth.
"""
import sys
from pathlib import Path

import torch

from lesson21 import add_spam_head, freeze, merge_lora, replace_linear_with_lora
from lesson19 import add_classification_head, classify_text, load_openai_gpt2

HERE = Path(__file__).resolve().parent
SAVED = HERE / "spam_lora.pth"
OLD = HERE.parent / "lesson19" / "spam_classifier.pth"
if not SAVED.exists():
    raise SystemExit("spam_lora.pth is missing: run demo21.py first, it trains the adapter and saves it.")
messages = sys.argv[1:] or ["Free entry to win a holiday, text WIN to 80086 now",
                            "Running late, start without me"]

# GPT-2 + the adapter: rebuild the same layers, load the saved LoRA matrices, then merge them in
saved = torch.load(SAVED, weights_only=True)
model, tokenizer = load_openai_gpt2()
add_spam_head(model)
freeze(model)
replace_linear_with_lora(model, saved["rank"], saved["alpha"])
missing, unexpected = model.load_state_dict(saved["weights"], strict=False)
assert not unexpected, f"{SAVED.name} has weights this model doesn't: {unexpected[:3]}"
merge_lora(model)

old = old_length = None              # Lesson 19's detector, for comparison (if its file is there)
try:
    old_saved = torch.load(OLD, weights_only=True)
    old, _ = load_openai_gpt2()
    add_classification_head(old)
    old.load_state_dict(old_saved["trained"], strict=False)
    old_length = old_saved["max_length"]
except Exception:  # noqa: BLE001
    old = None

print(f"{'Lesson 19':>9}  {'LoRA':>8}")
for text in messages:
    new = classify_text(text, model, tokenizer, "cpu", saved["max_length"])
    before = classify_text(text, old, tokenizer, "cpu", old_length) if old else "-"
    print(f"{before:>9}  {new:>8}  {text}")
