"""Lesson 19: your fine-tuned spam detector, on any message you type.

    python classify19.py 'Free entry to win a holiday, text WIN to 80086'
    python classify19.py 'Running late, start without me' 'Another message'

Put each message in single quotes: zsh treats ! inside double quotes specially.
Run demo19.py first: it trains the model and saves spam_classifier.pth.
"""
import sys
from pathlib import Path

import torch

from lesson19 import add_classification_head, classify_text, load_openai_gpt2

SAVED = Path(__file__).resolve().parent / "spam_classifier.pth"
if not SAVED.exists():
    raise SystemExit("spam_classifier.pth is missing: run demo19.py first, it trains the model and saves it.")
messages = sys.argv[1:] or ["Free entry to win a holiday, text WIN to 80086 now",
                            "Running late, start without me"]

saved = torch.load(SAVED, weights_only=True)
model, tokenizer = load_openai_gpt2()
add_classification_head(model)
missing, unexpected = model.load_state_dict(saved["trained"], strict=False)
assert not unexpected, f"{SAVED.name} has weights this model doesn't: {unexpected[:3]}"
for text in messages:
    print(f"{classify_text(text, model, tokenizer, 'cpu', saved['max_length']):>8}  {text}")
