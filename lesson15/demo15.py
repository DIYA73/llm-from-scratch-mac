"""Lesson 15 demo: train your tiny model on a real short story, then let it write.

Run it once check15.py says 5/5:
    python demo15.py
"""
import math
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lesson15 import (NextTokenDataset, NextTokenModel, SimpleTokenizer,
                      build_vocab, calc_loss_batch, generate_text_simple)

URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
       "ch02/01_main-chapter-code/the-verdict.txt")
STORY = Path(__file__).with_name("the-verdict.txt")
CONTEXT_LENGTH = 32
EMB_DIM = 64
EPOCHS = 10

if not STORY.exists():
    print("Downloading the short story the book uses (The Verdict, Edith Wharton, 1908)")
    urllib.request.urlretrieve(URL, STORY)
text = STORY.read_text(encoding="utf-8")

vocab = build_vocab(text)
tokenizer = SimpleTokenizer(vocab)
ids = tokenizer.encode(text)
print(f"{len(text):,} characters -> {len(ids):,} tokens, from a vocabulary of {len(vocab):,}")

split = int(0.9 * len(ids))   # first 90% to learn from, last 10% to test on
train_loader = DataLoader(NextTokenDataset(ids[:split], CONTEXT_LENGTH, CONTEXT_LENGTH),
                          batch_size=8, shuffle=True, drop_last=True)
val_loader = DataLoader(NextTokenDataset(ids[split:], CONTEXT_LENGTH, CONTEXT_LENGTH),
                        batch_size=8)

torch.manual_seed(123)
model = NextTokenModel(len(vocab), CONTEXT_LENGTH, EMB_DIM)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")


def average_loss(loader):
    model.eval()
    with torch.no_grad():
        losses = [calc_loss_batch(x, y, model).item() for x, y in loader]
    model.train()
    return sum(losses) / len(losses)


def write(prompt, n_tokens=20):
    idx = torch.tensor([tokenizer.encode(prompt)])
    out = generate_text_simple(model, idx, n_tokens, CONTEXT_LENGTH)
    return tokenizer.decode(out[0].tolist())


print(f"\nbefore training   val loss {average_loss(val_loader):.2f}"
      f"   (random guessing: ln({len(vocab)}) = {math.log(len(vocab)):.2f})")
print(f"  writes: {write('I HAD always')}\n")
for epoch in range(1, EPOCHS + 1):
    for x, y in train_loader:
        loss = calc_loss_batch(x, y, model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch:2d}   train loss {average_loss(train_loader):.2f}"
          f"   val loss {average_loss(val_loader):.2f}")

print("\nafter training, it writes:")
for prompt in ("I HAD always", "The picture", "She"):
    print(f"  {write(prompt)}")
