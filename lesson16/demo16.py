"""Lesson 16 demo: the same story, Lesson 15's model against your attention model.

Run it once check16.py says 5/5:
    python demo16.py
"""
import sys
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
LESSON15 = HERE.parent / "lesson15"
sys.path.insert(0, str(LESSON15))
try:
    from lesson15 import (NextTokenDataset, NextTokenModel, SimpleTokenizer,
                          build_vocab, calc_loss_batch, generate_text_simple)
except ImportError as error:
    raise SystemExit(f"demo16 needs your finished Lesson 15 in {LESSON15} ({error})")
from lesson16 import TinyAttentionLM, causal_softmax

URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
       "ch02/01_main-chapter-code/the-verdict.txt")
CONTEXT_LENGTH = 32
EMB_DIM = 64
EPOCHS = 10

story = LESSON15 / "the-verdict.txt"
if not story.exists():
    story = HERE / "the-verdict.txt"
    if not story.exists():
        print("Downloading the short story the book uses (The Verdict, Edith Wharton, 1908)")
        urllib.request.urlretrieve(URL, story)
text = story.read_text(encoding="utf-8")

vocab = build_vocab(text)
tokenizer = SimpleTokenizer(vocab)
ids = tokenizer.encode(text)
split = int(0.9 * len(ids))
train_set = NextTokenDataset(ids[:split], CONTEXT_LENGTH, CONTEXT_LENGTH)
val_loader = DataLoader(NextTokenDataset(ids[split:], CONTEXT_LENGTH, CONTEXT_LENGTH), batch_size=8)


def average_loss(model, loader):
    model.eval()
    with torch.no_grad():
        losses = [calc_loss_batch(x, y, model).item() for x, y in loader]
    model.train()
    return sum(losses) / len(losses)


def build_and_train(build):
    """Same seed, data and settings as demo15, so Lesson 15's numbers come out the same."""
    torch.manual_seed(123)
    model = build()
    loader = DataLoader(train_set, batch_size=8, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
    history = [(None, average_loss(model, val_loader))]    # before training
    for epoch in range(EPOCHS):
        for x, y in loader:
            loss = calc_loss_batch(x, y, model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history.append((average_loss(model, loader), average_loss(model, val_loader)))
    return model, history


def write(model, prompt, n_tokens=20):
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)])
    out = generate_text_simple(model, idx, n_tokens, CONTEXT_LENGTH)
    return tokenizer.decode(out[0].tolist())


old, old_history = build_and_train(lambda: NextTokenModel(len(vocab), CONTEXT_LENGTH, EMB_DIM))
new, new_history = build_and_train(
    lambda: TinyAttentionLM(len(vocab), CONTEXT_LENGTH, EMB_DIM, num_heads=4, dropout=0.1))
print(f"Lesson 15 model: {sum(p.numel() for p in old.parameters()):,} parameters")
print(f"attention model: {sum(p.numel() for p in new.parameters()):,} parameters "
      "(the same plus one multi-head attention layer)\n")
print("          Lesson 15 model      attention model")
print("epoch     train     val        train     val")
print(f"start         -   {old_history[0][1]:5.2f}            -   {new_history[0][1]:5.2f}")
for epoch in range(1, EPOCHS + 1):
    (old_t, old_v), (new_t, new_v) = old_history[epoch], new_history[epoch]
    print(f"{epoch:5d}     {old_t:5.2f}   {old_v:5.2f}        {new_t:5.2f}   {new_v:5.2f}")
for name, history in (("Lesson 15 model", old_history), ("attention model", new_history)):
    best = min(range(1, EPOCHS + 1), key=lambda e: history[e][1])
    print(f"best val loss, {name}: {history[best][1]:.2f} (epoch {best})")

for prompt in ("I HAD always", "The picture"):
    print(f"\n{prompt!r}")
    print(f"  Lesson 15: {write(old, prompt)}")
    print(f"  attention: {write(new, prompt)}")

sentence = "I HAD always thought Jack Gisburn rather a cheap genius"
words = sentence.split()
idx = torch.tensor([tokenizer.encode(sentence)])
with torch.no_grad():
    att = new.att
    x = new.tok_emb(idx) + new.pos_emb(torch.arange(idx.shape[1]))
    q, k = att.split_heads(att.W_query(x)), att.split_heads(att.W_key(x))
    weights = causal_softmax(q @ k.transpose(2, 3) / att.head_dim ** 0.5)[0].mean(dim=0)
print("\nWhere each word looks: its top 2 words, all 4 heads averaged."
      "\nOnly the word itself or earlier words ever get weight:")
for i, word in enumerate(words):
    top = sorted(range(i + 1), key=lambda j: -weights[i, j].item())[:2]
    seen = ", ".join(f"{words[j]} {weights[i, j].item():.0%}" for j in top)
    print(f"  {word:>8} -> {seen}")
