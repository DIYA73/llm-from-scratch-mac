"""Lesson 22 demo: the book's better training loop on a fresh GPT-2-sized model (appendix D).

Run it once check22.py says 5/5:
    python demo22.py          your Mac's GPU, a few minutes
    python demo22.py --cpu    the CPU, slower
It downloads the book's short story (The Verdict, 20 KB) once. The model starts from random
weights, so there is nothing else to download.
"""
import contextlib
import gc
import io
import sys
import time
import urllib.request
from pathlib import Path

import torch

from lesson22 import (GPT_CONFIG_124M, GPTModel, calc_loss_batch, clip_gradients, create_dataloader,
                      find_highest_gradient, grad_norm, learning_rate, load_tokenizer, set_learning_rate,
                      train_model, train_model_simple)

HERE = Path(__file__).resolve().parent
DATA = HERE / "the-verdict.txt"
URL = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
START = "Every effort moves you"

# What the book's notebook printed while training (runs of spaces shortened to one), to compare with yours
BOOK_LOG = [
    "Ep 1 (Iter 000000): Train loss 10.969, Val loss 10.938",
    "Ep 1 (Iter 000005): Train loss 9.337, Val loss 9.460",
    "Every effort moves you,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
    "Ep 2 (Iter 000010): Train loss 7.823, Val loss 8.186",
    "Ep 2 (Iter 000015): Train loss 6.343, Val loss 6.890",
    "Every effort moves you,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
    "Ep 3 (Iter 000020): Train loss 6.083, Val loss 6.594",
    "Ep 3 (Iter 000025): Train loss 5.677, Val loss 6.786",
    "Every effort moves you, the of the of the of the of the, the of the of the, the, the, the, the, the of the, the, the, the, the, the, the, the, the, the, the, the",
    "Ep 4 (Iter 000030): Train loss 5.837, Val loss 6.822",
    "Ep 4 (Iter 000035): Train loss 6.136, Val loss 7.203",
    "Every effort moves youisisis a",
    "Ep 5 (Iter 000040): Train loss 5.767, Val loss 7.003",
    "Every effort moves you,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
    "Ep 6 (Iter 000045): Train loss 5.957, Val loss 6.874",
    "Ep 6 (Iter 000050): Train loss 5.633, Val loss 6.839",
    "Every effort moves you, the, the, the,, the, the, the, I, the, the,, I, I, the, the, the, the, the, the, the, the, the, the, the, the, the",
    "Ep 7 (Iter 000055): Train loss 5.699, Val loss 6.878",
    "Ep 7 (Iter 000060): Train loss 5.066, Val loss 6.622",
    "Every effort moves you, I had, I had a, I had a a a a of the a, I had, I had been, I I had a of the of the of the of the of the of the of the of the of the of the of",
    "Ep 8 (Iter 000065): Train loss 4.593, Val loss 6.548",
    "Ep 8 (Iter 000070): Train loss 4.278, Val loss 6.424",
    "Every effort moves you.",
    "Ep 9 (Iter 000075): Train loss 4.107, Val loss 6.279",
    "Ep 9 (Iter 000080): Train loss 3.146, Val loss 6.215",
    "Every effort moves you, in the picture\"I felt--I had been \" it.",
    "Ep 10 (Iter 000085): Train loss 2.827, Val loss 6.177",
    "Every effort moves you know, and in a little of the Riv--I had a little of the Riv, and I was, and, and in the Riv of the of the fact of the fact--as of the, and, and--because.",
    "Ep 11 (Iter 000090): Train loss 2.579, Val loss 6.135",
    "Ep 11 (Iter 000095): Train loss 2.277, Val loss 6.122",
    "Every effort moves you know the inevitable of the picture to have been--I turned. Gisburn's an--and it--I \" to see a smile behind his pictures that he had married her. I had the fact, and it. Gisburn",
    "Ep 12 (Iter 000100): Train loss 2.231, Val loss 6.141",
    "Ep 12 (Iter 000105): Train loss 1.552, Val loss 6.148",
    "Every effort moves you know the inevitable garlanded frame. The mere, and Mrs. \" to the picture; and I had been the donkey. \"I had been the bull--and I had",
    "Ep 13 (Iter 000110): Train loss 1.800, Val loss 6.157",
    "Ep 13 (Iter 000115): Train loss 1.448, Val loss 6.145",
    "Every effort moves you know.\" \"I looked up his pictures--I had a little of a flash that he was, and to me to have to see a smile behind his pictures--I had married her--the, I had been the bull--that I had",
    "Ep 14 (Iter 000120): Train loss 1.557, Val loss 6.165",
    "Ep 14 (Iter 000125): Train loss 1.190, Val loss 6.164",
    "Every effort moves you know.\" \"I looked up his pictures--I had a single one in the house.\" \"I must, and I looked up at my elbow and as I had been the man of the hour.",
    "Ep 15 (Iter 000130): Train loss 1.312, Val loss 6.158",
    "Every effort moves you know.\" \"I looked up his pictures--I had a single one in the house.\" \"--it was his close grayish beard--as if he had the donkey. \"There were days when I",
]


def words(line):
    """A line with every run of spaces shortened to one, for comparing."""
    return " ".join(line.split())


def book(value, expected):
    return "same as the book" if value == expected else f"the book has {expected}"


class Tee(io.StringIO):
    """Prints as usual and keeps a copy, so the training lines can be compared with the book's."""
    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


def chart(values, height=6, every=3):
    """Learning rates as a little bar chart, one column every few steps."""
    columns = values[::every]
    top = max(columns)
    return ["".join("█" if v >= top * (level - 0.5) / height else " " for v in columns)
            for level in range(height, 0, -1)]


def free_memory():
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


device = torch.device("cpu")
if "--cpu" not in sys.argv:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")

print("1. The book's short story (The Verdict, 20 KB, downloaded the first time), in windows of 256 tokens")
if not DATA.exists():
    urllib.request.urlretrieve(URL, DATA)
text = DATA.read_text(encoding="utf-8")
tokenizer = load_tokenizer()
split_idx = int(0.90 * len(text))
torch.manual_seed(123)
train_loader = create_dataloader(text[:split_idx], tokenizer, batch_size=2, max_length=256, stride=256,
                                 shuffle=True, drop_last=True)
val_loader = create_dataloader(text[split_idx:], tokenizer, batch_size=2, max_length=256, stride=256,
                               shuffle=False, drop_last=False)
n_train, n_val = len(tokenizer.encode(text[:split_idx])), len(tokenizer.encode(text[split_idx:]))
print(f"   training: {n_train:,} tokens -> {len(train_loader.dataset)} windows -> {len(train_loader)} batches of 2."
      f"  validation: {n_val} tokens -> {len(val_loader.dataset)} windows")
n_epochs = 15
total_steps = len(train_loader) * n_epochs
warmup_steps = int(0.2 * total_steps)
print(f"   {n_epochs} epochs = {total_steps} steps, and the first 20% warm up: {warmup_steps} steps"
      f"   ({book(warmup_steps, 27)})")

print("\n2. The learning rate at every step (the book's example: from 0.0001 up to 0.01)")
initial_lr, peak_lr, min_lr = 0.0001, 0.01, 0.1 * 0.0001
optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], weight_decay=0.1)
warmup_only, with_cosine = [], []
for schedule in (warmup_only, with_cosine):          # two passes over the data, like the book's two examples
    global_step = -1
    for epoch in range(n_epochs):
        for input_batch, target_batch in train_loader:
            global_step += 1
            lr = learning_rate(global_step, warmup_steps, total_steps, initial_lr, peak_lr, min_lr)
            if schedule is warmup_only and global_step >= warmup_steps:
                lr = peak_lr
            set_learning_rate(optimizer, lr)
            schedule.append(optimizer.param_groups[0]["lr"])
left, right = chart(warmup_only), chart(with_cosine)
width = len(left[0])
ticks = "0".ljust(9) + "27".ljust(width - 12) + str(total_steps - 1)
print(f"         {'warmup, then constant':<{width}}         warmup, then cosine decay")
for row, (a, b) in enumerate(zip(left, right)):
    label = "0.01 |" if row == 0 else "     |"
    print(f"   {label}{a}   {label}{b}")
print(f"        +{'-' * width}        +{'-' * width}")
print(f"    step {ticks}         {ticks}")
print(f"   warmup adds {(peak_lr - initial_lr) / warmup_steps:.6f} per step; the cosine glides from 0.01 at step 27"
      f" to {with_cosine[-1]:.6f} at the end")

print(f"\n3. Gradient clipping on one batch (a fresh model with the book's seed, on {device})")
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
loss = calc_loss_batch(input_batch, target_batch, model, device)
loss.backward()
highest = find_highest_gradient(model).item()
length = clip_gradients(model, max_norm=1.0)
if length > 1.0:
    print(f"   all gradients together have length {length:.2f}: your clip_gradients scales them down to {grad_norm(model):.2f}")
else:
    print(f"   all gradients together have length {length:.2f}: under 1.0, so your clip_gradients leaves them alone")
highest_after = find_highest_gradient(model).item()
print(f"   the largest single gradient: {highest:.4f} -> {highest_after:.4f}   "
      f"({book(f'{highest:.4f} -> {highest_after:.4f}', '0.0446 -> 0.0201')})")
del model, loss
free_memory()

print("\n4. Training a fresh GPT-2-sized model with your train_model: 15 epochs, peak learning rate 0.001,")
print(f"   warmup from 0.00001 over {warmup_steps} steps, cosine decay back to 0.00001, clipping after warmup"
      " (the book's settings)")
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
start = time.time()
with contextlib.redirect_stdout(Tee()) as log:
    train_losses, val_losses, tokens_seen, lrs = train_model(
        model, train_loader, val_loader, optimizer, device, n_epochs=n_epochs, eval_freq=5, eval_iter=1,
        start_context=START, tokenizer=tokenizer, warmup_steps=warmup_steps, initial_lr=1e-5, min_lr=1e-5)
print(f"   done in {(time.time() - start) / 60:.2f} minutes")
printed = log.getvalue().split("\n")
mine_ep = [line for line in printed if line.startswith("Ep ")]
mine_samples = [line for line in printed if line.startswith(START)]
book_ep = [line for line in BOOK_LOG if line.startswith("Ep ")]
book_samples = [line for line in BOOK_LOG if line.startswith(START)]
same_ep = sum(words(a) == words(b) for a, b in zip(mine_ep, book_ep))
same_samples = sum(words(a) == words(b) for a, b in zip(mine_samples, book_samples))
print(f"   {same_ep} of the book's {len(book_ep)} progress lines and {same_samples} of its {len(book_samples)}"
      " samples are the same as yours")
for mine, theirs in zip(mine_ep, book_ep):
    if words(mine) != words(theirs):
        print(f"   first difference:  yours {mine}\n                      book  {theirs}")
        break
del model, optimizer
free_memory()

print("\n5. The same start with the plain loop (Lesson 20's train_model_simple): 0.001 at every step, no clipping")
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
start = time.time()
with contextlib.redirect_stdout(io.StringIO()) as plain_log:
    plain_train, plain_val, _ = train_model_simple(
        model, train_loader, val_loader, optimizer, device, num_epochs=n_epochs, eval_freq=5, eval_iter=1,
        start_context=START, tokenizer=tokenizer)
print(f"   done in {(time.time() - start) / 60:.2f} minutes (same batches, same dropout, only the loop differs)")
plain_samples = [line for line in plain_log.getvalue().split("\n") if line.startswith(START)]
print("   validation loss (lower is better)")
print(f"   {'step':>6}   {'learning rate':>13}   {'your train_model':>16}   {'plain loop':>10}")
for i in range(0, len(val_losses), 3):
    print(f"   {i * 5:>6}   {lrs[i * 5]:>13.6f}   {val_losses[i]:>16.3f}   {plain_val[i]:>10.3f}")
best, plain_best = min(val_losses), min(plain_val)
print(f"   best: your train_model {best:.3f} at step {val_losses.index(best) * 5},"
      f" the plain loop {plain_best:.3f} at step {plain_val.index(plain_best) * 5}")
print(f"   last: your train_model {val_losses[-1]:.3f}, the plain loop {plain_val[-1]:.3f}")
print("   what each one writes at the end:")
print(f"      your train_model: {mine_samples[-1].strip()}")
print(f"      the plain loop:   {plain_samples[-1].strip()}")
