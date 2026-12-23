"""Lesson 21 demo: fine-tune GPT-2 into a spam detector with LoRA, the book's way (appendix E).

Run it once check21.py says 5/5:
    python demo21.py          your Mac's GPU, a few minutes of training
    python demo21.py --cpu    the CPU, slower
No new downloads: it uses Lesson 19's text messages and GPT-2 small.
"""
import contextlib
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lesson21 import (LinearWithLoRA, LoRALayer, add_spam_head, count_trainable, freeze, lora_state, merge_lora,
                      replace_linear_with_lora)
from lesson19 import (SpamDataset, add_classification_head, balance, calc_accuracy_loader, classify_text,
                      load_openai_gpt2, read_sms, split, train_classifier)

HERE = Path(__file__).resolve().parent
LESSON19 = HERE.parent / "lesson19"
SAVED = HERE / "spam_lora.pth"
URLS = ["https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"]  # the book's backup

# What the book's notebook printed, to compare with yours
BOOK_LINES = """
Ep 1 (Step 000000): Train loss 3.820, Val loss 3.462
Ep 1 (Step 000050): Train loss 0.346, Val loss 0.325
Ep 1 (Step 000100): Train loss 0.063, Val loss 0.144
Training accuracy: 100.00% | Validation accuracy: 92.50%
Ep 2 (Step 000150): Train loss 0.054, Val loss 0.045
Ep 2 (Step 000200): Train loss 0.058, Val loss 0.122
Ep 2 (Step 000250): Train loss 0.041, Val loss 0.199
Training accuracy: 100.00% | Validation accuracy: 95.00%
Ep 3 (Step 000300): Train loss 0.020, Val loss 0.153
Ep 3 (Step 000350): Train loss 0.017, Val loss 0.186
Training accuracy: 100.00% | Validation accuracy: 95.00%
Ep 4 (Step 000400): Train loss 0.017, Val loss 0.099
Ep 4 (Step 000450): Train loss 0.001, Val loss 0.170
Ep 4 (Step 000500): Train loss 0.117, Val loss 0.222
Training accuracy: 97.50% | Validation accuracy: 92.50%
Ep 5 (Step 000550): Train loss 0.038, Val loss 0.235
Ep 5 (Step 000600): Train loss 0.019, Val loss 0.252
Training accuracy: 100.00% | Validation accuracy: 100.00%
""".split("\n")[1:-1]
LESSON19_TRAINED = 7_090_946      # Lesson 19 trained the last block, the final LayerNorm and the head


def messages_file():
    """Lesson 19's copy of the SMS Spam Collection, or a fresh download if it isn't there."""
    for folder in (LESSON19, HERE):
        path = folder / "sms_spam_collection" / "SMSSpamCollection.tsv"
        if path.exists():
            return path
    path.parent.mkdir(exist_ok=True)
    zip_path = HERE / "sms_spam_collection.zip"
    for url in URLS:
        try:
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extract("SMSSpamCollection", path.parent)
            break
        except Exception as error:  # noqa: BLE001
            print(f"   could not get {url}: {error}")
    else:
        raise SystemExit("   The download failed. Check your internet connection and run the demo again.")
    (path.parent / "SMSSpamCollection").rename(path)
    zip_path.unlink()
    return path


def book(value, expected):
    return "same as the book" if value == expected else f"the book has {expected}"


def percents(values):
    return ", ".join(f"{v * 100:.2f}%" for v in values)


class Tee(io.StringIO):
    """Prints as usual and keeps a copy, so the training lines can be compared with the book's."""
    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


device = torch.device("cpu")
if "--cpu" not in sys.argv:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")

print("1. The same 1,494 messages as in Lesson 19, the same split")
rows = read_sms(messages_file())
train_rows, val_rows, test_rows = split(balance(rows))
model, tokenizer = load_openai_gpt2()
train_dataset = SpamDataset(train_rows, tokenizer)
val_dataset = SpamDataset(val_rows, tokenizer, max_length=train_dataset.max_length)
test_dataset = SpamDataset(test_rows, tokenizer, max_length=train_dataset.max_length)
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8, num_workers=0, drop_last=False)
counts = (len(train_loader), len(val_loader), len(test_loader))
print(f"   {len(train_rows)} train, {len(val_rows)} validation, {len(test_rows)} test, {train_dataset.max_length} tokens"
      f" each: batches of 8 -> {counts[0]}, {counts[1]}, {counts[2]}   ({book(counts, (130, 19, 38))})")

print(f"\n2. GPT-2 small with a new 2-score head (running on {device})")
add_spam_head(model)
model.to(device)
torch.manual_seed(123)
accs = [calc_accuracy_loader(loader, model, device, num_batches=10) for loader in (train_loader, val_loader, test_loader)]
print(f"   accuracy on 10 batches: train, validation, test = {percents(accs)}")
print(f"   ({book(percents(accs), '46.25%, 45.00%, 48.75%')}. A coin flip: the head is random)")

print("\n3. Freeze every weight of GPT-2, then add LoRA (rank 16, alpha 16)")
before = count_trainable(model)
freeze(model)
frozen = count_trainable(model)
replace_linear_with_lora(model, rank=16, alpha=16)
lora = count_trainable(model)
counted = f"{before:,} -> {frozen} -> {lora:,}"
print(f"   trainable parameters: {counted}   ({book(counted, '124,441,346 -> 0 -> 2,666,528')})")
n_wrapped = sum(isinstance(m, LinearWithLoRA) for m in model.modules())
print(f"   {n_wrapped} Linear layers got LoRA: 6 in each of the 12 blocks, and the head")
q = model.trf_blocks[0].att.W_query
print(f"   e.g. trf_blocks[0].att.W_query: its frozen {q.linear.weight.shape[0]} x {q.linear.weight.shape[1]} weight has"
      f" {q.linear.weight.numel():,} numbers, its A {q.lora.A.shape[0]} x {q.lora.A.shape[1]} and"
      f" B {q.lora.B.shape[0]} x {q.lora.B.shape[1]} only {q.lora.A.numel() + q.lora.B.numel():,}")
print(f"   LoRA trains {lora / before:.1%} of the model. Lesson 19 trained {LESSON19_TRAINED:,} ({LESSON19_TRAINED / before:.1%}):"
      " the last block, final LayerNorm and head")
model.to(device)
torch.manual_seed(123)
accs = [calc_accuracy_loader(loader, model, device, num_batches=10) for loader in (train_loader, val_loader, test_loader)]
print(f"   accuracy with LoRA added: {percents(accs)}: unchanged, because every B starts at zero")

print("\n4. Training only the LoRA matrices: 5 epochs, AdamW, learning rate 8e-4 (the book's settings)")
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.1)
with contextlib.redirect_stdout(Tee()) as log:
    train_classifier(model, train_loader, val_loader, optimizer, device, num_epochs=5, eval_freq=50, eval_iter=5)
print(f"   done in {(time.time() - start) / 60:.2f} minutes (the book: 2.16 on a Mac GPU)")
lines = [line for line in log.getvalue().split("\n") if line.startswith(("Ep ", "Training accuracy"))]
same_lines = sum(a == b for a, b in zip(lines, BOOK_LINES))
print(f"   {same_lines} of the book's {len(BOOK_LINES)} progress lines are the same as yours")
for mine, theirs in zip(lines, BOOK_LINES):
    if mine != theirs:
        print(f"   first difference:  yours {mine}\n                      book  {theirs}")
        break

print("\n5. Accuracy on every message")
accs = [calc_accuracy_loader(loader, model, device) for loader in (train_loader, val_loader, test_loader)]
print(f"   LoRA:      train, validation, test = {percents(accs)}   ({book(percents(accs), '99.81%, 97.99%, 96.67%')})")
print("   Lesson 19: train, validation, test = 97.21%, 97.32%, 95.67%   (the last block trained)")

torch.save({"max_length": train_dataset.max_length, "rank": 16, "alpha": 16, "weights": lora_state(model)}, SAVED)
print(f"\n6. Saved the adapter to {SAVED.name}: {SAVED.stat().st_size / 1e6:.1f} MB (Lesson 19's file: 28 MB)")
print("   It holds only the LoRA matrices and the little head. GPT-2 itself is never copied, so one")
print("   GPT-2 on your disk can carry many small adapters, one per job.")

print("\n7. Merge: fold every LoRA update into GPT-2's own weights")
sample = next(iter(test_loader))[0].to(device)
model.eval()
with torch.no_grad():
    with_lora = model(sample)[:, -1, :]
merge_lora(model)
with torch.no_grad():
    merged = model(sample)[:, -1, :]
left = sum(isinstance(m, (LinearWithLoRA, LoRALayer)) for m in model.modules())
print(f"   LoRA layers left: {left}. Parameters: {sum(p.numel() for p in model.parameters()):,},"
      " the same as before LoRA: a plain GPT-2 again")
print(f"   scores for 8 test messages, with LoRA vs merged: largest difference {(with_lora - merged).abs().max().item():.1e}")
test_acc = calc_accuracy_loader(test_loader, model, device)
print(f"   test accuracy after merging: {test_acc:.2%}. No extra multiplications now: it runs as fast as GPT-2")

print("\n8. Lesson 19 and Lesson 21 side by side, on messages neither model trained on")
examples = [
    ("spam", "You are a winner you have been specially selected to receive $1000 cash or a $2000 award."),
    ("not spam", "Hey, just wanted to check if we're still on for dinner tonight? Let me know!"),
    ("spam", "Congratulations, you have won a free holiday. Text WIN to 80086 to claim your prize now."),
    ("not spam", "Can you pick up some bread on your way home?"),
    ("spam", "Your parcel is waiting. Pay the 1.99 GBP redelivery fee here: parcel-redelivery.info"),
    ("spam", "Hi Mum, I dropped my phone in the toilet, this is my new number. Can you text me back on here?"),
    ("not spam", "Your verification code is 482913. Do not share it with anyone."),
]
old_model = old_length = None
try:
    old_saved = torch.load(LESSON19 / "spam_classifier.pth", weights_only=True)
    old_model, _ = load_openai_gpt2()
    add_classification_head(old_model)
    old_model.load_state_dict(old_saved["trained"], strict=False)
    old_length = old_saved["max_length"]
except Exception:  # noqa: BLE001
    old_model = None
print(f"   {'right':>8}  {'Lesson 19':>9}  {'LoRA':>8}")
score_old = score_new = 0
for right, text in examples:
    new = classify_text(text, model, tokenizer, device, train_dataset.max_length)
    old = classify_text(text, old_model, tokenizer, "cpu", old_length) if old_model else "-"
    score_old += old == right
    score_new += new == right
    print(f"   {right:>8}  {old:>9}  {new:>8}  {text}")
if old_model:
    print(f"   right: Lesson 19 {score_old} of {len(examples)}, LoRA {score_new} of {len(examples)}")
else:
    print("   (Lesson 19's spam_classifier.pth couldn't be loaded: run demo19.py again to fill that column)")
print("   Try your own:  python classify21.py 'your message here'")
