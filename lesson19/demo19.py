"""Lesson 19 demo: turn OpenAI's GPT-2 into a spam detector, the book's way.

Run it once check19.py says 5/5:
    python demo19.py          your Mac's GPU, about 1-2 minutes of training
    python demo19.py --cpu    the CPU, about 5-10 minutes
It downloads the SMS Spam Collection (200 KB) once. GPT-2 is on your Mac since Lesson 18.
"""
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lesson19 import (CLASSIFIER_CONFIG, PAD_ID, SpamDataset, add_classification_head, balance,
                      calc_accuracy_loader, calc_loss_loader, classify_text, load_openai_gpt2,
                      read_sms, split, train_classifier, trainable_state)
from lesson17 import generate_text_simple  # noqa: E402  (importing lesson19 put lesson17 on the path)

HERE = Path(__file__).resolve().parent
DATA = HERE / "sms_spam_collection" / "SMSSpamCollection.tsv"
SAVED = HERE / "spam_classifier.pth"
URLS = ["https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"]  # the book's backup


def download():
    if DATA.exists():
        return
    DATA.parent.mkdir(exist_ok=True)
    zip_path = HERE / "sms_spam_collection.zip"
    for url in URLS:
        try:
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extract("SMSSpamCollection", DATA.parent)
            break
        except Exception as error:  # noqa: BLE001
            print(f"   could not get {url}: {error}")
    else:
        raise SystemExit("   The download failed. Check your internet connection and run the demo again.")
    (DATA.parent / "SMSSpamCollection").rename(DATA)
    zip_path.unlink()


def book(value, expected):
    return "same as the book" if value == expected else f"the book has {expected}"


print("1. The SMS Spam Collection (200 KB, downloaded the first time)")
download()
rows = read_sms(DATA)
n_spam = sum(label == "spam" for label, _ in rows)
print(f"   {len(rows):,} messages: {len(rows) - n_spam:,} ham, {n_spam} spam   "
      f"({book((len(rows), n_spam), (5572, 747))})")
train_rows, val_rows, test_rows = split(balance(rows))
sizes = (len(train_rows), len(val_rows), len(test_rows))
print(f"   {n_spam} spam + {n_spam} random ham, shuffled and split: {sizes[0]} train, {sizes[1]} validation, "
      f"{sizes[2]} test   ({book(sizes, (1045, 149, 300))})")
print(f"   ham:  {next(t for label, t in train_rows if label == 0)[:85]}")
print(f"   spam: {next(t for label, t in train_rows if label == 1)[:85]}")

print("\n2. Token ids, every message cut or padded to one length")
model, tokenizer = load_openai_gpt2()
train_dataset = SpamDataset(train_rows, tokenizer)
val_dataset = SpamDataset(val_rows, tokenizer, max_length=train_dataset.max_length)
test_dataset = SpamDataset(test_rows, tokenizer, max_length=train_dataset.max_length)
print(f"   longest training message: {train_dataset.max_length} tokens   ({book(train_dataset.max_length, 120)})")
ids, label = train_dataset[0]
real = int((ids != PAD_ID).sum())
print(f"   first training message (label {label.item()}): {real} tokens + {len(ids) - real} x {PAD_ID} (<|endoftext|>)")
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8, num_workers=0, drop_last=False)
counts = (len(train_loader), len(val_loader), len(test_loader))
print(f"   batches of 8: {counts[0]} train, {counts[1]} validation, {counts[2]} test   ({book(counts, (130, 19, 38))})")

print("\n3. GPT-2 before fine-tuning: it writes well, but it can't answer the question")


def complete(prompt, n_tokens):
    out = generate_text_simple(model, torch.tensor([tokenizer.encode(prompt)]), n_tokens,
                               CLASSIFIER_CONFIG["context_length"])
    return tokenizer.decode(out[0].tolist(), clean_up_tokenization_spaces=False)


question = ("Is the following text 'spam'? Answer with 'yes' or 'no': 'You are a winner you have been"
            " specially selected to receive $1000 cash or a $2000 award.'")
book_texts = {
    "Every effort moves you": "Every effort moves you forward.\n\nThe first step is to understand the importance of your work",
    question: question + "\n\nThe following text 'spam'? Answer with 'yes' or 'no': 'You are a winner",
}
for (prompt, book_text), n_tokens in zip(book_texts.items(), (15, 23)):
    text = complete(prompt, n_tokens)
    print("   " + text.replace("\n", "\n   "))
    print("   (same as the book)\n" if text == book_text else f"   (the book prints: {book_text!r})\n")
print("   It repeats the question instead of answering: GPT-2 was only trained to continue text.")

print("\n4. A new head: 2 scores instead of 50,257")
add_classification_head(model)
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"   out_head is now {model.out_head}")
print(f"   {trainable:,} of {total:,} parameters ({trainable / total:.1%}) will learn:"
      " the last block, the final LayerNorm and the new head")
inputs = torch.tensor([tokenizer.encode("Do you have time")])
with torch.no_grad():
    outputs = model(inputs)
book_outputs = torch.tensor([[-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049], [-3.5983, 3.9902]])
print(f"   'Do you have time' -> ids {inputs[0].tolist()} -> scores of shape {tuple(outputs.shape)}:")
for word_id, (a, b) in zip(inputs[0].tolist(), outputs[0].tolist()):
    print(f"      {tokenizer.decode([word_id])!r:>8}  [{a:7.4f}, {b:7.4f}]")
match = torch.allclose(outputs[0], book_outputs, atol=1e-3)
print(f"   same as the book: {'yes' if match else 'no'}  (the head is random until training,"
      " but it starts from the book's seed)")

device = torch.device("cpu")
if "--cpu" not in sys.argv:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
print(f"\n5. Before fine-tuning (running on {device})")
model.to(device)
torch.manual_seed(123)
accs = [calc_accuracy_loader(loader, model, device, num_batches=10)
        for loader in (train_loader, val_loader, test_loader)]
with torch.no_grad():
    losses = [calc_loss_loader(loader, model, device, num_batches=5)
              for loader in (train_loader, val_loader, test_loader)]
print("   accuracy on 10 batches: train {:.2%}, validation {:.2%}, test {:.2%}".format(*accs))
print("   (book: 46.25%, 45.00%, 48.75%. A coin flip: the head is still random)")
print("   loss on 5 batches:      train {:.3f}, validation {:.3f}, test {:.3f}".format(*losses))
print("   (book: 2.453, 2.583, 2.322)")

print("\n6. Fine-tuning: 5 epochs, AdamW, learning rate 5e-5 (the book's settings)")
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
train_classifier(model, train_loader, val_loader, optimizer, device, num_epochs=5, eval_freq=50, eval_iter=5)
print(f"   done in {(time.time() - start) / 60:.2f} minutes. The book's last two lines:")
print("   Ep 5 (Step 000600): Train loss 0.083, Val loss 0.074")
print("   Training accuracy: 100.00% | Validation accuracy: 97.50%")

print("\n7. Accuracy on every message")
accs = [calc_accuracy_loader(loader, model, device) for loader in (train_loader, val_loader, test_loader)]
print("   train {:.2%}, validation {:.2%}, test {:.2%}".format(*accs))
print("   (book: 97.21%, 97.32%, 95.67%)")
print("   The model never trained on the 300 test messages: this is how it does on new texts.")

print("\n8. Your spam detector")
examples = [
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
    "Congratulations, you have won a free holiday. Text WIN to 80086 to claim your prize now.",
    "Can you pick up some bread on your way home?",
]
for text in examples:
    print(f"   {classify_text(text, model, tokenizer, device, train_dataset.max_length):>8}  {text}")
torch.save({"max_length": train_dataset.max_length, "trained": trainable_state(model)}, SAVED)
print(f"\n   Saved the {trainable:,} fine-tuned parameters to {SAVED.name} ({SAVED.stat().st_size / 1e6:.0f} MB).")
print("   Try your own messages:  python classify19.py 'your message here'")
