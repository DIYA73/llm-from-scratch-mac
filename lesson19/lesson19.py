"""
Lesson 19: Fine-tune GPT-2 to spot spam
(Build a Large Language Model From Scratch, chapter 6)

Lesson 18 gave your model OpenAI's trained weights. Now you teach it a new job:
read a text message and answer "spam" or "not spam". This is classification
fine-tuning, the same recipe companies use to sort emails, reviews and tickets.

  1. balance and split the messages                   (balance, split)
  2. turn every message into token ids of one length  (SpamDataset)
  3. swap the 50,257-token output layer for 2 scores  (add_classification_head)
  4. loss and accuracy from the last token            (calc_loss_batch, calc_accuracy_loader)
  5. the training loop                                (train_classifier)

The data is the SMS Spam Collection: 5,572 real text messages, 747 of them spam.
The model is your Lesson 17 GPTModel with OpenAI's weights from Lesson 18.

Run the checker:
    python check19.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson18"))
from lesson18 import GPT2_SMALL, GPTModel, load_weights_into_gpt  # noqa: E402

# The book's settings for this chapter: GPT-2 small as OpenAI trained it, dropout off.
CLASSIFIER_CONFIG = {**GPT2_SMALL, "drop_rate": 0.0}
PAD_ID = 50256          # <|endoftext|>: fills up the end of short messages


# ---------------------------------------------------------------------------
# Given: reading the file, and picking at random the way the book's pandas does
# ---------------------------------------------------------------------------

def read_sms(path):
    """[(label, text), ...] from the SMS Spam Collection: 'ham' or 'spam', a tab, the message."""
    with open(path, encoding="utf-8", newline="") as f:
        return [(fields[0], fields[1]) for fields in csv.reader(f, delimiter="\t") if fields]


def pick(n, k, seed=123):
    """k different positions from range(n), in random order. They are the ones the
    book's pandas df.sample(k, random_state=123) picks, so your split is the book's."""
    return np.random.RandomState(seed).permutation(n)[:k]


# ---------------------------------------------------------------------------
# Exercise 1: balance and split
# ---------------------------------------------------------------------------
#
#   Only 13% of the messages are spam. A model that always answers "not spam"
#   would be 87% right while learning nothing. So we keep all 747 spams and pick
#   747 hams at random: half and half.
#   Then shuffle and cut: 70% to train on, 10% to watch during training
#   (validation), and 20% the model never sees until the very end (test).

def balance(rows):
    """All the spams plus as many random hams. Labels become numbers: 0 = ham, 1 = spam."""
    ham = [text for label, text in rows if label == "ham"]
    spam = [text for label, text in rows if label == "spam"]
    picked = pick(len(ham), len(spam))     # answer: as many hams as spams
    return [(0, ham[i]) for i in picked] + [(1, text) for text in spam]     # answer: 1 = spam


def split(rows, train_frac=0.7, val_frac=0.1):
    """Shuffle, then cut into train, validation and test."""
    rows = [rows[i] for i in pick(len(rows), len(rows))]
    train_end = int(len(rows) * train_frac)     # answer: the first 70%
    val_end = train_end + int(len(rows) * val_frac)
    return rows[:train_end], rows[train_end:val_end], rows[val_end:]     # answer: validation ends at val_end


# ---------------------------------------------------------------------------
# Exercise 2: one length for every message
# ---------------------------------------------------------------------------
#
#   A batch is one tensor, so every row in it needs the same length. Messages
#   longer than max_length are cut; shorter ones get PAD_ID added at the end.
#   With max_length=None it uses the longest message (120 tokens in the training set).

class SpamDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=None, pad_token_id=PAD_ID):
        self.labels = [label for label, _ in rows]
        encoded = [tokenizer.encode(text) for _, text in rows]
        self.max_length = max(len(ids) for ids in encoded) if max_length is None else max_length
        encoded = [ids[:self.max_length] for ids in encoded]     # answer: cut long messages
        self.encoded = [ids + [pad_token_id] * (self.max_length - len(ids)) for ids in encoded]     # answer: pad up to max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (torch.tensor(self.encoded[index], dtype=torch.long),
                torch.tensor(self.labels[index], dtype=torch.long))


# ---------------------------------------------------------------------------
# Exercise 3: a classification head
# ---------------------------------------------------------------------------
#
#   GPT-2's out_head gives a score for each of the 50,257 tokens. For spam we only
#   need 2 scores: "not spam" (0) and "spam" (1). So out_head becomes a new, small
#   Linear layer: 768 -> 2.
#   We don't need to train all 124 million parameters: the early blocks already
#   understand English. The book freezes everything (requires_grad = False), then
#   lets only the last block, the final LayerNorm and the new head learn.

def add_classification_head(model, num_classes=2):
    for param in model.parameters():
        param.requires_grad = False     # answer: freeze everything first
    torch.manual_seed(123)                       # the book's seed: your new head starts like the book's
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)     # answer: 768 -> 2
    for param in model.trf_blocks[-1].parameters():     # answer: the last block
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    return model


# ---------------------------------------------------------------------------
# Exercise 4: loss and accuracy from the last token
# ---------------------------------------------------------------------------
#
#   The model still gives an output for every token: (batch, tokens, 2). Which one
#   decides? Because of the causal mask, token i only sees tokens 0 to i, so only
#   the LAST token has seen the whole message. We use its 2 scores.

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]     # answer: the last token's 2 scores
    return nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Given: the average loss over the first num_batches batches (all of them if None)."""
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total / num_batches


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    """The share of messages where the higher of the 2 scores is the right label."""
    model.eval()
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    correct, total = 0, 0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        input_batch, target_batch = input_batch.to(device), target_batch.to(device)
        with torch.no_grad():
            logits = model(input_batch)[:, -1, :]
        predicted = torch.argmax(logits, dim=-1)     # answer: the higher of the 2 scores
        total += predicted.shape[0]
        correct += (predicted == target_batch).sum().item()     # answer: compare with the right labels
    return correct / total


# ---------------------------------------------------------------------------
# Exercise 5: the training loop (the book's train_classifier_simple)
# ---------------------------------------------------------------------------
#
#   For every batch, the same three steps as in Lessons 12 to 15:
#     forget the old gradients -> compute new ones from the loss -> take a step.
#   Every eval_freq steps it prints the loss on a few batches; after every epoch,
#   the accuracy.

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Given: train and validation loss on eval_iter batches, without training."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()     # answer: forget the old gradients
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()     # answer: new gradients from the loss
            optimizer.step()     # answer: one step downhill
            examples_seen += input_batch.shape[0]
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_acc * 100:.2f}% | Validation accuracy: {val_acc * 100:.2f}%")
        train_accs.append(train_acc)
        val_accs.append(val_acc)
    return train_losses, val_losses, train_accs, val_accs, examples_seen


# ---------------------------------------------------------------------------
# Given: using, saving and loading the classifier
# ---------------------------------------------------------------------------

def classify_text(text, model, tokenizer, device, max_length, pad_token_id=PAD_ID):
    """'spam' or 'not spam' for one message (the book's classify_review)."""
    model.eval()
    ids = tokenizer.encode(text)[:max_length]
    ids = ids + [pad_token_id] * (max_length - len(ids))
    with torch.no_grad():
        logits = model(torch.tensor([ids], device=device))[:, -1, :]
    return "spam" if logits.argmax(dim=-1).item() == 1 else "not spam"


def trainable_state(model):
    """Only the parameters fine-tuning changed (last block, final LayerNorm, new head):
    28 MB instead of the whole model's 500 MB. GPT-2 itself is already on your disk."""
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def load_openai_gpt2():
    """GPT-2 small with OpenAI's weights (on your Mac since Lesson 18), and its tokenizer."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    path = hf_hub_download("openai-community/gpt2", "model.safetensors")
    params = {name.removeprefix("transformer."): t for name, t in load_file(path).items()}
    model = GPTModel(CLASSIFIER_CONFIG)
    load_weights_into_gpt(model, params)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokenizer.model_max_length = 1_000_000     # SpamDataset cuts messages itself
    return model, tokenizer
