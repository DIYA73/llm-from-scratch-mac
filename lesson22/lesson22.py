"""
Lesson 22: a better training loop
(Build a Large Language Model From Scratch, appendix D)

Every training loop so far used one learning rate from the first step to the last.
Real LLM training adds three tricks to the loop, and in this lesson you build all three:

  1. warmup: start with a tiny learning rate and raise it a little every step  (learning_rate)
  2. cosine decay: after warmup, lower it along half a cosine wave            (learning_rate)
  3. give the optimizer the new rate before every step                        (set_learning_rate)
  4. gradient clipping: when all gradients together are too long, shrink    (grad_norm, clip_gradients)
     them, so one bad batch can't throw the model far off course
  5. the training loop with all three                                         (train_model)

Why: at the start the weights are random and the gradients wild, so small steps are safer.
In the middle, big steps learn fast. At the end, smaller and smaller steps let it settle.

Run the checker:
    python check22.py
"""
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson20"))
from lesson20 import (GPTModel, calc_loss_batch, evaluate_model,  # noqa: E402,F401  (lessons 17 to 20)
                      generate_and_print_sample, load_tokenizer, train_model_simple)

# The book's model for this appendix: GPT-2 small's shape with a shorter context, random weights
GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 256, "emb_dim": 768, "n_heads": 12,
                   "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}


# ---------------------------------------------------------------------------
# Exercises 1 and 2: the learning rate for every step
# ---------------------------------------------------------------------------
#
#   Steps are counted 0, 1, 2, ...
#   Warmup (step < warmup_steps): a straight line from initial_lr up towards peak_lr,
#   the same small increment every step.
#   Cosine decay (the rest): progress goes from 0 (right after warmup) to 1 (the end),
#   and cos(pi * progress) goes from 1 to -1, so the rate glides from peak_lr down to min_lr.

def learning_rate(step, warmup_steps, total_steps, initial_lr, peak_lr, min_lr):
    if step < warmup_steps:
        lr_increment = (peak_lr - initial_lr) / warmup_steps     # answer: spread over the warmup steps
        return initial_lr + step * lr_increment     # answer: one increment per step
    progress = (step - warmup_steps) / (total_steps - warmup_steps)     # answer: the steps after warmup
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))     # answer: 0 gives peak_lr, 1 gives min_lr


# ---------------------------------------------------------------------------
# Exercise 3: tell the optimizer
# ---------------------------------------------------------------------------
#
#   An optimizer keeps its settings in optimizer.param_groups: a list of dicts, one per
#   group of parameters (usually just one). Changing "lr" there sets the size of its next step.

def set_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:     # answer: the optimizer's settings
        param_group["lr"] = lr     # answer: the learning rate's key


# ---------------------------------------------------------------------------
# Exercise 4: gradient clipping
# ---------------------------------------------------------------------------
#
#   Put every gradient value of the model into one long vector: its length (the L2 norm)
#   is the square root of the sum of all values squared.
#   If that length is above max_norm, every gradient is multiplied by max_norm / length:
#   the same direction, a shorter step. The book's example: [[1, 2], [2, 4]] has length
#   sqrt(1 + 4 + 4 + 16) = 5, and clipped to 1 it becomes [[0.2, 0.4], [0.4, 0.8]].

def grad_norm(model):
    squares = [(p.grad ** 2).sum() for p in model.parameters() if p.grad is not None]
    return torch.sqrt(sum(squares)).item()


def clip_gradients(model, max_norm):
    """Shrinks the gradients if they are too long; returns their length before clipping."""
    norm = grad_norm(model)
    if norm > max_norm:
        scale = max_norm / norm     # answer: the longer, the more it shrinks
        for p in model.parameters():
            if p.grad is not None:
                p.grad *= scale
    return norm


# ---------------------------------------------------------------------------
# Exercise 5: the book's train_model
# ---------------------------------------------------------------------------
#
#   Lesson 20's train_model_simple with three additions: a new learning rate before every
#   step, and clipping once warmup is over. torch.nn.utils.clip_grad_norm_ is PyTorch's
#   version of your clip_gradients (it adds 1e-6 to the length, so it never divides by 0).
#   The learning rate the optimizer was made with is the peak.

def train_model(model, train_loader, val_loader, optimizer, device, n_epochs, eval_freq, eval_iter,
                start_context, tokenizer, warmup_steps, initial_lr=3e-05, min_lr=1e-6):
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1
    peak_lr = optimizer.param_groups[0]["lr"]
    total_training_steps = len(train_loader) * n_epochs
    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1
            lr = learning_rate(global_step, warmup_steps, total_training_steps, initial_lr, peak_lr, min_lr)
            set_learning_rate(optimizer, lr)     # answer: this step's rate
            track_lrs.append(lr)
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            if global_step >= warmup_steps:     # answer: once warmup is over
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)     # answer: the book's limit
            optimizer.step()
            tokens_seen += input_batch.numel()
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Iter {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen, track_lrs


# ---------------------------------------------------------------------------
# Given: the book's data loader (chapter 2) and its gradient helper
# ---------------------------------------------------------------------------

class GPTDatasetV1(Dataset):
    """The whole text as token ids, cut into windows of max_length; each target is its window
    moved one token to the right."""
    def __init__(self, text, tokenizer, max_length, stride):
        token_ids = tokenizer.encode(text)
        self.input_ids, self.target_ids = [], []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(text, tokenizer, batch_size, max_length, stride, shuffle, drop_last):
    dataset = GPTDatasetV1(text, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=0)


def find_highest_gradient(model):
    """The largest single gradient value in the whole model (the book's helper)."""
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            max_grad_param = param.grad.data.flatten().max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad
