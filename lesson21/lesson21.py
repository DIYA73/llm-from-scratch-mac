"""
Lesson 21: LoRA from scratch
(Build a Large Language Model From Scratch, appendix E)

In Lesson 19 you fine-tuned GPT-2 by unfreezing its last block: 7 million parameters.
LoRA (low-rank adaptation) learns a small correction for EVERY layer instead, with even
fewer numbers. A Linear layer computes x @ W.T, where W has out x in numbers. LoRA keeps W
frozen and learns two thin matrices instead:

    output = x @ W.T  +  (alpha / rank) * (x @ A @ B)
             frozen       A: (in, rank), B: (rank, out), and rank is small (16 here)

For a 768 x 768 layer that is 2 x 768 x 16 = 24,576 numbers instead of 589,824.
B starts at zero, so at the start the model behaves exactly as before.
This is what Fine-tune Studio does through the peft library; here you build it yourself:

  1. the low-rank update                  (LoRALayer)
  2. a Linear layer plus its update        (LinearWithLoRA)
  3. put LoRA on every Linear layer        (replace_linear_with_lora)
  4. freeze GPT-2, count what still learns (freeze, count_trainable)
  5. fold the updates back into W          (merge_lora)

Run the checker:
    python check21.py
"""
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson19"))
from lesson19 import CLASSIFIER_CONFIG, GPTModel  # noqa: E402  (also puts lessons 17 and 18 on the path)


# ---------------------------------------------------------------------------
# Exercise 1: the low-rank update
# ---------------------------------------------------------------------------
#
#   A starts random (the same way nn.Linear starts its weights), B starts at zero.
#   So x @ A @ B is 0 until training changes B: adding LoRA changes nothing at first.
#   alpha / rank scales the update (16 / 16 = 1 in the book's setting).

class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))     # answer: B is (rank, out_dim)
        self.alpha = alpha
        self.rank = rank

    def forward(self, x):
        return (self.alpha / self.rank) * (x @ self.A @ self.B)     # answer: in -> rank -> out


# ---------------------------------------------------------------------------
# Exercise 2: a Linear layer plus its update
# ---------------------------------------------------------------------------
#
#   The original layer stays as it is (and will be frozen); LoRA adds its correction.

class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)     # answer: the layer's shape

    def forward(self, x):
        return self.linear(x) + self.lora(x)     # answer: old output + the update


# ---------------------------------------------------------------------------
# Exercise 3: put LoRA on every Linear layer
# ---------------------------------------------------------------------------
#
#   Walk through the model's children. A Linear layer gets wrapped in LinearWithLoRA;
#   anything else (a block, the attention, a Sequential...) gets searched the same way.
#   In GPT-2 that wraps query, key, value, out_proj and both feed-forward layers in all
#   12 blocks, and the classification head: 73 layers.

def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):     # answer: only Linear layers get LoRA
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)     # answer: search inside this child


# ---------------------------------------------------------------------------
# Exercise 4: freeze GPT-2, count what still learns
# ---------------------------------------------------------------------------
#
#   The book freezes every parameter first and adds LoRA afterwards, so only the new
#   A and B matrices learn: 2,666,528 numbers, 2.1% of GPT-2 with its spam head.

def freeze(model):
    for param in model.parameters():
        param.requires_grad = False     # answer: frozen


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)     # answer: only the ones that learn


# ---------------------------------------------------------------------------
# Exercise 5: fold the updates back into W
# ---------------------------------------------------------------------------
#
#   After training, every LoRA update can be added into its layer's weights:
#       W_new = W + (alpha / rank) * (A @ B).T          (.T because W is stored as (out, in))
#   The merged model gives the same answers as the LoRA model, but it is a plain GPT
#   again: no extra matrix multiplications for every token.

def merge_lora(model):
    for name, module in model.named_children():
        if isinstance(module, LinearWithLoRA):
            lora, merged = module.lora, module.linear
            with torch.no_grad():
                merged.weight += (lora.alpha / lora.rank) * (lora.A @ lora.B).T     # answer: (in, out) -> (out, in), W's shape
            setattr(model, name, merged)     # answer: the plain Linear layer, LoRA now inside it
        else:
            merge_lora(module)
    return model


# ---------------------------------------------------------------------------
# Given: the spam head, the adapter file
# ---------------------------------------------------------------------------

def add_spam_head(model, num_classes=2):
    """The new 2-score head, made exactly the book's way (seed 123), nothing frozen yet."""
    torch.manual_seed(123)
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)
    return model


def lora_state(model):
    """What to save: every LoRA matrix (the "adapter"), plus the little 2-score head. The head never
    trained, but it is random (seed 123) and not in GPT-2's file. The rest is GPT-2, already on your disk."""
    return {name: p.detach().cpu() for name, p in model.named_parameters()
            if ".lora." in name or name.startswith("out_head.")}
