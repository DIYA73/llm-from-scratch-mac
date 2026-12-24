r"""
Lesson 32: distillation: a small model learns a big model's reasoning
(Build a Reasoning Model (From Scratch), chapter 8: Distilling reasoning models for efficient reasoning)

Lessons 30 and 31 trained Qwen3 0.6B Base with rewards: it wrote replies, and your verifier said which
were right. This chapter, the book's last, trains it on another model's replies instead. A big model,
the teacher (DeepSeek-R1, 671 billion parameters), solved MATH's 12,000 training problems, thinking out
loud, and the small one, the student, learns to write what it wrote, token by token. That's
distillation: how DeepSeek made its small R1 models, and Qwen its small thinking models. In the book,
one pass over about 6,700 of the teacher's replies takes the base model from 15.2% to 30.6% on MATH-500
(45.0% with Qwen3 235B as the teacher). Lesson 27's thinking model, Qwen's own, gets 48.2%.

  1.     the teacher's reply: <think>, its thinking, </think>, its answer   (format_distilled_answer)
  2-4.   a training example: the prompt, the reply and the end token      (build_examples)
  5.     a validation set, put aside                                       (split_train_val)
  6-9.   the loss: the cross-entropy on the reply's tokens                 (compute_example_loss)
  10-11. a training step on one reply                                      (distill_step)
  12-13. soft distillation: the teacher's whole distribution (8.1)         (soft_distillation_loss)

Run the checker:
    python check32.py
"""
import csv
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson31"))
from lesson31 import (download_from_github, evaluate_math500_stream, extract_final_candidate,  # noqa: E402,F401
                      grade_answer, load_math500_test, load_model_and_tokenizer, pick_device, render_prompt,
                      sequence_logprob)
from lesson27 import BASE_REPO, REASONING_REPO  # noqa: E402,F401  (lesson31 put lessons 24 to 30 on the path)
from lesson25 import Qwen3Tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Exercise 1: the teacher's reply (section 8.3)
# ---------------------------------------------------------------------------
#
#   Each row of the book's dataset is a MATH training problem and DeepSeek-R1's reply, in two parts:
#   message_thinking, its long working-out, and message_content, the answer it wrote after it (with the
#   \boxed{}). The student learns both, as one text: the thinking between <think> and </think>, a blank
#   line, then the answer. The tags aren't needed (the book's exercise 8.2 trains without them), but
#   they mark where the thinking ends, so an app can hide it, as Qwen's own thinking model does.
#   1. <think>, the thinking, </think>, two line breaks ("\n\n"), then the answer: one f-string

def format_distilled_answer(entry, use_think_tokens=True):
    content = str(entry["message_content"]).strip()
    if not content:
        raise ValueError("Missing non-empty 'message_content' field.")
    thinking = str(entry["message_thinking"]).strip()
    if not use_think_tokens:                         # exercise 8.2: the same text, without the tags
        return f"{thinking}\n\n{content}" if thinking else content
    return f"<think>{thinking}</think>\n\n{content}"     # answer: the tags around the thinking


# ---------------------------------------------------------------------------
# Exercises 2, 3 and 4: a training example (section 8.4)
# ---------------------------------------------------------------------------
#
#   A training example is the token IDs of the prompt and the reply in one list, and where the reply
#   starts. The prompt is chapter 3's (render_prompt), in Qwen's chat format: the reasoning tokenizer
#   wraps it as the user's turn and opens the assistant's ("<|im_start|>assistant"). The reply is that
#   turn, already open: it mustn't be wrapped again. It ends with the tokenizer's end token
#   (<|im_end|> for the reasoning tokenizer), so the student also learns when to stop.
#   2. the reply's token IDs without the chat wrapper (encode's chat_wrapped)
#   3. the prompt, the reply and the end token, one list (tokenizer.eos_token_id, in a list of its own)
#   4. where the reply starts: the number of prompt tokens

def build_examples(data, tokenizer, use_think_tokens=True):
    examples = []
    skipped = 0
    for entry in data:
        try:
            prompt = render_prompt(entry["problem"])
            prompt_ids = tokenizer.encode(prompt)
            target_answer = format_distilled_answer(entry, use_think_tokens)
            answer_ids = tokenizer.encode(target_answer, chat_wrapped=False)     # answer: the turn is open
            token_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]     # answer: one list
            if len(token_ids) < 2:
                skipped += 1
                continue
            examples.append({"token_ids": token_ids, "prompt_len": len(prompt_ids)})     # answer: the reply starts here
        except (KeyError, TypeError, ValueError):        # a row without its fields, or without an answer
            skipped += 1
    return examples, skipped


def length_stats(lengths):
    """(average, shortest, its index, longest, its index), as the book's compute_length prints them."""
    shortest, longest = min(lengths), max(lengths)
    return round(sum(lengths) / len(lengths)), shortest, lengths.index(shortest), longest, lengths.index(longest)


def compute_length(examples, answer_only=False):
    """The book's: the average, shortest and longest example (the prompt and the reply, or the reply only),
    printed, and returned as length_stats does."""
    stats = length_stats([len(ex["token_ids"]) - (ex["prompt_len"] if answer_only else 0) for ex in examples])
    print(f"Average: {stats[0]} tokens")
    print(f"Shortest: {stats[1]} tokens (index {stats[2]})")
    print(f"Longest: {stats[3]} tokens (index {stats[4]})")
    return stats


def filter_examples_by_max_len(examples, max_len=2048):
    """The book's: only the examples of at most max_len tokens (a long one takes the most memory)."""
    return [s for s in examples if len(s["token_ids"]) <= max_len]


# ---------------------------------------------------------------------------
# Exercise 5: a validation set (section 8.4.3)
# ---------------------------------------------------------------------------
#
#   A few examples go aside before training: the validation set. The model never trains on them, so
#   its loss on them says how it does on replies it hasn't seen (on its training examples, it could just
#   be memorizing). The book shuffles with a fixed seed, random.Random(123), and puts the first 25 aside.
#   5. the training set and the validation set: everything after the first val_size examples, and the
#      first val_size

def split_train_val(examples, val_size=25, seed=123):
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled[val_size:], shuffled[:val_size]     # answer: training, validation


# ---------------------------------------------------------------------------
# Exercises 6 to 9: the loss on the reply (section 8.6)
# ---------------------------------------------------------------------------
#
#   Distillation's loss is the cross-entropy on the reply's tokens: the average, over them, of minus the
#   log of the probability the student gave the teacher's token. It's Lesson 30's sequence_logprob,
#   divided by the number of reply tokens, with a minus sign (the book shows both give 1.68). Position t
#   of the logits predicts token t + 1, so the model reads every token but the last, and each position's
#   target is the token after it: the same list, shifted by one. The prompt is the question, not the
#   teacher's work, so the loss leaves its tokens out. The reply's first token is predicted at the
#   prompt's last position, prompt_len - 1.
#   6. the input: every token but the last
#   7. the targets: every token but the first
#   8. the first position that predicts a reply token (the max with 0 is for an empty prompt)
#   9. torch.nn.functional.cross_entropy of the reply's logits and its targets (its default: the mean)

def compute_example_loss(model, example, device):
    token_ids = example["token_ids"]
    prompt_len = example["prompt_len"]
    input_ids = torch.tensor(token_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)     # answer: not the last
    target_ids = torch.tensor(token_ids[1:], dtype=torch.long, device=device)     # answer: the next tokens
    logits = model(input_ids).squeeze(0)
    answer_start = max(prompt_len - 1, 0)     # answer: the prompt's last position
    answer_logits = logits[answer_start:]
    answer_targets = target_ids[answer_start:]
    loss = torch.nn.functional.cross_entropy(answer_logits, answer_targets)     # answer: the mean, reply only
    return loss


@torch.no_grad()
def evaluate_examples(model, examples, device):
    """The book's: the average loss over some examples, without training (the validation loss)."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    num_examples = 0
    for example in examples:
        loss = compute_example_loss(model, example, device)
        total_loss += loss.item()
        num_examples += 1
    if was_training:
        model.train()
    return total_loss / num_examples


# ---------------------------------------------------------------------------
# Exercises 10 and 11: a training step (section 8.7)
# ---------------------------------------------------------------------------
#
#   The book trains on one teacher reply at a time (a batch of 1: a reply can be 2,048 tokens long).
#   Each step: clear the last step's gradients, the loss, its gradients, clip them if they're too long
#   (the book uses 1.0, as in chapter 6), then AdamW's update. It's chapter 6's step with another loss.
#   10. the gradients of the loss
#   11. AdamW's update

def distill_step(model, optimizer, example, device, grad_clip_norm=None):
    optimizer.zero_grad()
    loss = compute_example_loss(model, example, device)
    loss.backward()     # answer: the gradients
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()     # answer: the update
    return loss.item()


# ---------------------------------------------------------------------------
# Exercises 12 and 13: soft distillation (section 8.1)
# ---------------------------------------------------------------------------
#
#   This chapter does hard distillation: the teacher's tokens are the targets, and its text is all it
#   takes. Soft distillation also needs the teacher's probability for every token in the vocabulary, at
#   every position, and the student learns to match all of them. Its loss is the KL divergence
#   KL(p_teacher || p_student): at each position, the sum over the vocabulary of
#   p_teacher * (log p_teacher - log p_student). It's 0 when the two agree, and it counts each of the
#   student's mistakes by how likely the teacher found that token. Teacher and student need the same
#   vocabulary: Qwen3 0.6B Base and Qwen's thinking model share one (the demo tries them), DeepSeek-R1's
#   is another. Hard distillation is the soft one with a teacher sure of its own token: then the KL is
#   the cross-entropy (the checker shows it).
#   12. each position's KL: the sum over the vocabulary (dim=-1) of the teacher's probabilities
#       (teacher_logprobs.exp()) times the difference of the two log-probabilities
#   13. the average over the positions

def soft_distillation_loss(student_logits, teacher_logits):
    student_logprobs = torch.log_softmax(student_logits.float(), dim=-1)
    teacher_logprobs = torch.log_softmax(teacher_logits.float(), dim=-1)
    kl = torch.sum(teacher_logprobs.exp() * (teacher_logprobs - student_logprobs), dim=-1)     # answer: per position
    return kl.mean()     # answer: their average


# ---------------------------------------------------------------------------
# Given: the book's training loop, its files, and its data
# ---------------------------------------------------------------------------
#
#   The book's loop (section 8.7) with your distill_step: epochs over the training set, shuffled at the
#   start of each, the validation loss every log_every steps (a line and a CSV row), and a checkpoint
#   after each epoch.

def train_distillation(model, train_examples, val_examples, device, epochs=2, lr=5e-6, grad_clip_norm=None,
                       seed=123, log_every=50, checkpoint_dir="checkpoints", csv_log_path=None):
    """checkpoint_dir=None: no checkpoints (the demo's short run)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    total_steps = epochs * len(train_examples)
    global_step = 0
    rng = random.Random(seed)
    if csv_log_path is None:
        csv_log_path = f"train_distill_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_log_path = Path(csv_log_path)
    for epoch in range(1, epochs + 1):
        epoch_examples = list(train_examples)
        rng.shuffle(epoch_examples)
        for example in epoch_examples:
            global_step += 1
            loss = distill_step(model, optimizer, example, device, grad_clip_norm)
            if log_every and global_step % log_every == 0:
                val_loss = evaluate_examples(model, val_examples, device)
                model.train()
                print(f"[Epoch {epoch}/{epochs} Step {global_step}/{total_steps}] "
                      f"train_loss={loss:.4f} val_loss={val_loss:.4f}")
                append_csv_metrics(csv_log_path, epoch, global_step, loss, val_loss)
        if checkpoint_dir is not None:
            ckpt_path = save_checkpoint(model, checkpoint_dir, global_step, suffix=f"epoch{epoch}")
            print(f"Saved checkpoint to {ckpt_path}")
    return model


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    ckpt_path = checkpoint_dir / f"qwen3-0.6B-distill-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def append_csv_metrics(csv_log_path, epoch_idx, total_steps, train_loss, val_loss):
    csv_log_path = Path(csv_log_path)
    if not csv_log_path.exists():
        csv_log_path.write_text("epoch,total_steps,train_loss,val_loss\n", encoding="utf-8")
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(f"{epoch_idx},{total_steps},{train_loss:.6f},{val_loss:.6f}\n")


def read_distill_log(csv_path):
    """A distillation log's rows (the book's or yours) as dicts of numbers."""
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f) if row.get("total_steps")]


DISTILL_URL = "https://huggingface.co/datasets/rasbt/math_distill/resolve/main/data/"
DISTILL_BACKUP = "https://f001.backblazeb2.com/file/reasoning-from-scratch/MATH/"
PARTITIONS = ("deepseek-r1-math-train", "deepseek-r1-math500", "qwen3-235b-a22b-math-train",
              "qwen3-235b-a22b-math500")


def download_file(url, out, label=None):
    """A file downloaded once, with its progress in MB, to out (by way of out.part, so a broken download
    doesn't look finished)."""
    out = Path(out)
    if out.exists():
        return out
    part = out.with_name(out.name + ".part")

    def report(blocks, block_size, total):
        done = blocks * block_size / 1e6
        if total > 0:
            done = min(done, total / 1e6)
        size = f" of {total / 1e6:.1f}" if total > 0 else ""
        print(f"  downloading {label or out.name}: {done:.1f}{size} MB   ", end="\r", flush=True)
    urllib.request.urlretrieve(url, part, reporthook=report)
    print()
    part.rename(out)
    return out


def load_distill_data(partition="deepseek-r1-math-train", folder=Path(__file__).resolve().parent):
    """The book's load_distill_data (section 8.3): a teacher's replies, from its Hugging Face dataset (a
    backup if that fails), downloaded once into this folder. Each row: problem, gtruth_answer,
    message_thinking, message_content."""
    assert partition in PARTITIONS, f"partition must be one of {PARTITIONS}"
    path = Path(folder) / f"{partition}.json"
    if not path.exists():
        try:
            download_file(DISTILL_URL + f"{partition}.json", path)
        except OSError as error:
            print(f"  ({type(error).__name__}: {error}; trying the book's backup)")
            download_file(DISTILL_BACKUP + f"{partition}.json", path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_tokenizer(which="reasoning"):
    """A Qwen3 tokenizer without its model (cached since Lesson 27). The reasoning tokenizer is the book's
    choice here: the chat format, the end token <|im_end|>, and <think> and </think> as single tokens. The
    base tokenizer (exercise 8.2): plain text, and <|endoftext|>."""
    from huggingface_hub import hf_hub_download
    repo = REASONING_REPO if which == "reasoning" else BASE_REPO
    path = hf_hub_download(repo, "tokenizer.json")
    if which == "reasoning":
        return Qwen3Tokenizer(path, repo_id=repo, apply_chat_template=True, add_generation_prompt=True,
                              add_thinking=True)
    return Qwen3Tokenizer(path, repo_id=repo, apply_chat_template=False)
