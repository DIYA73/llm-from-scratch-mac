r"""Lesson 32 demo: distillation (chapter 8). DeepSeek-R1's replies to MATH's 12,000 training problems, your training
examples next to the book's numbers, the loss, hard and soft distillation with Qwen's thinking model as a teacher,
the chapter's 20-step run, the book's 3-epoch runs, then distillation on your Mac, scored on MATH-500.

Run it once check32.py says 8/8:
    python demo32.py                  400 of the teacher's replies (40 to 60 min in all)
    python demo32.py --steps 1000     more of them (a few seconds a step)
    python demo32.py --teacher qwen3  Qwen3 235B's replies instead (the book's best)
    python demo32.py --no-think       the book's exercise 8.2: no <think> tags
    python demo32.py --score          no training: score the model a run saved
    python demo32.py --book           no training: the book's model after one epoch on
                                                                   the teacher's replies (downloads 1.5 GB)
The run is saved every 50 steps. If the GPU runs out of memory, the demo starts again by itself from the last
save; after Ctrl+C, the same command carries on from where it stopped (--fresh starts over). Your Mac stays awake
until it's done (macOS's caffeinate): keep the lid open. Downloads the teacher's replies (108 MB) once.
"""
import argparse
import contextlib
import gc
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # an op the Mac's GPU lacks runs on the CPU instead
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from lesson32 import (build_examples, compute_example_loss, distill_step, download_from_github,  # noqa: E402
                      evaluate_examples, evaluate_math500_stream, extract_final_candidate, filter_examples_by_max_len,
                      format_distilled_answer, grade_answer, length_stats, load_distill_data, load_math500_test,
                      load_model_and_tokenizer, load_tokenizer, pick_device, read_distill_log, render_prompt,
                      save_checkpoint, sequence_logprob, soft_distillation_loss, split_train_val, train_distillation,
                      append_csv_metrics)

HERE = Path(__file__).resolve().parent
LESSON27, LESSON30, LESSON31 = HERE.parent / "lesson27", HERE.parent / "lesson30", HERE.parent / "lesson31"
RESUME = HERE / "distill32-resume.pt"     # the run so far: weights, AdamW's averages, the log
CSV_LOG = HERE / "distill32-metrics.csv"  # the book's format: epoch, total_steps, train_loss, val_loss
SAVE_EVERY = 50                           # steps between saves
VAL_EVERY = 50                            # steps between validation losses (the book's log_every)
RESTARTS = 2                              # fresh starts after running out of memory, before giving up
PROBLEM = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"     # the chapter's problem: x = 83
TEACHERS = {
    "deepseek": {"name": "DeepSeek-R1", "short": "DeepSeek-R1", "size": "671B", "train": "deepseek-r1-math-train",
                 "math500": "deepseek-r1-math500", "log": "ch08/03_logs/deepseek-r1-2048_distill_metrics.csv",
                 "ckpt": "ch08_distill_deepseek_r1/checkpoints/qwen3-0.6B-distill-step06682-epoch1.pth",
                 "book": [30.6, 32.4, 33.6], "book_val": [0.5436, 0.5349, 0.5343],
                 "no_think": [31.8, 31.8, 30.2], "epoch_steps": 6682},
    "qwen3": {"name": "Qwen3 235B A22B", "short": "Qwen3 235B", "size": "235B", "train": "qwen3-235b-a22b-math-train",
              "math500": "qwen3-235b-a22b-math500", "log": "ch08/03_logs/qwen3-235b-a22-b-2048_distill_metrics.csv",
              "ckpt": "ch08_distill_qwen3_235b_a22b/checkpoints/qwen3-0.6B-distill-step05746-epoch1.pth",
              "book": [45.0, 43.8, 44.2], "book_val": [0.4043, 0.3963, 0.3948],
              "no_think": [44.8, 39.4, 39.8], "epoch_steps": 5746},
}
BOOK_REPO = "rasbt/qwen3-from-scratch-distill-checkpoints"
# The chapter's printed numbers, for DeepSeek-R1's replies (its notebook, ch08_main.ipynb)
BOOK = {"rows": 12000, "teacher_right": 10871, "skipped": 0, "all": (2946, 236, 10846, 42005, 2529),
        "kept": 6695, "kept_stats": (1180, 236, 5971, 2048, 5587), "train": 6670, "val": 25,
        "train_stats": (1180, 236, 5730, 2048, 1319), "val_stats": (1106, 481, 15, 1918, 12),
        "shortest_loss": 1.68, "train3": 0.98, "val3": 1.02,
        "short_run": [(5, 0.9648, 0.9082), (10, 0.9844, 0.8871), (15, 0.8008, 0.8707), (20, 0.7148, 0.8586)]}


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def bullet(text):
    print(textwrap.fill(text, width=100, initial_indent="  - ", subsequent_indent="    "))


def para(text, indent="  "):
    print(textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent))


def short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def ends(text, head=300, tail=200):
    """A long text's start and its end."""
    text = str(text)
    return text if len(text) <= head + tail + 20 else f"{text[:head].rstrip()}\n     [...]\n{text[-tail:].lstrip()}"


def indent(text, prefix="     "):
    return "\n".join(prefix + line for line in str(text).splitlines())


def lr_text(lr):
    """A learning rate as the lessons write it: 1e-5, 5e-6."""
    mantissa, exponent = f"{lr:.1e}".split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def mark(mine, book, shown=None):
    """✅ when your number is the book's, else the book's next to it (shown: how to write it)."""
    return "✅ the book's" if mine == book else f"the book: {shown if shown is not None else book}"


def stats_line(stats):
    avg, lo, lo_i, hi, hi_i = stats
    return f"average {avg:,} tokens, shortest {lo:,} (index {lo_i:,}), longest {hi:,} (index {hi_i:,})"


def read_log(path, n):
    """A MATH-500 log's first n records, or None if it has fewer."""
    path = Path(path)
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:n] if len(rows) >= n else None


def free(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def gpu_gb(device):
    """What the Mac's GPU holds for this program, in GB (0 on the CPU)."""
    return torch.mps.driver_allocated_memory() / 1e9 if device.type == "mps" else 0.0


def weights_and_more(model):
    """GB for the weights, their gradients and AdamW's two averages: 4 copies of the parameters."""
    return 4 * sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9


def is_out_of_memory(error):
    """PyTorch says "out of memory"; when the GPU's command fails, macOS says "Insufficient Memory"."""
    text = str(error).lower()
    oom = getattr(torch, "OutOfMemoryError", ())
    return isinstance(error, oom) or any(s in text for s in ("out of memory", "outofmemory", "insufficient memory"))


def keep_awake():
    """On a Mac, macOS's caffeinate keeps it from going to sleep until this program ends (-w: wait for our pid).
    In its own session, so Ctrl+C here doesn't stop it."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    return False


def load_model(which, device):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_model_and_tokenizer(which, device)


def use_gradient_checkpointing(model):
    """Lesson 20's memory saver, for training only: each block's in-between results are worked out again in
    the backward pass instead of kept. The same gradients; generating (the KV cache) runs as before."""
    for block in model.trf_blocks:
        plain = block.forward

        def forward(x, mask, cos, sin, start_pos=0, cache=None, plain=plain):
            if cache is None and torch.is_grad_enabled():
                return checkpoint(plain, x, mask, cos, sin, start_pos, None, use_reentrant=False,
                                  preserve_rng_state=False)
            return plain(x, mask, cos, sin, start_pos=start_pos, cache=cache)
        block.forward = forward


def keep_in_place(model, optimizer, device):
    """What lasts the whole run is made once and kept together in the GPU's memory: the gradients (zeroed
    after each step instead of freed and made again) and AdamW's averages (made on a cleared GPU). A step's
    in-between results then take memory of their own, which goes back to macOS when the step ends. The
    numbers are the same as before.
    Why: PyTorch packs a Mac's tensors of 10 to 512 MB into blocks of 1 GB, and a block goes back to macOS
    only once nothing in it is left. Freed and made again every step, the gradients landed among the step's
    in-between results; each block left holding a gradient stayed taken, so the GPU held more and more,
    up to 12.4 GB for 4.8 GB of weights, gradients and averages, until macOS had no more to give it."""
    for param in model.parameters():
        if param.requires_grad and param.grad is None:
            param.grad = torch.zeros_like(param)
    zero_grad = optimizer.zero_grad
    optimizer.zero_grad = lambda set_to_none=True: zero_grad(set_to_none=False)    # your distill_step's call

    def before_update(opt, args, kwargs):
        if not opt.state:                         # AdamW's first update makes its averages: on a cleared GPU
            free(device)
    optimizer.register_step_pre_hook(before_update)


def use_length_buckets(model, size=64):
    """The Mac's GPU builds and keeps a compiled program for each new tensor shape, and every reply has its own
    length. So a pass over a whole example pads it to a multiple of 64 and drops the extra positions' logits:
    32 shapes up to 2,048 instead of hundreds. Causal attention keeps the padding out of the real positions."""
    plain = model.forward

    def forward(in_idx, cache=None):
        if cache is None:
            n = in_idx.shape[1]
            extra = -n % size
            if extra:
                in_idx = torch.nn.functional.pad(in_idx, (0, extra))
            return plain(in_idx)[:, :n]
        return plain(in_idx, cache=cache)
    model.forward = forward


def prepare_for_training(model):
    use_gradient_checkpointing(model)
    use_length_buckets(model)
    return model


# ---------------------------------------------------------------------------
# Sections 1 and 2: the teacher's replies, and the training examples
# ---------------------------------------------------------------------------

def teacher_accuracy(rows, label, book=None):
    """Your Lesson 27 grader on the teacher's answers (the book's evaluate_json.py does the same)."""
    right = 0
    start = time.time()
    for i, row in enumerate(rows, start=1):
        right += bool(grade_answer(extract_final_candidate(str(row.get("message_content", ""))),
                                   row.get("gtruth_answer")))
        if i % 1000 == 0:
            print(f"  {label}: {i:,}/{len(rows):,} graded, {right:,} right   ", end="\r", flush=True)
    seconds = time.time() - start
    print(f"  {label}: {right:,} of {len(rows):,} right ({right / len(rows):.1%}) in {seconds:.0f} s"
          + (f"   {mark(right, book, f'{book:,} ({book / len(rows):.1%})')}" if book else "") + " " * 10)
    return right


def the_teachers_replies(teacher):
    t = TEACHERS[teacher]
    section(f"1. The teacher's replies: {t['name']} ({t['size']} parameters) on MATH's 12,000 training problems "
            "(sections 8.2 and 8.3)")
    data = load_distill_data(t["train"])
    path = HERE / f"{t['train']}.json"
    print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB, {len(data):,} rows"
          + ("   (the book: 107.5 MB, 12,000 rows)" if teacher == "deepseek" else ""))
    print(f"  each row: {', '.join(data[0].keys())}")
    row = data[4]
    words = len(str(row["message_thinking"]).split())
    print(f"\n  Row 4, the chapter's example: {short(row['problem'], 160)}")
    print(f"  The right answer: {row['gtruth_answer']}. The teacher thought for {words:,} words, then answered in "
          f"{len(str(row['message_content']).split()):,}.")
    print("  Your format_distilled_answer makes them one text, the one the student learns to write:\n")
    print(indent(ends(format_distilled_answer(row), 420, 260)))
    print()
    right = teacher_accuracy(data, "the teacher's answers, your grader",
                             BOOK["teacher_right"] if teacher == "deepseek" and len(data) == BOOK["rows"] else None)
    para(f"The book trains on every reply that fits in {2048:,} tokens, the wrong ones too. DeepSeek, distilling R1 "
         "into its small models, kept only replies with the right answer (rejection sampling).")
    return data, right


def training_examples(data, tokenizer, max_len, use_think, teacher):
    section(f"2. The training examples (section 8.4): the {'reasoning' if use_think else 'base'} tokenizer, your "
            "build_examples, the book's numbers")
    if use_think:
        sam = "Sam is hired for a 20-day period..."
        prompt_ids = tokenizer.encode(sam)
        answer_ids = tokenizer.encode("<think>Okay, let me try to solve this problem...</think> \\boxed{4}",
                                      chat_wrapped=False)
        print("  The reasoning tokenizer puts the prompt in Qwen's chat format, as the user's turn, and opens the")
        print("  assistant's; the reply (chat_wrapped=False) and the end token come after it:\n")
        print(indent(tokenizer.decode(prompt_ids + answer_ids + [tokenizer.eos_token_id]), "     | "))
        think_ids = tokenizer.encode("<think>", chat_wrapped=False)
        print(f"\n  <think> is {len(think_ids)} token here ({think_ids}): the reasoning tokenizer knows it.")
    else:
        print("  Exercise 8.2: no <think> tags, the base tokenizer, plain text (no chat format), <|endoftext|> at "
              "the end.")
    start = time.time()
    lengths, kept, skipped = [], [], 0
    for lo in range(0, len(data), 500):                 # 500 rows at a time: only the short ones are kept
        examples, skip = build_examples(data[lo:lo + 500], tokenizer, use_think)
        skipped += skip
        lengths += [len(ex["token_ids"]) for ex in examples]
        kept += filter_examples_by_max_len(examples, max_len)
        print(f"  building the examples: {min(lo + 500, len(data)):,}/{len(data):,} rows   ", end="\r", flush=True)
    book = teacher == "deepseek" and use_think and max_len == 2048
    print(f"\n  {len(lengths):,} examples, {skipped} rows skipped, in {time.time() - start:.0f} s"
          + (f"   {mark((len(lengths), skipped), (BOOK['rows'], BOOK['skipped']), '12,000 and 0')}" if book else ""))

    def compare(stats, key):
        return f"\n    {mark(stats, BOOK[key], stats_line(BOOK[key]))}" if book else ""
    all_stats = length_stats(lengths)
    print(f"  all of them: {stats_line(all_stats)}" + compare(all_stats, "all"))
    print(f"  at most {max_len:,} tokens: {len(kept):,} kept, {len(lengths) - len(kept):,} left out"
          + (f"   {mark(len(kept), BOOK['kept'], '6,695 kept, 5,305 left out')}" if book else ""))
    kept_stats = length_stats([len(ex["token_ids"]) for ex in kept])
    print(f"  the ones kept: {stats_line(kept_stats)}" + compare(kept_stats, "kept_stats"))
    train, val = split_train_val(kept, val_size=25, seed=123)
    train_stats = length_stats([len(ex["token_ids"]) for ex in train])
    val_stats = length_stats([len(ex["token_ids"]) for ex in val])
    print(f"\n  Your split_train_val: {len(train):,} to train on, {len(val)} for validation"
          + (f"   {mark((len(train), len(val)), (BOOK['train'], BOOK['val']), '6,670 and 25')}" if book else ""))
    print(f"  training:   {stats_line(train_stats)}" + compare(train_stats, "train_stats"))
    print(f"  validation: {stats_line(val_stats)}" + compare(val_stats, "val_stats"))
    alike = abs(train_stats[0] - val_stats[0]) <= 0.15 * train_stats[0]
    para(f"Exercise 8.1: the two sets' average lengths are {train_stats[0]:,} and {val_stats[0]:,} tokens: "
         + ("alike, so the validation loss measures the same kind of reply. " if alike else
            "apart, as can happen with only 25 for validation: keep it in mind when reading its loss. ")
         + f"Leaving out {1 - len(kept) / len(lengths):.0%} of the replies saves memory: a {max_len:,}-token "
         f"example's logits alone take {max_len * 151936 * 2 / 1e9:.1f} GB, and their gradients as much again.")
    return train, val, {"all": all_stats, "kept": len(kept), "rows": len(lengths), "book": book}


# ---------------------------------------------------------------------------
# Section 3: the loss, and soft distillation
# ---------------------------------------------------------------------------

def the_loss(model, tokenizer, train, val, device, book, use_think, teacher):
    section("3. The loss (sections 8.5 and 8.6): the cross-entropy on the teacher's tokens")
    idx = min(range(len(train)), key=lambda i: len(train[i]["token_ids"]))       # the shortest, as the book does
    ex = train[idx]
    tok = torch.tensor(ex["token_ids"], device=device)
    n_reply = tok.numel() - ex["prompt_len"]
    with torch.no_grad():
        avg_logprob = (-sequence_logprob(model, tok, ex["prompt_len"]) / n_reply).item()
        logits = model(tok[:-1].unsqueeze(0)).squeeze(0)
        start = max(ex["prompt_len"] - 1, 0)
        direct = torch.nn.functional.cross_entropy(logits[start:], tok[1:][start:]).item()
        loss = compute_example_loss(model, ex, device).item()
    print(f"  The shortest training example, index {idx:,}: {tok.numel():,} tokens, {n_reply:,} of them the reply.")
    print(f"     minus Lesson 30's sequence_logprob / {n_reply:,} reply tokens: {avg_logprob:.2f}")
    print(f"     torch's cross_entropy on the reply's logits:              {direct:.2f}")
    print(f"     your compute_example_loss:                               {loss:.2f}"
          + (f"   {mark(round(loss, 2), BOOK['shortest_loss'], '1.68')}" if book else ""))
    train3, val3 = evaluate_examples(model, train[:3], device), evaluate_examples(model, val[:3], device)
    print(f"  your evaluate_examples on 3 training examples: {train3:.2f}"
          + (f"   {mark(round(train3, 2), BOOK['train3'])}" if book else ""))
    print(f"  and on 3 validation examples:                 {val3:.2f}"
          + (f"   {mark(round(val3, 2), BOOK['val3'])}" if book else ""))
    para(f"A loss of {loss:.2f} is a probability of exp(-{loss:.2f}) = {math.exp(-loss):.2f} on the teacher's next "
         "token, on average (the geometric mean). Training pushes it up, token by token, on the teacher's replies.")
    if not use_think:
        return {"shortest": loss, "train3": train3, "val3": val3}

    print("\n  Soft distillation (section 8.1), with Qwen's thinking model as the teacher: it has the same 151,936")
    print("  tokens as your base model, so its probabilities can be compared token by token.")
    thinker, _ = load_model("reasoning", device)
    ids = tok[:-1].unsqueeze(0)
    with torch.no_grad():
        student_logits = model(ids).squeeze(0)[start:]
        teacher_logits = thinker(ids).squeeze(0)[start:]
        targets = tok[1:][start:]
        hard_teacher = torch.nn.functional.cross_entropy(teacher_logits.float(), targets).item()
        soft = soft_distillation_loss(student_logits, teacher_logits).item()
    del thinker, teacher_logits, student_logits
    free(device)
    positions = len(targets)
    print("     " + "hard loss, your base model on the teacher's tokens:".ljust(56) + f"{loss:.2f}")
    print("     " + "hard loss, Qwen's thinking model on the same tokens:".ljust(56) + f"{hard_teacher:.2f}")
    print("     " + "soft loss, KL(thinking model || base model):".ljust(56) + f"{soft:.2f}"
          + "  (your soft_distillation_loss)")
    better = (f"The thinking model predicts this reply better ({hard_teacher:.2f} against {loss:.2f}): it already "
              "thinks this way." if hard_teacher < loss else
              f"The thinking model predicts this reply no better ({hard_teacher:.2f} against {loss:.2f}).")
    para(f"{better} For soft distillation it would hand over all its probabilities: {positions:,} positions x "
         f"151,936 = {positions * 151936 / 1e6:.0f} million numbers, {positions * 151936 * 4 / 1e9:.2f} GB in float32, "
         f"for a reply whose text is {len(tokenizer.decode(ex['token_ids'][ex['prompt_len']:]).encode()) / 1e3:.1f} "
         "KB. Hard distillation needs the text only, so the teacher's tokenizer doesn't matter"
         + (": DeepSeek-R1's isn't Qwen's." if teacher == "deepseek" else "."))
    return {"shortest": loss, "train3": train3, "val3": val3, "hard_teacher": hard_teacher, "soft": soft}


# ---------------------------------------------------------------------------
# Sections 4 and 5: the chapter's short run, and the book's 3-epoch runs
# ---------------------------------------------------------------------------

def short_run(model, train, val, device, book):
    section("4. The chapter's short run (section 8.7): your train_distillation, 10 examples, 2 epochs, lr 5e-6")
    print("  The book's settings: train_examples[:10], val_examples[:10], 2 epochs, lr 5e-6, gradient clipping at")
    print("  1.0, seed 123, the validation loss every 5 steps. With your distill_step (and Lesson 20's memory")
    print("  saver).\n")
    prepare_for_training(model)
    torch.manual_seed(0)
    log = HERE / "distill32-short.csv"
    log.unlink(missing_ok=True)
    start = time.time()
    train_distillation(model, train[:10], val[:10], device, epochs=2, lr=5e-6, grad_clip_norm=1.0, seed=123,
                       log_every=5, checkpoint_dir=None, csv_log_path=log)
    minutes = (time.time() - start) / 60
    rows = read_distill_log(log)
    if book:
        print(f"\n  {'step':<8}{'train loss':<14}{'the book':<12}{'val loss':<12}the book")
        for row, (step, b_train, b_val) in zip(rows, BOOK["short_run"]):
            print(f"  {int(row['total_steps']):<8}{row['train_loss']:<14.4f}{b_train:<12.4f}{row['val_loss']:<12.4f}"
                  f"{b_val:.4f}")
        worst = max(max(abs(row["val_loss"] - b[2]), abs(row["train_loss"] - b[1]))
                    for row, b in zip(rows, BOOK["short_run"]))
        if worst < 0.03:
            para(f"{minutes:.1f} min, and within {worst:.3f} of the book's losses: the same 10 examples in the same "
                 "order; the rest is bfloat16 arithmetic on another Mac.")
        else:
            para(f"{minutes:.1f} min. Up to {worst:.3f} from the book's losses: more than bfloat16's rounding would "
                 "explain, so look at sections 2 and 3: are your examples the book's?")
    else:
        para(f"{minutes:.1f} min. (The book's numbers are for DeepSeek-R1's replies with <think> tags, up to 2,048 "
             "tokens: none to compare with here.)")
    return rows


def book_runs():
    section("5. The book's 3-epoch runs (section 8.8): its logs and its MATH-500 scores")
    logs = {}
    folder = HERE / "book-logs"
    folder.mkdir(exist_ok=True)
    for key, t in TEACHERS.items():
        logs[key] = read_distill_log(download_from_github(t["log"], folder / Path(t["log"]).name))

    def val_at(rows, step):
        near = [r for r in rows if r["total_steps"] == step]
        return near[0]["val_loss"] if near else None
    print("  Both runs: the book's distill.py, about 6,700 (DeepSeek-R1) or 5,800 (Qwen3) replies of up to 2,048")
    print("  tokens, 3 epochs, lr 1e-5, gradient clipping at 1.0, 25 for validation, a line every 50 steps: 3 hours")
    print("  on a DGX Spark, 30 minutes on an H100, 15 GB of memory.\n")
    print(f"  {'validation loss at step':<26}{'DeepSeek-R1':<14}Qwen3 235B")
    for step in (50, 100, 200, 400, 1000, 2000):
        cells = [val_at(logs[k], step) for k in TEACHERS]
        print(f"  {step:<26,}" + "".join(f"{c:<14.4f}" if c is not None else f"{'—':<14}" for c in cells))
    for epoch in (1, 2, 3):
        cells = [[r for r in logs[k] if r["epoch"] == epoch][-1]["val_loss"] for k in TEACHERS]
        print(f"  {f'end of epoch {epoch}':<26}" + "".join(f"{c:<14.4f}" for c in cells))
    print(f"\n  {'MATH-500, all 500':<26}{'DeepSeek-R1':<14}{'Qwen3 235B':<14}(without <think>, exercise 8.2)")
    print(f"  {'base model':<26}{15.2:<14.1f}{15.2:<14.1f}")
    for epoch in (1, 2, 3):
        d, q = TEACHERS["deepseek"], TEACHERS["qwen3"]
        print(f"  {f'after epoch {epoch}':<26}{d['book'][epoch - 1]:<14.1f}{q['book'][epoch - 1]:<14.1f}"
              f"({d['no_think'][epoch - 1]:.1f}, {q['no_think'][epoch - 1]:.1f})")
    print(f"  {'Qwen thinking model':<26}{48.2:<14.1f}{48.2:<14.1f}")
    d = logs["deepseek"]
    at400, end1 = val_at(d, 400), [r for r in d if r["epoch"] == 1][-1]["val_loss"]
    bullet(f"Most of the drop comes early: with DeepSeek-R1, the validation loss is {val_at(d, 50):.3f} at step 50 and "
           f"{at400:.3f} at step 400, then {end1:.3f} after all 6,682 steps of the first epoch. Epochs 2 and 3 add "
           "little, in loss or in score.")
    q = logs["qwen3"]
    bullet(f"The teacher matters more: Qwen3 235B's replies take the student to 45.0%, DeepSeek-R1's to 30.6%, "
           "though DeepSeek-R1 is the bigger model. Qwen3 235B is of the student's own family: its replies are closer "
           f"to what the student writes already (their loss is {val_at(q, 50):.3f} at step 50, against "
           f"{val_at(d, 50):.3f}), and "
           f"they end lower ({[r for r in q if r['epoch'] == 3][-1]['val_loss']:.3f}, against "
           f"{[r for r in d if r['epoch'] == 3][-1]['val_loss']:.3f}).")
    bullet("Without <think> tags (exercise 8.2) the scores are about the same or a little lower: the tags help a "
           "little, by marking where the thinking ends.")
    return logs


# ---------------------------------------------------------------------------
# Section 7: distillation on your Mac, with saves and restarts
# ---------------------------------------------------------------------------

class Progress:
    """A line every 10 steps, the validation loss every VAL_EVERY, and what the GPU held: after each step,
    before its in-between results go back to macOS, the most in these 10 steps (and after, at the 10th)."""

    def __init__(self, device, steps, book_log=None, state=None):
        self.device, self.steps, self.book_log = device, steps, book_log or []
        self.rows = list(state["rows"]) if state else []        # one per step: step, loss, tokens, seconds
        self.vals = list(state["vals"]) if state else []        # (step, validation loss)
        self.memory = [tuple(m) for m in state["memory"]] if state else []    # (the most, after), every 10
        self.memory_from = len(self.memory)                     # this process's start
        self.most = 0.0                                         # the most the GPU held, these 10 steps
        self.started = time.time()
        self.done_before = len(self.rows)

    def step(self, step, loss, tokens, seconds):
        self.rows.append({"step": step, "loss": loss, "tokens": tokens, "seconds": seconds})
        if self.device.type == "mps":
            self.most = max(self.most, gpu_gb(self.device))
            torch.mps.empty_cache()                   # the step's in-between results go back: every step
        if step % 10 == 0 or step == self.steps:
            busy, self.most = self.most, 0.0
            self.memory.append((busy, gpu_gb(self.device)))
            last = self.rows[-10:]
            secs = sum(r["seconds"] for r in last) / len(last)
            toks = sum(r["tokens"] for r in last) / max(sum(r["seconds"] for r in last), 1e-9)
            eta = secs * (self.steps - step) / 60
            gpu = f"  GPU {busy:4.1f} GB" if self.device.type == "mps" else ""
            loss = sum(r["loss"] for r in last) / len(last)
            print(f"  [Step {step:>{len(str(self.steps))}}/{self.steps}] loss={loss:.4f} (the last {len(last)})  "
                  f"{secs:4.1f} s a step ({toks:4.0f} tok/s){gpu}  ETA {eta:4.1f} min", flush=True)

    def validation(self, step, val_loss):
        self.vals.append((step, val_loss))
        book = [r["val_loss"] for r in self.book_log if r["total_steps"] == step]
        ref = f"   the book's run at step {step}: {book[0]:.4f} (its own 25)" if book else ""
        print(f"     validation loss at step {step}: {val_loss:.4f}{ref}", flush=True)


def save_resume(model, optimizer, done, settings, progress):
    """Everything the run needs to carry on after step `done`, written to a new file that then replaces the
    old one: a crash while saving leaves the last save as it was."""
    tmp = RESUME.with_suffix(".tmp")
    torch.save({"step": done, "settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rows": progress.rows, "vals": progress.vals, "memory": progress.memory}, tmp)
    tmp.replace(RESUME)


def load_resume():
    if not RESUME.exists():
        return None
    try:
        return torch.load(RESUME, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:
        print(f"  Couldn't read {RESUME.name} ({type(error).__name__}), so this run starts over.")
        return None


def trim_csv(path, done):
    """Keep the CSV's rows up to step `done`: a run that went on past its last save redoes those steps."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        keep = lines[:1] + [line for line in lines[1:] if line and int(line.split(",")[1]) <= done]
        path.write_text("\n".join(keep) + "\n", encoding="utf-8")


def validation_loss(model, val, device):
    """Your evaluate_examples one reply at a time, the GPU cleared after each: the same average (each loss
    added in the same order), without 25 replies' in-between results piling up in the GPU's memory."""
    total = 0.0
    for example in val:
        total += evaluate_examples(model, [example], device)
        if device.type == "mps":
            torch.mps.empty_cache()
    return total / len(val)


def distill(model, train, val, device, settings, progress, state=None):
    """Your distill_step on the first `steps` examples of the book's first epoch (train_distillation's order:
    random.Random(seed).shuffle), the validation loss every VAL_EVERY steps (and before the first), a save every
    SAVE_EVERY. Returns how it ended ("done", "stopped" or "out of memory"), the steps done and the last save."""
    prepare_for_training(model)
    free(device)                                 # what the sections before left in the GPU's memory goes
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    moved = [False]                     # True from AdamW's update until the step is written down
    optimizer.register_step_pre_hook(lambda *_: moved.__setitem__(0, True))
    rng, order = random.Random(settings["seed"]), []
    while len(order) < settings["steps"]:               # train_distillation's epochs, one after the other
        epoch = list(train)
        rng.shuffle(epoch)
        order += epoch
    done = saved = 0
    if state is not None:
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))     # AdamW's averages, next to the weights
        done = saved = state["step"]
    keep_in_place(model, optimizer, device)                    # the gradients, next to them
    model.train()
    steps = settings["steps"]
    try:
        if done == 0:
            progress.validation(0, validation_loss(model, val, device))
            model.train()
        for step in range(done, steps):
            moved[0] = False
            example = order[step]
            start = time.time()
            loss = distill_step(model, optimizer, example, device, grad_clip_norm=1.0)
            seconds = time.time() - start
            done, moved[0] = step + 1, False
            progress.step(done, loss, len(example["token_ids"]), seconds)
            if done % VAL_EVERY == 0 or done == steps:
                val_loss = validation_loss(model, val, device)
                model.train()
                progress.validation(done, val_loss)
                append_csv_metrics(CSV_LOG, 1 + (done - 1) // len(train), done, loss, val_loss)
            if done % SAVE_EVERY == 0 and done < steps:
                save_resume(model, optimizer, done, settings, progress)
                saved = done
                print(f"  (the run is saved at step {done})")
            if done % VAL_EVERY == 0 or done % SAVE_EVERY == 0:
                free(device)                     # the validation's and the save's leftovers go before the next step
        return "done", done, saved
    except KeyboardInterrupt:
        if moved[0]:                                      # the weights are past step `done`: the last save stands
            print("\n  Stopped while AdamW was changing the weights, so the last save stands.")
        else:
            save_resume(model, optimizer, done, settings, progress)
            saved = done
            print(f"\n  The run is saved at step {done}.")
        return "stopped", done, saved
    except RuntimeError as error:
        if not is_out_of_memory(error):
            raise
        print(f"\n  Your Mac's GPU ran out of memory in step {done + 1}:")
        print(f"  {str(error).strip().splitlines()[0][:150]}")
        return "out of memory", done, saved


def start_again(args, settings, progress, saved):
    """After running out of memory: the same command in a fresh process (all the GPU's memory back), which
    carries on from the last save. At most RESTARTS times, then it stops and says what to do."""
    if args.restarts_left > 0:
        where = f"from the save at step {saved}" if saved else "from the start (no save yet)"
        print(f"\n  Starting again in a fresh process {where}, with all of the GPU's memory back "
              f"({args.restarts_left} more restart{'s' if args.restarts_left > 1 else ''} allowed)...\n", flush=True)
        argv = [sys.executable, str(Path(__file__).resolve()), f"--restarts-left={args.restarts_left - 1}",
                f"--steps={settings['steps']}", f"--lr={settings['lr']}", f"--max-len={settings['max_len']}",
                f"--teacher={settings['teacher']}", f"--seed={settings['seed']}", f"--problems={args.problems}",
                f"--max-new-tokens={args.max_new_tokens}"] + (["--no-think"] if settings["no_think"] else []) + \
               (["--cpu"] if args.cpu else [])
        os.execv(sys.executable, argv)
    print("\n  It ran out of memory again. Quit the apps you don't need (web browsers most of all: Activity")
    print("  Monitor > Memory shows what uses the most), then run the same command: it carries on from the")
    print("  last save. If it keeps happening, add --max-len 1024 --fresh (shorter replies, from the start).")
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Sections 8 to 11: the distilled model, and the tables
# ---------------------------------------------------------------------------

def problem_table(math500, columns):
    """columns: (title, log or None)"""
    print(f"  {'#':<4}{'right answer':<20}" + "".join(f"{title:<22}" for title, _ in columns))
    for i, row in enumerate(math500):
        cells = []
        for _, log in columns:
            if log is None:
                cells.append("—")
            else:
                rec = log[i]
                cells.append(f"{'✅' if rec['correct'] else '❌'} {short(rec['extracted'], 17)}")
        print(f"  {i + 1:<4}{short(row['answer'], 18):<20}" + "".join(f"{c:<22}" for c in cells))


def score(log):
    right = sum(r["correct"] for r in log)
    tokens = sum(r["num_tokens"] for r in log) / len(log)
    return right, tokens


def score_table(n, rows):
    """rows: (label, log or None, the book's)"""
    print(f"  {'model':<44}{'right':<9}{'tokens/reply':<15}the book (all 500)")
    for label, log, book in rows:
        if log is None:
            print(f"  {label:<44}{'—':<9}{'':<15}{book}")
        else:
            right, tokens = score(log)
            print(f"  {label:<44}{f'{right}/{n}':<9}{tokens:<15,.0f}{book}")


def base_log(n):
    for path in (HERE / "math500-base.jsonl", LESSON31 / "math500-base.jsonl", LESSON30 / "math500-base.jsonl",
                 LESSON27 / "math500-base-question.jsonl"):
        log = read_log(path, n)
        if log is not None:
            return log
    return None


def teacher_log(teacher, math500, tokenizer):
    """The teacher's replies to the same MATH-500 problems (the book's dataset has them too), graded like a
    model's: a log in the same format."""
    t = TEACHERS[teacher]
    rows = load_distill_data(t["math500"])
    by_problem = {r["problem"]: r for r in rows}
    out = []
    for i, row in enumerate(math500, start=1):
        r = by_problem.get(row["problem"])
        if r is None:
            return None
        extracted = extract_final_candidate(str(r.get("message_content", "")))
        reply = format_distilled_answer(r) if r.get("message_thinking") is not None else str(r["message_content"])
        out.append({"index": i, "extracted": extracted, "correct": bool(grade_answer(extracted, row["answer"])),
                    "num_tokens": len(tokenizer.encode(reply, chat_wrapped=False))})
    all_right = sum(bool(grade_answer(extract_final_candidate(str(r.get("message_content", ""))),
                                      r.get("gtruth_answer"))) for r in rows)
    return out, all_right, len(rows)


def score_trained(model, tokenizer, device, math500, settings, label, out_name, teacher_info):
    n = len(math500)
    think = not settings["no_think"]
    section("8. The chapter's problem again, greedy (before training, Lesson 28 got \\boxed{20})")
    with torch.no_grad():
        reply = generate(model, tokenizer, render_prompt(PROBLEM), device, settings["max_new_tokens"])
    answer = extract_final_candidate(reply)
    print(f"  -> {answer!r}   {'✅ right' if grade_answer(answer, '83') else '❌ wrong'}"
          + (f"   ({'with' if '</think>' in reply else 'without'} </think>)" if think else ""))

    section(f"9. MATH-500 after distillation: the first {n} problems, greedy, up to {settings['max_new_tokens']:,} "
            "tokens")
    trained_log = HERE / out_name
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=trained_log,
                            max_new_tokens=settings["max_new_tokens"], label=label)
    logs = {"base": base_log(n), "l31": read_log(LESSON31 / "math500-clipped.jsonl", n),
            "l30": read_log(LESSON30 / "math500-grpo.jsonl", n), "here": read_log(trained_log, n),
            "thinking": read_log(LESSON27 / "math500-reasoning-question.jsonl", n),
            "teacher": teacher_info[0] if teacher_info else None}
    section("10. Problem by problem")
    problem_table(math500, [("base", logs["base"]), ("GRPO (Lesson 31)", logs["l31"]),
                            ("thinking (Lesson 27)", logs["thinking"]),
                            ("the teacher", logs["teacher"]), ("distilled", logs["here"])])
    return logs


def generate(model, tokenizer, prompt, device, max_new_tokens):
    """Greedy, with the KV cache, printed as it goes (Lesson 27's generator)."""
    from lesson27 import generate_text_stream_concat
    return generate_text_stream_concat(model, tokenizer, prompt, device, max_new_tokens, verbose=True)


def scores(n, logs, settings, steps_done, teacher_info, number=11):
    section(f"{number}. Your scores next to the book's (the first {n} problems; the book: all 500)")
    t = TEACHERS[settings["teacher"]]
    rows = [("base (Lesson 27)", logs["base"], "15.2%, 79 tokens"),
            ("Lesson 30's GRPO: 50 steps", logs["l30"], "46.2% at step 50 (chapter 7's run)"),
            ("Lesson 31's GRPO: clipped + warmup", logs["l31"], "45.2% at step 50, clipped"),
            ("thinking (Lesson 27): Qwen's distilled", logs["thinking"], "48.2%, 1,370 tokens")]
    if teacher_info:
        _, right, total = teacher_info
        rows.append((f"the teacher: {t['short']}'s own replies", logs["teacher"],
                     f"{right / total:.1%} of all {total} (your grader)"))
    epoch = f"{t['book'][0]}% after 1 epoch ({t['epoch_steps']:,} steps)"
    yours = f"distilled: {steps_done:,} steps (yours)" if steps_done else "distilled: yours (its last score)"
    rows.append((yours, logs["here"], epoch))
    if logs.get("book_model") is not None:
        rows.append((f"distilled: the book's, {t['epoch_steps']:,} steps", logs["book_model"], epoch))
    score_table(n, rows)


def what_it_shows(n, logs, settings, train_info, loss_info, progress, teacher_right, steps_done, book_log=None):
    t = TEACHERS[settings["teacher"]]
    print("\nWhat it shows")
    if teacher_right is not None and train_info:
        bullet(f"The teacher, {t['name']}, got {teacher_right / train_info['rows']:.1%} of MATH's training problems "
               f"right, by your grader. {train_info['kept']:,} of its {train_info['rows']:,} replies fit in "
               f"{settings['max_len']:,} tokens: the training set, and 25 kept aside for validation.")
    if loss_info:
        line = (f"The base model's loss on the teacher's tokens: {loss_info['shortest']:.2f} on the shortest example, "
                f"{loss_info['val3']:.2f} on 3 validation replies.")
        if "hard_teacher" in loss_info:
            line += (f" Qwen's thinking model, which Qwen distilled from its bigger models, gets "
                     f"{loss_info['hard_teacher']:.2f} on the shortest; the KL between the two (soft distillation's "
                     f"loss) is {loss_info['soft']:.2f}.")
        bullet(line)
    if progress and progress.vals:
        v0, (s1, v1) = progress.vals[0][1], progress.vals[-1]
        secs = sum(r["seconds"] for r in progress.rows) / max(len(progress.rows), 1)
        line = f"Training: the validation loss went from {v0:.3f} before the first step to {v1:.3f} after {s1:,}"
        if book_log:
            at = {int(r["total_steps"]): r["val_loss"] for r in book_log}
            end1 = [r for r in book_log if r["epoch"] == 1][-1]
            near = [k for k in (50, 400, s1) if k in at]
            line += (" (the book's run: " + ", ".join(f"{at[k]:.3f} at step {k:,}" for k in sorted(set(near)))
                     + f", {end1['val_loss']:.3f} after its first epoch of {int(end1['total_steps']):,})")
        line += f". {secs:.1f} s a step on your Mac"
        if train_info and train_info.get("train"):
            hours = secs * train_info["train"] / 3600
            line += (f": all {train_info['train']:,} replies, one epoch, would take {hours:.1f} hours (the DGX Spark: "
                     "about 1)")
        bullet(line + ".")
    if logs and logs.get("base") is not None and logs.get("here") is not None:
        (rb, _), (rt, tt) = score(logs["base"]), score(logs["here"])
        line = f"MATH-500: {rb}/{n} before, {rt}/{n} after {steps_done:,} steps, at {tt:,.0f} tokens a reply"
        if logs.get("thinking") is not None:
            line += f"; Qwen's thinking model {score(logs['thinking'])[0]}/{n}"
        if logs.get("teacher") is not None:
            line += f"; the teacher {score(logs['teacher'])[0]}/{n}"
        bullet(line + f". The book, after one epoch ({t['epoch_steps']:,} steps): {t['book'][0]}% on all 500. {n} "
               "problems is a small sample: a problem or two either way is noise.")
    bullet("Distillation copies the teacher's way of working, its long thinking, as much as its answers: the replies "
           "get longer, and the student can only get as good as what it manages to copy (the book's best, 45.0%, is "
           "still below Qwen's own thinking model, 48.2%, which Qwen distilled from its bigger models).")
    bullet("That's the book's last chapter. Chapters 6 and 7 trained with rewards (the model finds its own way), "
           "chapter 8 with a teacher (it copies one): DeepSeek-R1 did the first, then distilled into small models, "
           "and Qwen3's small models were distilled from its big ones.")


def score_saved(device, math500, settings, teacher):
    saved = list(HERE.glob("qwen3-0.6B-distill-step*.pth")) + ([RESUME] if RESUME.exists() else [])
    if not saved:
        raise SystemExit("No saved model in lesson32 yet: run demo32.py without --score first.")
    source = max(saved, key=lambda path: path.stat().st_mtime)       # the newest: an unfinished run's save too
    print(f"Loading Qwen3 0.6B Base, then the weights in {source.name}...")
    model, _ = load_model("base", device)
    weights = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    steps = weights["step"] if source == RESUME else int(source.stem.split("step")[-1][:5])
    model.load_state_dict(weights["model"] if source == RESUME else weights)
    del weights
    model.eval()
    tokenizer = load_tokenizer("base" if settings["no_think"] else "reasoning")
    info = optional_teacher(teacher, math500, load_tokenizer("reasoning"))
    logs = score_trained(model, tokenizer, device, math500, settings, "distilled", "math500-distill.jsonl", info)
    scores(len(math500), logs, settings, steps, info)
    what_it_shows(len(math500), logs, settings, None, None, None, None, steps)


def book_model(device, math500, settings, teacher):
    from huggingface_hub import hf_hub_download
    t = TEACHERS[teacher]
    n = len(math500)
    section(f"1. The book's model: Qwen3 0.6B Base after one epoch on {t['name']}'s replies (section 8.8)")
    print(f"  {BOOK_REPO}, {t['ckpt']} (downloaded once)")
    path = hf_hub_download(BOOK_REPO, t["ckpt"])
    model, _ = load_model("base", device)
    # The book's model keeps the input embedding and the output head as two matrices, and its training changed
    # them separately; yours shares one, as Qwen3 0.6B does: give the head its own (as in Lesson 31's --book).
    model.out_head.weight = torch.nn.Parameter(model.tok_emb.weight.detach().clone())
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    tokenizer = load_tokenizer("reasoning")
    print("  Loaded into your Lesson 25 Qwen3Model: the same names, so load_state_dict fits it as it is.")
    section(f"2. MATH-500 with it: the first {n} problems, greedy, the reasoning tokenizer, up to "
            f"{settings['max_new_tokens']:,} tokens")
    book_log = HERE / f"math500-book-distill-{teacher}.jsonl"
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=book_log,
                            max_new_tokens=settings["max_new_tokens"], label="the book's distilled model")
    info = optional_teacher(teacher, math500, tokenizer)
    logs = {"base": base_log(n), "l30": read_log(LESSON30 / "math500-grpo.jsonl", n),
            "l31": read_log(LESSON31 / "math500-clipped.jsonl", n),
            "thinking": read_log(LESSON27 / "math500-reasoning-question.jsonl", n),
            "teacher": info[0] if info else None, "here": read_log(HERE / "math500-distill.jsonl", n),
            "book_model": read_log(book_log, n)}
    section("3. Problem by problem")
    problem_table(math500, [("base", logs["base"]), ("thinking (Lesson 27)", logs["thinking"]),
                            ("the teacher", logs["teacher"]), ("yours, distilled", logs["here"]),
                            ("the book's, distilled", logs["book_model"])])
    scores(n, logs, settings, None, info, number=4)
    if logs["here"] is None:
        print("\n  'yours' fills in after a training run: python demo32.py")


def optional_teacher(teacher, math500, tokenizer):
    try:
        return teacher_log(teacher, math500, tokenizer)
    except Exception as error:
        print(f"  (the teacher's MATH-500 replies aren't available: {type(error).__name__}: {short(error, 80)})")
        return None


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lesson 32: distillation, then MATH-500")
    parser.add_argument("--steps", type=int, default=400, help="training steps, one teacher reply each (default 400)")
    parser.add_argument("--lr", type=float, default=1e-5, help="AdamW's learning rate (default 1e-5, the book's runs)")
    parser.add_argument("--max-len", type=int, default=2048, help="the longest example kept, in tokens (default 2048)")
    parser.add_argument("--teacher", choices=sorted(TEACHERS), default="deepseek",
                        help="whose replies: deepseek (DeepSeek-R1, the chapter's) or qwen3 (Qwen3 235B A22B)")
    parser.add_argument("--no-think", action="store_true", help="the book's exercise 8.2: no <think> tags")
    parser.add_argument("--problems", type=int, default=10, help="MATH-500 problems to score (default 10)")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="a reply's longest, when scoring (default "
                                                                         "4096, the book's)")
    parser.add_argument("--seed", type=int, default=123, help="the order of the teacher's replies (default 123)")
    parser.add_argument("--fresh", action="store_true", help="start over instead of carrying on a saved run")
    parser.add_argument("--score", action="store_true", help="score the model a run saved, without training")
    parser.add_argument("--book", action="store_true", help="score the book's distilled model instead of training")
    parser.add_argument("--cpu", action="store_true", help="use the CPU instead of the GPU")
    parser.add_argument("--restarts-left", type=int, default=RESTARTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else pick_device()
    math500 = load_math500_test()
    n = max(1, min(args.problems, len(math500)))
    math500 = math500[:n]
    settings = {"steps": args.steps, "lr": args.lr, "max_len": args.max_len, "teacher": args.teacher,
                "no_think": args.no_think, "seed": args.seed, "max_new_tokens": args.max_new_tokens}
    think = not args.no_think
    if args.book:
        book_model(device, math500, settings, args.teacher)
        return
    if args.score:
        score_saved(device, math500, settings, args.teacher)
        return
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1")

    restarted = args.restarts_left < RESTARTS
    if not restarted and keep_awake():
        print("Your Mac stays awake until this finishes (caffeinate). Keep the lid open.")
    run_settings = {k: v for k, v in settings.items() if k != "max_new_tokens"}
    state = None if args.fresh else load_resume()
    if state is not None:
        if state["settings"] != run_settings:
            print("The saved run has other settings: it carries on with them, and --fresh starts over with yours.")
            run_settings = dict(state["settings"])
            settings.update(run_settings)
            think = not settings["no_think"]
        print(f"Carrying on the run saved at step {state['step']} of {settings['steps']} (--fresh starts over).")
    elif RESUME.exists():
        RESUME.unlink()                                   # --fresh: the old run goes
    fresh_start = state is None and not restarted
    tokenizer = load_tokenizer("reasoning" if think else "base")

    data, teacher_right = (the_teachers_replies(settings["teacher"]) if fresh_start else
                           (load_distill_data(TEACHERS[settings["teacher"]]["train"]), None))
    if fresh_start:
        train, val, train_info = training_examples(data, tokenizer, settings["max_len"], think, settings["teacher"])
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            train, val, train_info = training_examples(data, tokenizer, settings["max_len"], think,
                                                       settings["teacher"])
    train_info["train"] = len(train)
    del data
    gc.collect()
    print(f"\nLoading Qwen3 0.6B Base (from Lesson 27) on {device}...")
    model, _ = load_model("base", device)
    loss_info = None
    if fresh_start:
        loss_info = the_loss(model, tokenizer, train, val, device, train_info["book"], think, settings["teacher"])
        short_run(model, train, val, device, train_info["book"])
        del model
        free(device)
        try:
            book_runs()
        except Exception as error:
            print(f"\n  Couldn't show the book's logs ({type(error).__name__}: {short(error, 100)}); going on.")
        model, _ = load_model("base", device)         # back to the base model: training starts from it
    book_log = None
    path = HERE / "book-logs" / Path(TEACHERS[settings["teacher"]]["log"]).name
    if path.exists():
        with contextlib.suppress(Exception):
            book_log = read_distill_log(path)

    if base_log(n) is None:
        section(f"6. MATH-500 before training: the first {n} problems, greedy, the book's prompt (as in Lesson 27)")
        evaluate_math500_stream(model, load_tokenizer("base"), device, math500, out_path=HERE / "math500-base.jsonl",
                                label="base")
    else:
        section(f"6. MATH-500 before training: the first {n} problems (your Lessons 27 and 31 logs)")
        b, th = base_log(n), read_log(LESSON27 / "math500-reasoning-question.jsonl", n)
        print(f"  base: {score(b)[0]}/{n} at {score(b)[1]:.0f} tokens a reply"
              + (f"; Qwen's thinking model (Lesson 27): {score(th)[0]}/{n} at {score(th)[1]:,.0f}" if th else ""))

    steps = settings["steps"]
    section(f"7. Distillation on your Mac: {steps:,} of {TEACHERS[settings['teacher']]['name']}'s replies, one at a "
            "time (section 8.7)")
    para(f"Your distill_step on the first {steps:,} examples of the book's first epoch, in train_distillation's order "
         f"(random.Random({settings['seed']})), lr {lr_text(settings['lr'])} and gradient clipping at 1.0"
         + (", as in the book's runs" if settings["lr"] == 1e-5 else " (the book's runs: 1e-5)")
         + f". The validation loss on the {len(val)} validation replies before the first step and every {VAL_EVERY}; "
         f"the book's at the same step next to it (its run kept another 25 aside, so they're near, not the same). "
         f"Each line: the training loss averaged over 10 steps (one reply each, so it jumps), the time, the "
         f"tokens a second and the most the GPU held at the end of a step. Saved every {SAVE_EVERY} steps; Ctrl+C "
         "stops it, the model is scored as it is, and the same command carries on.")
    print()
    if state is None:
        CSV_LOG.unlink(missing_ok=True)                   # a new run: a new log
    else:
        trim_csv(CSV_LOG, state["step"])
    progress = Progress(device, steps, book_log, state)
    started = time.time()
    how, done, saved = distill(model, train, val, device, run_settings, progress, state)
    if how == "out of memory":
        start_again(args, run_settings, progress, saved)  # doesn't come back: the GPU isn't touched again
    del state
    model.zero_grad(set_to_none=True)
    free(device)
    print(f"\n  {done:,} steps, {(time.time() - started) / 60:.1f} min in this run.")
    mine = progress.memory[progress.memory_from:]          # this process's: an earlier one's came before the fix
    if device.type == "mps" and mine:
        held = [m[1] for m in mine]
        print(f"  Between steps the GPU held {min(held):.1f} to {max(held):.1f} GB (your weights, gradients and "
              f"AdamW's averages: {weights_and_more(model):.1f} GB); at most {max(m[0] for m in mine):.1f} GB at the "
              "end of a step (your Mac has 16 GB).")
    if how == "done":
        path = save_checkpoint(model, HERE, done)
        if RESUME.exists():
            RESUME.unlink()                               # finished: the 3.6 GB save isn't needed any more
        print(f"  The distilled model: {path} ({path.stat().st_size / 1e9:.1f} GB); the losses: {CSV_LOG}")
    elif saved:
        print(f"  Stopped after step {done}. The run is saved at step {saved}: the same command carries on from step "
              f"{saved + 1} (--fresh starts over).")
    else:
        print(f"  Stopped after step {done}, before the first save: the same command starts over.")

    model.eval()
    info = optional_teacher(settings["teacher"], math500, load_tokenizer("reasoning"))
    logs = score_trained(model, tokenizer, device, math500, settings, "distilled", "math500-distill.jsonl", info)
    scores(n, logs, settings, done, info)
    what_it_shows(n, logs, settings, train_info, loss_info, progress, teacher_right, done, book_log)
    print("\n" + textwrap.fill("Every reply is in lesson32/math500-*.jsonl, the losses in distill32-metrics.csv. To "
                               "score the book's own distilled model on the same problems:", width=100))
    print("  python demo32.py --book   (1.5 GB)")


if __name__ == "__main__":
    main()
