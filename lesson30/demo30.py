r"""Lesson 30 demo: train Qwen3 0.6B Base with GRPO on your Mac, then score it on MATH-500.

Run it once check30.py says 8/8:
    python demo30.py                  50 steps, 4 rollouts each (about 35 minutes)
    python demo30.py --steps 20       a shorter run
    python demo30.py --rollouts 8     the book's 47.4% setting (about twice as long)
    python demo30.py --score          no training: score the model a run saved
    python demo30.py --book           no training: the book's model after 50 steps with
                                                                   8 rollouts (downloads 1.5 GB), the same problems
The run is saved every 5 steps. If the GPU runs out of memory, the demo starts again by itself from the last
save; after Ctrl+C, the same command carries on from where it stopped (--fresh starts over). Your Mac stays awake
until it's done (macOS's caffeinate): keep the lid open. Downloads MATH's training problems (11 MB) once.
"""
import argparse
import contextlib
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # an op the Mac's GPU lacks runs on the CPU instead
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from lesson30 import (append_csv_metrics, avg_logprob_answer, backward_one_at_a_time,  # noqa: E402
                      compute_advantages, compute_grpo_loss, evaluate_math500_stream, extract_final_candidate,
                      generate_text_stream_concat_flex, grade_answer, grpo_loss, grpo_step, load_math500_test,
                      load_math_train, load_model_and_tokenizer, pick_device, render_prompt, reward_rlvr,
                      sample_response, save_checkpoint, sequence_logprob)

HERE = Path(__file__).resolve().parent
LESSON27 = HERE.parent / "lesson27"
RESUME = HERE / "grpo-resume.pt"          # the run so far: weights, AdamW's averages, the random state, the log
SAVE_EVERY = 5                            # steps between saves
RESTARTS = 2                              # fresh starts after running out of memory, before giving up
PROBLEM = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"     # the chapter's problem: x = 83
ROLLOUTS = [r"\boxed{83}", r"The correct answer is \boxed{83}", r"The final answer is 83", r"We get \boxed{38}"]
BOOK_LOGPS = [-7.9243, -20.1546, -16.6130, -23.3677]                           # the book's chapter 6 (its CPU)
# The book's first 5 steps (its notebook: seed 0, 4 rollouts, up to 512 tokens, its Mac's GPU): loss, reward, tokens
BOOK_STEPS = {1: (0.0, 0.0, 88.0), 2: (0.0, 0.0, 7.5), 3: (0.0, 0.0, 6.5), 4: (0.0909, 0.25, 6.5),
              5: (1.1001, 0.5, 300.5)}
BOOK_REPO = "rasbt/qwen3-from-scratch-grpo-checkpoints"
BOOK_FILE = "grpo_original_no_kl/qwen3-0.6B-rlvr-grpo-step00050.pth"


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def bullet(text):
    print(textwrap.fill(text, width=100, initial_indent="  - ", subsequent_indent="    "))


def short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def ends(text, head=55, tail=45):
    """A reply on one line: its start and its end."""
    text = " ".join(str(text).split())
    return text if len(text) <= head + tail + 3 else f"{text[:head]} … {text[-tail:]}"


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


def load_base(device):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_model_and_tokenizer("base", device)


def show_reply(text, indent="     "):
    lines = text.strip("\n").splitlines() or [""]
    for line in lines:
        print(indent + line)


# ---------------------------------------------------------------------------
# Sections 1 to 3: the parts of GRPO, on the chapter's problem
# ---------------------------------------------------------------------------

def parts_of_grpo(model, tokenizer, device, math_train):
    prompt = render_prompt(PROBLEM)
    section("1. A rollout: one sampled reply (the book's section 6.5)")
    print(f"  {PROBLEM}   (the right answer: 83)\n  Temperature 0.9, top-p 0.9, up to 512 tokens, as in the book.\n")
    replies = {}
    for seed, book in ((0, r"\boxed{58}, reward 0"), (5, r"steps, then \boxed{83}, reward 1")):
        torch.manual_seed(seed)
        token_ids, prompt_len, text = sample_response(model, tokenizer, prompt, device, max_new_tokens=512,
                                                      temperature=0.9, top_p=0.9)
        replies[seed] = (token_ids, prompt_len, text)
        print(f"  seed {seed}: {token_ids.numel() - prompt_len} tokens, reward {reward_rlvr(text, '83')}"
              f"      the book: {book}")
        show_reply(text)
        print()
    print("  A reply ends with <|endoftext|>: it's part of the rollout, so training also teaches when to stop.")

    section("2. Rewards, advantages, log-probabilities and the loss (sections 6.6 to 6.9)")
    print("  The chapter's four rollouts to the same problem (the book's numbers are from its CPU):\n")
    rewards = [reward_rlvr(text, "83") for text in ROLLOUTS]
    advantages = compute_advantages(torch.tensor(rewards, device=device))
    prompt_len = replies[0][1]
    pairs = [(torch.tensor(tokenizer.encode(prompt + " " + text), device=device), prompt_len) for text in ROLLOUTS]
    with torch.no_grad():
        logps = [sequence_logprob(model, token_ids, n).item() for token_ids, n in pairs]
    print(f"  {'rollout':<36}{'reward':<9}{'advantage':<12}{'log-probability':<18}the book")
    for text, reward, adv, logp, book in zip(ROLLOUTS, rewards, advantages.tolist(), logps, BOOK_LOGPS):
        print(f"  {text:<36}{reward:<9}{adv:<+12.4f}{logp:<18.4f}{book:.4f}")
    loss = grpo_loss(advantages, torch.tensor(logps, device=device)).item()
    print(f"\n  the GRPO loss, -mean(advantage x log-probability): {loss:.4f}      the book: -2.5764")
    print("  The shorter the rollout, the higher its log-probability: a sum over tokens prefers short replies,")
    print("  and the wrong one (38) is the least likely of all.")
    token_ids, n, text = replies[5]
    avg = avg_logprob_answer(model, tokenizer, prompt, text, device)
    count = len(tokenizer.encode(text, chat_wrapped=False))
    with torch.no_grad():
        total = sequence_logprob(model, token_ids, n).item()
    print(f"\n  Seed 5's reply: the average log-probability (Lesson 29) {avg:.4f} x {count} tokens = "
          f"{avg * count:.3f};\n  the sum (sequence_logprob): {total:.3f}      the book: -0.0613 x 265 = -16.239; "
          "-16.2998")

    section("3. One GRPO step (section 6.10)")
    example = math_train[4]
    print(f"  a) The book's example: training problem 5 (the answer: {example['answer']}), 2 rollouts of up to "
          "256 tokens, seed 123")
    print(f"     {short(example['problem'], 95)}\n")
    torch.manual_seed(123)
    stats = compute_grpo_loss(model, tokenizer, example, device, num_rollouts=2, max_new_tokens=256,
                              temperature=0.8, top_p=0.9)
    for i, sample in enumerate(stats["samples"], start=1):
        print(f"     rollout {i}: {sample['gen_len']} tokens, reward {sample['reward']}: {ends(sample['text'])}")
    print(f"     advantages {[round(a, 4) for a in stats['advantages']]}, loss {stats['loss']:.4f}")
    print("     the book: ' 14' (4 tokens), and 256 tokens that stop before an answer: rewards 0 and 0")
    if len(set(stats["rewards"])) == 1:
        print("     Every rollout got the same reward, so every advantage is 0: nothing to learn from this problem.")
    del stats
    print("\n  b) One update on section 2's four rollouts (AdamW at lr 1e-5, as in training):\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    optimizer.zero_grad()
    backward_one_at_a_time(model, pairs, advantages)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        after = [sequence_logprob(model, token_ids, n).item() for token_ids, n in pairs]
    print(f"  {'rollout':<36}{'advantage':<12}{'before':<12}{'after':<12}change")
    for text, adv, b, a in zip(ROLLOUTS, advantages.tolist(), logps, after):
        print(f"  {text:<36}{adv:<+12.4f}{b:<12.4f}{a:<12.4f}{a - b:+.4f}")
    moves = [a - b for a, b in zip(after, logps)]
    wrong_way = [text for text, move, adv in zip(ROLLOUTS, moves, advantages.tolist()) if (move > 0) != (adv > 0)]
    if not wrong_way:
        print("  One step made the right rollouts likelier and the wrong ones less likely: that's GRPO.")
    else:
        print(f"  {4 - len(wrong_way)} of the 4 moved the way their advantages ask; "
              + ", ".join(f'"{t}"' for t in wrong_way) + " didn't.")
        print("  The rollouts share tokens (\"answer is\", the box), so a push on one moves the others too. Over")
        print("  many problems, what the right replies have in common is what keeps being pushed up.")
    print("  AdamW's first step is about the same size for every weight, whatever its gradient (the learning")
    print("  rate times the gradient's sign). Over 596 million weights that adds up: here a log-probability")
    print(f"  moved by up to {max(map(abs, moves)):.1f}.")
    del optimizer
    return replies


# ---------------------------------------------------------------------------
# Section 5: training, with what a 16 GB Mac needs
# ---------------------------------------------------------------------------

def use_gradient_checkpointing(model):
    """Lesson 20's memory saver, for training only: each block's in-between results are worked out again in
    the backward pass instead of kept. A 600-token rollout's forward pass then keeps 0.6 GB, not 2.3 GB.
    The same gradients; sampling and scoring (no gradients, or the KV cache) run as before."""
    for block in model.trf_blocks:
        plain = block.forward

        def forward(x, mask, cos, sin, start_pos=0, cache=None, plain=plain):
            if cache is None and torch.is_grad_enabled():
                return checkpoint(plain, x, mask, cos, sin, start_pos, None, use_reentrant=False,
                                  preserve_rng_state=False)
            return plain(x, mask, cos, sin, start_pos=start_pos, cache=cache)
        block.forward = forward


def use_length_buckets(model, size=64):
    """The Mac's GPU builds and keeps a compiled program for each new tensor shape, and rollouts come in every
    length. So a training pass pads the tokens to a multiple of 64 and drops the extra positions' logits: a
    handful of shapes instead of hundreds. Causal attention keeps the padding out of the real positions."""
    plain = model.forward

    def forward(in_idx, cache=None):
        if cache is None and torch.is_grad_enabled():
            n = in_idx.shape[1]
            extra = -n % size
            if extra:
                in_idx = torch.nn.functional.pad(in_idx, (0, extra))
            return plain(in_idx)[:, :n]
        return plain(in_idx, cache=cache)
    model.forward = forward


class Progress:
    """One line per step, a few replies every 10 steps, and what the GPU held."""

    def __init__(self, device, compare_with_book, state=None):
        self.device, self.compare = device, compare_with_book
        self.rows = [tuple(r) for r in state["rows"]] if state else []       # step, loss, reward, tokens, s, update
        self.boxed = list(state["boxed"]) if state else []
        self.memory = [tuple(m) for m in state["memory"]] if state else []   # during a step, between steps

    def __call__(self, step, steps, stats, seconds):
        reward = sum(stats["rewards"]) / len(stats["rewards"])
        length = sum(s["gen_len"] for s in stats["samples"]) / len(stats["samples"])
        self.rows.append((step, stats["loss"], reward, length, seconds, stats["updated"]))
        self.boxed.append(sum(bool(extract_final_candidate(s["text"], fallback=None)) for s in stats["samples"])
                          / len(stats["samples"]))
        busy = gpu_gb(self.device)                       # the step's cache still full: about its most
        if self.device.type == "mps":
            torch.mps.empty_cache()
        self.memory.append((busy, gpu_gb(self.device)))
        eta = sum(r[4] for r in self.rows) / len(self.rows) * (steps - step) / 60
        book = ""
        if self.compare and step in BOOK_STEPS:
            b = BOOK_STEPS[step]
            book = f"   the book: {b[0]:.4f}, {b[1]:.3f}, {b[2]:.1f}"
        mark = "update" if stats["updated"] else "  -   "
        gpu = f"  GPU {busy:4.1f} GB" if self.device.type == "mps" else ""
        print(f"  [Step {step:>{len(str(steps))}}/{steps}] loss={stats['loss']:8.4f} reward_avg={reward:.3f} "
              f"avg_resp_len={length:5.1f}  {mark} {seconds:4.0f} s{gpu}  ETA {eta:4.1f} min{book}", flush=True)
        if step % 10 == 0:
            for i, sample in enumerate(stats["samples"][:3], start=1):
                print(f"        {i}) reward={sample['reward']:.0f} len={sample['gen_len']:<4} {ends(sample['text'])}")


def save_resume(model, optimizer, done, rng, settings, progress):
    """Everything the run needs to carry on after step `done`, written to a new file that then replaces the
    old one: a crash while saving leaves the last save as it was."""
    tmp = RESUME.with_suffix(".tmp")
    torch.save({"step": done, "settings": settings, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": rng, "rows": progress.rows, "boxed": progress.boxed,
                "memory": progress.memory}, tmp)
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
        keep = lines[:1] + [line for line in lines[1:] if line and int(line.split(",")[0]) <= done]
        path.write_text("\n".join(keep) + "\n", encoding="utf-8")


def train(model, tokenizer, math_train, device, settings, progress, state=None):
    """Your grpo_step, one training problem per step, as in your train_rlvr_grpo (the book's loop), plus what
    a 16 GB Mac needs: the two memory savers above, the gradients freed between steps, and a save every 5
    steps. Returns how it ended ("done", "stopped" or "out of memory"), the steps done and the last save."""
    use_gradient_checkpointing(model)
    use_length_buckets(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    moved = [False]                     # True from AdamW's update until the step is written down
    optimizer.register_step_pre_hook(lambda *_: moved.__setitem__(0, True))
    done = saved = 0
    if state is not None:
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        torch.set_rng_state(state["rng"].clone())
        done = saved = state["step"]
    else:
        torch.manual_seed(settings["seed"])
    rng = torch.get_rng_state()
    model.train()
    csv_log, steps = HERE / "grpo-metrics.csv", settings["steps"]
    try:
        for step in range(done, steps):
            moved[0] = False
            start = time.time()
            stats = grpo_step(model, optimizer, tokenizer, math_train[step % len(math_train)], device,
                              settings["rollouts"], settings["max_new_tokens"], 0.8, 0.9)
            seconds = time.time() - start
            model.zero_grad(set_to_none=True)             # 1.2 GB the next rollouts don't need
            rng, done, moved[0] = torch.get_rng_state(), step + 1, False
            reward_avg = sum(stats["rewards"]) / len(stats["rewards"])
            avg_len = sum(s["gen_len"] for s in stats["samples"]) / len(stats["samples"])
            append_csv_metrics(csv_log, done, steps, stats["loss"], reward_avg, avg_len, seconds)
            progress(done, steps, stats, seconds)
            if done % SAVE_EVERY == 0 and done < steps:
                save_resume(model, optimizer, done, rng, settings, progress)
                saved = done
                print(f"  (the run is saved at step {done})")
        return "done", done, saved
    except KeyboardInterrupt:
        if moved[0]:                                      # the weights are past step `done`: the last save stands
            print("\n  Stopped while AdamW was changing the weights, so the last save stands.")
        else:
            save_resume(model, optimizer, done, rng, settings, progress)
            saved = done
            print(f"\n  The run is saved at step {done}.")
        return "stopped", done, saved
    except RuntimeError as error:
        if not is_out_of_memory(error):
            raise
        # The GPU reports a failed command late, maybe from an update it never finished: don't save these
        # weights, go back to the last save instead.
        print(f"\n  Your Mac's GPU ran out of memory in step {done + 1}:")
        print(f"  {str(error).strip().splitlines()[0][:150]}")
        return "out of memory", done, saved


def describe(settings):
    return (f"{settings['steps']} steps, {settings['rollouts']} rollouts, up to {settings['max_new_tokens']} tokens, "
            f"seed {settings['seed']}")


def start_again(args, settings, progress, saved):
    """After running out of memory: the same command in a fresh process (all the GPU's memory back), which
    carries on from the last save. At most RESTARTS times, then it stops and says what to do."""
    memory = progress.memory
    if memory and memory[-1][0] > 0:
        print(f"  The GPU held {memory[0][1]:.1f} GB between steps at first and {memory[-1][1]:.1f} GB at the last;"
              f" at most {max(m[0] for m in memory):.1f} GB during a step.")
    if args.restarts_left > 0:
        where = f"from the save at step {saved}" if saved else "from the start (no save yet)"
        print(f"\n  Starting again in a fresh process {where}, with all of the GPU's memory back "
              f"({args.restarts_left} more restart{'s' if args.restarts_left > 1 else ''} allowed)...\n", flush=True)
        argv = [sys.executable, str(Path(__file__).resolve()), f"--restarts-left={args.restarts_left - 1}",
                f"--steps={settings['steps']}", f"--rollouts={settings['rollouts']}",
                f"--max-new-tokens={settings['max_new_tokens']}", f"--seed={settings['seed']}",
                f"--problems={args.problems}"] + (["--cpu"] if args.cpu else [])
        os.execv(sys.executable, argv)
    print("\n  It ran out of memory again. Quit the apps you don't need (web browsers most of all: Activity")
    print("  Monitor > Memory shows what uses the most), then run the same command: it carries on from the")
    print("  last save. If it keeps happening, add --max-new-tokens 256 --fresh (shorter rollouts, from the start).")
    raise SystemExit(1)


def blocks(rows, boxed, size=10):
    print(f"\n  {'steps':<12}{'reward':<9}{'with a box':<13}{'tokens/reply':<15}{'updates':<10}minutes")
    for lo in range(0, len(rows), size):
        chunk, box = rows[lo:lo + size], boxed[lo:lo + size]
        k = len(chunk)
        print(f"  {f'{chunk[0][0]} to {chunk[-1][0]}':<12}{sum(r[2] for r in chunk) / k:<9.2f}"
              f"{f'{sum(box) / k:.0%}':<13}{sum(r[3] for r in chunk) / k:<15.0f}"
              f"{f'{sum(r[5] for r in chunk)} of {k}':<10}{sum(r[4] for r in chunk) / 60:.1f}")


# ---------------------------------------------------------------------------
# Sections 6 to 9: the trained model, and the tables
# ---------------------------------------------------------------------------

def problem_table(math500, columns):
    """columns: (title, log or None)"""
    print(f"  {'#':<4}{'right answer':<20}" + "".join(f"{title:<24}" for title, _ in columns))
    for i, row in enumerate(math500):
        cells = []
        for _, log in columns:
            if log is None:
                cells.append("—")
            else:
                rec = log[i]
                cells.append(f"{'✅' if rec['correct'] else '❌'} {short(rec['extracted'], 19)}")
        print(f"  {i + 1:<4}{short(row['answer'], 18):<20}" + "".join(f"{c:<24}" for c in cells))


def score(log):
    right = sum(r["correct"] for r in log)
    tokens = sum(r["num_tokens"] for r in log) / len(log)
    return right, tokens


def score_table(n, rows):
    """rows: (label, log or None, the book's)"""
    print(f"  {'model':<42}{'right':<9}{'tokens/reply':<15}the book (all 500)")
    for label, log, book in rows:
        if log is None:
            print(f"  {label:<42}{'—':<9}{'':<15}{book}")
        else:
            right, tokens = score(log)
            print(f"  {label:<42}{f'{right}/{n}':<9}{tokens:<15,.0f}{book}")


def score_trained(model, tokenizer, device, math500, column, label):
    """Sections 6 to 9: column titles the trained model in the problem table, label in the scores.
    Returns the base, trained and thinking logs."""
    n = len(math500)
    section("6. The chapter's problem again, greedy (before training, Lesson 28 got \\boxed{20})")
    reply = generate_text_stream_concat_flex(model, tokenizer, render_prompt(PROBLEM), device, max_new_tokens=2048,
                                             verbose=True)
    answer = extract_final_candidate(reply)
    print(f"  -> {answer!r}   {'✅ right' if grade_answer(answer, '83') else '❌ wrong'}")

    section(f"7. MATH-500 after training: the same {n} problems, the same way")
    grpo_log = HERE / "math500-grpo.jsonl"
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=grpo_log, label="after GRPO")

    base = read_log(HERE / "math500-base.jsonl", n) or read_log(LESSON27 / "math500-base-question.jsonl", n)
    trained = read_log(grpo_log, n)
    thinking = read_log(LESSON27 / "math500-reasoning-question.jsonl", n)
    section("8. Problem by problem")
    problem_table(math500, [("base", base), (column, trained), ("thinking (Lesson 27)", thinking)])

    section(f"9. Your scores next to the book's (the first {n} problems; the book: all 500)")
    score_table(n, [("base (Lesson 27)", base, "15.2%, 79 tokens"),
                    (label, trained, "47.4% (50 steps, 8 rollouts), 586 tokens"),
                    ("thinking (Lesson 27)", thinking, "48.2%, 1,370 tokens")])
    return base, trained, thinking


def what_it_shows(n, rows, boxed, base, trained, thinking):
    print("\nWhat it shows")
    if rows:
        done = len(rows)
        first, last = rows[:10], rows[-10:]
        r0, r1 = sum(r[2] for r in first) / len(first), sum(r[2] for r in last) / len(last)
        b0, b1 = sum(boxed[:10]) / len(first), sum(boxed[-10:]) / len(last)
        t0, t1 = sum(r[3] for r in first) / len(first), sum(r[3] for r in last) / len(last)
        if done >= 20:
            trend = "rose" if r1 > r0 else "didn't rise"
            bullet(f"Training: the reward {trend}, from {r0:.2f} in the first 10 steps to {r1:.2f} in the last 10. "
                   f"Replies with a box went from {b0:.0%} to {b1:.0%}, and from {t0:.0f} to {t1:.0f} tokens. The "
                   "model was never shown a solution, only whether its own answers were right.")
        else:
            bullet(f"Training: {done} steps, the reward {r0:.2f} on average. Too few steps to see a trend: the book "
                   "trains for 50.")
    if base is None or trained is None:
        return
    (rb, tb), (rt, tt) = score(base), score(trained)
    change = ("got better" if rt > rb else "stayed the same" if rt == rb else "got worse")
    bullet(f"MATH-500: {rb}/{n} before, {rt}/{n} after: it {change}, with the same prompt and greedy decoding as in "
           f"Lesson 27, at {tt:.0f} tokens per reply (before: {tb:.0f}). The book, on all 500: 15.2% to 47.4% after "
           f"50 steps with 8 rollouts, close to the thinking model's 48.2%. {n} problems is a small sample: a "
           "problem or two either way is noise.")
    steps_log = read_log(HERE.parent / "lesson28" / "math500-steps.jsonl", n)
    if steps_log is not None:
        rs, ts = score(steps_log)
        bullet(f"Lesson 28 asked for the steps in the prompt (\"Explain step by step.\"): {rs}/{n}, {ts:.0f} "
               f"tokens per reply. The trained model wasn't asked: {rt}/{n}, {tt:.0f} tokens. Compute spent once, in "
               "training, instead of every time the model answers.")
    if thinking is not None:
        rk, _ = score(thinking)
        bullet(f"The thinking model (Lesson 27) got {rk}/{n}. Qwen trained it far longer, partly by distillation "
               "from its bigger models; the book does that in chapter 8.")
    bullet("Longer isn't always better: the book's run fell to 44.0% after 100 steps, and its 200-step log "
           "(with 2,048-token rollouts) collapses after about step 220. Chapter 7 makes GRPO stable.")


# ---------------------------------------------------------------------------
# --score and --book: a saved model, without training
# ---------------------------------------------------------------------------

def score_saved(device, math500):
    saved = sorted(HERE.glob("qwen3-0.6B-rlvr-grpo-step*.pth"), key=lambda path: path.stat().st_mtime)
    source = saved[-1] if saved else (RESUME if RESUME.exists() else None)
    if source is None:
        raise SystemExit("No saved model in lesson30 yet: run demo30.py without --score first.")
    print(f"Loading Qwen3 0.6B Base, then the weights in {source.name}...")
    model, tokenizer = load_base(device)
    weights = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if source == RESUME:
        steps, unfinished = weights["step"], " (unfinished)"
        print(f"  (the run saved at step {steps}; it isn't finished)")
        weights = weights["model"]
    else:
        digits, unfinished = source.stem.split("step")[-1][:5], ""
        steps = int(digits) if digits.isdigit() else "?"
    model.load_state_dict(weights)
    del weights
    model.eval()
    base, trained, thinking = score_trained(model, tokenizer, device, math500, f"after {steps} steps",
                                            f"after GRPO: {steps} steps{unfinished}")
    what_it_shows(len(math500), [], [], base, trained, thinking)


def book_model(device, math500):
    from huggingface_hub import hf_hub_download
    n = len(math500)
    section("1. The book's model: Qwen3 0.6B Base after 50 GRPO steps with 8 rollouts (section 6.12)")
    print(f"  {BOOK_REPO}, {BOOK_FILE} (1.5 GB, downloaded once)")
    path = hf_hub_download(BOOK_REPO, BOOK_FILE)
    model, tokenizer = load_base(device)
    # Your model shares one matrix between the input embedding and the output head, as Qwen3 0.6B does.
    # The book's model has two copies, and its training changed them separately: give the head its own.
    model.out_head.weight = torch.nn.Parameter(model.tok_emb.weight.detach().clone())
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    print("  Loaded into your Lesson 25 Qwen3Model: the same names, so load_state_dict fits it as it is.")
    section(f"2. MATH-500 with it: the first {n} problems, greedy, the book's prompt")
    book_log = HERE / "math500-book-grpo.jsonl"
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=book_log, label="the book's GRPO model")
    logs = {"base": read_log(HERE / "math500-base.jsonl", n) or read_log(LESSON27 / "math500-base-question.jsonl", n),
            "yours": read_log(HERE / "math500-grpo.jsonl", n), "book": read_log(book_log, n),
            "thinking": read_log(LESSON27 / "math500-reasoning-question.jsonl", n)}
    section("3. Problem by problem")
    problem_table(math500, [("base", logs["base"]), ("yours", logs["yours"]), ("the book's", logs["book"]),
                            ("thinking (Lesson 27)", logs["thinking"])])
    section(f"4. The scores (the first {n} problems)")
    score_table(n, [("base", logs["base"], "15.2%, 79 tokens"),
                    ("yours (demo30.py)", logs["yours"], ""),
                    ("the book's: 50 steps, 8 rollouts", logs["book"], "47.4%, 586 tokens"),
                    ("thinking (Lesson 27)", logs["thinking"], "48.2%, 1,370 tokens")])
    if logs["yours"] is None:
        print("\n  'yours' fills in after a training run: python demo30.py")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lesson 30: GRPO training of Qwen3 0.6B Base, then MATH-500")
    parser.add_argument("--steps", type=int, default=50, help="training steps, one problem each (default 50)")
    parser.add_argument("--rollouts", type=int, default=4, help="rollouts per step (default 4)")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="a rollout's longest reply (default 512)")
    parser.add_argument("--problems", type=int, default=10, help="MATH-500 problems to score (default 10)")
    parser.add_argument("--seed", type=int, default=0, help="the training's seed (default 0, the book's)")
    parser.add_argument("--fresh", action="store_true", help="start over instead of carrying on a saved run")
    parser.add_argument("--score", action="store_true", help="score the model a run saved, without training")
    parser.add_argument("--book", action="store_true", help="score the book's trained model instead of training")
    parser.add_argument("--cpu", action="store_true", help="use the CPU instead of the GPU")
    parser.add_argument("--restarts-left", type=int, default=RESTARTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else pick_device()
    math500 = load_math500_test()
    n = max(1, min(args.problems, len(math500)))
    math500 = math500[:n]
    if args.book:
        book_model(device, math500)
        return
    if args.score:
        score_saved(device, math500)
        return
    if args.rollouts < 2:
        raise SystemExit("GRPO compares rollouts with each other: --rollouts must be at least 2")

    restarted = args.restarts_left < RESTARTS
    if not restarted and keep_awake():
        print("Your Mac stays awake until this finishes (caffeinate). Keep the lid open.")
    settings = {"steps": args.steps, "rollouts": args.rollouts, "max_new_tokens": args.max_new_tokens,
                "seed": args.seed}
    state = None if args.fresh else load_resume()
    if state is not None:
        if state["settings"] != settings:
            print(f"The saved run has other settings ({describe(state['settings'])}): it carries on with them, "
                  "and --fresh starts over with yours.")
            settings = dict(state["settings"])
        print(f"Carrying on the run saved at step {state['step']} of {settings['steps']} (--fresh starts over).")
    elif RESUME.exists():
        RESUME.unlink()                                   # --fresh: the old run goes
    print(f"Loading Qwen3 0.6B Base (from Lesson 27) on {device}, and MATH's training problems...")
    model, tokenizer = load_base(device)
    math_train = load_math_train()
    print(f"{len(math_train):,} training problems, none of them in MATH-500.")
    base_log = HERE / "math500-base.jsonl"
    if state is None and not restarted:
        parts_of_grpo(model, tokenizer, device, math_train)
        del model
        free(device)
        model, tokenizer = load_base(device)             # back to the base model: training starts from it
    if (state is None and not restarted) or read_log(base_log, n) is None:
        section(f"4. MATH-500 before training: the first {n} problems, greedy, the book's prompt (as in Lesson 27)")
        evaluate_math500_stream(model, tokenizer, device, math500, out_path=base_log, label="base")

    steps = settings["steps"]
    section(f"5. GRPO training: {steps} steps, {settings['rollouts']} rollouts each, up to "
            f"{settings['max_new_tokens']} tokens (section 6.11)")
    print(f"  Training problems 1 to {steps}, in order, one per step: your grpo_step, at temperature 0.8, top-p 0.9")
    print("  and AdamW's lr 1e-5, seed 0 (the book's notebook run). \"update\" marks the steps whose rollouts")
    print("  didn't all get the same reward; the others teach nothing and are skipped. For your Mac: Lesson 20's")
    print("  gradient checkpointing, rollouts padded to fixed lengths, and the gradients freed between steps;")
    print(f"  the run is saved every {SAVE_EVERY} steps. Ctrl+C stops the training: the model is scored as it is,")
    print("  and the same command carries on from there.\n")
    csv_log = HERE / "grpo-metrics.csv"
    if state is None and csv_log.exists():
        csv_log.unlink()                                  # a new run: a new log
    if state is not None:
        trim_csv(csv_log, state["step"])
    compare = (settings["rollouts"], settings["max_new_tokens"], settings["seed"]) == (4, 512, 0)
    progress = Progress(device, compare, state)
    started = time.time()
    how, done, saved = train(model, tokenizer, math_train, device, settings, progress, state)
    if how == "out of memory":
        start_again(args, settings, progress, saved)      # doesn't come back: the GPU isn't touched again
    del state
    model.zero_grad(set_to_none=True)
    free(device)
    rows = progress.rows
    if not rows:
        raise SystemExit("No training step finished, so there is nothing new to score.")
    print(f"\n  {done} steps, {(time.time() - started) / 60:.1f} min in this run; an update in "
          f"{sum(r[5] for r in rows)} of them.")
    if compare and rows[0][0] == 1:
        print("  Steps 1 to 4 sample from the base model in both runs, so they can match the book's. From step 5 on")
        print("  the weights differ: the book's notebook also runs AdamW on steps with equal rewards (its momentum")
        print("  keeps moving the weights), and its first update is smaller (AdamW counts those steps).")
    blocks(rows, progress.boxed)
    if device.type == "mps" and progress.memory:
        held = [m[1] for m in progress.memory]
        print(f"\n  The GPU held {held[0]:.1f} GB between steps at first and {held[-1]:.1f} GB at the end; at most "
              f"{max(m[0] for m in progress.memory):.1f} GB during a step (your Mac has 16 GB).")
    if how == "done":
        path = save_checkpoint(model, HERE, done)
        if RESUME.exists():
            RESUME.unlink()                               # finished: the 3.6 GB save isn't needed any more
        print(f"  The trained model: {path} ({path.stat().st_size / 1e9:.1f} GB); every step: {csv_log}")
    elif saved:
        print(f"  Stopped after step {done}. The run is saved at step {saved}: the same command carries on from step "
              f"{saved + 1} (--fresh starts over).")
    else:
        print(f"  Stopped after step {done}, before the first save: the same command starts over.")

    model.eval()
    base, trained, thinking = score_trained(model, tokenizer, device, math500, f"after {done} steps",
                                            f"after GRPO: {done} steps, {settings['rollouts']} rollouts")
    what_it_shows(n, rows, progress.boxed, base, trained, thinking)
    print("\nEvery reply is in lesson30/math500-*.jsonl, every step in grpo-metrics.csv. To score the book's own")
    print("model on the same problems:  python demo30.py --book   (downloads 1.5 GB)")


if __name__ == "__main__":
    main()
