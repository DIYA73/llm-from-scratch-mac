r"""Lesson 31 demo: what to watch in GRPO, clipped ratios, the KL term and the format reward, the book's 500-step runs,
the size of AdamW's first update, then 50 steps of GRPO with clipped ratios and a warmup (Lesson 22's) on your Mac,
scored on MATH-500.

Run it once check31.py says 9/9:
    python demo31.py                  50 steps, 2 inner epochs of 4 rollouts (about 30 min)
    python demo31.py --warmup 0       no warmup: the book's way (your first run)
    python demo31.py --steps 20       a shorter run
    python demo31.py --clip-eps 0.2   PPO's usual, tighter clipping
    python demo31.py --kl 0.001       add the book's KL term (another 1.2 GB on the GPU)
    python demo31.py --inner-epochs 1 Lesson 30's GRPO, with the new numbers
    python demo31.py --sequential     sample one reply at a time, as the book does (slower)
    python demo31.py --score          no training: score the model a run saved
    python demo31.py --book           no training: the book's model after 50 steps with
                                                                   clipped ratios (downloads 1.5 GB), the same problems
The run is saved every 5 steps. If the GPU runs out of memory, the demo starts again by itself from the last
save; after Ctrl+C, the same command carries on from where it stopped (--fresh starts over). Your Mac stays awake
until it's done (macOS's caffeinate): keep the lid open. Downloads the book's training logs (0.2 MB) once.
Your first run's log (no warmup) is kept as grpo31-run1-metrics.csv and math500-clipped-run1.jsonl, to compare.
"""
import argparse
import contextlib
import gc
import io
import json
import math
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

from lesson31 import (append_csv_metrics, backward_clipped_one_at_a_time, clipped_policy_loss,  # noqa: E402
                      combined_reward, compute_advantage_stats, download_from_github, entropy_of_uniform,
                      evaluate_math500_stream, extract_final_candidate, generate_text_stream_concat_flex, grade_answer,
                      grpo_clipped_step, kl_loss, load_math500_test, load_math_train, load_model_and_tokenizer,
                      pick_device, read_grpo_log, render_prompt, reward_format, reward_rlvr, save_checkpoint,
                      sequence_logprob, sequence_logprob_and_entropy, step_metrics)

HERE = Path(__file__).resolve().parent
LESSON27, LESSON30 = HERE.parent / "lesson27", HERE.parent / "lesson30"
RESUME = HERE / "grpo31-resume.pt"        # the run so far: weights, AdamW's averages, the random state, the log
SAVE_EVERY = 5                            # steps between saves
RESTARTS = 2                              # fresh starts after running out of memory, before giving up
PROBLEM = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"     # the chapter's problem: x = 83
ROLLOUTS = [r"\boxed{83}", r"The correct answer is \boxed{83}", r"The final answer is 83", r"We get \boxed{38}"]
TOY_LOGITS = [0.6667, -2.0000, 1.3333, -0.0000, -0.6667, 2.0000, -1.3333]     # the chapter's 7 logits
NEW_LOGPS = [-7.9243, -20.1546, -16.6130, -23.3677]       # the chapter's log-probabilities after an update
OLD_LOGPS = [-10.9243, -20.3546, -14.6130, -23.3677]      # and before it
BOOK_LOGS = {"ch06": "7_3_plus_tracking_metrics.csv", "clip": "7_4_plus_clip_ratio_metrics.csv",
             "kl": "7_5_plus_kl_metrics.csv", "format": "7_6_plus_format_reward_metrics.csv"}
REASONING_REPO = "Qwen/Qwen3-0.6B"
BOOK_REPO = "rasbt/qwen3-from-scratch-grpo-checkpoints"
BOOK_FILE = "7_4_plus_clip_ratio/checkpoints/qwen3-0.6B-rlvr-grpo-step00050.pth"
LR = 1e-5                                 # AdamW's learning rate, the book's
WARMUP = 10                               # updates of warmup, from LR / WARMUP up to LR (--warmup 0: none)
SHOW_UPDATES = 5                          # the first updates, shown one by one
COLLAPSE_TOKENS = 30                      # replies shorter than this on average after an update: collapsed
SETTINGS_FILE = HERE / "grpo31-settings.json"     # the settings of the run that wrote grpo31-metrics.csv
RUN1_CSV = HERE / "grpo31-run1-metrics.csv"       # your first run (this demo's first version: no warmup)
RUN1_LOG = HERE / "math500-clipped-run1.jsonl"    # and its MATH-500 replies


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def bullet(text):
    print(textwrap.fill(text, width=100, initial_indent="  - ", subsequent_indent="    "))


def para(text, indent="  "):
    print(textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent))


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


def token_entropies(model, token_ids, prompt_len):
    """The entropy at each reply position (your exercise 3, one number per token)."""
    with torch.no_grad():
        logprobs = torch.log_softmax(model(token_ids.unsqueeze(0)).squeeze(0).float(), dim=-1)[prompt_len - 1:-1]
        return (-(logprobs.exp() * logprobs).sum(-1)).tolist()


def token_text(tokenizer, token_id):
    """A token as it reads, in quotes, with a line break shown as \\n (its spaces don't break a line)."""
    return "'" + tokenizer.decode([token_id]).replace("\n", "\\n").replace(" ", "\u00a0") + "'"


def number(x):
    """A ratio in a few characters: 5.57, 0.205, 3.6e-06."""
    return f"{x:.3g}" if 1e-3 <= abs(x) < 1e4 else f"{x:.1e}"


def lr_text(lr):
    """A learning rate as the lessons write it: 1e-5, 9.1e-6."""
    mantissa, exponent = f"{lr:.1e}".split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def warmup_lr(update, warmup, peak=LR):
    """Lesson 22's warmup, counted in AdamW's updates (0, 1, 2, ...): a straight line from peak / warmup up towards
    peak, the same increment each update, then peak from update `warmup` on. warmup 0: peak from the start."""
    if update >= warmup:
        return peak
    initial = peak / warmup
    return initial + update * (peak - initial) / warmup


def changed_share(model, start):
    """The share of the model's weights that differ from `start` (one tensor per parameter)."""
    with torch.no_grad():
        changed = sum((p != s).sum().item() for p, s in zip(model.parameters(), start))
    return changed / sum(s.numel() for s in start)


def first_run():
    """Your first run's log (this demo's first version, no warmup), if it was kept: its rows, or None."""
    try:
        return read_grpo_log(RUN1_CSV) if RUN1_CSV.exists() else None
    except Exception:
        return None


def first_update_view(rows, tokens_key):
    """A run's first update: its step, the replies' length up to that step (all sampled before any update), and over
    the 10 steps after it (None if there are none). rows: this run's (tokens_key "tokens") or a CSV's
    ("avg_response_len")."""
    i = next((i for i, r in enumerate(rows or []) if r["updates"]), None)
    if i is None:
        return None
    before = sum(r[tokens_key] for r in rows[:i + 1]) / (i + 1)
    after = rows[i + 1:i + 11]
    return int(rows[i]["step"]), before, (sum(r[tokens_key] for r in after) / len(after) if after else None)


# ---------------------------------------------------------------------------
# Sections 1 and 2: what to watch, and the clipped ratio, on the chapter's examples
# ---------------------------------------------------------------------------

class FixedLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, idx, cache=None):
        return self.logits[:idx.shape[1]].unsqueeze(0)


def what_to_watch(model, tokenizer, device):
    section("1. What to watch: the advantages' spread and the entropy (sections 7.2 and 7.3)")
    print("  a) The advantages' mean and spread, your compute_advantage_stats:\n")
    print(f"  {'rewards':<22}{'advantages':<38}{'mean':<10}{'spread':<10}the book")
    for rewards, book in (([1.0, 1.0, 0.0, 0.0], "0.0000, 0.9998"), ([0.0] * 4, "0.0000, 0.0000"),
                          ([1.0] * 4, "0.0000, 0.0000"), ([1.0, 0.0, 0.0, 0.0], "")):
        adv, mean, spread = compute_advantage_stats(rewards)
        shown = "[" + ", ".join(f"{a:+.3f}" for a in adv.tolist()) + "]"
        print(f"  {str(rewards):<22}{shown:<38}{mean:<10.4f}{spread:<10.4f}{book}")
    print("  The mean is 0 every time: a check on the code. The spread is the signal: 0 when the rewards are all")
    print("  the same, whether all right or all wrong. Read it with the reward: 1.0 and 0 means every answer was")
    print("  right.")

    print("\n  b) The entropy of the chapter's 7 logits (section 7.3.2), your sequence_logprob_and_entropy:")
    logits = torch.zeros(3, 7)
    logits[1] = torch.tensor(TOY_LOGITS)
    logp, entropy = sequence_logprob_and_entropy(FixedLogits(logits), torch.tensor([0, 0, 5]), 2)
    probs = torch.softmax(torch.tensor(TOY_LOGITS), dim=-1)
    print(f"     probabilities {[round(p, 4) for p in probs.tolist()]}")
    print(f"     entropy {entropy.item():.4f}   the book: 1.3700   (the most there is, every token alike: "
          f"log 7 = {entropy_of_uniform(7):.4f};")
    print(f"     for Qwen's 151,936 tokens, log 151,936 = {entropy_of_uniform(151936):.2f})")

    print("\n  c) Qwen3 0.6B Base on the chapter's rollouts, token by token: the entropy of its guess for each")
    print("     position, before it saw the token there\n")
    prompt = render_prompt(PROBLEM)
    prompt_len = len(tokenizer.encode(prompt))
    seen = []
    for text in ROLLOUTS:
        token_ids = torch.tensor(tokenizer.encode(prompt + " " + text), device=device)
        with torch.no_grad():
            _, mean_entropy = sequence_logprob_and_entropy(model, token_ids, prompt_len)
        reply = token_ids[prompt_len:].tolist()
        per_token = token_entropies(model, token_ids, prompt_len)
        pieces = [f"{token_text(tokenizer, t)}\u00a0{h:.2f}" for t, h in zip(reply, per_token)]
        print(f"     {text}: average {mean_entropy.item():.2f} (your sequence_logprob_and_entropy)")
        print(textwrap.fill("  ".join(pieces), width=100, initial_indent="        ", subsequent_indent="        "))
        seen += [(h, token_text(tokenizer, t), text) for t, h in zip(reply, per_token)]
    (low, _, _), (high, token, text) = min(seen), max(seen)
    para(f"Each number is how spread out the model's guess for that position was: high where many continuations "
         f"would do, near 0 where only one would. Here from {low:.2f} to {high:.2f} (the guess for {token} in "
         f"\"{text}\"). In the book's training runs, a whole reply averages 0.1 to 0.3 when all is well.")


def clipped_ratios(model, tokenizer, device, warmup):
    section("2. The clipped policy ratio (section 7.4), and the size of AdamW's first update")
    adv = compute_advantage_stats([1.0, 1.0, 0.0, 0.0])[0]
    new, old = torch.tensor(NEW_LOGPS), torch.tensor(OLD_LOGPS)
    loss, mean_ratio = clipped_policy_loss(new, old, adv, clip_eps=10.0)
    ratio = torch.exp(new - old)
    print("  a) The chapter's example, your clipped_policy_loss with clip_eps 10:\n")
    print(f"  {'rollout':<36}{'advantage':<12}{'old':<11}{'new':<11}{'ratio':<10}{'clamped':<10}")
    for text, a, o, n, r in zip(ROLLOUTS, adv.tolist(), OLD_LOGPS, NEW_LOGPS, ratio.tolist()):
        print(f"  {text:<36}{a:<+12.4f}{o:<11.4f}{n:<11.4f}{r:<10.4f}{min(max(r, -9.0), 11.0):<10.4f}")
    print(f"\n  clipped loss {loss.item():.4f}, mean ratio {mean_ratio.item():.4f}      the book: -2.3998, 5.6106 "
          f"(and without the ratio, Lesson 30's loss: -2.5764)")
    print("  The first rollout is 20 times likelier than before: clamped at 11, it isn't pushed any further.")

    print("\n  b) The real thing: one update (AdamW, lr 1e-5) on those four rollouts, as in Lesson 30's section 3b,")
    print("     then each rollout's ratio, now / before. A second update pushes each rollout by its advantage times")
    print("     the ratio, or not at all once the clamp holds it:\n")
    prompt = render_prompt(PROBLEM)
    prompt_len = len(tokenizer.encode(prompt))
    pairs = [(torch.tensor(tokenizer.encode(prompt + " " + text), device=device), prompt_len) for text in ROLLOUTS]
    with torch.no_grad():
        before = [sequence_logprob(model, ids, n).item() for ids, n in pairs]
    advantages = adv.to(device)
    start = [p.detach().clone() for p in model.parameters()]       # the base model's weights, for part c

    def one_update(lr):
        """A training step's first update, from the base model's weights: a new AdamW, the ratios all 1. Returns
        the rollouts' log-probabilities after it, and the share of the weights it changed."""
        with torch.no_grad():
            for p, s in zip(model.parameters(), start):
                p.copy_(s)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        optimizer.zero_grad()
        backward_clipped_one_at_a_time(model, pairs, torch.tensor(before, device=device), advantages)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.zero_grad(set_to_none=True)
        del optimizer
        with torch.no_grad():
            return [sequence_logprob(model, ids, n).item() for ids, n in pairs], changed_share(model, start)
    after, share = one_update(LR)
    ratios = [math.exp(a - b) for a, b in zip(after, before)]
    print(f"  {'rollout':<36}{'advantage':<12}{'change':<11}{'ratio':<11}{'push, clip_eps 10':<20}push, clip_eps 0.2")

    def is_held(r, a, eps):              # the clamped version is the smaller one: no gradient
        return (a > 0 and r > 1 + eps) or (a < 0 and r < 1 - eps)

    def push(r, a, eps):
        return "0 (clamped)" if is_held(r, a, eps) else number(r)
    for text, a, b, af, r in zip(ROLLOUTS, adv.tolist(), before, after, ratios):
        print(f"  {text:<36}{a:<+12.4f}{af - b:<+11.3f}{number(r):<11}{push(r, a, 10.0):<20}{push(r, a, 0.2)}")
    held = sum(is_held(r, a, 0.2) for r, a in zip(ratios, adv.tolist()))
    held_text = "none of the 4 is held" if not held else f"{held} of the 4 {'is' if held == 1 else 'are'} held"
    biggest = max(abs(a - b) for a, b in zip(after, before))
    print(f"\n  One update moved these log-probabilities by up to {biggest:.1f}: ratios of {number(min(ratios))} to "
          f"{number(max(ratios))}.")
    scaled = ("a rollout that has become much less likely gets almost none" if min(ratios) < 0.1 else
              "here they're all close to 1")
    eps10 = sum(is_held(r, a, 10.0) for r, a in zip(ratios, adv.tolist()))
    clamped10 = "nothing is" if not eps10 else f"{eps10} of the 4 {'is' if eps10 == 1 else 'are'}"
    para(f"With clip_eps 10, {clamped10} clamped, and the ratio scales each push: {scaled}. With PPO's 0.2, "
         f"{held_text}: only those that moved too little, or the wrong way, are pushed again.")
    changes = [a - b for a, b in zip(after, before)]
    kl = kl_loss(torch.tensor(after), torch.tensor(before), 0.001).item()
    if kl < 0:
        para(f"The KL term (section 7.5) after this update, the base model as the reference: 0.001 x the mean change "
             f"({sum(changes) / 4:+.2f}) = {kl:+.4f}. A real KL divergence is never below 0, but this estimate is: "
             "the update made these replies less likely, and making it smaller still would mean making them less "
             "likely still. The checker showed where that goes when the KL term is the only push.")
    else:
        para(f"The KL term (section 7.5) after this update, the base model as the reference: 0.001 x the mean change "
             f"({sum(changes) / 4:+.2f}) = {kl:+.4f}. Making it smaller means making these replies less likely: the "
             "checker showed where that goes when the KL term is the only push.")

    small = warmup_lr(0, warmup) if warmup > 1 else LR / 10
    after_small, share_small = one_update(small)
    start.clear()                                       # the copy's 1.2 GB back
    where = f"where this run's warmup starts (--warmup {warmup})" if warmup > 1 else "a tenth of it"
    print(f"\n  c) The same update at lr {lr_text(small)}, {where}:\n")
    print(f"  {'rollout':<36}{'advantage':<12}{'change at ' + lr_text(LR):<18}change at {lr_text(small)}")
    for text, a, b, big, little in zip(ROLLOUTS, adv.tolist(), before, after, after_small):
        print(f"  {text:<36}{a:<+12.4f}{big - b:<+18.3f}{little - b:+.3f}")
    print(f"  {'the weights it changed':<48}{share:<18.1%}{share_small:.1%}")
    tiny = max(abs(a - b) for a, b in zip(after_small, before))
    run1 = first_update_view(first_run(), "avg_response_len")
    went = (f" Your first run took its first update at {lr_text(LR)} (step {run1[0]}): its replies went from "
            f"{run1[1]:.0f} tokens before it to {run1[2]:.0f} on average in the 10 steps after."
            if run1 and run1[2] is not None else "")
    rounding = (f"Your weights are bfloat16, and a move under half the gap to the next bfloat16 number rounds away: "
                f"so the smaller step changed {share_small:.1%} of the weights instead of {share:.1%}. "
                if next(model.parameters()).dtype == torch.bfloat16 and share_small < share else "")
    print()
    para(f"At {lr_text(small)} these log-probabilities moved by up to {tiny:.2f}; at {lr_text(LR)}, {biggest:.1f}. "
         "AdamW's first update asks every weight to move by the learning rate, however small its gradient: it "
         f"divides each gradient by its own size, with no earlier steps to average over yet. {rounding}A warmup "
         f"keeps the first updates that small while AdamW's averages fill in.{went}")


# ---------------------------------------------------------------------------
# Section 3: the book's 500-step runs
# ---------------------------------------------------------------------------

def optional(part, what):
    """Sections 3 and 4 need a download (the book's logs, the thinking model's tokenizer): if one fails, the demo
    goes on to the training without it."""
    try:
        return part()
    except Exception as error:
        print(f"\n  Couldn't show {what} ({type(error).__name__}: {short(error, 100)}); going on without them.")
        return None


def mean_of(rows, key, lo, hi):
    vals = [r[key] for r in rows if lo <= r["step"] <= hi and r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def book_runs():
    section("3. The book's 500-step runs (sections 7.2 to 7.6): its training logs")
    logs = {}
    try:
        folder = HERE / "book-logs"
        folder.mkdir(exist_ok=True)
        for key, name in BOOK_LOGS.items():
            logs[key] = read_grpo_log(download_from_github(f"ch07/02_logs/{name}", folder / name))
    except Exception as error:
        print(f"  Couldn't download the book's logs ({type(error).__name__}: {short(error, 80)}); skipping this part.")
        return None
    para("Four runs, each 500 training problems with 8 rollouts and up to 1,024 tokens, scored on all 500 MATH-500 "
         "problems every 50 steps: chapter 6's GRPO (with 7.3's tracking), + clipped ratios (7.4, 2 inner epochs), "
         "+ a KL term (7.5, kl_coeff 0.001), and + a format reward (7.6, on the thinking model, kl_coeff 0).")
    print()
    def at(key, step):
        near = [r for r in logs[key] if abs(r["step"] - step) <= 1 and r.get("eval_acc") is not None]
        return near[0]["eval_acc"] if near else None
    base_start, think_start = at("clip", 1), at("format", 1)       # each run's score before its first update
    print(f"  {'MATH-500 at step':<18}{'ch. 6 GRPO':<14}{'+ clipped':<14}{'+ KL':<14}+ format (thinking model)")
    print(f"  {'before':<18}{base_start:<14.1f}{base_start:<14.1f}{base_start:<14.1f}{think_start:.1f}")
    for step in range(50, 501, 50):
        cells = [at(key, step) for key in ("ch06", "clip", "kl", "format")]
        cells = [f"{c:.1f}" if c is not None else "—" for c in cells]
        print(f"  {step:<18}" + "".join(f"{c:<14}" for c in cells[:3]) + cells[3])
    print(f"\n  {'steps':<11}{'reward':<14}{'entropy':<26}{'tokens per reply':<22}{'policy ratio'}")
    print(f"  {'':<11}{'ch.6   clip':<14}{'ch.6   clip   KL':<26}{'ch.6   clip   KL':<22}{'clip'}")
    for lo in range(1, 501, 50):
        hi = lo + 49
        r6, rc = mean_of(logs["ch06"], "reward_avg", lo, hi), mean_of(logs["clip"], "reward_avg", lo, hi)
        e6, ec, ek = (mean_of(logs[k], "entropy_avg", lo, hi) for k in ("ch06", "clip", "kl"))
        t6, tc, tk = (mean_of(logs[k], "avg_response_len", lo, hi) for k in ("ch06", "clip", "kl"))
        pr = mean_of(logs["clip"], "policy_ratio", lo, hi)
        print(f"  {f'{lo}-{hi}':<11}{r6:<7.2f}{rc:<7.2f}{e6:<7.2f}{ec:<7.2f}{ek:<12.2f}{t6:<7.0f}{tc:<7.0f}{tk:<8.0f}"
              f"{pr:.2f}")
    ch6, clip, kl, fmt = logs["ch06"], logs["clip"], logs["kl"], logs["format"]
    accs6 = [at("ch06", s) for s in range(50, 501, 50)]
    e_before, e_after = mean_of(ch6, "entropy_avg", 201, 250), mean_of(ch6, "entropy_avg", 251, 300)
    r_before, r_after = mean_of(ch6, "reward_avg", 201, 250), mean_of(ch6, "reward_avg", 251, 300)
    bullet(f"Chapter 6's GRPO: best at step 50 ({accs6[0]:.1f}%), {accs6[-1]:.1f}% at step 500. At steps 251 to 300 "
           f"its entropy jumps to {e_after:.2f} (steps 201 to 250: {e_before:.2f}) and its reward falls to "
           f"{r_after:.2f} (from {r_before:.2f}). The reward comes back part of the way "
           f"({mean_of(ch6, 'reward_avg', 451, 500):.2f} by the end); MATH-500 doesn't.")
    accs = [at("clip", s) for s in range(50, 501, 50)]
    ents = [mean_of(clip, "entropy_avg", lo, lo + 49) for lo in range(1, 501, 50)]
    bullet(f"With clipped ratios and 2 inner epochs, the entropy stays at {min(ents):.2f} to {max(ents):.2f}, and "
           f"MATH-500 between {min(accs):.1f}% and {max(accs):.1f}% for all 500 steps (the book: no more drop "
           "around step 400). Its clip_eps is 10, weak clipping: the clamp only holds a rollout that has become 11 "
           "times likelier.")
    zero_after = sum(1 for r in kl if r["step"] > 100 and r.get("adv_std") == 0)
    rewards = {int(r["step"]): r["reward_avg"] for r in kl}
    since = next((s for s in sorted(rewards) if all(rewards.get(s + k) == 0 for k in range(20))), None)
    since_text = f"From step {since} every reward is 0" if since else "Its rewards go to 0"
    bullet(f"With the KL term, MATH-500 is {at('kl', 100):.1f}% from step 100 on. {since_text} (after step 100, "
           f"{zero_after} of {sum(1 for r in kl if r['step'] > 100)} steps have a spread of 0), which leaves the KL "
           "term as the only push, as in the checker. The entropy reaches "
           f"{mean_of(kl, 'entropy_avg', 451, 500):.2f}, the most there is for 151,936 tokens (log 151,936 = "
           f"{entropy_of_uniform(151936):.2f}): every token equally likely, and the replies run to the 1,024-token "
           "limit. The book's advice for math: no KL term (Dr. GRPO, Olmo 3 and DeepSeek-V3.2 drop it too).")
    fmt_acc = [at("format", s) for s in (50, 100, 300)]
    bullet(f"The format reward, on the thinking model: MATH-500 from {think_start:.1f}% to {fmt_acc[0]:.1f}% at step "
           f"50 and {fmt_acc[1]:.1f}% at 100, then down ({fmt_acc[2]:.1f}% at step 300). Its format reward averages "
           f"{mean_of(fmt, 'format_reward_avg', 1, 50):.2f} in the first 50 steps and "
           f"{mean_of(fmt, 'format_reward_avg', 301, 350):.2f} at steps 301 to 350: the model kept getting the format "
           "point, right or wrong. The book's fix is exercise 7.2's, your combined_reward with conditional=True.")
    return logs


# ---------------------------------------------------------------------------
# Section 4: the format reward, with Qwen's own tokenizers
# ---------------------------------------------------------------------------

def format_rewards(base_tokenizer, n):
    from huggingface_hub import hf_hub_download
    from lesson27 import Qwen3Tokenizer
    section("4. The format reward (section 7.6 and the book's exercise 7.1)")
    path = hf_hub_download(REASONING_REPO, "tokenizer.json")
    tokenizer = Qwen3Tokenizer(path, repo_id=REASONING_REPO, apply_chat_template=True, add_generation_prompt=True,
                               add_thinking=True)
    think = tokenizer.encode("<think>", chat_wrapped=False)
    end = tokenizer.encode("</think>", chat_wrapped=False)
    base = base_tokenizer.encode("<think>", chat_wrapped=False)
    para(f"The thinking model's tokenizer: <think> is {think}, </think> {end}. Your base model's tokenizer gives "
         f"<think> as {base}.")
    if len(base) > 1:
        para("The base model's tokenizer splits it in pieces, as the book's does: its section 7.6 adds the token.")
    else:
        para("Qwen's tokenizer.json for the base model has it as one token too. The book's own base tokenizer file "
             "doesn't (it splits <think> into 3 pieces), which is why its section 7.6 adds the token.")
    print("\n  a) Exercise 7.1: your reward_format on \"Calculate ...\" followed by each of these:")
    prompt = "Calculate ..."
    plain = tokenizer.encode(prompt, chat_wrapped=False)
    for rollout in ("Let's ... <think> ... </think> ...", "Let's ... <thnik> ... </think> ...",
                    "Let's ... </think> ... <think> ...", "Let's ... <think> ..."):
        ids = torch.tensor(tokenizer.encode(prompt + rollout, chat_wrapped=False))
        print(f"     {rollout:<40}{reward_format(ids, len(plain))}")
    print("     the book: 1.0, 0.0, 0.0, 0.0")
    log = read_log(LESSON27 / "math500-reasoning-question.jsonl", n)
    if log is None or "generated_text" not in log[0]:
        print("\n  (b needs Lesson 27's log of the thinking model, lesson27/math500-reasoning-question.jsonl.)")
        return
    print(f"\n  b) The thinking model's {n} replies from Lesson 27, rewarded the two ways (right answer in a box: 1;")
    print("     <think> then </think>: 1 more, or with conditional=True only if the answer is right):\n")
    print(f"  {'#':<4}{'right answer':<22}{'its answer':<22}{'right':<8}{'format':<9}{'reward':<9}conditional")
    totals = [0.0, 0.0]
    wrong_formatted = 0
    for i, rec in enumerate(log, start=1):
        prompt_ids = tokenizer.encode(render_prompt(rec["problem"]))
        reply_ids = tokenizer.encode(rec["generated_text"], chat_wrapped=False)
        ids = torch.tensor(prompt_ids + reply_ids)
        right = reward_rlvr(rec["generated_text"], rec["gtruth_answer"])
        fmt = reward_format(ids, len(prompt_ids))
        plain_r, cond_r = combined_reward(right, fmt), combined_reward(right, fmt, conditional=True)
        totals[0] += plain_r
        totals[1] += cond_r
        wrong_formatted += right == 0.0 and fmt == 1.0
        answer = extract_final_candidate(rec["generated_text"], fallback=None) or "(no box)"
        print(f"  {i:<4}{short(rec['gtruth_answer'], 20):<22}{short(answer, 20):<22}{'✅' if right else '❌':<7}"
              f"{fmt:<9}{plain_r:<9}{cond_r}")
    print(f"  {'':<4}{'':<22}{'':<22}{'':<8}{'total':<9}{totals[0]:<9}{totals[1]}")
    if wrong_formatted:
        para(f"{wrong_formatted} wrong repl{'y' if wrong_formatted == 1 else 'ies'} in the right format: 1.0 each "
             "with the plain reward, as much as a right answer without the format; 0.0 with the conditional one.")
    else:
        para("No wrong reply here had the format, but one that did would get 1.0 with the plain reward, as much as a "
             "right answer without the format, and 0.0 with the conditional one.")
    para("A reply cut off before </think> (Lesson 27 stopped at 2,048 tokens) gets no format point either way.")


# ---------------------------------------------------------------------------
# Section 6: training, with what a 16 GB Mac needs
# ---------------------------------------------------------------------------

def use_gradient_checkpointing(model):
    """Lesson 20's memory saver, for training only: each block's in-between results are worked out again in
    the backward pass instead of kept. The same gradients; sampling (the KV cache) runs as before."""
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
    length. So a pass over a whole rollout (the old log-probability, the entropy, the training pass) pads it to a
    multiple of 64 and drops the extra positions' logits: a handful of shapes instead of hundreds. Causal attention
    keeps the padding out of the real positions."""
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


def collapse_check(rows, window=3):
    """Have the replies collapsed? After the first update, the last `window` steps' replies average under
    COLLAPSE_TOKENS tokens, and under a quarter of what the model wrote up to that update. Returns (collapsed,
    tokens a reply up to the first update, over the last `window` steps)."""
    first = next((i for i, r in enumerate(rows) if r["updates"]), None)
    if first is None or len(rows) - (first + 1) < window:
        return False, None, None
    before = sum(r["tokens"] for r in rows[:first + 1]) / (first + 1)
    recent = sum(r["tokens"] for r in rows[-window:]) / window
    return recent < min(COLLAPSE_TOKENS, before / 4), before, recent


class Progress:
    """One line per step, the run's first updates one by one, a note when the replies collapse (or come back), a
    few replies every 10 steps, and what the GPU held."""

    def __init__(self, device, state=None):
        self.device = device
        self.rows = list(state["rows"]) if state else []
        self.memory = [tuple(m) for m in state["memory"]] if state else []   # during a step, between steps

    def __call__(self, step, steps, stats, seconds):
        m = step_metrics(stats, seconds)
        groups = stats["groups"]
        clipped = sum(bool(c) for g in groups for c in g["clipped"] if c is not None)
        boxed = sum(bool(extract_final_candidate(s["text"], fallback=None)) for s in stats["samples"])
        updates_before = sum(r["updates"] for r in self.rows)
        self.rows.append({"step": step, "reward": m["reward_avg"], "tokens": m["avg_response_len"],
                          "entropy": m["entropy_avg"], "spread": [g["adv_std"] for g in groups],
                          "ratio": m["policy_ratio"], "updates": stats["updates"], "seconds": seconds,
                          "tok_s": m["tokens_per_sec"], "clipped": clipped,
                          "boxed": boxed / len(stats["samples"]), "nonfinite": stats["skipped_nonfinite"],
                          "longest": max(s["gen_len"] for s in stats["samples"]), "lrs": list(stats.get("lrs", []))})
        collapsed, before, recent = collapse_check(self.rows)
        was = len(self.rows) > 1 and self.rows[-2].get("collapsed", False)
        self.rows[-1]["collapsed"] = collapsed
        busy = gpu_gb(self.device)                       # the step's cache still full: about its most
        if self.device.type == "mps":
            torch.mps.empty_cache()
        self.memory.append((busy, gpu_gb(self.device)))
        eta = sum(r["seconds"] for r in self.rows) / len(self.rows) * (steps - step) / 60
        spread = "/".join(f"{s:.2f}" for s in self.rows[-1]["spread"])
        ratio = "   -  " if m["policy_ratio"] is None else f"{m['policy_ratio']:6.2f}"
        gpu = f"  GPU {busy:4.1f} GB" if self.device.type == "mps" else ""
        print(f"  [Step {step:>{len(str(steps))}}/{steps}] reward={m['reward_avg']:.3f} "
              f"tokens={m['avg_response_len']:5.1f} entropy={m['entropy_avg']:.2f} spread={spread} ratio={ratio} "
              f"updates={stats['updates']}"
              f" {seconds:3.0f} s ({m['tokens_per_sec']:3.0f} tok/s){gpu}  ETA {eta:4.1f} min", flush=True)
        self.show_updates(stats, updates_before)
        if collapsed and not was:
            bare = sum(s["text"].lstrip().startswith("\\boxed") for s in stats["samples"])
            print(f"  ⚠️  The replies have collapsed: {recent:.0f} tokens a reply over the last 3 steps, "
                  f"{before:.0f} up to the first update ({bare} of this step's {len(stats['samples'])} replies start "
                  "right with \\boxed).")
        elif was and not collapsed:
            print(f"  The replies are long again: {recent:.0f} tokens a reply over the last 3 steps.")
        if step % 10 == 0:
            for i, sample in enumerate(stats["samples"][:3], start=1):
                print(f"        {i}) reward={sample['reward']:.0f} len={sample['gen_len']:<4} {ends(sample['text'])}")

    def show_updates(self, stats, updates_before):
        """The run's first SHOW_UPDATES updates, a line each: its learning rate, then the rewards and the lengths
        (in tokens) of the group of replies it learned from."""
        groups, samples, lrs = stats["groups"], stats["samples"], list(stats.get("lrs", []))
        k = len(samples) // len(groups)
        n = updates_before
        for g, group in enumerate(groups):
            if not group["updated"]:
                continue
            n += 1
            lr = lrs.pop(0) if lrs else None
            if n <= SHOW_UPDATES:
                part = samples[g * k:(g + 1) * k]
                rewards = " ".join(f"{sample['reward']:g}" for sample in part)
                tokens = " ".join(str(sample["gen_len"]) for sample in part)
                rate = f" at lr {lr_text(lr)}" if lr is not None else ""
                print(f"        update {n}{rate}: group {g + 1}'s rewards {rewards}, its replies {tokens} tokens")


def save_resume(model, optimizer, done, rng, settings, progress):
    """Everything the run needs to carry on after step `done`, written to a new file that then replaces the
    old one: a crash while saving leaves the last save as it was."""
    tmp = RESUME.with_suffix(".tmp")
    torch.save({"step": done, "settings": settings, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": rng, "rows": progress.rows,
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


def keep_first_run():
    """This demo's first version had no warmup and wrote no settings file. If its log is here, it's kept (once) as
    your first run's, with its MATH-500 replies, so this run can be put next to it."""
    csv_log, trained = HERE / "grpo31-metrics.csv", HERE / "math500-clipped.jsonl"
    if csv_log.exists() and not SETTINGS_FILE.exists() and not RUN1_CSV.exists():
        csv_log.replace(RUN1_CSV)
        if trained.exists() and not RUN1_LOG.exists():
            trained.replace(RUN1_LOG)
        print(f"Your first run's log is kept as {RUN1_CSV.name}"
              + (f" and {RUN1_LOG.name}" if RUN1_LOG.exists() else "") + ", to compare with this one.")


def trim_csv(path, done):
    """Keep the CSV's rows up to step `done`: a run that went on past its last save redoes those steps."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        keep = lines[:1] + [line for line in lines[1:] if line and int(line.split(",")[0]) <= done]
        path.write_text("\n".join(keep) + "\n", encoding="utf-8")


def train(model, tokenizer, math_train, device, settings, progress, ref_model=None, state=None):
    """Your grpo_clipped_step, one training problem per step, as in your train_rlvr_grpo_clipped (the book's loop),
    plus Lesson 22's warmup and what a 16 GB Mac needs: the two memory savers above, the gradients freed between
    steps, and a save every 5 steps. Returns how it ended ("done", "stopped" or "out of memory"), the steps done and
    the last save."""
    use_gradient_checkpointing(model)
    use_length_buckets(model)
    if ref_model is not None:
        use_length_buckets(ref_model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    moved = [False]                     # True from AdamW's update until the step is written down
    optimizer.register_step_pre_hook(lambda *_: moved.__setitem__(0, True))
    updates = [sum(r["updates"] for r in progress.rows)]    # AdamW's updates so far (a run carried on: from its log)
    lrs = []                                                 # the learning rate of each update in this step

    def warm_up(*_):
        """Before each update (your grpo_clipped_step calls optimizer.step()): Lesson 22's set_learning_rate, with
        the warmup's rate for this update."""
        lr = warmup_lr(updates[0], settings["warmup"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        updates[0] += 1
        lrs.append(lr)
    optimizer.register_step_pre_hook(warm_up)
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
    csv_log, steps = HERE / "grpo31-metrics.csv", settings["steps"]
    try:
        for step in range(done, steps):
            moved[0] = False
            lrs.clear()
            start = time.time()
            stats = grpo_clipped_step(model, optimizer, tokenizer, math_train[step % len(math_train)], device,
                                      settings["rollouts"], settings["inner_epochs"], settings["max_new_tokens"], 0.8,
                                      0.9, settings["clip_eps"], ref_model, settings["kl"], not settings["sequential"])
            seconds = time.time() - start
            stats["lrs"] = list(lrs)
            model.zero_grad(set_to_none=True)             # 1.2 GB the next rollouts don't need
            rng, done, moved[0] = torch.get_rng_state(), step + 1, False
            append_csv_metrics(csv_log, done, steps, step_metrics(stats, seconds))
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
    return (f"{settings['steps']} steps, {settings['inner_epochs']} inner epoch(s) of {settings['rollouts']} rollouts, "
            f"up to {settings['max_new_tokens']} tokens, clip_eps {settings['clip_eps']}, kl {settings['kl']}, "
            f"warmup {settings['warmup']}, seed {settings['seed']}")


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
                f"--inner-epochs={settings['inner_epochs']}", f"--max-new-tokens={settings['max_new_tokens']}",
                f"--clip-eps={settings['clip_eps']}", f"--kl={settings['kl']}", f"--warmup={settings['warmup']}",
                f"--seed={settings['seed']}",
                f"--problems={args.problems}"] + (["--sequential"] if settings["sequential"] else []) + \
               (["--cpu"] if args.cpu else [])
        os.execv(sys.executable, argv)
    print("\n  It ran out of memory again. Quit the apps you don't need (web browsers most of all: Activity")
    print("  Monitor > Memory shows what uses the most), then run the same command: it carries on from the")
    print("  last save. If it keeps happening, add --max-new-tokens 256 --fresh (shorter rollouts, from the start).")
    raise SystemExit(1)


def lesson30_blocks():
    """Lesson 30's run, 10 steps at a time: reward and tokens per reply (from lesson30/grpo-metrics.csv)."""
    path = LESSON30 / "grpo-metrics.csv"
    if not path.exists():
        return None
    try:
        rows = read_grpo_log(path)
    except Exception:
        return None
    return rows


def blocks(rows, l30, run1=None, size=10):
    """This run 10 steps at a time, next to your first run's (run 1, if it was kept) and Lesson 30's on the same
    training problems."""
    others = ([("run 1", run1)] if run1 else []) + [("L30", l30)]
    names = ["here"] + [name for name, _ in others]
    width = 7 * len(names)
    print(f"\n  {'steps':<11}{'reward':<{width}}{'tokens/reply':<{width}}{'entropy':<9}{'ratio':<7}{'updates':<9}"
          f"{'clipped':<9}{'tok/s':<7}minutes")
    print(f"  {'':<11}" + "".join(f"{name:<7}" for name in names) * 2)
    for lo in range(0, len(rows), size):
        chunk = rows[lo:lo + size]
        k = len(chunk)
        first, last = chunk[0]["step"], chunk[-1]["step"]

        def avg(log, key):
            vals = [r[key] for r in (log or []) if first <= r["step"] <= last and r.get(key) is not None]
            return sum(vals) / len(vals) if vals else None
        rewards = [sum(r["reward"] for r in chunk) / k] + [avg(log, "reward_avg") for _, log in others]
        tokens = [sum(r["tokens"] for r in chunk) / k] + [avg(log, "avg_response_len") for _, log in others]
        cells = "".join(f"{x:<7.2f}" if x is not None else f"{'—':<7}" for x in rewards) + \
            "".join(f"{x:<7.0f}" if x is not None else f"{'—':<7}" for x in tokens)
        ratios = [r["ratio"] for r in chunk if r["ratio"] is not None]
        ratio = f"{sum(ratios) / len(ratios):.2f}" if ratios else "—"
        print(f"  {f'{first} to {last}':<11}{cells}{sum(r['entropy'] for r in chunk) / k:<9.2f}{ratio:<7}"
              f"{sum(r['updates'] for r in chunk):<9}{sum(r['clipped'] for r in chunk):<9}"
              f"{sum(r['tok_s'] for r in chunk) / k:<7.0f}{sum(r['seconds'] for r in chunk) / 60:.1f}")


# ---------------------------------------------------------------------------
# Sections 7 to 10: the trained model, and the tables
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
    return read_log(HERE / "math500-base.jsonl", n) or read_log(LESSON30 / "math500-base.jsonl", n) or \
        read_log(LESSON27 / "math500-base-question.jsonl", n)


def score_trained(model, tokenizer, device, math500, column, label):
    """Sections 7 to 10: column titles the trained model in the problem table, label in the scores.
    Returns the logs: base, Lesson 30's, this one's, the thinking model's."""
    n = len(math500)
    section("7. The chapter's problem again, greedy (before training, Lesson 28 got \\boxed{20})")
    reply = generate_text_stream_concat_flex(model, tokenizer, render_prompt(PROBLEM), device, max_new_tokens=2048,
                                             verbose=True)
    answer = extract_final_candidate(reply)
    print(f"  -> {answer!r}   {'✅ right' if grade_answer(answer, '83') else '❌ wrong'}")

    section(f"8. MATH-500 after training: the same {n} problems, the same way")
    trained_log = HERE / "math500-clipped.jsonl"
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=trained_log, label="after GRPO, clipped")

    logs = {"base": base_log(n), "l30": read_log(LESSON30 / "math500-grpo.jsonl", n), "here": read_log(trained_log, n),
            "thinking": read_log(LESSON27 / "math500-reasoning-question.jsonl", n), "run1": read_log(RUN1_LOG, n)}
    section("9. Problem by problem")
    problem_table(math500, [("base", logs["base"]), ("Lesson 30's GRPO", logs["l30"]), (column, logs["here"]),
                            ("thinking (Lesson 27)", logs["thinking"])])

    section(f"10. Your scores next to the book's (the first {n} problems; the book: all 500)")
    score_table(n, [("base (Lesson 27)", logs["base"], "15.2%, 79 tokens"),
                    ("Lesson 30's GRPO: 50 steps, 4 rollouts", logs["l30"], "46.2% at step 50 (chapter 7's run)")]
                + ([("your first run: clipped, no warmup", logs["run1"], "")] if logs["run1"] is not None else [])
                + [(label, logs["here"], "45.2% at step 50, clipped (7.4's run)"),
                   ("thinking (Lesson 27)", logs["thinking"], "48.2%, 1,370 tokens")])
    return logs


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def draw_cost(rows=(1, 8), vocab=151936, repeats=20):
    """How long one token's draw takes your samplers, torch.multinomial on the CPU over Qwen's 151,936 tokens, in
    ms: for one reply, and for 8 side by side. Its own random numbers: the training's are left alone."""
    generator = torch.Generator().manual_seed(0)
    cost = {}
    for n in rows:
        probas = torch.softmax(torch.randn(n, vocab, generator=generator), dim=-1)
        torch.multinomial(probas, 1, generator=generator)
        start = time.perf_counter()
        for _ in range(repeats):
            torch.multinomial(probas, 1, generator=generator)
        cost[n] = (time.perf_counter() - start) / repeats * 1000
    return cost


def same_start(run1, rows):
    """How many steps, from step 1 on, had the same reward and reply length in both runs."""
    n = 0
    for a, b in zip(run1, rows):
        if abs(a["reward_avg"] - b["reward"]) > 1e-5 or abs(a["avg_response_len"] - b["tokens"]) > 1e-4:
            break
        n += 1
    return n


RUN1_SETTINGS = {"rollouts": 4, "inner_epochs": 2, "max_new_tokens": 512, "clip_eps": 10.0, "kl": 0.0, "seed": 0,
                 "sequential": False}             # your first run's: the demo's defaults then


def what_it_shows(n, rows, logs, settings, book_speed=None):
    print("\nWhat it shows")
    run1 = first_run()
    if rows:
        k = settings["rollouts"] * settings["inner_epochs"]

        def mean(chunk, key):
            return sum(r[key] for r in chunk) / len(chunk)
        first, last = rows[:10], rows[-10:]
        r0, r1, t0, t1 = mean(first, "reward"), mean(last, "reward"), mean(first, "tokens"), mean(last, "tokens")
        e0, e1 = mean(first, "entropy"), mean(last, "entropy")
        view = first_update_view(rows, "tokens")
        collapsed = [r["step"] for r in rows if r.get("collapsed")]
        if rows[-1].get("collapsed") and view:
            flag = [b["step"] for a, b in zip([{}] + rows, rows) if b.get("collapsed") and not a.get("collapsed")][-1]
            when = f"right after the first update (step {view[0]})" if flag <= view[0] + 3 else f"by step {flag}"
            post = [r for r in rows if r["step"] > flag - 3][-10:]
            pre = [r for r in rows if r["step"] <= view[0]]
            ep, eq = mean(pre, "entropy"), mean(post, "entropy")
            fell = (f" The entropy fell too ({ep:.2f} up to the first update, {eq:.2f} at the end), but that's a "
                    "short reply with little left to decide, not a model surer of its reasoning." if eq < ep - 0.05
                    else "")
            bullet(f"Training: the replies collapsed {when}: {view[1]:.0f} tokens a reply up to the first update, "
                   f"{mean(post, 'tokens'):.0f} in the last {len(post)} steps, an answer in a box and no working out, "
                   f"and the reward {mean(post, 'reward'):.2f} there.{fell}")
        elif len(rows) < 20:
            bullet(f"Training: {len(rows)} steps, the reward {mean(rows, 'reward'):.2f} on average, "
                   f"{mean(rows, 'tokens'):.0f} tokens a reply. Too few steps to see a trend.")
        else:
            l30 = lesson30_blocks()

            def l30_reward(chunk):
                vals = [r["reward_avg"] for r in (l30 or []) if chunk[0]["step"] <= r["step"] <= chunk[-1]["step"]]
                return sum(vals) / len(vals) if vals else None
            a0, a1 = l30_reward(first), l30_reward(last)
            same = (f" (Lesson 30 on the same problems: {a0:.2f} and {a1:.2f})" if a0 is not None and a1 is not None
                    else "")
            again = f"The replies had collapsed by step {collapsed[0]}, and came back. " if collapsed else ""
            bullet(f"Training: {again}The reward went from {r0:.2f} in the first 10 steps to {r1:.2f} in the last "
                   f"10{same}, the replies from {t0:.0f} to {t1:.0f} tokens, and the entropy from {e0:.2f} to "
                   f"{e1:.2f} (the book's runs: 0.1 to 0.3 when all is well).")

        w = settings["warmup"]
        if w:
            line = (f"The warmup: the first update at lr {lr_text(warmup_lr(0, w))}, a little more each update after "
                    f"it, and {lr_text(LR)} from the {ordinal(w + 1)} on (Lesson 22's straight line, counted in "
                    f"updates; {sum(r['updates'] for r in rows)} updates in all).")
        else:
            line = f"No warmup (--warmup 0): every update at lr {lr_text(LR)}, the first one too, the book's way."
        v1 = first_update_view(run1, "avg_response_len")
        if v1 and view and v1[2] is not None and view[2] is not None:
            line += (f" Your first run took its first update at {lr_text(LR)} (step {v1[0]}): its replies went from "
                     f"{v1[1]:.0f} tokens to {v1[2]:.0f} on average in the 10 steps after. This run's: "
                     f"{view[1]:.0f}, then {view[2]:.0f}.")
            matched = same_start(run1, rows)
            if matched >= view[0]:
                alike = {key: settings[key] for key in RUN1_SETTINGS} == RUN1_SETTINGS and w
                line += (f" The two runs had the same rewards and reply lengths up to step {matched} (the same seed)"
                         + (", so the warmup is the one difference between them." if alike else "."))
        bullet(line)

        ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
        clipped = sum(r["clipped"] for r in rows)
        if ratios:
            held = "none" if not clipped else f"{clipped} rollout{'s' if clipped != 1 else ''}"
            bullet(f"The ratios after an update averaged {sum(ratios) / len(ratios):.2f} (from {number(min(ratios))} "
                   f"to {number(max(ratios))}, in {len(ratios)} step{'s' if len(ratios) != 1 else ''}); the book's "
                   "7.4 run averaged 1.2 to 2.3. With "
                   f"clip_eps {settings['clip_eps']:g}, the clamp held {held}"
                   + (": 10 is weak clipping." if settings['clip_eps'] >= 10 else "."))

        long_rows = [r for r in rows if r["tokens"] >= 64] or rows
        tok_s = sum(r["tokens"] * k for r in long_rows) / max(sum(r["seconds"] for r in long_rows), 1e-9)
        which = ("all steps" if len(long_rows) == len(rows) else
                 f"the {len(long_rows)} step{'s' if len(long_rows) > 1 else ''} with replies over 64 tokens")
        how = "one at a time" if settings["sequential"] else "side by side"
        line = f"Sampling {k} replies a step {how}: {tok_s:.0f} tokens a second ({which}, training included)"
        l30 = lesson30_blocks()
        tok30 = None
        if l30:
            tok30 = sum(r["avg_response_len"] * 4 for r in l30) / max(sum(r["seconds"] for r in l30), 1e-9)
            line += f"; Lesson 30, one at a time: {tok30:.0f}"
        if book_speed:
            line += f"; the book's GPU, one at a time: {book_speed:.0f}"
        if settings["sequential"]:
            bullet(line + ".")
        elif tok30 and tok_s < tok30 * 1.1:
            cost = draw_cost()
            longest = [r["longest"] for r in long_rows if "longest" in r]
            ran = (f"each step's batch ran as long as its longest reply ({sum(longest) / len(longest):.0f} tokens on "
                   f"average, while the replies averaged {mean(long_rows, 'tokens'):.0f})" if longest else
                   "a batch runs as long as its longest reply")
            bullet(line + f". Not faster: {ran}, and each token's draw, torch.multinomial on the CPU in your "
                   f"samplers, took {cost[1]:.1f} ms for one reply and {cost[8]:.1f} ms for 8 here: it draws a "
                   "random number for every one of the 151,936 tokens. Inference servers like vLLM sample on the GPU, "
                   "and take a finished reply out of the batch.")
        else:
            bullet(line + ". A batch keeps the GPU busy instead of waiting on one token at a time: that's what "
                   "inference servers like vLLM are built on.")
    if logs and logs["base"] is not None and logs["here"] is not None:
        (rb, _), (rt, tt) = score(logs["base"]), score(logs["here"])
        trained = f"after {len(rows)} steps" if rows else "after training"
        line = f"MATH-500: {rb}/{n} before, {rt}/{n} {trained}, at {tt:.0f} tokens a reply"
        if logs.get("run1") is not None:
            r_1, t_1 = score(logs["run1"])
            line += f"; your first run, no warmup: {r_1}/{n} at {t_1:.0f} tokens"
        if logs["l30"] is not None:
            r30, _ = score(logs["l30"])
            line += f"; Lesson 30's plain GRPO: {r30}/{n}"
        bullet(line + f". The book at step 50, on all 500: 46.2% plain, 45.2% clipped: no difference yet. {n} "
               "problems is a small sample: a problem or two either way is noise.")
    bullet("The difference shows later: around step 250 the book's plain run drops (its reward to about 0.1, its "
           "entropy to about 7), its clipped run doesn't. That's what the entropy and the spread are for: they show "
           "it coming, before MATH-500 does.")
    bullet("Next, chapter 8: distillation, training the model on the reasoning of a bigger one, which is how Qwen "
           "made the thinking model you met in Lesson 27.")


# ---------------------------------------------------------------------------
# --score and --book: a saved model, without training
# ---------------------------------------------------------------------------

def score_saved(device, math500, settings):
    saved = list(HERE.glob("qwen3-0.6B-rlvr-grpo-step*.pth")) + ([RESUME] if RESUME.exists() else [])
    if not saved:
        raise SystemExit("No saved model in lesson31 yet: run demo31.py without --score first.")
    source = max(saved, key=lambda path: path.stat().st_mtime)       # the newest: an unfinished run's save too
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
    logs = score_trained(model, tokenizer, device, math500, f"clipped, {steps} steps",
                         f"after GRPO, clipped: {steps} steps{unfinished}")
    what_it_shows(len(math500), [], logs, settings)


def book_model(device, math500):
    from huggingface_hub import hf_hub_download
    n = len(math500)
    section("1. The book's model: Qwen3 0.6B Base after 50 GRPO steps with clipped ratios (section 7.4)")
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
    book_log = HERE / "math500-book-clipped.jsonl"
    evaluate_math500_stream(model, tokenizer, device, math500, out_path=book_log, label="the book's clipped model")
    logs = {"base": base_log(n), "l30": read_log(LESSON30 / "math500-grpo.jsonl", n),
            "here": read_log(HERE / "math500-clipped.jsonl", n), "book": read_log(book_log, n),
            "thinking": read_log(LESSON27 / "math500-reasoning-question.jsonl", n)}
    section("3. Problem by problem")
    problem_table(math500, [("base", logs["base"]), ("Lesson 30", logs["l30"]), ("yours, clipped", logs["here"]),
                            ("the book's, clipped", logs["book"])])
    section(f"4. The scores (the first {n} problems)")
    score_table(n, [("base", logs["base"], "15.2%, 79 tokens"),
                    ("Lesson 30's GRPO", logs["l30"], ""),
                    ("yours, clipped (demo31.py)", logs["here"], ""),
                    ("the book's: 50 steps, clipped, 8 rollouts", logs["book"], "45.2%"),
                    ("thinking (Lesson 27)", logs["thinking"], "48.2%, 1,370 tokens")])
    if logs["here"] is None:
        print("\n  'yours' fills in after a training run: python demo31.py")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lesson 31: GRPO with clipped ratios, then MATH-500")
    parser.add_argument("--steps", type=int, default=50, help="training steps, one problem each (default 50)")
    parser.add_argument("--rollouts", type=int, default=4, help="rollouts per inner epoch (default 4)")
    parser.add_argument("--inner-epochs", type=int, default=2, help="updates per step, each on its own rollouts "
                                                                    "(default 2, the book's)")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="a rollout's longest reply (default 512)")
    parser.add_argument("--clip-eps", type=float, default=10.0, help="the clamp: 1 - eps ... 1 + eps (default 10)")
    parser.add_argument("--kl", type=float, default=0.0, help="the KL term's kl_coeff (default 0: none; the book's "
                                                              "7.5 run used 0.001)")
    parser.add_argument("--problems", type=int, default=10, help="MATH-500 problems to score (default 10)")
    parser.add_argument("--warmup", type=int, default=WARMUP,
                        help="AdamW's first updates that warm up, from lr 1e-5 / N up to 1e-5 (default 10; 0: none, "
                             "the book's way)")
    parser.add_argument("--seed", type=int, default=0, help="the training's seed (default 0, as in Lesson 30)")
    parser.add_argument("--sequential", action="store_true", help="sample one reply at a time, as the book does")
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
    settings = {"steps": args.steps, "rollouts": args.rollouts, "inner_epochs": args.inner_epochs,
                "max_new_tokens": args.max_new_tokens, "clip_eps": args.clip_eps, "kl": args.kl, "seed": args.seed,
                "sequential": args.sequential, "warmup": max(0, args.warmup)}
    if args.book:
        book_model(device, math500)
        return
    if args.score:
        score_saved(device, math500, settings)
        return
    if args.rollouts < 2:
        raise SystemExit("GRPO compares rollouts with each other: --rollouts must be at least 2")
    if args.inner_epochs < 1:
        raise SystemExit("--inner-epochs must be at least 1")

    restarted = args.restarts_left < RESTARTS
    if not restarted and keep_awake():
        print("Your Mac stays awake until this finishes (caffeinate). Keep the lid open.")
    state = None if args.fresh else load_resume()
    if state is not None:
        state["settings"] = {"warmup": 0, **state["settings"]}      # a save from before the warmup: none
        if state["settings"] != settings:
            print(f"The saved run has other settings ({describe(state['settings'])}): it carries on with them, "
                  "and --fresh starts over with yours.")
            settings = dict(state["settings"])
        print(f"Carrying on the run saved at step {state['step']} of {settings['steps']} (--fresh starts over).")
    elif RESUME.exists():
        RESUME.unlink()                                   # --fresh: the old run goes
    if state is None:
        keep_first_run()
    print(f"Loading Qwen3 0.6B Base (from Lesson 27) on {device}, and MATH's training problems...")
    model, tokenizer = load_base(device)
    math_train = load_math_train(LESSON30 / "math_train.json")
    print(f"{len(math_train):,} training problems (Lesson 30's copy), none of them in MATH-500.")
    fresh_start = state is None and not restarted
    book_logs = None
    if fresh_start:
        what_to_watch(model, tokenizer, device)
        clipped_ratios(model, tokenizer, device, settings["warmup"])
        del model
        free(device)
        book_logs = optional(book_runs, "the book's logs")
        optional(lambda: format_rewards(tokenizer, n), "the format rewards")
        model, tokenizer = load_base(device)             # back to the base model: training starts from it
    base_path = HERE / "math500-base.jsonl"
    if fresh_start or read_log(base_path, n) is None:
        section(f"5. MATH-500 before training: the first {n} problems, greedy, the book's prompt (as in Lesson 27)")
        evaluate_math500_stream(model, tokenizer, device, math500, out_path=base_path, label="base")

    steps, k, epochs = settings["steps"], settings["rollouts"], settings["inner_epochs"]
    ref_model = None
    if settings["kl"]:
        ref_model, _ = load_base(device)                 # the reference: the base model, frozen
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
    warmup = settings["warmup"]
    section(f"6. GRPO with clipped ratios{' and a warmup' if warmup else ''}: {steps} steps, {epochs} inner "
            f"epoch{'s' if epochs > 1 else ''} of {k} rollouts, up to {settings['max_new_tokens']} tokens (sections "
            "7.3 to 7.5)")
    para(f"Training problems 1 to {steps}, in order, as in Lesson 30, with your grpo_clipped_step: {k * epochs} "
         f"replies a step, all sampled from the model as it was at the step's start "
         f"({'one at a time' if settings['sequential'] else 'side by side'}), then an update on each group of {k} "
         f"that has a signal. clip_eps {settings['clip_eps']:g}, "
         + (f"kl_coeff {settings['kl']:g} (the base model as the reference)" if settings["kl"] else "no KL term")
         + ", temperature 0.8, top-p 0.9, AdamW's lr 1e-5"
         + (f" after a warmup over its first {warmup} updates (from {lr_text(warmup_lr(0, warmup))} up, Lesson 22's)"
            if warmup else " from the first update (no warmup, the book's way)")
         + f", seed {settings['seed']}. Each line: the reward (all {k * epochs} replies), tokens per reply, the "
         "entropy, each group's spread, the mean ratio after an update (- when there was none), and the updates; "
         f"under it, each of the first {SHOW_UPDATES} updates: its learning rate and its group. The loss isn't "
         "shown: with ratios near 1 and advantages that average 0, it stays near 0 whatever happens (the book's note "
         f"in section 7.6). The run is saved every {SAVE_EVERY} steps; Ctrl+C stops it, the model is scored as it "
         "is, and the same command carries on.")
    print()
    csv_log = HERE / "grpo31-metrics.csv"
    if state is None:
        csv_log.unlink(missing_ok=True)                   # a new run: a new log (your first run's was kept)
        SETTINGS_FILE.write_text(json.dumps(settings) + "\n", encoding="utf-8")
    if state is not None:
        trim_csv(csv_log, state["step"])
    progress = Progress(device, state)
    started = time.time()
    how, done, saved = train(model, tokenizer, math_train, device, settings, progress, ref_model, state)
    if how == "out of memory":
        start_again(args, settings, progress, saved)      # doesn't come back: the GPU isn't touched again
    del state, ref_model
    model.zero_grad(set_to_none=True)
    free(device)
    rows = progress.rows
    if not rows:
        raise SystemExit("No training step finished, so there is nothing new to score.")
    print(f"\n  {done} steps, {(time.time() - started) / 60:.1f} min in this run; {sum(r['updates'] for r in rows)} "
          f"updates (up to {epochs} a step).")
    nonfinite = sum(r["nonfinite"] for r in rows)
    if nonfinite:
        print(f"  {nonfinite} update{'s were' if nonfinite > 1 else ' was'} skipped: an infinite or nan gradient.")
    blocks(rows, lesson30_blocks(), first_run())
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
    book_speed = None
    try:                                                  # the book's sampling speed, from its chapter 6 run
        if book_logs is None and (HERE / "book-logs" / BOOK_LOGS["ch06"]).exists():
            book_logs = {"ch06": read_grpo_log(HERE / "book-logs" / BOOK_LOGS["ch06"])}
        book_speed = mean_of(book_logs["ch06"], "tokens_per_sec", 1, 500) if book_logs else None
    except Exception:
        pass
    logs = score_trained(model, tokenizer, device, math500, f"{'+ warmup' if warmup else 'clipped'}, {done} steps",
                         f"clipped{' + warmup' if warmup else ', no warmup'}: {done} steps, {k} x {epochs}")
    what_it_shows(n, rows, logs, settings, book_speed)
    print("\n" + textwrap.fill("Every reply is in lesson31/math500-*.jsonl, every step in grpo31-metrics.csv"
                               + (" (your first run's: grpo31-run1-metrics.csv)" if RUN1_CSV.exists() else "")
                               + ". To score the book's own clipped model on the same problems:", width=100))
    print("  python demo31.py --book   (1.5 GB)")


if __name__ == "__main__":
    main()
