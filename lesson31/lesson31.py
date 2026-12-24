r"""
Lesson 31: keeping GRPO stable: what to watch, clipped ratios, a KL term and a format reward
(Build a Reasoning Model (From Scratch), chapter 7: Improving GRPO for reinforcement learning)

Lesson 30's GRPO took the base model from 3/10 to 6/10 in 50 steps. The book's run went on for 500: it
peaks at step 50 (46.2% on MATH-500), then after about step 250 its average reward falls from about 0.6
to 0.1, and it ends at 33.0%. This chapter adds what keeps a run on track: two numbers to watch (how
spread out the advantages are, and the entropy: how unsure the model is at each token), PPO's clipped
policy ratio, which keeps each update close to the model that sampled the rollouts (the book's run with
it stays between 39% and 46% for all 500 steps), the KL term, which keeps the model near the one
training started from (and why the book's run with it collapsed), and a second reward, for the format.

  1-2.   the advantages' mean and spread                                (compute_advantage_stats)
  3-4.   the entropy: how unsure the model is at each token             (sequence_logprob_and_entropy)
  5-7.   the clipped policy ratio                                       (clipped_policy_loss)
  8.     the KL term                                                    (kl_loss)
  9-10.  the format reward: <think> before </think>                     (reward_format)
  11.    the format reward only for a right answer (exercise 7.2)       (combined_reward)
  12.    the backward pass one rollout at a time, now with the ratio    (backward_clipped_one_at_a_time)
  13.    a training step with two inner epochs                          (grpo_clipped_step)

Run the checker:
    python check31.py
"""
import csv
import math
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson30"))
from lesson30 import (compute_advantages, evaluate_math500_stream, extract_final_candidate,  # noqa: E402,F401
                      generate_text_stream_concat_flex, grade_answer, load_math500_test, load_math_train,
                      load_model_and_tokenizer, pick_device, render_prompt, reward_rlvr, sample_response,
                      save_checkpoint, sequence_logprob)
from lesson28 import KVCache, top_p_filter  # noqa: E402  (lesson30 put lessons 24 to 29 on the path)


# ---------------------------------------------------------------------------
# Exercises 1 and 2: the advantages' mean and spread (section 7.3.1)
# ---------------------------------------------------------------------------
#
#   Two numbers sum up a step's advantages. Their mean is 0 whatever happens, because each reward is
#   measured against the group's mean: it's a check on the code (a mean away from 0 means a bug). Their
#   standard deviation is the informative one. About 1: the rollouts differed, a usable signal. 0: every
#   rollout got the same reward, nothing to learn. Read it with the reward: a reward of 1.0 and a spread
#   of 0 means every answer was right (time for harder problems, or to stop).
#   1. the advantages' mean, as a Python number (.item())
#   2. their standard deviation, as a Python number (std() divides by n - 1, like the book's)

def compute_advantage_stats(rewards_list):
    rewards = torch.tensor(rewards_list)
    advantages = compute_advantages(rewards)            # Lesson 30's: (r - mean) / (std + 1e-4)
    adv_avg = advantages.mean().item()     # answer: 0, a check on the code
    adv_std = advantages.std().item()     # answer: the signal's size
    return advantages, adv_avg, adv_std


# ---------------------------------------------------------------------------
# Exercises 3 and 4: the entropy, how unsure the model is (section 7.3.2)
# ---------------------------------------------------------------------------
#
#   At each position the model gives every token in the vocabulary a probability p. The entropy of
#   those probabilities is minus the sum of p * log p. It's 0 when one token has all the probability,
#   and log(vocabulary size) when every token is equally likely: log(151,936) = 11.93 for Qwen. The
#   book's rule of thumb: 0 to 0.5, one token dominates (the model is sure); 1 to 2, a few tokens share
#   it; far above 2, close to random. Very low for long can mean the model is stuck on one kind of
#   reply; a sudden jump means its replies are turning random (in the book's runs, its score fell too).
#   This is Lesson 30's sequence_logprob, plus the reply's average entropy. The rows of logprobs that
#   predict the reply's tokens are the ones from prompt_len - 1 on (all_answer_logprobs: one row per
#   reply token, one column per vocabulary token). probs = exp(logprobs) turns them back into
#   probabilities.
#   3. each row's entropy: minus the sum of probs * logprobs over the vocabulary (dim=-1)
#   4. the reply's entropy: the mean of the rows' entropies

def sequence_logprob_and_entropy(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    selected = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)
    logp_all_steps = torch.sum(selected[prompt_len - 1:])         # Lesson 30's log-probability

    all_answer_logprobs = logprobs[:-1][prompt_len - 1:]
    if all_answer_logprobs.numel() == 0:                          # no reply tokens: no entropy
        return logp_all_steps, logp_all_steps.new_tensor(0.0)
    all_answer_probs = torch.exp(all_answer_logprobs)
    step_entropy = -torch.sum(all_answer_probs * all_answer_logprobs, dim=-1)     # answer: one per reply token
    entropy_all_steps = torch.mean(step_entropy)     # answer: their average
    return logp_all_steps, entropy_all_steps


# ---------------------------------------------------------------------------
# Exercises 5, 6 and 7: the clipped policy ratio (section 7.4)
# ---------------------------------------------------------------------------
#
#   Lesson 30's loss pushes on every rollout's log-probability by its advantage, however far the last
#   update already moved it. The clipped ratio of PPO (proximal policy optimization; DeepSeek-R1's GRPO
#   uses it) limits that. The ratio says how much likelier a rollout is under the model now than under
#   the model that sampled it, the "old policy": exp(new log-probability - old one). It's 1 until an
#   update. The objective is the ratio times the advantage, but the smaller of two versions: with the
#   ratio, and with the ratio clamped to 1 - clip_eps ... 1 + clip_eps. Once a rollout has moved past
#   the clamp in the direction its advantage asks for, the clamped version is the smaller, and a clamped
#   number has no gradient: that rollout isn't pushed further. The book uses DeepSeek-R1's clip_eps of
#   10, weak clipping (only a ratio above 11 is clamped); PPO's usual is 0.2.
#   5. the ratio: exp of the new log-probabilities minus the old ones (the old ones are fixed numbers:
#      old_logps.detach())
#   6. the ratio clamped to 1 - clip_eps ... 1 + clip_eps (torch.clamp)
#   7. the objective: the smaller of ratio * adv and clipped_ratio * adv, rollout by rollout
#      (torch.minimum)

def clipped_policy_loss(new_logps, old_logps, advantages, clip_eps=10.0):
    adv = advantages.detach()
    ratio = torch.exp(new_logps - old_logps.detach())     # answer: how much likelier now
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)     # answer: kept near 1
    obj = torch.minimum(ratio * adv, clipped_ratio * adv)     # answer: the more careful of the two
    return -obj.mean(), ratio.mean()        # the loss, and the mean ratio (the book's policy_ratio)


# ---------------------------------------------------------------------------
# Exercise 8: the KL term (section 7.5)
# ---------------------------------------------------------------------------
#
#   GRPO's full loss has one more term, which Lesson 30 left out: a penalty for drifting away from a
#   reference model, the one training started from. KL is short for Kullback-Leibler divergence, a
#   measure of how far apart two models' probabilities are. The book's estimate of it: the rollouts'
#   log-probabilities under the model now minus under the reference model, averaged, times a small
#   kl_coeff (0.001 in its run). Keeping the reference model costs another 1.2 GB.
#   The checker shows what this term does on its own, when every rollout gets the same reward and the
#   advantages are all 0.
#   8. kl_coeff times the mean of new_logps minus ref_logps (the reference's are fixed: .detach())

def kl_loss(new_logps, ref_logps, kl_coeff):
    return kl_coeff * torch.mean(new_logps - ref_logps.detach())     # answer: the drift, as a penalty


# ---------------------------------------------------------------------------
# Exercises 9 and 10: the format reward (section 7.6)
# ---------------------------------------------------------------------------
#
#   DeepSeek-R1 had two rewards: one for a right answer, one for the format (its reasoning between
#   <think> and </think>). Qwen's tokenizer has one token for each, 151667 and 151668. The format reward
#   is 1.0 if the reply has a <think> with a </think> after it, else 0.0. Only the reply counts, not
#   the prompt.
#   9. the reply's token ids, as a Python list: token_ids from prompt_len on, then .tolist()
#   10. True if the first <think> comes before the first </think>. A list's .index(x) gives where x
#       first is, and raises ValueError when x isn't there: the except below gives 0.0 then.

THINK_TOKEN_ID, END_THINK_TOKEN_ID = 151667, 151668


def reward_format(token_ids, prompt_len, start_think_id=THINK_TOKEN_ID, end_think_id=END_THINK_TOKEN_ID):
    try:
        gen = token_ids[prompt_len:].tolist()     # answer: the reply only
        return float(gen.index(start_think_id) < gen.index(end_think_id))     # answer: in that order
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# Exercise 11: the format reward only for a right answer (the book's exercise 7.2)
# ---------------------------------------------------------------------------
#
#   The two rewards are added up: right answer (0 or 1) plus format_reward_weight times the format
#   reward. The book's run with them (on the thinking model, which writes <think> already) got better,
#   then worse after about step 100: a wrong answer in the right format scores as much as a right one
#   without it. The book's fix: a conditional reward, the format bonus only when the answer is right.
#   11. conditional: the format reward times the correctness reward (1.0 or 0.0)

def combined_reward(rlvr_reward, format_reward, format_reward_weight=1.0, conditional=False):
    if conditional:
        format_reward = format_reward * rlvr_reward     # answer: nothing for a wrong answer
    return rlvr_reward + format_reward_weight * format_reward


# ---------------------------------------------------------------------------
# Given: the rollouts, sampled side by side (your addition, for speed)
# ---------------------------------------------------------------------------
#
#   Lesson 30's sample_response writes one reply at a time: a forward pass of the whole model for every
#   token, so a GPU mostly waits (the book's logs show its GPU sampling 47 tokens a second; your Mac did
#   about 49). sample_batch writes n replies to the same prompt at once: one forward pass per step for
#   all n, each row with its own draw. The same sampler (temperature, top-p, a draw on the CPU), so the
#   same kind of replies, only other random draws. A reply that has ended is still fed through the
#   model until the last one ends; its extra tokens are thrown away.
#   This is what inference servers such as vLLM do on a large scale: many replies in one batch.

@torch.no_grad()
def sample_batch(model, tokenizer, prompt, device, n, max_new_tokens=512, temperature=0.8, top_p=0.9):
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    cache = KVCache(model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0).repeat(n, 1), cache=cache)[:, -1]     # the prompt, n times
    generated, finished = [[] for _ in range(n)], [False] * n
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature
        probas = top_p_filter(torch.softmax(logits, dim=-1), top_p)
        next_tokens = torch.multinomial(probas.cpu(), num_samples=1)             # one draw per row: (n, 1)
        for row, token_id in enumerate(next_tokens[:, 0].tolist()):
            if not finished[row]:
                generated[row].append(token_id)
                finished[row] = token_id == tokenizer.eos_token_id
        if all(finished):
            break
        if step + 1 < max_new_tokens:
            logits = model(next_tokens.to(device), cache=cache)[:, -1]
    return [(torch.cat([input_ids, torch.tensor(ids, device=device, dtype=input_ids.dtype)]), input_ids.numel(),
             tokenizer.decode(ids)) for ids in generated]


def sample_rollouts(model, tokenizer, example, device, n, max_new_tokens=512, temperature=0.8, top_p=0.9,
                    batched=True, ref_model=None):
    """n replies to one problem, each with its reward, and what the old policy needs: the log-probability
    under the model as it is now, the entropy, and (with a reference model) the reference's log-probability."""
    prompt = render_prompt(example["problem"])
    if batched:
        replies = sample_batch(model, tokenizer, prompt, device, n, max_new_tokens, temperature, top_p)
    else:                                                           # the book's way, one at a time
        replies = [sample_response(model, tokenizer, prompt, device, max_new_tokens, temperature, top_p)
                   for _ in range(n)]
    out = {"rollouts": [], "rewards": [], "samples": [], "old_logps": [], "entropies": [], "ref_logps": []}
    for token_ids, prompt_len, text in replies:
        with torch.no_grad():
            old_logp, entropy = sequence_logprob_and_entropy(model, token_ids, prompt_len)
            if ref_model is not None:
                out["ref_logps"].append(sequence_logprob(ref_model, token_ids, prompt_len).item())
        reward = reward_rlvr(text, example["answer"])
        out["rollouts"].append((token_ids, prompt_len))
        out["rewards"].append(reward)
        out["old_logps"].append(old_logp.item())
        out["entropies"].append(entropy.item())
        out["samples"].append({"text": text, "reward": reward, "gen_len": token_ids.numel() - prompt_len})
    return out


# ---------------------------------------------------------------------------
# Exercise 12: the backward pass one rollout at a time, now with the ratio
# ---------------------------------------------------------------------------
#
#   Lesson 30's memory saver still works: the clipped loss (and the KL term) is a mean over the
#   rollouts, one term each, so each rollout's term can go through backward() on its own. Each term is
#   the loss of that one rollout (clipped_policy_loss on a 1-element tensor, plus its KL term) over the
#   number of rollouts. A rollout with advantage 0 adds nothing, unless there's a KL term: that one
#   pushes even when the advantages are all 0.
#   12. this rollout's term: its loss, over the number of rollouts

def backward_clipped_one_at_a_time(model, rollouts, old_logps, advantages, clip_eps=10.0, ref_logps=None,
                                   kl_coeff=0.0):
    """loss.backward() for the clipped loss (plus the KL term), one rollout at a time. Returns the loss, and
    each rollout's ratio and whether it was clipped (None for a rollout that was skipped)."""
    total, ratios, clipped = 0.0, [], []
    for i, (token_ids, prompt_len) in enumerate(rollouts):
        if advantages[i].item() == 0.0 and not kl_coeff:
            ratios.append(None)
            clipped.append(None)
            continue
        new_logp = sequence_logprob(model, token_ids, prompt_len).reshape(1)
        loss, ratio = clipped_policy_loss(new_logp, old_logps[i:i + 1], advantages[i:i + 1], clip_eps)
        if kl_coeff:
            loss = loss + kl_loss(new_logp, ref_logps[i:i + 1], kl_coeff)
        loss = loss / len(rollouts)     # answer: one term of the mean
        loss.backward()                         # adds this rollout's gradient; its activations go
        total += loss.item()
        r, a = ratio.item(), advantages[i].item()
        ratios.append(r)
        clipped.append((a > 0 and r > 1 + clip_eps) or (a < 0 and r < 1 - clip_eps))     # no push left
    return total, ratios, clipped


# ---------------------------------------------------------------------------
# Exercise 13: a training step with two inner epochs (sections 7.4.2 and 7.5.2)
# ---------------------------------------------------------------------------
#
#   The book's training step: a copy of the model at the start of the step is the old policy. Then
#   twice (inner_epochs=2), it samples num_rollouts replies from the copy, and updates the model on
#   them. The first update starts from the copy's own weights, so its ratios are all 1: Lesson 30's
#   update. The second comes after one update, so its ratios aren't, and the clipping can act.
#   The copy is only needed for two things: sampling, and the old log-probabilities. Both can be done
#   before the first update, for every inner epoch at once. So this step samples all the replies first,
#   then updates on them one group at a time: the book's algorithm (sampled one at a time on the CPU, the
#   very same tokens as its code), without a 1.2 GB copy, and the replies can be sampled side by side.
#   A group whose rewards are all the same has advantages of 0, and is skipped, as in Lesson 30. With a
#   KL term it isn't: that term has a gradient of its own. (A group skipped after an update still gets
#   its ratios measured, the book's policy_ratio: how far that update moved the model.)
#   13. skip the group: all its advantages are 0, and there's no KL term (kl_coeff is 0)

def grpo_clipped_step(model, optimizer, tokenizer, example, device, num_rollouts=4, inner_epochs=2,
                      max_new_tokens=512, temperature=0.8, top_p=0.9, clip_eps=10.0, ref_model=None, kl_coeff=0.0,
                      batched=True):
    was_training = model.training
    model.eval()
    out = sample_rollouts(model, tokenizer, example, device, num_rollouts * inner_epochs, max_new_tokens,
                          temperature, top_p, batched, ref_model if kl_coeff else None)
    if was_training:
        model.train()
    stats = {"rewards": out["rewards"], "samples": out["samples"], "entropies": out["entropies"], "groups": [],
             "loss": 0.0, "updates": 0, "skipped_nonfinite": 0}
    for g in range(inner_epochs):
        part = slice(g * num_rollouts, (g + 1) * num_rollouts)
        advantages, adv_avg, adv_std = compute_advantage_stats(out["rewards"][part])
        advantages = advantages.to(device)
        group = {"rewards": out["rewards"][part], "advantages": advantages.tolist(), "adv_avg": adv_avg,
                 "adv_std": adv_std, "updated": False, "after_update": stats["updates"] > 0, "ratios": [],
                 "clipped": []}
        stats["groups"].append(group)
        if torch.all(advantages == 0) and not kl_coeff:     # answer: no signal, no KL: no update
            if group["after_update"]:
                with torch.no_grad():
                    changes = [sequence_logprob(model, ids, n).item() - old for (ids, n), old
                               in zip(out["rollouts"][part], out["old_logps"][part])]
                group["ratios"] = [math.exp(c) if c < 700 else math.inf for c in changes]
            continue
        optimizer.zero_grad()
        old = torch.tensor(out["old_logps"][part], device=device)
        ref = torch.tensor(out["ref_logps"][part], device=device) if kl_coeff else None
        loss, ratios, clipped = backward_clipped_one_at_a_time(model, out["rollouts"][part], old, advantages,
                                                               clip_eps, ref, kl_coeff)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):            # a safety net the book's script doesn't have: a ratio past
            optimizer.zero_grad()               # e^88 is infinite in float32, and so would be the update
            stats["skipped_nonfinite"] += 1
            continue
        optimizer.step()
        group.update(loss=loss, ratios=ratios, clipped=clipped, updated=True)
        stats["loss"] = loss
        stats["updates"] += 1
    moved = [r for group in stats["groups"] if group["after_update"] for r in group["ratios"] if r is not None]
    stats["policy_ratio"] = sum(moved) / len(moved) if moved else None      # only after an update: else it's 1
    return stats


# ---------------------------------------------------------------------------
# Given: the training loop, the book's logs, and its log files' format
# ---------------------------------------------------------------------------
#
#   The book's loop (its 7_4_plus_clip_ratio.py and 7_5_plus_kl.py scripts) with your step: AdamW at
#   lr 1e-5, one training problem per step, in order, a CSV row per step with the new numbers.

CSV_COLUMNS = ["step", "total_steps", "loss", "reward_avg", "tokens_per_sec", "avg_response_len", "adv_avg",
               "adv_std", "entropy_avg", "policy_ratio", "updates", "seconds"]


def step_metrics(stats, seconds):
    """A step's numbers, as in the book's logs (averaged over every rollout of the step)."""
    groups, samples = stats["groups"], stats["samples"]
    tokens = sum(s["gen_len"] for s in samples)
    return {"loss": stats["loss"], "reward_avg": sum(stats["rewards"]) / len(stats["rewards"]),
            "tokens_per_sec": tokens / seconds if seconds > 0 else 0.0, "avg_response_len": tokens / len(samples),
            "adv_avg": sum(g["adv_avg"] for g in groups) / len(groups),
            "adv_std": sum(g["adv_std"] for g in groups) / len(groups),
            "entropy_avg": sum(stats["entropies"]) / len(stats["entropies"]),
            "policy_ratio": stats["policy_ratio"], "updates": stats["updates"], "seconds": seconds}


def append_csv_metrics(csv_log_path, step_idx, total_steps, metrics):
    csv_log_path = Path(csv_log_path)
    if not csv_log_path.exists():
        csv_log_path.write_text(",".join(CSV_COLUMNS) + "\n", encoding="utf-8")
    values = [str(step_idx), str(total_steps)]
    for name in CSV_COLUMNS[2:]:
        value = metrics[name]
        values.append("" if value is None else str(value) if name == "updates" else f"{value:.6f}")
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(",".join(values) + "\n")


def train_rlvr_grpo_clipped(model, tokenizer, math_data, device, steps=None, num_rollouts=4, inner_epochs=2,
                            max_new_tokens=512, temperature=0.8, top_p=0.9, lr=1e-5, clip_eps=10.0, ref_model=None,
                            kl_coeff=0.0, batched=True, checkpoint_every=50, checkpoint_dir=".", csv_log_path=None,
                            after_step=None):
    """after_step(step, steps, stats, seconds), if given, prints each step instead of the book's line."""
    if steps is None:
        steps = len(math_data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    if csv_log_path is None:
        csv_log_path = f"train_rlvr_grpo_clipped_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    current_step = 0
    try:
        for step in range(steps):
            current_step = step + 1
            start = time.time()
            stats = grpo_clipped_step(model, optimizer, tokenizer, math_data[step % len(math_data)], device,
                                      num_rollouts, inner_epochs, max_new_tokens, temperature, top_p, clip_eps,
                                      ref_model, kl_coeff, batched)
            seconds = time.time() - start
            metrics = step_metrics(stats, seconds)
            append_csv_metrics(csv_log_path, current_step, steps, metrics)
            if after_step is not None:
                after_step(current_step, steps, stats, seconds)
            else:
                m = metrics
                ratio = "-" if m["policy_ratio"] is None else f"{m['policy_ratio']:.2f}"
                print(f"[Step {current_step}/{steps}] loss={m['loss']:.2f} reward_avg={m['reward_avg']:.3f} "
                      f"avg_resp_len={m['avg_response_len']:.1f} adv_std={m['adv_std']:.2f} "
                      f"entropy_avg={m['entropy_avg']:.2f} policy_ratio={ratio}")
            if checkpoint_every and current_step % checkpoint_every == 0:
                print(f"Saved checkpoint to {save_checkpoint(model, checkpoint_dir, current_step)}")
    except KeyboardInterrupt:
        ckpt_path = save_checkpoint(model, checkpoint_dir, max(1, current_step), suffix="interrupt")
        print(f"\nKeyboardInterrupt. Saved checkpoint to {ckpt_path}")
    return model


BOOK_RAW = "https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/refs/heads/main/"


def download_from_github(rel_path, out):
    """The book's helper (section 7.2.1), with urllib: a file from the book's repository, downloaded once."""
    out = Path(out)
    if not out.exists():
        part = out.with_name(out.name + ".part")
        urllib.request.urlretrieve(BOOK_RAW + rel_path, part)
        part.rename(out)
    return out


def read_grpo_log(csv_path):
    """A training log's rows as dicts of numbers (None for an empty cell), by step. A step logged twice (a run
    that was started again) keeps its last row."""
    rows = {}
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("step"):
                rows[int(row["step"])] = {k: (float(v) if v not in ("", None) else None) for k, v in row.items()}
    return [rows[step] for step in sorted(rows)]


def entropy_of_uniform(vocab_size):
    """The highest entropy there is: every one of vocab_size tokens equally likely."""
    return math.log(vocab_size)
