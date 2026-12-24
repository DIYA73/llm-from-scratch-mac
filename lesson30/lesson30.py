r"""
Lesson 30: training the base model to reason, with reinforcement learning (GRPO)
(Build a Reasoning Model (From Scratch), chapter 6: Training reasoning models with reinforcement learning)

Lessons 28 and 29 made Qwen3 0.6B Base better without changing a weight. This lesson changes the
weights. For each training problem the model writes a few replies (rollouts), your Lesson 27
grader marks each one right or wrong (the reward), and the weights move so that the replies that
beat their group's average become more likely, and the rest less likely. The model never sees a
solution: only whether its own answers were right. That's reinforcement learning with verifiable
rewards (RLVR). Its algorithm here is GRPO (group relative policy optimization, from DeepSeekMath;
DeepSeek-R1 was trained with it). The book's 50 steps with 8 rollouts each take the base model
from 15.2% to 47.4% on MATH-500, close to the thinking model's 48.2%.

  1.    the reward: 1 for a right answer in a box, else 0                   (reward_rlvr)
  2.    the advantages: each reward against the others in its group         (compute_advantages)
  3-4.  a rollout's log-probability: a sum over its tokens, with gradients  (sequence_logprob)
  5.    the GRPO loss                                                       (grpo_loss)
  6.    the backward pass one rollout at a time: the same gradients in      (backward_one_at_a_time)
        about half the memory (your addition, for a 16 GB Mac)
  7-9.  a training step: skipped when no reply beat another, then clipping  (grpo_step)
        and the update

Run the checker (no download):
    python check30.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson29"))
from lesson29 import (avg_logprob_answer, extract_final_candidate, grade_answer, load_math500_test,  # noqa: E402,F401
                      generate_text_stream_concat_flex, load_model_and_tokenizer, pick_device, render_prompt)
from lesson28 import KVCache, top_p_filter  # noqa: E402  (lesson29 put lessons 24 to 28 on the path)
from lesson27 import evaluate_math500_stream  # noqa: E402,F401  (greedy, the book's chapter 3 score)


# ---------------------------------------------------------------------------
# Exercise 1: the reward
# ---------------------------------------------------------------------------
#
#   RLVR's reward isn't another model's opinion: it's a check, your Lesson 27 grader. 1.0 for a
#   right answer, 0.0 for a wrong one. Only an answer in a box counts, so the reward teaches the
#   format too: "The final answer is 83" gets 0, though 83 is right.
#   1. the answer in the box and nothing else: extract_final_candidate with fallback=None (no last
#      number, no whole reply). Without a box it gives "".

def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(answer_text, fallback=None)
    if not extracted:
        return 0.0
    return float(grade_answer(extracted, ground_truth))


# ---------------------------------------------------------------------------
# Exercise 2: the advantages, the "group relative" in GRPO
# ---------------------------------------------------------------------------
#
#   A reward of 1 says a reply was right, not whether it was better than the model's usual. GRPO
#   compares each reply with the others to the same problem: the group's mean reward is the
#   baseline, and its standard deviation the unit. Above the mean, an advantage above 0: that reply
#   is made more likely. Below, less likely. When every reply gets the same reward, every advantage
#   is 0, and there's nothing to learn from that problem (the book's exercise 6.2).
#   2. (rewards - their mean) / (their standard deviation + 1e-4). rewards.std() divides by n - 1,
#      like the book's; the 1e-4 makes a group of equal rewards (std 0) give 0, not 0 / 0.

def compute_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


# ---------------------------------------------------------------------------
# Given: one rollout
# ---------------------------------------------------------------------------
#
#   One sampled reply: your Lesson 28 sampler (temperature, top-p, a draw on the CPU, the KV cache),
#   collecting the token ids instead of streaming text. Two things are new, both for training:
#   - it returns the ids of the whole text (prompt and reply) and the prompt's length, so that the
#     log-probability below can find where the reply starts;
#   - @torch.no_grad(), not @torch.inference_mode(). Sampling needs no gradients, but the ids go
#     through the model again, with gradients, and tensors made in inference mode can't.
#   The reply's last token is the end-of-text token. It counts in the reply's log-probability, so
#   the model also learns when to stop.

@torch.no_grad()
def sample_response(model, tokenizer, prompt, device, max_new_tokens=512, temperature=0.8, top_p=0.9):
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    cache = KVCache(model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]
    generated = []
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature
        probas = torch.softmax(logits, dim=-1)
        probas = top_p_filter(probas, top_p)
        next_token = torch.multinomial(probas.cpu(), num_samples=1).to(device)
        token_id = next_token.item()
        generated.append(token_id)
        if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
            break
        if step + 1 < max_new_tokens:                    # the last token needs no forward pass
            logits = model(next_token, cache=cache)[:, -1]
    full_token_ids = torch.cat([input_ids, torch.tensor(generated, device=device, dtype=input_ids.dtype)])
    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)


# ---------------------------------------------------------------------------
# Exercises 3 and 4: a rollout's log-probability, with gradients
# ---------------------------------------------------------------------------
#
#   Lesson 29's avg_logprob_answer, with two changes. It keeps the gradients (no inference mode,
#   no .item()), because the training step pushes on this number. And it adds the reply's
#   log-probabilities up instead of averaging them. One reward goes with the whole reply, so it's
#   the whole reply's probability that should move; an average would push a 500-token reply no
#   harder than a 5-token one. A sum also prefers the shorter of two equally right replies.
#   logprobs[t] holds the model's guess for token t + 1. torch.gather picks one column per row:
#   logprobs[:-1].gather(1, index) takes, from row t, the column index[t, 0].
#   3. the index: each position's next token, as a column (token_ids[1:], then .unsqueeze(-1))
#   4. selected[t] is now the log-probability of token t + 1. Add up the reply's tokens only: the
#      prompt's last position, prompt_len - 1, predicts the reply's first token.

def sequence_logprob(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    selected = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)
    return torch.sum(selected[prompt_len - 1:])


# ---------------------------------------------------------------------------
# Exercise 5: the GRPO loss
# ---------------------------------------------------------------------------
#
#   GRPO wants a high A_1 * logp_1 + ... + A_n * logp_n: replies with a positive advantage likely,
#   those with a negative one unlikely. Optimizers make a loss smaller, so the loss is minus that,
#   averaged over the n rollouts. The advantages are fixed numbers, worked out from the rewards:
#   .detach() keeps any gradient out of them, so it all goes into the log-probabilities.
#   5. minus the mean of the (detached) advantages times the log-probabilities

def grpo_loss(advantages, logps):
    return -(advantages.detach() * logps).mean()


# ---------------------------------------------------------------------------
# Given: the book's GRPO loss for one problem
# ---------------------------------------------------------------------------
#
#   Stage 1, the rollouts; stage 2, their rewards; stage 3, the advantages; stage 4, the
#   log-probabilities; stage 5, the loss: the book's compute_grpo_loss, from your functions.

def sample_rollouts(model, tokenizer, example, device, num_rollouts, max_new_tokens=512, temperature=0.8,
                    top_p=0.9):
    """Stages 1 and 2: num_rollouts replies to one problem, each with its reward."""
    prompt = render_prompt(example["problem"])
    was_training = model.training
    model.eval()
    rollouts, rewards, samples = [], [], []
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_response(model, tokenizer, prompt, device, max_new_tokens,
                                                      temperature, top_p)
        reward = reward_rlvr(text, example["answer"])
        rollouts.append((token_ids, prompt_len))
        rewards.append(reward)
        samples.append({"text": text, "reward": reward, "gen_len": token_ids.numel() - prompt_len})
    if was_training:
        model.train()
    return rollouts, rewards, samples


def compute_grpo_loss(model, tokenizer, example, device, num_rollouts=2, max_new_tokens=256, temperature=0.8,
                      top_p=0.9):
    assert num_rollouts >= 2
    rollouts, rewards, samples = sample_rollouts(model, tokenizer, example, device, num_rollouts,
                                                 max_new_tokens, temperature, top_p)
    advantages = compute_advantages(torch.tensor(rewards, device=device))
    logps = torch.stack([sequence_logprob(model, token_ids, prompt_len) for token_ids, prompt_len in rollouts])
    loss = grpo_loss(advantages, logps)
    return {"loss": loss.item(), "pg_loss": loss.item(), "rewards": rewards,
            "advantages": advantages.detach().cpu().tolist(), "samples": samples, "loss_tensor": loss}


# ---------------------------------------------------------------------------
# Exercise 6: the backward pass, one rollout at a time (your addition, for a 16 GB Mac)
# ---------------------------------------------------------------------------
#
#   The book's loss.backward() needs every rollout's forward pass at once: each log-probability
#   keeps its activations until the backward pass. For Qwen3 0.6B that's about 2.3 GB for a
#   600-token rollout, 9 GB for 4 of them, on top of 4.8 GB for the weights, their gradients and
#   AdamW's two running averages. Too much for 16 GB.
#   But the loss is an average, -(A_1 * logp_1 + ... + A_n * logp_n) / n, one term per rollout,
#   so its gradient is the sum of the terms' gradients. And backward() adds to .grad instead of
#   replacing it. So: one term's forward pass, its backward(), and its activations are freed
#   before the next rollout's forward pass. The same gradients (up to rounding), with one
#   rollout's activations in memory at a time. A rollout whose advantage is 0 adds nothing.
#   6. this rollout's term: minus its advantage times its log-probability, over the number of
#      rollouts

def backward_one_at_a_time(model, rollouts, advantages):
    """loss.backward() for grpo_loss(advantages, logps), one rollout at a time. Returns the loss."""
    total = 0.0
    for (token_ids, prompt_len), advantage in zip(rollouts, advantages.tolist()):
        if advantage == 0.0:
            continue
        logp = sequence_logprob(model, token_ids, prompt_len)
        loss = -(advantage * logp) / len(rollouts)
        loss.backward()                  # adds this rollout's gradient; its activations go
        total += loss.item()
    return total


# ---------------------------------------------------------------------------
# Exercises 7, 8 and 9: one training step
# ---------------------------------------------------------------------------
#
#   The book's training step on one problem, with the backward pass above. When every rollout
#   got the same reward, the loss and its gradient are 0: nothing to learn. The book's script
#   skips such steps (its --skip-zero-advantage-updates), which also saves their forward and
#   backward passes. Otherwise Lesson 22's gradient clipping (a sum over 500 tokens can have a big
#   gradient), then AdamW moves the weights.
#   7. no reply beat another: are all the advantages 0? (torch.all of a comparison)
#   8. clip the gradients to a total norm of 1.0, the book's: torch.nn.utils.clip_grad_norm_ with
#      model.parameters()
#   9. the update

def grpo_step(model, optimizer, tokenizer, example, device, num_rollouts=4, max_new_tokens=512, temperature=0.8,
              top_p=0.9):
    rollouts, rewards, samples = sample_rollouts(model, tokenizer, example, device, num_rollouts,
                                                 max_new_tokens, temperature, top_p)
    advantages = compute_advantages(torch.tensor(rewards, device=device))
    stats = {"loss": 0.0, "rewards": rewards, "advantages": advantages.tolist(), "samples": samples,
             "updated": False}
    if torch.all(advantages == 0):
        return stats
    optimizer.zero_grad()
    stats["loss"] = backward_one_at_a_time(model, rollouts, advantages)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    stats["updated"] = True
    return stats


# ---------------------------------------------------------------------------
# Given: the book's training loop, and its training problems
# ---------------------------------------------------------------------------
#
#   AdamW at lr 1e-5, one training problem per step, in order. A CSV row per step, a few replies
#   every 10 steps, a checkpoint every checkpoint_every steps, and one when you press Ctrl+C.

MATH_TRAIN_URL = ("https://raw.githubusercontent.com/rasbt/math_full_minus_math500/refs/heads/main/"
                  "math_full_minus_math500.json")


def load_math_train(local_path=Path(__file__).resolve().parent / "math_train.json"):
    """MATH's 12,000 problems that aren't in MATH-500 (the book's copy, 11 MB, downloaded once)."""
    local_path = Path(local_path)
    if not local_path.exists():
        part = local_path.with_suffix(".part")
        urllib.request.urlretrieve(MATH_TRAIN_URL, part)
        part.rename(local_path)
    return json.loads(local_path.read_text(encoding="utf-8"))


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    ckpt_path = checkpoint_dir / f"qwen3-0.6B-rlvr-grpo-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def append_csv_metrics(csv_log_path, step_idx, total_steps, loss, reward_avg, avg_response_len, seconds):
    if not csv_log_path.exists():
        csv_log_path.write_text("step,total_steps,loss,reward_avg,avg_response_len,seconds\n", encoding="utf-8")
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(f"{step_idx},{total_steps},{loss:.6f},{reward_avg:.6f},{avg_response_len:.6f},{seconds:.3f}\n")


def train_rlvr_grpo(model, tokenizer, math_data, device, steps=None, num_rollouts=4, max_new_tokens=512,
                    temperature=0.8, top_p=0.9, lr=1e-5, checkpoint_every=50, checkpoint_dir=".", csv_log_path=None,
                    after_step=None):
    """after_step(step, steps, stats, seconds), if given, prints each step instead of the book's line."""
    if steps is None:
        steps = len(math_data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    current_step = 0
    if csv_log_path is None:
        csv_log_path = f"train_rlvr_grpo_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_log_path = Path(csv_log_path)
    try:
        for step in range(steps):
            current_step = step + 1
            example = math_data[step % len(math_data)]
            start = time.time()
            stats = grpo_step(model, optimizer, tokenizer, example, device, num_rollouts, max_new_tokens,
                              temperature, top_p)
            seconds = time.time() - start
            reward_avg = sum(stats["rewards"]) / len(stats["rewards"])
            avg_response_len = sum(sample["gen_len"] for sample in stats["samples"]) / len(stats["samples"])
            append_csv_metrics(csv_log_path, current_step, steps, stats["loss"], reward_avg, avg_response_len,
                               seconds)
            if after_step is not None:
                after_step(current_step, steps, stats, seconds)
            else:
                print(f"[Step {current_step}/{steps}] loss={stats['loss']:.4f} reward_avg={reward_avg:.3f} "
                      f"avg_resp_len={avg_response_len:.1f}")
                if current_step % 10 == 0:
                    print(f"[Step {current_step}] sample outputs")
                    for i, sample in enumerate(stats["samples"][:3]):
                        text = sample["text"].replace("\n", "\\n")
                        print(f"  {i + 1}) reward={sample['reward']:.3f} len={sample['gen_len']}: {text}")
                    print()
            if checkpoint_every and current_step % checkpoint_every == 0:
                ckpt_path = save_checkpoint(model, checkpoint_dir, current_step)
                print(f"Saved checkpoint to {ckpt_path}")
    except KeyboardInterrupt:
        ckpt_path = save_checkpoint(model, checkpoint_dir, max(1, current_step), suffix="interrupt")
        print(f"\nKeyboardInterrupt. Saved checkpoint to {ckpt_path}")
    return model
