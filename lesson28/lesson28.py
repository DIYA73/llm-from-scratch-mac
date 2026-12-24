r"""
Lesson 28: better answers without training: inference-time scaling
(Build a Reasoning Model (From Scratch), chapter 4: Improving reasoning with inference-time scaling)

In Lesson 27, Qwen3 0.6B Base got 3 of the first 10 MATH-500 problems right, and the thinking model
7. This lesson makes the base model better without changing a single weight: it spends more
compute while it answers. Three ways, from the book's chapter 4:

  - chain-of-thought prompting: ask for the steps ("Explain step by step."). On all 500 problems
    the book's base model goes from 15.2% to 40.6%.
  - sampling: draw each next token at random, in proportion to its probability, instead of always
    taking the likeliest one (temperature, top-p). Then every reply can be different.
  - self-consistency: sample several replies and take the answer most of them give. With 5
    replies and the steps, 48.0%: about as good as the thinking model's 48.2%.

  1.    temperature: sharper or flatter probabilities                      (scale_logits_by_temperature)
  2-4.  top-p: the likeliest tokens that together hold p of the probability (top_p_filter)
  5-6.  sampling, with the KV cache                                        (generate_text_top_p_stream_cache)
  7-8.  the vote                                                           (self_consistency_vote)
  9.    a vote on values, with your Lesson 27 grader                       (vote_by_value)
  10.   a score on MATH-500 with votes, and what a tie does                (evaluate_math500_stream)

Run the checker (no download):
    python check28.py
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson27"))
from lesson27 import (BASE_REPO, REASONING_REPO, Printer, extract_final_candidate, grade_answer,  # noqa: E402,F401
                      load_math500_test, load_model_and_tokenizer, pick_device, render_prompt)
from lesson25 import KVCache  # noqa: E402  (lesson27 put lessons 24 and 25 on the path)

CHAIN_OF_THOUGHT = " \n\nExplain step by step."     # the book's prompt suffix (its section 4.3)


# ---------------------------------------------------------------------------
# Exercise 1: temperature
# ---------------------------------------------------------------------------
#
#   Greedy decoding always takes the likeliest token, so a prompt always gets the same reply.
#   Sampling draws the next token at random, each with its probability. The temperature reshapes
#   those probabilities first: the logits are divided by it before the softmax. Below 1 the gaps
#   between the logits grow (sharper: the likeliest tokens win even more often); above 1 they
#   shrink (flatter: unlikely tokens get drawn too).
#   1. the logits, divided by the temperature

def scale_logits_by_temperature(logits, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return logits / temperature


# ---------------------------------------------------------------------------
# Exercises 2 to 4: top-p, the likeliest tokens that hold p of the probability
# ---------------------------------------------------------------------------
#
#   Even sharp probabilities leave thousands of unlikely tokens, and one bad draw can derail a
#   whole reply. Top-p (nucleus) sampling keeps the likeliest tokens until they hold p of the
#   probability, drops the rest, and rescales what's left to sum to 1. A token stays when the
#   tokens in front of it hold less than p: with [0.5, 0.41, 0.09] and p = 0.9, the 0.5 stays (none
#   in front), the 0.41 stays (0.5 in front), and the 0.09 goes (0.91 in front).
#   2. the probability in front of each token: the cumulative sum, without the token's own
#   3. scatter puts each kept probability back at its token's place in the vocabulary: which tensor
#      says where torch.sort took each one from?
#   4. the kept probabilities, rescaled to sum to 1

def top_p_filter(probas, top_p):
    if top_p is None or top_p >= 1.0:
        return probas
    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)
    cumprobas = torch.cumsum(sorted_probas, dim=1)
    prefix = cumprobas - sorted_probas                                     # what the tokens in front of each one hold
    keep = prefix < top_p
    keep[:, 0] = True                                 # always keep the likeliest token
    kept_sorted = torch.where(keep, sorted_probas, torch.zeros_like(sorted_probas))
    filtered = torch.zeros_like(probas).scatter(1, sorted_idx, kept_sorted)
    denom = torch.sum(filtered, dim=1, keepdim=True).clamp_min(1e-12)
    return filtered / denom


# ---------------------------------------------------------------------------
# Exercises 5 and 6: sampling, with the KV cache
# ---------------------------------------------------------------------------
#
#   Your Lesson 25 generator, with a choice at every step: temperature 0 is greedy, as before; any
#   other temperature samples. torch.multinomial draws an index at random, each with its
#   probability. The book draws on the CPU, so a seed gives the same draws on any device.
#   5. the scaled logits into probabilities that sum to 1
#   6. one token drawn from the (filtered) probabilities: torch.multinomial on probas.cpu(), with
#      num_samples=1 (the .to(orig_device) after it moves the token back to the model's device)

@torch.inference_mode()
def generate_text_top_p_stream_cache(model, token_ids, max_new_tokens, eos_token_id=None, temperature=0.0,
                                     top_p=None):
    model.eval()
    cache = KVCache(model.cfg["n_layers"])
    model.reset_kv_cache()
    out = model(token_ids, cache=cache)[:, -1]
    orig_device = token_ids.device
    for step in range(max_new_tokens):
        if temperature is None or temperature == 0.0:
            next_token = torch.argmax(out, dim=-1, keepdim=True)          # greedy
        else:
            logits = scale_logits_by_temperature(out, temperature)
            probas = torch.softmax(logits, dim=-1)
            probas = top_p_filter(probas, top_p)
            next_token = torch.multinomial(probas.cpu(), num_samples=1).to(orig_device)
        if eos_token_id is not None and torch.all(next_token == eos_token_id):
            break
        yield next_token
        if step + 1 < max_new_tokens:                  # the last token needs no forward pass
            out = model(next_token, cache=cache)[:, -1]


def generate_text_stream_concat_flex(model, tokenizer, prompt, device, max_new_tokens, verbose=False,
                                     **generate_kwargs):
    """Lesson 27's reply-as-text, with the sampler above: pass temperature=... and top_p=..."""
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
    printer = Printer(tokenizer) if verbose else None
    generated_ids = []
    for token in generate_text_top_p_stream_cache(model, input_ids, max_new_tokens,
                                                  eos_token_id=tokenizer.eos_token_id, **generate_kwargs):
        generated_ids.append(token.item())
        if printer:
            printer.add(generated_ids[-1])
    if printer:
        printer.finish()
        print()
    return tokenizer.decode(generated_ids)


# ---------------------------------------------------------------------------
# Exercises 7 and 8: self-consistency, a vote over sampled replies
# ---------------------------------------------------------------------------
#
#   Sample several replies, take each one's answer (Lesson 27's extract_final_candidate), and keep
#   the answer that comes up most often. Wrong replies go wrong in many different ways, but right
#   ones tend to agree, so the most common answer is right more often than a single reply.
#   (Wang et al., 2022: "Self-Consistency Improves Chain of Thought Reasoning in Language Models".)
#   Each sample gets its own seed, seed + i + 1, so a run can be repeated exactly.
#   7. early stop (the book's exercise 4.4): an answer with more than half of all the votes can't
#      be caught up, so the rest of the samples can't change the result
#   8. counts.most_common() lists (answer, votes), most votes first. Which answers share the top
#      count? (more than one is a tie)

def self_consistency_vote(model, tokenizer, prompt, device, num_samples=10, temperature=0.8, top_p=0.9,
                          max_new_tokens=2048, show_progress=True, show_long_answer=False, seed=None,
                          early_stop=False):
    full_answers, short_answers = [], []
    counts = Counter()
    groups = {}
    majority_winners, final_answer = [], None
    for i in range(num_samples):
        if seed is not None:
            torch.manual_seed(seed + i + 1)
        answer = generate_text_stream_concat_flex(model, tokenizer, prompt, device, max_new_tokens,
                                                  verbose=show_long_answer, temperature=temperature,
                                                  top_p=top_p)
        short = extract_final_candidate(answer, fallback="number_then_full")
        full_answers.append(answer)
        short_answers.append(short)
        counts[short] += 1
        groups.setdefault(short, []).append(i)
        if show_progress:
            print(f"[Sample {i + 1}/{num_samples}] → {short[:60]!r}" + ("…" if len(short) > 60 else ""))
        if early_stop and counts[short] > num_samples / 2:
            majority_winners, final_answer = [short], short
            break
    if final_answer is None:
        mc = counts.most_common()
        if mc:
            top_freq = mc[0][1]
            majority_winners = [s for s, f in mc if f == top_freq]
            final_answer = mc[0][0] if len(majority_winners) == 1 else None     # a tie: no single winner
    return {"full_answers": full_answers, "short_answers": short_answers, "counts": dict(counts),
            "groups": groups, "majority_winners": majority_winners, "final_answer": final_answer}


# ---------------------------------------------------------------------------
# Exercise 9: a vote on values, with your Lesson 27 grader
# ---------------------------------------------------------------------------
#
#   The book's vote compares answers as text, so \frac{14}{3}, \dfrac{14}{3} and 14/3 are three
#   different answers with one vote each. This vote counts the answers your grade_answer calls
#   equal as one group. (It's this lesson's own addition: the book's numbers use the vote above.)
#   9. is this answer the same value as the group's first answer?

def vote_by_value(short_answers):
    """The answer with the most votes when equal values vote together; a tie: the first one."""
    groups = []                                       # [an answer, its votes], in order of first appearance
    for answer in short_answers:
        for group in groups:
            if grade_answer(answer, group[0]):
                group[1] += 1
                break
        else:                                         # for...else: the loop ended without a break
            groups.append([answer, 1])
    if not groups:
        return None
    top = max(votes for _, votes in groups)
    return next(answer for answer, votes in groups if votes == top)


# ---------------------------------------------------------------------------
# Given: one word, many draws (for the demo's first section)
# ---------------------------------------------------------------------------

def count_draws(probas, num_draws=1000, seed=123):
    """The book's count_samples: draw num_draws tokens (with replacement) and count each one."""
    torch.manual_seed(seed)
    draws = torch.multinomial(probas.cpu(), num_samples=num_draws, replacement=True)
    return Counter(draws[0].tolist())


# ---------------------------------------------------------------------------
# Exercise 10: a score on MATH-500, with votes
# ---------------------------------------------------------------------------
#
#   Lesson 27's evaluation, with self_consistency_vote in place of a single reply. One sample at
#   temperature 0 is plain greedy decoding, so one function scores every method in the chapter.
#   When the vote ties, the book takes the tied answer that came first.
#   10. the first of the tied answers (majority_winners keeps them in order of first appearance)

def evaluate_math500_stream(model, tokenizer, device, math_data, out_path=None, max_new_tokens=2048,
                            prompt_suffix="", temperature=0.0, top_p=None, num_samples=1, seed=None,
                            early_stop=False, label="MATH-500"):
    if out_path is None:
        out_path = Path(f"math500-{str(device).replace(':', '-')}.jsonl")
    num_examples, num_correct, num_by_value, total_samples, total_tokens = len(math_data), 0, 0, 0, 0
    start_time = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(math_data, start=1):
            prompt = render_prompt(row["problem"]) + prompt_suffix
            results = self_consistency_vote(model, tokenizer, prompt, device, num_samples=num_samples,
                                            temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                                            show_progress=False, seed=seed, early_stop=early_stop)
            if results["final_answer"] is None:
                extracted = results["majority_winners"][0]
            else:
                extracted = results["final_answer"]
            by_value = vote_by_value(results["short_answers"])
            is_correct = grade_answer(extracted, row["answer"])
            correct_by_value = by_value is not None and grade_answer(by_value, row["answer"])
            num_correct += int(is_correct)
            num_by_value += int(correct_by_value)
            tokens = sum(len(tokenizer.encode(a, chat_wrapped=False)) for a in results["full_answers"])
            total_samples += len(results["full_answers"])
            total_tokens += tokens
            record = {"index": i, "problem": row["problem"], "gtruth_answer": row["answer"],
                      "generated_text": results["full_answers"][results["short_answers"].index(extracted)],
                      "extracted": extracted, "correct": bool(is_correct), "short_answers": results["short_answers"],
                      "by_value": by_value, "correct_by_value": bool(correct_by_value),
                      "num_samples": len(results["full_answers"]), "num_tokens": tokens}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            eta = (time.time() - start_time) / i * (num_examples - i)
            print(f"{label}: {i}/{num_examples} done, {num_correct} right | ETA {eta / 60:.1f} min   ",
                  end="\r", flush=True)
    minutes = (time.time() - start_time) / 60
    n = max(num_examples, 1)
    print(f"\nAccuracy: {num_correct / n * 100:.1f}% ({num_correct}/{num_examples})" +
          (f"   with the vote on values: {num_by_value}/{num_examples}" if num_samples > 1 else ""))
    print(f"Total time: {minutes:.1f} min")
    print(f"Per problem: {total_samples / n:.1f} replies, {total_tokens / n:.0f} tokens")
    print(f"Logs written to: {out_path}")
    return num_correct, num_examples, num_correct / n
