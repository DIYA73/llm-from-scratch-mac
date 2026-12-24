r"""
Lesson 29: scoring replies, and letting the model fix its own
(Build a Reasoning Model (From Scratch), chapter 5: Inference-time scaling via self-refinement)

Lesson 28's vote needs replies that agree. On your Mac, 4 of the first 10 MATH-500 problems got 5
different answers from 5 replies: five-way ties, each settled by taking the first answer. This
lesson gives every reply a score, so the best one can win without a majority:

  - a rule-based score: a boxed answer gets points, and a short reply a few more
  - the model's own confidence: the average log-probability of the reply's tokens
  - best-of-N: sample N replies and keep the highest-scoring one, with no vote at all
  - self-refinement: the model drafts, critiques its draft and revises it; the revision is kept
    when it scores no worse

  1.    a rule-based score                                               (heuristic_score)
  2-3.  how likely a text is: one probability per token, multiplied       (calc_next_token_probas)
  4-5.  the same with log-probabilities: added instead                    (calc_next_token_logprobas)
  6-7.  the model's confidence in an answer                               (avg_logprob_answer)
  8.    self-refinement: keep the revision?                               (self_refinement_loop)
  9-10. best-of-N, and a vote whose ties go to the most confident reply  (best_of_n, break_tie)

Run the checker (no download):
    python check29.py
"""
import json
import math
import sys
import time
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson28"))
from lesson28 import (CHAIN_OF_THOUGHT, extract_final_candidate, generate_text_stream_concat_flex,  # noqa: E402
                      grade_answer, load_math500_test, load_model_and_tokenizer, pick_device, render_prompt,
                      self_consistency_vote)


# ---------------------------------------------------------------------------
# Exercise 1: a rule-based score
# ---------------------------------------------------------------------------
#
#   The book's first score uses no model at all: 2 points for a boxed answer (1 for a plain
#   number), plus a bonus for being short that fades as the reply grows. A short reply has less
#   room to go wrong, and costs fewer tokens.
#   1. the brevity bonus: 1.5 at length 0, about 0.55 at 500 characters (brevity_bonus), about
#      0.2 at 1,000. Which curve falls like that? (math.exp of minus the length over brevity_bonus)

def heuristic_score(answer, prompt=None, brevity_bonus=500.0, boxed_bonus=2.0, extract_bonus=1.0,
                    fulltext_bonus=0.0):
    score = 0.0
    cand = extract_final_candidate(answer, fallback=None)               # a boxed answer?
    if cand:
        score += boxed_bonus
    else:
        cand = extract_final_candidate(answer, fallback="number_only")  # else, a number?
        if cand:
            score += extract_bonus
        else:
            cand = extract_final_candidate(answer, fallback="number_then_full")
            if cand:
                score += fulltext_bonus
    score += 1.5 * math.exp(-len(answer) / brevity_bonus)
    return score


# ---------------------------------------------------------------------------
# Exercises 2 and 3: how likely a text is
# ---------------------------------------------------------------------------
#
#   One forward pass gives a row of probabilities at every position: what the model expected
#   next. For a text we already have, we know which token did come next, so we can look up how
#   likely the model found each one. The text's probability is all of them multiplied.
#   2. row t, column next_ids[t], for every position at once: index with both tensors
#   3. the probability of the whole text: the product of the per-token probabilities

@torch.inference_mode()
def calc_next_token_probas(model, tokenizer, prompt, device):
    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)         # (tokens, vocabulary): one row per position
    all_probas = torch.softmax(logits, dim=-1)
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)    # every position but the last
    next_ids = token_ids[1:]                                  # the token that came after each one
    next_token_probas = all_probas[t_idx, next_ids]
    prod_next_token_probas = torch.prod(next_token_probas)
    return next_token_probas, prod_next_token_probas


# ---------------------------------------------------------------------------
# Exercises 4 and 5: the same, with log-probabilities
# ---------------------------------------------------------------------------
#
#   Probabilities multiplied over a long reply quickly fall below what a 16-bit number can hold:
#   0.5 times itself 200 times is 6e-61. Logs turn the product into a sum, which stays in range:
#   log(a * b) = log(a) + log(b). torch.log_softmax gives the logs of the probabilities directly
#   (and more precisely than torch.log of the softmax).
#   4. log-probabilities instead of probabilities
#   5. the log-probability of the whole text: the per-token ones, added

@torch.inference_mode()
def calc_next_token_logprobas(model, tokenizer, prompt, device):
    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    all_logprobas = torch.log_softmax(logits, dim=-1)
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)
    next_ids = token_ids[1:]
    next_token_logprobas = all_logprobas[t_idx, next_ids]
    sum_next_token_logprobas = torch.sum(next_token_logprobas)
    return next_token_logprobas, sum_next_token_logprobas


# ---------------------------------------------------------------------------
# Exercises 6 and 7: the model's confidence in an answer
# ---------------------------------------------------------------------------
#
#   The book's second score: run the prompt and the answer through the model together, and average
#   the log-probabilities of the answer's tokens only. Near 0: the model found each token likely
#   (confident); far below 0: it was surprised. Averaging, not adding, so a long reply isn't
#   punished just for being long.
#   6. the output at position t predicts token t + 1. Which position predicts the answer's first
#      token? (the prompt's last one)
#   7. the average of the answer's log-probabilities, as a plain Python number (.item())

@torch.inference_mode()
def avg_logprob_answer(model, tokenizer, prompt, answer, device="cpu"):
    prompt_ids = tokenizer.encode(prompt)
    answer_ids = tokenizer.encode(answer, chat_wrapped=False)          # a continuation, not a new chat turn
    if not answer_ids:
        return float("-inf")                                            # an empty reply: no confidence at all
    full_ids = torch.tensor(prompt_ids + answer_ids, device=device)
    logits = model(full_ids.unsqueeze(0)).squeeze(0)
    logprobs = torch.log_softmax(logits, dim=-1)
    start = len(prompt_ids) - 1
    end = full_ids.shape[0] - 1
    t_idx = torch.arange(start, end, device=device)
    next_tokens = full_ids[start + 1:end + 1]
    next_token_logps = logprobs[t_idx, next_tokens]
    return torch.mean(next_token_logps).item()


# ---------------------------------------------------------------------------
# Exercise 8: self-refinement
# ---------------------------------------------------------------------------
#
#   The model drafts an answer, then reads it back as a reviewer (the critique prompt) and writes
#   a revision that uses the critique (the refine prompt). A score decides whether the revision
#   replaces the draft; with no score_fn every score is 0.0, and every revision is kept.
#   8. keep the revision when it scores no worse than the current answer

def make_critique_prompt(raw_prompt, draft):
    return ("You are a meticulous reviewer. Identify logical errors, missing "
            "steps, or arithmetic mistakes. If the answer seems correct, "
            "say so briefly. Then propose a concise plan to fix issues.\n\n"
            f"Question:\n{raw_prompt}\n\n"
            f"Draft answer:\n{draft}\n\n"
            "Write a short critique and bullet-point fix plan "
            "(under ~120 words).\n"
            "Critique:")


def make_refine_prompt(raw_prompt, draft, critique):
    return ("Revise the answer using the critique. Keep it concise and "
            "end with a final boxed result: \\boxed{ANSWER}\n\n"
            f"Question:\n{raw_prompt}\n\n"
            f"Previous answer:\n{draft}\n\n"
            f"Critique:\n{critique}\n\n"
            "Revised answer:")


def self_refinement_loop(model, tokenizer, raw_prompt, device, iterations=2, max_response_tokens=2048,
                         max_critique_tokens=256, score_fn=None, prompt_renderer=render_prompt, prompt_suffix="",
                         verbose=False, temperature=0.7, top_p=0.9):
    def sample(prompt, max_new_tokens):
        return generate_text_stream_concat_flex(model, tokenizer, prompt, device, max_new_tokens,
                                                temperature=temperature, top_p=top_p)

    steps = []
    prompt = prompt_renderer(raw_prompt) + prompt_suffix
    current_full = sample(prompt, max_response_tokens)                  # the draft
    current_extracted = extract_final_candidate(current_full, fallback="number_then_full")
    current_score = score_fn(answer=current_full, prompt=prompt) if score_fn else 0.0
    for it in range(iterations):
        draft_before_full, draft_before_extracted = current_full, current_extracted
        score_before = current_score
        critique_full = sample(make_critique_prompt(raw_prompt, draft_before_full), max_critique_tokens)
        refine_prompt = make_refine_prompt(raw_prompt, draft_before_full, critique_full)
        revised_full = sample(refine_prompt, max_response_tokens)
        revised_extracted = extract_final_candidate(revised_full, fallback="number_then_full")
        revised_score = score_fn(answer=revised_full, prompt=prompt) if score_fn else 0.0   # the original prompt
        steps.append({"iteration": it + 1, "draft_full": draft_before_full,
                      "draft_extracted": draft_before_extracted, "critique": critique_full,
                      "revised_full": revised_full, "revised_extracted": revised_extracted,
                      "score_before": score_before, "score_after": revised_score})
        if verbose:
            print(f"[Refinement {it + 1}/{iterations}]\nCurrent: {draft_before_extracted}\n"
                  f"Revised: {revised_extracted}\nScore before: {score_before:.3f}\n"
                  f"Score after: {revised_score:.3f}\n{'=' * 25}")
        if revised_score >= current_score:
            current_full, current_extracted, current_score = revised_full, revised_extracted, revised_score
    return {"final_full": current_full, "final_extracted": current_extracted, "steps": steps}


# ---------------------------------------------------------------------------
# Exercises 9 and 10: best-of-N, and a vote whose ties go to the most confident reply
# ---------------------------------------------------------------------------
#
#   Best-of-N skips the vote: every reply gets a score, and the highest one wins, even if no other
#   reply agrees with it. The book's other use of a score keeps the vote and only breaks its ties:
#   each tied answer counts as good as its best reply.
#   9. the position of the highest score (list.index finds the first one, if several are equal)
#   10. the tied answer with the highest score in best (max with key=best.get)

def best_of_n(short_answers, scores):
    """Best-of-N: the answer of the highest-scoring reply (the first one, if several score the same)."""
    return short_answers[scores.index(max(scores))]


def break_tie(results, scores):
    """The vote's winner (results from Lesson 28's self_consistency_vote); on a tie, the tied answer
    whose best reply scored highest. scores: one per reply, in the order of results["full_answers"]."""
    if results["final_answer"] is not None:
        return results["final_answer"]
    best = {answer: max(scores[i] for i in results["groups"][answer])      # each tied answer's best reply
            for answer in results["majority_winners"]}
    return max(best, key=best.get)


# ---------------------------------------------------------------------------
# Given: MATH-500 the chapter's ways (the demo's sections 5 and 6)
# ---------------------------------------------------------------------------

METHODS = ["vote", "vote, ties by the rules", "vote, ties by confidence", "best of N by the rules",
           "best of N by confidence"]


def score_math500(model, tokenizer, device, math_data, out_path, num_samples=5, temperature=0.9, top_p=0.9,
                  seed=42, prompt_suffix=CHAIN_OF_THOUGHT, max_new_tokens=2048, label="replies"):
    """Lesson 28's replies (the same seeds), all of them this time, each scored both ways, then picked from
    five ways. Sampling once and choosing many ways compares the methods on the very same replies."""
    totals = {name: 0 for name in METHODS + ["any reply right"]}
    start_time = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(math_data, start=1):
            prompt = render_prompt(row["problem"]) + prompt_suffix
            results = self_consistency_vote(model, tokenizer, prompt, device, num_samples=num_samples,
                                            temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                                            show_progress=False, seed=seed, early_stop=False)
            rules = [heuristic_score(a) for a in results["full_answers"]]
            confidence = [avg_logprob_answer(model, tokenizer, prompt, a, device) for a in results["full_answers"]]
            vote = results["final_answer"]
            if vote is None:                                    # a tie: Lesson 28's rule, the first tied answer
                vote = results["majority_winners"][0]
            picks = dict(zip(METHODS, [vote, break_tie(results, rules), break_tie(results, confidence),
                                       best_of_n(results["short_answers"], rules),
                                       best_of_n(results["short_answers"], confidence)]))
            correct = {name: bool(grade_answer(answer, row["answer"])) for name, answer in picks.items()}
            correct["any reply right"] = any(grade_answer(a, row["answer"]) for a in results["short_answers"])
            for name, ok in correct.items():
                totals[name] += int(ok)
            record = {"index": i, "problem": row["problem"], "gtruth_answer": row["answer"],
                      "short_answers": results["short_answers"], "full_answers": results["full_answers"],
                      "rules": rules, "confidence": confidence, "picks": picks, "correct": correct,
                      "num_tokens": sum(len(tokenizer.encode(a, chat_wrapped=False))
                                        for a in results["full_answers"])}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            eta = (time.time() - start_time) / i * (len(math_data) - i)
            print(f"{label}: {i}/{len(math_data)} done | ETA {eta / 60:.1f} min   ", end="\r", flush=True)
    print(f"\nTotal time: {(time.time() - start_time) / 60:.1f} min. Logs written to: {out_path}")
    return totals


def refine_math500(model, tokenizer, device, math_data, out_path, seed=42, temperature=0.7, top_p=0.9,
                   max_critique_tokens=192, max_new_tokens=2048, label="self-refinement"):
    """One round of self-refinement per problem (the book's script: the plain prompt, temperature 0.7,
    critiques of up to 192 tokens), scored by confidence. Every reply is scored by the rules too, so one
    run shows the draft, the revision kept always (no score), and the revision kept by either score."""
    totals = {"draft": 0, "revision, always kept": 0, "kept by the rules": 0, "kept by confidence": 0}
    start_time = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(math_data, start=1):
            torch.manual_seed(seed + i)
            score_fn = partial(avg_logprob_answer, model=model, tokenizer=tokenizer, device=device)
            result = self_refinement_loop(model, tokenizer, row["problem"], device, iterations=1,
                                          max_response_tokens=max_new_tokens,
                                          max_critique_tokens=max_critique_tokens, score_fn=score_fn,
                                          temperature=temperature, top_p=top_p)
            step = result["steps"][0]
            rules_keep = heuristic_score(step["revised_full"]) >= heuristic_score(step["draft_full"])
            by_rules = step["revised_extracted"] if rules_keep else step["draft_extracted"]
            answers = {"draft": step["draft_extracted"], "revision, always kept": step["revised_extracted"],
                       "kept by the rules": by_rules, "kept by confidence": result["final_extracted"]}
            correct = {name: bool(grade_answer(answer, row["answer"])) for name, answer in answers.items()}
            for name, ok in correct.items():
                totals[name] += int(ok)
            record = {"index": i, "problem": row["problem"], "gtruth_answer": row["answer"], "answers": answers,
                      "correct": correct, "critique": step["critique"], "draft_full": step["draft_full"],
                      "revised_full": step["revised_full"], "score_before": step["score_before"],
                      "score_after": step["score_after"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            eta = (time.time() - start_time) / i * (len(math_data) - i)
            print(f"{label}: {i}/{len(math_data)} done | ETA {eta / 60:.1f} min   ", end="\r", flush=True)
    print(f"\nTotal time: {(time.time() - start_time) / 60:.1f} min. Logs written to: {out_path}")
    return totals
