r"""Lesson 29 demo: score every reply, pick the best one, and let the model fix its own answers.

Run it once check29.py says 7/7:
    python demo29.py                  the first 10 problems, 5 replies each (~20 minutes)
    python demo29.py --samples 3      3 replies each, as in the book's tables (faster)
    add --cpu to run on the CPU, as the book's chapter 5 does (slower)
Nothing to download: it uses Lesson 27's MATH-500 file and Qwen3 0.6B Base.
"""
import argparse
import contextlib
import io
import json
import os
import textwrap
from functools import partial
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # an op the Mac's GPU lacks runs on the CPU instead
import torch  # noqa: E402

from lesson29 import (METHODS, avg_logprob_answer, calc_next_token_logprobas, calc_next_token_probas,  # noqa: E402
                      extract_final_candidate, generate_text_stream_concat_flex, heuristic_score,
                      load_math500_test, load_model_and_tokenizer, make_critique_prompt, make_refine_prompt,
                      pick_device, refine_math500, render_prompt, score_math500, self_refinement_loop)

HERE = Path(__file__).resolve().parent
LESSON28 = HERE.parent / "lesson28"
PROBLEM = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"     # the chapter's problem: x = 83
# The book's chapter 5 numbers (its CPU) and its tables (all 500 problems, an NVIDIA DGX Spark)
BOOK_TEXTS = {"Berlin": (0.16895, 5.9372e-08, -16.625), "Bridge": (2.9802e-07, 1.0481e-13, -29.875),
              "Hamburg": (0.029297, 1.0303e-08, -18.375)}
BOOK_PICKS = {"vote": "43.2%", "vote, ties by the rules": "43.4%", "vote, ties by confidence": "44.8%",
              "best of N by the rules": "40.6%", "best of N by confidence": "43.2%"}
BOOK_REFINE = {"draft": "15.2% (greedy)", "revision, always kept": "25.0%", "kept by the rules": "21.6%",
               "kept by confidence": "21.4%"}


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def bullet(text):
    print(textwrap.fill(text, width=100, initial_indent="  - ", subsequent_indent="    "))


def short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sample(model, tokenizer, prompt, device, seed, temperature, max_new_tokens=2048, verbose=False):
    torch.manual_seed(seed)
    return generate_text_stream_concat_flex(model, tokenizer, prompt, device, max_new_tokens, verbose=verbose,
                                            temperature=temperature, top_p=0.9)


def main():
    parser = argparse.ArgumentParser(description="Lesson 29: scores, best-of-N and self-refinement on MATH-500")
    parser.add_argument("--problems", type=int, default=10, help="how many of the 500 (default 10)")
    parser.add_argument("--samples", type=int, default=5, help="replies per problem (default 5)")
    parser.add_argument("--cpu", action="store_true", help="use the CPU instead of the GPU")
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else pick_device()
    math_data = load_math500_test()
    n = max(1, min(args.problems, len(math_data)))
    print(f"Loading Qwen3 0.6B Base (from Lesson 27) on {device}...")
    with contextlib.redirect_stdout(io.StringIO()):
        model, tokenizer = load_model_and_tokenizer("base", device)
    prompt = render_prompt(PROBLEM)
    prompt_cot = prompt + "\n\nExplain step by step."          # the chapter's own spelling, for its replies

    section("1. Two replies to the same problem, scored by the rules (the book's section 5.3)")
    print(f"  {PROBLEM}   (the right answer: 83)\n  Both sampled at temperature 0.9 with top-p 0.9, with the steps.\n")
    replies = [sample(model, tokenizer, prompt_cot, device, seed, 0.9) for seed in (0, 3)]
    book = [(1419, 534, 2.088), (533, 231, 2.517)]
    print(f"  {'':<10}{'answer':<9}{'characters':<13}{'tokens':<9}{'the rules':<12}"
          "the book (characters, tokens, rules)")
    for k, (reply, (chars, tokens, rules)) in enumerate(zip(replies, book), start=1):
        answer = extract_final_candidate(reply)
        print(f"  reply {k:<4}{short(answer, 7):<9}{len(reply):<13,}{len(tokenizer.encode(reply)):<9}"
              f"{heuristic_score(reply):<12.3f}{chars:,}, {tokens}, {rules}")
    print("  The rules give 2 points for the box and more the shorter the reply: the shorter one wins.")

    section("2. How likely a text is (sections 5.4 and 5.5)")
    print(f"  {'the text':<36}{'its last token':<16}{'the whole text':<16}{'its log-probability':<21}the book")
    for word, (book_last, book_joint, book_log) in BOOK_TEXTS.items():
        text = f"The capital of Germany is {word}"
        per_token, joint = calc_next_token_probas(model, tokenizer, text, device)
        _, log_joint = calc_next_token_logprobas(model, tokenizer, text, device)
        print(f"  {text:<36}{per_token[-1].item():<16.3g}{joint.item():<16.3g}{log_joint.item():<21.3f}"
              f"{book_last:.3g}, {book_joint:.3g}, {book_log}")
    per_token, _ = calc_next_token_probas(model, tokenizer, "The capital of Germany is Berlin", device)
    logs, _ = calc_next_token_logprobas(model, tokenizer, "The capital of Germany is Berlin", device)
    print(f"\n  Berlin's sentence, token by token: probabilities {[float(f'{p:.3g}') for p in per_token.tolist()]}")
    print(f"  {'':<35}log-probabilities {[round(p, 2) for p in logs.tolist()]}")
    print("  Multiplied, five probabilities are already near 1e-8; a 500-token reply would be far below the")
    print("  smallest 16-bit number. Their logs simply add up.")

    section("3. The model's confidence in an answer (section 5.6): the average log-probability")
    question = "What is the capital of Germany?"
    for answer, book in ((" The capital of Germany is Berlin.", -0.2041),
                         (" The capital of Germany is Bridge.", -3.8906)):
        got = avg_logprob_answer(model, tokenizer, question, answer, device)
        print(f"  {question + answer:<70}{got:>8.4f}   the book: {book}")
    for k, (reply, book) in enumerate(zip(replies, (-0.0898, -0.1094)), start=1):
        got = avg_logprob_answer(model, tokenizer, prompt_cot, reply, device)
        print(f"  {f'section 1, reply {k}':<70}{got:>8.4f}   the book: {book}")
    print("  Near 0 is confident. The two scores can disagree: the rules like the short reply, while the model")
    print("  may be surer of the long one.")

    section("4. Self-refinement on the same problem (sections 5.7 and 5.8)")
    print("  a) A draft, sampled at temperature 0.7 (seed 123), with the book's prompt:\n")
    draft = sample(model, tokenizer, prompt, device, 123, 0.7, verbose=True)
    print("  -> the book: \\boxed{18}\n\n  b) The model reviews its own draft (seed 123):\n")
    critique = sample(model, tokenizer, make_critique_prompt(PROBLEM, draft), device, 123, 0.7, verbose=True)
    print("  -> the book: it finds the equation, (3x-9)/2 = x + 37, and a fix plan ending in x = 83\n")
    print("  c) It revises the draft, using the critique (seed 123):\n")
    sample(model, tokenizer, make_refine_prompt(PROBLEM, draft, critique), device, 123, 0.7, verbose=True)
    print("  -> the book: \\boxed{83}\n\n  d) The loop: 2 rounds, a revision kept when the model is no less confident"
          " (seed 1):\n")
    torch.manual_seed(1)
    score_fn = partial(avg_logprob_answer, model=model, tokenizer=tokenizer, device=device)
    loop = self_refinement_loop(model, tokenizer, PROBLEM, device, iterations=2, score_fn=score_fn, verbose=True)
    print(f"  -> final answer: {loop['final_extracted']!r}   the book: 10 -> 83 (-0.855 to -0.226, kept), "
          "then 83 -> 83 (-1.320, not kept)")

    section(f"5. MATH-500, the first {n} problems: {args.samples} replies each, picked five ways")
    print(f"  Lesson 28's replies: the steps, temperature 0.9, top-p 0.9, seeds 43 to {42 + args.samples}; all"
          f" {args.samples} this time, each scored by the rules and by confidence.\n")
    picks_log = HERE / "math500-picks.jsonl"
    totals = score_math500(model, tokenizer, device, math_data[:n], picks_log, num_samples=args.samples)
    records = read_log(picks_log)
    old = LESSON28 / f"math500-votes{args.samples}.jsonl"
    if old.exists() and len(read_log(old)) >= n:
        same = sum(a["extracted"] == b["picks"]["vote"] for a, b in zip(read_log(old)[:n], records))
        print(f"  The vote on these replies gives Lesson 28's answer on {same} of {n}"
              + (": the same replies, the same vote." if same == n else "."))

    section(f"6. MATH-500, the first {n} problems: one round of self-refinement each")
    print("  The book's script: the plain prompt, temperature 0.7, a critique of up to 192 tokens, then a revision.\n")
    refine_log = HERE / "math500-refine.jsonl"
    refined = refine_math500(model, tokenizer, device, math_data[:n], refine_log)
    refine_records = read_log(refine_log)

    section("7. Problem by problem")
    print(f"  {'#':<4}{'right answer':<20}{'the vote':<20}{'best by confidence':<22}{'any right':<11}"
          "draft -> revision")
    for i in range(min(n, 20)):
        r, s = records[i], refine_records[i]
        vote = f"{'✅' if r['correct']['vote'] else '❌'} {short(r['picks']['vote'], 15)}"
        mark = {key: "✅" if ok else "❌" for key, ok in r["correct"].items()}
        best = f"{mark['best of N by confidence']} {short(r['picks']['best of N by confidence'], 17)}"
        before, after = s["answers"]["draft"], s["answers"]["revision, always kept"]
        refine = (f"{'✅' if s['correct']['draft'] else '❌'} {short(before, 12)} -> "
                  f"{'✅' if s['correct']['revision, always kept'] else '❌'} {short(after, 12)}")
        print(f"  {i + 1:<4}{short(math_data[i]['answer'], 18):<20}{vote:<20}{best:<22}"
              f"{'yes' if r['correct']['any reply right'] else 'no':<11}{refine}")
    if n > 20:
        print(f"  ... all {n} are in the logs")

    section(f"8. Your scores next to the book's (the first {n} problems; the book: all 500, 3 replies)")
    print(f"  {'picking from the replies':<46}{'right':<9}the book")
    for name in METHODS:
        print(f"  {name:<46}{f'{totals[name]}/{n}':<9}{BOOK_PICKS[name]}")
    any_right = totals["any reply right"]
    print(f"  {'any of the replies right (a perfect judge)':<46}{f'{any_right}/{n}':<9}")
    print(f"\n  {'self-refinement, one round':<46}{'right':<9}the book")
    for name, right in refined.items():
        print(f"  {name:<46}{f'{right}/{n}':<9}{BOOK_REFINE[name]}")

    print("\nWhat it shows")
    best = max(METHODS, key=lambda name: totals[name])
    vote, ties, top = totals["vote"], totals["vote, ties by confidence"], totals["best of N by confidence"]
    gap = any_right - totals[best]
    bullet(f"Picking: the vote got {vote}/{n}, the vote with its ties broken by confidence {ties}/{n}, and "
           f"best-of-{args.samples} by confidence {top}/{n} (the best here: {best}, {totals[best]}/{n}). The right "
           f"answer was among the replies for {any_right}/{n}" +
           (f", so a perfect judge would get {gap} more: the replies already hold those answers, and picking "
            "them is the hard part." if gap > 0 else ": no way of picking could do better with these replies."))
    draft, revision = refined["draft"], refined["revision, always kept"]
    bullet(f"Self-refinement: the drafts got {draft}/{n}, the revisions {revision}/{n}. On all 500 the book's "
           "revisions help (15.2% to 25.0%), and keeping a revision only when it scores no worse does worse than "
           "keeping every one (21.4% by confidence, 21.6% by the rules): a 0.6B model's scores of its own work "
           "make a weak judge.")
    bullet("Next, chapter 6: training with reinforcement learning (GRPO). Your Lesson 27 grader becomes the reward, "
           "and the model learns from its own sampled replies which ones were right.")
    print(f"\nEvery reply, score and critique is in {HERE.name}/math500-picks.jsonl and math500-refine.jsonl.")


if __name__ == "__main__":
    main()
