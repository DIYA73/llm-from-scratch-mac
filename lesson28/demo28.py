r"""Lesson 28 demo: Qwen3 0.6B Base on MATH-500 again, with more compute while it answers, and no training.

Run it once check28.py says 6/6:
    python demo28.py                  the first 10 problems, 5 votes (about 15 minutes)
    python demo28.py --samples 3      3 votes: faster (or --samples 10: slower)
    python demo28.py --problems 20    more problems
    add --cpu to run on the CPU, as the book's chapter 4 does (slower)
Nothing to download: it uses Lesson 27's MATH-500 file and Qwen3 0.6B Base.
"""
import argparse
import contextlib
import io
import json
import os
import textwrap
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # an op the Mac's GPU lacks runs on the CPU instead
import torch  # noqa: E402

from lesson28 import (CHAIN_OF_THOUGHT, count_draws, evaluate_math500_stream, extract_final_candidate,  # noqa: E402
                      generate_text_stream_concat_flex, grade_answer, load_math500_test, load_model_and_tokenizer,
                      pick_device, render_prompt, scale_logits_by_temperature, self_consistency_vote,
                      top_p_filter, vote_by_value)

HERE = Path(__file__).resolve().parent
LESSON27 = HERE.parent / "lesson27"
PROBLEM = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"     # the chapter's problem
ANSWER = "83"
# The book's 1,000 draws for "The capital of Germany is", at temperature 0.35 (seed 123), then with top-p 0.8
BOOK_DRAWS = {" Berlin": (435, 534), " ______": (209, 249), " ____": (169, 217), " __": (158, 0),
              " _____": (18, 0), " Munich": (3, 0), " Hamburg": (3, 0)}
# The book's scores on all 500 problems (an NVIDIA DGX Spark): its chapter 4 table
BOOK_500 = {"greedy": "15.2%", "steps": "40.6%", "votes3": "42.2%", "votes5": "48.0%", "votes10": "52.0%",
            "thinking": "48.2%"}


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def bullet(text):
    print(textwrap.fill(text, width=100, initial_indent="  - ", subsequent_indent="    "))


def times(ratio):
    return f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}"


def verdict(answer):
    return "✅ right" if grade_answer(answer, ANSWER) else "❌ wrong"


def one_reply(model, tokenizer, prompt, device, book, seed=None, **kwargs):
    if seed is not None:
        torch.manual_seed(seed)
    reply = generate_text_stream_concat_flex(model, tokenizer, prompt, device, 2048, verbose=True, **kwargs)
    answer = extract_final_candidate(reply)
    print(f"\n  -> {short(answer, 50)!r}   {verdict(answer)}      the book: {book}")


def one_vote(model, tokenizer, prompt, device, book):
    out = self_consistency_vote(model, tokenizer, prompt, device, num_samples=5, temperature=0.8, top_p=0.9,
                                seed=123)
    winner = out["final_answer"] if out["final_answer"] is not None else out["majority_winners"][0]
    by_value = vote_by_value(out["short_answers"])
    print(f"  -> the vote: {short(winner, 40)!r} {verdict(winner)}   on values: {short(by_value, 40)!r}      "
          f"the book: {book}")


def main():
    parser = argparse.ArgumentParser(description="Lesson 28: inference-time scaling on MATH-500")
    parser.add_argument("--problems", type=int, default=10, help="how many of the 500 (default 10)")
    parser.add_argument("--samples", type=int, default=5, help="replies per vote (default 5)")
    parser.add_argument("--cpu", action="store_true", help="use the CPU instead of the GPU")
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else pick_device()
    math_data = load_math500_test()
    n = max(1, min(args.problems, len(math_data)))
    print(f"Loading Qwen3 0.6B Base (from Lesson 27) on {device}...")
    with contextlib.redirect_stdout(io.StringIO()):
        model, tokenizer = load_model_and_tokenizer("base", device)

    section('1. One next token, many ways to pick it: "The capital of Germany is"')
    ids = torch.tensor(tokenizer.encode("The capital of Germany is"), device=device).unsqueeze(0)
    with torch.inference_mode():
        logits = model(ids)[:, -1]
    probas = {t: torch.softmax(scale_logits_by_temperature(logits, t), dim=-1) for t in (0.35, 1.0, 5.0)}
    best = torch.topk(probas[1.0][0].float(), 6).indices.tolist()
    print("The likeliest next tokens, and their probability at three temperatures:")
    print(f"  {'token':<14}{'temperature 0.35':<19}{'1':<10}{'5':<10}")
    for token in best:
        print(f"  {tokenizer.decode([token])!r:<14}" + "".join(
            f"{probas[t][0, token].item():<{w}.4f}" for t, w in ((0.35, 19), (1.0, 10), (5.0, 10))))
    print("  At 5 they are almost flat: even Berlin gets a tiny share, so a draw could be almost any token.")
    plain = count_draws(probas[0.35])
    nucleus = count_draws(top_p_filter(probas[0.35], 0.8))
    names = {tokenizer.decode([t]): t for t in set(plain) | set(nucleus)}
    shown = sorted({name for name in names if plain[names[name]] > 1} | set(BOOK_DRAWS),
                   key=lambda name: (-plain[names.get(name, -1)], -BOOK_DRAWS.get(name, (0, 0))[0]))
    print("\n1,000 draws at temperature 0.35, with the book's seed (123), then the same with top-p 0.8:")
    print(f"  {'token':<14}{'yours':<9}{'the book':<12}{'top-p 0.8':<12}the book")
    for name in shown:
        token = names.get(name, -1)
        book = BOOK_DRAWS.get(name, ("", ""))
        print(f"  {name!r:<14}{plain[token]:<9}{book[0]!s:<12}{nucleus[token]:<12}{book[1]!s}")
    print("  Top-p 0.8 drops the rare tokens and gives their share to the likely ones. The book ran this on")
    print("  its CPU; a GPU rounds a little differently, so a count can move by a few.")

    section(f"2. One problem, six ways (the right answer is {ANSWER}): the book's sections 4.3 to 4.6")
    prompt = render_prompt(PROBLEM)
    print(f"  {PROBLEM}\n\n  a) Greedy, the book's prompt (Lesson 27's way):\n")
    one_reply(model, tokenizer, prompt, device, r"\boxed{20}")
    print("\n  b) Greedy, the same prompt plus \"Explain step by step.\":\n")
    one_reply(model, tokenizer, prompt + CHAIN_OF_THOUGHT, device, r"steps, then \boxed{83}")
    print("\n  c) Sampled at temperature 1.1 (seed 123):\n")
    one_reply(model, tokenizer, prompt, device, r"\boxed{$x = \frac{90}{7}$}", seed=123, temperature=1.1)
    print("\n  d) Sampled at temperature 0.5 with top-p 0.8 (seed 123):\n")
    one_reply(model, tokenizer, prompt, device, r"\boxed{18}", seed=123, temperature=0.5, top_p=0.8)
    print("\n  e) A vote over 5 replies, sampled at temperature 0.8 with top-p 0.9 (seeds 124 to 128):\n")
    one_vote(model, tokenizer, prompt, device, "83, 22, 54, 83, 61 -> 83")
    print("\n  f) The same vote, with \"Explain step by step.\":\n")
    one_vote(model, tokenizer, prompt + "\n\nExplain step by step.", device, "x = 83, 83, 83, 83, 83 -> 83")

    section(f"3. MATH-500, the first {n} problems: three ways to spend more compute")
    votes = f"votes{args.samples}"
    plans = [("greedy", "greedy (Lesson 27)", "greedy decoding with the book's prompt, as in Lesson 27", dict()),
             ("steps", '+ "Explain step by step."', 'greedy, with "Explain step by step." after the prompt',
              dict(prompt_suffix=CHAIN_OF_THOUGHT)),
             (votes, f"+ {args.samples} votes (temperature 0.9, top-p 0.9)",
              f"{args.samples} replies sampled at temperature 0.9 with top-p 0.9, with the steps, and a vote "
              "(early stop on)",
              dict(prompt_suffix=CHAIN_OF_THOUGHT, temperature=0.9, top_p=0.9, num_samples=args.samples,
                   seed=42, early_stop=True))]
    runs = {}
    for key, title, heading, kwargs in plans:
        print(f"\n{heading}")
        path = HERE / f"math500-{key}.jsonl"
        start = time.time()
        evaluate_math500_stream(model, tokenizer, device, math_data[:n], out_path=path, label=key, **kwargs)
        runs[key] = (title, read_log(path), time.time() - start)
        if key == "greedy" and (LESSON27 / "math500-base-question.jsonl").exists():
            old = read_log(LESSON27 / "math500-base-question.jsonl")[:n]
            new = runs[key][1]
            if len(old) == len(new):
                same = sum(a["extracted"] == b["extracted"] for a, b in zip(old, new))
                note = ": at temperature 0, your new sampler is greedy decoding" if same == n else ""
                print(f"  The same answers as Lesson 27 on {same} of {n}{note}.")

    section("4. Problem by problem")
    print(f"  {'#':<4}{'right answer':<22}{'greedy':<22}{'with the steps':<22}{args.samples} votes, with the steps")
    for i in range(min(n, 20)):
        cells = ""
        for key in ("greedy", "steps"):
            record = runs[key][1][i]
            cells += f"{'✅' if record['correct'] else '❌'} {short(record['extracted'], 18):<19}"
        record = runs[votes][1][i]
        count = record["short_answers"].count(record["extracted"])
        cells += (f"{'✅' if record['correct'] else '❌'} {short(record['extracted'], 18)}  "
                  f"({count} of {record['num_samples']})")
        print(f"  {i + 1:<4}{short(math_data[i]['answer'], 20):<22}{cells}")
    if n > 20:
        print(f"  ... all {n} are in the logs")

    section(f"5. Your scores next to the book's (the first {n} problems; the book: all 500)")
    print(f"  {'method':<42}{'right':<8}{'replies':<9}{'tokens':<9}{'time':<10}the book")
    rows = []
    for key, (title, records, seconds) in runs.items():
        right = sum(r["correct"] for r in records)
        replies = sum(r["num_samples"] for r in records) / n
        tokens = sum(r["num_tokens"] for r in records) / n
        rows.append((key, right, tokens))
        print(f"  {title:<42}{f'{right}/{n}':<8}{replies:<9.1f}{tokens:<9,.0f}"
              f"{f'{seconds / 60:.1f} min':<10}{BOOK_500.get(key, '')}")
    by_value = sum(r["correct_by_value"] for r in runs[votes][1])
    print(f"  {'  the same replies, voting on values':<42}{f'{by_value}/{n}':<8}")
    thinking = LESSON27 / "math500-reasoning-question.jsonl"
    think_right = None
    if thinking.exists() and len(read_log(thinking)) >= n:
        records = read_log(thinking)[:n]
        think_right = sum(r["correct"] for r in records)
        tokens = sum(r["num_tokens"] for r in records) / n
        print(f"  {'the thinking model (Lesson 27)':<42}{f'{think_right}/{n}':<8}{1.0:<9.1f}{tokens:<9,.0f}"
              f"{'':<10}{BOOK_500['thinking']}")
    print("  replies and tokens: per problem. With early stop, a vote ends once an answer has more than half")
    print("  the votes, so easy problems take fewer replies, with the same result as all of them.")

    print("\nWhat it shows")
    (_, greedy, greedy_tokens), (_, steps, steps_tokens), (_, voted, voted_tokens) = rows
    more = times(steps_tokens / max(greedy_tokens, 1))
    if steps > greedy:
        bullet(f"The steps alone: {greedy}/{n} became {steps}/{n}, for {more} times the tokens. The model can do "
               "more than its first answer shows: asked to write the steps, it uses them.")
    else:
        bullet(f"The steps alone: {greedy}/{n}, then {steps}/{n}, for {more} times the tokens. On all 500 the book "
               f"goes from 15.2% to 40.6%: {n} problems can be too few to show it.")
    again = times(voted_tokens / max(steps_tokens, 1))
    if voted > steps:
        bullet(f"The vote: {steps}/{n} became {voted}/{n}, for {again} times the tokens again. Different replies "
               "make different mistakes, so the answer most of them agree on is right more often.")
    else:
        bullet(f"The vote: {steps}/{n}, then {voted}/{n}, for {again} times the tokens. A reply sampled at 0.9 is "
               "worse than a greedy one (the book: 33.4% against 40.6%), and a few votes don't always make up for "
               "it; the book's 5 votes reach 48.0% on all 500.")
    if think_right is not None:
        book_votes = BOOK_500.get(votes)
        against = f" The book, on all 500: {book_votes} against 48.2%." if book_votes else ""
        bullet(f"Without any training, the base model with steps and votes got {voted}/{n}, and the thinking "
               f"model {think_right}/{n}.{against} Qwen trained the thinking into that model; here, compute at "
               "answer time does the work.")
    bullet("Next, chapter 5: let the model check and rewrite its own answer (self-refinement), and score each "
           "reply's confidence to pick the best one (best-of-N).")
    print(f"\nEvery reply is in {HERE.name}/math500-*.jsonl, one JSON record per line.")


if __name__ == "__main__":
    main()
