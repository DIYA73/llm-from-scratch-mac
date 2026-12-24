r"""Lesson 27 demo: Qwen3 0.6B on MATH-500, before and after it learned to think, graded by your verifier.

Run it once check27.py says 7/7:
    python demo27.py                     the first 10 problems (about 8 minutes)
    python demo27.py --problems 50       more problems (the thinking model: ~25 s each)
    python demo27.py --only reasoning    one of the two models (or --only base)
    add --cpu to use the CPU instead of your Mac's GPU (much slower)
It downloads MATH-500 (0.5 MB) and Qwen3 0.6B Base (1.2 GB) once. The thinking model is the Qwen3 0.6B
you downloaded in Lesson 24.
"""
import argparse
import contextlib
import gc
import io
import json
import time
from pathlib import Path

import torch

from lesson27 import (BOOK_TESTS, evaluate_math500_stream, extract_final_candidate, generate_text_stream_concat,
                      grade_answer, load_math500_test, load_model_and_tokenizer, pick_device, render_prompt,
                      run_demos_table)

HERE = Path(__file__).resolve().parent
OPENING = r"If $a+b=3$ and $ab=\tfrac{13}{6}$, what is the value of $a^2+b^2$?"     # the chapter's first problem
OPENING_ANSWER = r"\frac{14}{3}"
STYLES = ("question", "problem", "none")
NAMES = {"base": "base", "reasoning": "thinking"}

# The book's results on the first 10 problems, on a Mac Mini M4's GPU: right, tokens per reply, minutes
BOOK_M4 = {("base", "question"): (2, 98, 0.4), ("base", "problem"): (4, None, None),
           ("base", "none"): (7, None, None), ("reasoning", "question"): (8, 1159, 3.8)}
# The book's exercise 3.3: % right on the first N problems with its prompt, on an NVIDIA GPU
BOOK_NVIDIA = {"base": {10: 30.0, 50: 34.0, 100: 27.0, 200: 31.0, 500: 15.3},
               "reasoning": {10: 90.0, 50: 58.0, 100: 58.0, 200: 56.0, 500: 48.2}}


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(which, device):
    print(f"Loading the {NAMES[which]} model" + (" (1.2 GB the first time)" if which == "base" else "") + "...")
    with contextlib.redirect_stdout(io.StringIO()):         # quiet: "Model uses weight tying."
        return load_model_and_tokenizer(which, device)


def free_memory(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def grade_reply(reply, answer):
    extracted = extract_final_candidate(reply)
    verdict = "✅ right" if grade_answer(extracted, answer) else "❌ wrong"
    print(f"\n  -> the answer taken out of the reply: {short(extracted, 60)!r}   {verdict}")


def book_result(which, style, n):
    if n == 10 and (which, style) in BOOK_M4:
        right, tokens, minutes = BOOK_M4[(which, style)]
        extra = f", {tokens:,} tokens, {minutes} min" if tokens else ""
        return f"{right}/10{extra}"
    if style == "question" and n in BOOK_NVIDIA[which]:
        return f"{BOOK_NVIDIA[which][n]:.1f}% (NVIDIA)"
    return ""


def main():
    parser = argparse.ArgumentParser(description="Lesson 27: Qwen3 0.6B on MATH-500")
    parser.add_argument("--problems", type=int, default=10, help="how many of the 500 (default 10, as in the book)")
    parser.add_argument("--only", choices=("base", "reasoning"), help="run just one of the two models")
    parser.add_argument("--cpu", action="store_true", help="use the CPU instead of the GPU")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="the longest reply (default 2048)")
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else pick_device()
    models = [args.only] if args.only else ["base", "reasoning"]

    section("1. Your verifier on the book's test cases")
    run_demos_table(BOOK_TESTS)

    section("2. MATH-500")
    math_data = load_math500_test()
    n = max(1, min(args.problems, len(math_data)))
    levels = [row["level"] for row in math_data]
    print(f"{len(math_data)} competition problems, from level 1 to 5: " +
          ", ".join(f"{levels.count(level)} at level {level}" for level in range(1, 6)))
    first = math_data[0]
    print(f"\nProblem 1 ({first['subject']}, level {first['level']}):\n  {first['problem']}")
    print(f"Its answer: {first['answer']}")
    print(f"\nThe demo uses the first {n}, like the book, on {device}.")

    runs = {}
    if "base" in models:
        section("3. The base model on the chapter's first problem (the right answer is 14/3)")
        model, tokenizer = load("base", device)
        print("\n  a) The problem alone, as plain text. A base model continues text, so it writes on:\n")
        reply = generate_text_stream_concat(model, tokenizer, OPENING, device, args.max_new_tokens, verbose=True)
        grade_reply(reply, OPENING_ANSWER)
        print("\n  b) In the book's prompt, which asks for the result in a box:\n")
        print("  " + render_prompt(OPENING).replace("\n", "\n  "))
        reply = generate_text_stream_concat(model, tokenizer, render_prompt(OPENING), device, args.max_new_tokens,
                                            verbose=True)
        grade_reply(reply, OPENING_ANSWER)

        section(f"4. The base model on the first {n} problems, with each of the chapter's three prompts")
        print("  question: the book's prompt   problem: the same, with 'Problem' for 'Question'   none: the problem "
              "alone\n")
        for style in STYLES:
            path = HERE / f"math500-base-{style}.jsonl"
            start = time.time()
            right, total, _ = evaluate_math500_stream(model, tokenizer, device, math_data[:n], out_path=path,
                                                      max_new_tokens=args.max_new_tokens, style=style,
                                                      label=f"base, {style}")
            runs[("base", style)] = (right, total, time.time() - start, read_log(path))
            print()
        model = tokenizer = None
        free_memory(device)

    if "reasoning" in models:
        section(f"5. The thinking model on the same {n} problems, with the book's prompt")
        print("  Qwen3 0.6B from Lesson 24: the same size, after Qwen's post-training. It writes its thinking")
        print("  between <think> and </think> first: about 25 seconds a problem on your Mac's GPU.\n")
        model, tokenizer = load("reasoning", device)
        path = HERE / "math500-reasoning-question.jsonl"
        start = time.time()
        right, total, _ = evaluate_math500_stream(model, tokenizer, device, math_data[:n], out_path=path,
                                                  max_new_tokens=args.max_new_tokens, style="question",
                                                  label="thinking")
        runs[("reasoning", "question")] = (right, total, time.time() - start, read_log(path))
        model = tokenizer = None
        free_memory(device)

    section("6. Problem by problem, with the book's prompt")
    columns = [which for which in models if (which, "question") in runs]
    print(f"  {'#':<4}{'level':<7}{'right answer':<26}" + "".join(f"{NAMES[w]:<30}" for w in columns))
    for i in range(min(n, 20)):
        row = math_data[i]
        cells = ""
        for which in columns:
            record = runs[(which, "question")][3][i]
            mark = "✅" if record["correct"] else "❌"
            cells += f"{mark} {short(record['extracted'], 26):<27}"
        print(f"  {i + 1:<4}{row['level']:<7}{short(row['answer'], 24):<26}{cells}")
    if n > 20:
        print(f"  ... all {n} are in the logs")

    section(f"7. Your scores next to the book's (the first {n} problems)")
    print(f"  {'model':<11}{'prompt':<11}{'right':<10}{'tokens/reply':<15}{'time':<11}the book")
    for (which, style), (right, total, seconds, records) in runs.items():
        tokens = sum(r["num_tokens"] for r in records) / max(len(records), 1)
        print(f"  {NAMES[which]:<11}{style:<11}{f'{right}/{total}':<10}{tokens:<15,.0f}"
              f"{f'{seconds / 60:.1f} min':<11}{book_result(which, style, n)}")
    if n == 10:
        print("  The book: a Mac Mini M4's GPU. Its newer run gave the base model 3/10; on its CPU and on an NVIDIA")
        print("  GPU, 3/10 for the base model and 9/10 for the thinking one. Greedy decoding takes the likeliest")
        print("  token, and 16-bit rounding differs between chips and PyTorch versions, so a reply can go another")
        print("  way: a problem or two either side of the book's number is normal.")

    print("\nWhat it shows")
    base, thinking = runs.get(("base", "question")), runs.get(("reasoning", "question"))
    if base and thinking:
        base_tokens = sum(r["num_tokens"] for r in base[3]) / len(base[3])
        thinking_tokens = sum(r["num_tokens"] for r in thinking[3]) / len(thinking[3])
        ratio = thinking_tokens / max(base_tokens, 1)
        times = f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}"
        print(f"  - Thinking: {base[0]}/{n} became {thinking[0]}/{n}, with the same size and the same pre-training, "
              f"for {times} times")
        print("    the tokens per reply. Qwen trained its small models to think by distillation from its big ones;")
        print("    this book does it with reinforcement learning (chapters 6 and 7) and distillation (chapter 8).")
    if all(("base", style) in runs for style in STYLES):
        scores = [runs[("base", style)][0] for style in STYLES]
        print(f"  - The base model's score moved with the prompt alone: {', '.join(f'{s}/{n}' for s in scores)} "
              "(question, problem, none).")
        print("    A benchmark score means little without its prompt. On all 500, the book's base model goes")
        print("    from 15.3% to 31.2% with the 'problem' prompt; its thinking model hardly changes.")
    if n < 100:
        print(f"  - {n} problems is a small sample. On all 500 the book gets 15.3% for the base model and 48.2%")
        print("    for the thinking one: both do better on the first ten than on the rest." +
              (" Try --problems 50." if n < 50 else ""))
    misses = [(which, r) for (which, style), run in runs.items() if style == "question" for r in run[3]
              if not r["correct"]]
    if misses:
        which, record = misses[-1]
        print(f"\nA miss, to read (the {NAMES[which]} model, problem {record['index']}): was it the model or the "
              "grader?")
        print(f"  Right answer: {record['gtruth_answer']}")
        print(f"  Taken out:    {short(record['extracted'], 80)}")
        print(f"  The reply's end: ...{short(record['generated_text'][-400:], 400)}")
    print(f"\nEvery reply is in {HERE.name}/math500-*.jsonl, one JSON record per line.")


if __name__ == "__main__":
    main()
