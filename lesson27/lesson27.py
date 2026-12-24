r"""
Lesson 27: grading a model's math
(Build a Reasoning Model (From Scratch), chapter 3: Evaluating reasoning models)

Sebastian Raschka's second book is about reasoning models. Its chapter 2 loads Qwen3 0.6B and
generates text with a KV cache, which you did in Lessons 24 and 25. This lesson is chapter 3.

A reasoning model learns on problems whose answer a program can check. That program is a
verifier: it reads the model's reply, finds the final answer, and decides whether it equals the
right one. Chapters 6 and 7 train with it as the reward (reinforcement learning with verifiable
rewards, the way DeepSeek-R1 was trained). Here it scores Qwen3 0.6B on MATH-500, 500
competition math problems, before and after Qwen taught the model to think:

    reply -> the last \boxed{...} -> LaTeX into plain math -> the same value? -> a score on MATH-500
             (exercises 1-3)         (4-5)                    (6-9)             (10-11)

Run the checker (no download):
    python check27.py
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from tokenize import TokenError

import torch
from sympy import simplify
from sympy.core.sympify import SympifyError
from sympy.parsing import sympy_parser as spp
from sympy.polys.polyerrors import PolynomialError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson25"))
from lesson25 import (QWEN3_CONFIG_06B, Printer, Qwen3Model, Qwen3Tokenizer,  # noqa: E402  (also lesson 24)
                      generate_cached_stream, load_weights_into_qwen, pick_device)


# ---------------------------------------------------------------------------
# Exercises 1 and 2: the answer in the box
# ---------------------------------------------------------------------------
#
#   The prompt asks for the final result as \boxed{ANSWER}, the way MATH's own solutions end.
#   A box can hold braces of its own, \boxed{\frac{14}{3}}, so the first } isn't always its end.
#   The book counts instead: depth 1 after the box's {, one deeper at every {, one less at
#   every }. Where the depth is back to 0, the box ends.
#   1. what does a } do to the depth?
#   2. the loop stops one step past the box's closing }. Which slice is only what's inside?

def get_last_boxed(text):
    boxed_start_idx = text.rfind(r"\boxed")          # the last box: a model can box a step on the way
    if boxed_start_idx == -1:
        return None
    current_idx = boxed_start_idx + len(r"\boxed")
    while current_idx < len(text) and text[current_idx].isspace():      # "\boxed {3}" is fine too
        current_idx += 1
    if current_idx >= len(text) or text[current_idx] != "{":
        return None
    current_idx += 1
    brace_depth = 1
    content_start_idx = current_idx
    while current_idx < len(text) and brace_depth > 0:
        char = text[current_idx]
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth = brace_depth - 1
        current_idx += 1
    if brace_depth != 0:                                 # the reply stopped inside the box
        return None
    return text[content_start_idx:current_idx - 1]


# ---------------------------------------------------------------------------
# Exercise 3: no box? Then the last number
# ---------------------------------------------------------------------------
#
#   A model that forgets the box often still ends with its answer: "... so x = 14/3."
#   3. RE_NUMBER.findall lists every number in the reply, in order. Which one is the answer?

RE_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")      # -3, 14/3, 0.25, 1e-3


def extract_final_candidate(text, fallback="number_then_full"):
    """The box's content; else the last number; else the whole text. fallback=None: the box only."""
    result = ""
    if text:
        boxed = get_last_boxed(text.strip())
        if boxed:
            result = boxed.strip().strip("$ ")
        elif fallback in ("number_then_full", "number_only"):
            numbers = RE_NUMBER.findall(text)
            if numbers:
                result = numbers[-1]
            elif fallback == "number_then_full":
                result = text
    return result


# ---------------------------------------------------------------------------
# Exercises 4 and 5: LaTeX into math that Python can read
# ---------------------------------------------------------------------------
#
#   \dfrac{14}{3}, \frac{28}{6} and 14/3 are the same number. SymPy, Python's algebra library
#   (it came with PyTorch), can tell, but it reads Python, not LaTeX. So first the book rewrites
#   the LaTeX: no $, \left or \right, no degree signs, \sqrt{13} into sqrt(13), and
#   4. \frac{top}{bottom} into a division. Keep both parts in brackets: \frac{1+2}{3} is (1+2)/3,
#      not 1+2/3, which is 1.67.
#   5. 2^3 is a power in LaTeX. How does Python write it?

LATEX_FIXES = [                    # LaTeX that changes how an answer looks, not its value
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),      # thin spaces
    (r"\\cdot", "*"),
    (r"\u00B7|\u00D7", "*"),       # the signs · and ×
    (r"\\\^\\circ", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"°", ""),
]
RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")             # chat tokens like <|im_end|>
SUPERSCRIPT_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁽": "(", "⁾": ")",
}


def normalize_text(text):
    if not text:
        return ""
    text = RE_SPECIAL.sub("", text).strip()
    text = text.replace("\u2212", "-")                       # the Unicode minus sign (the book's exercise 3.1)
    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)     # a multiple-choice label: "c. 3" is 3
    if match:
        text = match.group(1)
    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)       # 90^{\circ}
    text = re.sub(r"\^\s*\\circ", "", text)                 # 90^\circ
    text = text.replace("°", "")
    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)       # \text{Evelyn} is Evelyn
    if match:
        text = match.group("x")
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)         # \( \) \[ \]
    for pattern, replacement in LATEX_FIXES:
        text = re.sub(pattern, replacement, text)

    def convert_superscripts(s, base=None):                 # 2² is 2**2
        converted = "".join(SUPERSCRIPT_MAP.get(ch, ch) for ch in s)
        return converted if base is None else f"{base}**{converted}"

    text = re.sub(r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
                  lambda m: convert_superscripts(m.group(2), base=m.group(1)), text)
    text = convert_superscripts(text)
    text = text.replace("\\%", "%").replace("$", "").replace("%", "")         # 50% is 50, not 1/2
    text = re.sub(r"\\sqrt\s*\{([^}]*)\}", lambda m: f"sqrt({m.group(1)})", text)     # \sqrt{13}
    text = re.sub(r"\\sqrt\s+([^\\\s{}]+)", lambda m: f"sqrt({m.group(1)})", text)    # \sqrt 13

    def as_division(match):                                 # match.group(1) is the top, group(2) the bottom
        return f"({match.group(1)})/({match.group(2)})"

    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", as_division, text)       # \frac{14}{3}
    text = re.sub(r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)", as_division, text)           # \frac 14 3
    text = text.replace("^", "**")
    text = re.sub(r"(?<=\d)\s+(\d+/\d+)", lambda m: "+" + m.group(1), text)         # 4 2/3 is 4+2/3
    text = re.sub(r"(?<=\d),(?=\d\d\d(\D|$))", "", text)                          # 1,234 is 1234
    return text.replace("{", "").replace("}", "").strip().lower()


# ---------------------------------------------------------------------------
# Exercise 6: the same value, written differently
# ---------------------------------------------------------------------------
#
#   SymPy turns text into math: "(28)/(6)" becomes the number 14/3, and "2x" is 2 times x.
#   Two answers are the same when their difference is 0. SymPy doesn't always see that by
#   itself: (x+1)**2 - (x**2+2*x+1) stays as it is written until you ask it to simplify.
#   6. when are the two answers equal?

def sympy_parser(expr):
    """The text as a SymPy expression, or None if it isn't math. parse_expr runs the text as Python
    code (with eval): fine for your own model's math, not for text you don't trust."""
    if expr is None or len(expr) > 2000:                     # long garbage from a badly trained model
        return None
    try:
        return spp.parse_expr(
            expr,
            transformations=(*spp.standard_transformations, spp.implicit_multiplication_application),
            evaluate=True)                                   # 2x is 2*x, and 2+3 becomes 5
    except (SympifyError, SyntaxError, TypeError, AttributeError, IndexError, TokenError, ValueError,
            PolynomialError):
        return None


def equality_check(expr_gtruth, expr_pred):
    if expr_gtruth == expr_pred:                             # the same text: no need for SymPy
        return True
    gtruth, pred = sympy_parser(expr_gtruth), sympy_parser(expr_pred)
    if gtruth is not None and pred is not None:
        try:
            return simplify(gtruth - pred) == 0
        except (SympifyError, TypeError):
            pass
    return False


# ---------------------------------------------------------------------------
# Exercises 7 to 9: answers in parts
# ---------------------------------------------------------------------------
#
#   Some answers have parts: MATH-500's first one is a point, (3, pi/2). SymPy can't subtract
#   a point from a point, so the book compares them part by part.
#   7. "(14/3, 2/3)" into ["14/3", "2/3"]: drop the brackets, then split at the commas.
#   8. zip stops at the shorter list, so (1, 2, 3) would pass for (1, 2). Compare the lengths.
#   9. every pair of parts must be the same value.

def split_into_parts(text):
    result = [text]
    if text:
        if len(text) >= 2 and text[0] in "([" and text[-1] in ")]" and "," in text[1:-1]:   # (a, b) or [a, b]
            items = [p.strip() for p in text[1:-1].split(",")]
            if all(items):                                   # "(1,)" stays one part
                result = items
    else:
        result = []
    return result


def grade_answer(pred_text, gt_text):
    """True if the model's answer (already out of its reply) is the right one."""
    result = False
    if pred_text is not None and gt_text is not None:
        gt_parts = split_into_parts(normalize_text(gt_text))
        pred_parts = split_into_parts(normalize_text(pred_text))
        if gt_parts and pred_parts and len(gt_parts) == len(pred_parts):
            result = all(equality_check(gt, pred) for gt, pred in zip(gt_parts, pred_parts))
    return result


# ---------------------------------------------------------------------------
# Given: the book's test cases, its prompt, MATH-500, and the two models
# ---------------------------------------------------------------------------

BOOK_TESTS = [                        # the chapter's 16 test cases, then 4 from its exercise 3.1
    ("check_1", "3/4", r"\frac{3}{4}", True),
    ("check_2", "(3)/(4)", r"3/4", True),
    ("check_3", r"\frac{\sqrt{8}}{2}", "sqrt(2)", True),
    ("check_4", r"\( \frac{1}{2} + \frac{1}{6} \)", "2/3", True),
    ("check_5", "(1, 2)", r"(1,2)", True),
    ("check_6", "(2, 1)", "(1, 2)", False),
    ("check_7", "(1, 2, 3)", "(1, 2)", False),
    ("check_8", "0.5", "1/2", True),
    ("check_9", "0.3333333333", "1/3", False),
    ("check_10", "1,234/2", "617", True),
    ("check_11", r"\text{2/3}", "2/3", True),
    ("check_12", "50%", "1/2", False),
    ("check_13", r"2\cdot 3/4", "3/2", True),
    ("check_14", r"90^\circ", "90", True),
    ("check_15", r"\left(\frac{3}{4}\right)", "3/4", True),
    ("check_16", r"2²", "2**2", True),
    ("check_17", "[1, 2]", "(1, 2)", True),
    ("check_18", "1e-3", "0.001", True),
    ("check_19", "(-3)^2", "9", True),
    ("check_20", "\u22121", "-1", True),          # a Unicode minus sign, which looks like -
]


def run_demos_table(tests):
    """The book's table: every test case through grade_answer."""
    rows = [("Test", "Expect", "Got", "Status")]
    for name, pred, gtruth, expect in tests:
        got = grade_answer(pred, gtruth)
        rows.append((name, str(expect), str(got), "PASS" if got == expect else "FAIL"))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    passed = sum(row[3] == "PASS" for row in rows[1:])
    print(f"\nPassed {passed}/{len(rows) - 1}")
    return passed


def render_prompt(problem, style="question"):
    """The book's prompt ("question"), and the two others its chapter tries ("problem", "none")."""
    if style == "question":
        return ("You are a helpful math assistant.\n"
                "Answer the question and write the final result on a new line as:\n"
                "\\boxed{ANSWER}\n\n"
                f"Question:\n{problem}\n\nAnswer:")
    if style == "problem":
        return ("You are a helpful math assistant.\n"
                "Solve the problem and write the final result on a new line as:\n"
                "\\boxed{ANSWER}\n\n"
                f"Problem:\n{problem}\n\nAnswer:")
    if style == "none":
        return problem
    raise ValueError(f"style must be question, problem or none, not {style}")


MATH500_URL = ("https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/main/ch03/"
               "01_main-chapter-code/math500_test.json")


def load_math500_test(local_path=Path(__file__).resolve().parent / "math500_test.json"):
    """MATH-500 (the book's copy, 0.5 MB, downloaded once): problem, solution, answer, subject, level."""
    local_path = Path(local_path)
    if not local_path.exists():
        part = local_path.with_suffix(".part")
        urllib.request.urlretrieve(MATH500_URL, part)
        part.rename(local_path)
    return json.loads(local_path.read_text(encoding="utf-8"))


BASE_REPO = "Qwen/Qwen3-0.6B-Base"    # pre-trained only: it continues text (1.2 GB, downloaded once)
REASONING_REPO = "Qwen/Qwen3-0.6B"    # the same model after Qwen's post-training: it thinks (Lesson 24)


def load_model_and_tokenizer(which_model, device):
    """The book's two models in your Lesson 25 Qwen3Model, each with its tokenizer."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    if which_model not in ("base", "reasoning"):
        raise ValueError(f"which_model must be base or reasoning, not {which_model}")
    repo = BASE_REPO if which_model == "base" else REASONING_REPO
    weights_path = hf_hub_download(repo, "model.safetensors")
    tokenizer_path = hf_hub_download(repo, "tokenizer.json")
    if which_model == "base":           # plain text in, no chat format: how a base model is used
        tokenizer = Qwen3Tokenizer(tokenizer_path, repo_id=repo, apply_chat_template=False)
    else:                               # a chat turn that leaves room to think first
        tokenizer = Qwen3Tokenizer(tokenizer_path, repo_id=repo, apply_chat_template=True,
                                   add_generation_prompt=True, add_thinking=True)
    model = Qwen3Model(QWEN3_CONFIG_06B)
    weights = load_file(weights_path)
    load_weights_into_qwen(model, model.cfg, weights)      # your Lesson 24 function
    del weights
    model.to(device)
    model.eval()
    return model, tokenizer


def generate_text_stream_concat(model, tokenizer, prompt, device, max_new_tokens, verbose=False):
    """The reply to a prompt, as text: your Lesson 25 generator (greedy, with the KV cache)."""
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
    printer = Printer(tokenizer) if verbose else None
    generated_ids = []
    for token in generate_cached_stream(model, input_ids, max_new_tokens, eos_token_id=tokenizer.eos_token_id):
        generated_ids.append(token.item())
        if printer:
            printer.add(generated_ids[-1])
    if printer:
        printer.finish()
        print()
    return tokenizer.decode(generated_ids)


# ---------------------------------------------------------------------------
# Exercises 10 and 11: a score on MATH-500
# ---------------------------------------------------------------------------
#
#   Every problem goes the same way: the prompt, the model's reply, then your verifier. The log
#   keeps every reply, so you can read why an answer was marked wrong: the model, or the grader?
#   10. the answer, out of the reply (exercise 3's function)
#   11. right or wrong? (exercise 9's function: the model's answer first, then the right one)

def evaluate_math500_stream(model, tokenizer, device, math_data, out_path=None, max_new_tokens=2048,
                            verbose=False, style="question", label="MATH-500"):
    if out_path is None:
        out_path = Path(f"math500-{str(device).replace(':', '-')}.jsonl")
    num_examples, num_correct, total_len = len(math_data), 0, 0
    start_time = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(math_data, start=1):
            prompt = render_prompt(row["problem"], style)
            gen_text = generate_text_stream_concat(model, tokenizer, prompt, device, max_new_tokens, verbose)
            num_tokens = len(tokenizer.encode(gen_text, chat_wrapped=False))     # the book's exercise 3.2
            total_len += num_tokens
            extracted = extract_final_candidate(gen_text)
            is_correct = grade_answer(extracted, row["answer"])
            num_correct += int(is_correct)
            record = {"index": i, "problem": row["problem"], "gtruth_answer": row["answer"],
                      "generated_text": gen_text, "extracted": extracted, "correct": bool(is_correct),
                      "num_tokens": num_tokens}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            eta = (time.time() - start_time) / i * (num_examples - i)
            print(f"{label}: {i}/{num_examples} done, {num_correct} right | ETA {eta / 60:.1f} min   ",
                  end="\r", flush=True)
    minutes = (time.time() - start_time) / 60
    acc = num_correct / num_examples if num_examples else 0.0
    print(f"\nAccuracy: {acc * 100:.1f}% ({num_correct}/{num_examples})")
    print(f"Total time: {minutes:.1f} min")
    print(f"Average response length: {total_len / max(num_examples, 1):.1f} tokens")
    print(f"Logs written to: {out_path}")
    return num_correct, num_examples, acc
