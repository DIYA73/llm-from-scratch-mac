"""Checker for Lesson 27 (no download needed).  Run:  python check27.py"""
import contextlib
import io
import json
import tempfile
import traceback
from pathlib import Path

import lesson27 as L

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson27.py")]
    blanks = [f for f in mine if f.line and "____" in f.line]
    return (blanks or mine or frames)[-1]


def check(name, test):
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except (NameError, AttributeError) as error:
        frame = lesson_frame(error)
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson27.py"
                  f" (answers27.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson27.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def expect(function, cases):
    """cases: (argument, what it should give, what the case is about)"""
    for argument, want, what in cases:
        got = function(argument)
        assert got == want, f"{what}: {function.__name__}({argument!r}) should give {want!r}, not {got!r}"


# --- 1. the answer in the box -------------------------------------------------

def test_box():
    one = L.get_last_boxed(r"\boxed{3}")
    if one is None:
        raise AssertionError("the box never closed, so you got None. A } closes a brace: the depth goes one "
                             "down, brace_depth - 1")
    if one.endswith("}"):
        raise AssertionError(f"you got {one!r}: the box's closing }} is still there. The loop stops one step "
                             "past it, so end the slice at current_idx - 1")
    if one == "":
        raise AssertionError("you got '' for \\boxed{3}: the slice ends too early. The loop stops one step past "
                             "the closing }, so end it at current_idx - 1")
    if L.get_last_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1":
        raise AssertionError("the box ended at the first }. A } closes one { only: the depth goes one down, "
                             "brace_depth - 1")
    expect(L.get_last_boxed, [
        (r"\boxed{3}", "3", "one box"),
        (r"So $a^2+b^2 = \boxed{\dfrac{14}{3}}$.", r"\dfrac{14}{3}", "a box with braces inside"),
        (r"First \boxed{2}, then \boxed{5}", "5", "two boxes: the last one"),
        (r"\boxed {7}", "7", "a space before the {"),
        (r"\boxed{\frac{1}{2}", None, "a box that never closes"),
        ("no box here", None, "no box"),
        (r"\boxed 3", None, "no { after the box"),
    ])
    return r"\boxed{\dfrac{14}{3}} gives \dfrac{14}{3}, the last box wins, an unclosed box gives None"


# --- 2. no box: the last number -------------------------------------------------

def test_last_number():
    reply = "Each box holds 3 apples, so 5 boxes hold 15"
    got = L.extract_final_candidate(reply)
    if got == "3":
        raise AssertionError("you took the first number. The answer comes last: numbers[-1]")
    expect(L.extract_final_candidate, [
        (reply, "15", "no box"),
        ("so x = -14/3.", "-14/3", "a fraction with a minus sign"),
        ("I have no idea", "I have no idea", "no box and no number: the whole reply"),
    ])
    assert L.extract_final_candidate("no number here", fallback="number_only") == "", (
        "fallback='number_only' with no number should give ''")
    assert L.extract_final_candidate("the answer is 4", fallback=None) == "", "fallback=None looks at the box only"
    assert results[0], "first fix 1 above: extract_final_candidate looks for the box with get_last_boxed"
    expect(L.extract_final_candidate, [
        (r"From 2 and 7 we get \boxed{\frac{1}{2}}, then 9", r"\frac{1}{2}", "a box beats any number"),
        (r"\boxed{ $14/3.$ }", "14/3.", "the box's content without the $ and the spaces"),
    ])
    return "a box beats any number, else the last number, else the whole reply"


# --- 3. LaTeX into math ---------------------------------------------------------

def test_normalize():
    try:
        frac = L.normalize_text(r"\frac{1+2}{3}")
    except TypeError as error:
        raise AssertionError(f"as_division must return the new text, a string like '(1+2)/(3)' ({error})") from None
    if frac == "1+2/3":
        raise AssertionError("1+2/3 is 1 + 2/3 = 1.67, not 1. Keep each part in brackets: (top)/(bottom), "
                             "with match.group(1) and match.group(2)")
    power = L.normalize_text("2^3")
    if power != "2**3":
        raise AssertionError(f"'2^3' became {power!r}. In Python a power is 2**3: replace ^ with **")
    expect(L.normalize_text, [
        (r"\frac{1+2}{3}", "(1+2)/(3)", "a fraction with a sum on top"),
        (r"\dfrac{14}{3}", "(14)/(3)", "\\dfrac is \\frac"),
        (r"\frac 1 2", "(1)/(2)", "\\frac without braces"),
        (r"$\left(\frac{3}{4}\right)$", "((3)/(4))", "no $, \\left or \\right"),
        (r"x^{2}", "x**2", "a power in braces"),
        (r"3\sqrt{13}", "3sqrt(13)", "a square root"),
        (r"90^\circ", "90", "degrees"),
        ("1,234", "1234", "a thousands comma"),
        (r"\text{Evelyn}", "evelyn", "a word in \\text"),
        ("4 2/3", "4+2/3", "a mixed number"),
    ])
    return r"\frac{1+2}{3} becomes (1+2)/(3), 2^3 becomes 2**3, and $, \left, \right are gone"


# --- 4. the same value ------------------------------------------------------------

def test_equality():
    if not L.equality_check("(14)/(3)", "28/6"):
        raise AssertionError("(14)/(3) and 28/6 are the same number, so their difference is 0: "
                             "simplify(gtruth - pred) == 0")
    if not L.equality_check("(x+1)**2", "x**2+2*x+1"):
        raise AssertionError("(x+1)**2 and x**2+2*x+1 are the same: their difference is 0 once SymPy simplifies "
                             "it, simplify(gtruth - pred)")
    for a, b in [("0.5", "(1)/(2)"), ("sqrt(8)/2", "sqrt(2)"), ("2x", "x+x"), ("-q + p", "p - q")]:
        assert L.equality_check(a, b), f"{a} and {b} are the same value, but equality_check says no"
    for a, b in [("14/3", "15/3"), ("(x+1)**2", "x**2+1"), ("1", "1+((")]:
        assert not L.equality_check(a, b), f"{a} and {b} aren't the same, but equality_check says yes"
    return "28/6 equals (14)/(3), 2x equals x+x, (x+1)**2 equals x**2+2*x+1, and 14/3 isn't 15/3"


# --- 5. answers in parts -------------------------------------------------------------

def test_parts():
    parts = L.split_into_parts("(1, 2)")
    if parts and parts[0].startswith("("):
        raise AssertionError(f"you got {parts}: the brackets are still there. Split text[1:-1], the text without "
                             "its first and last character")
    expect(L.split_into_parts, [
        ("(1, 2)", ["1", "2"], "a point"),
        ("[a,b]", ["a", "b"], "a list"),
        ("3", ["3"], "one number"),
        ("(x)", ["(x)"], "brackets without a comma"),
        ("(1,)", ["(1,)"], "an empty part"),
        ("", [], "nothing"),
    ])
    assert results[2] and results[3], ("first fix 3 and 4 above: grade_answer uses normalize_text and "
                                       "equality_check")
    if L.grade_answer("(1, 2, 3)", "(1, 2)"):
        raise AssertionError("(1, 2, 3) passed for (1, 2): zip stopped at the shorter list. Compare the two "
                             "lengths: len(pred_parts)")
    if L.grade_answer("(1, 3)", "(1, 2)"):
        raise AssertionError("(1, 3) passed for (1, 2): every pair of parts must be equal, "
                             "all(equality_check(gt, pred) ...)")
    if not L.grade_answer("(14/3, 2/3)", "(14/3, 4/6)"):
        raise AssertionError("(14/3, 2/3) should pass for (14/3, 4/6): compare each pair as math with "
                             "equality_check(gt, pred), not as text")
    for pred, gt, want in [(r"\left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)", True),
                           (r"(3, \frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)", True),
                           ("(2, 1)", "(1, 2)", False), (r"\frac{14}{3}", "14/3", True),
                           ("", "3", False), (None, "3", False)]:
        got = L.grade_answer(pred, gt)
        assert got == want, f"grade_answer({pred!r}, {gt!r}) should give {want}, not {got}"
    return "(14/3, 2/3) passes for (14/3, 4/6); (1, 2, 3) and (2, 1) don't pass for (1, 2)"


# --- 6. the book's test cases -----------------------------------------------------------

def test_book_table():
    assert all(results), "first fix the ❌ above"
    failed = [name for name, pred, gt, want in L.BOOK_TESTS if L.grade_answer(pred, gt) != want]
    assert not failed, f"these cases don't give what the book expects: {', '.join(failed)}"
    return f"{len(L.BOOK_TESTS)}/{len(L.BOOK_TESTS)} pass: the chapter's 16 and its exercise's 4"


# --- 7. a score ---------------------------------------------------------------------------

class WordTokenizer:
    """One token per word: enough to count a reply's length."""
    def encode(self, text, chat_wrapped=None):
        return text.split()


PROBLEMS = [
    {"problem": r"If $f(x) = \frac{3x-2}{x-2}$, what is $f(-2) +f(-1)+f(0)$?", "answer": r"\frac{14}{3}"},
    {"problem": "How many positive whole-number divisors does 196 have?", "answer": "9"},
    {"problem": "Which point is it?", "answer": "(1, 2)"},
    {"problem": "What is the distance between $(2, -6)$ and $(-4, 3)$?", "answer": r"3\sqrt{13}"},
]
REPLIES = [r" f(-2) = 2, f(-1) = 5/3 and f(0) = 1, so the sum is \boxed{\dfrac{14}{3}}",
           " 196 = 2^2 * 7^2 has (2+1)(2+1) divisors, so 9",
           r" \boxed{(2, 1)}",
           r" \boxed{\sqrt{117}}"]


def test_score():
    assert all(results), "first fix the ❌ above"
    prompts = []

    def fake_generate(model, tokenizer, prompt, device, max_new_tokens, verbose=False):
        prompts.append(prompt)
        return REPLIES[len(prompts) - 1]

    real = L.generate_text_stream_concat
    L.generate_text_stream_concat = fake_generate
    try:
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                score = L.evaluate_math500_stream(None, WordTokenizer(), "cpu", PROBLEMS, out_path=log)
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    finally:
        L.generate_text_stream_concat = real
    assert prompts == [L.render_prompt(p["problem"]) for p in PROBLEMS], "every problem goes in the book's prompt"
    extracted = [r["extracted"] for r in records]
    if extracted[0] == REPLIES[0]:
        raise AssertionError("the whole reply was graded. Take the answer out of it first: "
                             "extract_final_candidate(gen_text)")
    if extracted[1] in (None, ""):
        raise AssertionError("the second reply has no box, so nothing came out of it. extract_final_candidate "
                             "takes the last number then: extract_final_candidate(gen_text)")
    assert extracted == [r"\dfrac{14}{3}", "9", "(2, 1)", r"\sqrt{117}"], f"the answers taken out: {extracted}"
    correct = [r["correct"] for r in records]
    assert correct == [True, True, False, True], (
        f"right or wrong should be [True, True, False, True], not {correct}: grade_answer(extracted, row['answer'])")
    assert score[:2] == (3, 4) and abs(score[2] - 0.75) < 1e-9, f"the score should be (3, 4, 0.75), not {score}"
    assert [r["num_tokens"] for r in records] == [len(t.split()) for t in REPLIES], "each reply's length"
    return "3 of 4 fake replies right: a box, a last number, a wrong point, and sqrt(117), which is 3 sqrt(13)"


print("Lesson 27 checker\n")
check("1. the answer in the box", test_box)
check("2. no box: the last number", test_last_number)
check("3. LaTeX into math", test_normalize)
check("4. the same value, written differently", test_equality)
check("5. answers in parts", test_parts)
check("6. the book's test cases", test_book_table)
check("7. a score on fake replies", test_score)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nWhere a grader like yours is wrong (the book's is too)")
    spots = [(r"4\frac{2}{3}", r"\frac{14}{3}", "right", "a mixed number, 4 and 2/3; SymPy reads 4 times 2/3"),
             (r"4\frac{2}{3}", r"\frac{8}{3}", "wrong", "the same misreading: 4 times 2/3 is 8/3"),
             (r"\$42", "42", "right", "the $ goes, its \\ stays, and \\42 isn't a number"),
             (r"\pi/2", r"\frac{\pi}{2}", "right", "SymPy can't read \\pi, so only the same text passes"),
             ("x = 14/3", r"\frac{14}{3}", "right", "an equation isn't a value"),
             ("4.6667", r"\frac{14}{3}", "maybe", "close isn't equal: right only if it asked for 4 decimals")]
    print(f"  {'the answer':<14}{'right one':<15}{'graded':<8}{'the model':<11}why")
    for pred, gt, truth, why in spots:
        mark = "✅" if L.grade_answer(pred, gt) else "❌"
        print(f"  {pred:<14}{gt:<15}{mark:<7}{truth:<11}{why}")
    print("  In chapters 6 and 7 the grade becomes the reward. A grader that passes 4\\frac{2}{3} for 8/3 pays")
    print("  for a wrong answer, and a model trained on its rewards can learn to exploit such mistakes (reward")
    print("  hacking). So the demo logs every reply: when an answer is marked wrong, read it, and see whether")
    print("  the model or the grader made the mistake.")
    print("\nNext (downloads MATH-500, 0.5 MB, and Qwen3 0.6B Base, 1.2 GB, once):")
    print("  python demo27.py")
else:
    print("Fix the first ❌, then run the checker again.")
