"""Checker for Lesson 29 (no download needed).  Run:  python check29.py"""
import contextlib
import io
import json
import math
import tempfile
import traceback
from pathlib import Path

import torch

import lesson29 as L
import lesson28                  # importing lesson29 put lessons 24 to 28 on the path

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson29.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson29.py"
                  f" (answers29.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson29.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# --- 1. a rule-based score ----------------------------------------------------------

def test_heuristic():
    short = L.heuristic_score(r"\boxed{83}")
    if abs(short - 2.0) < 1e-9:
        raise AssertionError("a boxed answer got exactly 2: the brevity bonus is missing, "
                             "1.5 * math.exp(-len(answer) / brevity_bonus)")
    if short > 10:
        raise AssertionError(f"a 10-character reply scored {short:.1f}: the bonus should fall as the reply grows, "
                             "math.exp(-len(answer) / brevity_bonus), with a minus")
    long_reply = "x" * 1409 + r"\boxed{83}"                     # 1,419 characters, like the book's first reply
    mid_reply = "x" * 523 + r"\boxed{83}"                       # 533 characters, like its second
    want = [(r"\boxed{83}", 2 + 1.5 * math.exp(-10 / 500), "a short boxed answer"),
            (long_reply, 2.088, "a boxed answer in 1,419 characters (the book: 2.088)"),
            (mid_reply, 2.517, "a boxed answer in 533 characters (the book: 2.517)"),
            ("so x is 83", 1 + 1.5 * math.exp(-10 / 500), "a number but no box"),
            ("I have no idea", 1.5 * math.exp(-14 / 500), "no box and no number")]
    for text, score, what in want:
        got = L.heuristic_score(text)
        assert abs(got - score) < 2e-3, f"{what}: should score {score:.3f}, not {got:.3f}"
    return f"a short boxed answer scores {short:.3f}; the book's two replies, 2.088 and 2.517"


# --- tiny models for 2 to 8 ------------------------------------------------------------

class CharTokenizer:
    """Letters a to f are tokens 0 to 5."""
    def encode(self, text, chat_wrapped=None):
        return [ord(c) - ord("a") for c in text]

    def decode(self, ids):
        return "".join(chr(i + ord("a")) for i in ids)


class BigramModel(torch.nn.Module):
    """The next token's logits depend only on the current token: a row of TABLE."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.table = torch.randn(6, 6) * 2

    def forward(self, idx, cache=None):
        return self.table[idx]


MODEL, TOKENIZER = BigramModel(), CharTokenizer()


def expected(text):
    ids = TOKENIZER.encode(text)
    probas = torch.softmax(MODEL.table, dim=-1)
    return torch.tensor([probas[a, b].item() for a, b in zip(ids, ids[1:])])


# --- 2. how likely a text is ----------------------------------------------------------------

def test_probas():
    per_token, joint = L.calc_next_token_probas(MODEL, TOKENIZER, "abcab", "cpu")
    if per_token.dim() != 1:
        raise AssertionError(f"you got a {tuple(per_token.shape)} table: one probability per position, "
                             "all_probas[t_idx, next_ids], takes row t and column next_ids[t]")
    want = expected("abcab")
    probas = torch.softmax(MODEL.table, dim=-1)
    ids = TOKENIZER.encode("abcab")
    same_token = torch.tensor([probas[a, a].item() for a in ids[:-1]])
    if torch.allclose(per_token, same_token, atol=1e-5):
        raise AssertionError("those are the probabilities of each token again, not of the one after it: index "
                             "with next_ids")
    assert torch.allclose(per_token, want, atol=1e-5), f"the per-token probabilities: {per_token.tolist()}"
    if abs(joint.item() - want.sum().item()) < 1e-6:
        raise AssertionError("you added the probabilities: a text's probability is their product, torch.prod")
    assert abs(joint.item() - want.prod().item()) < 1e-7, f"the joint probability should be {want.prod():.3e}"
    return f"'abcab': 4 next-token probabilities, joint {joint.item():.2e}"


# --- 3. the same with log-probabilities ---------------------------------------------------------

def test_logprobas():
    per_token, joint = L.calc_next_token_logprobas(MODEL, TOKENIZER, "abcab", "cpu")
    want = expected("abcab")
    if (per_token > 0).all():
        raise AssertionError("those are probabilities: a log-probability is negative (the log of a number "
                             "below 1), torch.log_softmax(logits, dim=-1)")
    assert torch.allclose(per_token, want.log(), atol=1e-5), f"the per-token log-probabilities: {per_token.tolist()}"
    if abs(joint.item() - want.log().prod().item()) < 1e-6:
        raise AssertionError("you multiplied the logs: logs add up, torch.sum")
    assert abs(joint.item() - want.log().sum().item()) < 1e-4, "the joint log-probability is the sum"
    assert abs(math.exp(joint.item()) - want.prod().item()) < 1e-6, "exp of the sum is the joint probability"
    return f"the same text: log-probability {joint.item():.3f}, and exp({joint.item():.3f}) = {math.exp(joint.item()):.2e}"


# --- 4. the model's confidence in an answer ------------------------------------------------------

def test_confidence():
    logp = torch.log_softmax(MODEL.table, dim=-1)
    want = (logp[1, 2] + logp[2, 3]).item() / 2                # "ab" then "cd": log p(c | b) and log p(d | c)
    got = L.avg_logprob_answer(MODEL, TOKENIZER, "ab", "cd")
    if isinstance(got, torch.Tensor):
        raise AssertionError("return a plain Python number: .item() on the mean")
    if abs(got - logp[2, 3].item()) < 1e-5:
        raise AssertionError("you scored only the answer's second token. Its first, c, is predicted at the prompt's "
                             "last position: start = len(prompt_ids) - 1")
    if abs(got - 2 * want) < 1e-5:
        raise AssertionError("that's the total: average the answer's log-probabilities, torch.mean, so a long "
                             "reply isn't marked down for its length")
    first_three = (logp[0, 1] + logp[1, 2] + logp[2, 3]).item() / 3
    if abs(got - first_three) < 1e-5:
        raise AssertionError("the prompt's own tokens got in: only the answer counts, from len(prompt_ids) - 1")
    assert abs(got - want) < 1e-5, f"the confidence of 'cd' after 'ab' should be {want:.4f}, not {got:.4f}"
    assert L.avg_logprob_answer(MODEL, TOKENIZER, "ab", "") == float("-inf"), "an empty answer: minus infinity"
    sure = L.avg_logprob_answer(MODEL, TOKENIZER, "a", TOKENIZER.decode([int(MODEL.table[0].argmax())]))
    return f"'cd' after 'ab': {got:.3f}; the likeliest letter after 'a': {sure:.3f}, nearer 0"


# --- 5. self-refinement -----------------------------------------------------------------------------

def refine(texts, scores, score=True, iterations=2):
    calls = []

    def fake(model, tokenizer, prompt, device, max_new_tokens, verbose=False, **kwargs):
        calls.append(prompt)
        return texts[len(calls) - 1]

    real = L.generate_text_stream_concat_flex
    L.generate_text_stream_concat_flex = fake
    try:
        score_fn = (lambda answer, prompt: scores[answer]) if score else None
        out = L.self_refinement_loop(None, None, "What is x?", "cpu", iterations=iterations, score_fn=score_fn)
    finally:
        L.generate_text_stream_concat_flex = real
    return out, calls


def test_refinement():
    texts = [r"\boxed{10}", "the 10 is wrong", r"\boxed{83}", "looks right", r"so \boxed{84}"]
    out, calls = refine(texts, {texts[0]: -0.9, texts[2]: -0.2, texts[4]: -1.3})
    assert len(calls) == 5, f"a draft, then a critique and a revision per round: 5 replies, not {len(calls)}"
    assert "Draft answer:" in calls[1] and "Critique:" in calls[2], "the critique, then the revision prompt"
    if out["final_extracted"] == "84":
        raise AssertionError("the second revision scored -1.3, worse than -0.2, and was kept anyway: keep a revision "
                             "only when it scores no worse, revised_score >= current_score")
    if out["final_extracted"] == "10":
        raise AssertionError("the first revision scored -0.2, better than the draft's -0.9, and wasn't kept: "
                             "revised_score >= current_score")
    assert out["final_extracted"] == "83", f"the book's run: 10 -> 83 (kept), 83 -> 84 (not); got {out['final_extracted']!r}"
    assert [s["score_after"] for s in out["steps"]] == [-0.2, -1.3], "each round logs the revision's score"
    tie, _ = refine(texts[:3], {texts[0]: -0.5, texts[2]: -0.5}, iterations=1)
    if tie["final_extracted"] != "83":
        raise AssertionError("a revision that scores the same as the draft is kept (no worse): >=, not >")
    plain, _ = refine(texts, {}, score=False)
    if plain["final_extracted"] != "84":
        raise AssertionError("with no score_fn every score is 0.0, so every revision should be kept: >=. With > none "
                             "would ever be")
    return "10 -> 83 kept (-0.9 to -0.2), 83 -> 84 not (-1.3); with no score, every revision is kept"


# --- 6. best-of-N and the tie-break -------------------------------------------------------------------

def test_best():
    got = L.best_of_n(["3", "27", "5"], [0.1, 0.9, 0.5])
    if got == "3":
        raise AssertionError("you picked the lowest score: the highest wins, max(scores)")
    assert got == "27", f"scores 0.1, 0.9, 0.5: the second reply wins, not {got!r}"
    assert L.best_of_n(["a", "b", "c"], [-0.9, -0.2, -0.5]) == "b", "log-probabilities: -0.2 is the highest"
    assert L.best_of_n(["a", "b"], [0.5, 0.5]) == "a", "equal scores: the first one"
    voted = {"final_answer": "9", "majority_winners": ["9"], "groups": {"9": [0, 1], "16": [2]}}
    assert L.break_tie(voted, [-0.9, -0.9, -0.1]) == "9", "no tie: the vote's winner stands, whatever the scores"
    tie = {"final_answer": None, "majority_winners": ["3", "27"], "groups": {"3": [0, 3], "27": [1, 2], "5": [4]}}
    got = L.break_tie(tie, [-0.5, -0.1, -0.9, -0.2, 0.0])
    if got == "3":
        raise AssertionError("27's best reply scored -0.1, above 3's best (-0.2): the tie goes to the higher "
                             "best score, max(best, key=best.get)")
    if got == "5":
        raise AssertionError("5 scored highest but had only 1 vote: only the tied answers can win, the keys of best")
    assert got == "27", f"the tie between 3 and 27 should go to 27, not {got!r}"
    even = {"final_answer": None, "majority_winners": ["7", "8"], "groups": {"7": [0], "8": [1]}}
    assert L.break_tie(even, [-0.3, -0.3]) == "7", "an even tie-break: the first tied answer"
    return "best-of-3 picks the 0.9; the tie between 3 and 27 goes to 27 (its best reply: -0.1)"


# --- 7. picking from replies, five ways ----------------------------------------------------------------

class WordTokenizer:
    def encode(self, text, chat_wrapped=None):
        return text.split()


PROBLEMS = [{"problem": "P1: the smallest such cube?", "answer": "27"},
            {"problem": "P2: how many divisors?", "answer": "9"}]
REPLIES = {"P1": [r"a long way round, so \boxed{3}", r"\boxed{27}", r"a long way round, so \boxed{5}"],
           "P2": [r"\boxed{9}", r"\boxed{9}", r"\boxed{16}"]}
CONFIDENCE = {"P1": [-0.6, -0.1, -0.5], "P2": [-0.3, -0.4, -0.05]}      # P2: a confident wrong reply


def test_picks():
    assert all(results), "first fix the ❌ above"
    done = {}

    def fake_generate(model, tokenizer, prompt, device, max_new_tokens, verbose=False, **kwargs):
        key = next(k for k in REPLIES if k in prompt)
        done[key] = done.get(key, 0) + 1
        return REPLIES[key][done[key] - 1]

    def fake_confidence(model, tokenizer, prompt, answer, device="cpu"):
        key = next(k for k in REPLIES if k in prompt)
        return CONFIDENCE[key][REPLIES[key].index(answer)]

    real_generate, real_confidence = lesson28.generate_text_stream_concat_flex, L.avg_logprob_answer
    lesson28.generate_text_stream_concat_flex, L.avg_logprob_answer = fake_generate, fake_confidence
    try:
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            log = Path(folder) / "log.jsonl"
            totals = L.score_math500(None, WordTokenizer(), "cpu", PROBLEMS, log, num_samples=3)
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    finally:
        lesson28.generate_text_stream_concat_flex, L.avg_logprob_answer = real_generate, real_confidence
    p1, p2 = (r["picks"] for r in records)
    assert p1["vote"] == "3" and p1["vote, ties by confidence"] == "27" and p1["vote, ties by the rules"] == "27", (
        f"P1, a three-way tie: the vote takes the first (3); confidence and the rules both prefer 27: {p1}")
    assert p2["vote"] == "9" and p2["best of N by confidence"] == "16", (
        f"P2: the vote says 9; best-of-3 by confidence takes the confident wrong 16: {p2}")
    want = {"vote": 1, "vote, ties by the rules": 2, "vote, ties by confidence": 2, "best of N by the rules": 2,
            "best of N by confidence": 1, "any reply right": 2}
    assert totals == want, f"the totals: {totals}"
    return "a tie that confidence breaks the right way, and a confident wrong reply that fools best-of-N"


print("Lesson 29 checker\n")
check("1. a rule-based score", test_heuristic)
check("2. how likely a text is", test_probas)
check("3. the same with log-probabilities", test_logprobas)
check("4. the model's confidence in an answer", test_confidence)
check("5. self-refinement", test_refinement)
check("6. best-of-N, and a tie-break by score", test_best)
check("7. picking from replies, five ways", test_picks)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nThe rule-based score of a reply with a boxed answer, by length")
    lengths = (10, 250, 500, 1000, 2000, 4000)
    print("  characters  " + "".join(f"{n:>8,}" for n in lengths))
    print("  score       " + "".join(f"{L.heuristic_score('x' * (n - 10) + chr(92) + 'boxed{83}'):>8.3f}"
                                    for n in lengths))
    print("  Past about 1,500 characters the bonus is nearly gone, so long replies all score about 2: the")
    print("  rules mostly prefer the shortest boxed answer. Confidence looks at what the model thought of")
    print("  every token instead, and the checker's last test shows how a confident wrong reply can still win")
    print("  best-of-N where the vote would have been right.")
    print("\nNext (about 20 minutes; nothing to download):")
    print("  python demo29.py")
else:
    print("Fix the first ❌, then run the checker again.")
