"""Checker for Lesson 28 (no download needed).  Run:  python check28.py"""
import contextlib
import io
import json
import tempfile
import traceback
from pathlib import Path

import torch

import lesson28 as L

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson28.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson28.py"
                  f" (answers28.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson28.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def close(a, b, tol=1e-3):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32), atol=tol)


TOY = torch.tensor([-0.7, -3.0, 0.1, -1.2, 2.0, -1.0, -0.5, -2.0, 0.3, 1.5])     # the book's toy logits


# --- 1. temperature -------------------------------------------------------------

def test_temperature():
    logits = torch.tensor([2.0, 1.0, 0.0])
    half = L.scale_logits_by_temperature(logits, 0.5)
    if close(half, logits * 0.5):
        raise AssertionError("you multiplied by the temperature. Divide: logits / temperature, so a temperature "
                             "below 1 makes the gaps bigger")
    assert close(half, [4.0, 2.0, 0.0]), f"[2, 1, 0] at temperature 0.5 should be [4, 2, 0], not {half.tolist()}"
    assert close(L.scale_logits_by_temperature(logits, 2.0), [1.0, 0.5, 0.0]), "at temperature 2: [1, 0.5, 0]"
    assert close(L.scale_logits_by_temperature(logits, 1.0), logits), "temperature 1 changes nothing"
    sharp = torch.softmax(half, dim=-1)[0].item()
    flat = torch.softmax(L.scale_logits_by_temperature(logits, 2.0), dim=-1)[0].item()
    plain = torch.softmax(logits, dim=-1)[0].item()
    return (f"the likeliest token's probability: {plain:.2f} at 1, {sharp:.2f} at 0.5 (sharper), "
            f"{flat:.2f} at 2 (flatter)")


# --- 2. top-p ------------------------------------------------------------------------

def test_top_p():
    probas = torch.softmax(TOY, dim=-1).unsqueeze(0)
    filtered = L.top_p_filter(probas, 0.8)
    assert tuple(filtered.shape) == (1, 10), f"the shape should stay (1, 10), not {tuple(filtered.shape)}"
    kept = [i for i, p in enumerate(filtered[0].tolist()) if p > 0]
    if sorted(kept) == [4, 9]:
        raise AssertionError("only 2 tokens survived p = 0.8; the book keeps 3. A token stays when the ones in "
                             "front of it hold less than p: compare cumprobas - sorted_probas, not cumprobas")
    if len(kept) == 3 and sorted(kept) != [4, 8, 9]:
        raise AssertionError(f"3 tokens survived, but at the wrong places {sorted(kept)} (the right ones: 4, 9 "
                             "and 8). "
                             "scatter puts them back with the indices torch.sort gave you: sorted_idx")
    total = filtered.sum().item()
    if abs(total - 1) > 1e-3:
        raise AssertionError(f"the kept probabilities add up to {total:.3f}: rescale them to sum to 1, "
                             "filtered / denom")
    want = [0, 0, 0, 0, 0.5589, 0, 0, 0, 0.1021, 0.3390]
    assert close(filtered[0], want), f"the book gets {want}, you got {[round(p, 4) for p in filtered[0].tolist()]}"
    assert close(L.top_p_filter(torch.tensor([[0.5, 0.41, 0.09]]), 0.9), [[0.5495, 0.4505, 0.0]]), (
        "[0.5, 0.41, 0.09] with p = 0.9 keeps the first two (0.5 is in front of the 0.41), rescaled: [0.5495, "
        "0.4505, 0]")
    assert close(L.top_p_filter(torch.tensor([[0.2, 0.7, 0.1]]), 0.01), [[0.0, 1.0, 0.0]]), (
        "a tiny p keeps only the likeliest token")
    two = L.top_p_filter(torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.1, 0.8]]), 0.5)
    assert close(two, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), f"each row on its own: {two.tolist()}"
    assert L.top_p_filter(probas, 1.0) is probas, "p = 1 keeps everything"
    return "p = 0.8 keeps the book's 3 tokens, 0.5589, 0.3390 and 0.1021, in their own places"


# --- 3. sampling --------------------------------------------------------------------

class FixedModel(torch.nn.Module):
    """Gives the same next-token logits at every step, whatever the text."""
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits)
        self.cfg = {"n_layers": 1}

    def reset_kv_cache(self):
        pass

    def forward(self, idx, cache=None):
        return self.logits.expand(idx.shape[0], idx.shape[1], -1).clone()


LOGITS = [2.0, 1.0, 0.5, -1.0, -3.0]


def draw(n, seed=0, **kwargs):
    torch.manual_seed(seed)
    tokens = []
    for token in L.generate_text_top_p_stream_cache(FixedModel(LOGITS), torch.tensor([[0]]), n, **kwargs):
        assert tuple(token.shape) == (1, 1), (f"each step should give one token, shape (1, 1), not "
                                              f"{tuple(token.shape)}: num_samples=1")
        tokens.append(token.item())
    return tokens


def share(tokens, value):
    return tokens.count(value) / max(len(tokens), 1)


def test_sampling():
    assert results[0] and results[1], ("first fix 1 and 2 above: sampling uses scale_logits_by_temperature "
                                       "and top_p_filter")
    assert draw(20, temperature=0.0) == [0] * 20, "temperature 0 is greedy: always the likeliest token, 0"
    try:
        once = draw(3000, temperature=1.0)
    except RuntimeError as error:
        if "probability tensor" in str(error):
            raise AssertionError("torch.multinomial needs probabilities, not logits: torch.softmax(logits, "
                                 "dim=-1) first") from None
        raise
    if set(once) == {0}:
        raise AssertionError("at temperature 1 every token was 0, the likeliest: draw it at random instead, "
                             "torch.multinomial(probas.cpu(), num_samples=1)")
    want = torch.softmax(torch.tensor(LOGITS), dim=-1).tolist()
    got = [share(once, i) for i in range(5)]
    assert all(abs(g - w) < 0.04 for g, w in zip(got, want)), (
        f"at temperature 1 each token should come up about as often as its probability {[round(w, 2) for w in want]}"
        f"; yours: {[round(g, 2) for g in got]}")
    sharp = share(draw(3000, temperature=0.5), 0)
    if abs(sharp - want[0]) < 0.04:
        raise AssertionError("temperature 0.5 drew token 0 as often as temperature 1: softmax the scaled logits "
                             "(logits), not out")
    assert abs(sharp - 0.842) < 0.04, f"at temperature 0.5, token 0 has probability 0.84; it came up {sharp:.2f}"
    nucleus = draw(3000, temperature=1.0, top_p=0.7)
    assert set(nucleus) <= {0, 1}, f"top-p 0.7 keeps only tokens 0 and 1, but {sorted(set(nucleus) - {0, 1})} came up"
    assert abs(share(nucleus, 0) - 0.731) < 0.04, "with top-p 0.7, token 0 has probability 0.73 (0.61 rescaled)"
    assert draw(5, temperature=0.0, eos_token_id=0) == [], "the end-of-text token stops the reply"
    assert draw(3, seed=7, temperature=1.0) == draw(3, seed=7, temperature=1.0), "the same seed, the same draws"
    return (f"greedy at 0; at 1, token 0 came up {share(once, 0):.2f} (probability 0.61); at 0.5, {sharp:.2f} "
            f"(0.84); top-p 0.7 never drew tokens 2 to 4")


# --- 4. the vote -----------------------------------------------------------------------

def scripted(replies):
    seeds = []

    def fake(model, tokenizer, prompt, device, max_new_tokens, verbose=False, **kwargs):
        seeds.append(torch.initial_seed())
        return replies[len(seeds) - 1]
    return fake, seeds


def vote(answers, num_samples, **kwargs):
    fake, seeds = scripted([rf"so \boxed{{{a}}}" for a in answers])
    real = L.generate_text_stream_concat_flex
    L.generate_text_stream_concat_flex = fake
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = L.self_consistency_vote(None, None, "prompt", "cpu", num_samples=num_samples, **kwargs)
    finally:
        L.generate_text_stream_concat_flex = real
    return out, seeds


def test_vote():
    out, seeds = vote(["83", "22", "54", "83", "61"], 5, seed=123)
    assert out["short_answers"] == ["83", "22", "54", "83", "61"], f"each reply's answer: {out['short_answers']}"
    assert out["counts"] == {"83": 2, "22": 1, "54": 1, "61": 1}, f"the votes: {out['counts']}"
    if len(out["majority_winners"]) > 1:
        raise AssertionError(f"winners {out['majority_winners']}: only the answers with the top count win, "
                             "[s for s, f in mc if f == top_freq]")
    assert out["final_answer"] == "83" and out["majority_winners"] == ["83"], (
        f"83 has 2 votes, the others 1: it should win, not {out['final_answer']!r}")
    assert seeds == [124, 125, 126, 127, 128], f"sample i should run with seed + i + 1: {seeds}"
    tie, _ = vote(["1", "2", "2", "1"], 4)
    if tie["final_answer"] is not None:
        raise AssertionError("1 and 2 have 2 votes each, a tie: majority_winners holds every answer with the top "
                             "count, [s for s, f in mc if f == top_freq], and the final answer is None")
    assert tie["majority_winners"] == ["1", "2"], (
        f"tied winners, in order of first appearance: {tie['majority_winners']}")
    stop, _ = vote(["7", "7", "7", "9", "9"], 5, early_stop=True)
    if len(stop["full_answers"]) < 3:
        k = len(stop["full_answers"])
        raise AssertionError(f"the vote stopped after {k} replies, with only {k} of 5 votes for 7. Wait for more than "
                             "half: counts[short] > num_samples / 2")
    if len(stop["full_answers"]) == 5:
        raise AssertionError("7 had 3 of the 5 votes after 3 replies and can't be caught up, but the vote went on. "
                             "Stop when counts[short] > num_samples / 2")
    assert len(stop["full_answers"]) == 3 and stop["final_answer"] == "7", (
        f"early stop after the third reply, with 7: {len(stop['full_answers'])} replies, {stop['final_answer']!r}")
    half, _ = vote(["1", "1", "2", "2"], 4, early_stop=True)
    if len(half["full_answers"]) < 4:
        raise AssertionError("the vote stopped at 2 of 4 votes, but half isn't enough: the other two can still tie "
                             "it. More than half: counts[short] > num_samples / 2")
    assert half["final_answer"] is None, "1, 1, 2, 2 is a tie even with early stopping on"
    return "83 wins 2 to 1, with seeds 124 to 128; 1, 1, 2, 2 is a tie; 7, 7, 7 stops the vote after 3 replies"


# --- 5. a vote on values ------------------------------------------------------------------

def test_vote_by_value():
    answers = [r"\frac{14}{3}", "5", "14/3", "5", r"\dfrac{14}{3}"]
    got = L.vote_by_value(answers)
    if got == "5":
        raise AssertionError("5 won with 2 votes, but \\frac{14}{3}, 14/3 and \\dfrac{14}{3} are one value with 3. "
                             "Compare the answers as math: grade_answer(answer, group[0])")
    assert got == r"\frac{14}{3}", (
        f"{answers}: the 14/3 group wins, as its first answer \\frac{{14}}{{3}}; got {got!r}")
    for case, want in [([], None), (["7"], "7"), (["1", "2"], "1"), (["2", "1", "1"], "1"),
                       (["0.5", "1/2", "3", "3", "3"], "3")]:
        got = L.vote_by_value(case)
        assert got == want, f"vote_by_value({case}) should give {want!r}, not {got!r}"
    return "the text vote picks 5 (2 votes); the vote on values picks 14/3 (3 votes)"


# --- 6. a score with votes -------------------------------------------------------------------

class WordTokenizer:
    """One token per word: enough to count a reply's length."""
    def encode(self, text, chat_wrapped=None):
        return text.split()


PROBLEMS = [{"problem": "P1: what is 14/3?", "answer": r"\frac{14}{3}"},
            {"problem": "P2: how many divisors does 196 have?", "answer": "9"},
            {"problem": "P3: the smallest cube that is a sum of three consecutive integers?", "answer": "27"},
            {"problem": "P4: what is one half?", "answer": r"\frac{1}{2}"}]
PLAN = {"P1": ["7", "14/3", "14/3", "5", "5"],                 # 14/3 and 5 tie; 14/3 came first, and it's right
        "P2": ["9", "9", "16", "9", "9"],
        "P3": ["343", "27", "343", "1", "343"],
        "P4": [r"\frac{1}{2}", "3", "0.5", "3", "2"]}           # 3 wins as text; 1/2 ties it as a value, first


def test_score():
    assert all(results[3:5]), "first fix 4 and 5 above: the score uses self_consistency_vote and vote_by_value"
    prompts, done = [], {}

    def fake(model, tokenizer, prompt, device, max_new_tokens, verbose=False, **kwargs):
        prompts.append(prompt)
        key = next(k for k in PLAN if k in prompt)
        done[key] = done.get(key, 0) + 1
        return rf"So the answer is \boxed{{{PLAN[key][done[key] - 1]}}} and that's it"

    real = L.generate_text_stream_concat_flex
    L.generate_text_stream_concat_flex = fake
    try:
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    score = L.evaluate_math500_stream(None, WordTokenizer(), "cpu", PROBLEMS, out_path=log,
                                                      prompt_suffix=L.CHAIN_OF_THOUGHT, temperature=0.9,
                                                      top_p=0.9, num_samples=5, seed=42)
                except ValueError as error:
                    if "is not in list" in str(error):
                        raise AssertionError("on a tie the final answer is None: take the first of the tied "
                                             "answers, results['majority_winners'][0]") from None
                    raise
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    finally:
        L.generate_text_stream_concat_flex = real
    extracted = [r["extracted"] for r in records]
    if extracted[0] == "5":
        raise AssertionError("the tie took the last tied answer: the book takes the first, majority_winners[0]")
    if extracted[0] == "7":
        raise AssertionError("7 got 1 vote, so it isn't in the tie: take the first of the tied answers, "
                             "majority_winners[0], not the first reply's")
    assert extracted == ["14/3", "9", "343", "3"], f"the answers the votes picked: {extracted}"
    assert [r["correct"] for r in records] == [True, True, False, False], [r["correct"] for r in records]
    assert [r["correct_by_value"] for r in records] == [True, True, False, True], (
        f"by value, P4's 1/2 ties 3 and comes first: {[r['correct_by_value'] for r in records]}")
    assert score[:2] == (2, 4), f"the score should be 2 of 4, not {score[:2]}"
    assert all(p.endswith(L.CHAIN_OF_THOUGHT) for p in prompts) and len(prompts) == 20, (
        "4 problems, 5 replies each, every prompt ending with the suffix")
    assert [r["num_samples"] for r in records] == [5] * 4
    return "the text vote gets 2 of 4 (a tie goes to the first answer); the vote on values gets 3"


print("Lesson 28 checker\n")
check("1. temperature", test_temperature)
check("2. top-p", test_top_p)
check("3. sampling, with the KV cache", test_sampling)
check("4. the vote", test_vote)
check("5. a vote on values", test_vote_by_value)
check("6. a score with votes", test_score)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    probas = {t: torch.softmax(L.scale_logits_by_temperature(TOY, t), dim=-1).unsqueeze(0) for t in (0.5, 1.0, 2.0)}
    print("\nWhat temperature and top-p do to the book's 10 toy logits")
    print(f"  {'temperature':<14}{'the likeliest token':<22}{'tokens top-p 0.9 keeps':<26}draws of the likeliest")
    for t, p in probas.items():
        keeps = int((L.top_p_filter(p, 0.9) > 0).sum())
        torch.manual_seed(0)
        drawn = torch.multinomial(L.top_p_filter(p, 0.9), num_samples=1000, replacement=True)
        print(f"  {t:<14}{p.max().item():<22.2f}{f'{keeps} of 10':<26}{int((drawn == 4).sum())} of 1,000")
    print("  Lower temperature: the likeliest token dominates and top-p keeps fewer. Higher: flatter, and more")
    print("  survive. For MATH-500 the book samples at temperature 0.9 with top-p 0.9: different enough for the")
    print("  replies to disagree, so the vote has something to decide.")
    print("\nNext (about 15 minutes; nothing to download, it uses Lesson 27's base model and MATH-500):")
    print("  python demo28.py")
else:
    print("Fix the first ❌, then run the checker again.")
