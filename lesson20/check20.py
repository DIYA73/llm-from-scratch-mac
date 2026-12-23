"""Checker for Lesson 20 (no download needed).  Run:  python check20.py"""
import functools
import traceback

import torch
from torch import nn
from torch.utils.data import DataLoader

import lesson20 as L

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson20.py")]
    return (mine or frames)[-1]


def check(name, test):
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except (NameError, AttributeError) as error:
        frame = lesson_frame(error)
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson20.py"
                  f" (answers20.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson20.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


HEADER = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.")
SPELLING = {"instruction": "Identify the correct spelling of the following word.",
            "input": "Ocassion", "output": "The correct spelling is 'Occasion.'"}
ANTONYM = {"instruction": "What is an antonym of 'complicated'?",
           "input": "", "output": "An antonym of 'complicated' is 'simple'."}


class CharTokenizer:
    """Stands in for GPT-2's tokenizer: one id per character."""
    def encode(self, text):
        return [ord(ch) % 200 for ch in text]


# --- 1. prompt format -------------------------------------------------------

def test_format():
    got = L.format_input(SPELLING)
    want = HEADER + "\n\n### Instruction:\nIdentify the correct spelling of the following word.\n\n### Input:\nOcassion"
    assert got == want, f"the book's prompt for this example is:\n{want}\n\n    yours is:\n{got}"
    got = L.format_input(ANTONYM)
    want = HEADER + "\n\n### Instruction:\nWhat is an antonym of 'complicated'?"
    assert got == want, "with an empty input, leave out the '### Input:' part completely"
    return "the book's Alpaca format, with and without an input"


# --- 2. split and dataset ---------------------------------------------------

def test_split_dataset():
    data = [{"instruction": f"task {n}", "input": "", "output": f"answer {n}"} for n in range(1100)]
    train, val, test = L.split_data(data)
    sizes = (len(train), len(val), len(test))
    assert sizes == (935, 55, 110), f"1,100 examples should give 935 train, 55 validation, 110 test, got {sizes}"
    assert train == data[:935] and test == data[935:1045] and val == data[1045:], (
        "no shuffling: train is the first 85%, test the next 10%, validation the last 5%")
    tok = CharTokenizer()
    dataset = L.InstructionDataset([SPELLING, ANTONYM], tok)
    assert len(dataset) == 2, f"2 examples should give len 2, got {len(dataset)}"
    want = tok.encode(L.format_input(SPELLING) + "\n\n### Response:\nThe correct spelling is 'Occasion.'")
    assert dataset[0] == want, "each example should be the ids of format_input(entry) + the '### Response:' part"
    return "935 / 55 / 110, and each example is prompt + response"


# --- 3. collate -------------------------------------------------------------

def test_collate():
    batch = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])
    try:
        inputs, targets = L.custom_collate_fn(batch)
    except RuntimeError as error:
        if "stack expects" not in str(error):
            raise
        raise AssertionError("every row in a batch must get the same length: the longest example + 1, "
                             "so even the longest one gets an <|endoftext|>") from None
    p, i = 50256, -100
    want_inputs = [[0, 1, 2, 3, 4], [5, 6, p, p, p], [7, 8, 9, p, p]]
    want_targets = [[1, 2, 3, 4, p], [6, p, i, i, i], [8, 9, p, i, i]]
    assert inputs.tolist() == want_inputs, f"inputs should be {want_inputs}, got {inputs.tolist()}"
    assert targets.tolist() == want_targets, f"targets should be {want_targets}, got {targets.tolist()}"
    assert batch[1] == [5, 6], "the collate function shouldn't change the examples it was given"
    short_inputs, short_targets = L.custom_collate_fn(batch, allowed_max_length=3)
    assert tuple(short_inputs.shape) == tuple(short_targets.shape) == (3, 3), "allowed_max_length=3 should cut to 3 tokens"
    return "the book's example: padding, shifted targets, -100 after the first <|endoftext|>"


# --- 4. loss ----------------------------------------------------------------

class FixedScores(nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.scores = scores

    def forward(self, idx):
        return self.scores


def test_loss():
    scores = torch.tensor([[[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]]])     # 1 example, 3 tokens, 2 "words"
    inputs = torch.zeros(1, 3, dtype=torch.long)
    loss = L.calc_loss_batch(inputs, torch.tensor([[0, 1, -100]]), FixedScores(scores), "cpu")
    assert abs(loss.item() - 1.1269) < 1e-3, (
        f"with targets [0, 1, -100] the book gets 1.1269 (the -100 is skipped), got {loss.item():.4f}")
    both = L.calc_loss_batch(inputs, torch.tensor([[0, 1, 1]]), FixedScores(scores), "cpu")
    assert abs(both.item() - 0.7936) < 1e-3, f"with targets [0, 1, 1] the book gets 0.7936, got {both.item():.4f}"
    return "1.1269 with the -100 skipped, 0.7936 without, as in the book"


# --- 5. generate and extract ------------------------------------------------

class CountUp(nn.Module):
    """Always picks the next number: after 3 comes 4, after 4 comes 5, ..."""
    def forward(self, idx):
        return nn.functional.one_hot((idx + 1) % 10, 10).float()


def test_generate():
    out = L.generate(CountUp(), torch.tensor([[3]]), max_new_tokens=6, context_size=8, eos_id=5)
    assert out.tolist() == [[3, 4]], f"with eos_id=5 it should stop before adding 5: [[3, 4]], got {out.tolist()}"
    out = L.generate(CountUp(), torch.tensor([[3]]), max_new_tokens=4, context_size=8)
    assert out.tolist() == [[3, 4, 5, 6, 7]], f"without eos_id it should write 4 new tokens, got {out.tolist()}"
    prompt = L.format_input(ANTONYM)
    got = L.extract_response(prompt + "\n\n### Response:\nSimple.", prompt)
    assert got == "Simple.", f"extract_response should give just the answer, 'Simple.', got {got!r}"
    return "stops at <|endoftext|>, and keeps only the answer"


# --- bonus: a tiny GPT learns an instruction --------------------------------

TINY = {"vocab_size": 32, "context_length": 16, "emb_dim": 32, "n_heads": 2,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}
END, ASK, REPLY = 0, 1, 2       # play the roles of <|endoftext|>, "### Instruction:", "### Response:"


def count_words_data(n, seed):
    """The instruction "how many words?": ASK w1 .. wk REPLY, answer: the token 2 + k, then END."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        k = int(torch.randint(1, 7, (1,), generator=g))
        rows.append([ASK] + torch.randint(10, 32, (k,), generator=g).tolist() + [REPLY, 2 + k])
    return rows


def exact_answers(model, rows):
    model.eval()
    right = 0
    for row in rows:
        out = L.generate(model, torch.tensor([row[:-1]]), 4, TINY["context_length"], eos_id=END)
        right += out[0].tolist() == row        # the right count, and then it stopped
    return right / len(rows)


def bonus():
    torch.manual_seed(123)
    model = L.GPTModel(TINY)
    rows = count_words_data(320, seed=1)
    loader = DataLoader(rows[:256], batch_size=8, shuffle=True, drop_last=True,
                        collate_fn=functools.partial(L.custom_collate_fn, pad_token_id=END))
    before = exact_answers(model, rows[256:])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    for _ in range(4):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            L.calc_loss_batch(x, y, model, "cpu").backward()
            optimizer.step()
    after = exact_answers(model, rows[256:])
    example = rows[256]
    out = L.generate(model, torch.tensor([example[:-1]]), 4, TINY["context_length"], eos_id=END)[0].tolist()
    print("\nYour pieces just taught a tiny GPT the instruction \"how many words?\":")
    print(f"  64 new questions answered exactly right (the count, then stop): {before:.0%} before, {after:.0%} after")
    print(f"  e.g. {len(example) - 3} words in -> it answers {out[-1] - 2} and stops")


print("Lesson 20 checker\n")
check("1. prompt format", test_format)
check("2. split and dataset", test_split_dataset)
check("3. batches with padding and -100", test_collate)
check("4. loss over every token", test_loss)
check("5. answer and stop", test_generate)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    bonus()
    print("\nNext (downloads GPT-2 medium, about 1.5 GB, once):  python demo20.py")
else:
    print("Fix the first ❌, then run the checker again.")
