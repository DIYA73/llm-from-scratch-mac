"""Checker for Lesson 22 (no download needed).  Run:  python check22.py"""
import contextlib
import io
import math
import traceback

import torch
from torch import nn

import lesson22 as L

results = []
toy = {}


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson22.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson22.py"
                  f" (answers22.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson22.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# The book's example schedule (appendix D): 135 steps, the first 27 warmup, from 0.0001 up to 0.01
BOOK = {"warmup_steps": 27, "total_steps": 135, "initial_lr": 0.0001, "peak_lr": 0.01, "min_lr": 0.00001}


def book_schedule():
    """The book's own lines, to compare with."""
    lrs = []
    lr_increment = (0.01 - 0.0001) / 27
    for global_step in range(135):
        if global_step < 27:
            lr = 0.0001 + global_step * lr_increment
        else:
            progress = ((global_step - 27) / (135 - 27))
            lr = 0.00001 + (0.01 - 0.00001) * 0.5 * (1 + math.cos(math.pi * progress))
        lrs.append(lr)
    return lrs


# --- 1. warmup --------------------------------------------------------------

def test_warmup():
    lrs = [L.learning_rate(step, **BOOK) for step in range(27)]
    book = book_schedule()
    assert lrs[0] == 0.0001, f"step 0 should be initial_lr = 0.0001, got {lrs[0]}"
    increment = (0.01 - 0.0001) / 27
    assert abs((lrs[1] - lrs[0]) - increment) < 1e-12, (
        f"every warmup step should add (peak_lr - initial_lr) / warmup_steps = {increment:.6f}, "
        f"yours adds {lrs[1] - lrs[0]:.6f}")
    wrong = [step for step in range(27) if lrs[step] != book[step]]
    assert not wrong, f"step {wrong[0]}: the book's rate is {book[wrong[0]]:.6f}, yours {lrs[wrong[0]]:.6f}"
    return f"0.0001 up to {lrs[-1]:.4f} in steps of {increment:.6f}, exactly the book's"


# --- 2. cosine decay --------------------------------------------------------

def test_cosine():
    lrs = [L.learning_rate(step, **BOOK) for step in range(27, 135)]
    book = book_schedule()[27:]
    assert abs(lrs[0] - 0.01) < 1e-12, (
        f"right after warmup (step 27) progress is 0, so the rate should be peak_lr = 0.01, got {lrs[0]}")
    half = L.learning_rate(81, **BOOK)
    assert abs(half - 0.005005) < 1e-9, (
        f"halfway through the decay (step 81, progress 0.5) the rate should be midway between 0.01 and "
        f"0.00001: 0.005005, got {half:.6f}")
    wrong = [i for i in range(len(lrs)) if lrs[i] != book[i]]
    assert not wrong, f"step {27 + wrong[0]}: the book's rate is {book[wrong[0]]:.6f}, yours {lrs[wrong[0]]:.6f}"
    return f"0.01 at step 27, {half:.4f} halfway, {lrs[-1]:.6f} at the last step, exactly the book's"


# --- 3. set_learning_rate ---------------------------------------------------

def test_set_lr():
    a, b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(3))
    optimizer = torch.optim.SGD([{"params": [a]}, {"params": [b]}], lr=0.5)
    L.set_learning_rate(optimizer, 0.1)
    rates = [group["lr"] for group in optimizer.param_groups]
    assert rates == [0.1, 0.1], f"both parameter groups should now have lr 0.1, got {rates}"
    a.grad, b.grad = torch.ones(2), torch.ones(3)
    optimizer.step()
    assert torch.allclose(a.detach(), torch.full((2,), 0.9)), (
        "with lr 0.1 and gradient 1, the next step should move each weight from 1 to 0.9")
    return "every parameter group gets the new rate, and the next step uses it"


# --- 4. gradient clipping ---------------------------------------------------

class Holder(nn.Module):
    """One weight matrix with a given gradient."""
    def __init__(self, grad):
        super().__init__()
        self.w = nn.Parameter(torch.zeros_like(grad))
        self.w.grad = grad.clone()


TINY = {"vocab_size": 30, "context_length": 8, "emb_dim": 16, "n_heads": 2,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def tiny_gpt_with_grads():
    torch.manual_seed(0)
    model = L.GPTModel(TINY)
    x = torch.arange(16).reshape(2, 8)
    L.calc_loss_batch(x, (x + 1) % 30, model, "cpu").backward()
    return model


def test_clipping():
    book = Holder(torch.tensor([[1.0, 2.0], [2.0, 4.0]]))
    norm = L.grad_norm(book)
    assert abs(norm - 5.0) < 1e-5, f"[[1, 2], [2, 4]] has length sqrt(1 + 4 + 4 + 16) = 5, grad_norm says {norm}"
    before = L.clip_gradients(book, max_norm=1.0)
    assert abs(before - 5.0) < 1e-5, f"clip_gradients should return the length before clipping (5), got {before}"
    assert torch.allclose(book.w.grad, torch.tensor([[0.2, 0.4], [0.4, 0.8]])), (
        f"clipped to max_norm=1 it should become [[0.2, 0.4], [0.4, 0.8]] (the book's example), "
        f"got {book.w.grad.tolist()}")
    short = Holder(torch.tensor([[0.1, 0.2], [0.2, 0.4]]))
    L.clip_gradients(short, max_norm=1.0)
    assert torch.allclose(short.w.grad, torch.tensor([[0.1, 0.2], [0.2, 0.4]])), (
        "gradients shorter than max_norm should stay as they are")
    mine, theirs = tiny_gpt_with_grads(), tiny_gpt_with_grads()
    norm_mine = L.clip_gradients(mine, max_norm=0.1)
    norm_theirs = torch.nn.utils.clip_grad_norm_(theirs.parameters(), max_norm=0.1).item()
    assert abs(norm_mine - norm_theirs) < 1e-4 * norm_theirs, (
        f"a tiny GPT's gradients: PyTorch measures length {norm_theirs:.4f}, your grad_norm {norm_mine:.4f}")
    same = all(torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-9)
               for p, q in zip(mine.parameters(), theirs.parameters()))
    assert same, "after clipping, your gradients should match PyTorch's clip_grad_norm_"
    return (f"the book's example: length 5 -> [[0.2, 0.4], [0.4, 0.8]]; a tiny GPT's gradients "
            f"(length {norm_theirs:.2f}) clipped like PyTorch does")


# --- 5. train_model ---------------------------------------------------------

class CharTokenizer:
    """Stands in for GPT-2's tokenizer: one id per letter."""
    letters = "abcdefghijklmnopqrstuvwxyz ."

    def encode(self, text):
        return [self.letters.index(ch) for ch in text]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return "".join(self.letters[i] for i in ids)


def test_train_model():
    tokenizer = CharTokenizer()
    text = "the cat sat on the mat. " * 40
    torch.manual_seed(123)
    train_loader = L.create_dataloader(text, tokenizer, batch_size=4, max_length=8, stride=8,
                                       shuffle=True, drop_last=True)
    val_loader = L.create_dataloader(text[:240], tokenizer, batch_size=4, max_length=8, stride=8,
                                     shuffle=False, drop_last=False)
    model = L.GPTModel({**TINY, "vocab_size": 28, "context_length": 16, "emb_dim": 32})
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    clips = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def counting_clip(parameters, max_norm, *args, **kwargs):
        clips.append(max_norm)
        return real_clip(parameters, max_norm, *args, **kwargs)

    torch.nn.utils.clip_grad_norm_ = counting_clip
    try:
        with contextlib.redirect_stdout(io.StringIO()) as log:
            train_losses, val_losses, tokens_seen, lrs = L.train_model(
                model, train_loader, val_loader, optimizer, "cpu", n_epochs=3, eval_freq=5, eval_iter=2,
                start_context="the c", tokenizer=tokenizer, warmup_steps=4, initial_lr=1e-4, min_lr=1e-4)
    finally:
        torch.nn.utils.clip_grad_norm_ = real_clip
    total = len(train_loader) * 3
    want = [L.learning_rate(step, 4, total, 1e-4, 0.01, 1e-4) for step in range(total)]
    assert lrs == want, (
        "the rates should follow learning_rate(global_step, warmup_steps, total_training_steps, ...) "
        "at every step")
    assert optimizer.param_groups[0]["lr"] == want[-1], (
        "the optimizer never got the new rates: set_learning_rate(optimizer, lr) before every step")
    assert len(clips) == total - 4, (
        f"clip once warmup is over: steps 4 to {total - 1}, so {total - 4} times. Yours clipped {len(clips)} times")
    assert all(c == 1.0 for c in clips), f"clip to max_norm=1.0, like the book. Yours used {clips[0]}"
    assert "Ep 1 (Iter 000000)" in log.getvalue(), "train_model should print the book's progress lines"
    assert train_losses[-1] < train_losses[0], (
        f"the loss should go down: {train_losses[0]:.2f} -> {train_losses[-1]:.2f}")
    toy.update(total=total, loss=(train_losses[0], train_losses[-1]))
    return (f"{total} steps: 4 of warmup, then cosine decay; clipped {len(clips)} times; "
            f"loss {train_losses[0]:.2f} -> {train_losses[-1]:.2f}")


def chart(values, height=7, every=3):
    """Your learning rates as a little bar chart: one column every few steps."""
    columns = values[::every]
    top = max(columns)
    rows = []
    for level in range(height, 0, -1):
        bar = "".join("█" if v >= top * (level - 0.5) / height else " " for v in columns)
        rows.append(f"  {f'{top:.4f}' if level == height else '':>7} |{bar}")
    width, warm = len(columns), BOOK["warmup_steps"] // every
    last = str(len(values) - 1)
    ticks = "0".ljust(warm) + "27".ljust(width - warm - len(last)) + last
    rows.append(f"  {'0':>7} +{'-' * width}")
    rows.append(f"  {'step':>7}  {ticks}")
    rows.append(f"  {'':>7}  {' ' * warm}warmup ends here, then cosine decay")
    return "\n".join(rows)


print("Lesson 22 checker\n")
check("1. warmup", test_warmup)
check("2. cosine decay", test_cosine)
check("3. give the optimizer the rate", test_set_lr)
check("4. gradient clipping", test_clipping)
check("5. the better training loop", test_train_model)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nYour learning_rate, drawn: the book's 135 steps (one column every 3 steps)")
    print(chart([L.learning_rate(step, **BOOK) for step in range(135)]))
    print(f"\nA tiny GPT trained with your loop: loss {toy['loss'][0]:.2f} -> {toy['loss'][1]:.2f}"
          f" in {toy['total']} steps.")
    print("\nNext (downloads the book's 20 KB short story once):  python demo22.py")
else:
    print("Fix the first ❌, then run the checker again.")
