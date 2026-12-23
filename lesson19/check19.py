"""Checker for Lesson 19 (no download needed).  Run:  python check19.py"""
import contextlib
import io
import traceback

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import lesson19 as L

results = []
toy = {}


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson19.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson19.py"
                  f" (answers19.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson19.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# A tiny GPT with GPT-2's shape: 3 blocks, so "the last block" is easy to tell apart.
SMALL = {"vocab_size": 60, "context_length": 16, "emb_dim": 24, "n_heads": 3,
         "n_layers": 3, "drop_rate": 0.0, "qkv_bias": True}


# --- 1. balance and split ---------------------------------------------------

def test_balance_split():
    rows = [("ham", f"h{i}") for i in range(20)] + [("spam", f"s{i}") for i in range(6)]
    out = L.balance(rows)
    assert len(out) == 12, f"6 spams should give 6 hams + 6 spams = 12 messages, got {len(out)}"
    labels = [label for label, _ in out]
    assert labels == [0] * 6 + [1] * 6, f"labels should be six 0s (ham), then six 1s (spam), got {labels}"
    assert [text for _, text in out[:6]] == [f"h{i}" for i in L.pick(20, 6)], (
        "pick the hams with pick(len(ham), len(spam))")
    assert [text for _, text in out[6:]] == [f"s{i}" for i in range(6)], "keep every spam, in order"
    messages = [(i % 2, f"m{i}") for i in range(1494)]
    train, val, test = L.split(messages)
    sizes = (len(train), len(val), len(test))
    assert sizes == (1045, 149, 300), (
        f"1,494 messages should split into 1045, 149 and 300 (the book's sizes), got {sizes}")
    assert sorted(train + val + test) == sorted(messages), "every message should land in exactly one part"
    return "747 + 747 messages -> 1045 train, 149 validation, 300 test, as in the book"


# --- 2. SpamDataset ---------------------------------------------------------

class CharTokenizer:
    """Stands in for GPT-2's tokenizer: one id per character."""
    def encode(self, text):
        return [ord(ch) % 50 for ch in text]


def test_dataset():
    tok = CharTokenizer()
    rows = [(0, "hey"), (1, "WIN a prize"), (0, "ok"), (1, "free")]
    data = L.SpamDataset(rows, tok)
    assert data.max_length == 11, f"max_length=None should use the longest message (11 tokens), got {data.max_length}"
    assert len(data) == 4, f"4 messages should give len 4, got {len(data)}"
    lengths = [len(data[i][0]) for i in range(len(data))]
    assert lengths == [11] * 4, (
        f"every message should be exactly max_length (11) ids, got lengths {lengths}: "
        "pad each one with max_length - len(ids) tokens")
    x, y = data[0]
    assert x.dtype == torch.long and tuple(x.shape) == (11,), (
        f"every message should become 11 token ids, got shape {tuple(x.shape)}")
    assert x.tolist() == tok.encode("hey") + [50256] * 8, (
        f"'hey' should be its 3 ids, then 8 x 50256 (padding), got {x.tolist()}")
    assert y.item() == 0 and data[1][1].item() == 1, "each message should come with its label"
    short = L.SpamDataset(rows, tok, max_length=4)
    assert short[1][0].tolist() == tok.encode("WIN a prize")[:4], "with max_length=4, longer messages are cut to 4 ids"
    assert short[2][0].tolist() == tok.encode("ok") + [50256, 50256], "shorter messages are padded up to max_length"
    return "cut to max_length, padded with 50256"


# --- 3. classification head -------------------------------------------------

def test_head():
    torch.manual_seed(0)
    model = L.GPTModel(SMALL)
    out = L.add_classification_head(model)
    assert out is model, "add_classification_head should return the model"
    head = model.out_head
    assert isinstance(head, nn.Linear) and (head.in_features, head.out_features) == (24, 2), (
        f"out_head should become Linear(24 -> 2), got {head}")
    torch.manual_seed(123)
    book_head = nn.Linear(24, 2)
    assert torch.equal(head.weight, book_head.weight) and torch.equal(head.bias, book_head.bias), (
        "make the head right after torch.manual_seed(123), like the book")
    params = dict(model.named_parameters())
    learn = ("trf_blocks.2.", "final_norm.", "out_head.")
    stuck = [n for n, p in params.items() if n.startswith(learn) and not p.requires_grad]
    assert not stuck, (
        f"the LAST block (trf_blocks[-1]), final_norm and out_head should learn, but these are frozen: {stuck[:2]}")
    frozen = [n for n, p in params.items() if not n.startswith(learn) and p.requires_grad]
    assert not frozen, f"everything else should be frozen (requires_grad = False), but these learn: {frozen[:3]}"
    logits = model(torch.tensor([[1, 2, 3]]))
    assert tuple(logits.shape) == (1, 3, 2), f"the model should now give 2 scores per token, got {tuple(logits.shape)}"
    return "only the last block, final LayerNorm and the new 2-score head learn"


# --- 4. loss and accuracy ---------------------------------------------------

class LastTokenModel(nn.Module):
    """Right scores only at the last position: class 1 when the first token is odd.
    Every other position gives the opposite scores."""
    def forward(self, idx):
        odd = (idx[:, :1] % 2).float()
        right = torch.stack([5 * (1 - odd), 5 * odd], dim=-1)
        logits = (-right).expand(idx.shape[0], idx.shape[1], 2).clone()
        logits[:, -1:, :] = right
        return logits


def test_loss_accuracy():
    model = LastTokenModel()
    x = torch.tensor([[1, 4, 4], [2, 4, 4], [3, 4, 4], [6, 4, 4]])
    y = torch.tensor([1, 0, 1, 0])
    loss = L.calc_loss_batch(x, y, model, "cpu")
    best = nn.functional.cross_entropy(model(x)[:, -1, :], y)
    assert torch.isclose(loss, best), f"use the LAST token's scores, model(input_batch)[:, -1, :] (loss {loss.item():.3f})"
    loader = DataLoader(TensorDataset(torch.cat([x, x]), torch.tensor([1, 0, 1, 0, 1, 1, 1, 1])), batch_size=4)
    acc = L.calc_accuracy_loader(loader, model, "cpu")
    assert abs(acc - 0.75) < 1e-9, f"6 of these 8 predictions are right, so accuracy should be 0.75, got {acc}"
    first = L.calc_accuracy_loader(loader, model, "cpu", num_batches=1)
    assert first == 1.0, f"with num_batches=1 only the first batch counts (4 of 4 right), got {first}"
    return "the last token decides; 6 of 8 right = 75%"


# --- 5. training ------------------------------------------------------------

def free_detector_data(n, seed):
    """Messages of 8 tokens; label 1 when the 'word' FREE (token 7) is in it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(8, SMALL["vocab_size"], (n, 8), generator=g)
    y = torch.arange(n) % 2
    where = torch.randint(0, 8, (n,), generator=g)
    x[y == 1, where[y == 1]] = 7
    return x, y


def test_training():
    torch.manual_seed(123)
    model = L.add_classification_head(L.GPTModel(SMALL))
    x, y = free_detector_data(320, seed=1)
    train_loader = DataLoader(TensorDataset(x[:256], y[:256]), batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(x[256:], y[256:]), batch_size=8)
    frozen_before = model.tok_emb.weight.detach().clone()
    head_before = model.out_head.weight.detach().clone()
    acc_before = L.calc_accuracy_loader(val_loader, model, "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        result = L.train_classifier(model, train_loader, val_loader, optimizer, "cpu",
                                    num_epochs=6, eval_freq=16, eval_iter=4)
    train_losses, val_losses, train_accs, val_accs, examples_seen = result
    assert examples_seen == 6 * 32 * 8, f"6 epochs x 32 batches x 8 messages = 1,536 examples, got {examples_seen}"
    assert not torch.equal(model.out_head.weight, head_before), (
        "the head never changed: zero_grad(), then backward(), then step()")
    assert torch.equal(model.tok_emb.weight, frozen_before), "frozen weights changed: check add_classification_head"
    assert len(train_accs) == len(val_accs) == 6, "one accuracy per epoch"
    assert "Ep 1 (Step 000000)" in log.getvalue(), "train_classifier should print the book's progress lines"
    assert train_losses[-1] < train_losses[0], (
        f"the loss should go down: {train_losses[0]:.3f} -> {train_losses[-1]:.3f}. "
        "The order is zero_grad(), backward(), step()")
    acc_after = L.calc_accuracy_loader(val_loader, model, "cpu")
    assert acc_after >= 0.9, f"after training, validation accuracy should be at least 90%, got {acc_after:.0%}"
    toy.update(before=acc_before, after=acc_after, loss=(train_losses[0], train_losses[-1]))
    return f"a tiny GPT learned its task: validation accuracy {acc_before:.0%} -> {acc_after:.0%}"


print("Lesson 19 checker\n")
check("1. balance and split", test_balance_split)
check("2. one length for every message", test_dataset)
check("3. classification head", test_head)
check("4. loss and accuracy from the last token", test_loss_accuracy)
check("5. training loop", test_training)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nYour 5 pieces just fine-tuned a tiny GPT to spot the 'word' FREE (token 7) in a message:")
    print(f"  loss {toy['loss'][0]:.2f} -> {toy['loss'][1]:.2f}, validation accuracy "
          f"{toy['before']:.0%} -> {toy['after']:.0%}, with only the last block and the head learning.")
    print("  demo19.py does the same with GPT-2 and 1,045 real text messages.")
    print("\nNext (downloads the 200 KB dataset once):  python demo19.py")
else:
    print("Fix the first ❌, then run the checker again.")
