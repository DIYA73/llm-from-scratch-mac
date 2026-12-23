"""Checker for Lesson 15.  Run:  python check15.py"""
import math
import traceback

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import lesson15 as L

results = []


def check(name, test):
    try:
        note = test()
    except NotImplementedError as error:
        print(f"  ❌ {name}: not written yet ({error})")
        results.append(False)
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except NameError as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson15.py")
        else:
            print(f"  ❌ {name}: NameError: {error}  (lesson15.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# --- 1. tokenizer -----------------------------------------------------------

TEXT = "Hello, world. Is this a test?"
VOCAB = {",": 0, ".": 1, "?": 2, "Hello": 3, "Is": 4, "a": 5, "test": 6,
         "this": 7, "world": 8, "<|endoftext|>": 9, "<|unk|>": 10}


def test_tokenizer():
    vocab = L.build_vocab(TEXT)
    assert isinstance(vocab, dict), f"build_vocab should return a dict, got {type(vocab).__name__}"
    assert vocab == VOCAB, (
        f"build_vocab gave {vocab}\n     expected {VOCAB}\n"
        "     (sorted unique tokens first, then <|endoftext|>, then <|unk|>)")
    tok = L.SimpleTokenizer(VOCAB)
    ids = tok.encode(TEXT)
    assert ids == [3, 0, 8, 1, 4, 7, 5, 6, 2], f"encode gave {ids}, expected [3, 0, 8, 1, 4, 7, 5, 6, 2]"
    ids = tok.encode("Hello, Python.")
    assert ids == [3, 0, 10, 1], (
        f'encode("Hello, Python.") gave {ids}, expected [3, 0, 10, 1]: '
        "a word that isn't in the vocab must become <|unk|> (id 10)")
    ids = tok.encode("a <|endoftext|> test")
    assert ids == [5, 9, 6], f'encode("a <|endoftext|> test") gave {ids}, expected [5, 9, 6]'
    text = tok.decode([3, 0, 8, 1, 4, 7, 5, 6, 2])
    assert text == TEXT, f"decode gave {text!r}, expected {TEXT!r} (remove the space before punctuation)"
    text = tok.decode([3, 0, 10, 1])
    assert text == "Hello, <|unk|>.", f"decode([3, 0, 10, 1]) gave {text!r}, expected 'Hello, <|unk|>.'"
    return "text -> ids -> the same text"


# --- 2. dataset -------------------------------------------------------------

def test_dataset():
    ds = L.NextTokenDataset(list(range(10)), max_length=4, stride=4)
    assert len(ds) == 2, f"10 ids, max_length=4, stride=4 should give 2 windows, got {len(ds)}"
    x, y = ds[0]
    assert torch.is_tensor(x) and torch.is_tensor(y), "__getitem__ should return two tensors: (input, target)"
    assert x.dtype == torch.long and y.dtype == torch.long, (
        f"use dtype=torch.long (got {x.dtype}): embedding layers need whole-number ids")
    assert (x.tolist(), y.tolist()) == ([0, 1, 2, 3], [1, 2, 3, 4]), (
        f"window 0 gave input {x.tolist()}, target {y.tolist()}; expected [0, 1, 2, 3] and [1, 2, 3, 4]")
    x, y = ds[1]
    assert (x.tolist(), y.tolist()) == ([4, 5, 6, 7], [5, 6, 7, 8]), (
        f"window 1 gave input {x.tolist()}, target {y.tolist()}; expected [4, 5, 6, 7] and [5, 6, 7, 8]")
    ds = L.NextTokenDataset(list(range(10)), max_length=4, stride=1)
    assert len(ds) == 6, f"with stride=1 the windows overlap: 10 ids should give 6 windows, got {len(ds)}"
    x, y = ds[5]
    assert (x.tolist(), y.tolist()) == ([5, 6, 7, 8], [6, 7, 8, 9]), (
        f"the last window gave input {x.tolist()}, target {y.tolist()}; expected [5, 6, 7, 8] and [6, 7, 8, 9]")
    xb, yb = next(iter(DataLoader(ds, batch_size=3)))
    assert tuple(xb.shape) == (3, 4) and tuple(yb.shape) == (3, 4), (
        f"a DataLoader batch of 3 should be (3, 4), got {tuple(xb.shape)}")
    return "target = input moved one step right"


# --- 3. model ---------------------------------------------------------------

def test_model():
    torch.manual_seed(0)
    model = L.NextTokenModel(vocab_size=11, context_length=6, emb_dim=8)
    for name in ("tok_emb", "pos_emb", "out_head"):
        assert hasattr(model, name), f"__init__ needs self.{name}"
    assert isinstance(model.tok_emb, nn.Embedding) and (
        model.tok_emb.num_embeddings, model.tok_emb.embedding_dim) == (11, 8), (
        "tok_emb should be nn.Embedding(vocab_size, emb_dim)")
    assert isinstance(model.pos_emb, nn.Embedding) and (
        model.pos_emb.num_embeddings, model.pos_emb.embedding_dim) == (6, 8), (
        "pos_emb should be nn.Embedding(context_length, emb_dim)")
    assert isinstance(model.out_head, nn.Linear) and (
        model.out_head.in_features, model.out_head.out_features) == (8, 11), (
        "out_head should be nn.Linear(emb_dim, vocab_size, bias=False)")
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = model(idx)
    assert torch.is_tensor(out), f"forward should return a tensor, got {type(out).__name__}"
    assert tuple(out.shape) == (2, 3, 11), (
        f"forward should return (batch, seq_len, vocab_size) = (2, 3, 11), got {tuple(out.shape)}")
    with torch.no_grad():
        expected = model.out_head(model.tok_emb(idx) + model.pos_emb(torch.arange(3)))
    assert torch.allclose(out, expected, atol=1e-6), (
        "forward should return out_head(tok_emb(ids) + pos_emb(positions 0..seq_len-1))")
    n_params = sum(p.numel() for p in model.parameters())
    return f"{n_params} parameters"


# --- 4. loss ----------------------------------------------------------------

class KnowsNothing(nn.Module):
    """Gives every token the same score."""
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx):
        return torch.zeros(*idx.shape, self.vocab_size)


class FixedScores(nn.Module):
    """Returns the same random scores every time, and they can learn."""
    def __init__(self, scores):
        super().__init__()
        self.scores = nn.Parameter(scores)

    def forward(self, idx):
        return self.scores


def test_loss():
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    y = torch.tensor([[2, 3, 4], [5, 6, 7]])
    loss = L.calc_loss_batch(x, y, KnowsNothing(11))
    assert torch.is_tensor(loss) and loss.dim() == 0, (
        "calc_loss_batch should return one number as a tensor (the mean), not a list or a float")
    assert abs(loss.item() - math.log(11)) < 1e-4, (
        f"a model that knows nothing should score ln(11) = {math.log(11):.4f}, got {loss.item():.4f}")
    scores = torch.randn(2, 3, 11, generator=torch.Generator().manual_seed(3))
    model = FixedScores(scores)
    loss = L.calc_loss_batch(x, y, model)
    expected = F.cross_entropy(scores.reshape(6, 11), y.reshape(6))
    assert abs(loss.item() - expected.item()) < 1e-5, (
        f"got {loss.item():.4f}, expected {expected.item():.4f}: "
        "use cross_entropy(logits.flatten(0, 1), target_batch.flatten())")
    assert loss.requires_grad, "return the loss tensor itself (no .item(), no torch.no_grad()), so loss.backward() works"
    return f"knows nothing = ln(11) = {math.log(11):.2f}"


# --- 5. generation ----------------------------------------------------------

class NextIsPlusOne(nn.Module):
    """Always predicts token + 1, and refuses more than context_size tokens."""
    def __init__(self, vocab_size, context_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_size = context_size

    def forward(self, idx):
        assert idx.shape[1] <= self.context_size, (
            f"the model got {idx.shape[1]} tokens but context_size is {self.context_size}: "
            "crop with idx[:, -context_size:] before calling the model")
        return F.one_hot((idx + 1) % self.vocab_size, self.vocab_size).float()


def test_generate():
    model = NextIsPlusOne(vocab_size=5, context_size=3)
    prompt = torch.tensor([[0, 1], [2, 3]])
    out = L.generate_text_simple(model, prompt, max_new_tokens=2, context_size=3)
    assert torch.is_tensor(out), f"return idx as a tensor, got {type(out).__name__}"
    assert tuple(out.shape) == (2, 4), (
        f"a prompt of shape (2, 2) plus 2 new tokens should give shape (2, 4), got {tuple(out.shape)}")
    assert out[:, :2].tolist() == prompt.tolist(), "keep the prompt and add the new tokens after it"
    assert out.tolist() == [[0, 1, 2, 3], [2, 3, 4, 0]], (
        f"got {out.tolist()}, expected [[0, 1, 2, 3], [2, 3, 4, 0]]: "
        "take the LAST position's scores, logits[:, -1, :], then argmax")
    out = L.generate_text_simple(model, torch.tensor([[3]]), max_new_tokens=6, context_size=3)
    assert out.tolist() == [[3, 4, 0, 1, 2, 3, 4]], f"got {out.tolist()}, expected [[3, 4, 0, 1, 2, 3, 4]]"
    return "predict, append, repeat"


print("Lesson 15 checker\n")
check("1. tokenizer", test_tokenizer)
check("2. next-token windows", test_dataset)
check("3. tiny model", test_model)
check("4. loss", test_loss)
check("5. generation", test_generate)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    torch.manual_seed(123)
    ids = [0, 1, 2, 3, 4] * 40
    loader = DataLoader(L.NextTokenDataset(ids, 8, 8), batch_size=4, shuffle=True)
    model = L.NextTokenModel(vocab_size=5, context_length=8, emb_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = []
    for epoch in range(15):
        for x, y in loader:
            loss = L.calc_loss_batch(x, y, model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    out = L.generate_text_simple(model, torch.tensor([[0]]), 9, 8)[0].tolist()
    print("\nYour 5 pieces just trained a model on the pattern 0 1 2 3 4 0 1 2 3 4 ...")
    print(f"  loss {losses[0]:.2f} -> {losses[-1]:.2f}, and from [0] it writes: {' '.join(map(str, out))}")
    print("\nNext:  python demo15.py")
else:
    print("Fix the first ❌, then run the checker again.")
