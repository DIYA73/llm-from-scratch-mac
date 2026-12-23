"""Checker for Lesson 16.  Run:  python check16.py"""
import math
import traceback

import torch
from torch import nn

import lesson16 as L

results = []


def check(name, test):
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except NameError as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson16.py")
        else:
            print(f"  ❌ {name}: NameError: {error}  (lesson16.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def reference_causal_softmax(scores):
    n = scores.shape[-1]
    hide = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    return torch.softmax(scores.masked_fill(hide, -torch.inf), dim=-1)


def close(a, b):
    return a.shape == b.shape and torch.allclose(a, b, atol=1e-5)


BATCH = torch.stack([L.BOOK_INPUTS, L.BOOK_INPUTS])   # the book's batch: the sentence twice


def later_change_leaves_earlier_alone(module, x):
    """Change the last word; every earlier output must stay the same."""
    changed = x.clone()
    changed[:, -1] = changed[:, -1] + 1.0
    with torch.no_grad():
        return torch.allclose(module(x)[:, :-1], module(changed)[:, :-1], atol=1e-6)


# --- 1. simple attention ----------------------------------------------------

def test_simple_attention():
    context, weights = L.simple_attention(L.BOOK_INPUTS)
    assert torch.is_tensor(weights) and tuple(weights.shape) == (6, 6), (
        "weights should be (6, 6): one row of weights for each of the 6 words")
    assert torch.allclose(weights.sum(dim=-1), torch.ones(6), atol=1e-5), (
        "every row of weights should add up to 1: softmax the scores along dim=-1")
    expected = torch.softmax(L.BOOK_INPUTS @ L.BOOK_INPUTS.T, dim=-1)
    assert close(weights, expected), "weights should be torch.softmax(scores, dim=-1)"
    assert close(context, expected @ L.BOOK_INPUTS), "context should be weights @ inputs"
    journey = ", ".join(f"{v:.4f}" for v in context[1].tolist())
    return f"journey -> [{journey}], same as the book"


# --- 2. causal mask ---------------------------------------------------------

def test_causal_softmax():
    scores = torch.randn(2, 5, 5, generator=torch.Generator().manual_seed(0))
    weights = L.causal_softmax(scores.clone())
    assert torch.is_tensor(weights) and weights.shape == scores.shape, (
        f"causal_softmax should keep the shape {tuple(scores.shape)}")
    above = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[:, above] == 0), (
        "everything above the diagonal should be 0: mask with torch.triu(ones, diagonal=1)")
    assert torch.all(weights[:, ~above] > 0), (
        "the diagonal must stay visible (a word can look at itself): use diagonal=1, not 0")
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5), (
        "every row should add up to 1: softmax along dim=-1")
    assert close(weights, reference_causal_softmax(scores)), (
        "fill -inf where the mask is True, then softmax along dim=-1")
    return "no peeking at later words"


# --- 3. one head ------------------------------------------------------------

def test_causal_attention():
    torch.manual_seed(123)
    head = L.CausalAttention(d_in=3, d_out=2)
    out = head(BATCH)
    assert torch.is_tensor(out) and tuple(out.shape) == (2, 6, 2), (
        f"output should be (batch, tokens, d_out) = (2, 6, 2), got {tuple(out.shape)}")
    with torch.no_grad():
        q, k, v = head.W_query(BATCH), head.W_key(BATCH), head.W_value(BATCH)
        expected = reference_causal_softmax(q @ k.transpose(1, 2) / math.sqrt(2)) @ v
    assert close(out.detach(), expected), (
        "use keys from x, scale the scores by keys.shape[-1] ** 0.5, and return weights @ values")
    assert later_change_leaves_earlier_alone(head, BATCH), "a word must not see the words after it"
    first = ", ".join(f"{v:.4f}" for v in out[0, 0].tolist())
    return f"first word -> [{first}], same as the book"


# --- 4. multi-head ----------------------------------------------------------

def test_multi_head():
    torch.manual_seed(123)
    mha = L.MultiHeadAttention(d_in=3, d_out=4, num_heads=2)
    assert mha.head_dim == 2, f"head_dim should be d_out // num_heads = 4 // 2 = 2, got {mha.head_dim}"
    t = torch.arange(2 * 6 * 4, dtype=torch.float).view(2, 6, 4)
    split = mha.split_heads(t)
    assert tuple(split.shape) == (2, 2, 6, 2), (
        f"split_heads should give (batch, heads, tokens, head_dim) = (2, 2, 6, 2), got {tuple(split.shape)}")
    out = mha(BATCH)
    assert torch.is_tensor(out) and tuple(out.shape) == (2, 6, 4), (
        f"output should be (batch, tokens, d_out) = (2, 6, 4), got {tuple(out.shape)}")
    with torch.no_grad():
        def heads(t):
            return t.view(2, 6, 2, 2).transpose(1, 2)
        q, k, v = heads(mha.W_query(BATCH)), heads(mha.W_key(BATCH)), heads(mha.W_value(BATCH))
        context = reference_causal_softmax(q @ k.transpose(2, 3) / math.sqrt(2)) @ v
        expected = mha.out_proj(context.transpose(1, 2).reshape(2, 6, 4))
    assert close(out.detach(), expected), (
        "use weights @ values, then glue the heads back together with .view(b, num_tokens, self.d_out)")
    assert later_change_leaves_earlier_alone(mha, BATCH), "a word must not see the words after it"
    torch.manual_seed(123)
    book = L.MultiHeadAttention(d_in=3, d_out=2, num_heads=2)(BATCH)
    first = ", ".join(f"{v:.4f}" for v in book[0, 0].tolist())
    return f"the book's 2-head example -> [{first}], same as the book"


# --- 5. the model -----------------------------------------------------------

def test_model():
    torch.manual_seed(0)
    model = L.TinyAttentionLM(vocab_size=11, context_length=6, emb_dim=8, num_heads=2)
    for name in ("tok_emb", "pos_emb", "att", "out_head"):
        assert hasattr(model, name), f"__init__ needs self.{name}"
    assert isinstance(model.att, L.MultiHeadAttention) and model.att.num_heads == 2, (
        "att should be MultiHeadAttention(emb_dim, emb_dim, num_heads, dropout)")
    idx = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    out = model(idx)
    assert torch.is_tensor(out) and tuple(out.shape) == (2, 4, 11), (
        f"forward should return (batch, seq_len, vocab_size) = (2, 4, 11), got {tuple(out.shape)}")
    with torch.no_grad():
        x = model.tok_emb(idx) + model.pos_emb(torch.arange(4))
        expected = model.out_head(x + model.att(x))
    assert close(out.detach(), expected), "forward should be: x = x + self.att(x), then return self.out_head(x)"
    later = idx.clone()
    later[:, -1] = 0
    with torch.no_grad():
        assert torch.allclose(model(later)[:, :-1], out[:, :-1], atol=1e-6), (
            "changing the last word changed earlier scores: the model is peeking ahead")
        earlier = idx.clone()
        earlier[:, 0] = 9
        assert not torch.allclose(model(earlier)[:, 1:], out[:, 1:]), (
            "changing the first word should change the scores after it: that's what attention adds")
    return "later words now see earlier ones"


print("Lesson 16 checker\n")
check("1. simple attention", test_simple_attention)
check("2. causal mask", test_causal_softmax)
check("3. one attention head", test_causal_attention)
check("4. multi-head attention", test_multi_head)
check("5. tiny attention model", test_model)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")


class NoAttention(nn.Module):
    """Stands in for attention and adds nothing: this is Lesson 15's model again."""
    def forward(self, x):
        return torch.zeros_like(x)


def train_on_pattern(model, steps=300):
    """The pattern 0 1 0 2 0 3 0 1 0 2 0 3 ...: what comes after a 0 depends on
    the word BEFORE the 0, so a model that sees only one word can't know it."""
    pattern = torch.tensor([0, 1, 0, 2, 0, 3] * 50)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for step in range(steps):
        start = torch.randint(0, len(pattern) - 9, (16,))
        x = torch.stack([pattern[s:s + 8] for s in start])
        y = torch.stack([pattern[s + 1:s + 9] for s in start])
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


if score == len(results):
    torch.manual_seed(123)
    old = L.TinyAttentionLM(vocab_size=4, context_length=8, emb_dim=16, num_heads=2)
    old.att = NoAttention()
    old_loss = train_on_pattern(old)
    torch.manual_seed(123)
    new = L.TinyAttentionLM(vocab_size=4, context_length=8, emb_dim=16, num_heads=2)
    new_loss = train_on_pattern(new)
    idx = torch.tensor([[1, 0]])
    with torch.no_grad():
        for _ in range(8):
            idx = torch.cat((idx, new(idx[:, -8:])[:, -1:].argmax(dim=-1)), dim=1)
    print("\nBoth models trained on the pattern 0 1 0 2 0 3 0 1 0 2 0 3 ...")
    print(f"  without attention (Lesson 15): loss {old_loss:.2f}, it can't tell which word comes after a 0")
    print(f"  with your attention:           loss {new_loss:.2f}, and from [1, 0] it writes: "
          f"{' '.join(map(str, idx[0].tolist()))}")
    print("\nNext:  python demo16.py")
else:
    print("Fix the first ❌, then run the checker again.")
