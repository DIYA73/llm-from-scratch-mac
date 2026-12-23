"""Checker for Lesson 17.  Run:  python check17.py"""
import traceback

import torch
from torch import nn
from torch.nn import functional as F

import lesson17 as L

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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson17.py"
                  f" (answers17.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: NameError: {error}  (lesson17.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


SMALL = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
         "n_layers": 3, "drop_rate": 0.0, "qkv_bias": False}


def close(a, b, atol=1e-5):
    return a.shape == b.shape and torch.allclose(a, b, atol=atol)


# --- 1. LayerNorm -----------------------------------------------------------

def test_layer_norm():
    torch.manual_seed(123)
    x = torch.randn(2, 5)                      # the book's example batch
    ln = L.LayerNorm(emb_dim=5)
    assert isinstance(ln.scale, nn.Parameter) and isinstance(ln.shift, nn.Parameter), (
        "keep self.scale and self.shift as nn.Parameter: Lesson 18 loads GPT-2's numbers into them")
    out = ln(x)
    assert close(out.mean(dim=-1), torch.zeros(2)), "every row should have mean 0: subtract the mean"
    assert close(out.var(dim=-1, unbiased=False), torch.ones(2), atol=1e-4), (
        "every row should have variance 1: divide by torch.sqrt(var + self.eps)")
    with torch.no_grad():
        ln.scale.fill_(2.0)
        ln.shift.fill_(1.0)
    expected = 2.0 * F.layer_norm(x, (5,), eps=1e-5) + 1.0
    assert close(ln(x).detach(), expected, atol=1e-4), "return self.scale * norm_x + self.shift"
    return "mean 0, variance 1, same as the book"


# --- 2. GELU ----------------------------------------------------------------

def test_gelu():
    x = torch.linspace(-3, 3, 61)                  # -3.0, -2.9, ..., 3.0
    out = L.GELU()(x)
    assert close(out, F.gelu(x, approximate="tanh"), atol=1e-5), (
        "GELU should be 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))")
    return f"GELU(-1) = {out[20].item():.3f}, a little below 0, where ReLU gives exactly 0"


# --- 3. feed-forward --------------------------------------------------------

def test_feed_forward():
    torch.manual_seed(0)
    ff = L.FeedForward(SMALL)
    first, act, last = ff.layers
    assert isinstance(first, nn.Linear) and (first.in_features, first.out_features) == (16, 64), (
        f"the first Linear should go from emb_dim to 4 * emb_dim (16 -> 64 here), "
        f"got {first.in_features} -> {first.out_features}")
    assert isinstance(act, L.GELU), "the middle layer should be GELU()"
    assert isinstance(last, nn.Linear) and (last.in_features, last.out_features) == (64, 16), (
        f"the last Linear should go back from 4 * emb_dim to emb_dim (64 -> 16 here), "
        f"got {last.in_features} -> {last.out_features}")
    x = torch.randn(2, 3, 16)
    assert ff(x).shape == x.shape, "the output should have the same shape as the input"
    n = sum(p.numel() for p in L.FeedForward(L.GPT_CONFIG_124M).parameters())
    return f"768 -> 3,072 -> 768, {n:,} parameters in GPT-2's"


# --- 4. transformer block ---------------------------------------------------

def test_block():
    torch.manual_seed(0)
    block = L.TransformerBlock(SMALL)
    for name in ("att", "ff", "norm1", "norm2", "drop_shortcut"):
        assert hasattr(block, name), f"__init__ needs self.{name}"
    x = torch.randn(2, 5, 16)
    out = block(x)
    assert torch.is_tensor(out) and out.shape == x.shape, (
        f"the block should keep the shape (2, 5, 16), got {tuple(out.shape) if torch.is_tensor(out) else out}")
    with torch.no_grad():
        half = x + block.att(block.norm1(x))
        expected = half + block.ff(block.norm2(half))
    assert close(out.detach(), expected), (
        "each half should be: shortcut = x; x = norm -> layer -> dropout; x = x + shortcut "
        "(the second half uses self.ff)")
    changed = x.clone()
    changed[:, -1] += 1.0
    with torch.no_grad():
        assert torch.allclose(block(changed)[:, :-1], out[:, :-1], atol=1e-6), (
            "changing the last token changed earlier outputs: something is peeking ahead")
    return "x + attention(norm(x)), then x + feed_forward(norm(x))"


# --- 5. GPT model -----------------------------------------------------------

def test_gpt():
    torch.manual_seed(0)
    small = L.GPTModel(SMALL)
    for name in ("tok_emb", "pos_emb", "drop_emb", "trf_blocks", "final_norm", "out_head"):
        assert hasattr(small, name), f"__init__ needs self.{name}"
    assert len(small.trf_blocks) == 3, (
        f"trf_blocks should hold cfg['n_layers'] blocks (3 here), got {len(small.trf_blocks)}")
    assert small.out_head.out_features == 50, "out_head should give one score per vocab token: cfg['vocab_size']"
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = small(idx)
    assert torch.is_tensor(out) and tuple(out.shape) == (2, 3, 50), (
        f"the model should return (batch, seq_len, vocab_size) = (2, 3, 50), got {tuple(out.shape)}")
    with torch.no_grad():
        x = small.trf_blocks(small.tok_emb(idx) + small.pos_emb(torch.arange(3)))
        expected = small.out_head(small.final_norm(x))
    assert close(out.detach(), expected), "after the blocks: x = self.final_norm(x), then self.out_head(x)"

    torch.manual_seed(123)                     # exactly the book's example
    gpt2 = L.GPTModel(L.GPT_CONFIG_124M)
    batch = torch.tensor([[6109, 3626, 6100, 345],     # "Every effort moves you"
                          [6109, 1110, 6622, 257]])    # "Every day holds a"
    logits = gpt2(batch)
    assert tuple(logits.shape) == (2, 4, 50257), f"expected (2, 4, 50257), got {tuple(logits.shape)}"
    book_first = torch.tensor([0.3613, 0.4222, -0.0711])
    assert torch.allclose(logits[0, 0, :3].detach(), book_first, atol=1e-3), (
        f"the first scores are {[round(v, 4) for v in logits[0, 0, :3].tolist()]}, "
        "the book prints [0.3613, 0.4222, -0.0711]")
    total = sum(p.numel() for p in gpt2.parameters())
    tied = total - gpt2.out_head.weight.numel()
    assert total == 163_009_536, f"GPT-2 small should have 163,009,536 parameters, got {total:,}"
    return f"{total:,} parameters ({tied:,} without out_head), the same scores as the book"


print("Lesson 17 checker\n")
check("1. LayerNorm", test_layer_norm)
check("2. GELU", test_gelu)
check("3. feed-forward", test_feed_forward)
check("4. transformer block", test_block)
check("5. GPT model", test_gpt)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")
if score == len(results):
    print("\nYou just built GPT-2 small, all 124 million parameters of it.")
    print("Next:  python demo17.py")
else:
    print("Fix the first ❌, then run the checker again.")
