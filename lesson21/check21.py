"""Checker for Lesson 21 (no download needed).  Run:  python check21.py"""
import contextlib
import io
import traceback

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import lesson21 as L
import lesson19          # importing lesson21 put lessons 17 to 19 on the path

results = []
toy = {}


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson21.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson21.py"
                  f" (answers21.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson21.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# A tiny GPT with GPT-2's shape: 3 blocks, 6 Linear layers in each.
SMALL = {"vocab_size": 60, "context_length": 16, "emb_dim": 24, "n_heads": 3,
         "n_layers": 3, "drop_rate": 0.0, "qkv_bias": True}


def lora_layers(model):
    return [name for name, m in model.named_modules() if isinstance(m, L.LinearWithLoRA)]


# --- 1. LoRALayer -----------------------------------------------------------

def test_lora_layer():
    torch.manual_seed(0)
    layer = L.LoRALayer(6, 4, rank=2, alpha=4)
    assert tuple(layer.A.shape) == (6, 2), f"A should be (in_dim, rank) = (6, 2), got {tuple(layer.A.shape)}"
    assert tuple(layer.B.shape) == (2, 4), (
        f"B should be (rank, out_dim) = (2, 4), got {tuple(layer.B.shape)}: torch.zeros(rank, out_dim)")
    assert torch.count_nonzero(layer.B) == 0, "B should start at zero"
    x = torch.randn(3, 5, 6)
    try:
        out = layer(x)
    except RuntimeError as error:
        if "cannot be multiplied" not in str(error):
            raise
        raise AssertionError("x @ A has shape (..., rank): multiply it by B, which goes from rank to out_dim") from None
    assert tuple(out.shape) == (3, 5, 4), f"6 numbers in should give 4 out: shape (3, 5, 4), got {tuple(out.shape)}"
    assert torch.count_nonzero(out) == 0, "while B is all zeros the update should be exactly 0: x @ A @ B"
    with torch.no_grad():
        layer.B.copy_(torch.randn(2, 4))
    want = 2.0 * (x @ layer.A @ layer.B)
    assert torch.allclose(layer(x), want, atol=1e-6), (
        "the update is (alpha / rank) * (x @ A @ B): here 4 / 2 = 2 times x @ A @ B")
    return "A is (6, 2), B is (2, 4) and starts at 0, update = (alpha / rank) * x @ A @ B"


# --- 2. LinearWithLoRA ------------------------------------------------------

def test_linear_with_lora():
    torch.manual_seed(0)
    linear = nn.Linear(5, 3)
    wrapped = L.LinearWithLoRA(linear, rank=2, alpha=2)
    assert wrapped.linear is linear, "keep the original layer as self.linear"
    shapes = (tuple(wrapped.lora.A.shape), tuple(wrapped.lora.B.shape))
    assert shapes == ((5, 2), (2, 3)), (
        f"Linear(5 -> 3) needs LoRA from 5 to 3: A (5, 2) and B (2, 3), got A {shapes[0]} and B {shapes[1]}. "
        "Use linear.in_features and linear.out_features")
    x = torch.randn(4, 5)
    assert torch.equal(wrapped(x), linear(x)), (
        "with B at zero the output should be exactly the old layer's: self.linear(x) + self.lora(x)")
    with torch.no_grad():
        wrapped.lora.B.copy_(torch.randn(2, 3))
    want = linear(x) + x @ wrapped.lora.A @ wrapped.lora.B
    assert torch.allclose(wrapped(x), want, atol=1e-6), "the output should be self.linear(x) + self.lora(x)"
    return "same output as the old layer at first, then old output + update"


# --- 3. replace_linear_with_lora --------------------------------------------

def test_replace():
    torch.manual_seed(0)
    model = L.GPTModel(SMALL)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        before = model(x)
    try:
        L.replace_linear_with_lora(model, rank=2, alpha=2)
    except RecursionError:
        raise AssertionError("it never stops: in the else branch, search inside the child, "
                             "replace_linear_with_lora(module, rank, alpha), not the whole model again") from None
    except AttributeError as error:
        if "in_features" not in str(error):
            raise
        raise AssertionError("only Linear layers get LoRA: isinstance(module, nn.Linear). "
                             f"Here it tried to wrap something else ({error})") from None
    plain = [name for name, m in model.named_modules() if type(m) is nn.Linear and not name.endswith(".linear")]
    assert not plain, f"these Linear layers didn't get LoRA: {plain[:3]}"
    found = lora_layers(model)
    want = ([f"trf_blocks.{b}.{part}" for b in range(3) for part in
             ("att.W_query", "att.W_key", "att.W_value", "att.out_proj", "ff.layers.0", "ff.layers.2")] + ["out_head"])
    assert sorted(found) == sorted(want), (
        f"3 blocks x 6 Linear layers + out_head = 19 LoRA layers, got {len(found)}: {found[:4]}")
    with torch.no_grad():
        after = model(x)
    assert torch.equal(before, after), "right after adding LoRA (B = 0) the model should give exactly the same outputs"
    return "all 19 Linear layers of a 3-block GPT wrapped, outputs unchanged"


# --- 4. freeze and count ----------------------------------------------------

def test_freeze_count():
    torch.manual_seed(0)
    model = L.GPTModel(SMALL)
    total = sum(p.numel() for p in model.parameters())
    assert L.count_trainable(model) == total, (
        f"a new model can train all {total:,} parameters, count_trainable says {L.count_trainable(model):,}")
    L.freeze(model)
    learning = [name for name, p in model.named_parameters() if p.requires_grad]
    assert not learning, f"after freeze nothing should learn (requires_grad = False), but these still do: {learning[:3]}"
    assert L.count_trainable(model) == 0, (
        f"everything is frozen, yet count_trainable says {L.count_trainable(model):,}: "
        "count only the parameters with p.requires_grad")
    # The book's numbers with a full-size GPT-2 small, built on the "meta" device:
    # every shape is real, but no memory is used and nothing is computed.
    with torch.device("meta"):
        gpt2 = L.add_spam_head(L.GPTModel(L.CLASSIFIER_CONFIG))
        before = L.count_trainable(gpt2)
        L.freeze(gpt2)
        frozen = L.count_trainable(gpt2)
        L.replace_linear_with_lora(gpt2, rank=16, alpha=16)
        lora = L.count_trainable(gpt2)
    counts = (before, frozen, lora)
    assert counts == (124_441_346, 0, 2_666_528), (
        f"GPT-2 small with its spam head: the book counts 124,441,346 trainable parameters, 0 after freezing, "
        f"2,666,528 with LoRA (rank 16). Yours: {before:,}, {frozen:,}, {lora:,}")
    return f"GPT-2 small: 124,441,346 -> 0 -> 2,666,528 trainable ({lora / before:.1%}), as in the book"


# --- 5. merge ---------------------------------------------------------------

def test_merge():
    torch.manual_seed(0)
    model = L.GPTModel(SMALL)
    plain_count = sum(p.numel() for p in model.parameters())
    L.freeze(model)
    L.replace_linear_with_lora(model, rank=2, alpha=4)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, L.LoRALayer):
                m.B.normal_(0, 0.05)         # as if training had changed B
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        want = model(x)
    try:
        out = L.merge_lora(model)
    except RuntimeError as error:
        if "must match" not in str(error):
            raise
        raise AssertionError("W is stored as (out, in) but A @ B is (in, out): flip it with .T") from None
    assert out is model, "merge_lora should return the model"
    left = [name for name, m in model.named_modules() if isinstance(m, (L.LinearWithLoRA, L.LoRALayer))]
    assert not left, f"after merging there should be no LoRA layers left, but there are: {left[:3]}"
    with torch.no_grad():
        got = model(x)
    diff = (got - want).abs().max().item()
    assert diff < 1e-4, (
        f"the merged model should give the same outputs as the LoRA model, but they differ by up to {diff:.3f}. "
        "W_new = W + (alpha / rank) * (A @ B).T")
    count = sum(p.numel() for p in model.parameters())
    assert count == plain_count, f"a merged model has the plain GPT's {plain_count:,} parameters, got {count:,}"
    return f"same outputs (largest difference {diff:.0e}), and a plain GPT again"


# --- bonus: LoRA fine-tunes a frozen tiny GPT --------------------------------

def free_detector_data(n, seed):
    """Lesson 19's toy task: messages of 8 tokens, label 1 when the 'word' FREE (token 7) is in it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(8, SMALL["vocab_size"], (n, 8), generator=g)
    y = torch.arange(n) % 2
    where = torch.randint(0, 8, (n,), generator=g)
    x[y == 1, where[y == 1]] = 7
    return x, y


def bonus():
    torch.manual_seed(123)
    model = L.add_spam_head(L.GPTModel(SMALL))
    total = sum(p.numel() for p in model.parameters())
    L.freeze(model)
    L.replace_linear_with_lora(model, rank=2, alpha=4)
    trainable = L.count_trainable(model)
    x, y = free_detector_data(320, seed=1)
    train_loader = DataLoader(TensorDataset(x[:256], y[:256]), batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(x[256:], y[256:]), batch_size=8)
    before = lesson19.calc_accuracy_loader(val_loader, model, "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    with contextlib.redirect_stdout(io.StringIO()):
        lesson19.train_classifier(model, train_loader, val_loader, optimizer, "cpu",
                                  num_epochs=8, eval_freq=32, eval_iter=4)
    after = lesson19.calc_accuracy_loader(val_loader, model, "cpu")
    L.merge_lora(model)
    merged = lesson19.calc_accuracy_loader(val_loader, model, "cpu")
    print("\nYour 5 pieces just fine-tuned a frozen tiny GPT with LoRA (Lesson 19's toy task: find FREE):")
    print(f"  {trainable:,} of {total:,} parameters learned ({trainable / total:.0%}),"
          f" validation accuracy {before:.0%} -> {after:.0%}")
    print(f"  merged back into a plain GPT: still {merged:.0%}")


print("Lesson 21 checker\n")
check("1. the low-rank update (LoRALayer)", test_lora_layer)
check("2. a Linear layer plus its update", test_linear_with_lora)
check("3. LoRA on every Linear layer", test_replace)
check("4. freeze GPT-2, count what learns", test_freeze_count)
check("5. fold the updates into W (merge)", test_merge)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    bonus()
    print("\nNext (no new downloads: GPT-2 and the messages are on your Mac since Lesson 19):")
    print("  python demo21.py")
else:
    print("Fix the first ❌, then run the checker again.")
