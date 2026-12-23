"""Checker for Lesson 18 (no download needed).  Run:  python check18.py"""
import traceback

import torch
from torch import nn

import lesson18 as L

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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson18.py"
                  f" (answers18.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: NameError: {error}  (lesson18.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


SMALL = {"vocab_size": 60, "context_length": 16, "emb_dim": 24, "n_heads": 3,
         "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}

# The book's example: scores for the word after "every effort moves you"
WORDS = ["closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you"]
BOOK_LOGITS = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])


def export_like_openai(model):
    """Write a model's weights the way OpenAI's GPT-2 file stores them."""
    params = {"wte.weight": model.tok_emb.weight, "wpe.weight": model.pos_emb.weight,
              "ln_f.weight": model.final_norm.scale, "ln_f.bias": model.final_norm.shift}
    for b, block in enumerate(model.trf_blocks):
        p = f"h.{b}."
        att = block.att
        params[p + "attn.c_attn.weight"] = torch.cat(
            [att.W_query.weight.T, att.W_key.weight.T, att.W_value.weight.T], dim=-1)
        params[p + "attn.c_attn.bias"] = torch.cat([att.W_query.bias, att.W_key.bias, att.W_value.bias])
        params[p + "attn.c_proj.weight"] = att.out_proj.weight.T
        params[p + "attn.c_proj.bias"] = att.out_proj.bias
        params[p + "mlp.c_fc.weight"] = block.ff.layers[0].weight.T
        params[p + "mlp.c_fc.bias"] = block.ff.layers[0].bias
        params[p + "mlp.c_proj.weight"] = block.ff.layers[2].weight.T
        params[p + "mlp.c_proj.bias"] = block.ff.layers[2].bias
        params[p + "ln_1.weight"], params[p + "ln_1.bias"] = block.norm1.scale, block.norm1.shift
        params[p + "ln_2.weight"], params[p + "ln_2.bias"] = block.norm2.scale, block.norm2.shift
    return {k: v.detach().clone() for k, v in params.items()}


# --- 1. assign --------------------------------------------------------------

def test_assign():
    left = nn.Parameter(torch.zeros(2, 3))
    right = torch.arange(6.0).view(2, 3)
    out = L.assign(left, right)
    assert isinstance(out, nn.Parameter), "assign should return an nn.Parameter"
    assert torch.equal(out.data, right), "the new parameter should hold the numbers from `right`"
    right[0, 0] = 99.0
    assert out.data[0, 0] == 0.0, "use right.clone() so the parameter gets its own copy"
    try:
        L.assign(left, torch.zeros(3, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("a (3, 2) tensor into a (2, 3) parameter should raise ValueError")
    return "shapes are checked before anything is copied"


# --- 2. loading -------------------------------------------------------------

def test_load():
    torch.manual_seed(1)
    source = L.GPTModel(SMALL).eval()
    with torch.no_grad():
        source.out_head.weight.copy_(source.tok_emb.weight)       # GPT-2 ties these two
    params = export_like_openai(source)
    torch.manual_seed(2)
    target = L.GPTModel(SMALL).eval()
    L.load_weights_into_gpt(target, params)
    idx = torch.tensor([[5, 17, 42, 8, 3], [9, 9, 1, 0, 33]])
    with torch.no_grad():
        same = torch.allclose(target(idx), source(idx), atol=1e-5)
    assert torch.equal(target.out_head.weight.data, params["wte.weight"]), (
        "out_head should get wte.weight: GPT-2 reuses the token embedding")
    assert same, "after loading, your model should give exactly the scores of the model the weights came from"
    return f"{len(params)} weight tensors, every score matches"


# --- 3. temperature ---------------------------------------------------------

def test_temperature():
    probs = {t: L.softmax_with_temperature(BOOK_LOGITS, t) for t in (1.0, 0.1, 5.0)}
    for t, p in probs.items():
        assert abs(p.sum().item() - 1.0) < 1e-5, f"at temperature {t} the chances should add up to 1"
    assert torch.allclose(probs[1.0], torch.softmax(BOOK_LOGITS, dim=-1), atol=1e-6), (
        "temperature 1 should be a plain softmax: divide the scores by the temperature")
    assert probs[0.1][3] > 0.99, "temperature 0.1 should make 'forward' almost certain"
    assert probs[5.0].max() < 0.3, "temperature 5 should spread the chances out"
    return (f"'forward': {probs[0.1][3]:.0%} at 0.1, {probs[1.0][3]:.0%} at 1, "
            f"{probs[5.0][3]:.0%} at 5")


# --- 4. top-k ---------------------------------------------------------------

def test_top_k():
    out = L.top_k_filter(BOOK_LOGITS, 3)
    inf = float("-inf")
    book = torch.tensor([4.51, inf, inf, 6.75, inf, inf, inf, 6.28, inf])
    assert torch.equal(out, book), (
        f"with k=3 only 'forward' 6.75, 'toward' 6.28 and 'closer' 4.51 should stay, got {out.tolist()}")
    rows = torch.tensor([[1.0, 5.0, 3.0, 2.0], [9.0, 0.0, 8.0, 7.0]])
    out = L.top_k_filter(rows, 2)
    assert torch.equal(torch.isfinite(out), torch.tensor([[False, True, True, False],
                                                          [True, False, True, False]])), (
        "with a batch, every row keeps its own k best scores")
    return "the same 3 scores survive as in the book"


# --- 5. generation ----------------------------------------------------------

class SameScores(nn.Module):
    """Gives the same next-token scores whatever the input."""
    def __init__(self, scores):
        super().__init__()
        self.scores = scores

    def forward(self, idx):
        return self.scores.expand(idx.shape[0], idx.shape[1], -1)


def test_generate():
    model = SameScores(BOOK_LOGITS)
    start = torch.tensor([[8]])
    greedy = L.generate(model, start, max_new_tokens=3, context_size=4)
    assert greedy.tolist() == [[8, 3, 3, 3]], (
        f"temperature 0 should always pick the top token ('forward' = 3), got {greedy.tolist()}")
    one = L.generate(model, start, max_new_tokens=5, context_size=4, temperature=1.5, top_k=1)
    assert one.tolist() == [[8, 3, 3, 3, 3, 3]], "top_k=1 leaves only the top token, even when sampling"
    torch.manual_seed(0)
    many = L.generate(model, start, max_new_tokens=300, context_size=4, temperature=1.0, top_k=2)
    assert tuple(many.shape) == (1, 301), f"300 new tokens after the prompt should give (1, 301), got {tuple(many.shape)}"
    picked = set(many[0, 1:].tolist())
    assert picked == {3, 7}, (
        f"with top_k=2 only 'forward' (3) and 'toward' (7) can be picked, got {sorted(picked)}")
    return "greedy, top-1 and top-2 sampling all behave"


print("Lesson 18 checker\n")
check("1. assign", test_assign)
check("2. loading GPT-2's weights", test_load)
check("3. temperature", test_temperature)
check("4. top-k", test_top_k)
check("5. generate with sampling", test_generate)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nThe book's experiment: draw the word after 'every effort moves you' 1,000 times")
    for t in (0.1, 1.0, 5.0):
        torch.manual_seed(123)
        probs = L.softmax_with_temperature(BOOK_LOGITS, t)
        picks = [torch.multinomial(probs, num_samples=1).item() for _ in range(1000)]
        counts = torch.bincount(torch.tensor(picks), minlength=len(WORDS)).tolist()
        shown = ", ".join(f"{c} {w}" for c, w in sorted(zip(counts, WORDS), reverse=True) if c)
        print(f"  temperature {t:>3}: {shown}")
    print("  At temperature 1 the book gets 582 forward, 343 toward, 73 closer, 2 inches.")
    print("\nNext (downloads GPT-2 small, 548 MB, once):  python demo18.py")
else:
    print("Fix the first ❌, then run the checker again.")
