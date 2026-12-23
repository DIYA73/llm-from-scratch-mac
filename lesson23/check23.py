"""Checker for Lesson 23 (no download needed).  Run:  python check23.py"""
import contextlib
import traceback

import torch

import lesson23 as L
import lesson17          # importing lesson23 put lessons 17 and 18 on the path

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson23.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson23.py"
                  f" (answers23.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson23.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


# A tiny GPT with GPT-2's shape: 2 blocks, 4 heads of 4 numbers each
TINY = {"vocab_size": 50, "context_length": 32, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def tiny_attention():
    torch.manual_seed(0)
    return L.MultiHeadAttention(d_in=16, d_out=16, context_length=32, dropout=0.0, num_heads=4, qkv_bias=True)


def tiny_gpt():
    torch.manual_seed(0)
    model = L.GPTModel(TINY)
    model.eval()
    return model


@contextlib.contextmanager
def hints():
    """Turns the two shape errors a cache mistake usually causes into a hint."""
    try:
        yield
    except RuntimeError as error:
        text = str(error)
        if "except in dimension" in text:
            hint = "add the new keys after the cached ones along dim 1, the tokens: (batch, tokens, heads, head_dim)"
        elif "broadcast shape" in text or "must match the size" in text:
            hint = "the mask needs a row for each new token (num_tokens_Q) and a column for each key (num_tokens_K)"
        else:
            raise
        raise AssertionError(hint) from None


def first_wrong(step, full):
    """The first position where the cached outputs differ from the outputs without a cache."""
    for pos in range(full.shape[1]):
        if not torch.allclose(step[:, pos], full[:, pos], atol=1e-5):
            return pos
    return None


# --- 1. the cache grows -----------------------------------------------------

def test_cache_grows():
    att = tiny_attention()
    x = torch.randn(1, 5, 16)
    with torch.no_grad(), hints():
        att(x[:, :3], use_cache=True)
        shape = tuple(att.cache_k.shape) if att.cache_k is not None else None
        assert shape == (1, 3, 4, 4), (
            f"after 3 tokens the cache should hold them: shape (1, 3, 4, 4), got {shape}")
        att(x[:, 3:4], use_cache=True)
        shape = tuple(att.cache_k.shape)
        assert shape == (1, 4, 4, 4), (
            f"after 3 + 1 tokens the cache should hold 4: shape (1, 4, 4, 4) = (batch, tokens, heads, head_dim), "
            f"got {shape}. Add the new keys along dim 1, the tokens")
        want_k = att.W_key(x[:, :4]).view(1, 4, 4, 4)
        want_v = att.W_value(x[:, :4]).view(1, 4, 4, 4)
    assert torch.allclose(att.cache_k, want_k, atol=1e-6), (
        "cache_k should hold the keys of all 4 tokens, the old ones first, then the new one")
    assert torch.allclose(att.cache_v, want_v, atol=1e-6), "cache_v should hold the values of all 4 tokens"
    return "3 tokens, then 1 more: the cache holds the keys and values of all 4, in order"


# --- 2. the mask for the new tokens -----------------------------------------

def test_mask():
    att = tiny_attention()
    x = torch.randn(1, 6, 16)
    with torch.no_grad(), hints():
        full = att(x)                                     # all 6 tokens at once, no cache
        att.reset_cache()
        step = torch.cat([att(x[:, :3], use_cache=True), att(x[:, 3:4], use_cache=True),
                          att(x[:, 4:6], use_cache=True)], dim=1)
    wrong = first_wrong(step, full)
    assert wrong is None, (
        f"through the cache, token {wrong} gets a different output than without it. The new tokens sit at "
        "positions ptr_current_pos onward: take rows start:start + num_tokens_Q of the mask, and "
        "num_tokens_K columns")
    assert att.ptr_current_pos == 6, f"after 3 + 1 + 2 tokens ptr_current_pos should be 6, got {att.ptr_current_pos}"
    return "3, then 1, then 2 tokens through the cache: the same outputs as all 6 at once"


# --- 3. positions -----------------------------------------------------------

def test_positions():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad(), hints():
        full = tiny_gpt()(ids)
        model = tiny_gpt()
        step = torch.cat([model(ids[:, :4], use_cache=True), model(ids[:, 4:5], use_cache=True),
                          model(ids[:, 5:6], use_cache=True)], dim=1)
    wrong = first_wrong(step, full)
    assert model.current_pos == 6, f"after 4 + 1 + 1 tokens current_pos should be 6, got {model.current_pos}"
    assert wrong is None, (
        f"the whole model gives token {wrong} different scores through the cache. Each new token needs its "
        "own position: current_pos, current_pos + 1, ... up to current_pos + seq_len")
    return "the whole model: 4, then 1, then 1 token give the same scores as all 6 at once"


# --- 4. reset ---------------------------------------------------------------

def test_reset():
    model = tiny_gpt()
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    with torch.no_grad():
        first = model(ids, use_cache=True)
        model.reset_kv_cache()
        assert model.current_pos == 0, f"after a reset current_pos should be 0, got {model.current_pos}"
        full = [b.att.ptr_current_pos for b in model.trf_blocks if b.att.cache_k is not None or b.att.ptr_current_pos]
        assert not full, "after a reset every block's cache should be empty: call block.att.reset_cache()"
        again = model(ids, use_cache=True)
    assert torch.equal(first, again), "after a reset, the same prompt should give the same scores as the first time"
    return "every block's cache emptied, and the same prompt gives the same scores again"


# --- 5. generation ----------------------------------------------------------

def test_generate():
    torch.manual_seed(0)
    plain = lesson17.GPTModel(TINY)
    plain.eval()
    model = L.GPTModel(TINY)
    model.load_state_dict(plain.state_dict())
    for prompt in ([[1, 2, 3]], [[7]], [[5, 9, 2, 4, 8]]):
        idx = torch.tensor(prompt)
        want = lesson17.generate_text_simple(plain, idx, 10, TINY["context_length"])
        try:
            got = L.generate_cached(model, idx, 10)
        except IndexError:
            raise AssertionError("with the cache, give the model only the token it just picked (next_idx): "
                                 "the cache already holds everything before it") from None
        assert got.tolist() == want.tolist(), (
            f"from {prompt[0]}, Lesson 17's generate_text_simple writes {want[0].tolist()}, "
            f"generate_cached writes {got[0].tolist()}")
    seen = []
    hook = model.tok_emb.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].shape[1]))
    L.generate_cached(model, torch.tensor([[1, 2, 3]]), 10)
    hook.remove()
    assert seen == [3] + [1] * 9, (
        f"the model should see the prompt once (3 tokens), then only each new token: [3, 1, 1, ...]. "
        f"Yours saw {seen}")
    return "the same tokens as Lesson 17's generate_text_simple, with 3 + 9 tokens through the model instead of 75"


print("Lesson 23 checker\n")
check("1. the cache grows", test_cache_grows)
check("2. the mask for the new tokens", test_mask)
check("3. positions continue", test_positions)
check("4. reset", test_reset)
check("5. generation with the cache", test_generate)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nWhy it's faster: tokens pushed through the model for a 4-token prompt")
    print(f"  {'new tokens':>10}   {'without cache':>13}   {'with cache':>10}")
    for n in (100, 200, 400, 800):
        without = sum(4 + k for k in range(n))       # every step: the prompt and everything written so far
        cached = 4 + n - 1                            # the prompt once, then one token per step
        print(f"  {n:>10}   {without:>13,}   {cached:>10,}   ({without / cached:.0f}x fewer)")
    print("  Each cached step still compares its new query with every stored key, so the real speed-up")
    print("  is smaller than this. demo23.py measures it.")
    print("\nNext (nothing to download):  python demo23.py")
else:
    print("Fix the first ❌, then run the checker again.")
