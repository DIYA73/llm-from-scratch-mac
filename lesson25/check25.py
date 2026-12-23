"""Checker for Lesson 25 (no download needed).  Run:  python check25.py"""
import contextlib
import traceback

import torch

import lesson25 as L
import lesson24          # importing lesson25 put lesson24 on the path

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson25.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson25.py"
                  f" (answers25.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson25.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


@contextlib.contextmanager
def hints(*pairs):
    """Turns a shape error into a hint: pairs of (words in PyTorch's message, hint)."""
    try:
        yield
    except RuntimeError as error:
        text = str(error)
        for words, hint in pairs:
            if words in text:
                raise AssertionError(hint) from None
        raise


SHAPES = ("must match the size", "broadcast", "is invalid for input of size")

# A tiny Qwen3: 2 blocks, 6 query heads sharing 2 key/value heads
TINY = {"vocab_size": 64, "context_length": 64, "emb_dim": 24, "n_heads": 6, "n_kv_groups": 2, "head_dim": 8,
        "n_layers": 2, "hidden_dim": 40, "qk_norm": True, "rope_base": 10_000.0, "dtype": torch.float32}


def tiny_model():
    torch.manual_seed(0)
    model = L.Qwen3Model(TINY)
    with torch.no_grad():                          # norms away from 1, so that every part matters
        for p in model.parameters():
            if p.dim() == 1:
                p.copy_(1 + 0.3 * torch.randn_like(p))
    return model.eval()


def first_wrong(step, full):
    """The first token whose outputs through the cache differ from the outputs without it."""
    for pos in range(full.shape[1]):
        if not torch.allclose(step[:, pos], full[:, pos], atol=1e-5):
            return pos
    return None


def causal(pos_start, pos_end):
    return torch.arange(pos_end)[None, :] > torch.arange(pos_start, pos_end)[:, None]


# --- 1. RoPE from an offset -------------------------------------------------

def test_offset():
    cos, sin = L.compute_rope_params(8, 10_000, 16)
    torch.manual_seed(0)
    x = torch.randn(1, 2, 10, 8)
    with hints(*[(w, "take seq_len rows, starting at the offset: offset:offset + seq_len") for w in SHAPES]):
        full = L.apply_rope(x, cos, sin)
        part = L.apply_rope(x[:, :, 6:9], cos, sin, offset=6)
    assert torch.allclose(full, lesson24.apply_rope(x, cos, sin), atol=1e-6), (
        "with offset 0, it should do what Lesson 24's apply_rope did: rows 0 to seq_len - 1")
    assert torch.allclose(part, full[:, :, 6:9], atol=1e-6), (
        "3 tokens at offset 6 should turn like positions 6, 7, 8 of the whole text: "
        "rows offset to offset + seq_len - 1 of cos and sin")
    return "3 tokens with offset 6 turn exactly like positions 6, 7, 8 of the whole text"


# --- 2. the cache grows -----------------------------------------------------

@contextlib.contextmanager
def checker_rope():
    """Test 2 uses Lesson 24's RoPE with the offset done here, so it doesn't depend on exercises 1-2."""
    saved = L.apply_rope

    def rope(x, cos, sin, offset=0):
        seq_len = x.shape[2]
        return lesson24.apply_rope(x, cos[offset:offset + seq_len], sin[offset:offset + seq_len])
    L.apply_rope = rope
    try:
        yield
    finally:
        L.apply_rope = saved


def test_cache_grows():
    torch.manual_seed(0)
    att = L.GroupedQueryAttention(d_in=16, num_heads=6, num_kv_groups=2, head_dim=4, qk_norm=True,
                                  dtype=torch.float32)
    cos, sin = L.compute_rope_params(4, 10_000, 16)
    x = torch.randn(1, 6, 16)
    joining = ("add the new keys after the cached ones, along the tokens: dim 2 of "
               "(batch, key/value heads, tokens, head_dim)")
    with torch.no_grad(), checker_rope(), hints(("except in dimension", joining)):
        full, _ = att(x, causal(0, 6), cos, sin)
        out1, cache = att(x[:, :3], causal(0, 3), cos, sin, start_pos=0)
        out2, cache = att(x[:, 3:4], causal(3, 4), cos, sin, start_pos=3, cache=cache)
        shape = tuple(cache[0].shape)
        out3, cache = att(x[:, 4:6], causal(4, 6), cos, sin, start_pos=4, cache=cache)
    assert shape == (1, 2, 4, 4), (
        f"after 3 + 1 tokens, the cached keys should be (batch, key/value heads, tokens, head_dim) = "
        f"(1, 2, 4, 4). Yours: {shape}. {joining}")
    wrong = first_wrong(torch.cat([out1, out2, out3], dim=1), full)
    assert wrong is None, f"through the cache, token {wrong} gets a different output than without it. {joining}"
    return "3, then 1, then 2 tokens: the same outputs as all 6 at once, with 2 key/value heads cached, not 6"


# --- 3. positions -----------------------------------------------------------

def test_positions():
    assert all(results), "the model needs exercises 1 to 3: first fix the ❌ above"
    ids = torch.tensor([[5, 9, 2, 7, 1, 3]])
    model = tiny_model()
    mask_hint = ("the mask needs a row for each new token, at positions pos_start to pos_end - 1, and a column "
                 "for every key: rows = torch.arange(pos_start, pos_end)")
    with torch.no_grad():
        cache = L.KVCache(TINY["n_layers"])
        model.reset_kv_cache()
        parts, expected = [], 0
        for chunk in (ids[:, :4], ids[:, 4:5], ids[:, 5:6]):
            assert model.current_pos == expected, (
                f"current_pos counts the tokens in the cache: after {expected} tokens it should be {expected}, "
                f"but it is {model.current_pos}. After the new tokens it moves on to pos_end")
            with hints(*[(w, mask_hint) for w in SHAPES]):
                parts.append(model(chunk, cache=cache))
            expected += chunk.shape[1]
        with hints(*[(w, mask_hint) for w in SHAPES]):
            full = model(ids)
    assert model.current_pos == 6, (
        f"current_pos counts the tokens in the cache: after 4 + 1 + 1 tokens it should be 6, but it is "
        f"{model.current_pos}. After the new tokens it moves on to pos_end")
    wrong = first_wrong(torch.cat(parts, dim=1), full)
    assert wrong is None, (
        f"through the cache, token {wrong} gets different scores. Every block needs start_pos=pos_start, "
        "so that RoPE turns the new tokens by their true positions")
    return "the whole model: 4, then 1, then 1 token give the same scores as all 6 at once"


# --- 4. generation ----------------------------------------------------------

def test_generate():
    assert all(results), "first fix the ❌ above"
    model = tiny_model()
    seen = []
    hook = model.tok_emb.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].shape[1]))
    try:
        list(L.generate_cached_stream(model, torch.tensor([[1, 2, 3]]), 10))
    except (IndexError, RuntimeError, ValueError):
        seen.append("error")
    hook.remove()
    assert seen == [3] + [1] * 9, (
        f"the model should see the prompt once (3 tokens), then each new token alone: [3, 1, 1, ...]. Yours saw "
        f"{seen}. With the cache, give the model only the token it just picked: next_token")
    for prompt in ([[1, 2, 3]], [[7]], [[5, 9, 2, 4, 8]]):
        idx = torch.tensor(prompt)
        want = [t.item() for t in lesson24.generate_text_basic_stream(model, idx, 10)]
        got = [t.item() for t in L.generate_cached_stream(model, idx, 10)]
        assert got == want, (f"from {prompt[0]}, Lesson 24's generator writes {want}; yours writes {got}. Each "
                             "new token goes through the model with the cache, so that it sees everything before it")
    return "the same tokens as Lesson 24's generator, with 3 + 9 tokens through the model instead of 75"


# --- 5. a conversation goes on ----------------------------------------------

def test_conversation():
    assert all(results), "first fix the ❌ above"
    model = tiny_model()
    cache = L.KVCache(TINY["n_layers"])
    model.reset_kv_cache()
    question1, question2 = [4, 8, 15, 16], [23, 42, 7]
    answer1 = [t.item() for t in L.generate_cached_stream(model, torch.tensor([question1]), 5, cache=cache)]
    history = question1 + answer1
    feed = history[model.current_pos:] + question2    # the answer's last token never went through the model
    answer2 = [t.item() for t in L.generate_cached_stream(model, torch.tensor([feed]), 5, cache=cache)]
    fresh = [t.item() for t in lesson24.generate_text_basic_stream(model, torch.tensor([history + question2]), 5)]
    assert answer2 == fresh, (
        f"going on from the cache, the second answer is {answer2}; starting over on the whole conversation it "
        f"is {fresh}")
    return (f"the second question fed {len(feed)} tokens instead of all {len(history) + len(question2)}, and got "
            "the same answer as a fresh start on the whole conversation")


print("Lesson 25 checker\n")
check("1. RoPE from an offset", test_offset)
check("2. the cache grows", test_cache_grows)
check("3. positions continue", test_positions)
check("4. generation with the cache", test_generate)
check("5. a conversation goes on from the cache", test_conversation)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nWhy a chat needs the cache: tokens through the model, with 30-token questions and 150-token answers")
    print(f"  {'turn':>4}   {'without cache':>13}   {'with cache':>10}")
    for turn in range(1, 6):
        so_far = (turn - 1) * 180 + 30                # the conversation so far, with the new question
        without = sum(so_far + j for j in range(150))  # every step re-reads everything so far
        print(f"  {turn:>4}   {without:>13,}   {180:>10,}")
    print("  Without a cache, every answer re-reads the whole conversation, which grows with every turn.")
    print("  With it, a turn costs its own tokens: the question once, then one token per step.")
    print("\nNext (no download: Qwen3 is on your Mac since Lesson 24):  python demo25.py")
else:
    print("Fix the first ❌, then run the checker again.")
