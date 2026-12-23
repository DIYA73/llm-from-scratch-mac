"""Checker for Lesson 24 (no download needed).  Run:  python check24.py"""
import contextlib
import inspect
import traceback

import torch
from torch.nn import functional as F

import lesson24 as L

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson24.py")]
    blanks = [f for f in mine if f.line and "____" in f.line]
    return (blanks or mine or frames)[-1]


def check(name, test):
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except (NameError, AttributeError, KeyError) as error:
        frame = lesson_frame(error)
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson24.py"
                  f" (answers24.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson24.py, line {frame.lineno})")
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


SHAPES = ("must match the size", "broadcast")


# The checker's own RMSNorm and RoPE, to compare yours with
def ref_rmsnorm(x, scale, eps=1e-6):
    x64 = x.double()
    return (x64 / torch.sqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps) * scale.double()).to(x.dtype)


def ref_rope_tables(head_dim, base, context_length):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).double() / head_dim))
    angles = torch.arange(context_length).double()[:, None] * inv_freq[None, :]
    return angles                                   # (context_length, head_dim // 2)


def ref_rope(x, angles, direction=1.0):
    """Turns pair (x[i], x[i + half]) by its angle, using complex numbers."""
    half = x.shape[-1] // 2
    pairs = torch.complex(x[..., :half].double(), x[..., half:].double())
    turn = torch.polar(torch.ones_like(angles), direction * angles)[: x.shape[-2]]
    out = pairs * turn
    return torch.cat([out.real, out.imag], dim=-1).to(x.dtype)


# --- 1. RMSNorm --------------------------------------------------------------

def test_rmsnorm():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16) * 3 + 2               # far from mean 0, so a LayerNorm would differ
    norm = L.RMSNorm(16)
    with torch.no_grad():
        norm.scale.copy_(torch.rand(16) + 0.5)
        with hints(*[(w, "keepdim=True: one variance per token, kept as a column so that it lines up with x")
                     for w in SHAPES]):
            got = norm(x)
    want = ref_rmsnorm(x, norm.scale.detach())
    assert got.shape == x.shape, f"RMSNorm should keep the shape {tuple(x.shape)}, got {tuple(got.shape)}"
    if not torch.allclose(got, want, atol=1e-4):
        spread = [x / torch.sqrt(x.var(dim=-1, keepdim=True, correction=c) + 1e-6) * norm.scale.detach()
                  for c in (0, 1)]
        if any(torch.allclose(got, other, atol=1e-4) for other in spread):
            raise AssertionError("x.var measures the spread around the mean (it subtracts the mean first). RMSNorm "
                                 "takes the plain mean of the squares: x.pow(2).mean(...)")
        raise AssertionError("variance should be the mean of the squares of x over the last dim (the "
                             "embedding), with keepdim=True")
    with torch.no_grad():
        plain = L.RMSNorm(16)(x)
        half = L.RMSNorm(16)(x.to(torch.bfloat16))
    rms = plain.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), "with scale 1, every token should come out with RMS 1"
    assert half.dtype == torch.bfloat16, "a bfloat16 input should come back as bfloat16"
    return "every token comes out with a root mean square of 1, then times scale"


# --- 2. SwiGLU ---------------------------------------------------------------

def test_swiglu():
    torch.manual_seed(0)
    ff = L.FeedForward({"emb_dim": 16, "hidden_dim": 24, "dtype": torch.float32})
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        got = ff(x)
        a, b = ff.fc1(x), ff.fc2(x)
        want = ff.fc3(F.silu(a) * b)
        wrong = [(ff.fc3(F.silu(b) * a), "SiLU goes on fc1's output (the gate), not on fc2's"),
                 (ff.fc3(F.silu(a * b)), "first SiLU on fc1's output, then multiply by fc2's output"),
                 (ff.fc3(a * b), "fc1's output goes through nn.functional.silu before the multiplication"),
                 (ff.fc3(F.gelu(a) * b), "Qwen uses SiLU (nn.functional.silu) here, not GELU"),
                 (ff.fc3(F.silu(a) + b), "multiply the two outputs: the gate scales fc2's numbers")]
    assert got.shape == x.shape, f"the FeedForward should keep the shape {tuple(x.shape)}, got {tuple(got.shape)}"
    if not torch.allclose(got, want, atol=1e-5):
        for other, hint in wrong:
            if torch.allclose(got, other, atol=1e-5):
                raise AssertionError(hint)
        raise AssertionError("x should be fc1's output through SiLU, times fc2's output: "
                             "nn.functional.silu(x_fc1) * x_fc2")
    return "SiLU(fc1) x fc2, then fc3: three weight matrices where GPT-2 has two"


# --- 3. RoPE -----------------------------------------------------------------

def test_rope():
    head_dim, ctx = 8, 12
    with hints(*[(w, "make positions a column and inv_freq a row: positions.unsqueeze(1) * inv_freq.unsqueeze(0)")
                 for w in SHAPES]):
        cos, sin = L.compute_rope_params(head_dim, theta_base=10_000, context_length=ctx)
    assert tuple(cos.shape) == (ctx, head_dim), (
        f"cos should be (context_length, head_dim) = ({ctx}, {head_dim}), got {tuple(cos.shape)}: angles should "
        "have a row for each position and a column for each pair, (context_length, head_dim // 2)")
    angles = ref_rope_tables(head_dim, 10_000, ctx)
    full = torch.cat([angles, angles], dim=1)
    assert torch.allclose(cos.double(), full.cos(), atol=1e-6) and torch.allclose(sin.double(), full.sin(), atol=1e-6), (
        "the angle for position p and pair i should be p x inv_freq[i]: positions.unsqueeze(1) * inv_freq.unsqueeze(0)")

    torch.manual_seed(0)
    x = torch.randn(2, 3, ctx, head_dim)
    with hints(*[(w, "build rotated with torch.cat((-x2, x1), dim=-1): side by side along the last dim")
                 for w in SHAPES + ("Sizes of tensors must match",)]):
        got = L.apply_rope(x, cos, sin)
    assert got.shape == x.shape, f"apply_rope should keep the shape {tuple(x.shape)}, got {tuple(got.shape)}"
    want = ref_rope(x, angles)
    if not torch.allclose(got, want, atol=1e-5):
        if torch.allclose(got, ref_rope(x, angles, direction=-1.0), atol=1e-5):
            raise AssertionError("your RoPE turns the other way: rotated is (-x2, x1), and you add rotated * sin")
        if torch.allclose(got.norm(dim=-1), x.norm(dim=-1), atol=1e-4):
            raise AssertionError("that turns the pairs, but not by their angle: x * cos + rotated * sin, "
                                 "with rotated = (-x2, x1)")
        raise AssertionError("rotated should be torch.cat((-x2, x1), dim=-1), and x_rotated x * cos + rotated * sin")

    # The point of RoPE: the score of a query and a key depends on how far apart they are, not where
    q, k = torch.randn(head_dim), torch.randn(head_dim)
    q_at = L.apply_rope(q.expand(1, 1, ctx, head_dim), cos, sin)[0, 0]
    k_at = L.apply_rope(k.expand(1, 1, ctx, head_dim), cos, sin)[0, 0]
    near, far = q_at[2] @ k_at[5], q_at[8] @ k_at[11]
    assert torch.allclose(near, far, atol=1e-4)
    return (f"query at 2, key at 5: score {near:.4f}; query at 8, key at 11: {far:.4f}. Only the distance counts")


# --- 4. grouped-query attention ---------------------------------------------

@contextlib.contextmanager
def checker_norm_and_rope():
    """Test 4 uses the checker's own RMSNorm and RoPE, so it doesn't depend on exercises 1 to 5."""
    saved = L.apply_rope, L.RMSNorm.forward
    L.apply_rope = lambda x, cos, sin: ref_rope(x, torch.atan2(sin, cos)[:, : x.shape[-1] // 2].double())
    L.RMSNorm.forward = lambda self, x: ref_rmsnorm(x, self.scale, self.eps)
    try:
        yield
    finally:
        L.apply_rope, L.RMSNorm.forward = saved


def ref_gqa(att, x, mask, cos, sin):
    b, n, _ = x.shape
    H, G, D = att.num_heads, att.num_kv_groups, att.head_dim
    q = att.W_query(x).view(b, n, H, D).transpose(1, 2)
    k = att.W_key(x).view(b, n, G, D).transpose(1, 2)
    v = att.W_value(x).view(b, n, G, D).transpose(1, 2)
    q, k = ref_rmsnorm(q, att.q_norm.scale), ref_rmsnorm(k, att.k_norm.scale)
    angles = torch.atan2(sin, cos)[:, : D // 2].double()
    q, k = ref_rope(q, angles), ref_rope(k, angles)
    shared = torch.arange(H) // (H // G)             # query head h uses key/value head h // group_size
    k, v = k[:, shared], v[:, shared]
    scores = (q @ k.transpose(2, 3)).masked_fill(mask, -torch.inf) / D ** 0.5
    context = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, n, H * D)
    return att.out_proj(context)


def test_gqa():
    H, G, D, d_in = 6, 2, 4, 16                      # 6 query heads share 2 key/value heads: groups of 3
    torch.manual_seed(0)
    att = L.GroupedQueryAttention(d_in=d_in, num_heads=H, num_kv_groups=G, head_dim=D, qk_norm=True,
                                  dtype=torch.float32)
    shape = tuple(att.W_key.weight.shape)
    assert shape == (G * D, d_in), (
        f"W_key should make keys for the {G} key/value heads only, {D} numbers each: num_kv_groups * head_dim "
        f"= {G * D} outputs. Yours makes {shape[0]}")
    x = torch.randn(2, 5, d_in)
    angles = ref_rope_tables(D, 10_000, 5)
    full = torch.cat([angles, angles], dim=1)
    cos, sin = full.cos().float(), full.sin().float()
    mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    with torch.no_grad(), checker_norm_and_rope():
        with hints(*[(w, f"repeat each key head group_size times (num_heads // num_kv_groups = {H // G} here), so "
                         f"that there are {H} key heads again, one per query head") for w in SHAPES]):
            got = att(x, mask, cos, sin)
        want = ref_gqa(att, x, mask, cos, sin)
    assert got.shape == x.shape, f"the attention should keep the shape {tuple(x.shape)}, got {tuple(got.shape)}"
    assert torch.allclose(got, want, atol=1e-5), (
        "query heads 0, 1, 2 should share key head 0, and heads 3, 4, 5 key head 1: "
        "keys.repeat_interleave(self.group_size, dim=1)")
    full_kv = 2 * H * D * d_in
    return (f"{H} query heads share {G} key/value heads: {2 * G * D * d_in} key and value weights "
            f"instead of {full_kv}")


# --- 5. the whole model, against Hugging Face's Qwen3 ------------------------

def hf_qwen3(cfg):
    import transformers
    from transformers import Qwen3Config, Qwen3ForCausalLM
    transformers.logging.set_verbosity_error()
    settings = dict(vocab_size=cfg["vocab_size"], hidden_size=cfg["emb_dim"], intermediate_size=cfg["hidden_dim"],
                    num_hidden_layers=cfg["n_layers"], num_attention_heads=cfg["n_heads"],
                    num_key_value_heads=cfg["n_kv_groups"], head_dim=cfg["head_dim"],
                    max_position_embeddings=cfg["context_length"], rms_norm_eps=1e-6,
                    tie_word_embeddings=False, attention_bias=False)
    if "rope_parameters" in inspect.signature(Qwen3Config.__init__).parameters:
        settings["rope_parameters"] = {"rope_type": "default", "rope_theta": cfg["rope_base"]}
    else:
        settings["rope_theta"] = cfg["rope_base"]
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**settings)).float().eval()
    with torch.no_grad():                            # random weights everywhere, norms around 1
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.3 + (1.0 if p.dim() == 1 else 0.0))
    return model, transformers.__version__


def test_vs_hugging_face():
    assert all(results), "the whole model needs every part: first fix the ❌ above"
    cfg = {"vocab_size": 64, "context_length": 32, "emb_dim": 24, "n_heads": 6, "n_kv_groups": 2, "head_dim": 8,
           "n_layers": 2, "hidden_dim": 40, "qk_norm": True, "rope_base": 1_000_000.0, "dtype": torch.float32}
    try:
        hf, version = hf_qwen3(cfg)
    except ImportError:
        raise AssertionError("this test needs Hugging Face's transformers, which Fine-tune Studio's Python has: "
                             "run python check24.py") from None
    params = hf.state_dict()
    torch.manual_seed(1)
    ours = L.Qwen3Model(cfg).eval()
    try:
        L.load_weights_into_qwen(ours, cfg, params)
    except KeyError as error:
        if "____" in str(error):
            raise
        raise AssertionError(f"Qwen's file has no weight called {error}. The FeedForward's three are "
                             "gate_proj, up_proj and down_proj") from None
    except ValueError as error:
        hint = ". fc1 goes from emb_dim to hidden_dim, like gate_proj" if ".mlp." in str(error) else ""
        raise AssertionError(f"{error}{hint}") from None
    fc1 = ours.trf_blocks[0].ff.fc1.weight
    assert not torch.equal(fc1, params["model.layers.0.mlp.up_proj.weight"]), (
        "fc1 got up_proj's weights. fc1 is the gate, the output that goes through SiLU: gate_proj")
    ids = torch.randint(0, cfg["vocab_size"], (2, 12))
    with torch.no_grad():
        got = ours(ids)
        want = hf(ids, use_cache=False).logits
    gap = (got - want).abs().max().item()
    assert gap < 1e-3, (
        f"your model's scores differ from Hugging Face's by up to {gap:.3f}. Tests 1 to 4 check the parts; "
        "if they pass, compare your blocks with the book's code")
    return f"the same scores as Hugging Face's own Qwen3 (transformers {version}), to within {gap:.0e}"


print("Lesson 24 checker\n")
check("1. RMSNorm", test_rmsnorm)
check("2. the SwiGLU FeedForward", test_swiglu)
check("3. RoPE", test_rope)
check("4. grouped-query attention", test_gqa)
check("5. your Qwen3 against Hugging Face's", test_vs_hugging_face)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    with torch.device("meta"):                       # the real size, without making the weights
        big = L.Qwen3Model(L.QWEN3_CONFIG_06B)
    count = lambda module: sum(p.numel() for p in module.parameters())
    block = big.trf_blocks[0]
    kv = count(block.att.W_key) + count(block.att.W_value)
    n = len(big.trf_blocks)
    print(f"\nWhere Qwen3 0.6B's parameters are (counted on your classes, without making the weights)")
    print(f"  {'token embedding':<24}{count(big.tok_emb) / 1e6:6.1f} M")
    print(f"  {f'{n} blocks of {count(block) / 1e6:.1f} M':<24}{n * count(block) / 1e6:6.1f} M   each: attention "
          f"{count(block.att) / 1e6:.1f} M (keys and values {kv / 1e6:.1f} M of it), FeedForward {count(block.ff) / 1e6:.1f} M")
    print(f"  {'output layer':<24}{count(big.out_head) / 1e6:6.1f} M   the same numbers as the embedding (weight tying)")
    print(f"  With 16 key/value heads instead of 8, the blocks would need {n * kv / 1e6:.1f} M more parameters,")
    print("  and a KV cache would need twice the memory.")
    print("\nNext (the first run downloads about 1.5 GB):  python demo24.py")
else:
    print("Fix the first ❌, then run the checker again.")
