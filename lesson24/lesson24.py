"""
Lesson 24: Qwen3 from scratch, with Qwen's real weights
(Build a Large Language Model From Scratch, bonus material for chapter 5: ch05/11_qwen3)

Qwen3 (2025) works like your GPT-2 from 2019: token embeddings, a stack of transformer blocks,
and an output layer that scores the next token. But almost every part inside a block changed:

  GPT-2 (Lesson 17)                      Qwen3
  LayerNorm                              RMSNorm: rescales, without subtracting the mean   (1)
  FeedForward with GELU                  SwiGLU: one half of the layer gates the other     (2)
  a learned embedding for each position  RoPE: positions turn the queries and keys         (3-5)
  every head has its own keys, values    grouped-query attention: heads share them         (6-7)
  dropout and biases                     gone; and the queries and keys get an RMSNorm too

At the end you copy the weights Qwen published for Qwen3 0.6B into your own code (8), and the
model you wrote answers questions like a chat model.

Run the checker (no download):
    python check24.py
"""
import re
from pathlib import Path

import torch
from torch import nn

QWEN3_CONFIG_06B = {
    "vocab_size": 151_936,          # Qwen's tokenizer has about 152k tokens (GPT-2's: 50,257)
    "context_length": 40_960,       # the longest text it was trained on (GPT-2: 1,024)
    "emb_dim": 1024,
    "n_heads": 16,                  # query heads
    "n_kv_groups": 8,               # key/value heads: each one is shared by 2 query heads
    "head_dim": 128,                # numbers per head: 16 heads x 128 = 2,048, more than emb_dim
    "n_layers": 28,
    "hidden_dim": 3072,             # the inner size of the FeedForward
    "qk_norm": True,                # an RMSNorm on every head's queries and keys
    "rope_base": 1_000_000.0,       # RoPE's theta: bigger means slower turning, for long texts
    "dtype": torch.bfloat16,        # 16-bit numbers: half the memory of float32
}


# ---------------------------------------------------------------------------
# Exercise 1: RMSNorm
# ---------------------------------------------------------------------------
#
#   Lesson 17's LayerNorm: (x - mean) / sqrt(variance + eps) * scale + shift.
#   RMSNorm skips the mean and the shift: it divides each token's numbers by their root mean
#   square, sqrt(mean(x squared)), then multiplies by scale. Less to compute, and models train
#   just as well with it.
#   1. The "variance" here is just the mean of the squares: square the numbers (x.pow(2)) and
#      take the mean over the last dim (the embedding), with keepdim=True so that the result
#      still lines up with x.

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)                          # like Qwen: normalize in 32-bit numbers
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)    # rsqrt(v) is 1 / sqrt(v)
        return (norm_x * self.scale).to(input_dtype)


# ---------------------------------------------------------------------------
# Exercise 2: the SwiGLU FeedForward
# ---------------------------------------------------------------------------
#
#   Lesson 17's FeedForward: Linear, GELU, Linear. SwiGLU has two Linear layers side by side.
#   2. fc1's output goes through SiLU (x * sigmoid(x), a smooth ReLU: nn.functional.silu) and
#      then multiplies fc2's output, number by number. So fc1 is a gate: it decides how much
#      of each of fc2's numbers gets through. fc3 then brings the result back to emb_dim.

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


# ---------------------------------------------------------------------------
# Exercises 3, 4 and 5: RoPE, the rotary position embedding
# ---------------------------------------------------------------------------
#
#   GPT-2 adds a learned vector for each position to the tokens. RoPE instead turns every
#   head's queries and keys by an angle that grows with the position. See a head's 128 numbers
#   as 64 pairs, each a point on a plane: at position p, pair i turns by p x inv_freq[i]. The
#   first pairs turn fast, the last ones very slowly (inv_freq goes from 1 down to about 1e-6).
#   Why turning works: turning a query and a key by the same angle leaves their score alone (a
#   dot product only sees their lengths and the angle between them). So with the query at
#   position p and the key at position q, only (p - q) x f counts: the score sees how far apart
#   the two tokens are, not where they are.
#   3. The angle table, position p and pair i: p x inv_freq[i]. positions has context_length
#      numbers and inv_freq has head_dim // 2. Make positions a column (unsqueeze(1)) and
#      inv_freq a row (unsqueeze(0)): their product is the whole table, by broadcasting.

def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length, dtype=dtype)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=1)      # pair i uses numbers i and i + head_dim // 2
    return torch.cos(angles), torch.sin(angles)      # each (context_length, head_dim)


#   Qwen pairs number i with number i + head_dim // 2: x1 holds the first number of every pair,
#   x2 the second. Turning a point (a, b) by an angle t gives (a cos t - b sin t, b cos t + a sin t).
#   4. rotated: x2 with a minus sign, then x1, side by side (torch.cat along the last dim).
#      Then rotated * sin is (-b sin t, a sin t) for every pair.
#   5. the turned x: x * cos plus rotated * sin.

def apply_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape    # x: (batch, heads, tokens, head_dim)
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)       # (1, 1, tokens, head_dim)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Exercises 6 and 7: grouped-query attention
# ---------------------------------------------------------------------------
#
#   In Lesson 17 every head had its own queries, keys and values. Qwen3 0.6B keeps 16 query
#   heads but has only 8 key/value heads: each one is shared by group_size = 2 query heads.
#   Half the key and value weights, and half the KV cache of Lesson 23.
#   6. W_key makes keys for num_kv_groups heads of head_dim numbers each (W_value too).
#   7. Before the scores, repeat each key head group_size times, so that every query head has
#      one again: repeat_interleave(2, dim=1) turns the heads [k0, k1, ...] into
#      [k0, k0, k1, k1, ...]. Query heads 0 and 1 share k0, heads 2 and 3 share k1, and so on.
#   Also new: q_norm and k_norm, an RMSNorm on every head's queries and keys before RoPE. It
#   keeps the scores from growing too big, which makes training steadier.

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, dtype=None):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups
        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads
        self.head_dim = head_dim
        self.d_out = num_heads * head_dim
        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x, mask, cos, sin):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(x).view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            queries = self.q_norm(queries)
            keys = self.k_norm(keys)

        queries = apply_rope(queries, cos, sin)        # the positions turn the queries and the keys,
        keys = apply_rope(keys, cos, sin)              # not the values

        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    """Lesson 17's block with the new parts. No dropout."""
    def __init__(self, cfg):
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"], num_heads=cfg["n_heads"], head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"], qk_norm=cfg["qk_norm"], dtype=cfg["dtype"])
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask, cos, sin):
        shortcut = x
        x = self.att(self.norm1(x), mask, cos, sin)
        x = x + shortcut

        shortcut = x
        x = self.ff(self.norm2(x))
        return x + shortcut


class Qwen3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        head_dim = cfg["emb_dim"] // cfg["n_heads"] if cfg["head_dim"] is None else cfg["head_dim"]
        cos, sin = compute_rope_params(head_dim, cfg["rope_base"], cfg["context_length"])
        self.register_buffer("cos", cos, persistent=False)     # the angle tables, made once
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg

    def forward(self, in_idx):
        x = self.tok_emb(in_idx)        # no position embedding: RoPE works inside every attention
        num_tokens = x.shape[1]
        mask = torch.triu(torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1)
        for block in self.trf_blocks:
            x = block(x, mask, self.cos, self.sin)
        x = self.final_norm(x)
        return self.out_head(x.to(self.cfg["dtype"]))


# ---------------------------------------------------------------------------
# Exercise 8: Qwen's weights in your model
# ---------------------------------------------------------------------------
#
#   Qwen's file names every weight the Hugging Face way: model.layers.0.self_attn.q_proj.weight
#   is your trf_blocks[0].att.W_query.weight. Most names are easy to match. The FeedForward's
#   three are gate_proj, up_proj and down_proj:
#   8. which one is your fc1? It's the gate: the one whose output goes through SiLU.

def load_weights_into_qwen(model, param_config, params):
    def assign(left, name):
        right = params[name]
        if left.shape != right.shape:
            raise ValueError(f"Shape mismatch in tensor '{name}'. Left: {left.shape}, Right: {right.shape}")
        with torch.no_grad():
            left.copy_(right)

    assign(model.tok_emb.weight, "model.embed_tokens.weight")
    for l in range(param_config["n_layers"]):
        block, att, hf = model.trf_blocks[l], model.trf_blocks[l].att, f"model.layers.{l}."
        assign(att.W_query.weight, hf + "self_attn.q_proj.weight")
        assign(att.W_key.weight, hf + "self_attn.k_proj.weight")
        assign(att.W_value.weight, hf + "self_attn.v_proj.weight")
        assign(att.out_proj.weight, hf + "self_attn.o_proj.weight")
        if att.q_norm is not None:
            assign(att.q_norm.scale, hf + "self_attn.q_norm.weight")
            assign(att.k_norm.scale, hf + "self_attn.k_norm.weight")
        assign(block.norm1.scale, hf + "input_layernorm.weight")
        assign(block.ff.fc1.weight, hf + "mlp.gate_proj.weight")
        assign(block.ff.fc2.weight, hf + "mlp.up_proj.weight")
        assign(block.ff.fc3.weight, hf + "mlp.down_proj.weight")
        assign(block.norm2.scale, hf + "post_attention_layernorm.weight")
    assign(model.final_norm.scale, "model.norm.weight")
    if "lm_head.weight" in params:
        assign(model.out_head.weight, "lm_head.weight")
    else:
        model.out_head.weight = model.tok_emb.weight     # weight tying: reuse the embedding
        print("Model uses weight tying.")


# ---------------------------------------------------------------------------
# Given: the download, Qwen's tokenizer and chat format, and text generation
# ---------------------------------------------------------------------------

REPO_ID = "Qwen/Qwen3-0.6B"      # the "hybrid" model: it can think before it answers, or not


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_qwen3():
    """The weights (about 1.5 GB, downloaded once) and the tokenizer; returns their paths."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO_ID, "model.safetensors"), hf_hub_download(REPO_ID, "tokenizer.json")


def load_qwen3(model=None, device=None):
    """Qwen3 0.6B in your Qwen3Model, with Qwen's weights; returns the model and the tokenizer path."""
    from safetensors.torch import load_file
    weights_path, tokenizer_path = download_qwen3()
    if model is None:
        model = Qwen3Model(QWEN3_CONFIG_06B)
    weights = load_file(weights_path)
    load_weights_into_qwen(model, model.cfg, weights)
    del weights
    model.to(device or pick_device())
    model.eval()
    return model, tokenizer_path


class Qwen3Tokenizer:
    """The book's wrapper around Qwen's tokenizer.json, with Qwen's chat format."""
    _SPECIALS = [
        "<|endoftext|>",
        "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
        "<think>", "</think>"
    ]
    _SPLIT_RE = re.compile(r"(<\|[^>]+?\|>|<think>|</think>)")

    def __init__(self, tokenizer_file_path="tokenizer.json", repo_id=None,
                 apply_chat_template=True, add_generation_prompt=False, add_thinking=False):
        from tokenizers import Tokenizer

        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking

        self._tok = Tokenizer.from_file(str(Path(tokenizer_file_path)))
        self._special_to_id = {}
        for t in self._SPECIALS:
            tid = self._tok.token_to_id(t)
            if tid is not None:
                self._special_to_id[t] = tid

        self.pad_token_id = self._special_to_id["<|endoftext|>"]
        self.eos_token_id = self.pad_token_id
        eos_token = "<|im_end|>" if repo_id and "Base" not in repo_id else "<|endoftext|>"
        if eos_token in self._special_to_id:
            self.eos_token_id = self._special_to_id[eos_token]

    def encode(self, text, chat_wrapped=None):
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template
        stripped = text.strip()
        if stripped in self._special_to_id and "\n" not in stripped:
            return [self._special_to_id[stripped]]
        if chat_wrapped:
            text = self._wrap_chat(text)
        ids = []
        for part in filter(None, self._SPLIT_RE.split(text)):
            if part in self._special_to_id:
                ids.append(self._special_to_id[part])
            else:
                ids.extend(self._tok.encode(part).ids)
        return ids

    def decode(self, ids):
        return self._tok.decode(ids, skip_special_tokens=False)

    def _wrap_chat(self, user_msg):
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        if self.add_generation_prompt:
            s += "<|im_start|>assistant"
            if self.add_thinking:
                s += "\n"                               # the model may think first
            else:
                s += "\n<think>\n\n</think>\n\n"        # an empty thought: answer right away
        return s


def generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None):
    """The book's generator: greedy, the whole text through the model at every step (no cache)."""
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(token_ids)[:, -1]
            next_token = torch.argmax(out, dim=-1, keepdim=True)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
            yield next_token
            token_ids = torch.cat([token_ids, next_token], dim=1)


class Printer:
    """Prints a reply as it comes. A token can end in the middle of a letter (Qwen's tokens are
    bytes), so it waits until the text so far decodes cleanly."""
    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.shown = tokenizer, [], 0

    def add(self, token_id):
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids)
        if not text.endswith("\ufffd"):
            print(text[self.shown:], end="", flush=True)
            self.shown = len(text)

    def finish(self):
        text = self.tokenizer.decode(self.ids)
        print(text[self.shown:], end="", flush=True)
