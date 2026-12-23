"""
Lesson 25: a KV cache for Qwen3, and a chat that remembers
(Build a Large Language Model From Scratch, bonus material for chapter 5:
ch05/11_qwen3/standalone-qwen3-plus-kvcache)

Lesson 23 gave GPT-2 a KV cache, and Lesson 24 built Qwen3. Now Qwen3 gets a cache. The idea is
the same: keep every token's key and value, and from then on feed the model only the new tokens.
Two things are new with Qwen3:

  RoPE needs each new token's true position. Without a cache the tokens are always at 0, 1, 2 ...
  With a cache, the next token may be at position 200, so it must turn by position 200's angles.
  The keys go into the cache already turned: they never need RoPE again.         (exercises 1-2)

  The cache keeps the 8 key/value heads, before repeat_interleave copies them for the 16 query
  heads. That's half the memory, which is the point of grouped-query attention.   (exercise 3)

Then the model keeps count of the positions (4-6), and generation feeds the prompt once, then one
token at a time (7). And since the cache holds the whole conversation, a chat can go on without
starting over: each new question feeds only its own tokens (chat25.py).

Run the checker (no download):
    python check25.py
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson24"))
from lesson24 import (QWEN3_CONFIG_06B, REPO_ID, FeedForward, Printer, Qwen3Tokenizer, RMSNorm,  # noqa: E402,F401
                      compute_rope_params, download_qwen3, load_weights_into_qwen, pick_device)


# ---------------------------------------------------------------------------
# Exercises 1 and 2: RoPE from an offset
# ---------------------------------------------------------------------------
#
#   Lesson 24's apply_rope took rows 0 ... seq_len - 1 of the angle tables: the positions of a
#   text that starts at 0. Through the cache, the new tokens start at position offset (the number
#   of tokens already in the cache), so they take rows offset ... offset + seq_len - 1.
#   1-2. Slice cos and sin from offset, seq_len rows long.

def apply_rope(x, cos, sin, offset=0):
    batch_size, num_heads, seq_len, head_dim = x.shape    # x: (batch, heads, tokens, head_dim)
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)          # (1, 1, tokens, head_dim)
    sin = sin[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Exercise 3: the new keys and values join the cache
# ---------------------------------------------------------------------------
#
#   cache holds this block's (keys, values) from earlier calls, each of shape
#   (batch, key/value heads, tokens, head_dim). In Lesson 23 the tokens were dim 1; here the
#   heads come first, so the tokens are dim 2.
#   3. Add the new keys after the cached ones, along the tokens. (The values do the same.)
#   The block returns the cache before repeat_interleave: the 8 key/value heads, not 16 copies.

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

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys_new = self.W_key(x).view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values_new = self.W_value(x).view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            queries = self.q_norm(queries)
            keys_new = self.k_norm(keys_new)

        queries = apply_rope(queries, cos, sin, offset=start_pos)     # turned by their true positions,
        keys_new = apply_rope(keys_new, cos, sin, offset=start_pos)   # before the keys are stored

        if cache is not None:
            prev_k, prev_v = cache
            keys = torch.cat([prev_k, keys_new], dim=2)
            values = torch.cat([prev_v, values_new], dim=2)
        else:
            keys, values = keys_new, values_new
        next_cache = (keys, values)                    # stored as they are: num_kv_groups heads

        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context), next_cache


class TransformerBlock(nn.Module):
    """Lesson 24's block, passing start_pos and its cache on to the attention."""
    def __init__(self, cfg):
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"], num_heads=cfg["n_heads"], head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"], qk_norm=cfg["qk_norm"], dtype=cfg["dtype"])
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        shortcut = x
        x, next_cache = self.att(self.norm1(x), mask, cos, sin, start_pos=start_pos, cache=cache)
        x = x + shortcut

        shortcut = x
        x = self.ff(self.norm2(x))
        return x + shortcut, next_cache


class KVCache:
    """One (keys, values) pair per block, each (batch, key/value heads, tokens, head_dim)."""
    def __init__(self, n_layers):
        self.cache = [None] * n_layers

    def get(self, layer_idx):
        return self.cache[layer_idx]

    def update(self, layer_idx, value):
        self.cache[layer_idx] = value

    def tokens(self):
        return 0 if self.cache[0] is None else self.cache[0][0].shape[2]

    def nbytes(self):
        return sum(t.numel() * t.element_size() for pair in self.cache if pair is not None for t in pair)

    def trim(self):
        """After an interruption, some blocks may hold one token more: cut them all to the shortest."""
        n = 0 if None in self.cache else min(k.shape[2] for k, v in self.cache)
        if n == 0:
            self.cache = [None] * len(self.cache)
        else:
            self.cache = [(k[:, :, :n], v[:, :, :n]) for k, v in self.cache]
        return n


# ---------------------------------------------------------------------------
# Exercises 4, 5 and 6: the model keeps count of the positions
# ---------------------------------------------------------------------------
#
#   current_pos counts the tokens in the cache. The new tokens are at positions
#   pos_start ... pos_end - 1, with pos_start = current_pos (0 without a cache).
#   4. Afterwards the cache holds them too: current_pos moves on to pos_end.
#   5. The mask: a row for each new token (positions pos_start ... pos_end - 1) and a column for
#      every key (positions 0 ... pos_end - 1). True, hidden, where the key comes after the query.
#      Lesson 23 cut these rows out of a big triangle; this builds just them, which matters when
#      a long conversation fills the cache.
#   6. Every block needs to know where the new tokens start, for RoPE.

class Qwen3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        head_dim = cfg["emb_dim"] // cfg["n_heads"] if cfg["head_dim"] is None else cfg["head_dim"]
        cos, sin = compute_rope_params(head_dim, cfg["rope_base"], cfg["context_length"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg
        self.current_pos = 0                                # how many tokens the cache holds

    def forward(self, in_idx, cache=None):
        x = self.tok_emb(in_idx)
        num_tokens = x.shape[1]
        pos_start = self.current_pos if cache is not None else 0
        pos_end = pos_start + num_tokens
        if pos_end > self.cfg["context_length"]:
            raise ValueError(f"{pos_end} tokens don't fit in the context length of {self.cfg['context_length']}")
        if cache is not None:
            self.current_pos = pos_end

        rows = torch.arange(pos_start, pos_end, device=x.device)[:, None]      # the new tokens' positions
        cols = torch.arange(pos_end, device=x.device)[None, :]            # every key's position
        mask = cols > rows

        for i, block in enumerate(self.trf_blocks):
            layer_cache = cache.get(i) if cache is not None else None
            x, layer_cache = block(x, mask, self.cos, self.sin, start_pos=pos_start, cache=layer_cache)
            if cache is not None:
                cache.update(i, layer_cache)
        x = self.final_norm(x)
        return self.out_head(x.to(self.cfg["dtype"]))

    def reset_kv_cache(self):
        self.current_pos = 0


# ---------------------------------------------------------------------------
# Exercise 7: generation with the cache
# ---------------------------------------------------------------------------
#
#   Lesson 24's generator pushed the whole text through the model at every step. This one
#   feeds the prompt once (it fills the cache), then only the token it just picked.
#   Given a cache, it carries on from it instead of starting fresh: that's how a chat continues.

def generate_cached_stream(model, token_ids, max_new_tokens, eos_token_id=None, cache=None):
    model.eval()
    with torch.no_grad():
        if cache is None:                               # a new text: an empty cache
            cache = KVCache(model.cfg["n_layers"])
            model.reset_kv_cache()
        logits = model(token_ids, cache=cache)          # the prompt (or the new message), once
        for step in range(max_new_tokens):
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
            yield next_token
            if step + 1 < max_new_tokens:               # the last token needs no forward pass
                logits = model(next_token, cache=cache)


# ---------------------------------------------------------------------------
# Given: loading the weights, and a conversation kept in the cache
# ---------------------------------------------------------------------------

def load_qwen3_cached(device=None):
    """Qwen3 0.6B (on your Mac since Lesson 24) in this lesson's model; returns it and the tokenizer path."""
    from safetensors.torch import load_file
    weights_path, tokenizer_path = download_qwen3()
    model = Qwen3Model(QWEN3_CONFIG_06B)
    weights = load_file(weights_path)
    load_weights_into_qwen(model, model.cfg, weights)      # your Lesson 24 function: the same names
    del weights
    model.to(device or pick_device())
    model.eval()
    return model, tokenizer_path


class Chat:
    """A conversation in the KV cache. Each question feeds only the tokens the cache doesn't
    hold yet, so a follow-up costs as much as its own words, however long the chat has been.
    (Qwen's official chat format drops the old <think> parts from the history; keeping them is
    simpler with a cache, and works fine.)"""
    def __init__(self, model, tokenizer_path):
        self.model = model
        self.tokenizers = {think: Qwen3Tokenizer(tokenizer_path, repo_id=REPO_ID, apply_chat_template=True,
                                                 add_generation_prompt=True, add_thinking=think)
                           for think in (False, True)}
        self.eos = self.tokenizers[False].eos_token_id
        self.new()

    def new(self):
        """Forget the conversation: an empty cache."""
        self.cache = KVCache(self.model.cfg["n_layers"])
        self.model.reset_kv_cache()
        self.history = []           # every token of the conversation so far

    def ask(self, question, think=False, max_new_tokens=1000):
        """Yields the answer's token ids as they come. The cache keeps them for the next question."""
        tokenizer = self.tokenizers[think]
        text = tokenizer._wrap_chat(question)
        if self.history:
            text = "<|im_end|>\n" + text        # close the last answer: generation stopped before its end
        new = tokenizer.encode(text, chat_wrapped=False)
        if len(self.history) + len(new) + max_new_tokens > self.model.cfg["context_length"]:
            raise ValueError("this conversation is too long for the context length: start a new one")
        feed = self.history[self.model.current_pos:] + new      # usually just the new tokens
        self.history += new
        ids = torch.tensor([feed], device=self.model.cos.device)
        self.fed = len(feed)
        for token in generate_cached_stream(self.model, ids, max_new_tokens, self.eos, cache=self.cache):
            self.history.append(token.item())
            yield self.history[-1]

    def repair(self):
        """After Ctrl+C, a block may hold half a step: cut every block back to the same tokens."""
        self.model.current_pos = self.cache.trim()
