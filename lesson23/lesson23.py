"""
Lesson 23: the KV cache
(Build a Large Language Model From Scratch, bonus material for chapter 4)

To write 200 tokens, generate_text_simple runs the model 200 times, and every time it pushes
the whole text so far through all 12 blocks: the prompt's keys and values get computed 200
times over. But a token's key and value never change once it is written (the causal mask
keeps it from seeing anything after it). So we compute them once, keep them in a cache, and
from then on feed the model only the newest token.

  1. keep the keys and values: the cache grows with every new token  (MultiHeadAttention)
  2. the causal mask for new tokens that come after the cached ones  (MultiHeadAttention)
  3. positions continue where the cache left off                      (GPTModel)
  4. empty every cache before a new text                              (reset_kv_cache)
  5. generation: the whole prompt once, then one token at a time      (generate_cached)

With or without the cache the model writes the same text: only the speed changes. That is
also how you test a cache: an indexing mistake changes the text.

Run the checker:
    python check23.py
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson18"))
from lesson18 import GPT2_SMALL, load_weights_into_gpt  # noqa: E402  (also puts lesson17 on the path)
from lesson17 import GPT_CONFIG_124M, FeedForward, LayerNorm, generate_text_simple  # noqa: E402,F401


# ---------------------------------------------------------------------------
# Exercises 1 and 2: attention that keeps its keys and values
# ---------------------------------------------------------------------------
#
#   Lesson 17's MultiHeadAttention, plus a cache. With use_cache=True:
#   1. the new tokens' keys and values are added to the end of cache_k and cache_v. Their shape
#      is (batch, tokens, heads, head_dim), so "the end" is along dim 1, the tokens. Attention
#      then uses everything in the cache: the earlier tokens and the new ones.
#   2. the new tokens sit at positions ptr_current_pos, ptr_current_pos + 1, ... so they take
#      those rows of the big causal mask, and one column per key. A single new token may look
#      at every key; a chunk of new tokens still may not look ahead within itself.

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))
        self.register_buffer("cache_k", None, persistent=False)     # the keys of every token so far
        self.register_buffer("cache_v", None, persistent=False)     # and their values
        self.ptr_current_pos = 0                                    # how many tokens the cache holds

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        keys_new = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim)
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim)

        if use_cache:
            if self.cache_k is None:
                self.cache_k, self.cache_v = keys_new, values_new
            else:
                self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)     # answer: the new keys after the old ones
                self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
            keys, values = self.cache_k, self.cache_v
        else:
            keys, values = keys_new, values_new

        queries, keys, values = queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
        scores = queries @ keys.transpose(2, 3)

        num_tokens_Q, num_tokens_K = queries.shape[-2], keys.shape[-2]
        if use_cache:
            start = self.ptr_current_pos
            mask_bool = self.mask.bool()[start:start + num_tokens_Q, :num_tokens_K]     # answer: their rows, a column per key
            self.ptr_current_pos += num_tokens_Q
        else:
            mask_bool = self.mask.bool()[:num_tokens_Q, :num_tokens_K]
        scores.masked_fill_(mask_bool, -torch.inf)

        weights = self.dropout(torch.softmax(scores / self.head_dim ** 0.5, dim=-1))
        context = (weights @ values).transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0


class TransformerBlock(nn.Module):
    """Lesson 17's block, passing use_cache on to its attention."""
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"],
            num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, use_cache=use_cache)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


# ---------------------------------------------------------------------------
# Exercises 3 and 4: the model keeps count of the positions
# ---------------------------------------------------------------------------
#
#   3. With the cache, the model only sees the new tokens, but their positions continue the
#      text: after a 4-token prompt the next token is position 4, then 5, ... current_pos
#      counts the tokens so far, and moves on by the number of new tokens.
#   4. Before a new text, every block's cache must be emptied and the count go back to 0.

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.current_pos = 0

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device)
            self.current_pos += seq_len     # answer: move on by the new tokens
        else:
            pos_ids = torch.arange(seq_len, device=in_idx.device)
        x = self.drop_emb(tok_embeds + self.pos_emb(pos_ids))
        for block in self.trf_blocks:
            x = block(x, use_cache=use_cache)
        x = self.final_norm(x)
        return self.out_head(x)

    def reset_kv_cache(self):
        for block in self.trf_blocks:
            block.att.reset_cache()     # answer: empty this block's cache
        self.current_pos = 0     # answer: start counting again


# ---------------------------------------------------------------------------
# Exercise 5: generation with the cache
# ---------------------------------------------------------------------------
#
#   generate_text_simple feeds the model the whole text at every step. Here the first call
#   feeds the whole prompt (that fills the caches); after that, each step feeds only the token
#   it just picked. This simple cache can't slide a window, so prompt + new tokens must fit
#   in the context length.

def generate_cached(model, idx, max_new_tokens):
    model.eval()
    assert idx.shape[1] + max_new_tokens - 1 <= model.pos_emb.num_embeddings, (
        "the prompt and the new tokens don't fit in the context length")
    with torch.no_grad():
        model.reset_kv_cache()
        logits = model(idx, use_cache=True)
        for step in range(max_new_tokens):
            next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)
            if step + 1 < max_new_tokens:          # the last token needs no forward pass
                logits = model(next_idx, use_cache=True)     # answer: only the new token, with the cache
    return idx


# ---------------------------------------------------------------------------
# Given: GPT-2's tokenizer and OpenAI's weights (both on your Mac since Lesson 18)
# ---------------------------------------------------------------------------

def load_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokenizer.model_max_length = 1_000_000
    return tokenizer


def load_openai_gpt2():
    """GPT-2 small with OpenAI's weights, in this lesson's GPTModel."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download("openai-community/gpt2", "model.safetensors")
    params = {name.removeprefix("transformer."): t for name, t in load_file(path).items()}
    model = GPTModel({**GPT2_SMALL, "drop_rate": 0.0})
    load_weights_into_gpt(model, params)
    model.eval()
    return model, load_tokenizer()
