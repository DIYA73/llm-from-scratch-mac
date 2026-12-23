"""
Lesson 17: the GPT model
(Build a Large Language Model From Scratch, chapter 4)

GPT-2 is one block repeated 12 times:

    token ids
      -> token embedding + position embedding         (Lesson 15)
      -> dropout
      -> 12 x TransformerBlock
             x = x + attention(LayerNorm(x))           (Lesson 16, plus a shortcut)
             x = x + feed_forward(LayerNorm(x))        (new in this lesson)
      -> one last LayerNorm
      -> out_head: a score for each of the 50,257 tokens

You write the five new pieces: LayerNorm, GELU, FeedForward, TransformerBlock
and GPTModel. MultiHeadAttention and generate_text_simple are given.

Run the checker:
    python check17.py
"""
import torch
from torch import nn

GPT_CONFIG_124M = {
    "vocab_size": 50257,     # GPT-2's tokenizer knows 50,257 tokens
    "context_length": 1024,  # it reads at most 1,024 tokens at a time
    "emb_dim": 768,          # each token is a vector of 768 numbers
    "n_heads": 12,           # attention heads in every block
    "n_layers": 12,          # transformer blocks stacked on top of each other
    "drop_rate": 0.1,        # dropout, only active while training
    "qkv_bias": False,       # bias in the query/key/value layers (Lesson 18 turns it on)
}


# ---------------------------------------------------------------------------
# Given: your Lesson 16 attention, written exactly the book's way
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Your Lesson 16 MultiHeadAttention with two changes, so that OpenAI's GPT-2
    weights fit it in Lesson 18: it builds the causal mask once in __init__
    (register_buffer) instead of on every call, and it has a qkv_bias switch."""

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

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        scores = queries @ keys.transpose(2, 3)
        scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        weights = self.dropout(torch.softmax(scores / self.head_dim ** 0.5, dim=-1))
        context = (weights @ values).transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)


# ---------------------------------------------------------------------------
# Exercise 1: LayerNorm
# ---------------------------------------------------------------------------
#
#   After many layers the numbers in a vector can drift very big or very small,
#   and training gets unstable. LayerNorm resets every token's vector to
#   mean 0 and variance 1, then lets the model stretch it (scale) and move it
#   (shift) by amounts it learns.

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5                                   # keeps us from dividing by 0
        self.scale = nn.Parameter(torch.ones(emb_dim))    # learned stretch, starts at 1
        self.shift = nn.Parameter(torch.zeros(emb_dim))   # learned move, starts at 0

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)     # answer: subtract the mean, divide by the spread
        return self.scale * norm_x + self.shift     # answer: then the learned stretch and move


# ---------------------------------------------------------------------------
# Exercise 2: GELU
# ---------------------------------------------------------------------------
#
#   ReLU cuts every negative number to 0. GELU is a smooth version: big negative
#   numbers go to almost 0, small negative ones let a little through. GPT-2 uses
#   this formula for it:
#       GELU(x) = 0.5 * x * (1 + tanh( sqrt(2 / pi) * (x + 0.044715 * x^3) ))

class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))


# ---------------------------------------------------------------------------
# Exercise 3: the feed-forward network
# ---------------------------------------------------------------------------
#
#   Attention lets the words share information. The feed-forward network then
#   works on each word by itself: it grows the vector to 4 times its size, applies
#   GELU, and shrinks it back. 768 -> 3,072 -> 768 in GPT-2.

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),     # answer: grow to 4 times the size
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),     # answer: and back to emb_dim
        )

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------------------
# Exercise 4: the transformer block
# ---------------------------------------------------------------------------
#
#   Two halves, each with the same pattern:
#       shortcut = x
#       x = LayerNorm -> the layer -> dropout
#       x = x + shortcut              add the input back (a "shortcut connection")
#   The shortcut gives the gradient a straight road back through all 12 blocks,
#   so the early blocks keep learning. demo17.py shows what happens without it.

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"],
            num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x                      # first half: attention
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut     # answer: add the input back

        shortcut = x                      # second half: feed-forward
        x = self.norm2(x)
        x = self.ff(x)     # answer: the feed-forward network
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


# ---------------------------------------------------------------------------
# Exercise 5: the whole GPT model
# ---------------------------------------------------------------------------

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)     # answer: one score per vocab token

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)            # all 12 blocks, one after the other
        x = self.final_norm(x)     # answer: the last LayerNorm
        return self.out_head(x)           # (batch, seq_len, vocab_size)


# ---------------------------------------------------------------------------
# Given: your Lesson 15 generate_text_simple
# ---------------------------------------------------------------------------

def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        idx_next = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
