"""
Lesson 16: attention
(Build a Large Language Model From Scratch, chapter 3)

In Lesson 15 every word saw only itself, so the model couldn't use the words
before it. Attention fixes that. For every word it makes a new vector, a
"context vector", in three steps:

  1. score how well this word matches each word up to it    (dot products)
  2. turn the scores into weights that add up to 1           (softmax)
  3. add up those words' vectors, each times its weight      (weighted sum)

Five exercises, each a piece of chapter 3:
  1. simple attention: the three steps, no learning yet
  2. the causal mask: a word may not look at the words after it
  3. one attention head that learns queries, keys and values
  4. multi-head attention: many heads at once, the version GPT uses
  5. your Lesson 15 model with attention added

Every blank is filled in now. Read each exercise top to bottom, then run:
    python check16.py
"""
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Exercise 1: simple attention, nothing learned yet
# ---------------------------------------------------------------------------

# The book's example sentence: 6 words, each a vector of 3 numbers.
BOOK_INPUTS = torch.tensor(
    [[0.43, 0.15, 0.89],   # Your
     [0.55, 0.87, 0.66],   # journey
     [0.57, 0.85, 0.64],   # starts
     [0.22, 0.58, 0.33],   # with
     [0.77, 0.25, 0.10],   # one
     [0.05, 0.80, 0.55]]   # step
)


def simple_attention(inputs):
    """inputs: (num_tokens, d). Returns (context, weights).

    scores[i, j] = dot product of word i and word j: big when they point the same way
    weights      = softmax of every row, so each row adds up to 1
    context      = weights @ inputs: each word becomes a weighted mix of all the words
    """
    scores = inputs @ inputs.T                    # (num_tokens, d) @ (d, num_tokens)
    weights = torch.softmax(scores, dim=-1)         # (num_tokens, num_tokens)
    context = weights @ inputs                       # (num_tokens, d)
    return context, weights


# ---------------------------------------------------------------------------
# Exercise 2: the causal mask
# ---------------------------------------------------------------------------
#
#   When the model writes "Your journey starts", the word "journey" must not
#   see "starts": while generating, "starts" doesn't exist yet. So in row i we
#   hide every column j after i, before the softmax:
#
#                 Your   journey   starts
#     Your         ok     -inf      -inf
#     journey      ok      ok       -inf
#     starts       ok      ok        ok
#
#   softmax turns -inf into exactly 0, so the hidden words get no weight.
#   torch.triu(..., diagonal=1) is True above the diagonal: the cells to hide.

def causal_softmax(scores):
    """scores: (..., num_tokens, num_tokens). Returns weights that are 0 above the diagonal."""
    num_tokens = scores.shape[-1]
    ones = torch.ones(num_tokens, num_tokens, device=scores.device)
    mask = torch.triu(ones, diagonal=1).bool()
    scores = scores.masked_fill(mask, -torch.inf)
    return torch.softmax(scores, dim=-1)


# ---------------------------------------------------------------------------
# Exercise 3: one attention head that learns (the book's CausalAttention)
# ---------------------------------------------------------------------------
#
#   Every word makes three vectors with three learned Linear layers:
#     query   "what am I looking for?"
#     key     "what do I have?"
#     value   "what do I pass on if someone picks me?"
#   score[i, j] = query of word i  .  key of word j
#   The scores are divided by sqrt(d_out) so the softmax doesn't get too sharp.
#   (The book also passes context_length to build the mask once in __init__.
#   Here causal_softmax from Exercise 2 builds it, with the same result.)

class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.0):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: (batch, num_tokens, d_in) -> (batch, num_tokens, d_out)"""
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        scores = queries @ keys.transpose(1, 2)           # (batch, num_tokens, num_tokens)
        weights = causal_softmax(scores / keys.shape[-1] ** 0.5)
        weights = self.dropout(weights)
        return weights @ values


# ---------------------------------------------------------------------------
# Exercise 4: multi-head attention (the book's MultiHeadAttention)
# ---------------------------------------------------------------------------
#
#   Several heads look at the sentence at the same time, each for something
#   different. Instead of separate layers per head, one big query, key and value
#   of size d_out are cut into num_heads pieces of head_dim = d_out // num_heads:
#
#     (batch, tokens, d_out)
#       view       -> (batch, tokens, heads, head_dim)
#       transpose  -> (batch, heads, tokens, head_dim)    every head works on its own
#     attention per head, exactly as in Exercise 3
#       transpose back and glue the heads together -> (batch, tokens, d_out)
#       out_proj: a Linear that mixes what the heads found

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, t):
        """(batch, tokens, d_out) -> (batch, heads, tokens, head_dim)"""
        b, num_tokens, _ = t.shape
        return t.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.split_heads(self.W_query(x))
        keys = self.split_heads(self.W_key(x))
        values = self.split_heads(self.W_value(x))
        scores = queries @ keys.transpose(2, 3)           # (batch, heads, tokens, tokens)
        weights = causal_softmax(scores / self.head_dim ** 0.5)
        weights = self.dropout(weights)
        context = weights @ values                          # (batch, heads, tokens, head_dim)
        context = context.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)


# ---------------------------------------------------------------------------
# Exercise 5: Lesson 15's model, now with attention
# ---------------------------------------------------------------------------

class TinyAttentionLM(nn.Module):
    """x = tok_emb(ids) + pos_emb(positions)    as in Lesson 15
    x = x + att(x)    keep each word's own vector and add what it gathered from
                      the words before it (a "shortcut", more in Lesson 17)
    return out_head(x)                         a score for every vocab token
    """
    def __init__(self, vocab_size, context_length, emb_dim, num_heads, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.att = MultiHeadAttention(emb_dim, emb_dim, num_heads, dropout)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx):
        seq_len = in_idx.shape[1]
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = x + self.att(x)
        return self.out_head(x)
