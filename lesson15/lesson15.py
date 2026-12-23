"""
Lesson 15: from text to a tiny language model
(Build a Large Language Model From Scratch, chapter 2)

A language model does one job: given the tokens so far, score every possible
next token. To train one you need four pieces, and you write all of them:

  1. a tokenizer   text -> token ids -> text
  2. a dataset     one long list of ids -> (input, target) windows,
                   where the target is the input moved one step to the right
  3. a model       ids -> vectors (token + position) -> one score per vocab token
  4. a loss        cross-entropy at every position of every window

Then a generator uses the model in a loop: predict, append, repeat (5).

Exercise 1 is filled in. In Exercises 2-5, replace every ____ with the right
name or number (Cmd+F, search ____), save, then run the checker:
    python check15.py
"""
import re

import torch
from torch import nn
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Exercise 1: the tokenizer (the book's SimpleTokenizerV2)
# ---------------------------------------------------------------------------

def split_tokens(text):
    """Split text into words and punctuation. Done for you.

    split_tokens("Hello, world. Is this-- a test?")
    -> ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']
    """
    parts = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    return [part.strip() for part in parts if part.strip()]


def build_vocab(text):
    """Return {token: id} for every different token in `text`.

    1. tokens = split_tokens(text)
    2. keep each token once, sorted:  sorted(set(tokens))
    3. add "<|endoftext|>" and then "<|unk|>" at the END of that list
    4. number them from 0:            {token: i for i, token in enumerate(...)}
    """
    tokens = split_tokens(text)
    all_tokens = sorted(set(tokens))                    # each token once, always in the same order
    all_tokens.extend(["<|endoftext|>", "<|unk|>"])     # the two special tokens go last
    return {token: i for i, token in enumerate(all_tokens)}


class SimpleTokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab                              # "world" -> 8
        self.int_to_str = {i: s for s, i in vocab.items()}   # 8 -> "world"

    def encode(self, text):
        """Text -> list of ids.

        Split with split_tokens(text). A token that is not in the vocab
        becomes "<|unk|>" (unknown), so encode never crashes on a new word.
        """
        tokens = split_tokens(text)
        tokens = [t if t in self.str_to_int else "<|unk|>" for t in tokens]
        return [self.str_to_int[t] for t in tokens]

    def decode(self, ids):
        r"""List of ids -> text.

        Turn each id back into its token, join them with " ", then remove
        the space in front of punctuation:
            text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        """
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)   # remove the space before punctuation


# ---------------------------------------------------------------------------
# Exercise 2: next-token windows (the book's GPTDatasetV1)
# ---------------------------------------------------------------------------
#
#   text:     I    HAD     always   thought  Jack   Gisburn  rather  a ...
#
#   max_length=4, stride=4, first window:
#     input:  I    HAD     always   thought
#     target: HAD  always  thought  Jack       <- the same window, one step right
#
#   Read it column by column:
#     after "I"                          the answer is "HAD"
#     after "I HAD"                      the answer is "always"
#     after "I HAD always"               the answer is "thought"
#     after "I HAD always thought"       the answer is "Jack"
#   One window of 4 tokens is 4 training examples, and the answers come free
#   from the text itself. That's why LLMs can learn from raw text.
#
#   stride is how far the window moves each time. stride = max_length means
#   no overlap; stride = 1 means every window starts one token later.

class NextTokenDataset(Dataset):
    def __init__(self, token_ids, max_length, stride):
        """Cut `token_ids` (a list of ints) into (input, target) windows.

        for i in range(0, len(token_ids) - max_length, stride):
            input  = token_ids[i     : i + max_length]
            target = token_ids[i + 1 : i + max_length + 1]
        Append each one as torch.tensor(..., dtype=torch.long) to
        self.input_ids and self.target_ids.
        (The book's GPTDatasetV1 does the same, but tokenizes inside.)
        """
        self.input_ids = []
        self.target_ids = []
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)                      # how many windows?

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]     # (input, target) of window number idx


# ---------------------------------------------------------------------------
# Exercise 3: the tiny model (token + position embeddings, then scores)
# ---------------------------------------------------------------------------

class NextTokenModel(nn.Module):
    def __init__(self, vocab_size, context_length, emb_dim):
        """Three layers, with the names the book's GPT model uses:

        self.tok_emb  = nn.Embedding(vocab_size, emb_dim)      a vector for each token id
        self.pos_emb  = nn.Embedding(context_length, emb_dim)  a vector for each position
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)
                                                               a score for each vocab token
        """
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx):
        """in_idx: token ids, shape (batch, seq_len).

        1. tok = token vectors of in_idx               (batch, seq_len, emb_dim)
        2. pos = position vectors of 0 .. seq_len-1    (seq_len, emb_dim)
           make the positions with torch.arange(seq_len, device=in_idx.device)
        3. x = tok + pos   (PyTorch adds pos to every sequence in the batch)
        4. return the scores out_head(x)               (batch, seq_len, vocab_size)

        Each position sees only its own token and where it is. It can't look
        back at the tokens before it yet. Attention adds that in Lesson 16.
        """
        seq_len = in_idx.shape[1]
        tok = self.tok_emb(in_idx)
        pos = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok + pos
        return self.out_head(x)


# ---------------------------------------------------------------------------
# Exercise 4: the loss (the book's calc_loss_batch, chapter 5)
# ---------------------------------------------------------------------------

def calc_loss_batch(input_batch, target_batch, model):
    """Average cross-entropy over every position of every window in the batch.

    logits = model(input_batch)              (batch, seq_len, vocab_size)
    cross_entropy wants 2-D scores and 1-D answers, so flatten both:
        logits.flatten(0, 1)                 (batch * seq_len, vocab_size)
        target_batch.flatten()               (batch * seq_len,)
    return torch.nn.functional.cross_entropy(those two)

    Sanity check: a model that knows nothing gives every token the same
    score, and its loss is ln(vocab_size). Training pushes the loss below it.
    (The book's version also takes a device. You'll add that in Lesson 18.)
    """
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


# ---------------------------------------------------------------------------
# Exercise 5: writing text (the book's generate_text_simple, chapter 4)
# ---------------------------------------------------------------------------

def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Greedy generation. idx: the prompt's ids, shape (batch, n_tokens).

    Repeat max_new_tokens times:
      1. idx_cond = idx[:, -context_size:]    the model takes at most context_size tokens
      2. with torch.no_grad(): logits = model(idx_cond)
      3. logits = logits[:, -1, :]            only the LAST position predicts what comes next
      4. idx_next = torch.argmax(logits, dim=-1, keepdim=True)     shape (batch, 1)
      5. idx = torch.cat((idx, idx_next), dim=1)
    Return idx: the prompt followed by all the new tokens.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
