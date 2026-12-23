"""
Lesson 18: OpenAI's GPT-2 in your model
(Build a Large Language Model From Scratch, chapter 5)

Your Lesson 17 GPTModel has GPT-2's exact shape, but random numbers inside.
OpenAI trained GPT-2 on millions of web pages and published the trained numbers.
In this lesson you:
  1. copy a tensor into a parameter, checking the shape first      (assign)
  2. put each of GPT-2's weight tensors in the right place          (load_weights_into_gpt)
  3. make the model more careful or more adventurous                (temperature)
  4. only allow the k most likely next tokens                       (top-k)
  5. write text by sampling instead of always taking the top token  (generate)

The model itself is your Lesson 17 code, imported from ../lesson17.

Run the checker:
    python check18.py
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson17"))
from lesson17 import GPT_CONFIG_124M, GPTModel  # noqa: E402

# GPT-2 small, as OpenAI trained it: the same as Lesson 17, plus bias in query/key/value.
GPT2_SMALL = {**GPT_CONFIG_124M, "qkv_bias": True}


# ---------------------------------------------------------------------------
# Exercise 1: assign
# ---------------------------------------------------------------------------
#
#   A wrong shape means a weight went to the wrong place. We want an error
#   right away, not a model that quietly writes nonsense.

def assign(left, right):
    """Return `right` as a new Parameter, if it has the same shape as `left`."""
    if left.shape != right.shape:     # answer: compare with the new tensor
        raise ValueError(f"shape mismatch: the model has {tuple(left.shape)}, the file has {tuple(right.shape)}")
    return nn.Parameter(right.clone().detach())     # answer: its own copy, as a Parameter


# ---------------------------------------------------------------------------
# Exercise 2: put GPT-2's numbers into your model
# ---------------------------------------------------------------------------
#
#   The file from Hugging Face uses OpenAI's names:
#     wte, wpe                  -> tok_emb, pos_emb
#     h.{b}.attn.c_attn         -> query, key AND value in one matrix: cut it in 3
#     h.{b}.attn.c_proj         -> att.out_proj
#     h.{b}.mlp.c_fc, c_proj    -> ff.layers[0], ff.layers[2]   (layers[1] is GELU)
#     h.{b}.ln_1, ln_2          -> norm1, norm2   (their weight is our scale, bias is shift)
#     ln_f                      -> final_norm
#   OpenAI stored every matrix as (inputs, outputs); nn.Linear keeps (outputs, inputs).
#   So each matrix gets turned around with .T on the way in.
#   GPT-2 has no separate output layer: it reuses wte for out_head ("weight tying").

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe.weight"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte.weight"])

    for b, block in enumerate(gpt.trf_blocks):
        p = f"h.{b}."
        q_w, k_w, v_w = torch.chunk(params[p + "attn.c_attn.weight"], 3, dim=-1)     # answer: query, key, value
        block.att.W_query.weight = assign(block.att.W_query.weight, q_w.T)     # answer: turned around
        block.att.W_key.weight = assign(block.att.W_key.weight, k_w.T)
        block.att.W_value.weight = assign(block.att.W_value.weight, v_w.T)
        q_b, k_b, v_b = torch.chunk(params[p + "attn.c_attn.bias"], 3, dim=-1)
        block.att.W_query.bias = assign(block.att.W_query.bias, q_b)
        block.att.W_key.bias = assign(block.att.W_key.bias, k_b)
        block.att.W_value.bias = assign(block.att.W_value.bias, v_b)
        block.att.out_proj.weight = assign(block.att.out_proj.weight, params[p + "attn.c_proj.weight"].T)
        block.att.out_proj.bias = assign(block.att.out_proj.bias, params[p + "attn.c_proj.bias"])

        block.ff.layers[0].weight = assign(block.ff.layers[0].weight, params[p + "mlp.c_fc.weight"].T)
        block.ff.layers[0].bias = assign(block.ff.layers[0].bias, params[p + "mlp.c_fc.bias"])
        block.ff.layers[2].weight = assign(block.ff.layers[2].weight, params[p + "mlp.c_proj.weight"].T)
        block.ff.layers[2].bias = assign(block.ff.layers[2].bias, params[p + "mlp.c_proj.bias"])

        block.norm1.scale = assign(block.norm1.scale, params[p + "ln_1.weight"])
        block.norm1.shift = assign(block.norm1.shift, params[p + "ln_1.bias"])     # answer: bias is shift
        block.norm2.scale = assign(block.norm2.scale, params[p + "ln_2.weight"])
        block.norm2.shift = assign(block.norm2.shift, params[p + "ln_2.bias"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["ln_f.bias"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte.weight"])     # answer: weight tying


# ---------------------------------------------------------------------------
# Exercise 3: temperature
# ---------------------------------------------------------------------------
#
#   Divide the scores by a temperature before the softmax:
#     temperature below 1: big scores pull further ahead -> careful, repetitive
#     temperature above 1: scores move closer together   -> surprising, more mistakes

def softmax_with_temperature(logits, temperature):
    return torch.softmax(logits / temperature, dim=-1)     # answer: divide by the temperature


# ---------------------------------------------------------------------------
# Exercise 4: top-k
# ---------------------------------------------------------------------------
#
#   Even a good model gives every one of the 50,257 tokens a tiny chance. With a
#   high temperature those tiny chances add up to nonsense. Top-k keeps only the
#   k best scores and sets every other score to -inf, so softmax gives it 0.

def top_k_filter(logits, k):
    top_logits, _ = torch.topk(logits, k)     # answer: the k best
    min_val = top_logits[..., -1:]                      # the k-th best score
    return torch.where(logits < min_val, torch.tensor(float("-inf"), device=logits.device), logits)


# ---------------------------------------------------------------------------
# Exercise 5: generate, with sampling (the book's generate)
# ---------------------------------------------------------------------------
#
#   Like Lesson 15's generate_text_simple, with two new options:
#     temperature 0      -> always the top token (greedy), as before
#     temperature above 0 -> pick at random, with softmax_with_temperature's chances

def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]
        if top_k is not None:
            logits = top_k_filter(logits, top_k)     # answer: keep top_k tokens
        if temperature > 0.0:
            probs = softmax_with_temperature(logits, temperature)
            idx_next = torch.multinomial(probs, num_samples=1)     # answer: one token at a time
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
