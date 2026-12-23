"""Lesson 17 demo: why shortcuts matter, what's inside GPT-2's 124 million
parameters, and what an untrained GPT-2 writes.

Run it once check17.py says 5/5:
    python demo17.py
"""
import torch
from torch import nn

from lesson17 import GELU, GPT_CONFIG_124M, GPTModel, generate_text_simple

# ---------------------------------------------------------------------------
# 1. Why shortcuts: the book's 5-layer network, with and without them
# ---------------------------------------------------------------------------


class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[i], layer_sizes[i + 1]), GELU())
            for i in range(5)
        ])

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = x + out if self.use_shortcut and x.shape == out.shape else out
        return x


def gradient_sizes(use_shortcut):
    torch.manual_seed(123)
    model = ExampleDeepNeuralNetwork([3, 3, 3, 3, 3, 1], use_shortcut)
    loss = nn.MSELoss()(model(torch.tensor([[1.0, 0.0, -1.0]])), torch.tensor([[0.0]]))
    loss.backward()
    return [layer[0].weight.grad.abs().mean().item() for layer in model.layers]


print("1. How much each layer gets to learn (average gradient size)")
print("   layer   without shortcuts   with shortcuts")
for i, (without, with_) in enumerate(zip(gradient_sizes(False), gradient_sizes(True)), 1):
    print(f"   {i}       {without:12.6f}        {with_:10.4f}")
print("   Without shortcuts the gradient shrinks on its way back, so layer 1 barely learns.\n")

# ---------------------------------------------------------------------------
# 2. Inside GPT-2 small
# ---------------------------------------------------------------------------

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()                                    # turns dropout off


def count(module):
    return sum(p.numel() for p in module.parameters())


total = count(model)
parts = [
    ("token embedding", count(model.tok_emb)),
    ("position embedding", count(model.pos_emb)),
    ("12 transformer blocks", count(model.trf_blocks)),
    ("final LayerNorm", count(model.final_norm)),
    ("out_head", count(model.out_head)),
]
block = model.trf_blocks[0]
print("2. Where GPT-2's parameters are")
for name, n in parts:
    print(f"   {name:<22}{n:>13,}   {n / total:6.1%}")
print(f"   {'total':<22}{total:>13,}   {total * 4 / 1024 ** 2:,.2f} MB as 32-bit floats")
print(f"   one block = attention {count(block.att):,} + feed-forward {count(block.ff):,}"
      f" + 2 LayerNorms {count(block.norm1) + count(block.norm2):,}")
print(f"   GPT-2 reuses the token embedding as out_head, so OpenAI counts "
      f"{total - count(model.out_head):,}: the 124M in its name.\n")

# ---------------------------------------------------------------------------
# 3. One sentence through the model, and what the untrained model writes
# ---------------------------------------------------------------------------

batch = torch.tensor([[6109, 3626, 6100, 345]])  # "Every effort moves you" in GPT-2's tokens
with torch.no_grad():
    x = model.tok_emb(batch) + model.pos_emb(torch.arange(4))
    print("3. 'Every effort moves you' through the model")
    print(f"   token ids             {tuple(batch.shape)}")
    print(f"   embeddings            {tuple(x.shape)}")
    x = model.trf_blocks(x)
    print(f"   after all 12 blocks   {tuple(x.shape)}   (every block keeps the shape)")
    print(f"   scores                {tuple(model.out_head(model.final_norm(x)).shape)}"
          "   (one score for each of the 50,257 tokens)\n")

prompt = torch.tensor([[15496, 11, 314, 716]])   # "Hello, I am"
out = generate_text_simple(model, prompt, max_new_tokens=6,
                           context_size=GPT_CONFIG_124M["context_length"])
ids = out[0].tolist()
print("4. What GPT-2 writes before any training, from 'Hello, I am'")
print(f"   ids: {ids}")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    print(f"   text: {tokenizer.decode(ids)}")
except Exception as error:
    print(f"   (couldn't load GPT-2's tokenizer to turn the ids into words: {type(error).__name__})")
same = ids == [15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]
print("   Same ids as the book: " + ("yes" if same else "no"))
print("   Random weights write nonsense. Lesson 18 loads OpenAI's trained weights into this model.")
