"""Lesson 18 demo: download OpenAI's GPT-2 small, load it into YOUR model, check it
against Hugging Face's own GPT-2, and let it write.

Run it once check18.py says 5/5 (the first run downloads 548 MB):
    python demo18.py
"""
import math
from pathlib import Path

import torch

from lesson18 import GPT2_SMALL, GPTModel, generate, load_weights_into_gpt

from huggingface_hub import hf_hub_download            # noqa: E402  (installed with Fine-tune Studio)
from safetensors.torch import load_file                # noqa: E402
from transformers import AutoTokenizer, GPT2LMHeadModel  # noqa: E402

REPO = "openai-community/gpt2"
CONTEXT = GPT2_SMALL["context_length"]

print("1. Getting GPT-2 small's trained weights from Hugging Face (548 MB the first time)")
path = hf_hub_download(REPO, "model.safetensors")
params = {name.removeprefix("transformer."): tensor for name, tensor in load_file(path).items()}
model = GPTModel(GPT2_SMALL)
load_weights_into_gpt(model, params)
model.eval()
del params
tokenizer = AutoTokenizer.from_pretrained(REPO)
tokenizer.model_max_length = 1_000_000     # we cut long texts into windows ourselves
print("   loaded into your GPTModel\n")


def ids(text):
    return torch.tensor([tokenizer.encode(text)])


def text(token_ids):
    return tokenizer.decode(token_ids[0].tolist())


print("2. Your model against Hugging Face's GPT-2, on the same weights")
reference = GPT2LMHeadModel.from_pretrained(REPO).eval()
prompt = ids("Every effort moves you")
with torch.no_grad():
    yours, theirs = model(prompt), reference(prompt).logits
print(f"   biggest difference among {yours.numel():,} scores: {(yours - theirs).abs().max().item():.6f}")
print(f"   next token, yours: {tokenizer.decode([yours[0, -1].argmax().item()])!r}, "
      f"theirs: {tokenizer.decode([theirs[0, -1].argmax().item()])!r}")
del reference
print()

print("3. Greedy (temperature 0): always the top token")
out = generate(model, ids("Every effort moves"), max_new_tokens=30, context_size=CONTEXT)
print("   " + text(out).replace("\n", "\n   "))
print()

print("4. The book's sampling: seed 123, temperature 1.5, top_k 50")
torch.manual_seed(123)
out = generate(model, ids("Every effort moves you"), max_new_tokens=25, context_size=CONTEXT,
               temperature=1.5, top_k=50)
print("   " + text(out).replace("\n", "\n   "))
print("   (the book prints: Every effort moves you toward finding an ideal new way to practice something!")
print("    What makes us want to be on top of that?)\n")

print("5. One prompt, three temperatures (top_k 50, seed 123 each time)")
for temperature in (0.7, 1.0, 2.0):
    torch.manual_seed(123)
    out = generate(model, ids("The best thing about learning PyTorch is"), max_new_tokens=25,
                   context_size=CONTEXT, temperature=temperature, top_k=50)
    print(f"   {temperature}: " + text(out).replace("\n", " "))
print()

print("6. How surprised each model is by the book's short story (lower is better)")
story = Path(__file__).resolve().parent.parent / "lesson15" / "the-verdict.txt"
tokens = tokenizer.encode(story.read_text(encoding="utf-8"))
windows = [tokens[i:i + 257] for i in range(0, len(tokens) - 257, 256)]
torch.manual_seed(123)
untrained = GPTModel(GPT2_SMALL).eval()
for name, m in (("random GPT-2  ", untrained), ("OpenAI's GPT-2", model)):
    with torch.no_grad():
        losses = [torch.nn.functional.cross_entropy(m(torch.tensor([w[:-1]]))[0], torch.tensor(w[1:])).item()
                  for w in windows]
    loss = sum(losses) / len(losses)
    print(f"   {name}  loss {loss:5.2f}   perplexity {math.exp(loss):9,.0f}")
print(f"   ({len(tokens):,} GPT-2 tokens. Guessing evenly among 50,257 tokens would be loss"
      f" {math.log(50257):.2f}.\n    Perplexity is roughly how many tokens the model is torn between.)")
