"""Lesson 25 demo: your KV cache makes Qwen3 fast, and lets a chat remember.

Run it once check25.py says 5/5:
    python demo25.py
Nothing to download: Qwen3 0.6B is on your Mac since Lesson 24.
"""
import time
from pathlib import Path

import torch

from lesson25 import REPO_ID, Chat, Printer, Qwen3Tokenizer, generate_cached_stream, load_qwen3_cached
import lesson24          # importing lesson25 put lesson24 on the path

QUESTION = "Give me a short introduction to large language models."
CONVERSATION = ["My cat is called Pistachio and she is three years old. Please remember that.",
                "What is my cat's name, and how old will she be next year?",
                "Write a two-line poem about her."]
FASTEST = Path(__file__).resolve().parent / "fastest_device.txt"


def timed(stream):
    """Runs a generator to its end; returns the token ids, the seconds, and the seconds of each step."""
    tokens, steps = [], []
    start = last = time.perf_counter()
    for token in stream:
        tokens.append(token.item())
        now = time.perf_counter()
        steps.append(now - last)
        last = now
    return tokens, time.perf_counter() - start, steps


def ms(steps):
    return f"{sum(steps) / max(len(steps), 1) * 1000:.0f} ms"


def same_as(tokens, other, tokenizer):
    if tokens == other:
        return f"the same {len(tokens)} tokens"
    first = next((i for i, (a, b) in enumerate(zip(tokens, other)) if a != b), min(len(tokens), len(other)))
    return f"the same first {len(tokenizer.decode(tokens[:first]).split())} words, then a different word"


torch.set_grad_enabled(False)
gpu = lesson24.pick_device()

print("1. Qwen3 0.6B in your Lesson 25 model (no download: it's on your Mac since Lesson 24)")
start = time.perf_counter()
model, tokenizer_path = load_qwen3_cached(gpu)
thinking = Qwen3Tokenizer(tokenizer_path, repo_id=REPO_ID, apply_chat_template=True,
                          add_generation_prompt=True, add_thinking=True)
ids = thinking.encode(QUESTION)
print(f"   loaded in {time.perf_counter() - start:.0f} s")

print("\n2. The book's question, thinking on, up to 500 tokens: the same model, three ways")
print("   (each one warms up first with 3 tokens, so that one-time setup isn't timed)")
ways = [("no cache, " + gpu.type + " (Lesson 24)", gpu, False), ("your cache, " + gpu.type, gpu, True)]
if gpu.type != "cpu":
    ways.append(("your cache, cpu", torch.device("cpu"), True))
runs = {}
for label, device, cached in ways:
    model.to(device)
    prompt = torch.tensor([ids], device=device)
    generate = generate_cached_stream if cached else lesson24.generate_text_basic_stream
    list(generate(model, prompt, 3, thinking.eos_token_id))
    runs[label] = timed(generate(model, prompt, 500, thinking.eos_token_id))

print(f"   {'':28}{'tokens':>7}{'seconds':>9}{'tokens/sec':>12}   time per step: steps 2-11, last 10")
for label, (tokens, seconds, steps) in runs.items():
    print(f"   {label:28}{len(tokens):>7}{seconds:>9.1f}{len(tokens) / seconds:>12.1f}"
          f"   {ms(steps[1:11]):>14} {ms(steps[-10:]):>9}")
print("   the book: 14.87 tokens/sec without the cache, 52.38 with it")
labels = list(runs)
reference = runs[labels[0]][0]
for label in labels[1:]:
    print(f"   {label}, compared with no cache: {same_as(runs[label][0], reference, thinking)}")
if any(runs[label][0] != reference for label in labels[1:]):
    print("   16-bit numbers round off. One token at a time adds things up in a different order than the whole")
    print("   text at once, so the scores differ in their last digits, and where two words score almost the")
    print("   same, that can flip the choice. The book's two runs part the same way: 'around a sentence or two'")
    print("   without the cache, 'around 3-4 sentences' with it.")
else:
    print("   with the cache it wrote exactly what it wrote without: only the speed changed")

fastest = max(labels[1:], key=lambda label: len(runs[label][0]) / runs[label][1])
device = torch.device("cpu") if fastest.endswith("cpu") else gpu
FASTEST.write_text(device.type)
tokens = runs[fastest][0]
answer = thinking.decode(tokens).split("</think>")[-1].strip()
print(f"   the answer after its thinking ({fastest}):")
print(f"      {answer}")

print(f"\n3. A conversation that remembers ({device}, thinking off)")
model.to(device)
chat = Chat(model, tokenizer_path)
for question in CONVERSATION:
    held = model.current_pos
    print(f"   you:  {question}")
    print("   qwen: ", end="", flush=True)
    printer = Printer(chat.tokenizers[False])
    start = time.perf_counter()
    for token in chat.ask(question, think=False, max_new_tokens=200):
        printer.add(token)
    printer.finish()
    seconds = time.perf_counter() - start
    print(f"\n         ({chat.fed} new tokens through the model, {held} already in the cache;"
          f" {len(printer.ids)} tokens back in {seconds:.1f} s)")

print("\n4. What the conversation costs in memory")
n_tokens, size = chat.cache.tokens(), chat.cache.nbytes()
print(f"   {n_tokens} tokens in the cache: {size / 1e6:.1f} MB, {size / n_tokens / 1024:.0f} KB per token")
print(f"   if it kept all 16 heads (after repeat_interleave) it would be {2 * size / 1e6:.1f} MB:"
      " grouped-query attention halves it")

print(f"\nchat25.py will run on {device.type}, the fastest with your cache (saved in {FASTEST.name}).")
print("Chat with memory:  python chat25.py")
