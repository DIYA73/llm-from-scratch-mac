"""Lesson 23 demo: how much faster your KV cache makes text generation.

Run it once check23.py says 5/5:
    python demo23.py
It runs on the CPU, like the book's comparison: with a model this small, a GPU spends most of
its time on overhead, which hides the difference. Nothing to download: GPT-2 and its tokenizer
are on your Mac since Lesson 18.
"""
import time

import torch

from lesson23 import GPT_CONFIG_124M, GPTModel, generate_cached, generate_text_simple, load_openai_gpt2, load_tokenizer

BOOK_TEXT = ("Hello, I am Featureiman Byeswickattribute argue logger Normandy Compton analogous bore ITVEGIN "
             "ministriesysics Kle functional recountrictionchangingVirgin embarrassedgl")


class StepTimer:
    """Times every forward pass of the model: one per generated token."""
    def __init__(self, model):
        self.times = []
        model.register_forward_pre_hook(self.start)
        model.register_forward_hook(self.stop)

    def start(self, module, args):
        self.t0 = time.perf_counter()

    def stop(self, module, args, output):
        self.times.append(time.perf_counter() - self.t0)


def race(model, idx, n_tokens):
    """Generate n_tokens without and with the cache; returns both outputs, times and step times."""
    timer = StepTimer(model)
    start = time.perf_counter()
    plain = generate_text_simple(model, idx, n_tokens, model.pos_emb.num_embeddings)
    t_plain = time.perf_counter() - start
    steps_plain, timer.times = timer.times, []
    start = time.perf_counter()
    cached = generate_cached(model, idx, n_tokens)
    t_cached = time.perf_counter() - start
    return plain, cached, t_plain, t_cached, steps_plain, timer.times


def same_text(plain, cached, prompt_len):
    if plain.tolist() == cached.tolist():
        return "yes"
    first = next(i for i in range(plain.shape[1]) if plain[0, i] != cached[0, i])
    return (f"no, they part at new token {first - prompt_len + 1}: two tokens scored almost the same there,"
            " and rounding picked a different one")


def ms(seconds):
    return f"{sum(seconds) / len(seconds) * 1000:.0f} ms"


torch.set_grad_enabled(False)
tokenizer = load_tokenizer()

print("1. The book's experiment: a GPT-2-sized model with random weights, 'Hello, I am' + 200 new tokens")
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()
idx = torch.tensor([tokenizer.encode("Hello, I am")])
plain, cached, t_plain, t_cached, steps_plain, steps_cached = race(model, idx, 200)
print(f"   without the cache: {t_plain:5.2f} s, {200 / t_plain:4.0f} tokens/sec   (the book, on an M4 Mac mini: 27)")
print(f"   with your cache:   {t_cached:5.2f} s, {200 / t_cached:4.0f} tokens/sec   (the book: 144)")
print(f"   {t_plain / t_cached:.1f} times faster. The same 200 tokens both ways: {same_text(plain, cached, 4)}")
text = tokenizer.decode(cached[0].tolist(), clean_up_tokenization_spaces=False)
print(f"   {text[:95]}...")
print(f"   (random weights write nonsense; {'the same nonsense as the book' if text.startswith(BOOK_TEXT) else 'the book has: ' + BOOK_TEXT})")
print(f"   time per step         steps 1-10   steps 191-200")
print(f"   without the cache   {ms(steps_plain[:10]):>10}   {ms(steps_plain[-10:]):>13}   every step: the whole text so far")
print(f"   with your cache     {ms(steps_cached[:10]):>10}   {ms(steps_cached[-10:]):>13}   every step: one token")

print("\n2. OpenAI's GPT-2 (Lesson 18), 'Every effort moves you' + 300 new tokens")
model, tokenizer = load_openai_gpt2()
idx = torch.tensor([tokenizer.encode("Every effort moves you")])
plain, cached, t_plain, t_cached, _, _ = race(model, idx, 300)
print(f"   without the cache: {t_plain:5.2f} s, {300 / t_plain:4.0f} tokens/sec")
print(f"   with your cache:   {t_cached:5.2f} s, {300 / t_cached:4.0f} tokens/sec")
print(f"   {t_plain / t_cached:.1f} times faster: the longer the text, the bigger the gain")
print(f"   the same 300 tokens both ways: {same_text(plain, cached, idx.shape[1])}")
text = tokenizer.decode(cached[0].tolist(), clean_up_tokenization_spaces=False).replace("\n", " ")
print(f"   {text[:230]}...")

print("\n3. What the cache costs: memory")
tokens = model.current_pos
cache_bytes = sum(b.att.cache_k.numel() + b.att.cache_v.numel() for b in model.trf_blocks) * 4
print(f"   after {tokens} tokens the caches hold {cache_bytes / 1e6:.1f} MB: a key and a value of 768 numbers,"
      f" for each token in each of the {len(model.trf_blocks)} blocks")
full = 2 * 12 * 1024 * 768 * 4
print(f"   at GPT-2's limit of 1,024 tokens that is {full / 1e6:.1f} MB. Bigger models with long texts need")
print("   gigabytes for it, which is why newer models share keys and values between heads:")
print("   grouped-query attention, in Qwen3 (the next lesson).")
