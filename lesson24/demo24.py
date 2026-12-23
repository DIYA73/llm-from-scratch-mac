"""Lesson 24 demo: your Qwen3, first with random weights, then with Qwen's.

Run it once check24.py says 5/5:
    python demo24.py
The first run downloads Qwen3 0.6B from Hugging Face: about 1.5 GB, once (chat24.py and later
runs reuse it). The model runs on your Mac's GPU.
"""
import time

import torch

from lesson24 import (QWEN3_CONFIG_06B, REPO_ID, Printer, Qwen3Model, Qwen3Tokenizer, generate_text_basic_stream,
                      load_qwen3, pick_device)

BOOK_SCORES = [[-0.3887, 0.3867, -0.8281, -0.6133, 0.3105, 0.3457],
               [0.0369, 0.1797, -0.7500, -0.4180, 0.4043, 0.1631],
               [-0.0238, -0.5977, -1.2188, -1.4141, 0.5781, -0.3125]]
QUESTION = "Give me a short introduction to large language models."
BOOK_PROMPT = ("<|im_start|>user\nGive me a short introduction to large language models.<|im_end|>\n"
               "<|im_start|>assistant\n")
BOOK_ANSWER = (
    "<think>\nOkay, the user wants a short introduction to large language models. Let me start by recalling what I "
    "know. Large language models are AI systems that can understand and generate human language. They're trained "
    "on massive datasets, so they can learn complex patterns and nuances.\n\nI should mention their ability to "
    "understand and generate text, not just specific tasks. Maybe include examples like chatbots or content "
    "generation. Also, emphasize their adaptability and efficiency. Oh, and maybe touch on their applications in "
    "various fields. Let me check if I'm covering all key points without being too technical. Keep it concise, "
    "around a sentence or two. Make sure it's clear and easy to understand.\n</think>\n\nLarge language models "
    "(LLMs) are AI systems designed to understand and generate human language, enabling tasks like text "
    "generation, translation, and content creation. They are trained on vast datasets, allowing them to learn "
    "complex patterns and nuances, making them versatile for a wide range of applications.")


def six(row):
    return [row[0], row[1], row[2], row[-3], row[-2], row[-1]]


def numbers(row):
    return "  ".join(f"{v:7.4f}" for v in row[:3]) + "  ...  " + "  ".join(f"{v:7.4f}" for v in row[3:])


def answer(model, tokenizer, question, max_new_tokens):
    """Prints the reply as it comes; returns its text, its length in tokens and the seconds it took."""
    ids = torch.tensor([tokenizer.encode(question)], device=model.cos.device)
    printer = Printer(tokenizer)
    print("   " + "-" * 70)
    start = time.perf_counter()
    for token in generate_text_basic_stream(model, ids, max_new_tokens, tokenizer.eos_token_id):
        printer.add(token.item())
    printer.finish()
    seconds = time.perf_counter() - start
    print("\n   " + "-" * 70)
    return tokenizer.decode(printer.ids), len(printer.ids), seconds


def same_words(text, book):
    mine, theirs = text.split(), book.split()
    if mine == theirs:
        return "word for word the book's answer"
    same = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
    if same == 0:
        return "not the book's answer: the first word is already different"
    return (f"the same as the book's answer for the first {same} of its {len(theirs)} words; then two tokens scored "
            "almost the same, and this computer's rounding picked the other one")


torch.set_grad_enabled(False)
device = pick_device()

print("1. Your Qwen3 0.6B with random weights (seed 123, like the book)")
start = time.perf_counter()
torch.manual_seed(123)
model = Qwen3Model(QWEN3_CONFIG_06B)
total = sum(p.numel() for p in model.parameters())
print(f"   built in {time.perf_counter() - start:.0f} s, {total:,} parameters (the book: 751,632,384)")
print(f"   {total - model.tok_emb.weight.numel():,} without the output layer, which Qwen ties to the token "
      "embedding (the book: 596,049,920)")
print(f"   in 16-bit numbers they take {total * 2 / 1e9:.1f} GB; in float32 they would take {total * 4 / 1e9:.1f} GB")
scores = model(torch.tensor([[1, 2, 3]]))[0].float()
print("   the scores it gives the tokens [1, 2, 3] (the first 3 and the last 3 of 151,936 for each):")
gap = 0.0
for row, book in zip(scores.tolist(), BOOK_SCORES):
    print(f"     yours   {numbers(six(row))}")
    print(f"     book    {numbers(book)}")
    gap = max(gap, max(abs(a - b) for a, b in zip(six(row), book)))
if gap < 0.1:
    print(f"   the same as the book's, up to 16-bit rounding (largest gap {gap:.4f}): the same weights, the same model")
else:
    print(f"   these differ from the book's by up to {gap:.2f}: something in the model differs from the book's code")

print(f"\n2. Qwen's weights in your model ({REPO_ID}; the first run downloads about 1.5 GB)")
start = time.perf_counter()
model, tokenizer_path = load_qwen3(model, device)
print(f"   loaded in {time.perf_counter() - start:.0f} s, on {device}")
if device.type == "cpu":
    print("   (no GPU found: 16-bit numbers are slow on a CPU, so expect about 1 token per second)")

thinking = Qwen3Tokenizer(tokenizer_path, repo_id=REPO_ID, apply_chat_template=True,
                          add_generation_prompt=True, add_thinking=True)
ids = thinking.encode(QUESTION)
prompt = thinking.decode(ids)
print(f"\n3. Qwen's chat format: your question becomes {len(ids)} tokens")
print(f"   {prompt!r}")
print("   the same as the book" if prompt == BOOK_PROMPT else f"   the book has: {BOOK_PROMPT!r}")
print("   <|im_start|> and <|im_end|> are special tokens that open and close each message. The model learned")
print("   in fine-tuning that after 'assistant' comes its reply, like your Alpaca format in Lesson 20.")

print("\n4. Thinking on: the hybrid model reasons inside <think> ... </think> first (greedy, like the book)")
text, n_tokens, seconds = answer(model, thinking, QUESTION, 500)
print(f"   {n_tokens} tokens in {seconds:.1f} s: {n_tokens / seconds:.1f} tokens/sec (the book: 14.87)")
print(f"   {same_words(text, BOOK_ANSWER)}")

direct = Qwen3Tokenizer(tokenizer_path, repo_id=REPO_ID, apply_chat_template=True,
                        add_generation_prompt=True, add_thinking=False)
print("\n5. Thinking off: the prompt ends with an empty <think></think>, so the model answers right away")
text, n_tokens, seconds = answer(model, direct, QUESTION, 300)
print(f"   {n_tokens} tokens in {seconds:.1f} s: {n_tokens / seconds:.1f} tokens/sec")

print("\n6. Why grouped-query attention matters (Lesson 23's KV cache)")
cfg = QWEN3_CONFIG_06B
per_token = cfg["n_layers"] * 2 * cfg["n_kv_groups"] * cfg["head_dim"] * 2      # layers x (K, V) x heads x dims x 2 bytes
print(f"   a KV cache for Qwen3 0.6B keeps {per_token // 1024} KB per token: {cfg['n_layers']} layers x keys and"
      f" values x {cfg['n_kv_groups']} heads x {cfg['head_dim']} numbers x 2 bytes")
long_text = cfg["context_length"]
print(f"   for its longest text, {long_text:,} tokens: {per_token * long_text / 1e9:.1f} GB. With 16 key/value heads it"
      f" would be {2 * per_token * long_text / 1e9:.1f} GB")
print("\nYour turn, ask it anything:  python chat24.py")
