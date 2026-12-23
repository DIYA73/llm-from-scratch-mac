"""Lesson 24: chat with your Qwen3 (your lesson24.py code, with Qwen's weights).

    python chat24.py

Type a question and press Enter. It answers each question on its own: it doesn't remember the
earlier ones. Commands: /think (it reasons first: better on hard questions, but slower),
/no_think (it answers right away; the setting it starts with), /quit. Ctrl+C stops an answer.
There is no KV cache yet, so long answers slow down as they grow.
"""
import time

import torch

from lesson24 import REPO_ID, Printer, Qwen3Tokenizer, generate_text_basic_stream, load_qwen3, pick_device

MAX_NEW_TOKENS = 1000

torch.set_grad_enabled(False)
device = pick_device()
print(f"Loading Qwen3 0.6B into your model, on {device} ...")
model, tokenizer_path = load_qwen3(device=device)
tokenizers = {think: Qwen3Tokenizer(tokenizer_path, repo_id=REPO_ID, apply_chat_template=True,
                                    add_generation_prompt=True, add_thinking=think) for think in (False, True)}
think = False
print("Ready. Ask anything. /think, /no_think, /quit. Ctrl+C stops an answer.")

while True:
    try:
        question = input(f"\nyou ({'think' if think else 'no_think'})> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not question:
        continue
    if question in ("/quit", "/exit"):
        break
    if question in ("/think", "/no_think"):
        think = question == "/think"
        print("   it will reason first" if think else "   it will answer right away")
        continue

    tokenizer = tokenizers[think]
    ids = torch.tensor([tokenizer.encode(question)], device=device)
    printer = Printer(tokenizer)
    note = ""
    print("qwen> ", end="", flush=True)
    start = time.perf_counter()
    try:
        for token in generate_text_basic_stream(model, ids, MAX_NEW_TOKENS, tokenizer.eos_token_id):
            printer.add(token.item())
        if len(printer.ids) == MAX_NEW_TOKENS:
            note = f", stopped at {MAX_NEW_TOKENS}"
    except KeyboardInterrupt:
        note = ", stopped by you"
    printer.finish()
    seconds = time.perf_counter() - start
    print(f"\n   ({len(printer.ids)} tokens, {len(printer.ids) / max(seconds, 1e-9):.1f} tokens/sec{note})")
print("Bye.")
