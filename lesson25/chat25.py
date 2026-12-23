"""Lesson 25: chat with your Qwen3, now with your KV cache: fast, and it remembers the conversation.

    python chat25.py
It runs where demo25.py found your cache fastest (add cpu or mps at the end to choose).
Commands: /think (it reasons first: better on hard questions, but slower), /no_think (it answers
right away; the setting it starts with), /new (forget the conversation), /quit. Ctrl+C stops an answer.
"""
import sys
import time
from pathlib import Path

import torch

from lesson25 import Chat, Printer, load_qwen3_cached, pick_device

MAX_NEW_TOKENS = 1000

saved = Path(__file__).resolve().parent / "fastest_device.txt"
choice = sys.argv[1] if len(sys.argv) > 1 else (saved.read_text().strip() if saved.exists() else "")
if choice not in ("", "cpu", "mps", "cuda"):
    sys.exit("choose cpu or mps, for example:  python chat25.py cpu")
device = torch.device(choice) if choice else pick_device()

torch.set_grad_enabled(False)
print(f"Loading Qwen3 0.6B into your Lesson 25 model, on {device} ...")
model, tokenizer_path = load_qwen3_cached(device)
chat = Chat(model, tokenizer_path)
think = False
print("Ready. It remembers the conversation. /think, /no_think, /new, /quit. Ctrl+C stops an answer.")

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
    if question == "/new":
        chat.new()
        print("   a new conversation: it forgot everything")
        continue

    printer = Printer(chat.tokenizers[think])
    note = ""
    print("qwen> ", end="", flush=True)
    start = time.perf_counter()
    try:
        for token in chat.ask(question, think=think, max_new_tokens=MAX_NEW_TOKENS):
            printer.add(token)
        if len(printer.ids) == MAX_NEW_TOKENS:
            note = f", stopped at {MAX_NEW_TOKENS}"
    except KeyboardInterrupt:
        chat.repair()
        note = ", stopped by you"
    except ValueError as error:
        print(f"\n   {error}. Starting a new one.")
        chat.new()
        continue
    printer.finish()
    seconds = time.perf_counter() - start
    n = len(printer.ids)
    print(f"\n   ({n} tokens, {n / max(seconds, 1e-9):.1f} tokens/sec{note}. The conversation so far:"
          f" {len(chat.history):,} tokens, {chat.cache.nbytes() / 1e6:.0f} MB of cache)")
print("Bye.")
