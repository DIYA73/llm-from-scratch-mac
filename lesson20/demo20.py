"""Lesson 20 demo: instruction fine-tuning GPT-2 medium, the book's way.

Run it once check20.py says 5/5:
    python demo20.py            GPT-2 medium (355M) on your Mac's GPU, as in the book
    python demo20.py --small    GPT-2 small (124M): less memory, weaker answers
    add --cpu to use the CPU instead of the GPU (much slower)
It downloads the book's 1,100 examples (200 KB) and GPT-2 medium (about 1.5 GB) once.
Training GPT-2 medium is tight on a 16 GB Mac: close other big apps first. If the GPU still runs
out of memory, --cpu is slower but can use all of your Mac's memory.
"""
import contextlib
import functools
import gc
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from lesson20 import (PAD_ID, InstructionDataset, answer, calc_loss_loader, custom_collate_fn, format_input,
                      load_openai_gpt2, load_tokenizer, save_finetuned, split_data, train_model_simple)

HERE = Path(__file__).resolve().parent
DATA = HERE / "instruction-data.json"
URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/"
       "instruction-data.json")
REPO = "openai-community/gpt2" if "--small" in sys.argv else "openai-community/gpt2-medium"
BOOK = REPO.endswith("medium")       # the book's numbers are for GPT-2 medium
SAVED = HERE / ("gpt2-medium-sft.pth" if BOOK else "gpt2-small-sft.pth")
RESPONSES = HERE / "instruction-data-with-response.json"

# What the book's notebook printed, to compare with yours
BOOK_LENGTHS = [
    61, 76, 73, 68, 65, 72, 80, 67, 62, 75, 62, 68, 67, 77, 69, 79, 71, 66, 83, 68,
    80, 71, 69, 65, 68, 60, 59, 69, 63, 65, 76, 66, 71, 91, 65, 64, 67, 66, 64, 65,
    75, 89, 59, 88, 83, 83, 70, 65, 74, 76, 67, 75, 83, 69, 67, 60, 60, 66, 80, 71,
    61, 58, 71, 67, 68, 63, 87, 68, 64, 68, 71, 68, 71, 61, 65, 67, 65, 64, 60, 72,
    64, 70, 57, 72, 64, 68, 62, 74, 80, 68, 70, 91, 61, 66, 80, 81, 74, 82, 63, 83,
    68, 67, 77, 91, 64, 61, 75, 64, 66, 78, 66, 64, 83, 66, 74, 69,
]
BOOK_BEFORE = "The chef cooks the meal every day.\n\n### Instruction:\n\nConvert the active sentence to passive: 'The chef cooks the"
BOOK_EP_LINES = """
Ep 1 (Step 000000): Train loss 2.637, Val loss 2.626
Ep 1 (Step 000005): Train loss 1.174, Val loss 1.103
Ep 1 (Step 000010): Train loss 0.872, Val loss 0.944
Ep 1 (Step 000015): Train loss 0.857, Val loss 0.906
Ep 1 (Step 000020): Train loss 0.776, Val loss 0.881
Ep 1 (Step 000025): Train loss 0.754, Val loss 0.859
Ep 1 (Step 000030): Train loss 0.800, Val loss 0.836
Ep 1 (Step 000035): Train loss 0.714, Val loss 0.809
Ep 1 (Step 000040): Train loss 0.672, Val loss 0.806
Ep 1 (Step 000045): Train loss 0.633, Val loss 0.789
Ep 1 (Step 000050): Train loss 0.663, Val loss 0.783
Ep 1 (Step 000055): Train loss 0.760, Val loss 0.763
Ep 1 (Step 000060): Train loss 0.719, Val loss 0.743
Ep 1 (Step 000065): Train loss 0.653, Val loss 0.735
Ep 1 (Step 000070): Train loss 0.535, Val loss 0.732
Ep 1 (Step 000075): Train loss 0.567, Val loss 0.736
Ep 1 (Step 000080): Train loss 0.602, Val loss 0.731
Ep 1 (Step 000085): Train loss 0.513, Val loss 0.715
Ep 1 (Step 000090): Train loss 0.571, Val loss 0.696
Ep 1 (Step 000095): Train loss 0.504, Val loss 0.687
Ep 1 (Step 000100): Train loss 0.507, Val loss 0.682
Ep 1 (Step 000105): Train loss 0.568, Val loss 0.674
Ep 1 (Step 000110): Train loss 0.562, Val loss 0.669
Ep 1 (Step 000115): Train loss 0.519, Val loss 0.665
Ep 2 (Step 000120): Train loss 0.437, Val loss 0.670
Ep 2 (Step 000125): Train loss 0.454, Val loss 0.686
Ep 2 (Step 000130): Train loss 0.447, Val loss 0.681
Ep 2 (Step 000135): Train loss 0.406, Val loss 0.677
Ep 2 (Step 000140): Train loss 0.407, Val loss 0.676
Ep 2 (Step 000145): Train loss 0.373, Val loss 0.677
Ep 2 (Step 000150): Train loss 0.381, Val loss 0.674
Ep 2 (Step 000155): Train loss 0.419, Val loss 0.676
Ep 2 (Step 000160): Train loss 0.414, Val loss 0.686
Ep 2 (Step 000165): Train loss 0.380, Val loss 0.688
Ep 2 (Step 000170): Train loss 0.327, Val loss 0.679
Ep 2 (Step 000175): Train loss 0.338, Val loss 0.668
Ep 2 (Step 000180): Train loss 0.390, Val loss 0.657
Ep 2 (Step 000185): Train loss 0.417, Val loss 0.659
Ep 2 (Step 000190): Train loss 0.340, Val loss 0.650
Ep 2 (Step 000195): Train loss 0.326, Val loss 0.635
Ep 2 (Step 000200): Train loss 0.310, Val loss 0.632
Ep 2 (Step 000205): Train loss 0.353, Val loss 0.628
Ep 2 (Step 000210): Train loss 0.367, Val loss 0.628
Ep 2 (Step 000215): Train loss 0.393, Val loss 0.635
Ep 2 (Step 000220): Train loss 0.300, Val loss 0.648
Ep 2 (Step 000225): Train loss 0.346, Val loss 0.663
Ep 2 (Step 000230): Train loss 0.299, Val loss 0.657
""".split("\n")[1:-1]
BOOK_SAMPLES = [
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Convert the active sentence to passive: 'The chef cooks the meal every day.'  ### Response: The meal is prepared every day by the chef.<|endoftext|>The following is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Convert the active sentence to passive:",
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Convert the active sentence to passive: 'The chef cooks the meal every day.'  ### Response: The meal is cooked everyday by the chef.<|endoftext|>The following is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: What is the capital of the United Kingdom",
]
BOOK_REPLIES = [
    'The car is as fast as a bullet.',
    'The type of cloud associated with thunderstorms is a cumulus cloud.',
    "The author of 'Pride and Prejudice' is Jane Austen.",
]


def same(value, book_value):
    if not BOOK:
        return "(the book's numbers are for GPT-2 medium)"
    return "(same as the book)" if value == book_value else f"(the book has {book_value!r})"


def indent(text, spaces=6):
    return "\n".join(" " * spaces + line for line in text.split("\n"))


class Tee(io.StringIO):
    """Prints as usual and keeps a copy, so the training lines can be compared with the book's."""
    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


def recompute_in_backward(model):
    """Gradient checkpointing. Normally every block keeps all its in-between results for the
    backward pass, and for GPT-2 medium that's gigabytes. Here each block keeps only its input
    and recomputes the rest during the backward pass: about a third more work, much less
    memory, and exactly the same numbers."""
    for block in model.trf_blocks:
        def forward(x, run=block.forward):
            if torch.is_grad_enabled():
                return checkpoint(run, x, use_reentrant=False, preserve_rng_state=False)
            return run(x)
        block.forward = forward


def free_gpu_cache_after_each_step(optimizer):
    """Batches have different lengths, so PyTorch keeps buffers of many sizes cached on the GPU.
    Emptying that cache after every step stops unused memory from piling up."""
    step = optimizer.step

    def step_and_free(*args, **kwargs):
        result = step(*args, **kwargs)
        torch.mps.empty_cache()
        return result
    optimizer.step = step_and_free


device = torch.device("cpu")
if "--cpu" not in sys.argv:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")

print("1. The book's instruction examples (200 KB, downloaded the first time)")
if not DATA.exists():
    urllib.request.urlretrieve(URL, DATA)
data = json.loads(DATA.read_text(encoding="utf-8"))
print(f"   {len(data):,} examples {same(len(data), 1100)}. Example 50, the way the model sees it:")
print(indent(format_input(data[50]) + f"\n\n### Response:\n{data[50]['output']}"))

print("\n2. Split, and batches padded to their longest example")
train_data, val_data, test_data = split_data(data)
sizes = (len(train_data), len(val_data), len(test_data))
print(f"   {sizes[0]} train, {sizes[1]} validation, {sizes[2]} test {same(sizes, (935, 55, 110))}")
tokenizer = load_tokenizer()
collate = functools.partial(custom_collate_fn, device=device, allowed_max_length=1024)
torch.manual_seed(123)
train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=8, collate_fn=collate,
                          shuffle=True, drop_last=True, num_workers=0)
val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=8, collate_fn=collate,
                        shuffle=False, drop_last=False, num_workers=0)
test_loader = DataLoader(InstructionDataset(test_data, tokenizer), batch_size=8, collate_fn=collate,
                         shuffle=False, drop_last=False, num_workers=0)
lengths = []
for inputs, targets in train_loader:
    lengths.append(inputs.shape[1])
print(f"   {len(lengths)} training batches of 8, padded to {lengths[:8]} ... tokens")
print("   " + ("all 116 lengths are the same as the book's" if lengths == BOOK_LENGTHS
               else "the lengths differ from the book's"))
row_in, row_out = inputs[0].tolist(), targets[0].tolist()
print(f"   the last batch's first example: {row_in.count(PAD_ID)} x {PAD_ID} at the end of its inputs,")
print(f"   and its targets end with one {PAD_ID} and then {row_out.count(-100)} x -100, which the loss skips")

name = "GPT-2 medium" if BOOK else "GPT-2 small"
print(f"\n3. {name} with OpenAI's weights" + (" (about 1.5 GB the first time)" if BOOK else ""))
model, _ = load_openai_gpt2(REPO)
n_params = sum(p.numel() for p in model.parameters())
print(f"   {n_params:,} parameters, and this time every one of them learns")

print("\n4. Before fine-tuning")
torch.manual_seed(123)
print(indent(format_input(val_data[0])))
reply = answer(model, tokenizer, val_data[0], "cpu", max_new_tokens=35)
print("   GPT-2's answer:")
print(indent(reply))
print(f"   {same(reply, BOOK_BEFORE)}")
print("   It just keeps writing text that looks like the prompt.")
model.to(device)
gc.collect()
torch.manual_seed(123)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
print(f"   loss on 5 batches: train {train_loss:.3f}, validation {val_loss:.3f}   (book: 3.826, 3.762)")

print(f"\n5. Fine-tuning on {device}: 2 epochs, AdamW, learning rate 5e-5 (the book's settings)")
recompute_in_backward(model)
print("   To fit in memory, each block recomputes its in-between results during the backward pass")
print("   instead of storing them (gradient checkpointing): the same numbers, about a third slower.")
if device.type == "mps":
    torch.mps.empty_cache()
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
if device.type == "mps":
    free_gpu_cache_after_each_step(optimizer)
with contextlib.redirect_stdout(Tee()) as log:
    train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs=2, eval_freq=5,
                       eval_iter=5, start_context=format_input(val_data[0]), tokenizer=tokenizer)
print(f"   done in {(time.time() - start) / 60:.2f} minutes (the book: 3.35 on a Mac GPU, without checkpointing)")
printed = log.getvalue().split("\n")
ep_lines = [line for line in printed if line.startswith("Ep ")]
samples = [line for line in printed if line.startswith("Below is")]
if BOOK:
    same_lines = sum(a == b for a, b in zip(ep_lines, BOOK_EP_LINES))
    print(f"   {same_lines} of the book's {len(BOOK_EP_LINES)} progress lines are the same as yours, and the"
          f" 2 samples after the epochs are {'the same' if samples == BOOK_SAMPLES else 'different'}")
del optimizer
gc.collect()
if device.type == "mps":
    torch.mps.empty_cache()           # give the optimizer's memory back to your Mac

print("\n6. Questions it never trained on: the first 3 test examples")
model.eval()
torch.manual_seed(123)
for entry, book_reply in zip(test_data[:3], BOOK_REPLIES):
    reply = answer(model, tokenizer, entry, device)
    task = entry["instruction"] + (f"  [{entry['input']}]" if entry["input"] else "")
    print(f"   {task}")
    print(f"      correct answer: {entry['output']}")
    print(f"      your model:     {indent(reply, 22).lstrip()}")
    print(f"      {same(reply, book_reply)}")

print("\n7. All 110 test answers, saved for grading (about a minute)")
start = time.time()
results = []
for i, entry in enumerate(test_data, 1):
    results.append({**entry, "model_response": answer(model, tokenizer, entry, device)})
    if i % 22 == 0:
        print(f"   {i}/110")
RESPONSES.write_text(json.dumps(results, indent=4), encoding="utf-8")
print(f"   saved to {RESPONSES.name} in {(time.time() - start) / 60:.1f} minutes")

save_finetuned(model, REPO, SAVED)
print(f"\n8. Saved your fine-tuned model to {SAVED.name} ({SAVED.stat().st_size / 1e9:.1f} GB, as 16-bit numbers)")
print("   Ask it anything:  python ask20.py 'Give three tips for staying healthy.'")
print("   Optional, the book's grading: judge20.py lets Llama 3 score all 110 answers (needs Ollama).")
