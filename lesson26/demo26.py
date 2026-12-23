"""Lesson 26 demo: DPO on your Lesson 20 model, the book's way.

Run it once check26.py says 5/5:
    python demo26.py          on your Mac's GPU (about 10 minutes)
    add --cpu to use the CPU instead (much slower)
It downloads the book's 1,100 preference pairs (387 KB) once, and starts from the model you
fine-tuned in Lesson 20 (lesson20/gpt2-medium-sft.pth). Training needs about 7 GB of
memory: quit the apps you don't need first.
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
from torch.utils.data import DataLoader

from lesson26 import (PreferenceDataset, add_reference_logprobs, compute_dpo_loss, compute_logprobs,
                      custom_collate_fn, evaluate_dpo_loss_loader, recompute_in_backward)
from lesson20 import (answer, format_input, generate_and_print_sample, load_finetuned, load_tokenizer,
                      save_finetuned, split_data)

HERE = Path(__file__).resolve().parent
DATA = HERE / "instruction-data-with-preference.json"
URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/04_preference-tuning-with-dpo/"
       "instruction-data-with-preference.json")
LESSON20 = HERE.parent / "lesson20"
SFT = next((p for p in (LESSON20 / "gpt2-medium-sft.pth", LESSON20 / "gpt2-small-sft.pth") if p.exists()), None)
DPO = HERE / ("gpt2-small-dpo.pth" if SFT and "small" in SFT.name else "gpt2-medium-dpo.pth")

BOOK_LENGTHS = [
    77, 81, 94, 75, 75, 76, 99, 71, 67, 88, 65, 79, 80, 97, 71, 89, 75, 69, 84, 79, 101, 87, 73, 69, 80, 68, 73,
    71, 91, 78, 78, 71, 84, 92, 71, 66, 73, 73, 78, 66, 76, 100, 77, 92, 93, 115, 81, 95, 81, 94, 70, 89, 90, 70,
    85, 65, 76, 72, 84, 84, 65, 63, 74, 79, 93, 71, 99, 81, 77, 74, 75, 73, 87, 80, 75, 81, 86, 71, 63, 82, 68,
    76, 68, 97, 72, 85, 67, 85, 87, 76, 74, 92, 85, 72, 93, 82, 76, 93, 80, 87, 69, 90, 99, 104, 101, 98, 79, 71,
    76, 79, 79, 67, 84, 78, 85, 70,
]
BOOK_LOG = """
Ep 1 (Step 000000): Train loss 0.692, Val loss 0.693, Train reward margins 0.014, Val reward margins 0.006
Ep 1 (Step 000005): Train loss 0.691, Val loss 0.692, Train reward margins 0.040, Val reward margins 0.030
Ep 1 (Step 000010): Train loss 0.688, Val loss 0.690, Train reward margins 0.108, Val reward margins 0.060
Ep 1 (Step 000015): Train loss 0.682, Val loss 0.688, Train reward margins 0.228, Val reward margins 0.100
Ep 1 (Step 000020): Train loss 0.682, Val loss 0.685, Train reward margins 0.235, Val reward margins 0.155
Ep 1 (Step 000025): Train loss 0.674, Val loss 0.682, Train reward margins 0.396, Val reward margins 0.234
Ep 1 (Step 000030): Train loss 0.677, Val loss 0.677, Train reward margins 0.328, Val reward margins 0.341
Ep 1 (Step 000035): Train loss 0.668, Val loss 0.672, Train reward margins 0.529, Val reward margins 0.435
Ep 1 (Step 000040): Train loss 0.675, Val loss 0.667, Train reward margins 0.405, Val reward margins 0.544
Ep 1 (Step 000045): Train loss 0.651, Val loss 0.662, Train reward margins 0.904, Val reward margins 0.675
Ep 1 (Step 000050): Train loss 0.657, Val loss 0.657, Train reward margins 0.809, Val reward margins 0.800
Ep 1 (Step 000055): Train loss 0.645, Val loss 0.653, Train reward margins 1.064, Val reward margins 0.885
Ep 1 (Step 000060): Train loss 0.655, Val loss 0.649, Train reward margins 0.845, Val reward margins 0.981
Ep 1 (Step 000065): Train loss 0.629, Val loss 0.645, Train reward margins 1.452, Val reward margins 1.070
Ep 1 (Step 000070): Train loss 0.616, Val loss 0.641, Train reward margins 1.798, Val reward margins 1.179
Ep 1 (Step 000075): Train loss 0.612, Val loss 0.637, Train reward margins 1.886, Val reward margins 1.287
Ep 1 (Step 000080): Train loss 0.585, Val loss 0.633, Train reward margins 2.550, Val reward margins 1.373
Ep 1 (Step 000085): Train loss 0.605, Val loss 0.629, Train reward margins 2.059, Val reward margins 1.466
Ep 1 (Step 000090): Train loss 0.649, Val loss 0.625, Train reward margins 1.029, Val reward margins 1.576
Ep 1 (Step 000095): Train loss 0.593, Val loss 0.622, Train reward margins 2.331, Val reward margins 1.661
Ep 1 (Step 000100): Train loss 0.588, Val loss 0.619, Train reward margins 2.477, Val reward margins 1.735
Ep 1 (Step 000105): Train loss 0.574, Val loss 0.617, Train reward margins 2.938, Val reward margins 1.798
Ep 1 (Step 000110): Train loss 0.598, Val loss 0.613, Train reward margins 2.273, Val reward margins 1.896
Ep 1 (Step 000115): Train loss 0.606, Val loss 0.610, Train reward margins 2.008, Val reward margins 1.975
""".strip().split("\n")
BOOK_REFERENCE = ["The meal is cooked everyday by the chef.", "Dance is a verb.", "The book is a book.",
                  "The car is as fast as a bullet.", "The type of cloud associated with thunderstorms is a cumulus cloud.",
                  "The author of 'Pride and Prejudice' is Jane Austen."]
BOOK_DPO = ["The meal was prepared by the chef.", "The input 'Dance' could be classified as a verb.",
            "The book would be of great interest.", "The car would be very fast.",
            "The type of cloud typically associated with thunderstorms is a cumulus.",
            "The author of 'Pride and Prejudice' is Jane Austen."]


class Tee(io.StringIO):
    """Prints as usual and keeps a copy, so the training lines can be compared with the book's."""
    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


def same(value, book_value):
    return "(same as the book)" if value == book_value else f"(the book has {book_value!r})"


def free(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Two memory savers for training on a 16 GB Mac. Both give the same numbers as the book's loop.
# ---------------------------------------------------------------------------

def dpo_loss_one_pass(batch, model, beta):
    """compute_dpo_loss_batch with one change: the chosen and the rejected answers go through the model
    together, as one batch of 16 rows instead of two batches of 8. After two separate passes, the
    backward pass works through the rejected answers first and keeps their gradient for every
    parameter (1.6 GB) until the chosen answers' gradients arrive. After one pass, each gradient is
    worked out once."""
    n = batch["chosen"].shape[0]
    both = torch.cat([batch["chosen"], batch["rejected"]])
    masks = torch.cat([batch["chosen_mask"], batch["rejected_mask"]])
    logprobs = compute_logprobs(model(both), both, masks)
    return compute_dpo_loss(logprobs[:n], logprobs[n:], batch["ref_chosen"], batch["ref_rejected"], beta)


def adamw_during_backward(model, lr, weight_decay):
    """One AdamW per parameter, run inside loss.backward() as soon as that parameter's gradient is ready,
    and the gradient freed right after (PyTorch's register_post_accumulate_grad_hook). AdamW treats every
    number on its own, so the updates are the same as optimizer.step() after loss.backward(), but the
    gradients of all the parameters never sit in memory together. Returns a function that takes the
    hooks off again and frees AdamW's memory."""
    optimizers = {p: torch.optim.AdamW([p], lr=lr, weight_decay=weight_decay) for p in model.parameters()}

    def update(p):
        optimizers[p].step()
        p.grad = None

    handles = [p.register_post_accumulate_grad_hook(update) for p in model.parameters()]

    def remove():
        for handle in handles:
            handle.remove()
        optimizers.clear()
    return remove


GPU_MEMORY = []          # GB the GPU held at the end of each training step, before its cache is emptied
STEPS_DONE = 0


def after_step(device):
    global STEPS_DONE
    STEPS_DONE += 1
    if device.type == "mps":
        GPU_MEMORY.append(torch.mps.driver_allocated_memory() / 1e9)
        torch.mps.empty_cache()


def train_dpo(model, train_loader, val_loader, num_epochs, beta, eval_freq, eval_iter, start_context, tokenizer):
    """Your train_model_dpo_simple (the book's loop) with the two memory savers: the same batches, the
    same progress lines. There is no optimizer.step(): AdamW runs inside loss.backward()."""
    tracking = {"train_losses": [], "val_losses": [], "train_margins": [], "val_margins": [], "tokens_seen": []}
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
            loss = dpo_loss_one_pass(batch, model, beta)[0]
            loss.backward()
            after_step(batch["chosen"].device)
            tokens_seen += batch["chosen"].numel()
            global_step += 1
            if global_step % eval_freq == 0:
                res = evaluate_dpo_loss_loader(model, None, train_loader, val_loader, beta, eval_iter)
                train_margin = res["train_chosen_reward"] - res["train_rejected_reward"]
                val_margin = res["val_chosen_reward"] - res["val_rejected_reward"]
                tracking["train_losses"].append(res["train_loss"])
                tracking["val_losses"].append(res["val_loss"])
                tracking["train_margins"].append(train_margin)
                tracking["val_margins"].append(val_margin)
                tracking["tokens_seen"].append(tokens_seen)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {res['train_loss']:.3f}, Val loss {res['val_loss']:.3f}, "
                      f"Train reward margins {train_margin:.3f}, Val reward margins {val_margin:.3f}")
        generate_and_print_sample(model, tokenizer, batch["chosen"].device, start_context)
    return tracking


def out_of_memory(error, total_steps):
    print(f"\n   Your Mac's GPU ran out of memory in step {STEPS_DONE + 1} of {total_steps}:")
    print(f"   {str(error).strip().splitlines()[0].split('. ')[0]}")
    if GPU_MEMORY:
        print(f"   GPU memory at the end of each step: {GPU_MEMORY[0]:.1f} GB after the first, at most"
              f" {max(GPU_MEMORY):.1f} GB, {GPU_MEMORY[-1]:.1f} GB after the last one")
    print("   Training needs about 7 GB of your Mac's 16 GB. Quit the apps you don't need (web browsers most of")
    print("   all: Activity Monitor > Memory shows what uses the most), then run demo26.py again.")
    raise SystemExit(1)


def logprobs_of(model, dataset, device):
    """The model's mean log-probability of every chosen and rejected answer in a dataset."""
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate)
    chosen, rejected = [], []
    with torch.no_grad():
        for batch in loader:
            chosen += compute_logprobs(model(batch["chosen"]), batch["chosen"], batch["chosen_mask"]).tolist()
            rejected += compute_logprobs(model(batch["rejected"]), batch["rejected"], batch["rejected_mask"]).tolist()
    return chosen, rejected


if SFT is None:
    raise SystemExit("No Lesson 20 model found: run lesson20/demo20.py first, it trains and saves it.")
device = torch.device("cpu")
if "--cpu" not in sys.argv:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")

print("1. The book's preference pairs (387 KB, downloaded the first time)")
if not DATA.exists():
    urllib.request.urlretrieve(URL, DATA)
data = json.loads(DATA.read_text(encoding="utf-8"))
print(f"   {len(data):,} pairs {same(len(data), 1100)}. Two of them:")
for entry in (data[50], data[999]):
    print(f"      {entry['instruction']}" + (f"  [{entry['input']}]" if entry["input"] else ""))
    print(f"         chosen:   {entry['chosen']}")
    print(f"         rejected: {entry['rejected']}")
train_data, val_data, test_data = split_data(data)
sizes = (len(train_data), len(val_data), len(test_data))
print(f"   {sizes[0]} train, {sizes[1]} validation, {sizes[2]} test {same(sizes, (935, 55, 110))}")

print("\n2. Batches: answers padded, and a mask that keeps only the answer")
tokenizer = load_tokenizer()
collate = functools.partial(custom_collate_fn, device=device, allowed_max_length=1024)
example = custom_collate_fn([PreferenceDataset(data[:2], tokenizer)[i] for i in range(2)])
kept = example["chosen_mask"][0].nonzero().flatten().tolist()
print(f"   the book's first example: {example['chosen'].shape[1]} tokens, and the mask keeps tokens {kept[0]} to"
      f" {kept[-1]} {same((example['chosen'].shape[1], kept[0], kept[-1]), (81, 50, 73))}")
text = tokenizer.decode(example["chosen"][0][example["chosen_mask"][0]].tolist())
print(f"   what the mask keeps: {text!r}")
train_dataset = PreferenceDataset(train_data, tokenizer)
val_dataset = PreferenceDataset(val_data, tokenizer)
test_dataset = PreferenceDataset(test_data, tokenizer)
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, collate_fn=collate, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, collate_fn=collate, shuffle=False)
lengths = [batch["chosen"].shape[1] for batch in train_loader]
print(f"   {len(lengths)} training batches of 8 pairs, padded to {lengths[:8]} ... tokens:"
      f" {'all the same as the book' if lengths == BOOK_LENGTHS else 'not the same as the book'}")

print(f"\n3. Your Lesson 20 model ({SFT.name}) is the policy, and the reference")
model, _ = load_finetuned(SFT, device)
repo = "openai-community/gpt2" if "small" in SFT.name else "openai-community/gpt2-medium"
start = time.time()
for dataset in (train_dataset, val_dataset, test_dataset):
    add_reference_logprobs(dataset, model, device)
print(f"   the reference's log-probabilities of all {len(data):,} pairs, worked out once: {time.time() - start:.0f} s.")
print("   So training needs no second copy of the model in memory, and half the forward passes.")
torch.manual_seed(123)
res = evaluate_dpo_loss_loader(model, None, train_loader, val_loader, beta=0.1, eval_iter=5)
margins = (res["train_chosen_reward"] - res["train_rejected_reward"], res["val_chosen_reward"] - res["val_rejected_reward"])
print(f"   before training: loss {res['train_loss']:.4f} (train), {res['val_loss']:.4f} (validation), reward margins"
      f" {abs(margins[0]):.3f} and {abs(margins[1]):.3f}   (book: 0.6931 and 0.6931, margins 0.0)")
print("   The policy is still the reference, so the loss is log 2: a coin flip.")

print(f"\n4. DPO on {device}: 1 epoch, AdamW, learning rate 5e-6, beta 0.1 (the book's settings)")
print("   To fit in memory: gradient checkpointing (as in Lesson 20), the chosen and rejected answers through")
print("   the model as one batch, and AdamW run inside the backward pass. About 10 minutes.")
recompute_in_backward(model)
free(device)
start = time.time()
torch.manual_seed(123)
remove_adamw = adamw_during_backward(model, lr=5e-6, weight_decay=0.01)
try:
    with contextlib.redirect_stdout(Tee()) as log:
        tracking = train_dpo(model, train_loader, val_loader, num_epochs=1, beta=0.1, eval_freq=5, eval_iter=5,
                             start_context=format_input(val_data[2]), tokenizer=tokenizer)
except RuntimeError as error:
    if "memory" not in str(error).lower():
        raise
    out_of_memory(error, len(train_loader))
print(f"   done in {(time.time() - start) / 60:.2f} minutes (the book: 5.23 on a Mac GPU)")
if GPU_MEMORY:
    limit = getattr(torch.mps, "recommended_max_memory", lambda: 0)() / 1e9
    print(f"   the GPU held at most {max(GPU_MEMORY):.1f} GB at the end of a step"
          + (f" (Apple's recommended limit on your Mac: {limit:.1f} GB)" if limit else ""))
lines = [line for line in log.getvalue().split("\n") if line.startswith("Ep ")]
print(f"   {sum(a == b for a, b in zip(lines, BOOK_LOG))} of the book's {len(BOOK_LOG)} progress lines are the same as"
      " yours (it starts from your Lesson 20 model, not the book's)")
print(f"   the book's last line: {BOOK_LOG[-1]}")
print(f"   yours: loss {tracking['val_losses'][0]:.3f} -> {tracking['val_losses'][-1]:.3f} and reward margin"
      f" {tracking['val_margins'][0]:.3f} -> {tracking['val_margins'][-1]:.3f} on the validation pairs")
remove_adamw()
free(device)

print("\n5. Before and after DPO, on prompts it never trained on")
model.eval()
reference, _ = load_finetuned(SFT, device)
entries = val_data[:3] + test_data[:3]
for entry, book_reference, book_dpo in zip(entries, BOOK_REFERENCE, BOOK_DPO):
    before = answer(reference, tokenizer, entry, device)
    after = answer(model, tokenizer, entry, device)
    print("   " + entry["instruction"] + (f"  [{entry['input']}]" if entry["input"] else ""))
    print(f"      correct answer:  {entry['output']}")
    print(f"      Lesson 20:       {before}   {same(before, book_reference)}")
    print(f"      after DPO:       {after}   {same(after, book_dpo)}")
del reference
free(device)

print("\n6. Which answer of each pair does the model find more likely? The 110 test pairs")
items = test_dataset.encoded_texts
policy_chosen, policy_rejected = logprobs_of(model, test_dataset, device)
sft_wins = sum(item["ref_chosen"] > item["ref_rejected"] for item in items)
dpo_wins = sum(c > r for c, r in zip(policy_chosen, policy_rejected))
moved = [(c - item["ref_chosen"]) - (r - item["ref_rejected"]) for item, c, r in zip(items, policy_chosen, policy_rejected)]
print(f"   Lesson 20 model: the chosen answer is the more likely one in {sft_wins} of 110")
print(f"   after DPO:       {dpo_wins} of 110")
print(f"   DPO moved toward the chosen answer, compared with the reference, in {sum(m > 0 for m in moved)} of 110"
      f" pairs (mean reward margin {sum(moved) / len(moved):.2f})")
if dpo_wins > sft_wins:
    print("   It never trained on these pairs: it learned the style, not the answers.")

save_finetuned(model, repo, DPO)
print(f"\n7. Saved your DPO model to {DPO.name} ({DPO.stat().st_size / 1e9:.1f} GB, as 16-bit numbers)")
print("   Ask both models the same thing:")
print("   python ask26.py 'Give three tips for staying healthy.'")
