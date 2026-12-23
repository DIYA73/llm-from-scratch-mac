"""
Lesson 26: DPO, preference tuning from scratch
(Build a Large Language Model From Scratch, bonus material for chapter 7:
ch07/04_preference-tuning-with-dpo)

Your Lesson 20 model follows instructions. But most instructions can be answered well in many
ways, and people prefer some of them. Preference tuning teaches a model those preferences from
pairs of answers to the same prompt: a "chosen" one and a "rejected" one. In the book's 1,100
pairs, the rejected answer is the less polite one:

    chosen:   The correct spelling is 'Occasion.'
    rejected: The correct spelling is obviously 'Occasion.'

RLHF, the way ChatGPT was first aligned, trains a separate reward model and then the LLM with
reinforcement learning. DPO (Direct Preference Optimization, 2023) needs neither: one loss, on
the pairs directly. It compares two models: the policy (the model being trained) and the
reference (a frozen copy of where it started). The loss falls as the policy raises the chosen
answer's probability more than the reference does, and the rejected answer's less:

    loss = -log sigmoid(beta * ((log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected))))

  1-2. batches: pad the answers, and mask everything that isn't the answer   (custom_collate_fn)
  3-5. how likely a model finds an answer: the mean log-probability of its tokens   (compute_logprobs)
  6-7. the DPO loss                                                               (compute_dpo_loss)

Run the checker (no download):
    python check26.py
"""
import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson20"))
from lesson20 import PAD_ID, format_input, generate_and_print_sample  # noqa: E402  (also lessons 17, 18)


class PreferenceDataset(Dataset):
    """Each pair as token ids: the prompt alone, and the prompt followed by each of the two answers."""
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            prompt = format_input(entry)
            self.encoded_texts.append({
                "prompt": tokenizer.encode(prompt),
                "chosen": tokenizer.encode(f"{prompt}\n\n### Response:\n{entry['chosen']}"),
                "rejected": tokenizer.encode(f"{prompt}\n\n### Response:\n{entry['rejected']}"),
            })

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# ---------------------------------------------------------------------------
# Exercises 1 and 2: batches of pairs, with a mask for the answers
# ---------------------------------------------------------------------------
#
#   Like Lesson 20's batches: every sequence is padded with <|endoftext|> to the longest in the
#   batch (plus one). New is a mask per sequence, True where a token belongs to the answer. The
#   DPO loss compares the two answers, so it must only look at the answer's tokens:
#   1. not the padding, which starts right after the sequence's own tokens;
#   2. not the prompt either: its tokens, plus the 2 newline tokens that come before
#      "### Response:" (the mask keeps "### Response:" and the answer itself).

def custom_collate_fn(batch, pad_token_id=PAD_ID, allowed_max_length=None, mask_prompt_tokens=True,
                      device="cpu"):
    max_length = max(len(item[key]) + 1 for item in batch for key in ("chosen", "rejected"))
    out = {"prompt": [], "chosen": [], "rejected": [], "chosen_mask": [], "rejected_mask": []}
    for item in batch:
        prompt = torch.tensor(item["prompt"])
        out["prompt"].append(prompt)
        for key in ("chosen", "rejected"):
            sequence = item[key]
            padded = sequence + [pad_token_id] * (max_length - len(sequence))
            mask = torch.ones(len(padded)).bool()
            mask[len(sequence):] = False
            if mask_prompt_tokens:
                mask[:prompt.shape[0] + 2] = False
            out[key].append(torch.tensor(padded))
            out[f"{key}_mask"].append(mask)
    for key in ("chosen", "rejected", "chosen_mask", "rejected_mask"):
        stacked = torch.stack(out[key])
        if allowed_max_length is not None:
            stacked = stacked[:, :allowed_max_length]
        out[key] = stacked.to(device)
    if "ref_chosen" in batch[0]:                  # the reference model's log-probs, computed once
        for key in ("ref_chosen", "ref_rejected"):
            out[key] = torch.tensor([item[key] for item in batch], device=device)
    return out


# ---------------------------------------------------------------------------
# Exercises 3, 4 and 5: how likely does a model find an answer?
# ---------------------------------------------------------------------------
#
#   The model scores every possible next token at every position. For a known text, read off
#   the log-probability it gave each token that really came next, and average them over the
#   answer's tokens. Higher (closer to 0) means the model finds the answer more likely.
#   3. The scores at position t are for the token at t + 1, so labels drop their first token
#      and the logits drop their last position: then position t of each lines up.
#   4. torch.gather picks, at every position, the log-probability of that position's label. Its
#      index needs the same number of dims as log_probs: labels with a last dim of size 1.
#   5. Masked tokens count 0 in the sum; divide by how many answer tokens each row has.

def compute_logprobs(logits, labels, selection_mask=None):
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1)                 # (batch, tokens, vocabulary)
    selected_log_probs = torch.gather(input=log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    if selection_mask is not None:
        mask = selection_mask[:, 1:].clone()
        selected_log_probs = selected_log_probs * mask
        return selected_log_probs.sum(-1) / mask.sum(-1)             # one number per sequence
    return selected_log_probs.mean(-1)


# ---------------------------------------------------------------------------
# Exercises 6 and 7: the DPO loss
# ---------------------------------------------------------------------------
#
#   A log-ratio says how much more a model prefers the chosen answer than the rejected one
#   (log a - log b = log(a / b)). DPO wants the policy's to grow beyond the reference's:
#   6. logits: the policy's log-ratio minus the reference's. 0 at the start, when they're equal.
#   7. losses: -log sigmoid(beta * logits), with F.logsigmoid. At logits 0 that's log 2 = 0.693,
#      and it falls toward 0 as the policy pulls ahead of the reference. beta (0.1) sets how hard
#      it pulls: a bigger beta lowers the loss sooner, so the policy stays closer to the reference.
#   The rewards are how far each answer's log-probability moved from the reference's: chosen
#   should go up, rejected down. Their difference is the "reward margin".

def compute_dpo_loss(model_chosen_logprobs, model_rejected_logprobs, reference_chosen_logprobs,
                     reference_rejected_logprobs, beta=0.1):
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_logratios - reference_logratios
    losses = -F.logsigmoid(beta * logits)
    chosen_rewards = (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = (model_rejected_logprobs - reference_rejected_logprobs).detach()
    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


# ---------------------------------------------------------------------------
# Given: the loss on a batch and on a loader, and the book's training loop
# ---------------------------------------------------------------------------

def compute_dpo_loss_batch(batch, policy_model, reference_model, beta):
    policy_chosen = compute_logprobs(policy_model(batch["chosen"]), batch["chosen"], batch["chosen_mask"])
    policy_rejected = compute_logprobs(policy_model(batch["rejected"]), batch["rejected"], batch["rejected_mask"])
    if "ref_chosen" in batch:                     # computed once, before training (add_reference_logprobs)
        ref_chosen, ref_rejected = batch["ref_chosen"], batch["ref_rejected"]
    else:
        with torch.no_grad():
            ref_chosen = compute_logprobs(reference_model(batch["chosen"]), batch["chosen"], batch["chosen_mask"])
            ref_rejected = compute_logprobs(reference_model(batch["rejected"]), batch["rejected"],
                                            batch["rejected_mask"])
    return compute_dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)


def compute_dpo_loss_loader(data_loader, policy_model, reference_model, beta, num_batches=None):
    total_loss, total_chosen, total_rejected = 0.0, 0.0, 0.0
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, batch in enumerate(data_loader):
        if i >= num_batches:
            break
        loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(batch, policy_model, reference_model, beta)
        total_loss += loss.item()
        total_chosen += chosen_rewards.item()
        total_rejected += rejected_rewards.item()
    return total_loss / num_batches, total_chosen / num_batches, total_rejected / num_batches


def evaluate_dpo_loss_loader(policy_model, reference_model, train_loader, val_loader, beta, eval_iter):
    policy_model.eval()
    with torch.no_grad():
        train = compute_dpo_loss_loader(train_loader, policy_model, reference_model, beta, eval_iter)
        val = compute_dpo_loss_loader(val_loader, policy_model, reference_model, beta, eval_iter)
    policy_model.train()
    return {"train_loss": train[0], "train_chosen_reward": train[1], "train_rejected_reward": train[2],
            "val_loss": val[0], "val_chosen_reward": val[1], "val_rejected_reward": val[2]}


def train_model_dpo_simple(policy_model, reference_model, train_loader, val_loader, optimizer, num_epochs,
                           beta, eval_freq, eval_iter, start_context, tokenizer):
    """The book's loop: Lesson 20's, with the DPO loss, and the reward margins printed too."""
    tracking = {"train_losses": [], "val_losses": [], "train_margins": [], "val_margins": [], "tokens_seen": []}
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        policy_model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(batch, policy_model, reference_model,
                                                                            beta)
            loss.backward()
            optimizer.step()
            tokens_seen += batch["chosen"].numel()
            global_step += 1
            if global_step % eval_freq == 0:
                res = evaluate_dpo_loss_loader(policy_model, reference_model, train_loader, val_loader, beta,
                                               eval_iter)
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
        generate_and_print_sample(policy_model, tokenizer, batch["chosen"].device, start_context)
    return tracking


def add_reference_logprobs(dataset, reference_model, device, batch_size=8):
    """The reference model never changes, so its log-probabilities for every pair can be worked out
    once, before training. Then training needs no second copy of GPT-2 medium in memory, and
    half the forward passes. (With dropout off, the numbers are the same as computing them
    batch by batch, as the book does.)"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=partial(custom_collate_fn, device=device, allowed_max_length=1024))
    reference_model.eval()
    chosen, rejected = [], []
    with torch.no_grad():
        for batch in loader:
            chosen += compute_logprobs(reference_model(batch["chosen"]), batch["chosen"],
                                       batch["chosen_mask"]).tolist()
            rejected += compute_logprobs(reference_model(batch["rejected"]), batch["rejected"],
                                         batch["rejected_mask"]).tolist()
    for item, c, r in zip(dataset.encoded_texts, chosen, rejected):
        item["ref_chosen"], item["ref_rejected"] = c, r


def recompute_in_backward(model):
    """Gradient checkpointing, as in Lesson 20: each block keeps only its input and recomputes the
    rest during the backward pass. About a third more work, much less memory, the same numbers."""
    for block in model.trf_blocks:
        def forward(x, run=block.forward):
            if torch.is_grad_enabled():
                return checkpoint(run, x, use_reentrant=False, preserve_rng_state=False)
            return run(x)
        block.forward = forward


def free_gpu_cache_after_each_step(optimizer):
    """Batches have different lengths, so the GPU keeps buffers of many sizes cached. Emptying the
    cache after every step stops unused memory from piling up (as in Lesson 20)."""
    step = optimizer.step

    def step_and_free(*args, **kwargs):
        result = step(*args, **kwargs)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return result
    optimizer.step = step_and_free
