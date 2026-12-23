"""
Lesson 20: Teach GPT-2 to follow instructions
(Build a Large Language Model From Scratch, chapter 7)

GPT-2 only continues text: in Lesson 19 it answered a question by repeating it.
Assistants like ChatGPT are made by fine-tuning on examples of instructions and
good answers. That is instruction fine-tuning, and it is what you build here:

  1. the prompt format                              (format_input)
  2. split the examples and turn them into ids      (split_data, InstructionDataset)
  3. batches with padding that the loss ignores     (custom_collate_fn)
  4. the loss over every token                      (calc_loss_batch)
  5. answer, and stop when the answer is finished   (generate, extract_response)

The data is the book's 1,100 instruction examples. This time all of GPT-2 medium's
355 million parameters learn, not just the last block.

Run the checker:
    python check20.py
"""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson18"))
from lesson18 import GPT2_SMALL, GPTModel, load_weights_into_gpt  # noqa: E402
from lesson17 import generate_text_simple  # noqa: E402  (importing lesson18 put lesson17 on the path)

# The book uses GPT-2 medium with dropout off. GPT-2 small is the lighter fallback.
MODELS = {
    "openai-community/gpt2-medium": {**GPT2_SMALL, "emb_dim": 1024, "n_layers": 24, "n_heads": 16,
                                     "drop_rate": 0.0},
    "openai-community/gpt2": {**GPT2_SMALL, "drop_rate": 0.0},
}
PAD_ID = 50256          # <|endoftext|>: ends every answer, and pads short examples
IGNORE_INDEX = -100     # a target of -100 adds nothing to the loss


# ---------------------------------------------------------------------------
# Exercise 1: the prompt format
# ---------------------------------------------------------------------------
#
#   Every example is a dict with "instruction", "input" (often empty) and "output".
#   The book writes them in the Alpaca format:
#
#       Below is an instruction that describes a task. Write a response that
#       appropriately completes the request.
#
#       ### Instruction:
#       Identify the correct spelling of the following word.
#
#       ### Input:                      <- only when "input" isn't empty
#       Ocassion
#
#       ### Response:                   <- InstructionDataset adds this part
#       The correct spelling is 'Occasion.'
#
#   The fixed headers show the model where the task ends and its answer begins.

def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"     # answer: the task itself
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""     # answer: only when there is an input
    return instruction_text + input_text


# ---------------------------------------------------------------------------
# Exercise 2: split the examples and turn them into token ids
# ---------------------------------------------------------------------------
#
#   No shuffling here: the first 85% train, the next 10% test, and the last 5%
#   validation. 1,100 examples -> 935 train, 110 test, 55 validation.

def split_data(data):
    """Returns (train, val, test)."""
    train_portion = int(len(data) * 0.85)     # answer: 85% for training
    test_portion = int(len(data) * 0.1)
    train = data[:train_portion]
    test = data[train_portion:train_portion + test_portion]     # answer: the next 10%
    val = data[train_portion + test_portion:]
    return train, val, test


class InstructionDataset(Dataset):
    """Every example as token ids: the prompt, then '### Response:' and the answer."""
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            response_text = f"\n\n### Response:\n{entry['output']}"     # answer: the good answer
            full_text = format_input(entry) + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))     # answer: prompt + response

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# ---------------------------------------------------------------------------
# Exercise 3: batches, padding, and targets the loss ignores
# ---------------------------------------------------------------------------
#
#   Examples have different lengths, so every batch is padded to its longest one.
#   For each example:
#     1. add one <|endoftext|> (PAD_ID), so the model learns to say "my answer is done"
#     2. pad with PAD_ID up to the batch's length
#     3. inputs = every token but the last; targets = moved one step (the next token)
#     4. every padding target after the first becomes -100. cross_entropy skips -100,
#        so the model isn't trained to predict padding.
#
#   The book's example: [0, 1, 2, 3, 4], [5, 6] and [7, 8, 9] give
#       inputs  [[0, 1, 2, 3, 4],              targets [[1, 2, 3, 4, 50256],
#                [5, 6, 50256, 50256, 50256],           [6, 50256, -100, -100, -100],
#                [7, 8, 9, 50256, 50256]]               [8, 9, 50256, -100, -100]]

def custom_collate_fn(batch, pad_token_id=PAD_ID, ignore_index=IGNORE_INDEX,
                      allowed_max_length=None, device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)     # answer: room for one <|endoftext|>
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item + [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])     # answer: all but the last token
        targets = torch.tensor(padded[1:])     # answer: shifted one step
        indices = torch.nonzero(targets == pad_token_id).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index     # answer: keep the first <|endoftext|>
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


# ---------------------------------------------------------------------------
# Exercise 4: the loss over every token
# ---------------------------------------------------------------------------
#
#   As in Lesson 15 (and unlike Lesson 19's spam head), every position predicts its
#   next token. cross_entropy wants 2-D scores (positions, vocab) and 1-D targets, so
#   we flatten the batch and token dimensions together. Targets of -100 are skipped:
#   that's cross_entropy's default ignore_index.

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())     # answer: (positions, vocab) and (positions,)


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Given: the average loss over the first num_batches batches (all of them if None)."""
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total / num_batches


# ---------------------------------------------------------------------------
# Exercise 5: answer, and stop when the answer is finished
# ---------------------------------------------------------------------------
#
#   generate is Lesson 15's greedy loop with one addition: when the model picks
#   eos_id (<|endoftext|>), its answer is finished, so we stop.
#   The decoded text still starts with the prompt: extract_response cuts that off
#   and drops the "### Response:" header.

def generate(model, idx, max_new_tokens, context_size, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if idx_next == eos_id:     # answer: the answer is finished
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def extract_response(generated_text, input_text):
    return generated_text[len(input_text):].replace("### Response:", "").strip()


# ---------------------------------------------------------------------------
# Given: the book's training loop (chapter 5's train_model_simple)
# ---------------------------------------------------------------------------

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """After every epoch: what the model writes for one prompt (greedy, 50 tokens)."""
    model.eval()
    encoded = torch.tensor([tokenizer.encode(start_context)], device=device)
    with torch.no_grad():
        token_ids = generate_text_simple(model, encoded, 50, model.pos_emb.weight.shape[0])
    text = tokenizer.decode(token_ids[0].tolist(), clean_up_tokenization_spaces=False)
    print(text.replace("\n", " "))
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen


# ---------------------------------------------------------------------------
# Given: asking the model, loading GPT-2, saving and loading your fine-tuned model
# ---------------------------------------------------------------------------

def answer(model, tokenizer, entry, device, max_new_tokens=256):
    """The model's response to one example, the book's way (greedy, stops at <|endoftext|>)."""
    input_text = format_input(entry)
    idx = torch.tensor([tokenizer.encode(input_text)], device=device)
    out = generate(model, idx, max_new_tokens, model.pos_emb.weight.shape[0], eos_id=PAD_ID)
    text = tokenizer.decode(out[0].tolist(), clean_up_tokenization_spaces=False)
    return extract_response(text, input_text)


def load_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")   # all GPT-2 sizes share it
    tokenizer.model_max_length = 1_000_000     # the collate function cuts long examples itself
    return tokenizer


def load_openai_gpt2(repo):
    """OpenAI's GPT-2 weights from Hugging Face (GPT-2 medium is about 1.5 GB, downloaded once)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(repo, "model.safetensors")
    params = {name.removeprefix("transformer."): t for name, t in load_file(path).items()}
    model = GPTModel(MODELS[repo])
    load_weights_into_gpt(model, params)
    model.eval()
    return model, load_tokenizer()


def save_finetuned(model, repo, path):
    """Every parameter, stored as 16-bit floats: half the size of 32-bit."""
    params = {name: p.detach().to("cpu", torch.float16) for name, p in model.named_parameters()}
    torch.save({"repo": repo, "params": params}, path)


def load_finetuned(path, device="cpu"):
    saved = torch.load(path, weights_only=True)
    model = GPTModel(MODELS[saved["repo"]])
    missing, unexpected = model.load_state_dict(saved["params"], strict=False)
    assert not unexpected and all(name.endswith(".mask") for name in missing), (missing, unexpected)
    model.to(device).eval()
    return model, load_tokenizer()
