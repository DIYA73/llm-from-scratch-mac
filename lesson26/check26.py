"""Checker for Lesson 26 (no download needed).  Run:  python check26.py"""
import contextlib
import copy
import math
import traceback

import torch
from torch.nn import functional as F

import lesson26 as L
import lesson17          # importing lesson26 put lessons 17, 18 and 20 on the path

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson26.py")]
    blanks = [f for f in mine if f.line and "____" in f.line]
    return (blanks or mine or frames)[-1]


def check(name, test):
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except (NameError, AttributeError) as error:
        frame = lesson_frame(error)
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson26.py"
                  f" (answers26.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson26.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {error}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


@contextlib.contextmanager
def hints(*pairs):
    """Turns an error PyTorch raises into a hint: pairs of (words in its message, hint)."""
    try:
        yield
    except (RuntimeError, IndexError) as error:
        text = str(error)
        for words, hint in pairs:
            if words in text:
                raise AssertionError(hint) from None
        raise


class LetterTokenizer:
    """One token per character, so the masks are easy to check (\\n\\n is 2 tokens, as in GPT-2)."""
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


PAIRS = [{"instruction": "Edit the following sentence for grammar.", "input": "He go to the park every day.",
          "chosen": "He goes to the park every day.", "rejected": "He goes to the stupid park every single day."},
         {"instruction": "Name a color.", "input": "", "chosen": "Blue.", "rejected": "Obviously blue."}]


# --- 1. batches and masks ---------------------------------------------------

def test_batches():
    tokenizer = LetterTokenizer()
    dataset = L.PreferenceDataset(PAIRS, tokenizer)
    batch = L.custom_collate_fn([dataset[0], dataset[1]], pad_token_id=0)
    longest = max(len(dataset[i][key]) for i in range(2) for key in ("chosen", "rejected"))
    assert tuple(batch["chosen"].shape) == (2, longest + 1), (
        f"each sequence is padded to the longest in the batch plus one: (2, {longest + 1}), got "
        f"{tuple(batch['chosen'].shape)}")
    for i in range(2):
        for key in ("chosen", "rejected"):
            item, mask = dataset[i], batch[f"{key}_mask"][i]
            kept = tokenizer.decode(batch[key][i][mask].tolist())
            want = f"### Response:\n{PAIRS[i][key]}"
            if kept == want:
                continue
            if kept.startswith("\n\n"):
                raise AssertionError("the mask still keeps the 2 newlines before ### Response: hide the prompt's "
                                     "tokens and 2 more, prompt.shape[0] + 2")
            if kept.endswith("\x00"):
                raise AssertionError("the mask keeps padding: everything from len(sequence) on is padding")
            raise AssertionError(f"the mask should keep exactly '### Response:' and the answer; yours keeps "
                                 f"{kept[:60]!r}. Padding starts at len(sequence); the prompt is "
                                 "prompt.shape[0] + 2 tokens long, with the 2 newlines")
    return "the masks keep '### Response:' and the answer, and hide the prompt and the padding"


# --- 2. log-probabilities ---------------------------------------------------

def ref_logprobs(logits, labels, mask):
    out = []
    for b in range(logits.shape[0]):
        terms = [torch.log_softmax(logits[b, t], dim=-1)[labels[b, t + 1]]
                 for t in range(logits.shape[1] - 1) if mask[b, t + 1]]
        out.append(torch.stack(terms).mean())
    return torch.stack(out)


def test_logprobs():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.randint(0, 11, (2, 6))
    mask = torch.tensor([[False, False, True, True, True, False], [False, True, True, True, True, True]])
    with hints(("same number of dimensions", "gather's index needs a last dim of size 1: labels.unsqueeze(-1)"),
               ("Size does not match", "the logits drop their last position so they line up with the labels: "
                                       "logits[:, :-1, :]"),
               ("must match", "divide each row's sum by that row's number of answer tokens: mask.sum(-1)")):
        got = L.compute_logprobs(logits, labels, mask)
    want = ref_logprobs(logits, labels, mask)
    assert got.shape == (2,), (f"one log-probability per sequence: shape (2,), got {tuple(got.shape)}. gather's index "
                               "should be labels.unsqueeze(-1), and each row is divided by mask.sum(-1)")
    if not torch.allclose(got, want, atol=1e-5):
        shifted = ref_logprobs(torch.cat([logits[:, 1:], logits[:, :1]], dim=1), labels, mask)
        if torch.allclose(got, shifted, atol=1e-5):
            raise AssertionError("the scores at position t are for token t + 1: keep positions 0 to n - 2 "
                                 "of the logits, logits[:, :-1, :]")
        raise AssertionError("each row's sum should be divided by that row's number of answer tokens: "
                             "mask.sum(-1)")
    return f"the mean log-probability of each answer's tokens: {got[0]:.3f} and {got[1]:.3f}, as worked out by hand"


# --- 3. the DPO loss ----------------------------------------------------------

def test_dpo_loss():
    level = torch.tensor([-1.2, -0.7])
    loss, chosen, rejected = L.compute_dpo_loss(level, level, level, level, beta=0.1)
    if abs(loss.item() - math.log(2)) > 1e-5:
        value = loss.item()
        hint = ("use F.logsigmoid, the log of the sigmoid, not the sigmoid itself" if abs(abs(value) - 0.5) < 1e-5
                else "the loss is minus the log-sigmoid" if value < 0 else "")
        raise AssertionError(f"with logits 0 the loss is log 2 = 0.693 (a coin flip); yours is {value:.3f}. "
                             f"losses = -F.logsigmoid(beta * logits){': ' + hint if hint else ''}")
    loss, chosen, rejected = L.compute_dpo_loss(level, level - 0.5, level, level - 0.5, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-5, (
        f"the policy and the reference agree here (both prefer the chosen answer by 0.5), so logits should be 0 "
        f"and the loss log 2 = 0.693; yours is {loss.item():.3f}. logits = model_logratios - reference_logratios")
    assert abs(chosen.item()) < 1e-6 and abs(rejected.item()) < 1e-6
    # the policy now likes the chosen answer more than the reference does (and the rejected one less)
    loss, chosen, rejected = L.compute_dpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]),
                                                torch.tensor([-1.5]), torch.tensor([-1.5]), beta=0.1)
    want = -F.logsigmoid(torch.tensor(0.1)).item()
    if abs(loss.item() - want) > 1e-5:
        value = loss.item()
        if abs(value + F.logsigmoid(torch.tensor(-0.1)).item()) < 1e-5:
            hint = "the policy's log-ratio minus the reference's, not the other way round"
        elif abs(value + F.logsigmoid(torch.tensor(1.0)).item()) < 1e-5:
            hint = "multiply the logits by beta inside the logsigmoid"
        elif value < 0:
            hint = "the loss is minus the log-sigmoid: -F.logsigmoid(beta * logits)"
        else:
            hint = "logits = model_logratios - reference_logratios, losses = -F.logsigmoid(beta * logits)"
        raise AssertionError(f"policy ahead of the reference by 1: the loss should drop to {want:.4f}, yours is "
                             f"{value:.4f}. {hint}")
    assert abs(chosen.item() - 0.5) < 1e-6 and abs(rejected.item() + 0.5) < 1e-6
    return f"log 2 = 0.693 while the policy equals the reference; {want:.3f} once it prefers the chosen answer more"


# --- 4. a batch through two models -------------------------------------------

TINY = {"vocab_size": 64, "context_length": 32, "emb_dim": 32, "n_heads": 4, "n_layers": 2,
        "drop_rate": 0.0, "qkv_bias": True}
SEP, POLITE, RUDE = 1, [3, 4, 5, 2], [6, 7, 8, 2]          # 2 ends an answer


def toy_pairs(n, seed):
    """Prompts of 5 random tokens; the chosen answer is POLITE, the rejected one RUDE."""
    g = torch.Generator().manual_seed(seed)
    pairs = []
    for _ in range(n):
        prompt = torch.randint(10, 64, (5,), generator=g).tolist()
        pairs.append({"prompt": prompt, "chosen": prompt + [SEP, SEP] + POLITE, "rejected": prompt + [SEP, SEP] + RUDE})
    return pairs


def tiny_gpt():
    torch.manual_seed(0)
    return lesson17.GPTModel(TINY).eval()


def test_batch_loss():
    assert all(results), "this needs exercises 1 to 7: first fix the ❌ above"
    policy, reference = tiny_gpt(), tiny_gpt()
    batch = L.custom_collate_fn(toy_pairs(4, 0), pad_token_id=0)
    loss, chosen, rejected = L.compute_dpo_loss_batch(batch, policy, reference, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-5, "two copies of the same model should give log 2"
    with torch.no_grad():                                   # make the policy score token 3 higher everywhere:
        w = policy.out_head.weight[POLITE[0]]               # it now likes the polite answer's first word more
        policy.final_norm.shift += 2.0 * w / w.norm()
    loss, chosen, rejected = L.compute_dpo_loss_batch(batch, policy, reference, beta=0.1)
    assert loss.item() < math.log(2) and chosen.item() > 0 > rejected.item(), (
        f"a policy that prefers the polite answer should have a loss below 0.693, a positive chosen reward and a "
        f"negative rejected one: loss {loss.item():.4f}, rewards {chosen.item():.3f} and {rejected.item():.3f}")
    loss.backward()
    assert policy.final_norm.shift.grad is not None and reference.final_norm.shift.grad is None, (
        "only the policy should get gradients")
    items = toy_pairs(4, 0)
    for item, c, r in zip(items, *[L.compute_logprobs(reference(batch[k]), batch[k], batch[f"{k}_mask"]).tolist()
                                   for k in ("chosen", "rejected")]):
        item["ref_chosen"], item["ref_rejected"] = c, r
    stored = L.compute_dpo_loss_batch(L.custom_collate_fn(items, pad_token_id=0), policy, None, beta=0.1)[0]
    assert abs(stored.item() - loss.item()) < 1e-5, "the stored reference log-probs should give the same loss"
    return (f"loss {loss.item():.4f} once the policy prefers the polite word; only the policy gets gradients; "
            "stored reference log-probs give the same loss")


# --- 5. SFT, then DPO, on a toy task ------------------------------------------

def first_answer_token(model, pairs):
    with torch.no_grad():
        idx = torch.tensor([p["prompt"] + [SEP, SEP] for p in pairs])
        return model(idx)[:, -1].argmax(dim=-1).tolist()


def test_toy_dpo():
    assert all(results), "first fix the ❌ above"
    train, test = toy_pairs(64, 1), toy_pairs(40, 2)
    model = tiny_gpt().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    torch.manual_seed(1)
    for step in range(150):                        # SFT on both answers: it learns to write either one
        batch = L.custom_collate_fn([train[i] for i in torch.randint(0, 64, (16,)).tolist()], pad_token_id=0)
        loss = -(L.compute_logprobs(model(batch["chosen"]), batch["chosen"], batch["chosen_mask"]) +
                 L.compute_logprobs(model(batch["rejected"]), batch["rejected"], batch["rejected_mask"])).mean() / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    reference = model.eval()
    before = first_answer_token(reference, test)
    policy = copy.deepcopy(reference).train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    first_loss = None
    for step in range(60):                         # DPO: prefer the polite answer
        batch = L.custom_collate_fn([train[i] for i in torch.randint(0, 64, (16,)).tolist()], pad_token_id=0)
        loss, chosen, rejected = L.compute_dpo_loss_batch(batch, policy, reference, beta=0.5)
        first_loss = loss.item() if first_loss is None else first_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after = first_answer_token(policy.eval(), test)
    polite_before, polite_after = before.count(POLITE[0]), after.count(POLITE[0])
    margin = (chosen - rejected).item()
    assert loss.item() < first_loss and margin > 0, (
        f"60 DPO steps should lower the loss and open a reward margin; loss {first_loss:.3f} -> {loss.item():.3f}, "
        f"margin {margin:.2f}")
    assert polite_after > polite_before, (
        f"after DPO the tiny model should start more answers politely: {polite_before} -> {polite_after} of 40")
    return (f"a tiny GPT tuned on both answers starts {polite_before} of 40 new answers politely; after 60 DPO "
            f"steps {polite_after} of 40 (loss {first_loss:.3f} -> {loss.item():.3f}, reward margin {margin:.1f})")


print("Lesson 26 checker\n")
check("1. batches and masks", test_batches)
check("2. how likely an answer is", test_logprobs)
check("3. the DPO loss", test_dpo_loss)
check("4. a batch through the policy and the reference", test_batch_loss)
check("5. SFT, then DPO, on a toy task", test_toy_dpo)
score = sum(results)
print(f"\nScore: {score}/{len(results)}")

if score == len(results):
    print("\nWhat the loss pays for a margin (the policy's log-ratio minus the reference's)")
    margins = (0, 1, 2, 5, 10, 20)
    print(f"  {'margin':<9}" + "".join(f"{m:>7}" for m in margins))
    for beta in (0.1, 0.5):
        print(f"  {'beta ' + str(beta):<9}" + "".join(f"{-F.logsigmoid(torch.tensor(beta * m)).item():>7.3f}"
                                                   for m in margins))
    print("  With beta 0.5 a margin of 5 already brings the loss near 0, so the policy stops moving away")
    print("  from the reference early; with 0.1 it keeps going further. The book uses 0.1 to make the change")
    print("  easy to see, and trains just 1 epoch, because DPO pushed too far starts writing nonsense.")
    print("\nNext (downloads the book's 387 KB of pairs once; uses your Lesson 20 model):")
    print("  python demo26.py")
else:
    print("Fix the first ❌, then run the checker again.")
