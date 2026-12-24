"""Checker for Lesson 31 (no download needed).  Run:  python check31.py"""
import copy
import math
import tempfile
import traceback
from pathlib import Path

import torch

import lesson31 as L
import lesson25                  # importing lesson31 put lessons 24 to 30 on the path
import lesson27
import lesson28

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson31.py")]
    blanks = [f for f in mine if f.line and "____" in f.line]
    return (blanks or mine or frames)[-1]


def check(name, test, needs=()):
    if not all(results[i - 1] for i in needs):
        print(f"  ❌ {name}: first fix test{'s' if len(needs) > 1 else ''} {', '.join(map(str, needs))} above")
        results.append(False)
        return
    try:
        note = test()
    except AssertionError as error:
        print(f"  ❌ {name}: {error}")
        results.append(False)
    except (NameError, AttributeError) as error:
        frame = lesson_frame(error)
        if "____" in str(error):
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson31.py"
                  f" (answers31.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson31.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {str(error).splitlines()[0]}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def num(x):
    return x.detach().item() if torch.is_tensor(x) else x


def close(a, b, tol=1e-4):
    return abs(num(a) - num(b)) < tol


# --- a tiny model: your Lesson 25 Qwen3, with 10 phrases for tokens (as in Lesson 30's checker) ---------

VOCAB = ["<|endoftext|>", " \\boxed{83}", " \\boxed{38}", " \\boxed{8}", " \\boxed{3}", " 83", " The answer is",
         " So", "Q", ":"]
PROMPT = [8, 9, 9]
TOY_CFG = dict(vocab_size=len(VOCAB), context_length=64, emb_dim=32, n_heads=2, n_kv_groups=1, head_dim=16,
               n_layers=2, hidden_dim=64, qk_norm=True, rope_base=10000.0, dtype=torch.float32)
EXAMPLE = {"problem": "Half the value of $3x-9$ is $x+37$. What is the value of $x$?", "answer": "83"}
NEVER = {"problem": "A problem whose answer, 999, isn't among the tiny model's phrases", "answer": "999"}


class ToyTokenizer:
    """Every prompt becomes the same 3 tokens; each token decodes to a phrase."""
    eos_token_id = 0

    def encode(self, text, chat_wrapped=None):
        return list(PROMPT)

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


TOKENIZER = ToyTokenizer()


def toy_model(seed=1):
    torch.manual_seed(seed)
    return lesson25.Qwen3Model(TOY_CFG)


def rollout(*reply):
    return torch.tensor(PROMPT + list(reply)), len(PROMPT)


class FixedLogits(torch.nn.Module):
    """A 'model' that returns the same logits, row by row, whatever the tokens."""
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, idx, cache=None):
        return self.logits[:idx.shape[1]].unsqueeze(0)


def grads(model):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]


def same_tensors(a, b, tol=1e-6):
    return all(torch.allclose(x, y, atol=tol, rtol=1e-5) for x, y in zip(a, b))


# --- the book's chapter 7 code, for comparison (reasoning_from_scratch/ch07.py and its scripts) -----------

@torch.no_grad()
def book_sample_response(model, tokenizer, prompt, device, max_new_tokens=512, temperature=0.8, top_p=0.9):
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    cache = lesson25.KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]
    generated = []
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature
        probas = torch.softmax(logits, dim=-1)
        probas = lesson28.top_p_filter(probas, top_p)
        next_token = torch.multinomial(probas.cpu(), num_samples=1).to(device)
        token_id = next_token.item()
        generated.append(token_id)
        if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
            break
        if step + 1 < max_new_tokens:
            logits = model(next_token, cache=cache)[:, -1]
    full_token_ids = torch.cat([input_ids, torch.tensor(generated, device=device, dtype=input_ids.dtype)])
    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)


def book_reward(answer_text, ground_truth):
    extracted = lesson27.extract_final_candidate(answer_text, fallback=None)
    if not extracted:
        return 0.0
    return float(lesson27.grade_answer(extracted, ground_truth))


def book_sequence_logprob(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    selected = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)
    return selected[prompt_len - 1:].sum()


def book_sequence_logprob_and_entropy(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    targets = token_ids[1:]
    selected = logprobs[:-1].gather(1, targets.unsqueeze(-1)).squeeze(-1)
    logp_all_steps = torch.sum(selected[prompt_len - 1:])
    all_answer_logprobs = logprobs[:-1][prompt_len - 1:]
    if all_answer_logprobs.numel() == 0:
        entropy_all_steps = logp_all_steps.new_tensor(0.0)
    else:
        all_answer_probs = torch.exp(all_answer_logprobs)
        plogp = all_answer_probs * all_answer_logprobs
        step_entropy = -torch.sum(plogp, dim=-1)
        entropy_all_steps = torch.mean(step_entropy)
    return logp_all_steps, entropy_all_steps


def book_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def book_reward_format(token_ids, prompt_len, start_think_id=151667, end_think_id=151668):
    try:
        gen = token_ids[prompt_len:].tolist()
        return float(gen.index(start_think_id) < gen.index(end_think_id))
    except ValueError:
        return 0.0


def book_clipped(new_logps, old_logps, advantages, clip_eps):
    ratio = torch.exp(new_logps - old_logps.detach())
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    obj = torch.minimum(ratio * advantages.detach(), clipped_ratio * advantages.detach())
    return -obj.mean(), ratio


def book_compute_grpo_loss_plus_kl(model, old_model, ref_model, tokenizer, example, device, num_rollouts,
                                   max_new_tokens, temperature, top_p, clip_eps, kl_coeff, skip_zero_adv):
    """7_5_plus_kl.py's compute_grpo_loss_plus_kl (7_4_plus_clip_ratio.py's with kl_coeff=0)."""
    if old_model is None:
        old_model = model
    roll_old_logps, roll_ref_logps, roll_rewards, roll_token_ids, roll_prompt_lens = [], [], [], [], []
    prompt = lesson27.render_prompt(example["problem"])
    was_training = model.training
    model.eval()
    old_model.eval()
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = book_sample_response(old_model, tokenizer, prompt, device, max_new_tokens,
                                                           temperature, top_p)
        with torch.no_grad():
            old_logp, _ = book_sequence_logprob_and_entropy(old_model, token_ids, prompt_len)
            ref_logp = book_sequence_logprob(ref_model, token_ids, prompt_len) if kl_coeff else None
        roll_rewards.append(book_reward(text, example["answer"]))
        roll_old_logps.append(old_logp)
        if kl_coeff:
            roll_ref_logps.append(ref_logp)
        roll_token_ids.append(token_ids)
        roll_prompt_lens.append(prompt_len)
    if was_training:
        model.train()
    rewards = torch.tensor(roll_rewards, device=device)
    advantages = book_advantages(rewards)
    adv = advantages.detach()
    is_zero_adv = torch.allclose(advantages, torch.zeros_like(advantages), atol=1e-8, rtol=0.0)
    if skip_zero_adv and is_zero_adv:
        return {"rewards": roll_rewards, "loss_tensor": None}
    new_logps = torch.stack([book_sequence_logprob(model, t, p) for t, p in zip(roll_token_ids, roll_prompt_lens)])
    old_logps = torch.stack(roll_old_logps).detach()
    ratio = torch.exp(new_logps - old_logps)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    obj = torch.minimum(ratio * adv, clipped_ratio * adv)
    loss = -obj.mean()
    if kl_coeff:
        loss = loss + kl_coeff * torch.mean(new_logps - torch.stack(roll_ref_logps).detach())
    return {"rewards": roll_rewards, "loss_tensor": loss}


def book_train(model, data, steps, num_rollouts, max_new_tokens, temperature, top_p, lr, inner_epochs, clip_eps,
               ref_model=None, kl_coeff=0.0, skip_zero_adv=True):
    """The scripts' loop: a copy of the model each step (the old policy), then inner_epochs updates."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    history = []
    for step in range(steps):
        old_model = copy.deepcopy(model)
        old_model.eval()
        for p in old_model.parameters():
            p.requires_grad = False
        rewards = []
        for _ in range(inner_epochs):
            stats = book_compute_grpo_loss_plus_kl(model, old_model, ref_model, TOKENIZER, data[step % len(data)],
                                                   "cpu", num_rollouts, max_new_tokens, temperature, top_p, clip_eps,
                                                   kl_coeff, skip_zero_adv)
            if stats["loss_tensor"] is not None:
                optimizer.zero_grad()
                stats["loss_tensor"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            rewards += stats["rewards"]
        history.append(rewards)
    return history


def run_mine(model, data, steps, inner_epochs, kl_coeff=0.0, ref_model=None, clip_eps=10.0, temperature=1.0,
             top_p=1.0, batched=False, seed=123):
    history = []

    def after_step(step, total, stats, seconds):
        history.append(stats)

    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(seed)
        L.train_rlvr_grpo_clipped(model, TOKENIZER, data, "cpu", steps=steps, num_rollouts=4, inner_epochs=inner_epochs,
                                  max_new_tokens=3, temperature=temperature, top_p=top_p, lr=3e-3, clip_eps=clip_eps,
                                  ref_model=ref_model, kl_coeff=kl_coeff, batched=batched, checkpoint_every=0,
                                  checkpoint_dir=folder, csv_log_path=Path(folder) / "metrics.csv",
                                  after_step=after_step)
        rows = (Path(folder) / "metrics.csv").read_text().splitlines()
    return history, rows


# --- 1. the advantages' mean and spread --------------------------------------------------------------------

def test_advantage_stats():
    adv, adv_avg, adv_std = L.compute_advantage_stats([1.0, 1.0, 0.0, 0.0])
    for value, what in ((adv_avg, "the mean"), (adv_std, "the standard deviation")):
        if torch.is_tensor(value):
            raise AssertionError(f"{what} is a tensor: the book's are Python numbers, .item()")
        assert isinstance(value, float), f"{what} should be a float, not {type(value).__name__}"
    assert torch.allclose(adv, torch.tensor([0.8659, 0.8659, -0.8659, -0.8659]), atol=1e-4), "other advantages"
    if close(adv_avg, 0.9998, 1e-3) and close(adv_std, 0.0, 1e-5):
        raise AssertionError("the mean and the standard deviation are swapped")
    if close(adv_std, 0.5774, 1e-3):
        raise AssertionError("0.5774 is the rewards' standard deviation: take the advantages'")
    if close(adv_std, 0.8659, 1e-3):
        raise AssertionError("0.8659 divides by n (unbiased=False): the book's std() divides by n - 1, 0.9998")
    assert abs(adv_avg) < 1e-6, f"the mean of [0.866, 0.866, -0.866, -0.866] is 0, not {adv_avg}"
    assert close(adv_std, 0.9998, 1e-3), f"[1, 1, 0, 0]'s advantages spread 0.9998 (the book's), not {adv_std}"
    for same in ([0.0] * 4, [1.0] * 4):
        _, a, s = L.compute_advantage_stats(same)
        assert a == 0.0 and s == 0.0, f"equal rewards {same}: mean and spread 0, not {a}, {s}"
    _, a, s = L.compute_advantage_stats([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(a) < 1e-6 and close(s, 0.9999, 1e-3), "1 right of 8: mean 0, spread about 1"
    return "[1, 1, 0, 0]: mean 0.0000, spread 0.9998 (the book's); all the same: 0 and 0, nothing to learn"


# --- 2. the entropy ----------------------------------------------------------------------------------------

BOOK_TOY_LOGITS = torch.tensor([0.6667, -2.0000, 1.3333, -0.0000, -0.6667, 2.0000, -1.3333])


def test_entropy():
    logits = torch.zeros(3, 7)
    logits[1] = BOOK_TOY_LOGITS                     # the row that predicts the reply's one token
    fixed = FixedLogits(logits)
    logp, entropy = L.sequence_logprob_and_entropy(fixed, torch.tensor([0, 0, 5]), 2)
    assert torch.is_tensor(entropy) and entropy.dim() == 0, "the entropy should be one number, as a tensor"
    if close(entropy, -1.3700, 1e-3):
        raise AssertionError("-1.3700: the entropy is MINUS the sum of p * log p (log p is negative, the entropy "
                             "isn't)")
    assert close(logp, -0.7109, 1e-3), f"the log-probability is Lesson 30's: -0.7109 here, not {num(logp):.4f}"
    assert close(entropy, 1.3700, 1e-3), f"the chapter's 7 logits have an entropy of 1.3700, not {num(entropy):.4f}"
    model, book = toy_model(), toy_model()
    token_ids, prompt_len = rollout(6, 5, 1, 0)
    logp, entropy = L.sequence_logprob_and_entropy(model, token_ids, prompt_len)
    want_logp, want_entropy = book_sequence_logprob_and_entropy(book, token_ids, prompt_len)
    with torch.no_grad():
        rows = torch.log_softmax(model(token_ids.unsqueeze(0)).squeeze(0), dim=-1)[prompt_len - 1:-1]
        per_row = -(rows.exp() * rows).sum(-1)
    if close(entropy, per_row.sum(), 1e-4) and not close(per_row.sum(), per_row.mean(), 1e-4):
        raise AssertionError("that's the sum of the rows' entropies: the reply's entropy is their mean "
                             "(torch.mean)")
    assert close(entropy, want_entropy, 1e-5), f"entropy {num(entropy):.4f}, the book's {num(want_entropy):.4f}"
    assert close(logp, want_logp, 1e-5) and logp.grad_fn is not None, "the log-probability changed: keep Lesson 30's"
    return (f"the chapter's 7 logits: 1.3700, the book's (the most there is: log 7 = {math.log(7):.4f}); "
            f"a reply of the tiny model: {num(entropy):.3f}")


# --- 3. the clipped policy ratio -------------------------------------------------------------------------

NEW = [-7.9243, -20.1546, -16.6130, -23.3677]          # the chapter's log-probabilities after an update
OLD = [-10.9243, -20.3546, -14.6130, -23.3677]         # and before it (section 7.4.1)


def test_clipped():
    advantages = book_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    new = torch.tensor(NEW, requires_grad=True)
    loss, ratio = L.clipped_policy_loss(new, torch.tensor(OLD), advantages, clip_eps=10.0)
    assert torch.is_tensor(loss) and loss.dim() == 0, "the loss should be one number, as a tensor"
    n, o, a = torch.tensor(NEW), torch.tensor(OLD), advantages

    def variant(ratio, low, high, pick=torch.minimum):
        return -pick(ratio * a, torch.clamp(ratio, low, high) * a).mean()
    mistakes = [(variant(torch.exp(o - n), -9.0, 11.0), "the ratio is new over old: exp(new_logps - old_logps), "
                                                        "not the other way round"),
                (variant(n - o, -9.0, 11.0), "the ratio is exp(new_logps - old_logps): exp of the difference"),
                (variant(torch.exp(n - o), -9.0, 11.0, torch.maximum), "that's the larger of the two: the objective "
                                                                       "takes the smaller (torch.minimum)"),
                (variant(torch.exp(n - o), -10.0, 10.0), "the clamp goes around 1: from 1.0 - clip_eps to "
                                                         "1.0 + clip_eps")]
    for want_loss, hint in mistakes:
        if close(loss, want_loss, 1e-4):
            if "larger" in hint:                # tell "the larger one" from "no clamp at all"
                n2, o2, a2 = torch.tensor([-5.0, -9.0]), torch.tensor([-4.0, -9.5]), torch.tensor([1.0, -1.0])
                got = L.clipped_policy_loss(n2, o2, a2, 0.2)[0]
                if close(got, -(torch.exp(n2 - o2) * a2).mean(), 1e-5):
                    raise AssertionError("that's the ratio times the advantage, unclamped: the objective is the "
                                         "smaller of ratio * adv and clipped_ratio * adv (torch.minimum)")
            raise AssertionError(hint)
    if close(loss, -2.5764, 1e-3):
        raise AssertionError("-2.5764 is Lesson 30's loss, without the ratio: multiply the advantages by the ratio")
    assert close(ratio, 5.6106, 1e-3), f"the mean ratio should be 5.6106 (the book's), not {num(ratio):.4f}"
    assert close(loss, -2.3998, 1e-3), f"the chapter's numbers give -2.3998 (the book's), not {num(loss):.4f}"
    loss.backward()
    ref_new = torch.tensor(NEW, requires_grad=True)
    book_clipped(ref_new, torch.tensor(OLD), advantages, 10.0)[0].backward()
    assert torch.allclose(new.grad, ref_new.grad, atol=1e-5), "the same loss, but other gradients than the book's"
    assert new.grad[0].item() == 0.0, "the first rollout is 20 times likelier, clamped at 11: it shouldn't be pushed"
    old = torch.tensor(OLD, requires_grad=True)
    adv = advantages.clone().requires_grad_()
    L.clipped_policy_loss(torch.tensor(NEW, requires_grad=True), old, adv, 10.0)[0].backward()
    if old.grad is not None and old.grad.abs().sum() > 0:
        raise AssertionError("a gradient reached the old log-probabilities: they're fixed numbers, old_logps.detach()")
    assert adv.grad is None or adv.grad.abs().sum() == 0, "a gradient reached the advantages"
    torch.manual_seed(0)
    for eps in (0.2, 1.0):
        n, o = torch.randn(6) * 2 - 10, torch.randn(6) * 2 - 10
        a = torch.randn(6)
        got = L.clipped_policy_loss(n, o, a, eps)[0]
        assert close(got, book_clipped(n, o, a, eps)[0], 1e-5), f"clip_eps={eps}: other losses than the book's"
    return "the chapter's numbers: ratios 20.09, 1.22, 0.14, 1.00, the first clamped to 11, loss -2.3998, the book's"


# --- 4. the KL term -------------------------------------------------------------------------------------------

def test_kl():
    new = torch.tensor(NEW, requires_grad=True)
    ref = torch.tensor(OLD, requires_grad=True)
    loss = L.kl_loss(new, ref, 0.02)
    assert torch.is_tensor(loss) and loss.dim() == 0, "the KL term should be one number, as a tensor"
    for value, hint in ((-0.006, "new minus ref: the log-probabilities now minus the reference model's"),
                        (0.024, "that's the sum: the book takes the mean over the rollouts"),
                        (0.3, "times kl_coeff: the penalty's weight")):
        if close(loss, value, 1e-5):
            raise AssertionError(hint)
    assert close(loss, 0.006, 1e-5), f"0.02 x the mean of (3.0, 0.2, -2.0, 0.0) = 0.006, not {num(loss):.5f}"
    loss.backward()
    assert torch.allclose(new.grad, torch.full((4,), 0.005)), "each new log-probability's gradient: kl_coeff / 4"
    if ref.grad is not None and ref.grad.abs().sum() > 0:
        raise AssertionError("a gradient reached the reference model's log-probabilities: ref_logps.detach()")
    return "0.02 x mean(new - ref) = 0.006: minimizing it pushes the rollouts' log-probabilities down"


# --- 5. the format reward -------------------------------------------------------------------------------------

T, E = L.THINK_TOKEN_ID, L.END_THINK_TOKEN_ID


def test_format():
    assert (T, E) == (151667, 151668), "Qwen's <think> is 151667 and </think> 151668"
    cases = [("Let's ... <think> ... </think> ...", [1, 2], [3, T, 4, E, 5], 1.0),
             ("Let's ... <thnik> ... </think> ...", [1, 2], [3, 13708, 77, 29, 4, E, 5], 0.0),
             ("Let's ... </think> ... <think> ...", [1, 2], [3, E, 4, T, 5], 0.0),
             ("Let's ... <think> ...", [1, 2], [3, T, 4], 0.0),
             ("<think> in the prompt, </think> in the reply", [T, 2], [3, E, 5], 0.0),
             ("</think> in the prompt, both in the reply", [E, 2], [T, 4, E], 1.0),
             ("<think> </think> <think>", [1], [T, E, T], 1.0),
             ("no reply tokens", [1, 2], [], 0.0)]
    try:
        L.reward_format(torch.tensor([1, 2, 3, T, 4, E]), 2)
    except (AttributeError, TypeError) as error:
        if "index" in str(error):
            raise AssertionError("a tensor has no .index(): make the reply's ids a Python list first, .tolist()") \
                from None
        raise
    if L.reward_format(torch.tensor([1, 2, 3, E, 4, T]), 2) == 1.0 and \
            L.reward_format(torch.tensor([1, 2, 3, T, 4, E]), 2) == 0.0:
        raise AssertionError("the wrong way round: 1.0 when the first <think> comes BEFORE the first </think>, "
                             "gen.index(start_think_id) < gen.index(end_think_id)")
    for what, prompt, reply, want in cases:
        got = L.reward_format(torch.tensor(prompt + reply), len(prompt))
        if what.startswith("<think> in the prompt") and got == 1.0:
            raise AssertionError("the <think> was the prompt's: only the reply counts, token_ids[prompt_len:]")
        if what.startswith("</think> in the prompt") and got == 0.0:
            raise AssertionError("the prompt's </think> was counted: only the reply counts, token_ids[prompt_len:]")
        assert isinstance(got, float), f"a reward should be a float, like 1.0, not {type(got).__name__}"
        assert got == want, f"{what}: {want}, not {got}"
        assert got == book_reward_format(torch.tensor(prompt + reply), len(prompt))
    return "the book's exercise 7.1: <think> then </think> gets 1.0; a typo, the wrong order or a missing tag, 0.0"


# --- 6. the format reward only for a right answer -------------------------------------------------------------

def test_combined():
    cases = [((1.0, 1.0), {}, 2.0), ((0.0, 1.0), {}, 1.0), ((1.0, 0.0), {}, 1.0), ((0.0, 0.0), {}, 0.0),
             ((1.0, 1.0), {"conditional": True}, 2.0), ((0.0, 1.0), {"conditional": True}, 0.0),
             ((1.0, 0.0), {"conditional": True}, 1.0), ((1.0, 1.0), {"format_reward_weight": 0.1}, 1.1),
             ((0.0, 1.0), {"format_reward_weight": 0.1, "conditional": True}, 0.0)]
    for (rlvr, fmt), kwargs, want in cases:
        got = L.combined_reward(rlvr, fmt, **kwargs)
        if kwargs.get("conditional") and rlvr == 0.0 and fmt == 1.0 and got != 0.0:
            raise AssertionError("a wrong answer in the right format still got the bonus: with conditional=True, "
                                 "format_reward * rlvr_reward")
        assert abs(got - want) < 1e-9, f"combined_reward({rlvr}, {fmt}, {kwargs}) should be {want}, not {got}"
    return "a wrong answer in the right format: 1.0 plain, 0.0 conditional; a right one: 2.0 either way"


# --- 7. the backward pass one rollout at a time, with the ratio ---------------------------------------------------

def test_backward():
    rollouts = [rollout(1, 0), rollout(7, 1, 0), rollout(5, 0), rollout(2, 0)]
    advantages = book_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    old_model, ref_model = toy_model(2), toy_model(3)
    with torch.no_grad():
        old = torch.stack([book_sequence_logprob(old_model, t, p) for t, p in rollouts])
        ref = torch.stack([book_sequence_logprob(ref_model, t, p) for t, p in rollouts])
    for clip_eps, kl_coeff in ((10.0, 0.0), (0.2, 0.0), (0.2, 0.05)):
        model, book = toy_model(), toy_model()
        new = torch.stack([book_sequence_logprob(book, t, p) for t, p in rollouts])
        want, ratio = book_clipped(new, old, advantages, clip_eps)
        if kl_coeff:
            want = want + kl_coeff * torch.mean(new - ref)
        want.backward()
        total, ratios, clipped = L.backward_clipped_one_at_a_time(model, rollouts, old, advantages, clip_eps,
                                                                  ref if kl_coeff else None, kl_coeff)
        got = grads(model)
        if not same_tensors(got, grads(book)):
            if same_tensors(got, [4 * g for g in grads(book)], 1e-5):
                raise AssertionError("4 times too big: divide each rollout's loss by the number of rollouts")
            raise AssertionError(f"clip_eps={clip_eps}, kl_coeff={kl_coeff}: other gradients than the book's "
                                 "loss.backward()")
        assert close(total, want, 1e-5), f"it returned {total:.5f}, but the loss is {want.item():.5f}"
        assert all(close(a, b, 1e-5) for a, b in zip(ratios, ratio.tolist())), "other ratios than the book's"
    three, adv3 = rollouts[:3], book_advantages(torch.tensor([1.0, 0.0, 0.0]))
    model, book = toy_model(), toy_model()
    book_clipped(torch.stack([book_sequence_logprob(book, t, p) for t, p in three]), old[:3], adv3, 0.2)[0].backward()
    L.backward_clipped_one_at_a_time(model, three, old[:3], adv3, 0.2)
    assert same_tensors(grads(model), grads(book)), "3 rollouts: each term is its loss over len(rollouts), not 4"
    calls = []
    real = L.sequence_logprob
    L.sequence_logprob = lambda *args: calls.append(1) or real(*args)
    try:
        zero_two = torch.tensor([1.0, 0.0, 0.0, -1.0])
        L.backward_clipped_one_at_a_time(toy_model(), rollouts, old, zero_two)
        without_kl = len(calls)
        L.backward_clipped_one_at_a_time(toy_model(), rollouts, old, zero_two, ref_logps=ref, kl_coeff=0.05)
    finally:
        L.sequence_logprob = real
    assert without_kl == 2, "a rollout with advantage 0 and no KL term needs no forward pass"
    assert len(calls) - without_kl == 4, "with a KL term, every rollout counts, advantage 0 or not"
    n_clipped = sum(bool(c) for c in clipped if c is not None)
    return (f"the same gradients as the book's loss.backward(), clipped or not, with or without the KL term "
            f"(ratios here {min(ratios):.2f} to {max(ratios):.2f}; at clip_eps 0.2, {n_clipped} of 4 clipped)")


# --- 8. a training step with two inner epochs ------------------------------------------------------------------

TOY_RUN = {}


def test_step():
    model, book = toy_model(), toy_model()
    history, rows = run_mine(model, [EXAMPLE], steps=20, inner_epochs=2)
    assert len(history) == 20 and len(rows) == 21, "20 steps, one CSV row each"
    torch.manual_seed(123)
    ref = book_train(book, [EXAMPLE], 20, 4, 3, 1.0, 1.0, 3e-3, inner_epochs=2, clip_eps=10.0)
    mine = [h["rewards"] for h in history]
    assert all(len(r) == 8 for r in mine), "2 inner epochs of 4 rollouts: 8 rewards a step"
    assert mine == ref, "other rewards than the book's 7_4_plus_clip_ratio.py loop (with a copy of the model)"
    if not same_tensors(list(model.parameters()), list(book.parameters()), 1e-4):
        raise AssertionError("the same rollouts, but other weights than the book's loop: zero_grad, the backward "
                             "pass, clipping to 1.0 and AdamW, once per group that has a signal")
    first = [r for h in history for r in h["groups"][0]["ratios"] if r is not None]
    assert all(close(r, 1.0, 1e-5) for r in first), "the first inner epoch's ratios should all be 1: no update yet"
    model1, book1 = toy_model(), toy_model()
    run_mine(model1, [EXAMPLE], steps=20, inner_epochs=1)
    torch.manual_seed(123)
    lesson30_book = book_train(book1, [EXAMPLE], 20, 4, 3, 1.0, 1.0, 3e-3, inner_epochs=1, clip_eps=10.0)
    assert lesson30_book and same_tensors(list(model1.parameters()), list(book1.parameters()), 1e-4), \
        "with 1 inner epoch it should be Lesson 30's training"
    model_kl, book_kl, ref_model = toy_model(), toy_model(), toy_model()
    run_mine(model_kl, [EXAMPLE, NEVER], steps=12, inner_epochs=2, kl_coeff=0.05, ref_model=ref_model)
    torch.manual_seed(123)
    book_train(book_kl, [EXAMPLE, NEVER], 12, 4, 3, 1.0, 1.0, 3e-3, inner_epochs=2, clip_eps=10.0,
               ref_model=ref_model, kl_coeff=0.05, skip_zero_adv=False)
    if not same_tensors(list(model_kl.parameters()), list(book_kl.parameters()), 1e-4):
        raise AssertionError("with a KL term: other weights than the book's 7_5_plus_kl.py loop. A group whose "
                             "rewards are all the same still updates then (only the KL term pushes)")
    real = L.sample_rollouts
    picked = [rollout(1, 0), rollout(7, 1, 0), rollout(5, 0), rollout(2, 0)]
    scripted = {"rollouts": picked, "rewards": [1.0, 0.5, 0.0, 0.5], "old_logps": [-1.0, -2.0, -1.5, -1.2],
                "entropies": [1.0] * 4, "ref_logps": [], "samples": [{"text": "", "reward": 0.0, "gen_len": 1}] * 4}
    try:
        L.sample_rollouts = lambda *args, **kwargs: scripted
        model = toy_model()
        stats = L.grpo_clipped_step(model, torch.optim.AdamW(model.parameters(), lr=1e-2), TOKENIZER, EXAMPLE, "cpu",
                                    num_rollouts=4, inner_epochs=1)
    finally:
        L.sample_rollouts = real
    if stats["updates"] != 1:
        raise AssertionError("rewards 1, 0.5, 0, 0.5 (a format reward can give such) have advantages +, 0, -, 0: "
                             "skip a group only when ALL its advantages are 0, torch.all")
    rewards = [sum(r) / len(r) for r in mine]
    later = [r for h in history for g in h["groups"] if g["after_update"] for r in g["ratios"] if r is not None]
    TOY_RUN.update(rewards=rewards, later=later, updates=sum(h["updates"] for h in history))
    return (f"20 steps, 8 rollouts each: the same weights as the book's loop with its copy of the model; the reward "
            f"went from {sum(rewards[:5]) / 5:.2f} (steps 1 to 5) to {sum(rewards[-5:]) / 5:.2f} (16 to 20)")


# --- 9. rollouts side by side --------------------------------------------------------------------------------

def test_batched():
    model = toy_model()
    greedy = book_sample_response(model, TOKENIZER, "Q", "cpu", max_new_tokens=6, temperature=1.0, top_p=1e-9)
    rows = L.sample_batch(model, TOKENIZER, "Q", "cpu", 5, max_new_tokens=6, temperature=1.0, top_p=1e-9)
    assert len(rows) == 5, "5 replies"
    for token_ids, prompt_len, text in rows:
        assert prompt_len == len(PROMPT) and torch.equal(token_ids, greedy[0]) and text == greedy[2], \
            "with top-p this small, every row should be the greedy reply"
    torch.manual_seed(0)
    rows = L.sample_batch(model, TOKENIZER, "Q", "cpu", 3000, max_new_tokens=1, temperature=1.0, top_p=1.0)
    with torch.no_grad():
        want = torch.softmax(model(torch.tensor([PROMPT]))[0, -1], dim=-1)
    counts = torch.bincount(torch.tensor([ids[-1].item() for ids, _, _ in rows]), minlength=len(VOCAB)) / 3000
    assert (counts - want).abs().sum() / 2 < 0.04, "the first tokens aren't drawn with the model's probabilities"
    torch.manual_seed(1)
    rows = L.sample_batch(model, TOKENIZER, "Q", "cpu", 64, max_new_tokens=4, temperature=1.0, top_p=1.0)
    for token_ids, prompt_len, text in rows:
        reply = token_ids[prompt_len:].tolist()
        assert 1 <= len(reply) <= 4, "a reply has 1 to max_new_tokens tokens"
        assert 0 not in reply[:-1], "a reply ends at its first <|endoftext|>"
        assert text == TOKENIZER.decode(reply)
    ended = sum(token_ids[-1].item() == 0 for token_ids, _, _ in rows)
    return f"64 replies side by side: the model's probabilities, each ending at its own <|endoftext|> ({ended} did)"


print("Lesson 31 checker\n")
check("1. the advantages' mean and spread", test_advantage_stats)
check("2. the entropy", test_entropy)
check("3. the clipped policy ratio", test_clipped)
check("4. the KL term", test_kl)
check("5. the format reward", test_format)
check("6. the format reward only for a right answer", test_combined)
check("7. the backward pass one rollout at a time, with the ratio", test_backward, needs=(3, 4))
check("8. a training step with two inner epochs", test_step, needs=(1, 2, 3, 4, 7))
check("9. rollouts side by side", test_batched)
print(f"\nScore: {sum(results)}/{len(results)}")


def kl_alone():
    """The tiny model made sure of itself (GRPO on the chapter's problem), then trained on a problem it never gets
    right: every reward 0, every advantage 0. Without a KL term nothing moves; with one, only it pushes."""
    base = toy_model()
    run_mine(base, [EXAMPLE], steps=40, inner_epochs=2)
    out = {}
    for kl_coeff in (0.0, 0.001, 0.05):
        model, ref_model = copy.deepcopy(base), copy.deepcopy(base)
        history, _ = run_mine(model, [NEVER], steps=40, inner_epochs=2, kl_coeff=kl_coeff, ref_model=ref_model,
                              temperature=0.8, top_p=0.9, seed=7)
        entropies = [sum(h["entropies"]) / len(h["entropies"]) for h in history]
        out[kl_coeff] = (entropies, sum(h["updates"] for h in history))
    return out


if all(results[:8]):
    r = TOY_RUN["rewards"]
    print("\nWhat the tiny model shows")
    print(f"  Test 8's training: the reward went from {sum(r[:10]) / 10:.2f} (steps 1 to 10) to {sum(r[10:]) / 10:.2f} "
          f"(11 to 20), with {TOY_RUN['updates']} updates in 20 steps (up to 2 a step, one per inner epoch).")
    later = TOY_RUN["later"]
    if later:
        outside = sum(1 for x in later if x < 0.8 or x > 1.2)
        above = sum(1 for x in later if x > 11)
        print(f"  The second inner epoch's ratios: {min(later):.2f} to {max(later):.2f} ({above or 'none'} above 11, "
              f"clip_eps=10's clamp); {outside} of {len(later)} outside 0.8 to 1.2, PPO's usual range.")
    out = kl_alone()
    print("\n  The KL term on its own: a problem the model never gets right, so every advantage is 0")
    print(f"  {'kl_coeff':<12}{'updates':<10}{'entropy, step 1, 5, 10, 20, 40':<36}(the most there is: log 10 = "
          f"{math.log(10):.2f})")
    for kl_coeff, (entropies, updates) in out.items():
        marks = "  ".join(f"{entropies[i]:.2f}" for i in (0, 4, 9, 19, 39))
        print(f"  {kl_coeff:<12}{updates:<10}{marks}")
    print("  Without a KL term, nothing moves. With one, it's the only push, and it makes the sampled replies less")
    print("  likely. Sampling at temperature 0.8 and top-p 0.9 picks the likely tokens more often than the model's")
    print("  own probabilities would, so those are pushed down most, and the probabilities flatten out: the")
    print("  entropy climbs toward the maximum, every token equally likely. The book's run with its KL term did")
    print("  the same at full size: an entropy of 11.93, log(151,936). A smaller kl_coeff doesn't slow it down:")
    print("  AdamW divides each gradient by a running average of its own size, so 0.001 and 0.05 move the")
    print("  weights alike.")

if all(results):
    print("\nNext (about 30 minutes; downloads the book's training logs, 0.2 MB, once):")
    print("  python demo31.py")
    print("  (it keeps your Mac awake until it's done; Ctrl+C stops the training early and scores it)")
