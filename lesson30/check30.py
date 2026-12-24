"""Checker for Lesson 30 (no download needed).  Run:  python check30.py"""
import tempfile
import traceback
from pathlib import Path

import torch

import lesson30 as L
import lesson25                  # importing lesson30 put lessons 24 to 29 on the path
import lesson27
import lesson28

results = []


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson30.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson30.py"
                  f" (answers30.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson30.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {str(error).splitlines()[0]}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def close(a, b, tol=1e-4):
    a, b = (x.detach().item() if torch.is_tensor(x) else x for x in (a, b))
    return abs(a - b) < tol


# --- a tiny model: your Lesson 25 Qwen3, with 10 phrases for tokens ------------------------------

VOCAB = ["<|endoftext|>", " \\boxed{83}", " \\boxed{38}", " \\boxed{8}", " \\boxed{3}", " 83", " The answer is",
         " So", "Q", ":"]
PROMPT = [8, 9, 9]
TOY_CFG = dict(vocab_size=len(VOCAB), context_length=64, emb_dim=32, n_heads=2, n_kv_groups=1, head_dim=16,
               n_layers=2, hidden_dim=64, qk_norm=True, rope_base=10000.0, dtype=torch.float32)
EXAMPLE = {"problem": "Half the value of $3x-9$ is $x+37$. What is the value of $x$?", "answer": "83"}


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


def p_box83(model):
    """The probability that the reply starts with \\boxed{83}."""
    with torch.no_grad():
        return torch.softmax(model(torch.tensor([PROMPT]))[0, -1], dim=-1)[1].item()


# --- the book's chapter 6 code, for comparison (reasoning_from_scratch/ch06.py and its script) ----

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
    return torch.sum(selected[prompt_len - 1:])


def book_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def book_compute_grpo_loss(model, tokenizer, example, device, num_rollouts, max_new_tokens, temperature, top_p,
                           skip_zero_adv=False):
    rewards, samples, rollouts = [], [], []
    prompt = lesson27.render_prompt(example["problem"])
    was_training = model.training
    model.eval()
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = book_sample_response(model, tokenizer, prompt, device, max_new_tokens,
                                                           temperature, top_p)
        reward = book_reward(text, example["answer"])
        rewards.append(reward)
        rollouts.append((token_ids, prompt_len))
        samples.append({"text": text, "reward": reward, "gen_len": token_ids.numel() - prompt_len})
    if was_training:
        model.train()
    advantages = book_advantages(torch.tensor(rewards, device=device))
    if skip_zero_adv and torch.allclose(advantages, torch.zeros_like(advantages), atol=1e-8, rtol=0.0):
        return {"loss": 0.0, "rewards": rewards, "samples": samples, "loss_tensor": None}
    logps = torch.stack([book_sequence_logprob(model, ids, n) for ids, n in rollouts])
    loss = -(advantages.detach() * logps).mean()
    return {"loss": loss.item(), "rewards": rewards, "samples": samples, "loss_tensor": loss}


def book_train(model, math_data, steps, num_rollouts, max_new_tokens, temperature, top_p, lr):
    """The book's script loop, with its --skip-zero-advantage-updates."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    history = []
    for step in range(steps):
        stats = book_compute_grpo_loss(model, TOKENIZER, math_data[step % len(math_data)], "cpu", num_rollouts,
                                       max_new_tokens, temperature, top_p, skip_zero_adv=True)
        if stats["loss_tensor"] is not None:
            optimizer.zero_grad()
            stats["loss_tensor"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        history.append((stats["rewards"], [s["text"] for s in stats["samples"]]))
    return history


def grads(model):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]


def same_tensors(a, b, tol=1e-6):
    return all(torch.allclose(x, y, atol=tol, rtol=1e-5) for x, y in zip(a, b))


# --- 1. the reward ------------------------------------------------------------------------------

def test_reward():
    rollouts = [r"\boxed{83}", r"The correct answer is \boxed{83}", r"The final answer is 83", r"We get \boxed{38}"]
    got = [L.reward_rlvr(text, "83") for text in rollouts]
    if got == [0.0, 0.0, 0.0, 0.0]:
        raise AssertionError("no rollout got a reward, not even \\boxed{83}: grade the answer in the reply's box, "
                             "extract_final_candidate(answer_text, fallback=None)")
    if got[2] != 0.0:
        raise AssertionError(f"'The final answer is 83' got {got[2]}: without a box it should get 0. "
                             "extract_final_candidate(answer_text, fallback=None) looks in the box only")
    assert got == [1.0, 1.0, 0.0, 0.0], f"the chapter's four rollouts got {got}, not [1.0, 1.0, 0.0, 0.0]"
    more = [(r"so \boxed{\frac{28}{6}}", r"\frac{14}{3}", 1.0, "28/6 is 14/3"),
            (r"\boxed{4}, no: \boxed{6}", "6", 1.0, "the last box counts"),
            ("", "6", 0.0, "an empty reply"),
            (r"x = \boxed{6", "6", 0.0, "a box that never closes")]
    for text, truth, want, what in more:
        reward = L.reward_rlvr(text, truth)
        assert reward == want, f"{what}: {text!r} should get {want}, not {reward!r}"
        assert isinstance(reward, float), f"a reward should be a float, like 1.0, not {type(reward).__name__}"
    return "the chapter's four rollouts get 1, 1, 0, 0: 'The final answer is 83' has no box"


# --- 2. the advantages ----------------------------------------------------------------------------

def test_advantages():
    adv = L.compute_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.is_tensor(adv) and adv.shape == (4,), "one advantage per reward, as a tensor"
    if torch.allclose(adv, torch.tensor([0.5, 0.5, -0.5, -0.5]), atol=1e-3):
        raise AssertionError("that's each reward minus the mean: divide by the standard deviation (+ 1e-4) too")
    if torch.allclose(adv, torch.tensor([1.0, 1.0, -1.0, -1.0]), atol=1e-3):
        raise AssertionError("±1.0 is the standard deviation that divides by n (unbiased=False); the book's "
                             "rewards.std() divides by n - 1, which gives ±0.866")
    r = torch.tensor([1.0, 1.0, 0.0, 0.0])
    if torch.allclose(adv, (r - r.mean()) / r.std(), atol=1e-6):
        raise AssertionError("no + 1e-4: equal rewards would give 0 / 0 = nan. Divide by (rewards.std() + 1e-4)")
    if torch.allclose(adv, r / (r.std() + 1e-4), atol=1e-4):
        raise AssertionError("subtract the group's mean first: (rewards - rewards.mean()) / (...)")
    want = torch.tensor([0.8659, 0.8659, -0.8659, -0.8659])
    assert torch.allclose(adv, want, atol=1e-4), \
        f"[1, 1, 0, 0] should give {[round(x, 4) for x in want.tolist()]}, not {[round(x, 4) for x in adv.tolist()]}"
    for same in (torch.zeros(4), torch.ones(4)):
        adv = L.compute_advantages(same)
        if torch.isnan(adv).any():
            raise AssertionError(f"{same.tolist()} gave nan (0 / 0): add 1e-4 to the standard deviation")
        assert torch.equal(adv, torch.zeros(4)), f"equal rewards {same.tolist()} should give 0s, not {adv.tolist()}"
    adv = L.compute_advantages(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    want = (torch.tensor([1.0, 0.0, 0.0, 0.0]) - 0.25) / (0.5 + 1e-4)
    assert torch.allclose(adv, want, atol=1e-4), f"[1, 0, 0, 0] should give {want.tolist()}"
    return "[1, 1, 0, 0] gives ±0.866, the book's; 1 right of 4, +1.50 and -0.50; equal rewards, 0s"


# --- 3. a rollout's log-probability -------------------------------------------------------------------

def test_logprob():
    model = toy_model()
    token_ids, prompt_len = rollout(6, 5, 0)               # " The answer is 83", then the end
    try:
        logp = L.sequence_logprob(model, token_ids, prompt_len)
    except RuntimeError as error:
        if "dimension" in str(error):
            raise AssertionError("gather needs the index as a column, one row per position: "
                                 "token_ids[1:].unsqueeze(-1)") from None
        raise
    if not torch.is_tensor(logp):
        raise AssertionError("that's a Python number, and a number has no gradient: return the tensor itself "
                             "(no .item())")
    assert logp.dim() == 0, "one number for the whole rollout: the sum of the reply's log-probabilities"
    if logp.grad_fn is None:
        raise AssertionError("no gradient: return the tensor itself (no .item(), no torch.no_grad)")
    with torch.no_grad():
        logprobs = torch.log_softmax(model(token_ids.unsqueeze(0)).squeeze(0).float(), dim=-1)
    nxt = torch.stack([logprobs[t, token_ids[t + 1]] for t in range(len(token_ids) - 1)])
    own = torch.stack([logprobs[t, token_ids[t]] for t in range(len(token_ids) - 1)])
    mistakes = [(own[prompt_len - 1:].sum(), "those are each token's own log-probabilities: position t "
                                             "predicts token t + 1, so the index is token_ids[1:]"),
                (nxt[prompt_len - 1:].mean(), "that's the average: GRPO adds them up (torch.sum)"),
                (nxt.sum(), "that's the whole text, prompt too: only the reply's tokens, from prompt_len - 1"),
                (nxt[prompt_len:].sum(), "one token short: the prompt's last position (prompt_len - 1) "
                                         "predicts the reply's first token")]
    want = nxt[prompt_len - 1:].sum()
    if not close(logp, want, 1e-5):
        for value, hint in mistakes:
            if close(logp, value, 1e-5):
                raise AssertionError(hint)
        raise AssertionError(f"the log-probability should be {want.item():.4f}, not {logp.item():.4f}")
    logp.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()), "no gradient reached"
    return f"a 3-token reply after a 3-token prompt: {logp.item():.3f}, a sum of 3 log-probabilities, with gradients"


# --- 4. the GRPO loss ------------------------------------------------------------------------------------

def test_loss():
    advantages = torch.tensor([0.8659, 0.8659, -0.8659, -0.8659])
    logps = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677], requires_grad=True)     # the book's numbers
    loss = L.grpo_loss(advantages, logps)
    assert torch.is_tensor(loss) and loss.dim() == 0, "one number, as a tensor"
    if close(loss, 2.5764, 1e-3):
        raise AssertionError("+2.5764: optimizers make the loss smaller, so GRPO's loss needs a minus in front")
    if close(abs(loss.item()), 10.3058, 1e-2):
        raise AssertionError("that's the sum over the rollouts: the book takes the mean")
    assert close(loss, -2.5764, 1e-3), f"the chapter's numbers give -2.5764 (the book's), not {loss.item():.4f}"
    loss.backward()
    assert torch.allclose(logps.grad, -advantages / 4, atol=1e-6), "each log-probability's gradient: -A / 4"
    adv = advantages.clone().requires_grad_()
    L.grpo_loss(adv, logps.detach().clone().requires_grad_()).backward()
    if adv.grad is not None:
        raise AssertionError("a gradient flowed into the advantages: they're fixed numbers, advantages.detach()")
    return "the chapter's four log-probabilities give -2.5764, the book's; the right rollouts are pushed up"


# --- 5. the book's GRPO loss for one problem ---------------------------------------------------------------

def test_compute_grpo_loss():
    model, book = toy_model(), toy_model()
    for seed in range(7, 40):                      # a seed whose 4 rollouts aren't all right or all wrong
        torch.manual_seed(seed)
        ref = book_compute_grpo_loss(book, TOKENIZER, EXAMPLE, "cpu", 4, 3, 1.0, 1.0)
        if len(set(ref["rewards"])) > 1:
            break
    torch.manual_seed(seed)
    mine = L.compute_grpo_loss(model, TOKENIZER, EXAMPLE, "cpu", num_rollouts=4, max_new_tokens=3,
                               temperature=1.0, top_p=1.0)
    texts = [s["text"] for s in mine["samples"]]
    assert texts == [s["text"] for s in ref["samples"]], f"other rollouts than the book's code: {texts}"
    assert mine["rewards"] == ref["rewards"], f"rewards {mine['rewards']}, the book's {ref['rewards']}"
    assert close(mine["loss"], ref["loss"], 1e-5), f"loss {mine['loss']:.5f}, the book's {ref['loss']:.5f}"
    mine["loss_tensor"].backward()
    ref["loss_tensor"].backward()
    assert same_tensors(grads(model), grads(book)), "the same loss, but other gradients than the book's"
    right = sum(r == 1.0 for r in mine["rewards"])
    return f"4 rollouts of a tiny model, {right} right: the same rewards, loss ({mine['loss']:.4f}) and gradients"


# --- 6. the backward pass, one rollout at a time ----------------------------------------------------------

def test_one_at_a_time():
    rollouts = [rollout(1, 0), rollout(7, 1, 0), rollout(5, 0), rollout(2, 0)]
    advantages = book_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    model, book = toy_model(), toy_model()
    ref = -(advantages * torch.stack([book_sequence_logprob(book, ids, n) for ids, n in rollouts])).mean()
    ref.backward()
    want = grads(book)
    total = L.backward_one_at_a_time(model, rollouts, advantages)
    got = grads(model)
    if not same_tensors(got, want):
        for factor, hint in [(-1, "the gradient points the wrong way: each term is minus advantage times logp"),
                             (len(rollouts), f"{len(rollouts)} times too big: divide each term by the number of "
                                             "rollouts (the mean's 1/n)"),
                             (-len(rollouts), "the wrong sign and too big: -(advantage * logp) / len(rollouts)")]:
            if same_tensors(got, [factor * g for g in want], 1e-5):
                raise AssertionError(hint)
        raise AssertionError("other gradients than the book's loss.backward()")
    assert close(total, ref.item(), 1e-5), f"it returned {total:.5f}, but the loss is {ref.item():.5f}"
    half = [rollout(1, 0), rollout(1, 0), rollout(5, 0), rollout(5, 0)]
    calls = []
    real = L.sequence_logprob
    L.sequence_logprob = lambda *args: calls.append(1) or real(*args)
    try:
        model.zero_grad()
        L.backward_one_at_a_time(model, half, torch.tensor([1.0, 0.0, 0.0, -1.0]))
    finally:
        L.sequence_logprob = real
    assert len(calls) == 2, "a rollout with advantage 0 adds nothing, so it needs no forward pass"
    return "4 rollouts, one at a time: the same gradients as the book's one backward pass"


# --- 7. a training step ------------------------------------------------------------------------------------

def test_step():
    fixed = {"same": ([rollout(1, 0), rollout(1, 0), rollout(1, 0), rollout(1, 0)], [1.0, 1.0, 1.0, 1.0]),
             "mixed": ([rollout(1, 0), rollout(7, 1, 0), rollout(5, 0), rollout(2, 0)], [1.0, 1.0, 0.0, 0.0]),
             "mixed2": ([rollout(3, 0), rollout(1, 0), rollout(7, 5, 0), rollout(6, 0)], [0.0, 1.0, 0.0, 0.0])}
    real = L.sample_rollouts

    def scripted(name):
        rollouts, rewards = fixed[name]
        samples = [{"text": "", "reward": r, "gen_len": len(ids) - n} for (ids, n), r in zip(rollouts, rewards)]
        return lambda *args, **kwargs: (rollouts, rewards, samples)

    def reference(names, clip):
        book = toy_model()
        optimizer = torch.optim.AdamW(book.parameters(), lr=1e-2)
        for name in names:
            rollouts, rewards = fixed[name]
            optimizer.zero_grad()
            advantages = book_advantages(torch.tensor(rewards))
            logps = torch.stack([book_sequence_logprob(book, ids, n) for ids, n in rollouts])
            (-(advantages * logps).mean()).backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(book.parameters(), 1.0)
            optimizer.step()
        return [p.detach().clone() for p in book.parameters()]

    model = toy_model()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    try:
        L.sample_rollouts = scripted("same")
        stats = L.grpo_step(model, optimizer, TOKENIZER, EXAMPLE, "cpu")
        if stats["updated"] or optimizer.state:
            raise AssertionError("4 rewards of 1.0, all advantages 0: grpo_step should return before any update "
                                 "(torch.all(advantages == 0))")
        L.sample_rollouts = scripted("mixed")
        stats = L.grpo_step(model, optimizer, TOKENIZER, EXAMPLE, "cpu")
        if not stats["updated"]:
            raise AssertionError("rewards 1, 1, 0, 0 skipped the update: skip only when ALL the advantages are 0")
        L.sample_rollouts = scripted("mixed2")
        L.grpo_step(model, optimizer, TOKENIZER, EXAMPLE, "cpu")
    finally:
        L.sample_rollouts = real
    after = [p.detach().clone() for p in model.parameters()]
    if same_tensors(after, before, 0):
        raise AssertionError("the weights didn't move: optimizer.step() after the clipping")
    want, unclipped = reference(["mixed", "mixed2"], True), reference(["mixed", "mixed2"], False)
    if not same_tensors(after, want, 1e-4):
        if same_tensors(after, unclipped, 1e-4):
            raise AssertionError("that's the update without clipping: torch.nn.utils.clip_grad_norm_("
                                 "model.parameters(), 1.0), before optimizer.step()")
        raise AssertionError("other weights than the book's step: zero_grad, backward, clip to 1.0, then step")
    return "4 equal rewards: no update; 1, 1, 0, 0: clipped, then AdamW, the same weights as the book's step"


# --- 8. GRPO teaches a tiny model ---------------------------------------------------------------------------

TOY_RUN = {}


def test_training():
    model, book = toy_model(), toy_model()
    start = p_box83(model)
    history = []

    def after_step(step, steps, stats, seconds):
        history.append((stats["rewards"], [s["text"] for s in stats["samples"]], stats["updated"]))

    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(123)
        L.train_rlvr_grpo(model, TOKENIZER, [EXAMPLE], "cpu", steps=30, num_rollouts=4, max_new_tokens=3,
                          temperature=1.0, top_p=1.0, lr=3e-3, checkpoint_every=0, checkpoint_dir=folder,
                          csv_log_path=Path(folder) / "metrics.csv", after_step=after_step)
        rows = (Path(folder) / "metrics.csv").read_text().splitlines()
    assert len(history) == 30 and len(rows) == 31, "30 steps, one CSV row each"
    torch.manual_seed(123)
    ref = book_train(book, [EXAMPLE], 30, 4, 3, 1.0, 1.0, 3e-3)
    assert [h[0] for h in history] == [r[0] for r in ref], "other rewards than the book's training script"
    assert same_tensors(list(model.parameters()), list(book.parameters()), 1e-4), \
        "the same rollouts, but other weights than the book's training script"
    end = p_box83(model)
    rewards = [sum(h[0]) / len(h[0]) for h in history]
    assert sum(rewards[-10:]) > sum(rewards[:10]) and end > start + 0.3, "training didn't raise the reward"
    TOY_RUN.update(rewards=rewards, start=start, end=end, updated=[h[2] for h in history])
    return (f"30 steps: the reward went from {sum(rewards[:5]) / 5:.2f} (steps 1 to 5) to {sum(rewards[-5:]) / 5:.2f}"
            f" (26 to 30); the same weights as the book's training script")


print("Lesson 30 checker\n")
check("1. the reward", test_reward)
check("2. the advantages", test_advantages)
check("3. a rollout's log-probability", test_logprob)
check("4. the GRPO loss", test_loss)
check("5. the book's GRPO loss for one problem", test_compute_grpo_loss, needs=(1, 2, 3, 4))
check("6. the backward pass, one rollout at a time", test_one_at_a_time, needs=(3,))
check("7. a training step", test_step, needs=(2, 3, 6))
check("8. GRPO teaches a tiny model to answer \\boxed{83}", test_training, needs=(1, 2, 3, 6, 7))
print(f"\nScore: {sum(results)}/{len(results)}")

if TOY_RUN:
    r, updated = TOY_RUN["rewards"], TOY_RUN["updated"]
    print("\nWhat GRPO did to the tiny model in test 8 (one problem, 4 rollouts a step, the answer is 83)")
    print(f"  {'steps':<12}{'reward':<10}{'updates (the others had 4 equal rewards)'}")
    for lo in (0, 10, 20):
        print(f"  {f'{lo + 1} to {lo + 10}':<12}{sum(r[lo:lo + 10]) / 10:<10.2f}{sum(updated[lo:lo + 10])} of 10")
    print(f"  A reply that starts with \\boxed{{83}}: probability {TOY_RUN['start']:.2f} before, "
          f"{TOY_RUN['end']:.2f} after. The model never saw the answer, only its rewards.")
    print("\nMemory on your Mac for Qwen3 0.6B (what exercise 6 saves)")
    print("  the weights, their gradients and AdamW's two averages: 1.2 + 1.2 + 2.4 = 4.8 GB")
    print("  the activations of one 600-token rollout: about 2.3 GB")
    print("  the book's backward, 4 rollouts at once: about 4.8 + 9.2 = 14 GB; one at a time: about 7 GB")

if all(results):
    print("\nNext (about 35 minutes; downloads MATH's training problems, 11 MB, once):")
    print("  python demo30.py")
    print("  (it keeps your Mac awake until it's done; Ctrl+C stops the training early and scores it)")
