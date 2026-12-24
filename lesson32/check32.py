"""Checker for Lesson 32 (no download needed).  Run:  python check32.py"""
import contextlib
import io
import random
import tempfile
import traceback
from pathlib import Path

import torch

import lesson32 as L
import lesson25                  # importing lesson32 put lessons 24 to 31 on the path
import lesson30

results = []
notes = {}


def lesson_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    mine = [f for f in frames if f.filename.endswith("lesson32.py")]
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
            print(f"  ❌ {name}: fill in the ____ on line {frame.lineno} of lesson32.py"
                  f" (answers32.py has it on line {frame.lineno} too)")
        else:
            print(f"  ❌ {name}: {type(error).__name__}: {error}  (lesson32.py, line {frame.lineno})")
        results.append(False)
    except Exception as error:
        frame = lesson_frame(error)
        where = f"{frame.filename.split('/')[-1]}, line {frame.lineno}"
        print(f"  ❌ {name}: {type(error).__name__}: {str(error).splitlines()[0]}  ({where})")
        results.append(False)
    else:
        print(f"  ✅ {name}" + (f"  ({note})" if note else ""))
        results.append(True)


def close(a, b, tol=1e-5):
    a = a.detach().item() if torch.is_tensor(a) else a
    b = b.detach().item() if torch.is_tensor(b) else b
    return abs(a - b) < tol


# --- a tokenizer and a tiny model for the tests -----------------------------------------------------

class ChatToyTokenizer:
    """One token per character, and a chat wrapper of two marker tokens around a text (START, END), the way
    the reasoning tokenizer wraps a prompt as the user's turn and opens the assistant's."""
    apply_chat_template = True
    eos_token_id = 1
    START, END = 2, 3

    def encode(self, text, chat_wrapped=None):
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template
        ids = [10 + ord(c) % 90 for c in text]
        return [self.START] + ids + [self.END] if chat_wrapped else ids


TOY = ChatToyTokenizer()
TOY_CFG = dict(vocab_size=16, context_length=64, emb_dim=32, n_heads=2, n_kv_groups=1, head_dim=16, n_layers=2,
               hidden_dim=64, qk_norm=True, rope_base=10000.0, dtype=torch.float32)
ROW = {"problem": "Compute 1/2 + 1/6.", "gtruth_answer": "2/3",
       "message_thinking": "  I will use a common denominator.\n",
       "message_content": " The final answer is \\boxed{\\tfrac{2}{3}}. "}


def toy_model(seed=1):
    torch.manual_seed(seed)
    return lesson25.Qwen3Model(TOY_CFG)


def toy_examples(n, seed=0, prompt_len=3):
    """Replies the tiny model can learn: each token is the one before it plus 1 (4 to 15, then 4 again)."""
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        start, length = rng.randrange(12), prompt_len + rng.randrange(4, 9)
        examples.append({"token_ids": [4 + (start + i) % 12 for i in range(length)], "prompt_len": prompt_len})
    return examples


def params(model):
    return [p.detach().clone() for p in model.parameters()]


def same(a, b, tol=0.0):
    return all(torch.allclose(x, y, atol=tol, rtol=0) if tol else torch.equal(x, y) for x, y in zip(a, b))


# --- the book's chapter 8 code, for comparison (reasoning_from_scratch/ch08.py) ------------------------

def book_format_distilled_answer(entry):
    content = str(entry["message_content"]).strip()
    if not content:
        raise ValueError("Missing non-empty 'message_content' field.")
    thinking = str(entry["message_thinking"]).strip()
    return f"<think>{thinking}</think>\n\n{content}"


def book_build_examples(data, tokenizer):
    examples, skipped = [], 0
    for entry in data:
        try:
            prompt = L.render_prompt(entry["problem"])
            prompt_ids = tokenizer.encode(prompt)
            answer_ids = tokenizer.encode(book_format_distilled_answer(entry), chat_wrapped=False)
            token_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
            if len(token_ids) < 2:
                skipped += 1
                continue
            examples.append({"token_ids": token_ids, "prompt_len": len(prompt_ids)})
        except (KeyError, TypeError, ValueError):
            skipped += 1
    return examples, skipped


def book_compute_example_loss(model, example, device):
    token_ids, prompt_len = example["token_ids"], example["prompt_len"]
    input_ids = torch.tensor(token_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    target_ids = torch.tensor(token_ids[1:], dtype=torch.long, device=device)
    logits = model(input_ids).squeeze(0)
    answer_start = max(prompt_len - 1, 0)
    return torch.nn.functional.cross_entropy(logits[answer_start:], target_ids[answer_start:])


@torch.no_grad()
def book_evaluate_examples(model, examples, device):
    was_training = model.training
    model.eval()
    total = sum(book_compute_example_loss(model, ex, device).item() for ex in examples)
    if was_training:
        model.train()
    return total / len(examples)


def book_train_distillation(model, train_examples, val_examples, device, epochs=2, lr=5e-6, grad_clip_norm=None,
                            seed=123, log_every=50, checkpoint_dir="checkpoints", csv_log_path=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    global_step, rng, csv_log_path = 0, random.Random(seed), Path(csv_log_path)
    for epoch in range(1, epochs + 1):
        epoch_examples = list(train_examples)
        rng.shuffle(epoch_examples)
        for example in epoch_examples:
            global_step += 1
            optimizer.zero_grad()
            loss = book_compute_example_loss(model, example, device)
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            if log_every and global_step % log_every == 0:
                val_loss = book_evaluate_examples(model, val_examples, device)
                model.train()
                if not csv_log_path.exists():
                    csv_log_path.write_text("epoch,total_steps,train_loss,val_loss\n", encoding="utf-8")
                with csv_log_path.open("a", encoding="utf-8") as f:
                    f.write(f"{epoch},{global_step},{loss.item():.6f},{val_loss:.6f}\n")
    return model


# --- the tests ---------------------------------------------------------------------------------------

def test_format():
    want = "<think>I will use a common denominator.</think>\n\nThe final answer is \\boxed{\\tfrac{2}{3}}."
    got = L.format_distilled_answer(ROW)
    if got != want:
        if got.replace("\n", "") == want.replace("\n", ""):
            raise AssertionError(f"between </think> and the answer: two line breaks, \"\\n\\n\" (got {got!r})")
        if "<think>" not in got or "</think>" not in got:
            raise AssertionError(f"the thinking goes between <think> and </think> (got {got!r})")
        if got.index("The final answer") < got.index("I will use"):
            raise AssertionError(f"the thinking first, then the answer (got {got!r})")
        raise AssertionError(f"expected {want!r}, got {got!r}")
    assert got == book_format_distilled_answer(ROW)
    try:
        L.format_distilled_answer(dict(ROW, message_content="   "))
    except ValueError:
        pass
    else:
        raise AssertionError("an empty answer should raise ValueError (the given lines at the top do)")
    plain = L.format_distilled_answer(ROW, use_think_tokens=False)
    assert plain == "I will use a common denominator.\n\nThe final answer is \\boxed{\\tfrac{2}{3}}.", plain
    return "<think>, the thinking, </think>, a blank line, the answer: the book's; without the tags (8.2) too"


def test_build():
    rows = [ROW, dict(ROW, problem="What is 2+3?", message_thinking="Add.", message_content="\\boxed{5}"),
            {"problem": "no answer", "message_thinking": "hm"},                       # skipped: KeyError
            dict(ROW, message_content=""),                                             # skipped: ValueError
            {"problem": "no thinking", "message_content": "\\boxed{1}"}]               # skipped: KeyError
    try:
        examples, skipped = L.build_examples(rows, TOY)
    except TypeError as error:
        if "concatenate" in str(error):
            raise AssertionError("tokenizer.eos_token_id is a number: put it in a list of its own, "
                                 "[tokenizer.eos_token_id], to add it to the lists")
        raise
    want, want_skipped = book_build_examples(rows, TOY)
    if not examples and skipped == len(rows):
        raise AssertionError("every row was skipped: a line in the try failed for all of them (the except catches "
                             "TypeError). Most likely the end token: it's a number, so put it in a list of its own, "
                             "[tokenizer.eos_token_id]")
    assert len(examples) == 2 and skipped == want_skipped == 3, \
        f"2 examples and 3 skipped rows expected, got {len(examples)} and {skipped}"
    ex, ref = examples[0], want[0]
    ids = ex["token_ids"]
    prompt_ids = TOY.encode(L.render_prompt(ROW["problem"]))
    if ids.count(TOY.START) > 1:
        raise AssertionError("the reply got a chat wrapper of its own: the assistant's turn is already open, so "
                             "encode the reply with chat_wrapped=False")
    if ids[:len(prompt_ids)] != prompt_ids:
        raise AssertionError("the token IDs start with the prompt's, then the reply's")
    if ids[-1] != TOY.eos_token_id:
        raise AssertionError("the last token is the end token, tokenizer.eos_token_id")
    assert ids == ref["token_ids"], "the token IDs: the prompt's, the reply's, then the end token"
    if ex["prompt_len"] != ref["prompt_len"]:
        raise AssertionError(f"prompt_len is where the reply starts: the number of prompt tokens, len(prompt_ids) "
                             f"({ref['prompt_len']} here, got {ex['prompt_len']})")
    return (f"{len(ids)} tokens: {ex['prompt_len']} for the prompt in its chat wrapper, the reply, the end token; "
            "3 broken rows skipped")


def test_split():
    examples = [{"token_ids": [i], "prompt_len": 0} for i in range(40)]
    out = L.split_train_val(examples, val_size=25, seed=123)
    assert isinstance(out, tuple) and len(out) == 2, "return two lists: the training set, then the validation set"
    train, val = out
    book = list(examples)
    random.Random(123).shuffle(book)
    if (train, val) == (book[:25], book[25:]):
        raise AssertionError("the other way round: the first val_size examples are the validation set")
    if [e["token_ids"][0] for e in val] == list(range(25)):
        raise AssertionError("shuffle first (the given line does), then split the shuffled list")
    assert len(val) == 25 and len(train) == 15, \
        f"25 for validation and 15 for training, got {len(val)} and {len(train)}"
    assert val == book[:25] and train == book[25:], \
        "the split isn't the book's (random.Random(123), the first 25 aside)"
    assert [e["token_ids"][0] for e in examples] == list(range(40)), "leave the examples passed in as they were"
    return "the book's split: shuffled with random.Random(123), the first 25 aside for validation"


def test_loss():
    model = toy_model()
    model.eval()
    ex = {"token_ids": [5, 9, 7, 4, 12, 6, 15, 8], "prompt_len": 3}
    try:
        loss = L.compute_example_loss(model, ex, "cpu")
    except (RuntimeError, ValueError) as error:
        if "batch_size" in str(error) or "size" in str(error):
            raise AssertionError("the inputs and the targets don't line up: the input is every token but the last "
                                 "(token_ids[:-1]), the targets every token but the first (token_ids[1:])")
        raise
    assert torch.is_tensor(loss) and loss.dim() == 0, "the loss is one number (a 0-dimensional tensor)"
    want = book_compute_example_loss(model, ex, "cpu")
    ids = torch.tensor(ex["token_ids"])
    with torch.no_grad():
        logits = model(ids[:-1].unsqueeze(0)).squeeze(0)
        logp = torch.log_softmax(logits, dim=-1).gather(1, ids[1:].unsqueeze(-1)).squeeze(-1)
    if close(loss, -logp[3:].mean()):
        raise AssertionError("the reply's first token is predicted at the prompt's last position: start at "
                             "prompt_len - 1, not prompt_len")
    if close(loss, -logp.mean()):
        raise AssertionError("the prompt's tokens are in the loss: start at prompt_len - 1 (max(prompt_len - 1, 0))")
    if close(loss, -logp[2:].sum()):
        raise AssertionError("that's the sum: the loss is the mean over the reply's tokens (cross_entropy's default)")
    assert close(loss, want), f"expected {want.item():.4f} (the book's), got {loss.item():.4f}"
    seq = lesson30.sequence_logprob(model, ids, 3)
    assert close(loss, -seq / (len(ids) - 3)), "the loss should be minus sequence_logprob / the reply's length"
    assert close(L.evaluate_examples(model, [ex, toy_examples(1)[0]], "cpu"),
                 book_evaluate_examples(model, [ex, toy_examples(1)[0]], "cpu"))
    return (f"{loss.item():.4f} on a 5-token reply: the book's, and Lesson 30's sequence_logprob / 5 with its sign "
            f"turned ({-seq.item():.4f} / 5)")


def test_step():
    model, ref = toy_model(), toy_model()
    opt, ref_opt = torch.optim.AdamW(model.parameters(), lr=1e-2), torch.optim.AdamW(ref.parameters(), lr=1e-2)
    start = params(model)
    ex = toy_examples(1, seed=3)[0]
    out = L.distill_step(model, opt, ex, "cpu", grad_clip_norm=1.0)
    ref_opt.zero_grad()
    ref_loss = book_compute_example_loss(ref, ex, "cpu")
    ref_loss.backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    ref_opt.step()
    if same(params(model), start):
        if all(p.grad is None or not p.grad.any() for p in model.parameters()):
            raise AssertionError("nothing changed and there are no gradients: loss.backward(), then optimizer.step()")
        raise AssertionError("the weights didn't change: optimizer.step() comes after loss.backward()")
    assert isinstance(out, float), "distill_step returns the loss as a number (the given last line)"
    assert close(out, ref_loss), f"the loss returned should be {ref_loss.item():.4f}, got {out:.4f}"
    assert same(params(model), params(ref), tol=1e-7), "the weights after the step aren't the book's"
    return f"the book's step: the loss {out:.4f}, then the same weights after AdamW's update"


def test_train():
    train, val = toy_examples(6, seed=1), toy_examples(2, seed=2)
    mine, ref = toy_model(), toy_model()
    with tempfile.TemporaryDirectory() as tmp:
        mine_csv, ref_csv = Path(tmp) / "mine.csv", Path(tmp) / "ref.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            L.train_distillation(mine, train, val, "cpu", epochs=2, lr=1e-3, grad_clip_norm=1.0, seed=123, log_every=3,
                                 checkpoint_dir=None, csv_log_path=mine_csv)
        book_train_distillation(ref, train, val, "cpu", epochs=2, lr=1e-3, grad_clip_norm=1.0, seed=123, log_every=3,
                                csv_log_path=ref_csv)
        mine_rows, ref_rows = mine_csv.read_text().splitlines(), ref_csv.read_text().splitlines()
    assert same(params(mine), params(ref)), "after 12 steps the weights aren't the book's"
    assert mine_rows == ref_rows, f"the CSV log isn't the book's: {mine_rows[:2]} vs {ref_rows[:2]}"
    first, last = (float(r.split(",")[3]) for r in (ref_rows[1], ref_rows[-1]))
    notes["train"] = (first, last, len(ref_rows) - 1)
    return "2 epochs of 6 examples, 12 steps: the same weights and CSV rows as the book's loop"


def test_soft():
    torch.manual_seed(0)
    student, teacher = torch.randn(3, 5), torch.randn(3, 5) * 2
    got = L.soft_distillation_loss(student, teacher)
    s, t = torch.log_softmax(student, -1), torch.log_softmax(teacher, -1)
    want = torch.nn.functional.kl_div(s, t, log_target=True, reduction="batchmean")
    assert torch.is_tensor(got), "return a tensor (the mean of kl)"
    if got.dim() == 1:
        raise AssertionError("that's one KL per position: return their average, kl.mean()")
    if close(got, (s.exp() * (s - t)).sum(-1).mean()):
        raise AssertionError("that's KL(student || teacher): the teacher's probabilities weigh the sum, "
                             "teacher_logprobs.exp() * (teacher_logprobs - student_logprobs)")
    if close(got, (t.exp() * (t - s)).sum()):
        raise AssertionError("that's the sum over the positions: the loss is their average")
    if close(got, (t * (t - s)).sum(-1).mean()):
        raise AssertionError("weigh by the teacher's probabilities, teacher_logprobs.exp(), not its log-probabilities")
    assert close(got, want), f"expected {want.item():.4f} (torch's kl_div), got {got.item():.4f}"
    assert close(L.soft_distillation_loss(teacher, teacher), 0.0), "a student that agrees with its teacher: KL 0"
    notes["soft"] = want.item()
    return f"{got.item():.4f} on 3 positions of 5 tokens (torch's kl_div agrees); 0 for a student that agrees"


def test_hard_is_soft():
    torch.manual_seed(1)
    student = torch.randn(4, 6)
    targets = torch.tensor([2, 0, 5, 3])
    teacher = torch.nn.functional.one_hot(targets, 6).float() * 60.0          # sure of its own token
    soft = L.soft_distillation_loss(student, teacher)
    hard = torch.nn.functional.cross_entropy(student, targets)
    assert close(soft, hard, 1e-4), \
        f"KL with a sure teacher should be the cross-entropy: {soft.item():.4f} vs {hard.item():.4f}"
    return f"a teacher sure of its tokens: KL = cross-entropy = {hard.item():.4f}"


print("Lesson 32 checker\n")
check("1. the teacher's reply: <think>, the thinking, </think>, the answer", test_format)
check("2. a training example: the prompt, the reply and the end token", test_build, needs=(1,))
check("3. a validation set, put aside", test_split)
check("4. the loss: the cross-entropy on the reply's tokens", test_loss)
check("5. a training step on one reply", test_step, needs=(4,))
check("6. the book's training loop with your step", test_train, needs=(3, 4, 5))
check("7. soft distillation: KL(p_teacher || p_student)", test_soft)
check("8. hard distillation is soft distillation with a sure teacher", test_hard_is_soft, needs=(7,))

print(f"\nScore: {sum(results)}/{len(results)}")
if all(results):
    first, last, rows = notes["train"]
    print("\nWhat the tiny model shows")
    print(f"  Test 6's training, 12 steps on 6 replies: the validation loss went from {first:.3f} (step 3) to "
          f"{last:.3f} (step 12).")
    print("  Hard distillation needs only the teacher's text; soft needs its probabilities for every token at every")
    print("  position. For one 1,180-token reply that's 1,180 x 151,936 numbers, 0.7 GB in float32, against 5 KB of")
    print("  text: why the book, like DeepSeek for its small R1 models, distills from text.")
    print("\nNext (40 to 60 minutes; downloads DeepSeek-R1's 12,000 replies, 108 MB, once):")
    print("  python demo32.py")
    print("  (it keeps your Mac awake until it's done; Ctrl+C stops the training early and scores it)")
