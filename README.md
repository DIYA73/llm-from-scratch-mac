# LLMs from scratch on a 16 GB Mac

[![checks](https://github.com/DIYA73/llm-from-scratch-mac/actions/workflows/checks.yml/badge.svg)](https://github.com/DIYA73/llm-from-scratch-mac/actions/workflows/checks.yml)

Eighteen hands-on lessons in which I build GPT-2 and Qwen3 in PyTorch, fine-tune, align and speed them up, then teach Qwen3 to reason. Everything ran on a MacBook Pro with an Apple M5 (10-core GPU) and 16 GB of unified memory, on PyTorch's MPS backend.

Lessons 15–22 follow Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch): chapters 2–7 and appendices D and E. Lessons 23–26 use the same repository's bonus material: KV caches, Qwen3 from scratch, and DPO. Lessons 27–32 follow his [Build a Reasoning Model (From Scratch)](https://github.com/rasbt/reasoning-from-scratch), chapters 3–8: grading answers, inference-time scaling, reinforcement learning with GRPO, and distillation.

## Results on my Mac

| Lesson | What it builds | Result |
| --- | --- | --- |
| 15 | Tokenizer, next-token windows, a tiny language model (ch. 2) | Checker 5/5 |
| 16 | Attention: causal mask, one head, multi-head (ch. 3) | Checker 5/5 |
| 17 | The GPT-2 architecture (ch. 4) | Checker 5/5 |
| 18 | OpenAI's GPT-2 weights in my model; temperature and top-k (ch. 5) | Checker 5/5 |
| 19 | GPT-2 fine-tuned as a spam classifier (ch. 6) | Test accuracy 95.67%, the book's number |
| 20 | GPT-2 medium (406M) instruction-tuned, every weight (ch. 7) | 5.15 min with gradient checkpointing; first 3 test answers match the book |
| 21 | LoRA from scratch (app. E) | 2.1% of weights trained; test accuracy 97.33% (book 96.67%); 10.7 MB adapter |
| 22 | Warmup, cosine decay, gradient clipping (app. D) | Best validation loss 6.12, against 6.60 for the plain loop |
| 23 | A KV cache for GPT-2 | 300 tokens 5.7× faster (19 → 110 tokens/s), same output |
| 24 | Qwen3 0.6B from scratch, with Qwen's real weights | Matches Hugging Face's Qwen3 to within 2e-06; 15.4 tokens/s (book 14.87) |
| 25 | A KV cache for Qwen3, and a chat that remembers | 27.7 → 55.6 tokens/s on the GPU (book 14.87 → 52.38) |
| 26 | DPO preference tuning of the lesson 20 model | Validation loss 0.609, reward margin 2.02 (book 0.610, 1.975) |

### Reasoning models

MATH-500 scores here are on its first 10 problems, greedy unless noted, so one problem is 10 points; the book's are on all 500.

| Lesson | What it builds | Result |
| --- | --- | --- |
| 27 | A math-answer grader (SymPy) and MATH-500 scores for Qwen3 0.6B (ch. 3) | Base model 3/10 at 96 tokens a reply, thinking model 7/10 at 1,045 (the book on a Mac Mini M4: 2/10 and 8/10) |
| 28 | Chain-of-thought prompts, temperature, top-p, self-consistency votes (ch. 4) | Base model: greedy 3/10, step by step 5/10, a vote of 5 replies 5/10 (the book on all 500: 15.2%, 40.6%, 48.0%) |
| 29 | Confidence scores, best-of-N, self-refinement (ch. 5) | From the same 5 replies: a vote 5/10, ties broken by the rules 6/10, best of 5 by confidence 5/10; self-refinement 3/10 before and after |
| 30 | GRPO training of Qwen3 0.6B Base, with lesson 27's grader as the reward (ch. 6) | 50 steps in 22 minutes, reward per 10 steps 0.20, 0.57, 0.70, 0.80, 0.57; MATH-500 3/10 → 6/10 at 508 tokens a reply |
| 31 | Clipped policy ratios, a KL term and a format reward (ch. 7) | The first run collapsed to 7-token replies (3/10); with lesson 22's warmup, reward per 10 steps 0.11, 0.47, 0.57, 0.76, 0.69 and 5/10 at 561 tokens |
| 32 | Distillation: Qwen3 0.6B Base trained on DeepSeek-R1's replies (ch. 8) | The book's data numbers exactly, and its 20-step run to within 0.004; 400 steps: validation loss 0.950 → 0.669; 3/10, like the book's model after its full epoch |

## Fitting DPO into 16 GB

The book's DPO loop ran out of GPU memory just after step 90 of 116. Autograd kept the rejected answers' gradients for every parameter (1.6 GB) while it worked back through the chosen answers, and the optimizer step and evaluation ran with every gradient alive. `lesson26/demo26.py` sends both answers through the model as one batch and runs AdamW inside the backward pass with `register_post_accumulate_grad_hook`. That cuts the peak by about 1 GB with the same results, and all 116 steps ran in 5.06 minutes.

## A collapse on the first update

Lesson 31's first GRPO run collapsed after its first update: from step 3 on, its replies were guesses of 6 or 7 tokens, and it scored 3/10 on MATH-500. AdamW's first update moves each weight by about the learning rate, in the gradient's direction, and in bfloat16 a move under half the gap to the next representable number rounds away. On my Mac one update at 1e-5 changed 9.6% of the weights and moved log-probabilities by up to 12.5; at 1e-6 it changed 1.2% and moved them by up to 0.22. That first full-size update came on a problem whose only right reply was a 7-token guess, so the model jumped to short guesses. Lesson 22's warmup (1e-6 at the first update, up to 1e-5 by the 11th) fixed it: the reward climbed to 0.76 and the replies to about 380 tokens.

## Out of memory with 4.8 GB of tensors

Lesson 32 trains on one teacher reply of up to 2,048 tokens at a time, and the GPU ran out of memory three times, at steps 56, 154 and 210. Long replies weren't the cause (step 154 was 624 tokens). Between steps the GPU held up to 12.4 GB, even after `torch.mps.empty_cache()`, for 4.8 GB of weights, gradients and AdamW's averages. On Apple GPUs, PyTorch packs tensors of 10 to 512 MB into 1 GB blocks and gives a block back to macOS only once it's empty. `optimizer.zero_grad()` frees the gradients every step (its default is `set_to_none=True`), and the next backward pass makes them again among that step's temporary tensors, so block after block stayed taken. `lesson32/demo32.py` makes the gradients once and zeroes them in place, creates AdamW's averages on a cleared GPU, and clears the cache after every step. The GPU then held 4.9 GB between steps and at most 10.2 GB, with the same numbers (checked bit for bit on the CPU).

## Each lesson

- `lessonNN.py`: the lesson's code, written as exercises with blanks, here filled in
- `checkNN.py`: offline tests of that code, with hints that point at the line to fix
- `demoNN.py`: the full run, compared with the book's numbers where the book has them
- Some lessons add a small app: `classify19.py`, `ask20.py`, `judge20.py`, `classify21.py`, `chat24.py`, `chat25.py`, `ask26.py`

## Running it

Tested with Python 3.12, PyTorch 2.15 and transformers 5.24.1.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd lesson26
python check26.py
python demo26.py
```

`python run_checks.py`, from the repository's main folder, runs every lesson's checker. GitHub Actions runs it on every pull request and on `main`.

Keep the lesson folders side by side: later lessons import earlier ones. Run the demos in order the first time, because some need an earlier demo's output: lesson 21 compares with lesson 19's classifier, lesson 26 starts from lesson 20's model, and lessons 28–32 put their scores next to the earlier lessons' logs. On the first run the demos download what they need: GPT-2 and Qwen3 weights from Hugging Face, and the books' datasets. The long runs (lessons 30–32) save as they go: after a crash or Ctrl+C, the same command carries on from the last save.

## Credits

- Code adapted from Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) and [reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) (both Apache License 2.0) and his two books.
- The lesson files were written with Claude (Anthropic) as my tutor. Every result above comes from my own runs.
- Model weights (OpenAI's GPT-2, Qwen3 0.6B), the books' checkpoints and the datasets are downloaded at run time and aren't included here.

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
