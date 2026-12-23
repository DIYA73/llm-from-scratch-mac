# LLMs from scratch on a 16 GB Mac

Twelve hands-on lessons in which I build GPT-2 and Qwen3 in PyTorch, then fine-tune, align and speed them up. Everything ran on a MacBook Pro with an Apple M5 (10-core GPU) and 16 GB of unified memory, on PyTorch's MPS backend.

Lessons 15–22 follow Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch): chapters 2–7 and appendices D and E. Lessons 23–26 use the same repository's bonus material: KV caches, Qwen3 from scratch, and DPO.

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

## Fitting DPO into 16 GB

The book's DPO loop ran out of GPU memory just after step 90 of 116. Autograd kept the rejected answers' gradients for every parameter (1.6 GB) while it worked back through the chosen answers, and the optimizer step and evaluation ran with every gradient alive. `lesson26/demo26.py` sends both answers through the model as one batch and runs AdamW inside the backward pass with `register_post_accumulate_grad_hook`. That cuts the peak by about 1 GB with the same results, and all 116 steps ran in 5.06 minutes.

## Each lesson

- `lessonNN.py`: the lesson's code, written as exercises with blanks, here filled in
- `checkNN.py`: offline tests of that code, with hints that point at the line to fix
- `demoNN.py`: the full run, compared with the book's numbers where the book has them
- Some lessons add a small app: `classify19.py`, `ask20.py`, `judge20.py`, `classify21.py`, `chat24.py`, `chat25.py`, `ask26.py`

## Running it

Tested with Python 3.12, PyTorch 2.15 and transformers 5.24.1.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd lesson26
python check26.py
python demo26.py

Keep the lesson folders side by side: later lessons import earlier ones. Run the demos in order the first time, because some need an earlier demo's output: lesson 21 compares with lesson 19's classifier, and lesson 26 starts from lesson 20's model. On the first run the demos download what they need: GPT-2 and Qwen3 weights from Hugging Face, and the book's datasets.

## Credits

- Code adapted from Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache License 2.0) and his book.
- The lesson files were written with Claude (Anthropic) as my tutor. Every result above comes from my own runs.
- Model weights (OpenAI's GPT-2, Qwen3 0.6B) and datasets are downloaded at run time and aren't included here.

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
