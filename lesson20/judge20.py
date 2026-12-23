"""Lesson 20, optional: a bigger model grades your model's 110 test answers (the book's section 7.8).

This is "LLM as a judge": Llama 3 (8 billion parameters) reads each question, the correct answer
and your model's answer, and gives a score from 0 to 100. The book runs it with Ollama, a free
app that runs models on your Mac:
    brew install ollama        (or download the app from ollama.com)
    ollama serve               (leave it running in another terminal tab; the app does this itself)
    ollama pull llama3         (4.7 GB, once)
Then, after demo20.py:
    python judge20.py
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from lesson20 import format_input

HERE = Path(__file__).resolve().parent
RESPONSES = HERE / "instruction-data-with-response.json"
OLLAMA = "http://localhost:11434"
JUDGE = "llama3"


def query_model(prompt, model=JUDGE, url=OLLAMA + "/api/chat"):
    """The book's query_model: one question to the model, settings fixed so the answer repeats."""
    data = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "options": {"seed": 123, "temperature": 0, "num_ctx": 2048}}
    request = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"), method="POST")
    request.add_header("Content-Type", "application/json")
    reply = ""
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:                      # Ollama streams its answer, one JSON line at a time
            if line.strip():
                message = json.loads(line).get("message")
                if message:
                    reply += message["content"]
    return reply


if not RESPONSES.exists():
    sys.exit(f"{RESPONSES.name} is missing: run demo20.py first, it writes your model's answers.")
try:
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=5) as response:
        models = [m["name"] for m in json.load(response)["models"]]
except (urllib.error.URLError, OSError):
    sys.exit("Ollama isn't running. Start it with `ollama serve` in another terminal tab"
             " (or open the Ollama app), then run this again.")
if not any(name.split(":")[0] == JUDGE for name in models):
    sys.exit(f"Ollama doesn't have {JUDGE} yet. Get it once with:  ollama pull {JUDGE}   (4.7 GB)")

entries = json.loads(RESPONSES.read_text(encoding="utf-8"))
print(f"Llama 3 scores your model's {len(entries)} answers from 0 to 100\n")
for entry in entries[:3]:
    print(f"   {entry['instruction']}")
    print(f"      correct answer: {entry['output']}")
    print("      your model:     " + entry["model_response"].replace("\n", "\n" + " " * 22))
scores = []
for i, entry in enumerate(entries, 1):
    prompt = (
        f"Given the input `{format_input(entry)}` "
        f"and correct output `{entry['output']}`, "
        f"score the model response `{entry['model_response']}`"
        f" on a scale from 0 to 100, where 100 is the best score. "
        f"Respond with the integer number only."
    )
    score = query_model(prompt)
    try:
        scores.append(int(score))
    except ValueError:
        print(f"   could not read a score from: {score[:60]!r}")
    if i <= 3:
        print(f"   score for answer {i}: {score}")
    elif i % 22 == 0:
        print(f"   {i}/{len(entries)} scored")
print(f"\nNumber of scores: {len(scores)} of {len(entries)}")
print(f"Average score: {sum(scores) / max(len(scores), 1):.2f}   (the book: 49.45 for GPT-2 medium)")
