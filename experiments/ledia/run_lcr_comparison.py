
import csv
import sys
import time
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
project = here.parents[1]
sys.path.insert(0, str(project))

from retrieval.api import retrieve
from retrieval.improved_api import retrieve_improved
from retrieval.ollama_generate import generate as ollama_generate

# Load the same 10 questions used in the original experiment.
with open(here / "questions.csv", encoding="utf-8-sig") as f:
    questions = list(csv.DictReader(f))
    questions = questions[:3]

# Count all LLM generation calls made by LCR.
llm_calls = 0

def counted_generate(prompt, temperature=0.0):
    global llm_calls
    llm_calls += 1
    return ollama_generate(prompt, temperature)


BUDGET = 1500
CUTOFF = -20.0
LCR_K = 2

# Warm up the original CrossEncoder before measuring.
print("Loading and warming up the retrieval model...")
retrieve(questions[0]["question"], BUDGET, min_score=CUTOFF)

versions = {
    "Baseline": [],
    "Baseline + LCR": [],
}

times = {
    "Baseline": [],
    "Baseline + LCR": [],
}

# Run both methods on exactly the same questions.
for index, row in enumerate(questions[:3], start=1):
    question = row["question"]
    expected = row["expected"].strip().lower()

    print(f"\nQuestion {index}/{len(questions)}: {question}")

    start = time.perf_counter()
    baseline = retrieve(question, BUDGET, min_score=CUTOFF)
    times["Baseline"].append(time.perf_counter() - start)
    versions["Baseline"].append((baseline, expected))

    start = time.perf_counter()
    improved = retrieve_improved(
        question,
        BUDGET,
        min_score=CUTOFF,
        generate=counted_generate,
        lcr_k=LCR_K,
    )
    times["Baseline + LCR"].append(time.perf_counter() - start)
    versions["Baseline + LCR"].append((improved, expected))

    print("  Baseline:", [p["title"] for p in baseline["passages"]])
    print("  LCR:     ", [p["title"] for p in improved["passages"]])

# Evaluate policy retrieval and correct missing detection.
lines = []

for name in versions:
    correct_policy = 0
    correct_missing = 0
    mistakes = []

    for row, (result, expected) in zip(questions, versions[name]):
        titles = [
            p["title"].strip().lower()
            for p in result["passages"]
        ]

        if expected == "missing":
            correct = not titles
            if correct:
                correct_missing += 1
        else:
            correct = expected in titles
            if correct:
                correct_policy += 1

        if not correct:
            mistakes.append(
                f"  {row['question']} -> got {titles or 'nothing'}"
            )

    policy_total = sum(
        r["expected"].strip().lower() != "missing"
        for r in questions
    )
    missing_total = len(questions) - policy_total

    lines.extend([
        f"\n{name}",
        f"Right policy found: {correct_policy}/{policy_total}",
        f"Correctly said missing: {correct_missing}/{missing_total}",
        f"Median time: {median(times[name]):.3f} seconds",
        "Mistakes:",
        "\n".join(mistakes) or "  none",
    ])

lines.extend([
    "\nLCR configuration:",
    f"k = {LCR_K}",
    f"CrossEncoder cutoff = {CUTOFF}",
    f"Total LLM generation calls = {llm_calls}",
])

report = "\n".join(lines)

print("\n" + "=" * 45)
print(report)

output = here / "lcr_comparison_results.txt"
output.write_text(report, encoding="utf-8")
print(f"\nResults saved to: {output}")
