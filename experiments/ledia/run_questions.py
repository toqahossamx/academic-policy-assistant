import csv, sys, time
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from retrieval.api import retrieve

with open(here / "questions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

retrieve(rows[0]["question"], 1500)  # load the models before timing

for name, min_score in [("WITHOUT reranker", None), ("cut-off 0", 0.0), ("cut-off -3", -3.0), ("cut-off -6", -6.0)]:
    answered = rejected = 0
    times, wrong = [], []
    for row in rows:
        start = time.perf_counter()
        result = retrieve(row["question"], 1500, min_score=min_score)
        times.append(time.perf_counter() - start)

        titles = [p["title"].strip().lower() for p in result["passages"]]
        expected = row["expected"].strip().lower()
        if expected == "missing" and not titles:
            rejected += 1
        elif expected in titles:
            answered += 1
        else:
            wrong.append(f"  {row['question']} -> got {titles or 'nothing'}")

    missing = sum(r["expected"].strip().lower() == "missing" for r in rows)
    print(f"\n{name}")
    print(f"Right rule found: {answered}/{len(rows) - missing}")
    print(f"Correctly said missing: {rejected}/{missing}")
    print(f"Median time: {median(times):.3f} seconds")
    print("Mistakes:")
    print("\n".join(wrong) or "  none")