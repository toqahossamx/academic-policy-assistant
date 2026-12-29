import csv, sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from retrieval.api import retrieve

with open(here / "questions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

for k in [1, 3, 5]:
    found = missing = characters = 0
    for row in rows:
        passages = retrieve(row["question"], 1500, top_k=k)["passages"]
        titles = [p["title"].strip().lower() for p in passages]
        expected = row["expected"].strip().lower()
        found += expected in titles
        missing += expected == "missing" and not titles
        characters += sum(len(p["text"]) for p in passages)
    print(f"Keep {k}: right rule {found}/7, missing {missing}/3, "
          f"average text {characters / len(rows):.0f} characters")