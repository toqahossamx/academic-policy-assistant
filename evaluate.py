"""Check held-out wording against a saved benchmark index."""

from knowledge.index import Index, MODELS
from pathlib import Path
import json
import csv

tests = [
    (
        "I was in hospital and couldn't sit my paper. When must I notify the college?",
        "report a missed exam",
    ),
    (
        "After a hospital stay, what's my deadline to drop a class?",
        "withdraw from a course",
    ),
    (
        "How much time after hospital admission do I get to pay my university bill?",
        "pay tuition",
    ),
    (
        "I was in the hospital. Can I still ask for my marks to be checked?",
        "request a grade review",
    ),
    (
        "I was admitted to hospital. How late can I hand in my dissertation?",
        "submit a thesis",
    ),
]
if __name__ == "__main__":
    root = Path("data/experiments")
    file = next(p for p in root.glob("*.csv") if len(p.read_text().splitlines()) == 6)
    report = []
    for row in csv.DictReader(file.open()):
        folder = root / row["run"]
        idx = Index(folder, "Chroma", MODELS[0])
        answers = json.loads((folder / "answers.json").read_text())
        for q, title in tests:
            expected = next(
                a["expected"]
                for a in answers
                if a["question"] == f"If hospitalized how long can I take to {title}?"
            )
            ids = [i for i, _ in idx.search(q, 3)]
            result = idx.db.get(ids=ids)
            docs = dict(zip(result["ids"], result["documents"]))
            report.append(
                dict(
                    method=row["method"],
                    question=q,
                    title=title,
                    expected=expected,
                    found=any(
                        s.startswith(title + "\n") and expected in s
                        for s in docs.values()
                    ),
                    passages=[docs[i] for i in ids],
                )
            )
    Path("results").mkdir(exist_ok=True)
    Path("results/paraphrases.json").write_text(json.dumps(report, indent=2))
    print(sum(r["found"] for r in report), len(report))
