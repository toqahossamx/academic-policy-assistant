import csv, math, re, sys, time
from collections import Counter
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from retrieval.api import retrieve
from knowledge.api import candidates

RULES = [
    {"title": "Exam absence", "text": "Report a medical absence within 3 days of the exam."},
    {"title": "Course drop", "text": "Drop a course before the end of week 4."},
    {"title": "Minimum attendance", "text": "Attend at least 75% of classes unless you have an approved medical excuse."},
    {"title": "Tuition payment", "text": "Pay tuition before the first day of the semester."},
]
STOP = set("a an the is are do does i to of on in for my can how when what where was and be".split())

def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

docs = [words(r["title"] + " " + r["text"]) for r in RULES]
average = sum(map(len, docs)) / len(docs)

def bm25(query, limit):
    scored = []
    for rule, doc in zip(RULES, docs):
        count, score = Counter(doc), 0
        for w in set(words(query)):
            if count[w]:
                n = sum(w in d for d in docs)
                idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
                score += idf * count[w] * 2.5 / (count[w] + 1.5 * (0.25 + 0.75 * len(doc) / average))
        if score > 0:
            scored.append((score, rule))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [rule for score, rule in scored[:limit]]

def hybrid(query, limit):
    points, found = Counter(), {}
    for results in (candidates(query, limit), bm25(query, limit)):
        for rank, p in enumerate(results, 1):
            key = p["title"].lower()
            points[key] += 1 / (60 + rank)
            found.setdefault(key, p)
    return [found[key] for key, _ in points.most_common(limit)]

with open(here / "questions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

retrieve(rows[0]["question"], 1500)  # load the models before timing

for name, search in [("Semantic", candidates), ("BM25", bm25), ("Hybrid", hybrid)]:
    for label, cutoff in [("no reranker", None), ("reranker", -6.0)]:
        right = missing = 0
        times = []
        for row in rows:
            start = time.perf_counter()
            result = retrieve(row["question"], 1500, search=search, min_score=cutoff)
            times.append(time.perf_counter() - start)
            titles = [p["title"].strip().lower() for p in result["passages"]]
            expected = row["expected"].strip().lower()
            right += expected in titles
            missing += expected == "missing" and not titles
        print(f"{name}, {label}: right {right}/7, missing {missing}/3, {median(times):.3f} s")