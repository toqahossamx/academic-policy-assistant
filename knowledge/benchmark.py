import csv
import json
import statistics
import uuid
from pathlib import Path
from time import perf_counter as clock
import psutil
from .index import *


def dataset():
    rules = {
        "Exams": [
            "report a missed exam",
            "request a grade review",
            "book an oral exam",
            "appeal a mark",
            "report an exam clash",
            "request extra time",
            "replace an exam permit",
            "register for a resit",
            "submit an exam complaint",
            "collect a marked paper",
        ],
        "Attendance": [
            "justify an absence",
            "correct a lecture record",
            "report missed labs",
            "apply for attendance leave",
            "reschedule a tutorial",
            "appeal an attendance warning",
            "report a field trip absence",
            "verify internship hours",
            "document sick leave",
            "request remote attendance",
        ],
        "Registration": [
            "withdraw from a course",
            "change sections",
            "add a course",
            "apply for overload",
            "request prerequisite exemption",
            "transfer credits",
            "change majors",
            "join a waitlist",
            "defer enrollment",
            "return from suspension",
        ],
        "Fees": [
            "pay tuition",
            "claim a refund",
            "apply for installments",
            "appeal a late fee",
            "request a scholarship",
            "pay a lab deposit",
            "renew financial aid",
            "pay residence fees",
            "settle library fines",
            "pay for a transcript",
        ],
        "Graduation": [
            "apply for graduation",
            "submit a thesis",
            "order a diploma",
            "book graduation robes",
            "confirm degree details",
        ],
        "Academic conduct": [
            "appeal a plagiarism finding",
            "declare AI use",
            "report cheating",
            "submit witness evidence",
            "request a disciplinary hearing",
        ],
    }
    for category, actions in rules.items():
        for i, action in enumerate(actions):
            normal, exception = f"{3 + i} days", f"{7 + i} days"
            intro = (
                (
                    (
                        "The faculty office checks the student number, application date and supporting "
                        "documents before forwarding the file to the department. Keep a signed copy for "
                        "your records and check the university portal for updates. "
                    )
                    * 5
                    + "\n\n"
                )
                if i % 3 == 0
                else ""
            )
            body = (
                intro + f"Students must {action} within {normal} of notification.\n\n"
                f"Exceptions:\nHospitalized students have {exception} instead."
            )
            yield (
                category,
                action,
                body,
                [
                    (f"How soon must I {action}?", "within " + normal),
                    (
                        f"If hospitalized how long can I take to {action}?",
                        "have " + exception,
                    ),
                ],
            )


def run(method, model, store, size, overlap):
    folder = Path("data/experiments") / uuid.uuid4().hex
    idx = Index(folder, store, model)
    enc = encoder(model)
    start = clock()
    passages, questions = {}, []
    for category, title, text, tests in dataset():
        for chunk in split(text, method, model, size, overlap):
            passages[str(uuid.uuid4())] = (title, title + "\n" + chunk)
        questions.extend((title, q, e) for q, e in tests)
    docs = [s for _, s in passages.values()]
    idx.put(list(passages), docs)
    build = clock() - start
    truncated = sum(
        len(enc.tokenizer(s)["input_ids"]) > enc.max_seq_length for s in docs
    )
    times, ranks, logs = [], [], []
    for title, q, e in questions:
        t = clock()
        hits = [passages[key] for key, _ in idx.search(q, 3)]
        times.append((clock() - t) * 1000)
        rank = next((i for i, (a, s) in enumerate(hits, 1) if a == title and e in s), 0)
        ranks.append(rank)
        logs.append(dict(question=q, expected=e, rank=rank, hits=hits))
    if store == "Qdrant":
        idx.client.close()
    disk = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    (folder / "answers.json").write_text(json.dumps(logs, indent=2))
    return dict(
        method=method,
        model=model,
        store=store,
        size=size,
        overlap=overlap,
        chunks=len(docs),
        truncated=truncated,
        hit1=ranks.count(1),
        hit3=sum(map(bool, ranks)),
        exception_pct=2 * sum(map(bool, ranks[1::2])),
        mrr=round(statistics.mean(1 / r if r else 0 for r in ranks), 3),
        build_s=round(build, 2),
        mean_ms=round(statistics.mean(times), 2),
        p95_ms=round(sorted(times)[94], 2),
        disk_bytes=disk,
        process_MB=round(psutil.Process().memory_info().rss / 1e6),
        run=folder.name,
    )


def compare(mode, method, model, store, size, overlap):
    path = Path("data/experiments") / (uuid.uuid4().hex + ".csv")
    rows = []
    for m in METHODS if mode == "Chunking" else [method]:
        for e in MODELS if mode == "Models" else [model]:
            for s in STORES if mode == "Stores" else [store]:
                row = run(m, e, s, size, overlap)
                rows.append(row)
                if (
                    len(rows)
                    < {
                        "Chunking": len(METHODS),
                        "Models": len(MODELS),
                        "Stores": len(STORES),
                        "Single": 1,
                    }[mode]
                ):
                    yield rows.copy(), None
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    yield rows, str(path)
