import json
import sqlite3
import uuid
from functools import lru_cache
from pathlib import Path
from threading import RLock
from .index import Index, MODELS, split


class Library:
    def __init__(self, root="data/live", index=None, splitter=split):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.splitter = splitter
        self.db = sqlite3.connect(root / "policies.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS revisions(
          policy_id TEXT, version INTEGER, title TEXT, category TEXT, text TEXT,
          active INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP,
          PRIMARY KEY(policy_id,version));
        CREATE TABLE IF NOT EXISTS chunks(
          key TEXT PRIMARY KEY,policy_id TEXT,version INTEGER,passage_id TEXT,text TEXT);
        CREATE TABLE IF NOT EXISTS events(at TEXT DEFAULT CURRENT_TIMESTAMP, action TEXT);
        """)
        self.index = index or Index(root / "vectors", "Chroma", MODELS[0])

    def policies(self, history=False):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM revisions "
                    + ("" if history else "WHERE active=1 ")
                    + "ORDER BY rowid DESC"
                )
            ]

    def change(self, title, category, text, pid=None, version=None, delete=False):
        with self.lock:
            current = {p["policy_id"]: p for p in self.policies()}
            if pid and (pid not in current or current[pid]["version"] != version):
                raise ValueError("Policy changed. Reload before editing.")
            if delete and not pid:
                raise ValueError("Load a policy first.")
            pid = pid or "P-" + uuid.uuid4().hex[:10]
            v = (version or 0) + 1
            old = [
                r[0]
                for r in self.db.execute(
                    "SELECT key FROM chunks WHERE policy_id=?", (pid,)
                )
            ]
            keys = []
            if not delete:
                title, category, text = [x.strip() for x in (title, category, text)]
                for name, value in zip(
                    ["Title", "Category", "Policy text"], [title, category, text]
                ):
                    if not value:
                        raise ValueError(name + " is required.")
                if any(
                    p["text"].casefold() == text.casefold() and i != pid
                    for i, p in current.items()
                ):
                    raise ValueError("This policy text already exists.")
                parts = self.splitter(text, "Structure", MODELS[0])
                if not parts:
                    raise ValueError("No indexable text.")
                keys = [str(uuid.uuid4()) for _ in parts]
            try:
                if keys:
                    self.index.put(keys, [title + "\n" + s for s in parts])
                with self.db:
                    self.db.execute(
                        "UPDATE revisions SET active=0 WHERE policy_id=?", (pid,)
                    )
                    self.db.execute("DELETE FROM chunks WHERE policy_id=?", (pid,))
                    if not delete:
                        self.db.execute(
                            "INSERT INTO revisions VALUES(?,?,?,?,?,1,CURRENT_TIMESTAMP)",
                            (pid, v, title, category, text),
                        )
                        self.db.executemany(
                            "INSERT INTO chunks VALUES(?,?,?,?,?)",
                            [
                                (k, pid, v, f"{pid}-v{v}-{i:02}", s)
                                for i, (k, s) in enumerate(zip(keys, parts), 1)
                            ],
                        )
                    msg = f"Deleted {pid}" if delete else f"Saved {pid} v{v}"
                    self.db.execute("INSERT INTO events(action) VALUES(?)", (msg,))
            except Exception:
                if keys:
                    self.index.remove(keys)
                raise
            try:
                self.index.remove(old)
            except Exception:
                msg += " • Inactive vectors require cleanup."
            return msg

    def search(self, query, limit=3, threshold=0.30):
        if limit < 1 or not query.strip():
            raise ValueError("Enter a question and a positive limit.")
        with self.lock:
            rows = {
                r["key"]: dict(r)
                for r in self.db.execute("""
                SELECT key,policy_id,version,passage_id,title,category,c.text
                FROM chunks c JOIN revisions USING(policy_id,version) WHERE active=1""")
            }
            if not rows:
                return []
            hits = self.index.search(query, len(rows))
            return [
                {k: v for k, v in rows[i].items() if k != "key"}
                for i, score in hits
                if i in rows and score >= threshold
            ][:limit]


@lru_cache
def library():
    return Library()


def candidates(query, limit):
    return library().search(query, limit)
