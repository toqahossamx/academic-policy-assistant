import re
from functools import lru_cache
from pathlib import Path

MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]
METHODS = ["Whole", "Fixed", "Overlap", "Structure", "Semantic"]
STORES = ["Chroma", "Qdrant"]


@lru_cache(maxsize=1)
def encoder(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


def encode(model, texts, query=False):
    if query and "bge-small" in model:
        texts = [
            "Represent this sentence for searching relevant passages: " + t
            for t in texts
        ]
    return (
        encoder(model)
        .encode(texts, normalize_embeddings=True, show_progress_bar=False)
        .tolist()
    )


def split(text, method, model, size=128, overlap=16):
    tok = encoder(model).tokenizer
    size, overlap = int(size), int(overlap)
    if method == "Whole":
        return [text]
    if size < 1 or (method == "Overlap" and not 0 <= overlap < size):
        raise ValueError("Use a positive chunk size and overlap smaller than size.")

    def windows(part):
        offsets = tok(
            part,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )["offset_mapping"]
        step = size - overlap if method == "Overlap" else size
        for i in range(0, len(offsets), step):
            yield part[offsets[i][0] : offsets[min(i + size, len(offsets)) - 1][1]]
            if i + size >= len(offsets):
                break

    if method in ("Fixed", "Overlap"):
        return list(windows(text))
    if method == "Structure":
        units = re.split(r"\n\s*\n|\n(?=(?:#+ |\d+[.)] |[^\n]{1,60}:\s*\n))", text)
        groups = []
        for part in filter(bool, map(str.strip, units)):
            if groups and re.match(
                r"(?i)(unless|except|however|provided that|in case)", part
            ):
                groups[-1] += "\n\n" + part
            else:
                groups.append(part)
    elif method == "Semantic":
        units = re.split(r"(?<=[.!?])\s+", text)
        vecs = encode(model, units)
        groups = [units[0]]
        for a, b, s in zip(vecs, vecs[1:], units[1:]):
            if sum(x * y for x, y in zip(a, b)) < 0.45:
                groups.append(s)
            else:
                groups[-1] += " " + s
    else:
        raise ValueError(method)
    return [chunk for part in groups for chunk in windows(part)]


class Index:
    def __init__(self, path, store, model):
        self.model = model
        self.store = store
        Path(path).mkdir(parents=True, exist_ok=True)
        if store == "Chroma":
            import chromadb

            self.client = chromadb.PersistentClient(path=str(path))
            self.db = self.client.get_or_create_collection(
                "policies", embedding_function=None, metadata={"hnsw:space": "cosine"}
            )
        else:
            from qdrant_client import QdrantClient

            self.client = QdrantClient(path=str(path))

    def put(self, ids, texts):
        vectors = encode(self.model, texts)
        if self.store == "Chroma":
            self.db.upsert(ids=ids, embeddings=vectors, documents=texts)
        else:
            from qdrant_client import models as m

            if not self.client.collection_exists("policies"):
                self.client.create_collection(
                    "policies",
                    vectors_config=m.VectorParams(
                        size=len(vectors[0]), distance=m.Distance.COSINE
                    ),
                )
            self.client.upsert(
                "policies",
                points=[
                    m.PointStruct(id=i, vector=v, payload={"text": t})
                    for i, v, t in zip(ids, vectors, texts)
                ],
            )

    def remove(self, ids):
        if ids:
            if self.store == "Chroma":
                self.db.delete(ids=ids)
            else:
                self.client.delete("policies", points_selector=ids)

    def search(self, query, k):
        v = encode(self.model, [query], True)[0]
        if self.store == "Chroma":
            r = self.db.query(query_embeddings=[v], n_results=k, include=["distances"])
            return list(zip(r["ids"][0], [1 - d for d in r["distances"][0]]))
        return [
            (str(p.id), p.score)
            for p in self.client.query_points("policies", query=v, limit=k).points
        ]
