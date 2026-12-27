import re
from itertools import combinations

REQUIRED = {"policy_id", "version", "passage_id", "title", "category", "text"}
_model = None


def rerank_scores(query, passages):
    global _model
    if _model is None:  # load the model only once
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    pairs = [(query, p["title"] + ". " + p["text"]) for p in passages]
    return _model.predict(pairs)


def conflicting(a, b):
    """Two different policies, almost the same wording, different numbers."""
    if a.get("policy_id") == b.get("policy_id") or a.get("category") != b.get("category"):
        return False
    numbers_a, numbers_b = (set(re.findall(r"\d+", p["text"])) for p in (a, b))
    words_a, words_b = (set(re.findall(r"[a-z]+", p["text"].lower())) for p in (a, b))
    overlap = len(words_a & words_b) / max(len(words_a | words_b), 1)
    return bool(numbers_a and numbers_b) and numbers_a != numbers_b and overlap >= 0.6


def retrieve(query, budget, top_k=3, search=None, min_score=-6.0):
    real_search = search is None
    if real_search:  # use Toqa's search
        from knowledge.api import candidates
        search = candidates

    found = search(query, top_k * 3)
    if real_search and any(not REQUIRED <= p.keys() for p in found):
        raise ValueError("A rule from the search is missing a source field")

    if found and min_score is not None:  # None turns the reranker off
        ranked = sorted(zip(rerank_scores(query, found), found),
                        key=lambda pair: pair[0], reverse=True)
        found = [p for score, p in ranked if score >= min_score]
    pair = next((c for c in combinations(found, 2) if conflicting(*c)), None)
    if pair:  # check before the size limit can drop one side
        fits = sum(len(p["text"]) for p in pair) <= budget
        return {"status": "conflict", "passages": list(pair) if fits else []}
			
    selected, seen, used = [], set(), 0
    for p in found:
        text = p["text"]
        if text in seen or used + len(text) > budget:
            continue  # skip repeats and rules that don't fit
        selected.append(p)
        seen.add(text)
        used += len(text)
        if len(selected) == top_k:
            break

    status = "found" if selected else "missing"
    if any(conflicting(a, b) for a, b in combinations(selected, 2)):
        status = "conflict"
    return {"status": status, "passages": selected}