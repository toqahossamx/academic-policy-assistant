_model = None


def rerank_scores(query, passages):
    global _model
    if _model is None:  # load the model only once
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    pairs = [(query, p["title"] + ". " + p["text"]) for p in passages]
    return _model.predict(pairs)


def retrieve(query, budget, top_k=3, search=None, min_score=-6.0):
    if search is None:  # use Toqa's search
        from knowledge.api import candidates
        search = candidates

    found = search(query, top_k * 3)

    if found and min_score is not None:  # None turns the reranker off
        ranked = sorted(zip(rerank_scores(query, found), found),
                        key=lambda pair: pair[0], reverse=True)
        found = [p for score, p in ranked if score >= min_score]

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
    return {"status": status, "passages": selected}