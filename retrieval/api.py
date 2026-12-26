def retrieve(query, budget, top_k=3, search=None):
    if search is None:  # use Toqa's search
        from knowledge.api import candidates
        search = candidates

    selected, seen, used = [], set(), 0
    for p in search(query, top_k * 3):  # best matches come first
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