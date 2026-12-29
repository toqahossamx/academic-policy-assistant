"""Improved retrieval: CrossEncoder + LCR."""

from itertools import combinations

from .api import REQUIRED, rerank_scores, conflicting
from .lcr import lcr_rerank


def retrieve_improved(
    query,
    budget,
    top_k=3,
    search=None,
    min_score=-6.0,
    generate=None,
    lcr_k=2,
    t_query=1.0,
    t_upper=0.9,
    t_lower=0.2,
):
    real_search = search is None

    if real_search:
        from knowledge.api import candidates
        search = candidates

    found = search(query, top_k * 3)

    if real_search and any(not REQUIRED <= p.keys() for p in found):
        raise ValueError("A rule from the search is missing a source field")

    if found:
        ranked = sorted(
            zip(rerank_scores(query, found), found),
            key=lambda pair: pair[0],
            reverse=True,
        )

        # Apply the original CrossEncoder cutoff first.
        found = [
            p for score, p in ranked
            if min_score is None or score >= min_score
        ]

        # Only rerank if at least two candidates survive.
        if len(found) >= 2:
            if generate is None:
                from .ollama_generate import generate

            found = lcr_rerank(
                query=query,
                passages=found,
                generate=generate,
                text_of=lambda p: p["title"] + ". " + p["text"],
                t_query=t_query,
                t_upper=t_upper,
                t_lower=t_lower,
                k=lcr_k,
            )

    pair = next(
        (c for c in combinations(found, 2) if conflicting(*c)),
        None,
    )

    if pair:
        fits = sum(len(p["text"]) for p in pair) <= budget
        return {
            "status": "conflict",
            "passages": list(pair) if fits else [],
        }

    selected = []
    seen = set()
    used = 0

    for passage in found:
        text = passage["text"]

        if text in seen or used + len(text) > budget:
            continue

        selected.append(passage)
        seen.add(text)
        used += len(text)

        if len(selected) == top_k:
            break

    status = "found" if selected else "missing"

    if any(conflicting(a, b) for a, b in combinations(selected, 2)):
        status = "conflict"

    return {
        "status": status,
        "passages": selected,
    }