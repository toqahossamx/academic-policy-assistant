"""LLM-Confidence Reranker (LCR), after Song et al., arXiv:2602.13571.

You supply generate(prompt: str, temperature: float) -> str, which calls your LLM.
"""

ANSWER = "Answer the following question as briefly as possible.\n\n{context}Question: {query}\n\nAnswer:"

JUDGE = (
    'We are evaluating answers to the question "{query}"\n\n'
    "Possible Answer 1: {a}\nPossible Answer 2: {b}\n\n"
    "Does Possible Answer 1 semantically entail Possible Answer 2? Respond with only one of "
    "the following words: entailment, contradiction, or neutral. "
    "Do not provide any additional explanation.\n\nResponse:"
)


def _entails(query, a, b, generate):
    reply = generate(JUDGE.format(query=query, a=a, b=b), 0.0)
    return reply.strip().lower().startswith("entail")


def confidence(query, generate, document=None, k=10):
    """Share of k sampled answers that fall in the largest meaning group."""
    context = f"Context: {document}\n" if document else ""
    prompt = ANSWER.format(context=context, query=query)
    clusters = []  # [first answer, size]
    for _ in range(k):
        answer = generate(prompt, 1.0).strip()
        for cluster in clusters:
            first = cluster[0]
            same = answer == first or (
                _entails(query, answer, first, generate)
                and _entails(query, first, answer, generate)
            )
            if same:
                cluster[1] += 1
                break
        else:
            clusters.append([answer, 1])
    return max(size for _, size in clusters) / k


def lcr_rerank(query, passages, generate, text_of=str,
               t_query=1.0, t_upper=0.9, t_lower=0.2, k=10):
    """passages must already be in your reranker's order, best first."""
    passages = list(passages)

    if len(passages) < 2:
        return passages

    query_confidence = confidence(query, generate, k=k)

    if query_confidence >= t_query:
        return passages

    def bin_of(passage):
        c = confidence(query, generate, text_of(passage), k)
        return 1 if c >= t_upper else -1 if c <= t_lower else 0

    # sorted() is stable, so the reranker's order is kept inside each bin
    return sorted(passages, key=bin_of, reverse=True)