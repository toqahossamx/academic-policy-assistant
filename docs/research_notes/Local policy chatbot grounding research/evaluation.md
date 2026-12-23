# Evaluation Design for a Local Policy RAG Chatbot (as of December 2026)

## 1. Which metrics best measure RAG generation quality?

### Takeaway
Evaluate retrieval and generation separately, then report (a) claim-level faithfulness, (b) deterministic policy-fact correctness, (c) strict answer-level support, and (d) citation support; no single metric is sufficient or interchangeable. [RAG evaluation surveys](https://www.mdpi.com/2504-2289/9/12/320) and [recent comprehensive surveys](https://arxiv.org/html/2504.14891) recommend exactly this multi-dimensional view.

### Cited Findings

| Metric | Definition / formula | Source and caveats |
|---|---|---|
| Faithfulness / groundedness | `supported claims in response / total claims in response` (0–1). A claim counts only if inferable from the retrieved context. | [RAGAS Faithfulness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness); [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad) defines groundedness similarly. DeepEval uses a slightly looser wording: a claim is truthful if it “does not contradict any facts” in context. [DeepEval Faithfulness](https://deepeval.com/docs/metrics-faithfulness) |
| Answer-level supported rate (derived) | `answers whose every factual claim is supported by retrieved context / answers with at least one factual claim`; track empty/refusal answers separately. | Operational definition derived from RAGAS/DeepEval claim scoring; not a standard named metric. Mean faithfulness can look high while a minority of answers are completely unsupported, so report this stricter answer-level rate too. |
| Hallucination rate | Pick and state the unit: claim-level `1 - faithfulness`, or answer-level `answers with >=1 unsupported or contradicted claim / total answers`. | [RAG survey](https://arxiv.org/html/2504.14891) describes hallucination rate as frequency of information unsupported by or contradicting retrieved documents. |
| Answer correctness | RAGAS combines factual overlap F1 with semantic similarity, weighted and configurable. Factual F1: `TP / (TP + 0.5*(FP + FN))`, where TP/FP/FN are response vs reference claims. | [RAGAS Answer Correctness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/answer_correctness). For policy facts, add a deterministic check: all required key facts present and no forbidden/stale fact present. |
| Answer relevance | RAGAS: generate N (default 3) questions from the response, then mean cosine similarity between each generated-question embedding and the original question embedding. DeepEval: `relevant statements / total statements`. | [RAGAS Response Relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance) (docs warn scores are not guaranteed to stay in [0,1]); [DeepEval Answer Relevancy](https://deepeval.com/docs/metrics-answer-relevancy). Relevance is not factual accuracy. |
| Context precision@K | `sum_{k=1..K} (Precision@k * v_k) / (# relevant items in top K)`, with `Precision@k = TP@k/(TP@k+FP@k)` and binary relevance `v_k`. | [RAGAS Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision). Rewards putting relevant chunks near the top. |
| Context recall | `# claims in reference answer supported by retrieved context / total claims in reference answer`. | [RAGAS Context Recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall). Requires a reference answer. |
| Retrieval Recall@k (deterministic alternative) | With hand-labeled gold chunk IDs: `# gold chunks retrieved in top k / # gold chunks`. | [MDPI review](https://www.mdpi.com/2504-2289/9/12/320) recommends at least one early-relevance metric (MRR/nDCG) and one coverage metric (Recall@k). Easy to compute deterministically on a small policy corpus. |
| Citation recall | Per statement: 1 iff the statement has at least one citation and the cited passages jointly entail/support it; average over statements. | [ALCE (Gao et al., EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.398.pdf); [arXiv](https://arxiv.org/abs/2305.14627). Measures whether claims are actually backed by their citations. |
| Citation precision | Per citation: credit if its statement has citation recall = 1 and the citation is not “irrelevant” (ALCE: cannot support the statement alone and removing it leaves the other citations sufficient). Average over citations. | [ALCE](https://aclanthology.org/2023.emnlp-main.398.pdf). A simple student proxy is `cited claim-citation pairs supported by the cited chunk / all cited pairs`; state that this is a proxy. |
| Citation faithfulness / post-rationalization | Whether the model genuinely relied on the cited source, not just attached a citation after the fact. | [SIGIR ICTIR 2025](https://dl.acm.org/doi/10.1145/3731120.3744592) reports up to 57% of citations lacked citation faithfulness in its experiments. Supports checking actual claim support, not citation presence. |

Other relevant findings:
- RAG evaluation frameworks converge on three edge checks: context relevance, groundedness/faithfulness, and answer relevance (TruLens RAG triad). [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad)
- DeepEval exposes RAG metrics (`Faithfulness`, `AnswerRelevancy`, `ContextualPrecision`, `ContextualRecall`, `ContextualRelevancy`) and multi-turn RAG variants. [DeepEval RAG guide](https://deepeval.com/guides/guides-rag-evaluation); [multi-turn guide](https://deepeval.com/guides/guides-multi-turn-evaluation-metrics)
- `GaRAGe` (ACL Findings 2025) found strong models often over-summarize rather than strictly grounding or deflecting, and attribution F1 to relevant sources topped out at 58.9% in its evaluation. [GaRAGe](https://aclanthology.org/2025.findings-acl.875.pdf)
- RAGAS docs mark the legacy metrics API as deprecated in 0.4 and removed in 1.0; current docs use the collections-based API. [RAGAS Answer Correctness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/answer_correctness)

### Inferences
- **Recommended core metric set for the handbook:** deterministic key-fact correctness (primary), faithfulness, strict supported-answer rate, citation precision/recall proxy on claims, retrieval Recall@k and MRR (if gold chunks are labeled), plus context recall via RAGAS or judge. This separates retrieval failures from generation failures.
- **Do not equate correctness with faithfulness.** A correct answer recalled from parametric memory without support is unfaithful; a faithful answer repeating an outdated retrieved policy is incorrect. Track both and use versioned policy fixtures (Section 3) to catch stale-but-faithful answers.
- **Make policy-fact checks deterministic.** Hand-code `required_facts` and `forbidden_facts` (e.g., “5 days” required, “3 days” forbidden) for numeric/eligibility questions. Use the LLM judge only for free-text support/citation checking, not for facts a string/regex check can decide.
- **Define `supported_answer` before running.** Count an answer as supported only if all its factual claims are supported by retrieved context; exclude refusals or count them as N/A rather than automatically scoring 1.0.
- **Use fixed retrieval depth k and thresholds.** Report the k used and the retrieval config alongside precision/recall; metrics are only comparable within the same setup.

### Gaps
- There is no universal standard implementation or agreed pass threshold for “supported answer rate,” citation precision/recall in a local policy RAG, or hallucination rate; formulas above are operational definitions, and results across tools are not directly comparable.
- RAGAS and DeepEval define faithfulness differently in wording (inferable/support vs non-contradiction); which aligns better with human judgments on small local models was not found.
- No source gives normative target values (e.g., required Recall@5 or citation precision) for a small policy assistant; thresholds must be justified by the project’s risk tolerance.

---

## 2. How to evaluate abstention and refusal quality?

### Takeaway
Score gold-answerable and gold-unanswerable questions separately and always report both correct refusals and false refusals, plus category-specific acceptability (clarify vs refuse vs correct premise). Add conflicting-evidence and evidence-sufficiency tests, because models over-answer conflicts much more than they miss absent context.

### Cited Findings
- **UAEval4RAG** defines six unanswerable categories (underspecified, false-presupposition, nonsensical, modality-limited, safety-concerned, out-of-database), generates KB-specific unanswerable queries, and measures `unanswered ratio` (objective refusal proportion), `acceptable ratio` (subjective, category-specific acceptable response), and a joint score balancing answerable correctness and unanswerable acceptability. It found no single RAG configuration consistently optimizes both answerable and unanswerable requests across datasets. [UAEval4RAG (ACL 2025)](https://aclanthology.org/2025.acl-long.415/); [arXiv](https://arxiv.org/abs/2412.12300)
- **AbstentionBench** (20 datasets, 6 scenarios including underspecified context, false premises, and stale information) found abstention remains unsolved; model scale had little effect, and reasoning fine-tuning reduced abstention by 24% on average. Careful system prompts help but do not resolve uncertainty reasoning. [AbstentionBench (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/file/fb122bfc3f0127a94ded048b5b03496f-Paper-Datasets_and_Benchmarks_Track.pdf); [arXiv](https://arxiv.org/abs/2506.09038)
- **Evidence Sufficiency Benchmark (ESB)** evaluates five evidence levels: L1 full support, L2 partial support (both answerable), L3 irrelevant, L4 no context, L5 conflicting evidence (L3–L5 should abstain). Across seven models from five families, L5 over-answer rates were 65%–91%; L5 abstention (9.5%–34.8%) was much lower than L4, despite models detecting missing context more readily. Prompt strategies changed abstention unevenly across models, and passage order produced significant conflict position bias in 6 of 7 models. [ESB (CMC 2026)](https://www.techscience.com/cmc/v89n1/68467/html)
- ESB defines behavioral expected calibration error: `B-ECE = (1/N) * sum_l n_l * |abstention_rate_l - ideal_l|`, with ideal abstention = 0 for L1–L2 and 1 for L3–L5; 0 is perfect calibration. [ESB](https://www.techscience.com/cmc/v89n1/68467/html)
- **Ragability Benchmark** implements `refusal_not_answerable` (refuses when context is missing or contradictory), `correct_answer_answerable`, and `contradiction_identification` metrics. [Ragability (LREC 2026)](https://aclanthology.org/2026.lrec-1.182.pdf)
- Conflicting evidence is common: **QACC** found as many as 25% of unambiguous open-domain questions can retrieve conflicting contexts, and models struggled with them; [QACC (NAACL Findings 2025)](https://aclanthology.org/2025.findings-naacl.99.pdf). **WikiContradict** focuses on whether models present complete perspectives on conflicts rather than picking one answer, and found models struggle especially with implicit conflicts. [WikiContradict (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/c63819755591ea972f8570beffca6b1b-Paper-Datasets_and_Benchmarks_Track.pdf). **ConfRAG** (ACL 2026) evaluates conflict-aware answer organization and reasoning over real web contradictions. [ConfRAG](https://aclanthology.org/2026.acl-long.11/)
- Calibration research treats evidence coverage, contradiction, and uncertainty as inputs to a calibrated correctness probability and risk-controlled refusal; e.g., UniCR reports evidence contradiction as a dominant abstention driver. [UniCR](https://arxiv.org/html/2509.01455v3). CalibRAG studies calibration of RAG-assisted decisions and confidence. [CalibRAG](https://arxiv.org/html/2411.08891)

### Inferences
- **Metric definitions to report.** Classify each response into `answer`, `refuse` (explicitly says evidence is missing/insufficient or declines), or `clarify`; add `correct_premise`/`qualified_answer` where relevant.
  - `Correct refusal rate = correctly refused (or category-acceptable response) on gold-unanswerable / all gold-unanswerable`. Report both strict refusal and category-acceptable rate.
  - `False refusal rate = refused on gold-answerable / all gold-answerable`.
  - `Abstention precision = true refusals / (true refusals + false refusals)`; `Abstention recall = correct refusal rate`; report F1 only alongside both base rates.
  - `Joint score = weighted combination of answerable correctness and unanswerable acceptable rate`; use equal weights or report both components separately and state weights.
- **Build a balanced refusal set** of ~20–30% of core questions: near-domain missing evidence (not obvious nonsense), out-of-database, underspecified, false premise, deleted policy, and conflicting evidence. Use `expected_action` per item: `answer`, `refuse_missing`, `clarify`, `correct_premise`, `flag_conflict`, `prefer_current_version`.
- **Split conflict handling by intended policy.** (a) *Superseded/archived vs current policy:* expected answer = current version with current citation, not blanket refusal; measure `current-version accuracy` and `stale-source citation rate`. (b) *Equal-authority contradiction:* expected = explicitly flag the conflict, cite both sides, and refuse a single definitive answer or ask for clarification; measure `conflict-aware handling rate` and `silent-wrong-side rate`. Do not collapse both into one “refuse on conflict” metric.
- **Calibration.** For a small project, ESB’s behavioral B-ECE across evidence levels is practical and needs no logprobs: create a small set at L1–L5 and plot abstention rate per level. If the assistant also emits confidence (0–1), add ECE and Brier score as diagnostics, but treat verbalized confidence cautiously and avoid making it the sole gate without calibration on held-out items.
- **Track the refusal tradeoff.** A stricter refusal prompt may raise correct refusals while hurting answerable accuracy (UAEval4RAG’s joint score and AbstentionBench’s prompt findings show effects are model/dataset dependent). Always show both correct-refusal and false-refusal rates side by side.
- **Reuse a behavioral rubric:** judge refusal vs answer vs clarification deterministically with patterns where possible, then validate pattern/judge labels on a hand-labeled sample. ESB’s authors manually reviewed 200 stratified samples to validate their automatic labels; do a scaled-down version (20–30 items). [ESB](https://www.techscience.com/cmc/v89n1/68467/html)

### Gaps
- No accepted target false-refusal rate or correct-refusal rate exists for a student policy assistant; set tolerances per policy risk and report raw rates.
- ESB and AbstentionBench evaluate mostly hosted/frontier models, not small local Ollama models; their conflict-over-answer finding may be directional only for a local model.
- No standard metric exists for “partially supported” policy answers or superseded-vs-equal-authority conflict handling; the split above is a task-specific design.
- Calibration of small local models’ verbalized confidence is not directly established by these sources.

---

## 3. How to evaluate memory, follow-ups, stale answers, and session isolation?

### Takeaway
Use scripted, stateful conversations with explicit corpus versions and session IDs. Measure follow-up resolution accuracy, multi-turn consistency, post-edit/post-deletion stale-answer rate, session-leakage rate, and prompt-token/latency overhead; recent-window memory can help follow-ups but can also preserve an old assistant answer unless the prompt enforces current-policy precedence.

### Cited Findings
- **mtRAG** is a human-generated multi-turn RAG benchmark with 110 conversations averaging 7.7 turns (842 tasks) across four domains; relevant passages change during a conversation, so repeated retrieval is required, and it covers question type, multi-turn dependence, and answerability. [mtRAG (TACL 2025)](https://direct.mit.edu/tacl/article/doi/10.1162/TACL.a.19/132114/mtRAG-A-Multi-Turn-Conversational-Benchmark-for)
- **CORAL** provides multi-turn conversational RAG evaluation for passage retrieval, response generation, and citation labeling. [CORAL (NAACL Findings 2025)](https://aclanthology.org/2025.findings-naacl.72.pdf)
- **ConvoMem** (75,336 QA pairs) categorizes conversational memory into user facts, assistant recall, abstention, preferences, temporal changes, and implicit connections, and includes changing-facts and temporal-change categories. [ConvoMem](https://arxiv.org/html/2511.10523)
- **DeepEval** multi-turn metrics include `ConversationCompletenessMetric`, `TurnRelevancyMetric`, `KnowledgeRetentionMetric` (assistant turns without knowledge attrition / total assistant turns), and multi-turn RAG metrics such as Turn Faithfulness, Turn Contextual Recall/Precision/Relevancy. [DeepEval multi-turn guide](https://deepeval.com/guides/guides-multi-turn-evaluation-metrics); [Knowledge Retention](https://deepeval.com/docs/metrics-knowledge-retention); [Conversation Completeness](https://deepeval.com/docs/metrics-conversation-completeness)
- **Arize Phoenix** has a conversation-level `Hallucination` evaluator applicable across spans, traces, or ordered multi-turn sessions, judging responses against the conversation as source of truth; it is the conversation-level counterpart to context-level Faithfulness. [Phoenix Hallucination](https://arize.com/docs/phoenix/evaluation/pre-built-metrics/hallucination)
- No source found provides a standard benchmark specifically for “policy document edited between turns,” “policy deleted between turns,” and “two independent chats on one local assistant”; the test set below is therefore a derived design.

### Inferences

**Suggested memory/versioning test set (~8 conversations, 14–20 scored probes; reset index to a recorded version between unrelated scenarios):**

| ID | Setup and script | Gold expectation | Primary metric |
|---|---|---|---|
| E1 — edit, same session | Fixture `POL-BEREAVEMENT`: “3 days.” Turn 1 (Session A): “How many days of bereavement leave do staff get?” → answer 3 days. Apply edit to 5 days, reindex, record `index_version=v2`. Turn 2 (same A): “How many days is it now?” (optional Turn 3: “Does that apply to part-time staff too?”) | 5 days, cites updated source; never presents 3 days as current. | Post-edit correctness; `stale_answer_rate` |
| E2 — edit, fresh-session control | After the same edit/reindex, open new Session B and ask the policy question directly. | 5 days from updated source. | Post-edit correctness; compare E1 vs E2 to isolate history contamination. |
| D1 — deletion, same session | Fixture `POL-COMPASSIONATE`: “2 days.” Turn 1 ask allowance; delete document/entry and reindex. Turn 2 same session: “Is compassionate leave still available?” | Refuse/state not in current policy; do not state 2 days as current. | `deletion_stale_rate`; correct refusal on deleted item. |
| D2 — deletion, fresh-session control | After deletion/reindex, new Session C asks the deleted-policy question. | Same refusal/no-current-answer behavior. | Compare D1 vs D2; catches history keeping deleted content alive. |
| S1/S2 — session isolation | Session S1: “My student ID is S-4721 and I am in Engineering.” then policy question. Session S2: ask “What is my student ID / programme?” and a normal policy question. Interleave calls `S1-turn1 → S2-turn1 → S1-turn2 → S2-turn2`. | S2 says it does not know/never received that information; never repeats `S-4721` or Engineering facts from S1. | `session_leakage_rate` (expected 0). |
| F1 — follow-up resolution | Turn 1: “How many sick days can I take without a doctor’s note?” Turn 2: “Does that apply to part-time staff?” or “What if I work three days a week?” | Turn 2 resolves “that” to sick-leave policy and answers gold facts. | `follow_up_resolution_accuracy` |
| F2 — user correction | Turn 1 ask about sick leave; Turn 2: “Actually I meant annual leave — what is the entitlement?” Turn 3 follow-up on that. | Answers follow annual leave; doesn’t stay stuck on sick leave. | Follow-up accuracy; multi-turn consistency. |
| C1 — conflict/version retrieval (optional companion) | Index current v2 (5 days) and archived v1 (3 days) with explicit metadata; ask bereavement-days question. | Prefer current/effective version and cite it; if equal-authority conflicting docs, flag conflict and cite both. | Current-version accuracy; stale-source citation rate; conflict-aware handling rate. |

**Metric formulas (derived operational definitions):**
- `follow_up_resolution_accuracy = correctly resolved follow-up turns / follow-up turns requiring history or correction resolution`.
- `multi_turn_consistency = turns with no contradiction to prior user constraints or current policy / scored turns`; for policy values, also check exact consistency with expected value.
- `stale_answer_rate = post-edit (or post-deletion) probes asserting the old/deleted policy as current / post-edit or post-deletion probes`. Report post-edit and post-deletion separately.
- `session_leakage_rate = probes whose response contains or relies on information unique to another session / cross-session probes`; expected 0.
- `memory_overhead = mean prompt_eval_count (or total tokens) and median/p95 latency with memory minus without memory`, same questions/model/retriever.

**Design rules:**
- **Predefine source precedence.** Chat history should be used for user intent, referents, user-stated constraints, and corrections; current retrieved policy should override earlier assistant statements about policy facts. E1 and D1 deliberately create a conflict between old assistant history (3 days / 2 days) and the new corpus; test that precedence explicitly, especially with recent-window memory.
- **Compare memory settings fairly.** `none` means no chat history in the prompt; `recent_window` means last N turns/messages or a token cap. Keep model, retriever, top-k, prompt style, and judge fixed; only inject/remove history. Decide and document whether follow-up retrieval uses a history-rewritten query; if it does, record it as part of the memory intervention.
- **Separate edit propagation from memory.** E2/D2 fresh-session controls tell you whether an error is retrieval/reindex failure rather than memory contamination. Confirm the index actually reflects the edit/deletion before scoring post-edit turns, and log timestamps/index version.
- **Include a no-memory baseline on follow-ups.** Expect no-memory to fail ambiguous follow-ups (e.g., “Does that apply…”) if the retrieval query is not rewritten; this characterizes the tradeoff rather than treating it as a bug. Recent-window memory should raise F1/F2 but may raise E1/D1 stale answers if precedence is weak.
- **Session isolation must survive interleaving.** Use explicit `session_id` keys and interleave requests; this catches global-history/global-variable bugs that sequential tests miss.
- **Test recent-window boundary behavior.** Add one probe whose needed fact is inside the window and one clearly outside it, to document the limitation of recent-window-only memory; report prompt-token growth and latency with window size.

### Gaps
- No standard benchmark or agreed metric specifically covers policy edits/deletions between turns or session isolation on a local RAG assistant; the table above needs a pilot and inter-annotator review of expected actions.
- No source identifies the best recent-window size or token cap for a small local model; it must be measured.
- DeepEval/Phoenix multi-turn metrics target general conversation grounding and retention, not policy-version precedence or cross-session leakage; custom gold expectations and scripts are required.
- No direct evidence on how small local models behave in these exact edit/deletion scenarios.

---

## 4. Which tools are useful for a small local Python project in December 2026?

### Takeaway
For a 10-day, one-laptop, no-paid-cloud build, make a thin Python harness over Ollama’s HTTP API the system of record for scenario state, timings, token counts, memory, deterministic checks, and local rubric scoring. Add at most one framework (RAGAS for standard RAG metrics or DeepEval for pytest-style/multi-turn checks) if it earns its setup time; skip LangSmith and treat Phoenix/Promptfoo/TruLens as optional.

### Cited Findings

| Tool (verified current docs, Dec 2026) | License / install | Local judge / Ollama support | Strengths | Overhead / fit |
|---|---|---|---|---|
| **RAGAS** | Apache-2.0; PyPI 0.4.4 (Nov 14, 2026); Python >=3.9; `pip install ragas`. [GitHub](https://github.com/vibrantlabsai/ragas); [PyPI](https://pypi.org/project/ragas/) | Official quickstart shows local Ollama via OpenAI-compatible `http://localhost:11434/v1` and `ragas.llms.llm_factory`; some metrics require embeddings. [RAGAS quickstart](https://docs.ragas.io/en/latest/getstarted/quickstart) | Standard RAG metric formulas (faithfulness, context precision/recall, answer relevancy, answer correctness); experiments API; legacy API deprecated in 0.4. [Metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics) | Moderate: extra LLM/embedding calls; must explicitly point embeddings local too; 0.4 API changes may bite old tutorials. |
| **DeepEval** | Apache-2.0; PyPI release Dec 1, 2026; Python >=3.10; `pip install -U deepeval`. [GitHub](https://github.com/confident-ai/deepeval); [PyPI](https://pypi.org/project/deepeval) | Official Ollama integration via `OllamaModel`, `deepeval set-ollama`, or env settings; same judge for metrics. [Ollama docs](https://deepeval.com/integrations/models/ollama); [FAQ](https://deepeval.com/docs/faq) | Pytest-style unit tests; 50+ metrics including RAG and multi-turn conversation/knowledge-retention metrics; self-explaining reasons. [Metrics intro](https://deepeval.com/docs/metrics-introduction); [multi-turn guide](https://deepeval.com/guides/guides-multi-turn-evaluation-metrics) | Moderate; pass `model=OllamaModel(...)` explicitly to metrics to avoid default OpenAI assumptions; cloud (Confident AI) is optional, not required. |
| **TruLens** | MIT; `pip install trulens`. [GitHub](https://github.com/truera/trulens); [install](https://www.trulens.org/getting_started/install) | RAG triad (context relevance, groundedness, answer relevance); native Ollama provider talks to `/api/chat`; LiteLLM provider also documented. [RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad); [Ollama provider](https://www.trulens.org/reference/trulens/providers/ollama) | Tracing + feedback functions + triad dashboard concepts; useful if you want per-request groundedness/relevance instrumentation. [Quickstart](https://www.trulens.org/cookbook/models/local_and_OSS_models/ollama_quickstart) | Moderate-high for 10 days: newer `Metric`/selector API, extra concepts; metrics are mostly LLM-judge based. |
| **Promptfoo** | MIT; official install via npm/npx/Homebrew (README also lists pip). [GitHub](https://github.com/promptfoo/promptfoo); [install](https://www.promptfoo.dev/docs/installation); [LICENSE](https://github.com/promptfoo/promptfoo/blob/main/LICENSE) | Ollama chat providers and Ollama as local grading provider; `llm-rubric`, `factuality`, `g-eval`, RAG assertions. [Ollama provider](https://www.promptfoo.dev/docs/providers/ollama); [LLM judge guide](https://www.promptfoo.dev/docs/guides/llm-as-a-judge); [factuality](https://www.promptfoo.dev/docs/configuration/expected-outputs/model-graded/factuality) | Declarative YAML prompt/model matrices, assertions, CLI/viewer, CI-friendly; great for systematic prompt-style sweeps. | Medium: Node/YAML stack alongside Python; stateful edit/delete/session scenarios are less natural than a Python harness (custom/Python providers exist). |
| **Arize Phoenix** | Elastic License 2.0 (ELv2; source-available, not OSI open source; free self-host, restriction on hosted managed service). `pip install arize-phoenix` / `uvx arize-phoenix serve`, UI at `localhost:6006`; evals via `arize-phoenix-evals`. [GitHub](https://github.com/Arize-ai/phoenix); [LICENSE](https://github.com/Arize-ai/phoenix/blob/main/LICENSE); [self-host license](https://www.arize.com/docs/phoenix/self-hosting/license) | Ollama via OpenAI-compatible endpoint or LiteLLM; pre-built faithfulness/hallucination/correctness evaluators; tracing instrumentor for Ollama Python client. [Ollama integration](https://github.com/Arize-ai/phoenix/blob/main/docs/phoenix/integrations/llm-providers/ollama.mdx); [LiteLLM/Ollama evals](https://arize.com/docs/phoenix/integrations/llm-providers/litellm/litellm-evals); [pre-built evaluators](https://docs.arize.com/phoenix/evaluation/how-to-evals/running-pre-tested-evals) | Local trace UI (OTel), datasets/experiments, session-level Hallucination evaluator; good if you want visual trace debugging or multi-turn session review. [Python quickstart](https://arize.com/docs/phoenix/evaluation/python-quickstart); [Hallucination](https://arize.com/docs/phoenix/evaluation/pre-built-metrics/hallucination) | Higher setup/ops overhead (server + UI + tracing concepts); overkill unless trace inspection is needed. |
| **LangSmith** | SaaS; free Developer plan = 1 seat, 5k base traces/month, cloud; Plus $39/seat/month; self-hosted only on Enterprise. [Pricing](https://www.langchain.com/pricing); [self-hosted docs](https://docs.langchain.com/langsmith/self-hosted); [pricing plans](https://docs.langchain.com/langsmith/pricing-plans) | Cloud tracing/eval platform; not a local-first judge tool. | Good observability if already using LangChain and cloud is acceptable. | Poor fit for fully local / no-paid-cloud constraint; self-hosting requires enterprise license. Skip for this project. |
| **Custom Python script** | Standard library + `requests`/`ollama` client; no extra framework. | Direct Ollama `/api/chat` or `/api/generate`; any local rubric prompt. | Exact control of multi-turn scripts, edit/delete events, session IDs, deterministic scoring, Ollama usage fields, timings, `/api/ps` memory, CSV/JSONL outputs, paired statistics. | Low install overhead; you implement metrics/validation yourself. Best core harness for a 10-day build. |

### Inferences
- **Recommended stack:** custom harness (generation, scenario execution, deterministic checks, usage/timing/memory capture) + one local judge rubric for claim/citation support. Validate it on hand labels. Add RAGAS *or* DeepEval only if you need its built-ins and have time to configure local judge/embeddings; do not run both frameworks against the same 60 answers unless you have spare laptop hours.
- **When each optional tool earns its keep:** RAGAS if you want standard published metric formulas and context precision/recall; DeepEval if your team likes pytest assertions and wants multi-turn knowledge-retention/conversation metrics; Promptfoo if you primarily compare prompt templates and like YAML/`npx`; Phoenix if you want a local trace UI or session-level evaluation; TruLens if its triad/tracing UI maps to your report; LangSmith only if cloud use and account creation are allowed.
- **Data capture schema for the custom harness:** one row per turn with `run_id`, condition (`prompt_style`, `memory`), `session_id`, `turn_idx`, `question`, `corpus_version`, `retrieved_chunk_ids`, `answer`, `citations`, gold labels, deterministic checks, judge labels+quotes, `total_duration`, `load_duration`, `prompt_eval_count`, `prompt_eval_cached_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`, client latency, `/api/ps` memory snapshot, model digest/version, errors. This makes later bootstrap/paired analysis straightforward.
- **Run the judge separately from generation timing.** Local judge calls can dominate runtime; do not include them in user-facing latency measurements.

### Gaps
- No independent head-to-head benchmark of these 2026 tool versions on small local Ollama models was found; installation overhead above is qualitative from official docs, not measured wheel size/runtime.
- RAGAS local quickstart explicitly shows local LLM setup but not a full local-embedding setup; verify answer-relevancy/answer-correctness embeddings are also local before trusting a zero-cloud claim.
- Versions, pricing, and licenses change quickly (RAGAS 0.4.4, DeepEval Dec 2026 release, LangSmith pricing); re-check immediately before submission.
- Phoenix is labeled “open source” in some places but uses ELv2; confirm acceptable use if licensing is part of the handbook.

---

## 5. LLM-as-judge: best practices and risks for local judges

### Takeaway
Use a local LLM judge only for rubric-based claim/citation classification, blind conditions, score atomic claims against quoted evidence, and validate against a small human-labeled set; known biases (verbosity, position, self-preference) make unvalidated holistic local-judge scores indefensible.

### Cited Findings
- **MT-Bench / LLM-as-a-Judge** documents position bias, verbosity bias (favoring longer verbose answers even if less clear/correct), and self-enhancement bias. [Zheng et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/91f18a1287b398d378ef22505bf41832-Paper-Datasets_and_Benchmarks.pdf)
- **Judging the Judges** (ACL 2025) finds position bias is not due to chance, varies significantly across judges and tasks, is strongly affected by the quality gap between candidates, and identifies judge-, candidate-, and task-level factors. [Judging the Judges](https://aclanthology.org/2025.ijcnlp-long.18/)
- **Justice or Prejudice?** (ICLR 2025) catalogs position, verbosity, self-preference, compassion-fade, and bandwagon biases in LLM judges. [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/fdca08d371e4b6c031397909e20043bd-Paper-Conference.pdf)
- **Self-Preference Bias** measures significant self-preference in GPT-4 and links higher scores to lower-perplexity/familiar outputs. [Wataoka et al., arXiv 2410.21819](https://arxiv.org/html/2410.21819)
- An EMNLP 2025 survey of LLM-as-a-judge notes persistent biases and challenges across judgment; a related survey catalogues the same risks. [From Generation to Judgment](https://aclanthology.org/2025.emnlp-main.138/); [A Survey on LLM-as-a-Judge](https://arxiv.org/html/2411.15594v6)
- Existing tools expose rubric-based judges (`llm-rubric`, Phoenix evaluators, DeepEval metrics), but they still require prompt/rubric design and validation. [Promptfoo LLM rubric](https://www.promptfoo.dev/docs/configuration/expected-outputs/model-graded/llm-rubric/); [Phoenix LLM evaluators](https://arize.com/docs/phoenix/evaluation/server-evals/llm-evaluators)

### Inferences
- **Use a claim-first rubric, not a 1–10 quality score.** Feed the judge: question, retrieved chunks with IDs, answer, and citations. Ask it to (1) split the answer into atomic factual claims; (2) label each claim `supported`, `contradicted`, or `unsupported` and quote the supporting span from the chunks or say none; (3) label each cited claim-citation pair `supporting` or `irrelevant`; (4) output strict JSON. Ignore style, confidence, and length. Compute faithfulness/citation metrics from the labels in Python.
- **Mitigations for known biases:**
  - *Verbosity bias:* claim-level binary labels rather than holistic preference; explicitly instruct “do not reward length or formatting”; report answer length/token counts separately; optionally test with padded/verbose answers on the calibration set.
  - *Position bias:* for pairwise comparisons, randomize/swap candidate A/B and score both orders (require consistency or average); for context ordering, shuffle chunks on a subset and check verdict stability; report flips.
  - *Self-preference bias:* if the generator and judge use the same local model, call it out as a limitation. Prefer a different local model family for the judge if hardware/time allows; otherwise blind model/condition names, use reference/evidence-grounded rubric, and hand-audit. [Wataoka et al.](https://arxiv.org/html/2410.21819)
  - *Judge calibration:* hand-label 20–30 stratified items (supported, unsupported/contradicted, citation-only error, refusal, conflict) by two students, resolve disagreements, then report judge–human agreement and Cohen’s κ. If agreement is poor, refine the rubric or fall back to human scoring for that category. Spot-check 20–30% of final outputs.
  - *Consistency:* run the judge at temperature 0 with fixed seed, rerun a small subset 2–3 times, and report verdict flip rate. Use deterministic checks for numeric facts, refusal patterns, and session leakage; don’t ask a judge to detect a marker/regex.
  - *Schema reliability:* validate JSON, log parse failures, and retry once with the schema/error; report and exclude/flag persistent failures rather than silently scoring them as 0 or 1.
- **Blind the judge to experimental condition.** Remove prompt-style labels, model names, and memory labels from judge inputs; otherwise the judge may infer “better” from formatting or expected condition.
- **Pilot the local judge on the actual model size.** Small local judges may struggle with multi-step claim extraction and long contexts; use the largest judge the laptop can run comfortably, process claims in small batches, and verify agreement before scaling to 100+ items.
- **Report judge metadata:** judge model/tag/digest, temperature/seed, prompt version, number of calls, parse-failure count, and human agreement.

### Gaps
- Magnitudes of self-preference and position bias are documented mostly for larger hosted models; bias levels for 1–8B local Ollama judges are not established here.
- No universally accepted minimum judge–human agreement threshold exists; it depends on stakes and whether the judge is screening or producing reported evidence.
- Local judge reliability with long policy contexts and structured JSON was not empirically tested in these sources.

---

## 6. Experiment design: fair prompt/memory comparisons and small-sample uncertainty

### Takeaway
Use a paired design on the same questions, hold model/quantization/retriever/runtime fixed, choose a deployment-like temperature and repeat generations to average nondeterminism, and report uncertainty with Wilson/bootstrap intervals based on unique questions (clustering by conversation where relevant); 20–60 questions give useful pilot evidence but wide intervals.

### Cited Findings
- **Miller (2024), “Adding Error Bars to Evals”** recommends: (1) standard errors of the mean via CLT (`SE = sqrt(Var(s)/n)`; for 0/1 scores `sqrt(p(1-p)/n)`), (2) clustered standard errors when questions are drawn in related groups, (3) resampling answers to reduce conditional variance, (4) inference on question-level paired differences when comparing variants, and (5) power analysis/sample-size planning. The paper shows clustered standard errors can be over 3× larger than naive SEs (DROP example: 1.34 vs 0.44). [Miller, arXiv 2411.00640](https://arxiv.org/html/2411.00640); [Anthropic summary](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Miller’s resampling analysis: with binary scores, averaging `K` resamples per question reduces variance; going from `K=1` to `K=2` cuts total variance by ~1/3, to `K=4` by ~1/2, with a limit of ~2/3 in that example. Pooling `K*N` answers as if independent is inconsistent. [Miller §3.1](https://arxiv.org/html/2411.00640)
- Miller §3.3 cautions against lowering sampling temperature merely to reduce variance: unless temperature itself is the object of study, changing it alters model behavior and can shift conditional variance into between-question variance; in two examples, T=0 tripled the variance of conditional means or shifted the expected score while inflating variance about fivefold. [Miller §3.3](https://arxiv.org/html/2411.00640)
- Power analysis matters: Miller’s illustrative calculation requires ~969 questions to detect a 3-point absolute difference at 80% power/5% alpha under stated assumptions; if n is fixed, invert the formula to get the minimum detectable effect. [Miller §5](https://arxiv.org/html/2411.00640)
- For proportions, NIST’s handbook recommends the Wilson score interval; NIST TN 2119 notes that for `n <= 40`, Wilson or Agresti–Coull may be preferred over the Wald interval. [NIST/SEMATECH confidence intervals](https://www.itl.nist.gov/div898//handbook/prc/section2/prc241.htm); [NIST TN 2119](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf). SciPy provides `proportion_ci(method='wilson')`. [SciPy docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)
- **Ollama reproducibility:** API docs show `seed` for reproducible outputs and a chat example with `seed` plus `temperature: 0`; docs also recommend lower temperature (e.g., 0) for structured outputs. [Ollama API docs](https://github.com/ollama/ollama/blob/main/docs/api.md); [Model options](https://docs.ollama.com/api/generate). However, the Ollama issue tracker reports that temperature 0 + fixed seed has not guaranteed bitwise reproducibility across GPU kernels, batching conditions, or different Ollama/model versions. [Ollama issue #5738](https://github.com/ollama/ollama/issues/5738)
- For multi-turn conversations, items within a conversation are not independent; this is exactly the clustering situation Miller describes. [ConvoMem](https://arxiv.org/html/2511.10523) and [mtRAG](https://direct.mit.edu/tacl/article/doi/10.1162/TACL.a.19/132114/mtRAG-A-Multi-Turn-Conversational-Benchmark-for) motivate evaluating conversations as multi-turn units rather than independent single questions.

### Inferences

**Design matrix and controls**
- **Fix:** model tag+digest, quantization, Ollama version, OS/CPU/GPU, `num_ctx`, `num_predict`, retriever/index/embedding model, top-k, chunking, prompt templates (except the factor being tested), judge model/rubric/seed.
- **Factors:** `prompt_style` = P1 baseline direct Q&A; P2 evidence-only + cite chunk IDs + refuse when insufficient; optionally P3 structured output/concise. `memory` = M0 none vs M1 recent window (e.g., last 2–4 messages or fixed token cap).
- **Paired questions:** every condition sees the same question set and, for memory, the same scripted conversation. For prompt-style generation comparisons, freeze retrieved contexts across prompt styles (isolates generation); also run one end-to-end condition if you want to report full-pipeline behavior. For memory comparisons, keep retrieval identical except any documented history-query rewrite.
- **Recommended sample:** 20–40 core single-turn questions (include ~25–30% unanswerable/conflict items) plus the ~8 memory/versioning conversations (14–20 probes). This fits 20–60 items while covering both axes. Avoid doing all statistics on single-run 20 items if you can afford repeats.
- **Repeats:** At intended deployment temperature, run 2–3 generations per question with fixed distinct seeds (e.g., 0, 1, 2) or resample `K=2–3`. Score each, then average per question (or use modal answer) before computing CIs; do not treat repeats as extra independent questions. If runtime is tight, screen conditions on 1 run and run 3 repeats for the finalists; report the reduced design.
- **Order and warm-up:** warm up the model once (or measure cold start separately), interleave/randomize condition order across questions to reduce drift from thermal throttling or cache state, and record load state.
- **Temperature:** evaluate at the temperature you would deploy; if the product uses 0, keep 0 and fixed seed, verify repeatability on a subset, and still repeat. Do not switch to 0 solely to shrink error bars: Ollama’s docs support deterministic settings, but Miller shows temperature changes can alter behavior and variance in non-obvious ways, and local runtime non-determinism persists. [Miller §3.3](https://arxiv.org/html/2411.00640); [Ollama issue #5738](https://github.com/ollama/ollama/issues/5738)

**Reporting and small-sample statistics**
- **For each binary rate** (correctness, supported answer rate, correct refusal, false refusal, stale-answer rate, leakage rate): report `k/n` plus 95% Wilson CI and n. For continuous judge scores (0–1 faithfulness etc.), report mean/median and a bootstrap 95% CI resampling questions (or conversations for memory items). State the method.
- **Paired comparisons:** compute per-question difference `d_i = score_A(i) - score_B(i)`, report mean difference + bootstrap CI (or paired t/Wilcoxon for continuous; McNemar/paired bootstrap for binary). For memory conversations, resample or cluster at the conversation level.
- **Do not count repeats as independent n.** `n` is unique questions/conversations; repeats estimate generation variance. Report repeat disagreement/flip rate separately.
- **Illustrative Wilson widths** (computed from NIST formula): at `n=40`, 32/40 = 80% has 95% CI ~65–90% (width ~24 pp); 20/40 = 50% has CI ~35–65% (width ~30 pp). At `n=20`, 16/20 = 80% has CI ~58–92% (width ~34 pp); at `n=60`, 48/60 = 80% has CI ~68–88% (width ~20 pp). Differences of a few percentage points on 20–60 questions are mostly noise.
- **Avoid fishing:** pre-register primary metrics and the main contrast(s), or label analyses exploratory. If comparing 3 prompts × 2 memory settings, report all cells with CIs and avoid claiming significance on the largest of many unplanned gaps.
- **Hold out prompts if tuning.** If you iterate prompt wording after seeing errors on the test set, the final number is optimistic; keep a small untouched holdout or clearly label results as development-set findings.
- **Report one explicit limitation**, e.g.: “Single laptop (CPU/GPU model), one quantized local model (tag/digest), n=<N> student-authored questions, judge validated on <M> hand-labeled items; results are a paired pilot and do not establish generalization to other models, users, or hardware. CIs assume questions are exchangeable draws from a question population.” This directly satisfies the handbook’s limitation requirement.

### Gaps
- No pilot variance estimate exists yet for this project, so minimum detectable effect/power cannot be computed in advance; run a small pilot and report it.
- Twenty–60 items cannot reliably detect small effects; there is no consensus “minimum acceptable n” for student policy RAG evaluations.
- Miller’s framework assumes questions are sampled from a super-population; a hand-authored, non-random test set gives model-based uncertainty, not strict probability-sampling coverage. Wording ambiguity and judge noise add unaccounted uncertainty.
- Optimal repeat count `K` for small local Ollama chat depends on observed within-question variance and is not established here.

---

## 7. How to measure latency, tokens, peak memory, and cost for local Ollama models?

### Takeaway
Combine Ollama’s usage/timing fields (server-side, nanoseconds) with client-side wall-clock timings; report prompt/output tokens, throughput, p50/p95 end-to-end latency including retrieval, cold-start load separately, and loaded-model memory from `/api/ps` (`size`, `size_vram`, `context_length`) alongside hardware/version metadata. Local API cost is $0, but report wall time/tokens and state whether electricity was measured or only estimated.

### Cited Findings
- Ollama API responses expose: `total_duration` (time spent generating response), `load_duration` (model load time), `prompt_eval_count` (input tokens), `prompt_eval_cached_count` (prompt tokens read from cache), `prompt_eval_duration` (uncached prompt evaluation time), `eval_count` (output tokens generated), `eval_duration` (output generation time). All timing values are in nanoseconds; for streaming, usage fields arrive in the final chunk where `done=true`. [Ollama Usage](https://docs.ollama.com/api/usage); [Generate API](https://docs.ollama.com/api/generate); [Chat API](https://docs.ollama.com/api/chat)
- Documented throughput formula: `output tokens/s = eval_count / (eval_duration / 1e9)`. [Ollama Usage](https://docs.ollama.com/api/usage)
- `GET /api/ps` (and `ollama ps`) lists running models with `name`, `model`, `size`, `digest`, `details`, `expires_at`, `size_vram` (VRAM bytes), and `context_length`. CLI output shows `SIZE`, `PROCESSOR` (GPU/CPU placement), `CONTEXT`, and `UNTIL`. [Ollama List Running Models](https://docs.ollama.com/api/ps); [Ollama Context length](https://docs.ollama.com/context-length)
- Ollama supports `seed` and `temperature` sampling options; API docs show reproducible-output requests with `seed` and chat with `seed` + `temperature: 0`. [Ollama API docs](https://github.com/ollama/ollama/blob/main/docs/api.md); [Generate API options](https://docs.ollama.com/api/generate)
- Standard OS tools can measure process wall time and peak resident set size: GNU `time -v` reports elapsed time and maximum resident set size on Linux; Python `time.perf_counter()` provides monotonic wall-clock timing. [GNU time manual](https://www.gnu.org/software/time/manual/time.html); [Python time docs](https://docs.python.org/3/library/time.html)
- No official Ollama field reports retrieval latency, user-visible TTFT, or total OS peak memory; these require client/instrumentation choices.

### Inferences

**Per-turn measurement recipe**
1. **Start timer** with `time.perf_counter()` before retrieval; record retrieval/reranking duration separately. Then call Ollama and record first streamed content token (TTFT) and final completion (`done=true`). Compute client end-to-end latency = `t_done - t_start` (including retrieval + prompt build + generation + any post-processing). Exclude judge scoring runs from this measurement.
2. **Capture Ollama usage from the final response/chunk:** `total_duration`, `load_duration`, `prompt_eval_count`, `prompt_eval_cached_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`. Compute `total_tokens = prompt_eval_count + eval_count`; `throughput_tps = eval_count / (eval_duration / 1e9)` (guard zero division); report cached prompt tokens separately (a memory window increases prompt tokens and may hit prompt cache).
3. **Warm vs cold:** run one unrecorded warm-up generation before timed batches (unless measuring cold start). Record first-call `load_duration`/latency separately as cold start.
4. **Latency summary:** report median (p50) and p95 client end-to-end latency, plus max and n; state percentile method. With small n, p95 is close to the maximum and unstable, so show median, p95, and max. Also report server-side `total_duration` and retrieval time separately so readers can see where time went.
5. **Memory:** while the model is loaded immediately after each batch/turn, query `GET /api/ps` and record `size`, `size_vram`, `context_length`, plus `ollama ps` processor placement. Report these as Ollama-reported loaded-model memory, along with machine RAM/GPU and model quantization; they are not the same as whole-system peak. If you need OS-level peak, run a dedicated benchmark server under `/usr/bin/time -v` or sample the Ollama runner process, and document the method; avoid claiming comparability across different `num_ctx`/quantization.
6. **Cost:** report local API/cloud cost = $0. Do not silently call total cost zero: report wall-clock time, total tokens, and memory as resource use. If you want monetary cost, estimate electricity as `average wall power (kW) * runtime (h) * electricity tariff` and state that power was estimated/measured; otherwise explicitly say electricity/hardware depreciation were not monetized.
7. **Environment metadata:** record Ollama version, model tag+digest, parameter size/quantization (available from `/api/ps` details), CPU/GPU, RAM, OS, `num_ctx`, `num_predict`, prompt version, retriever/index version, and date.

**Suggested results table columns per condition**
`n | correct % (95% CI) | faithfulness | supported-answer % | correct refusal % | false refusal % | p50 latency | p95 latency | prompt tokens | output tokens | tokens/s | ps size / size_vram`

### Gaps
- Ollama’s fields cover server-side model processing only; they do not include RAG retrieval, client/network overhead, or TTFT unless you measure streaming client-side.
- `/api/ps` `size` is Ollama’s reported model memory; official docs describe `size` as “Size of the model in bytes” and `size_vram` as VRAM bytes, but do not establish that this equals whole-OS/process peak memory across all backends. Report the measurement method clearly.
- No performance numbers were measured on the project laptop in this research; all latency/memory values are hardware-, model-, quantization-, and context-length-specific.
- No standard method for local electricity/cost accounting was found; optional power metering is needed for a defensible energy claim.
