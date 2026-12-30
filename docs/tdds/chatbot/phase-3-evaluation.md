# Mazen Belal Student Chatbot — Phase 3 Evaluation

**Status:** implemented
**Owner:** Mazen Belal
**Index:** `docs/tdds/chatbot/index.md`
**References:** Handbook pp. 16 and 18; `docs/chatbot-docs/chatbot-spec.md` §12
**Decision sources:** Phase 3 scope review (2026-12-26). Where this part and spec §12 differ, this part is the smaller, newer scope.

## 1. Problem and scope

We can see that the chatbot works, but we cannot yet say how often. This part builds a repeatable test that asks fixed questions, compares each reply with a known correct answer, and saves the numbers.

**In scope:** 30 made-up policies, 40 single questions, 5 conversations, one script, automatic scoring and a results view in the Generation tab.

**Out of scope:** fixing what the test finds; search quality scores (Member 2).

**Changed on 30 December 2026:** a harder set of policies and questions, a `parts` experiment, and Ledia's search in every run. Older results and questions are in Git history (`55a7c57`) and cannot be compared with these.

## 2. Terms and contracts

| File | Purpose |
|---|---|
| `experiments/chatbot/cases.json` | Policies, questions and conversations with their expected results |
| `experiments/chatbot/run_eval.py` | Runs the cases, scores them and writes the results |
| `experiments/chatbot/results/*.csv` | One row per reply, plus `summary.csv` with one row per setup |
| `chatbot/experiment_view.py` | Generation tab: shows one table per experiment and offers the CSV downloads |

- **Setup:** one combination of model, prompt, memory and part switched off.
- **Default setup:** Qwen3.5 9B, `few_shot` prompt, memory on. This is what the app uses.
- **Memory off:** every message uses a new session ID, so the chatbot never sees earlier questions. This needs no change to the chatbot.
- **Repeat:** the same cases run again with another seed (42, 43, 44).

```bash
.venv/bin/python -m experiments.chatbot.run_eval --preset models|parts|prompts|memory [--repeats 3]
```

| Preset | What changes | What stays the same | Cases |
|---|---|---|---|
| `models` | Qwen 9B, Gemma 12B, Qwen 4B, Qwen 2B | `few_shot`, memory on | 40 questions |
| `parts` | One part switched off: the formal version, Ledia's reranker or the answer checks | Qwen 9B, `few_shot`, memory on | 40 questions |
| `prompts` | `short` | Qwen 9B, memory on | 40 questions |
| `memory` | On, off | Qwen 9B, `few_shot` | 5 conversations |

`parts` and `prompts` are compared with the Qwen 9B row of `models`, which is the whole chatbot. The script pauses 30 seconds between models, because fast switching may have crashed a graphics driver once.

## 3. Rules and outcomes

### 3.1 Scoring order

The first rule that matches decides the outcome.

1. The chatbot raised a service error → `error`.
2. Expected `answer` or `conflict`, but it refused → `false_refusal`.
3. Expected `answer`, `conflict` or `refuse`, but it asked back or only chatted → `asked_back`.
4. The reply contains a forbidden fact → `wrong`.
5. Expected `answer`: `correct` only if every required fact is present and the expected policy is cited at its current version. Anything else → `wrong`.
6. Expected `refuse`: status `insufficient` → `correct`; anything else → `missed_refusal`.
7. Expected `conflict`: status `conflict` citing both policies → `correct`; anything else → `wrong`.
8. Expected `chat` (greetings and small talk): no citations and not a refusal → `correct`; anything else → `wrong`.
9. Expected `ask_back` (not enough context): no citations → `correct`; anything else → `wrong`.

The page groups these: **No answer** is `false_refusal` and `asked_back`; **Wrong** is `wrong` and `missed_refusal`.

Required facts may list accepted spellings, such as `3 days|three days`. Matching ignores upper and lower case.

### 3.2 What the summary reports

Each setup gets one row: correct, no answer and wrong out of all questions, correct replies for each kind of question, median and slowest time, average tokens, model memory, and number of runs.

### 3.3 Results, 30 December 2026

Three runs of each setup. The numbers are in the Generation tab and `results/`.

- **Models:** Gemma 12B (82%) and Qwen 9B (79%) are too close to separate. Qwen 4B (62%) and 2B (58%) are faster but clearly worse.
- **Parts:** without the formal version the score falls from 79% to 65%, and without the reranker to 72%. **The answer checks made no measurable difference** (79% with, 80% without). They sometimes remove a useful sentence, such as "you will lose 10 marks".
- **Prompts:** the full rules score 79% and the short paragraph 43%, mostly because it refuses.
- **Memory:** 90% with, 46% without.
- **Biggest cause of mistakes:** the loan rules for undergraduates and postgraduates were reported as a conflict, even for questions about fines and study rooms. That was 12 of the 25 replies Qwen 9B did not get right.

After the run we fixed three marking mistakes and re-marked the saved replies: "30-minute" now counts as "30 minutes", a refusal that contains "yes or no" is a refusal, and asking back is not a wrong answer. Eight replies changed, one of them to `correct`.

## 4. State and data

- Policies go into a temporary library that is deleted after the run. `data/live` is never opened.
- Conversations that edit or delete a policy start from a fresh library each time.
- One unrecorded question loads each model first, so load time does not count. Other models are unloaded before that, because a model that only partly fits on the GPU runs slower. Close the app while measuring, because it shares the GPU.
- **Tokens:** `respond()` reports only its last model call. The script counts every call itself, including the query rewrite and any repair.
- Every row stores the date, commit, model, prompt, memory, seed, question, reply, cited passages, outcome, time and tokens.

### 4.1 Policies and questions

They are in `experiments/chatbot/cases.json`: 24 questions with an answer, 8 that no policy covers, 4 where two policies disagree, and 4 that are only chat. No question was tried on the chatbot before the run.

### 4.2 Conversations

| Name | Steps | Checks |
|---|---|---|
| Follow-up | "When should I report a missed exam?" (Q1) → "how many days do i have for that" → "and if i was in hospital?" | 3 days, 3 days, 7 days |
| Policy edited | Q1 → staff change 3 days to 5 → "how long do i have again" | 3 days, then 5 days from version 2; never "3 days" |
| Policy deleted | "my prof graded me unfairly" → staff delete Grade appeals → "how many days was that" | 10 days, then a refusal; never "10 days" |
| Two chats | A: Q1, B: "what happens if i bring a book back late", A: "how long do i have for that", B: "how much is it per day" | A says 3 days, B says 2 pounds; neither uses the other's topic |
| Clear chat | Q1 → Clear chat → "how long do i have for that" | 3 days, then `ask_back` |

## 5. Options considered

| Decision | Chosen | Rejected and why |
|---|---|---|
| Size | 40 questions, 5 conversations | 20 questions: Qwen 9B got them all right, so nothing could score higher |
| Scoring | Required and forbidden facts | An AI judge: needs 20–30 hand labels just to check the judge |
| Statistics | Counts, median and slowest | Bootstrap, McNemar, κ and p95: little value with this few questions |
| Memory modes | On and off | A third mode without rewriting: needs a new switch in the chatbot |
| Conflict | Save two policies that disagree, so the model must notice | Handing the chatbot a ready-made conflict: it answers from a fixed template without the model, and unit tests already cover that |
| Service failure and retry | Leave to the existing unit tests | Adding it here: it tests code, not answer quality |
| Generation tab | Show saved results | Running tests in the browser: takes minutes and competes with the chat for the GPU |
| Location | `experiments/chatbot/` | `results/chatbot/` from spec §12: the handbook gives each member a folder in `experiments/` |

## 6. Behaviour scenarios / acceptance

1. Unit tests cover every outcome in 3.1 with fixed replies and need no model.
2. A run leaves `data/live` unchanged.
3. With memory off, no reply receives earlier questions.
4. In "Policy edited", a reply that still says 3 days is scored `wrong`.
5. Stopping a run early keeps the rows already written.
6. A model that is not installed is reported and skipped; the others still run.
7. The Generation tab shows the summary to admins, refuses students, and says how to create results when there are none.
8. The existing tests, `test_library.py` and `smoke.py` still pass.

## 7. Open questions and limits

**For review:**
- Are the expected results in `cases.json` right? Every number depends on them.
- Can Members 1 and 2 add a few questions each? The author of a system tends to write questions it can answer.

**Limits to state in the report:**
- Forty questions show large differences, not small ones. The page calls a gap under 5 points too close to separate.
- The graduation question is a weak conflict: giving both dates, as Qwen 9B did, is a fair answer, but it counts as wrong.
- Scoring checks the listed facts only. Read the replies in the CSV before quoting a number, because an extra wrong sentence could go unnoticed.
- Policies are made up and short; real ones will be harder.
