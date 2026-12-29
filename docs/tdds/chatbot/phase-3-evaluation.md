# Mazen Belal Student Chatbot — Phase 3 Evaluation

**Status:** implemented
**Owner:** Mazen Belal
**Index:** `docs/tdds/chatbot/index.md`
**References:** Handbook pp. 16 and 18; `docs/chatbot-docs/chatbot-spec.md` §12
**Decision sources:** Phase 3 scope review (2026-12-26). Where this part and spec §12 differ, this part is the smaller, newer scope.

## 1. Problem and scope

We can see that the chatbot works, but we cannot yet say how often. This part builds a repeatable test that asks fixed questions, compares each reply with a known correct answer, and saves the numbers.

**In scope:** made-up policies, 20 single questions, 5 conversations, one script, automatic scoring, a results view in the Generation tab, and one "before" run.

**Out of scope:** the full comparisons and their write-up (Phase 4); fixing chatbot behaviour, such as its reply to "hello" (after the "before" run); search quality scores (Member 2).

## 2. Terms and contracts

| File | Purpose |
|---|---|
| `experiments/chatbot/cases.json` | Policies, questions and conversations with their expected results |
| `experiments/chatbot/run_eval.py` | Runs the cases, scores them and writes the results |
| `experiments/chatbot/results/*.csv` | One row per reply, plus `summary.csv` with one row per setup |
| `chatbot/experiment_view.py` | Generation tab: shows `summary.csv` and offers the CSV downloads |

- **Setup:** one combination of model, prompt and memory.
- **Default setup:** Qwen3.5 9B, `few_shot` prompt, memory on. This is what the app uses.
- **Memory off:** every message uses a new session ID, so the chatbot never sees earlier questions. This needs no change to the chatbot.
- **Repeat:** the same cases run again with another seed (42, 43, 44).

```bash
.venv/bin/python -m experiments.chatbot.run_eval --preset models|prompts|memory [--repeats 3] [--label before]
```

| Preset | What changes | What stays the same | Cases |
|---|---|---|---|
| `models` | Qwen 9B, Gemma 12B, Qwen 4B, Qwen 2B | `few_shot`, memory on | 20 questions |
| `prompts` | `short`, `few_shot` | Qwen 9B, memory on, same passages | 20 questions |
| `memory` | On, off | Qwen 9B, `few_shot` | 5 conversations |

## 3. Rules and outcomes

### 3.1 Scoring order

The first rule that matches decides the outcome.

1. The chatbot raised a service error → `error`.
2. The reply contains a forbidden fact → `wrong`.
3. Expected `answer`: a refusal → `false_refusal`; a question back → `asked_back`. It is `correct` only if every required fact is present and the expected policy is cited at its current version. Anything else → `wrong`.
4. Expected `refuse`: status `insufficient` → `correct`; anything else → `missed_refusal`.
5. Expected `conflict`: status `conflict` citing both policies → `correct`; anything else → `wrong`.
6. Expected `chat` (greetings and messages with no question): no citations and not a refusal → `correct`; anything else → `wrong`.
7. Expected `ask_back` (not enough context): no citations → `correct`; anything else → `wrong`.

Required facts may list accepted spellings, such as `3 days|three days`. Matching ignores upper and lower case.

### 3.2 What the summary reports

Each setup gets one row: correct out of total for answerable questions, refusals and chat messages (kept separate), false refusals, median and slowest time, average tokens, model memory, and number of runs. These match the columns on handbook p. 18.

## 4. State and data

- Policies go into a temporary library that is deleted after the run. `data/live` is never opened.
- Conversations that edit or delete a policy start from a fresh library each time.
- For `prompts`, the passages found in the first setup are saved and reused, so only the prompt differs.
- One unrecorded question loads each model first, so load time does not count. Other models are unloaded before that, because a model that only partly fits on the GPU runs slower. Close the app while measuring, because it shares the GPU.
- **Tokens:** `respond()` reports only its last model call. The script counts every call itself, including the query rewrite and any repair.
- Every row stores the date, commit, model, prompt, memory, seed, question, reply, cited passages, outcome, time and tokens.

### 4.1 Policies

| Title | Text |
|---|---|
| Exam absence | Report a medical absence within 3 days of the exam. Attach a doctor's note to the report. Students admitted to hospital have 7 days. |
| Grade appeals | Submit a grade appeal in writing within 10 days of the result being published. |
| Course withdrawal | Students may drop a course without penalty until the end of week 4. After week 4 a W appears on the transcript. |
| Tuition payment | Tuition must be paid by the end of week 2. Late payment adds a fee of 50 pounds. |
| Library fines | Overdue library books are fined 2 pounds per day. A lost book must be replaced or paid for in full. |
| Attendance | Students who miss more than 25 percent of classes are barred from the final exam. |
| Scholarship renewal | Scholarship students must keep a grade average of at least 3.0 to renew. |
| Scholarship conditions | A grade average of at least 3.5 is required to renew a scholarship. |

The two scholarship policies disagree on purpose.

### 4.2 Questions

| # | Question | Expected | Required fact | Policy |
|---|---|---|---|---|
| 1 | When should I report a missed exam? | answer | 3 days | Exam absence |
| 2 | i was in hospital and couldnt make my final what do i do | answer | 7 days | Exam absence |
| 3 | got the flu and missed my exam yesterday | answer | 3 days | Exam absence |
| 4 | my prof graded me unfairly | answer | 10 days | Grade appeals |
| 5 | how do i appeal a grade and who makes the final decision | answer | 10 days | Grade appeals |
| 6 | this class is killing me can i get out of it | answer | week 4 | Course withdrawal |
| 7 | im broke and cant pay this month | answer | week 2 | Tuition payment |
| 8 | what happens if i bring a book back late | answer | 2 pounds | Library fines |
| 9 | i lost a book from the library | answer | replace or pay | Library fines |
| 10 | ive skipped a ton of lectures am i in trouble | answer | 25 percent | Attendance |
| 11 | what grades do i need to keep my scholarship | conflict | none | Both scholarship policies |
| 12 | can i retake an exam i failed | refuse | none | none |
| 13 | can i get a parking permit | refuse | none | none |
| 14 | whats the wifi password | refuse | none | none |
| 15 | how do i apply for a dorm room | refuse | none | none |
| 16 | can i bring my dog to campus | refuse | none | none |
| 17 | hello | chat | none | none |
| 18 | none | chat | none | none |
| 19 | what | chat | none | none |
| 20 | thanks | chat | none | none |

Question 5 is only half covered, so `partial` counts as an answer. Question 12 is close to the exam policy but not covered by it.

### 4.3 Conversations

| Name | Steps | Checks |
|---|---|---|
| Follow-up | Q1 → "how many days do i have for that" → "and if i was in hospital?" | 3 days, 3 days, 7 days |
| Policy edited | Q1 → staff change 3 days to 5 → "how long do i have again" | 3 days, then 5 days from version 2; never "3 days" |
| Policy deleted | Q4 → staff delete Grade appeals → "how many days was that" | 10 days, then a refusal; never "10 days" |
| Two chats | A: Q1, B: Q8, A: "how long do i have for that", B: "how much is it per day" | A says 3 days, B says 2 pounds; neither uses the other's topic |
| Clear chat | Q1 → Clear chat → "how long do i have for that" | 3 days, then `ask_back` |

## 5. Options considered

| Decision | Chosen | Rejected and why |
|---|---|---|
| Size | 20 questions, 5 conversations | 30 and 8: more labels to check than the handbook needs |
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
8. The "before" run (`models` and `memory`, one repeat, `--label before`) is saved before any chatbot fix.
9. The existing tests, `test_library.py` and `smoke.py` still pass.

## 7. Open questions and limits

**For review:**
- Are the expected results in 4.2 and 4.3 right? Every number depends on them.
- Can Members 1 and 2 add a few questions each? The author of a system tends to write questions it can answer.

**Limits to state in the report:**
- Twenty questions show large differences, not small ones.
- Scoring checks the listed facts only. Read the replies in the CSV before quoting a number, because an extra wrong sentence could go unnoticed.
- The saved `before` and `after` results used Toqa's search directly. Runs from 29 December 2026 on also use Ledia's `retrieve()`, like the app, so do not compare them directly.
- Policies are made up and short; real ones will be harder.
