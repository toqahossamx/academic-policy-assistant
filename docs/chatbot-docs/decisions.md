# Chatbot decisions

**Owner:** Mazen Belal

Why the student chatbot works the way it does. How it works is in `chatbot-spec.md`; every test reply is in `experiments/chatbot/results/`.

Sources were collected on 23 December 2026. Open the source before quoting its numbers.

| Decision | Why | What we gave up |
|---|---|---|
| **Run models locally with Ollama**, Qwen3.5 9B by default | Student questions stay on the laptop, and there are no usage limits. 9B fits a 12 GB card and scored best in our first test [1] [2] | Slower than cloud models, and it needs a good graphics card |
| **Offer one cloud model through OpenCode Go**, only when a key is set | Teammates without a graphics card can run the app. Search, prompts and checks stay the same | Questions leave the computer, it needs a paid key, and it is not in our experiments |
| **Check every answer in Python** instead of trusting the prompt | Models cite sources that don't support the claim [3], and answer when policies conflict [4] | Extra code, and sometimes a refusal when the answer was fine |
| **Require an exact quote** for each cited policy, and match numbers to it | A wrong deadline is the worst mistake this app can make, and a computer can check for it | Rules without a number are harder to check |
| **Judge sentences without a source by meaning** | Our first version allowed only certain phrases and rejected good answers | One more short model call. It cannot spot a false "the policy doesn't mention..." |
| **Show both sides of a conflict** and send the student to the policy office | Policies have no scope or priority, so the app cannot know which one wins [4] [5] | The student has to ask someone |
| **Treat policy text as data, not instructions**, and give the chat no staff actions | No prompt fully prevents hidden instructions [6] | None for students |
| **Search again on every message**, and never store old policy answers | An old answer could repeat a deadline that staff have changed | It cannot repeat its last answer word for word |
| **Remember the last 4 turns** | Enough for "how many days is that?". Guidance suggests 2 to 5 turns [5] [7] | It forgets older messages |
| **Turn each message into a formal search** | "im broke and cant pay" scored 0.28 against the tuition policy as typed, and 0.73 as "payment of tuition fees" (cutoff 0.30) | One more short model call |
| **Set up by editing one file**, with no setup wizard | A wizard and a hardware page took about 750 lines, and copying `config.example.json` does the same job | Setup is a little more manual |
| **Give the model labels (P1, P2), not real policy IDs** | IDs are random, and they changed whether the same question was answered | None |

## What went wrong, and the fix

- **Good answers were refused.** "How do I appeal a grade and who makes the final decision" got the right rule plus an honest "the policy doesn't say who decides", and the checker rejected the second sentence. We now judge such sentences by meaning, and use short labels instead of random IDs.
- **"hello" got an exam rule.** The search step had to produce a policy topic, so the 2B model invented one. It can now say that a message is not a policy question.

Correct replies before and after these fixes, over four models with one run each on the first 20 questions (`summary.csv` in Git history, commit `55a7c57`). Newer results are in `docs/tdds/chatbot/phase-3-evaluation.md`:

| | Before | After |
|---|---|---|
| Greetings and vague messages | 4/16 | 16/16 |
| Policy questions | 28/40 | 34/40 |

Some of these questions were also used while fixing the problems, so new questions would be a fairer test.

## Sources

1. [Qwen3.5 9B model card](https://huggingface.co/Qwen/Qwen3.5-9B) and [Ollama page](https://ollama.com/library/qwen3.5:9b-q4_K_M)
2. [Speed test on the same graphics card](https://github.com/mohanish3/benchmark-5070ti-12-vram)
3. [Correctness is not Faithfulness in RAG Attributions](https://arxiv.org/abs/2412.18004)
4. [Evidence Sufficiency Benchmark](https://doi.org/10.32604/cmc.2026.086343) and [DRAGged into Conflicts](https://arxiv.org/abs/2506.08500)
5. [Microsoft: RAG prompt engineering](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-prompt-engineering)
6. [OWASP: Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection) and [RAG Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html)
7. [NVIDIA: multi-turn RAG](https://docs.nvidia.com/rag/latest/multiturn.html)
