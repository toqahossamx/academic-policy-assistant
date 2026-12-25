# Mazen Belal Chatbot Plan

**Status:** Planning only (no implementation started) · **Owner:** Mazen Belal · **Spec:** `docs/chatbot-spec.md`

Work follows the Team Handbook ten-day milestones and the repo branch `feature/chatbot`. Keep diffs small and consistent with existing repo patterns (`unittest`, stdlib where possible, Gradio 5.50).

---

## 1. Target Files and Deliverables

### New/changed code (when implementation starts)

| Path | Purpose |
|---|---|
| `chatbot/config.example.json` | Committed config template: four model entries, defaults, auth placeholders, retrieval mode/budget, timeouts |
| `chatbot/config.json` | **Untracked** local credentials/config; created by wizard; add to `.gitignore` |
| `chatbot/config.py` | Load/validate config + optional env overrides, defaults, model registry |
| `chatbot/onboarding.py` | First-run setup-only Gradio wizard + staff System check panel; OS/hardware/Ollama detection, model recommendation, credential/config save, streaming `ollama pull` |
| `chatbot/ollama.py` | Stdlib HTTP client: `/api/chat`, `/api/tags`, `/api/ps`, `/api/show`; timeouts; usage extraction |
| `chatbot/prompts.py` | JSON schema + prompt variants `short`, `guardrails`, `few_shot`; rewrite prompt |
| `chatbot/validation.py` | Passage validation/sanitization, quote/sentence checks, status routing, conflict/injection validation |
| `chatbot/service.py` | Memory store, query rewrite, `answer`, `clear_session`, `set_model`, retrieval adapter, sample provider |
| `chatbot/experiment_view.py` | `generation_experiment_view()` Gradio preset/single-run UI + CSV download |
| `chatbot/evaluate.py` (or `experiments/chatbot/run_eval.py`) | Offline harness: fixture index, 3-run experiments, metrics, judge subset, CSV/JSONL |
| `experiments/chatbot/policies.json` | ~12 fictional fixture policies |
| `experiments/chatbot/questions.json` | 30 labeled questions + gold facts/IDs |
| `experiments/chatbot/conversations.json` | 8 scripted multi-turn conversation probes |
| `results/chatbot/*` | Raw results + summaries + metadata |
| `tests/test_chatbot.py` | Unit tests (stdlib `unittest` + mocks); mock Ollama/retrieval; no live model required |
| `app.py` | New tab layout, chat UI, auth wiring, config launch gate, experiments sub-tabs |
| `README.md` | Setup, Ollama model pull commands, config copy, roles, evaluation commands, limitations |
| `.gitignore` | Add `chatbot/config.json` (preserve existing user changes such as `my-docs/`) |

### Key fixed interfaces/defaults

- `answer(question, session_id) -> {"answer": str, "citations": [passage_id, ...]}`
- `clear_session(session_id) -> None`; `set_model(session_id, model) -> None`
- Models: `qwen3.5:9b-q4_K_M` (default), `gemma4:12b-it-qat`, `qwen3.5:4b`, `qwen3.5:2b` (4th ultra-light option)
- First-run: setup-only Gradio wizard when `chatbot/config.json` missing/incomplete; saves config then asks user to restart `python app.py` for authenticated app.
- Recommendation thresholds: VRAM >=11.5 GiB → Qwen 9B; >7.5–<11.5 GiB → Qwen 4B; <7.5 GiB → Qwen 2B. No GPU: RAM >=16 GiB → Qwen 4B; 8–<16 GiB → Qwen 2B; <8 GiB → Qwen 2B with tight-memory warning. Gemma 12B optional alternative only, never default; require disk >= model size + 2 GiB.
- Evidence budget: 6,000 chars; context 8,192; temperature 0.1 / top_p 0.9 / seed 42 / num_predict 320 / keep_alive 10m / think false
- Memory: last 4 turns, max 100 sessions, 60-minute TTL, never store/send old assistant answer text
- Statuses: `answer`, `partial`, `clarify`, `insufficient`, `conflict`; deterministic short-circuit for retrieval `missing`/`conflict`

---

## 2. Phase Plan

### Phase 0 — Environment and model setup (Day 1–2)

- [ ] Confirm `.venv` Python 3.12 works (`smoke.py`, `test_library.py` already pass).
- [ ] Install Ollama locally (separate from Python env); start service on `127.0.0.1:11434`.
- [ ] Pull models:
  - `ollama pull qwen3.5:9b-q4_K_M`
  - `ollama pull gemma4:12b-it-qat`
  - `ollama pull qwen3.5:4b`
  - `ollama pull qwen3.5:2b` (4th ultra-light option)
- [ ] Probe `/api/tags`, `/api/show` (thinking support/metadata), `/api/chat` with `format` schema, and record model digests/sizes.
- [ ] Create `chatbot/config.example.json` with four model entries + non-secret defaults; add `chatbot/config.json` ignore rule; verify onboarding/wizard path creates the untracked config.
- [ ] Smoke-test `/api/chat` with each model at `num_ctx=8192`, `think=false`; capture baseline speed/VRAM notes on Windows/Linux where available.

**Exit:** all four models respond through local Ollama; config/example ready; no secrets tracked.

### Phase 1 — Core evidence-gate service and unit tests (Day 2–4)

- [ ] `config.py`: load JSON config, validate passwords credentials presence at launch only, validate model tags, retrieval mode (`live`/`sample`), defaults; allow `build()`/tests without launch config.
- [ ] `ollama.py`: chat call with structured JSON, explicit timeouts, usage/timing fields, service error on connection/missing model; query model list/ps helpers.
- [ ] `prompts.py`: JSON schema and three prompt variants; evidence block serialization with `P1..Pn` labels and untrusted data marker; rewrite prompt.
- [ ] `validation.py`:
  - [ ] passage field validation, dedupe, whole-passage budget fitting;
  - [ ] invisible Unicode/HTML sanitization;
  - [ ] exact quote substring validation after whitespace normalization;
  - [ ] sentence marker/coverage check; passage-ID membership;
  - [ ] status/result validation; clarify single-question/no-citation rule; conflict two-passage verification; injection suspect IDs;
  - [ ] one repair retry path then fail-closed insufficient.
- [ ] `service.py`:
  - [ ] retrieval adapter + explicit sample provider (labeled) + live mode requiring `retrieval.retrieve`;
  - [ ] lock-protected bounded memory store (last 4 turns, 100 sessions, TTL 60 min); completed outcomes only; failed turns never stored;
  - [ ] clarifying question context; standalone query rewrite with fallback to original;
  - [ ] `answer`, `clear_session`, `set_model`;
  - [ ] deterministic missing/conflict/insufficient templates; source rendering metadata.
- [ ] `tests/test_chatbot.py` with mocked Ollama/retrieval covering:
  - [ ] answer/partial/clarify/insufficient/conflict/missing/service error paths;
  - [ ] exact quote pass/fail, repair success/fail, injection drop/retry, unknown passage ID;
  - [ ] model conflict validation vs unsupported flag;
  - [ ] memory window/TTL/max sessions, failed turn not stored, clarify context, clear, query rewrite fallback;
  - [ ] old assistant answers absent from prompts/state; stale answer after edit/delete with fixture;
  - [ ] `set_model` unknown/valid; empty input validation;
  - [ ] citation ordering/dedup and source metadata correctness.

**Exit (Day 3 prototype):** sample evidence path answers and returns missing reply; unit tests pass for all status/validation/memory logic.

### Phase 2 — Gradio onboarding, chat, auth, and app integration (Day 4–6)

- [ ] `chatbot/onboarding.py`:
  - [ ] cross-platform detection: OS (`platform`), CPU/RAM (`psutil`), disk free (`shutil.disk_usage`), NVIDIA VRAM via `nvidia-smi` list args + Windows common path fallback; other GPUs → unknown/CPU profile.
  - [ ] model registry/recommendation thresholds:
    - [ ] VRAM >=11.5 GiB → Qwen3.5 9B; >7.5–<11.5 GiB → Qwen3.5 4B; <7.5 GiB → Qwen3.5 2B;
    - [ ] no GPU: RAM >=16 GiB → Qwen3.5 4B; 8–<16 GiB → Qwen3.5 2B; <8 GiB → Qwen3.5 2B + warning;
    - [ ] Gemma 12B optional/non-default; disk check >= model size + 2 GiB.
  - [ ] first-run setup-only Gradio wizard: machine summary card, 4-model selector with recommendation reason/installed status, credential fields (student/admin usernames prefilled, masked required passwords), OS-specific Ollama install guidance + Re-check, explicit Download button streaming `ollama pull` lines (subprocess list args, shell=False, concurrent-run guard), Finish writes `chatbot/config.json` (with warning if Ollama/model not ready) then shows restart instruction.
  - [ ] staff-only System Check panel: live specs/Ollama/model status, recommendation, Re-check, download selected model, Set as default (writes validated `default_model`).
  - [ ] unit tests with mocked Windows/Linux profiles, nvidia-smi outputs (including 12,227 MiB card), missing Ollama, disk-too-low, credential validation, recommendation thresholds, subprocess parsing; no real hardware required.
- [ ] `app.py` restructuring:
  - [ ] top-level tabs: `Ask a policy | Policies | Test search | Experiments`;
  - [ ] Experiments sub-tabs: `Indexing` (existing), `Retrieval` (Member 2 placeholder now), `Generation` (`generation_experiment_view`), `System check` (staff-only);
  - [ ] `__main__` first-run branch: config incomplete/missing → launch setup-only wizard on `127.0.0.1` (no auth/tabs); config complete → authenticated app;
  - [ ] keep `admin_view()` return contract; keep `app.build()` importable without credentials for `smoke.py`.
- [ ] Login/auth in normal `__main__`:
  - [ ] read `chatbot/config.json`; if incomplete route to setup-only wizard (do not launch authenticated app);
  - [ ] `launch(auth=[...], server_name="127.0.0.1", share=False, show_error=False)`;
  - [ ] `demo.load` with `request.username`: student sees chat only; admin sees chat preview + staff tabs;
  - [ ] server-side role guard on every admin callback (including System Check actions; fail closed if request/username missing); tests for allowed/denied.
- [ ] Chat screen (explicit `gr.Blocks`):
  - [ ] transcript (`gr.Chatbot`, default sanitize), input, Send, Clear chat;
  - [ ] model dropdown (4 configured models, default from config, `set_model` on change, keep history on switch);
  - [ ] per-page `gr.State` UUID; Clear rotates UUID + calls `clear_session(old_id)` + clears retry/status;
  - [ ] Show progress checkbox + separate status line; stages emitted while pipeline runs; final answer appended only after validation;
  - [ ] Retry button for service errors: resends failed question fresh with current model, no duplicate bubble; pending state cleared on success/clear;
  - [ ] footer `Model: <label> · status: <status>`; numbered source list format;
  - [ ] empty input, missing model (`ollama pull ...`), unreachable Ollama, malformed retrieval, runtime errors all handled without tracebacks.
- [ ] `chatbot/experiment_view.py`:
  - [ ] presets Model/Prompt/Memory + Single run;
  - [ ] calls harness; progress indicator; results table; CSV download; cancel/once behavior; avoids holding locks;
  - [ ] clearly marks sample/placeholder state if Member 2 not present.
- [ ] Integrate Member 2 `retrieval.retrieve` when available; keep explicit sample mode otherwise.
- [ ] Runtime test Gradio 5.50 first-run wizard/setup-only branch, auth/tab visibility/clear/retry after build, and System Check role gating; keep `smoke.py` passing.

**Exit (Day 5):** live `retrieve` path works end-to-end through app if Member 2 delivered; otherwise clearly labeled sample mode; first-run wizard and System Check work for mocked/real profiles; login separation works; Day 7 demo states testable.

### Phase 3 — Evaluation fixtures, questions, and harness (Day 5–8)

- [ ] Create isolated fixture library (~12 fictional policies) in `experiments/chatbot/policies.json`; include exam absence 3→5-day edit and exception cases plus unrelated/missing policy categories.
- [ ] Author 30 labeled questions in `experiments/chatbot/questions.json`:
  - [ ] answerable / partial / missing / clarify / conflict mix;
  - [ ] gold passage IDs, required fact strings, forbidden fact strings, expected status acceptance;
  - [ ] team review of labels; reserve a few untouched items if possible.
- [ ] Author 8 scripted conversations in `experiments/chatbot/conversations.json` covering follow-up (`How many days?`), 3→5 edit, deletion, two-session interleave, clear, conflict, service failure/retry, clarification.
- [ ] Harness (`chatbot/evaluate.py` or `experiments/chatbot/run_eval.py`):
  - [ ] seed temporary `Library`/index; bind adapter to it; never touch `data/live`;
  - [ ] run model/prompt/memory conditions with 3 seeds (42/43/44), temp 0.1, 6000 budget, deterministic settings;
  - [ ] warm-up run; no answer/retrieval caching; fixtures frozen for prompt comparison;
  - [ ] deterministic metrics: recall@k/MRR, required/forbidden facts, supported answer, citation coverage/precision, correct/false refusals, clarify acceptance, current-version accuracy, stale-answer, session leakage, conflict handling, retry/memory pollution, latency median/p95, tokens/durations, `/api/ps` memory;
  - [ ] write raw per-item CSV/JSONL + summary CSV/JSON + metadata JSON (model digest, Ollama version, commit, settings, prompt hash) into `results/chatbot/`.
- [ ] Judge subset pipeline:
  - [ ] select stratified ~20–30 hand-labeled items;
  - [ ] fixed `gemma4:12b-it-qat` judge, blinded/randomized, claim-first rubric JSON;
  - [ ] compare with team labels (agreement/κ, disagreements), record note on Gemma same-family bias; exclude judge latency from metrics.
- [ ] Stats helper: Wilson 95% intervals, paired bootstrap/McNemar for condition differences, resample by conversation for multi-turn probes.
- [ ] Unit tests for harness metric computation with canned outputs.

**Exit (Day 9):** fixtures/questions/conversations reviewed; harness runs a smoke subset; metric/schema tests pass.

### Phase 4 — Run staged experiments and write evidence (Day 8–9)

- [ ] Run **Model comparison**: 3 main models × `guardrails` × `window+rewrite` × 30 questions + 8 conversations × 3 seeds.
- [ ] Optional Qwen 2B CPU/accuracy check on a subset (low-RAM fallback; not part of main 3-model matrix).
- [ ] Run **Prompt comparison**: default model × `short`/`guardrails`/`few_shot` × 30 questions + conversations × 3 seeds (freeze passages for pure prompt check; document any retrieval differences).
- [ ] Run **Memory comparison**: default model × `none`/`window-only`/`window+rewrite` × conversations + relevant questions.
- [ ] Spot-check winning prompt/memory settings on other main models (subset) if time.
- [ ] Judge subset runs; validate judge agreement against hand labels.
- [ ] Save example replies with sources: supported answer, partial, clarify, missing, conflict, service retry, injection-rejected, edit/delete follow-up (v1→v2→missing).
- [ ] Summarize trade-offs: quality vs latency vs memory across models; identify weakest remaining failure; record one limitation.
- [ ] Save summary tables/markdown/report in `results/chatbot/`; keep raw outputs for reproducibility.

**Exit (Day 9/10):** measured comparisons, confidence intervals, failure examples and decision documented.

### Phase 5 — Documentation, demo and handoff (Day 9–10)

- [ ] Update `README.md`:
  - [ ] Windows PowerShell and Linux bash setup commands (uv venv/Python 3.12, requirements/CPU torch note), Ollama install/start for both OSes;
  - [ ] four `ollama pull` commands and model hardware guidance (9B default on ~12 GB GPU; 4B for weaker/CPU; 2B low-RAM/no-GPU; Gemma trade-off);
  - [ ] first-run wizard flow (auto-launches when config missing; restart after finishing), System Check panel, credential setup/role logins, launch command (`127.0.0.1`, no share);
  - [ ] `answer`/`clear_session`/`retrieve` handoff note and sample mode warning;
  - [ ] test commands (`test_library.py`, `tests/test_chatbot.py`, `smoke.py`), experiment/eval commands/results location;
  - [ ] limitations: model benchmark not published, NVIDIA-only VRAM auto-detection/manual override, Gemma judge bias, policy scope/effective-date gap, local basic auth only.
- [ ] Final verification:
  - [ ] `tests/test_chatbot.py`, `test_library.py`, `smoke.py` pass;
  - [ ] first-run wizard tested from missing config (detect/specs/recommendation/credentials/Re-check/download/finish/restart), and System Check tested for admin download/default-change and student rejection;
  - [ ] onboarding/detection unit tests cover mocked Windows and Linux profiles and 12,227 MiB card threshold;
  - [ ] login as student: only Ask a policy; login as admin: all tabs; direct student call to admin callback denied;
  - [ ] live demo flow: save 3-day rule → ask → cite v1 → edit to 5 days → follow-up cites v2 → delete → ask returns missing even with old chat visible;
  - [ ] two sessions, clear chat, model switch, progress toggle, retry, missing/conflict/injection cases checked;
  - [ ] no `chatbot/config.json` or model caches tracked by Git;
  - [ ] handbook submission checklist for Member 3: working app, setup steps, chat examples, memory findings, one decision (tried/went wrong/fix/numbers/limitation).

**Exit (Day 10):** demo ready and submission artifacts in place.

---

## 3. Milestone Mapping

| Handbook milestone | Plan phase/output |
|---|---|
| Day 1 pick roles/example/data | Spec/plan agreed; sample EX-01 passage and 3 rule fields fixed |
| Day 3 prototypes | Phase 1 unit-tested service with sample evidence + missing reply |
| Day 5 first live connection | Phase 2 onboarding wizard/System Check + login/chat; live Member 2 retrieval if delivered (else labeled sample) |
| Day 7 edits, deletion, follow-ups, guardrails, both screens | Phase 2 complete + Phase 3 conversation fixtures |
| Day 9 compare/document | Phase 3 harness + Phase 4 results/tradeoff/judge/evidence |
| Day 10 demo/submit | Phase 5 README/demo/checks/submission artifacts |

---

## 4. Commands and Setup Checklist

Linux bash:
```bash
# Python env (already created in .venv with Python 3.12 and requirements)
source .venv/bin/activate
python test_library.py
python smoke.py

# Ollama (install separately, then)
ollama pull qwen3.5:9b-q4_K_M
ollama pull gemma4:12b-it-qat
ollama pull qwen3.5:4b
ollama pull qwen3.5:2b
# Service defaults to http://127.0.0.1:11434

python app.py
# First run with no chatbot/config.json opens setup-only Gradio wizard;
# finish it, then restart python app.py for the authenticated app.
```

Windows PowerShell:
```powershell
# uv venv --python 3.12
# uv pip install -r requirements.txt   (or install CPU torch first)
# ollama pull qwen3.5:9b-q4_K_M
# ollama pull gemma4:12b-it-qat
# ollama pull qwen3.5:4b
# ollama pull qwen3.5:2b
.\.venv\Scripts\python.exe app.py
# Same first-run wizard flow; restart after saving config
```

Evaluation commands to be added with harness (example):
```bash
python -m chatbot.evaluate --preset model --repeats 3
python -m chatbot.evaluate --preset prompt --repeats 3
python -m chatbot.evaluate --preset memory --repeats 3
```

---

## 5. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Ollama models don't fit/slow on the 12 GB laptop or weaker machines | Test 2B/4B/9B/Gemma 12B with 8K context; wizard recommends conservatively by VRAM/RAM; document hardware tiers; all four selectable |
| Hardware detection misses AMD/Intel GPUs or a teammate's OS quirks | NVIDIA-only reliable detection; fall back to RAM/CPU profile and allow manual model override; mock Windows/Linux tests; document limitation |
| Wizard breaks or writes partial config / blocks setup on slow downloads | Keep setup-only loopback app; validate credentials/model; allow Finish with warning if model missing; atomic config write; restart instructions; manual example config preserved |
| Small models fail strict JSON/exact quotes | One repair retry; few-shot experiment; fail closed to insufficient; report format failures |
| Stale answers after policy edit/delete | Always fresh retrieval; never store/send old assistant answers; conversation tests for edit/delete |
| Indirect prompt injection via policy text | Read-only architecture; untrusted JSON labeling; sanitize; drop suspect passage/retry; no chat tools |
| Auth misconfiguration/exposure | Loopback binding + `share=False`; setup-only wizard has no chat/staff tabs; authenticated app only launches with complete config; server-side role checks; docs warning |
| Gradio 5.50 API drift | Verify against installed 5.50 signatures and runtime smoke tests; no Gradio 6-only params |
| Gemma judge bias/reliability | Hand-labeled subset validation, blind/randomize, report bias caveat, fallback to deterministic/team audit |
| Evaluation set too small/slow | 30 questions + 8 conversations, staged matrix not full factorial; 3 runs averaged; Wilson intervals |
| Live data clobbered by eval | Isolated temp fixture library; never touch `data/live` |
| Cloud API free tiers (if optional provider added later) are low/unstable and send content to third parties | Keep local default; opt-in synthetic data only; keys in env/untracked config; document provider limits/privacy; small cloud subset; rate-limit/error handling |
| Time overrun | P0/P1/P2 first; onboarding thresholds/wizard and evaluation/judge can be trimmed to required paths if needed |

---

## 6. Definition of Done

- [ ] All agreed spec behaviors implemented and tested (unit + runtime smoke + manual demo).
- [ ] Four selectable models documented; main three benchmarked with saved reproducible results; Qwen 2B fallback checked if time.
- [ ] First-run setup-only Gradio wizard + staff System Check panel work with mocked Windows/Linux profiles and real runtime smoke.
- [ ] Auth roles and staff callback protections verified.
- [ ] Evaluation fixtures/scripts/results committed under `experiments/chatbot/` and `results/chatbot/`; no secrets/live data/model caches committed.
- [ ] README/setup/demo/limitations complete; handbook Member 3 submission evidence ready.

---

## 7. Optional Cloud Provider Extension (Deferred — after local core works)

**Decision (2026-12-24):** Local Ollama stays the default, offline fallback and primary benchmark. Free/cloud frontier API providers are an **optional opt-in provider mode**, added only after the local core works, so teammates on weak/no-GPU laptops can bring their own key instead of downloading big models.

### Planned scope (later phase, not Phase 0)

- **Providers:** Initially Gemini and/or Groq (OpenAI-compatible HTTP); possibly OpenRouter `:free` models. Use standard-library HTTP; no new required dependency for core.
- **Config:** Add a `providers` map to `chatbot/config.example.json` with `type`, `base_url`, `model` and `api_key_env` — **never store actual API keys in Git**. Keys come from env vars (e.g. `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`) or untracked `chatbot/config.json`; mask in UI/logs.
- **Onboarding/System Check:** Wizard/System Check can show an optional "Cloud API key" provider only when a key is supplied/present. Display an explicit privacy notice: free tiers may log/train on content; use fictional/synthetic data only, not real student/confidential policies.
- **Provider abstraction:** Normalize generation input/output across Ollama and cloud, mapping structured JSON schema, temperature/top_p/seed/max output tokens where supported, usage/timing metadata, and provider errors (`401/403`, `402` quota/billing, `429` rate limit, 5xx/timeout). Rate limits should surface a friendly retry message; do not silently retry a huge number of times.
- **Chat behavior:** Same Python evidence gate, exact-quote validation, statuses, memory, citation rendering and read-only architecture. Model dropdown groups **Local** and **Cloud** entries; cloud use requires explicit selection/config.
- **Evaluation:** Do not change the local 3-model benchmark matrix. Add a small cloud comparison subset (e.g. 10–15 questions, 1 seed or 3 seeds only if quota allows) because free daily limits are low and volatile (as of Dec 2026: Gemini per-project daily caps on frontier models; Groq ~100 RPD per chat model; OpenRouter 50 RPD under $10 credits). Record provider, model version/date, limits, and never mix cloud/local latency or memory measurements.
- **Free-tier checks (Dec 2026):** Google unpaid tier content is used to improve products and may be human-reviewed; Groq free tier temporarily retains up to 30 days for reliability/abuse unless ZDR settings; OpenRouter free models may route to training providers unless configured; Mistral free mode has no API access. Re-check terms/limits when implementing.
- **Candidate files:** new `chatbot/providers.py` (or extend `chatbot/ollama.py` into a provider layer), `chatbot/config.example.json`, `chatbot/onboarding.py`, `chatbot/service.py`, tests for mocked provider errors/rate limits and secret redaction, README privacy/setup notes.
- **Driver:** Implement only after Phase 2 local chat/wizard works; do not block Phase 0/1 local delivery on cloud keys or model pulls.
