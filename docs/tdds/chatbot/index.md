# Mazen Belal Student Chatbot

**Owner:** Mazen Belal
**Status:** active
**Branch:** `feature/chatbot`

## Design sources

- `docs/chatbot-docs/chatbot-spec.md` — agreed Mazen Belal design (API, statuses, prompts, memory, auth/onboarding, evaluation)
- `docs/chatbot-docs/chatbot-plan.md` — phased delivery and commit plans
- `docs/chatbot-docs/Policy_Assistant_Team_Handbook.pdf` — pp. 14–17 handoff and Member 3 requirements
- `docs/reports/Local policy chatbot grounding research.md` — external source research
- `README.md` — current repo handoff (`knowledge.api.candidates`, placeholder retrieval/chatbot modules)

This repo has no `docs/adls/` or `docs/workflows/documentation/tdd.md`; decisions are recorded in the spec/plan and in each part's **Decision sources**. Any change to a shared contract (public API, retrieval result shape, login/roles) must update both the spec and the affected part before code.

## Parts

| Part | File | Status |
|---|---|---|
| Phase 1 — Core chatbot service | `phase-1-core-service.md` | implemented |
| Phase 2 — Gradio onboarding, chat, auth and app integration | `phase-2-onboarding-chat-auth.md` | draft |
| Phase 3 — Evaluation fixtures and harness | not drafted yet | planned |
| Phase 4 — Staged model/prompt/memory experiments | not drafted yet | planned |
| Phase 5 — Documentation, demo and handoff | not drafted yet | planned |

Optional deferred extension: cloud provider mode (`docs/chatbot-docs/chatbot-plan.md` §7); not part of Phase 1.
