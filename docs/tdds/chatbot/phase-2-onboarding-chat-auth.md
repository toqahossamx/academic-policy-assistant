# Mazen Belal Student Chatbot — Phase 2 Onboarding, Chat and Auth

**Status:** implemented
**Owner:** Mazen Belal
**Index:** `docs/tdds/chatbot/index.md`
**References:** Handbook pp. 14–17; `docs/chatbot-docs/chatbot-spec.md` §§5, 7–11, 11A; `README.md` handoff
**Decision sources:** Phase 2 commit plan (agreed); Phase 1 TDD part (`phase-1-core-service.md`)

> This is the design as first planned. Where it differs from `docs/chatbot-docs/chatbot-spec.md`, the spec is current. The setup wizard and System Check described here were later removed; see `decisions.md`.

## 1. Problem and scope

Make the Phase 1 core usable in the local app: first-run cross-platform setup wizard (Windows/Linux), staff System Check panel, explicit Gradio chat screen with progress/retry/sources, single login gate with student/admin roles, and `app.py` wiring for all existing and new tabs.

**Out of scope:** Member 2's real `retrieve()` implementation; full Generation experiment UI/harness (Phase 3); README/demo/submission docs (Phase 5); optional cloud provider mode; policy edits from chat.

## 2. Terms and contracts

- **Setup wizard:** unauthenticated Gradio app on `127.0.0.1` shown only when `chatbot/config.json` is missing/incomplete. It never shows chat/staff tabs and never launches without loopback.
- **Complete config:** structurally valid `config.json` (`validate_config`) plus valid non-placeholder credentials (`validate_credentials`).
- **Roles:** `student` (chat only) and `admin` (chat preview + all staff tabs) from config auth usernames.
- **Chat view:** explicit Gradio Blocks components; public service contract stays `answer`/`clear_session`/`set_model`; detailed `respond()` result is used by the UI.
- **Detail additions (Phase 2):**
  - `passage_labels`: ordered map `{"P1": passage_id, ...}` for the final prepared passages used in the answer generation/conflict rendering; `{}` when no passages.
  - `respond(..., progress=None)`: optional callback receiving stage strings; exceptions from callback are ignored so UI progress never breaks an answer.
- **Chat reply renderer:** `render_reply(detail, model_labels)` returns Markdown: answer text (with `[P#]` markers), source lines using `[P#] <title> — <policy_id> · v<version> · passage <passage_id>` for cited sources, then footer `Model: <label or —> · status: <status>`.
- **System Check:** staff-only panel with live hardware/Ollama/model info, Re-check, Download selected model, Set as default.

## 3. Rules and error codes

| Code | Source | When |
|---|---|---|
| `config_invalid` | `ConfigError` / wizard | Invalid/missing config, invalid credentials/placeholders, bad model tag |
| `ollama_unavailable` | `OllamaUnavailable` | Ollama binary missing, pull process fails, server unreachable |
| `model_not_installed` | `ModelNotInstalled` | Selected model missing in chat/pull/status |
| `unknown_model` | `UnknownModelError` | Model tag not in configured registry |
| `admin_required` | `PermissionError`/`gr.Error` | Staff/System Check callback called without admin username |
| `input_*` | existing `InputError` | Existing chat service validation |

### 3.1 Validation order

**First-run launch (`app.py __main__`):**
1. Try `load_config()` + `validate_credentials(config)`.
2. Missing/incomplete/invalid → launch `onboarding.build_setup_app()` on `127.0.0.1`, `share=False`, no auth.
3. Valid → build authenticated app and launch with `auth=[(student_user, student_pass), (admin_user, admin_pass)]`, `server_name="127.0.0.1"`, `share=False`, `show_error=False`.

**Wizard Finish:**
1. Validate selected tag is in configured models (`unknown_model` if not).
2. Write config from example defaults with chosen credentials/default model.
3. Run `validate_credentials`; reject empty/placeholder/duplicate usernames (`config_invalid`); do not write invalid config.
4. Atomic write to `chatbot/config.json` (temp file same dir + `os.replace`, no plaintext temp left behind). Allow finish with warning if Ollama/model not installed.
5. Show restart instruction screen; no auto-restart.

**Wizard download:**
1. Validate model tag; require confirmed selection.
2. Check free disk ≥ model `size_gb` + 2 GiB before starting; show shortfall and do not run pull.
3. Require Ollama server reachable/binary found; otherwise show OS-specific help and stop.
4. Run `ollama pull <tag>` via `subprocess.Popen` list args, no shell, text mode with UTF-8/replace errors; stream output lines to the page; prevent concurrent downloads (single event concurrency/lock); nonzero exit shows error text.
5. Re-check status after completion; errors shown as friendly text, no traceback.

**Chat submit / retry:**
1. Empty/whitespace input → no user bubble / clear input warning (client-side validation).
2. Append user message, call service `respond(..., progress=...)` behind per-session lock in service; if Show Progress on, stage updates stream to separate status line above input; off → only final answer.
3. Success (any of five statuses) → render reply with sources/footer, append assistant message, clear status/pending/Retry; model footer shows label or `—` for no-LLM outcomes.
4. Service exception (`ServiceUnavailable` subclass or unexpected error) → append friendly assistant message, keep failed question in pending state, enable Retry; do not add failed turn to memory; no traceback/raw exception path; log real error server-side.
5. Retry reruns pending question with current model without adding another user bubble; on success appends assistant reply and clears pending; on failure keeps Retry; Clear clears pending and rotates session UUID.

**Role checks:**
- Every staff callback (`Policies`, `Test search`, `Experiments` indexing, System Check actions) accepts `gr.Request`, requires `request.username == admin username`; missing/None/student raises `gr.Error("Admin access required.")` (pure helper `is_admin_request` for tests).
- Visibility load callback: admin sees all tabs + chat preview; student sees chat tab only; unknown/None sees no tabs (fail closed); tabs start hidden until role load resolves.
- Direct API calls cannot mutate policies/experiments without admin username.

## 4. State and data

- **Hardware profile:** `detect_hardware()` returns OS/system/release/machine, CPU count, RAM total/available (GiB), free disk (GiB), NVIDIA GPU list with total/free VRAM (GiB; `nvidia-smi` MiB ÷ 1024), detection status. Non-NVIDIA GPUs → unknown/CPU profile; manual model choice always available.
- **Ollama status:** binary path/found (`which` + Windows default paths), server reachable via `/api/tags`, installed model tags; distinguish “not installed” vs “service not running”.
- **Recommendation rules (conservative):**
  - VRAM ≥ 11.5 GiB → `qwen3.5:9b-q4_K_M` recommended; Gemma never default (optional alt only); VRAM ≥ 7.5 and < 11.5 GiB → `qwen3.5:4b`; VRAM < 7.5 GiB → `qwen3.5:2b`.
  - No/unknown GPU: RAM ≥ 16 GiB → `qwen3.5:4b`; RAM ≥ 8 GiB and < 16 GiB → `qwen3.5:2b`; RAM < 8 GiB → `qwen3.5:2b` with tight-memory warning.
  - Disk `free_gib >= size_gb + 2` required for download; recommendation still shown with warning if insufficient.
- **Wizard state:** no config written until Finish; wizard reads example config for model/defaults; usernames prefilled `student`/`admin`; passwords masked/required. Download output/status is transient UI state only.
- **System Check:** reads live profile/config/status; Set as default validates model is known + installed, writes `default_model` into existing `chatbot/config.json` atomically; never edits credentials.
- **Chat UI state:** per-page `gr.State` UUID; model dropdown selection stored per session via `set_model`; Show Progress checkbox (default off); status line transient; pending failed question transient; Clear rotates UUID and calls `clear_session(old_id)`; no server transcript persistence beyond SessionStore; no old assistant answers in prompts.

## 5. Options considered

| Decision | Chosen | Rejected / cost | Sources |
|---|---|---|---|
| First-run entry | Setup-only Gradio app then restart | CLI wizard (chosen alternate earlier); custom in-app login transition (more auth surface); auto-restart (fragile) | Spec §11A; grill |
| Hardware detection | NVIDIA VRAM via `nvidia-smi`; other GPUs unknown + manual override | AMD/Intel probing (fragile); always manual VRAM (extra UI) | Spec §11A; grill |
| Recommendation thresholds | MiB-adjusted conservative bands above | Strict 12 GiB literal (misses 12,227 MiB card); looser thresholds (less headroom) | Grill; Phase 0 probe |
| Ollama install/download | Show OS help + Re-check; explicit Download button streaming `ollama pull` | Auto-install system scripts (elevation/risk); auto-download on selection (no consent) | Spec §11A; grill |
| Chat UI | Explicit Blocks components | `gr.ChatInterface` (less control over state/clear/retry/dropdown) | Spec §11; grill |
| Progress updates | Optional service progress callback + worker/queue streaming to status line | Fake pre/post messages only; raw token streaming (unsafe before validation) | Spec §11; review fix |
| Citations UI | Add passage labels (`P# → passage_id`) and render source list using labels | Assuming citations order equals labels (breaks when P2 cited before P1) | Phase 1 review; spec §7 |
| Role separation | One Gradio login gate + role visibility + server-side callback guards | Hidden tabs only (not security); two apps (extra routing) | Spec §8; grill |
| Generation tab | Keep Phase 3 placeholder in Experiments; implement harness UI later | Build UI before harness exists (fake behavior) | Plan Phase 2/3 adjustment |

## 6. Behaviour scenarios / acceptance

1. Missing/incomplete config (or placeholder passwords) on `python app.py` launches setup-only wizard on `127.0.0.1`; valid config launches authenticated app; no staff/chat tabs visible in wizard.
2. Detection tests with mocked Windows/Linux/nvidia-smi outputs: 12,227 MiB card recommends 9B; 8 GiB card recommends 4B; no GPU with 32 GiB RAM recommends 4B; no GPU with 8 GiB RAM recommends 2B with warning; no NVIDIA command returns unknown profile without crash.
3. Recommendation/disk tests: Gemma never default; disk below size + 2 GiB marks download not allowed; bad/unknown tags raise `unknown_model`.
4. Wizard credentials tests: blank/placeholder/duplicate usernames rejected (`config_invalid`); valid input writes atomic `config.json` with chosen default model; finish allowed with warning when Ollama/model missing; no config written on validation failure.
5. Pull tests: mocked `Popen` receives `[ollama_path, "pull", tag]` (no shell), streams lines, nonzero exit/error shows message; missing binary/server shows OS help and no pull.
6. System Check view/action tests: shows OS/CPU/RAM/disk/GPU/Ollama/installed/default/recommendation; Re-check refreshes; Download uses same guarded stream; Set as default rejects unknown/uninstalled tag and writes installed tag; student/missing request denied (`admin_required`).
7. Service additions: detailed results contain `passage_labels` matching prompt order (after injection drop/retry); progress callback receives ordered stages for found flow and no “Drafting” for deterministic short-circuits; callback exception does not break answer; existing 54 tests remain green.
8. Chat rendering: answer/partial with markers `[P2]/[P1]` out of order still maps source lines to correct labels via `passage_labels`; verify payload includes `[P#]`, title, policy_id, version, passage_id and footer model/status; clarify/insufficient/conflict/missing render correctly; no HTML/links.
9. Chat callbacks with fake service: normal answer appends user+assistant, clears input/status; Show Progress streams status updates then clears; service error appends retry message and enables Retry without storing failed turn; Retry sends same pending question without duplicate user bubble; Clear clears session, hides Retry, rotates UUID; model dropdown change calls `set_model` and keeps history.
10. App integration: `app.build()` returns Blocks without config (example fallback for smoke), `smoke.py` passes; plans top-level tabs `Ask a policy | Policies | Test search | Experiments` plus sub-tabs `Indexing | Retrieval | Generation | System check`; role load shows student only chat and admin all tabs; admin callbacks deny student/None; existing `admin_view`/search/indexing behavior unchanged for admin; `test_library.py` passes.

## 7. Open questions and deferred decisions

- **Open questions for review:** none blocking; all design points settled in spec/grill/Phase 2 commit plan.
- **Assumptions to verify in implementation/smoke:** Gradio 5.50 auto-injects `gr.Request` into callbacks and supports per-page UUID `gr.State` initializer/visible tab updates; `gr.Chatbot(type="messages")` history shape; `smoke.py` launching `app.build()` without auth still works (example config fallback, fail-closed callbacks).
- **Deferred:** full Generation experiment view and harness (Phase 3); Member 2 live retrieval integration behavior (only service error until delivered); README/setup/demo docs (Phase 5); optional cloud provider mode; automatic model installation (never in scope).
