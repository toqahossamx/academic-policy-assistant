# Policy Desk · Toqa Hossam

Member 1's local staff workspace for the academic policy assistant. Run from this directory in PowerShell. The existing environment already has the dependencies. For a fresh checkout use Python 3.12 and uv.

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open the printed localhost URL. Anyone with local access can edit policies. Keep the staff app separate from student access. First use downloads the chosen Sentence Transformers model. For this machine with cached weights you can set $env:HF_HUB_OFFLINE='1' before startup.

## Demo

1. Enter Exam absence under Exams with “Report a missed exam within 3 days.” Save. Use Test search to ask “When should I report a missed exam?”
2. Load the record from the dropdown, change 3 to 5 and save. Check version 2 and the search result. Select again and confirm deletion. Search should return nothing in an otherwise empty library. Revisions retain original text after deletion.
3. In Experiments preview a long policy. Run Chunking with MiniLM and Chroma, then Models and Stores with Structure. Download each CSV. The lab uses synthetic examples only. Saved passages are under data/experiments/<run>/answers.json. Each run consumes disk space.
4. Run test_library.py for real Chroma updates, failed writes and deletion, smoke.py for direct access, and evaluate.py after a default five-method benchmark for the extra paraphrase check. Use the same Python executable as above.

## Team handoff

- Toqa owns knowledge/. Import candidates(query, limit) from knowledge.api. It returns ranked dictionaries with policy_id, version (integer), passage_id, title, category and text. Empty results mean no candidate cleared the provisional cosine threshold 0.30. Exceptions signal a service failure. Member 2 should validate relevance and handle conflicts.
- Member 2 edits retrieval/experiment_view.py and implements retrieve(query, budget). Member 3 edits chatbot/experiment_view.py, implements answer(question, session_id) and clear_session(session_id), and connects the full pipeline in app.py. The tabs are placeholders until then.
- app.admin_view() returns a load callback, input and outputs for Blocks.load as shown in build(). Keep all staff routes behind authentication when integrating student chat. This app uses one local process without login. Do not expose it publicly.
- Use feature/knowledge-base, feature/retrieval and feature/chatbot for subsequent work. Keep generated databases, credentials and model caches out of Git.

## Evidence and limits

See results/ for the CPU runs. Each benchmark uses 50 fictional policies and 100 templated questions, one ordinary deadline and one hospitalization exception per policy. A hit requires the expected title and clause substring. Hit counts out of 100 equal percentages. Timing excludes model loading. Query times include encoding. Disk size is a snapshot and process memory includes other loaded components. These are single runs on a shared machine.

Structure and semantic both scored 100 first-place hits. Structure built in 2.52 s versus 3.97 s. Whole policies missed 11 top-three answers. MiniLM was faster than MPNet and BGE on average. Chroma built faster while Qdrant used less disk and had lower mean search time. BGE ran separately after download completion.

Five additional paraphrases revealed weak generalization. Semantic found 4/5 in the top three and Structure 2/5. “Drop a class” retrieved adding a course first. Grade appeals and reviews can be ambiguous. Review results/paraphrases.json before choosing a winner. Expand human-written questions, missing-rule cases and clause-boundary examples before deployment. These scores measure retrieval, not generated answer quality.

Live defaults remain Structure, MiniLM and Chroma. The lab never switches production. SQLite stores originals, versions and active passage mappings. Staged vectors become searchable only after SQLite commits. A crash can leave unreferenced vectors. Back up the entire data/live directory with the server stopped. The local search checks all active rows and is intended for a small collection. No automated migration, external identity management or production load testing is included.
