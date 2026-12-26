# Policy Desk

A local assistant that answers students' questions about university policies. Every answer comes from a current policy and shows the exact text behind it. Staff add, edit and delete policies in the same app.

| Part | Owner | Folder |
|---|---|---|
| Policies, versions and search index | Toqa Hossam (Member 1) | `knowledge/` |
| Choosing the evidence for each question | Member 2 | `retrieval/` |
| Student chat, login and the shared app | Mazen Belal (Member 3) | `chatbot/`, `app.py` |

## Set up

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download).

1. Install the Python packages:

   ```bash
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

2. Download a model. Choose by graphics memory:

   | Your computer | Model | Command |
   |---|---|---|
   | About 12 GB or more | Qwen3.5 9B | `ollama pull qwen3.5:9b-q4_K_M` |
   | About 8 GB, or no graphics card but 16 GB of RAM | Qwen3.5 4B | `ollama pull qwen3.5:4b` |
   | Less than that | Qwen3.5 2B, which makes more mistakes | `ollama pull qwen3.5:2b` |

3. Make your settings file by copying the example:

   Linux:

   ```bash
   cp chatbot/config.example.json chatbot/config.json
   ```

   Windows:

   ```powershell
   copy chatbot\config.example.json chatbot\config.json
   ```

4. Open **`chatbot/config.json`** and change these lines. The passwords are at the top:

   ```json
   "auth": {
     "student": { "username": "student", "password": "REPLACE_ME_STUDENT_PASSWORD" },
     "admin":   { "username": "admin",   "password": "REPLACE_ME_ADMIN_PASSWORD" }
   }
   ```

   If you did not download Qwen3.5 9B, also change this line, just below the list of models:

   ```json
   "default_model": "qwen3.5:9b-q4_K_M"
   ```

   Git ignores this file, so your passwords stay on your computer.

5. Start the app, open the link it prints and sign in:

   Linux:

   ```bash
   .venv/bin/python app.py
   ```

   Windows:

   ```powershell
   .venv\Scripts\python app.py
   ```

   If something in the settings file is wrong, the app stops and tells you what to fix. The first search downloads a small search model.

The library starts empty, so sign in as admin and add a policy before asking anything.

## Use it

- **Student account:** the chat only.
- **Admin account:** the chat, plus Policies, Test search and Experiments.

Keep the app on your own computer. The login is simple, and it is not built to be put online.

While changing code, this restarts the app whenever you save. On Windows, write `.venv\Scripts\` instead of `.venv/bin/`, here and below.

```bash
.venv/bin/watchfiles --filter python ".venv/bin/python app.py" app.py chatbot knowledge retrieval
```

### Chat demo

1. As admin, save Exam absence: "Report a medical absence within 3 days of the exam."
2. Ask "i was sick and missed my exam". The answer says 3 days and shows version 1.
3. Change 3 to 5 and save. Ask "how long do i have again?". The answer says 5 days and shows version 2.
4. Delete the policy and ask again. The chatbot says it has no policy on that.

### Staff and search demo

1. Enter Exam absence under Exams with “Report a missed exam within 3 days.” Save. Use Test search to ask “When should I report a missed exam?”
2. Load the record from the dropdown, change 3 to 5 and save. Check version 2 and the search result. Select again and confirm deletion. Search should return nothing in an otherwise empty library. Revisions retain original text after deletion.
3. In Experiments preview a long policy. Run Chunking with MiniLM and Chroma, then Models and Stores with Structure. Download each CSV. The lab uses synthetic examples only. Saved passages are under data/experiments/<run>/answers.json. Each run consumes disk space.
4. Run test_library.py for real Chroma updates, failed writes and deletion, smoke.py for direct access, and evaluate.py after a default five-method benchmark for the extra paraphrase check. Use the same Python as above.

## How the parts connect

- `knowledge.api.candidates(query, limit)` returns a ranked list of passages with `policy_id`, `version` (integer), `passage_id`, `title`, `category` and `text`. An empty list means nothing passed the provisional 0.30 cutoff. An exception means the search failed.
- `retrieval.retrieve(query, budget)` is still to be written by Member 2. It returns `{"status": "found" | "missing" | "conflict", "passages": [...]}`, and must be importable with `from retrieval import retrieve`. `budget` is the most characters of policy text to return. Then change `"mode"` in `chatbot/config.json` from `"sample"`, the temporary search, to `"live"`.
- `chatbot.service.answer(question, session_id)` returns `{"answer", "citations"}`, and `clear_session(session_id)` forgets that chat.
- `app.admin_view()` returns the load callback, input and outputs used in `build()`. Every staff callback checks for the admin account.

Work on `feature/knowledge-base`, `feature/retrieval` and `feature/chatbot`. Keep databases, passwords and model files out of Git.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .    # chatbot and app, no model needed
.venv/bin/python test_library.py                       # policy storage and search
.venv/bin/python smoke.py                              # the app opens
```

To measure answer quality with real models (`models`, `prompts` or `memory`):

```bash
.venv/bin/python -m experiments.chatbot.run_eval --preset models
```

Results go to `experiments/chatbot/results/` and appear under Experiments > Generation. Stop the app first, because it shares the graphics card.

## Chatbot limits

- It can still refuse a question it should answer, or miss a rule. Students should confirm important decisions with the policy office.
- It was tested on 20 made-up questions and 5 short conversations. See `docs/chatbot-docs/decisions.md` for the results and the reasons behind the design.
- The temporary search does not check for conflicts between policies. The model may notice one, but this is not guaranteed.

## Search evidence and limits

See results/ for the CPU runs. Each benchmark uses 50 fictional policies and 100 templated questions, one ordinary deadline and one hospitalization exception per policy. A hit requires the expected title and clause substring. Hit counts out of 100 equal percentages. Timing excludes model loading. Query times include encoding. Disk size is a snapshot and process memory includes other loaded components. These are single runs on a shared machine.

Structure and semantic both scored 100 first-place hits. Structure built in 2.52 s versus 3.97 s. Whole policies missed 11 top-three answers. MiniLM was faster than MPNet and BGE on average. Chroma built faster while Qdrant used less disk and had lower mean search time. BGE ran separately after download completion.

Five additional paraphrases revealed weak generalization. Semantic found 4/5 in the top three and Structure 2/5. “Drop a class” retrieved adding a course first. Grade appeals and reviews can be ambiguous. Review results/paraphrases.json before choosing a winner. Expand human-written questions, missing-rule cases and clause-boundary examples before deployment. These scores measure retrieval, not generated answer quality.

Live defaults remain Structure, MiniLM and Chroma. The lab never switches production. SQLite stores originals, versions and active passage mappings. Staged vectors become searchable only after SQLite commits. A crash can leave unreferenced vectors. Back up the entire data/live directory with the server stopped. The local search checks all active rows and is intended for a small collection. No automated migration, external identity management or production load testing is included.

## AI assistance

Parts of `chatbot/`, its tests and its documentation were written with help from Claude Code.
