# Policy Desk

A local assistant that answers students' questions about university policies. Every answer comes from a current policy and shows the exact text behind it. Staff add, edit and delete policies in the same app.

| Part | Owner | Folder |
|---|---|---|
| Policies, versions and search index | Toqa Hossam (Member 1) | `knowledge/` |
| Choosing the evidence for each question | Ledia (Member 2) | `retrieval/` |
| Student chat, login and the shared app | Mazen Belal (Member 3) | `chatbot/`, `app.py` |

## Check your computer first

You will download one AI model. **One that is too big can make your computer very slow or freeze it**, so check what yours has:

- **Windows:** open Task Manager > Performance. Look at Memory, and at GPU for "Dedicated GPU memory".
- **Linux:** run `free -h` for memory and `nvidia-smi` for the graphics card.

| Model name | Your computer needs | Download | In our tests |
|---|---|---|---|
| `qwen3.5:2b` | 8 GB of RAM, no graphics card | 2.7 GB | Makes the most mistakes |
| `qwen3.5:4b` | Graphics card with 8 GB, or 16 GB of RAM | 3.3 GB | Fast, but misses more questions |
| `qwen3.5:9b-q4_K_M` | Graphics card with 12 GB | 6.6 GB | Best results |
| `gemma4:12b-it-qat` | Graphics card with 12 GB | 7.2 GB | As accurate as 9B, but slower |

**Not sure? Choose `qwen3.5:2b`.** You can change it later. If your computer is too weak, or you do not want to download a model, [use a cloud model](#use-a-cloud-model) instead.

## Set up on Linux

1. Install [Ollama](https://ollama.com/download), which runs the AI model in the background. If the app cannot reach it, run `ollama serve` in another terminal.

2. Download this project and unzip it. Open a terminal in the folder that contains `app.py`.

3. Install uv, which installs Python and the packages the app needs:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Close the terminal and open it again in the same folder. Then run:

   ```bash
   uv venv --python 3.12
   uv pip install --torch-backend cpu -r requirements.txt
   ```

4. Download the model you chose. Replace `YOUR_MODEL` with its name:

   ```bash
   ollama pull YOUR_MODEL
   ```

5. Make your settings file:

   ```bash
   cp chatbot/config.example.json chatbot/config.json
   ```

   Open `chatbot/config.json` in any text editor, change these three lines and save it. Keep the quotation marks.

   - Line 5: replace `REPLACE_ME_STUDENT_PASSWORD` with a password for students
   - Line 9: replace `REPLACE_ME_ADMIN_PASSWORD` with a password for you
   - Line 35: replace `REPLACE_ME_MODEL` with the model you chose

6. Start the app:

   ```bash
   .venv/bin/python app.py
   ```

7. Open the link it shows, such as `http://127.0.0.1:7860`. **You should see a sign-in page.** Sign in as `admin` with your admin password.

Next time, you only need steps 6 and 7. Keep the terminal open while you use the app, and press Ctrl + C to stop it.

## Set up on Windows

1. Install [Ollama](https://ollama.com/download), which runs the AI model, and open it once.

2. Download this project and unzip it. Open the folder that contains `app.py`, click the address bar, type `powershell` and press Enter.

3. Install uv, which installs Python and the packages the app needs:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Close the terminal and open it again in the same folder. Then run:

   ```powershell
   uv venv --python 3.12
   uv pip install --torch-backend cpu -r requirements.txt
   ```

4. Download the model you chose. Replace `YOUR_MODEL` with its name:

   ```powershell
   ollama pull YOUR_MODEL
   ```

5. Make your settings file:

   ```powershell
   copy chatbot\config.example.json chatbot\config.json
   ```

   Open `chatbot/config.json` in any text editor, change these three lines and save it. Keep the quotation marks.

   - Line 5: replace `REPLACE_ME_STUDENT_PASSWORD` with a password for students
   - Line 9: replace `REPLACE_ME_ADMIN_PASSWORD` with a password for you
   - Line 35: replace `REPLACE_ME_MODEL` with the model you chose

6. Start the app:

   ```powershell
   .venv\Scripts\python app.py
   ```

7. Open the link it shows, such as `http://127.0.0.1:7860`. **You should see a sign-in page.** Sign in as `admin` with your admin password.

Next time, you only need steps 6 and 7. Keep the terminal open while you use the app, and press Ctrl + C to stop it.

## Use a cloud model

This uses DeepSeek V4.1 Flash through [OpenCode Go](https://opencode.ai/docs/go/), a paid subscription. You need no graphics card, Ollama or model download, so skip steps 1 and 4 of the setup.

1. Create an API key in the OpenCode Console. Under Settings > Privacy, set Regions to **Global**, which DeepSeek needs.
2. If you have no Ollama model, set `default_model` (line 35 of `chatbot/config.json`) to `"deepseek-v4.1-flash"`.
3. Start the app and sign in as `admin`. Open **Settings**, paste your key and click **Save key**.
4. In the chat, choose **DeepSeek V4.1 Flash (cloud)**. Other open pages show it after a refresh.

- **Questions leave your computer.** Student messages and the matching policy text are sent to OpenCode. With an Ollama model, they stay on your computer.
- **Keep your key private.** Anyone who has it can use up your subscription. The app saves it in `chatbot/config.json`, which Git ignores. Do not put it in any other file.
- OpenCode Go is made for coding tools, so OpenCode may limit other uses.

## Use it

The library starts empty, so add a policy as admin before asking anything. The first search is slower, because it downloads two small search models (about 180 MB).

- **Student account:** the chat only.
- **Admin account:** the chat, plus Policies, Test search, Experiments and Settings.

To change a password or the model, edit `chatbot/config.json` and start the app again. Git ignores that file, so your passwords stay on your computer.

Keep the app on your own computer. The login is simple, and it is not built to be put online.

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

## For developers

This restarts the app each time you save a Python file. Each restart clears the chat memory. On Windows, write `.venv\Scripts\` instead of `.venv/bin/`, here and below.

```bash
.venv/bin/watchfiles --filter python ".venv/bin/python app.py" app.py chatbot knowledge retrieval
```

### How the parts connect

- `knowledge.api.candidates(query, limit)` returns a ranked list of passages with `policy_id`, `version` (integer), `passage_id`, `title`, `category` and `text`. An empty list means nothing passed the provisional 0.30 cutoff. An exception means the search failed.
- `retrieval.api.retrieve(query, budget)` searches with `candidates`, drops unrelated passages with a ranking model, and looks for conflicts. It returns `{"status": "found" | "missing" | "conflict", "passages": [...]}`. `budget` is the most characters of policy text to return, but a conflict always includes both policies.
- In `chatbot/config.json`, `"mode": "live"` uses `retrieve`. `"sample"` is a backup that uses `candidates` directly, without the ranking model.
- `chatbot.service.answer(question, session_id)` returns `{"answer", "citations"}`, and `clear_session(session_id)` forgets that chat.
- `app.admin_view()` returns the load callback, input and outputs used in `build()`. Every staff callback checks for the admin account.

Work on `feature/knowledge-base`, `feature/retrieval` and `feature/chatbot`. Keep databases, passwords and model files out of Git.

### Tests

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
- Conflicts are found by comparing wording and numbers, so some can be missed.

## Search evidence and limits

See results/ for the CPU runs. Each benchmark uses 50 fictional policies and 100 templated questions, one ordinary deadline and one hospitalization exception per policy. A hit requires the expected title and clause substring. Hit counts out of 100 equal percentages. Timing excludes model loading. Query times include encoding. Disk size is a snapshot and process memory includes other loaded components. These are single runs on a shared machine.

Structure and semantic both scored 100 first-place hits. Structure built in 2.52 s versus 3.97 s. Whole policies missed 11 top-three answers. MiniLM was faster than MPNet and BGE on average. Chroma built faster while Qdrant used less disk and had lower mean search time. BGE ran separately after download completion.

Five additional paraphrases revealed weak generalization. Semantic found 4/5 in the top three and Structure 2/5. “Drop a class” retrieved adding a course first. Grade appeals and reviews can be ambiguous. Review results/paraphrases.json before choosing a winner. Expand human-written questions, missing-rule cases and clause-boundary examples before deployment. These scores measure retrieval, not generated answer quality.

Live defaults remain Structure, MiniLM and Chroma. The lab never switches production. SQLite stores originals, versions and active passage mappings. Staged vectors become searchable only after SQLite commits. A crash can leave unreferenced vectors. Back up the entire data/live directory with the server stopped. The local search checks all active rows and is intended for a small collection. No automated migration, external identity management or production load testing is included.

## AI assistance

Parts of `chatbot/`, its tests and its documentation were written with help from Claude Code.
