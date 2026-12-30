"""Ask the chatbot fixed questions and score the replies.

Design and expected answers: docs/tdds/chatbot/phase-3-evaluation.md
"""

import argparse
import copy
import csv
import json
import re
import statistics
import subprocess
import tempfile
import time
import uuid
from datetime import date
from pathlib import Path

from chatbot.config import EXAMPLE_CONFIG_PATH, is_cloud, load_config, model_tags
from chatbot.errors import ServiceUnavailable
from chatbot.ollama import OllamaClient
from chatbot.service import ChatbotService
from chatbot.validation import label_to_id, parse_output
from retrieval.api import retrieve as find_evidence

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SEEDS = (42, 43, 44)
SWITCH_PAUSE_S = 30
FIELDS = (
    "preset model prompt memory without seed case step question expect outcome status "
    "reason reply cited seconds tokens_in tokens_out model_gb commit date"
).split()
GROUP = ("preset", "model", "prompt", "memory", "without")
PRESETS = ("models", "parts", "prompts", "memory")
PARTS = ("formal version", "reranker", "answer checks")


class CountingClient(OllamaClient):
    """Counts tokens for every call; respond() reports only the last one."""

    tokens_in = tokens_out = 0

    def unload_others(self, keep):
        """Free the GPU, because a model that only partly fits runs slower."""
        others = [m for m in self.ps().get("models", []) if m["name"] != keep]
        for model in others:
            self._request(
                "POST",
                "/api/generate",
                {"model": model["name"], "keep_alive": 0},
                timeout=30,
            )
        if others:
            # A graphics driver once crashed while models were swapped quickly.
            print(f"  Pausing {SWITCH_PAUSE_S} seconds before loading {keep}")
            time.sleep(SWITCH_PAUSE_S)

    def chat(self, *args, **kwargs):
        response = super().chat(*args, **kwargs)
        self.tokens_in += response.get("prompt_eval_count", 0)
        self.tokens_out += response.get("eval_count", 0)
        return response


def has_fact(reply, fact):
    """A fact lists accepted spellings, such as '3 days|three days'."""
    options = "|".join(re.escape(option) for option in fact.split("|"))
    return bool(re.search(rf"(?<!\w)(?:{options})(?!\w)", reply, re.IGNORECASE))


def score(step, detail, versions):
    """Return the outcome of one reply. `versions` maps policy titles to current versions."""
    if detail is None:
        return "error"
    reply, status, expect = detail["answer"], detail["status"], step["expect"]
    # No answer is a smaller problem than a wrong one, so it is counted apart.
    if expect in ("answer", "conflict") and status == "insufficient":
        return "false_refusal"
    if expect in ("answer", "conflict", "refuse") and status in ("clarify", "chat"):
        return "asked_back"
    if any(has_fact(reply, fact) for fact in step.get("must_not", [])):
        return "wrong"
    cited = {(s["title"], s["version"]) for s in detail["sources"]}

    def cites(title):
        return (title, versions.get(title)) in cited

    if expect == "answer":
        good = (
            status in ("answer", "partial")
            and all(has_fact(reply, fact) for fact in step["must"])
            and cites(step["policy"])
        )
    elif expect == "refuse":
        return "correct" if status == "insufficient" else "missed_refusal"
    elif expect == "conflict":
        good = status == "conflict" and all(cites(title) for title in step["policies"])
    elif expect == "chat":
        good = not cited and status != "insufficient"
    elif expect == "ask_back":
        good = not cited
    else:
        raise ValueError(f"Unknown expected result: {expect}")
    return "correct" if good else "wrong"


def setups(preset, config):
    """Return (model, prompt, memory, part switched off) for each setup.

    `parts` and `prompts` are compared with the first setup of `models`: the whole chatbot.
    """
    local = [tag for tag in model_tags(config) if not is_cloud(config, tag)]
    best = local[0]
    return {
        "models": [(tag, "few_shot", "on", "") for tag in local],
        "parts": [(best, "few_shot", "on", part) for part in PARTS],
        "prompts": [(best, "short", "on", "")],
        "memory": [(best, "few_shot", memory, "") for memory in ("on", "off")],
    }[preset]


def switch_off(service, part):
    """Switch off one part of this chatbot, to see what it adds."""
    if part == "formal version":
        understand = service._understand

        def as_typed(model, question, *context):
            is_policy, _ = understand(model, question, *context)
            return is_policy, question if is_policy else ""

        service._understand = as_typed
    elif part == "answer checks":

        def unchecked(model, content, passages):
            """Accept any reply in the right format."""
            data, errors = parse_output(content)
            if errors:
                return None, errors
            ids = label_to_id(passages)
            quotes = [
                {
                    **quote,
                    "passage_id": ids.get(quote["passage_id"], quote["passage_id"]),
                }
                for quote in data["citations"]
            ]
            quotes = [q for q in quotes if q["passage_id"] in ids.values()]
            cited = list(dict.fromkeys(quote["passage_id"] for quote in quotes))
            return {**data, "citations": quotes, "citation_ids": cited}, []

        service._validate = unchecked


def fill(library, policies):
    for policy in policies:
        library.change(policy["title"], policy["category"], policy["text"])


def change_policy(library, title, text=None):
    policy = next(p for p in library.policies() if p["title"] == title)
    library.change(
        title,
        policy["category"],
        text or "",
        policy["policy_id"],
        policy["version"],
        delete=text is None,
    )


def play(steps, service, library, memory):
    """Yield (step number, step, detail or None, seconds) for each question."""
    chats = {}
    for number, step in enumerate(steps, 1):
        chat = step.get("chat", "A")
        if "edit" in step:
            change_policy(library, step["edit"], step["text"])
        elif "delete" in step:
            change_policy(library, step["delete"])
        elif "clear" in step:
            service.clear_session(chats.pop(chat))
        else:
            session = chats.setdefault(chat, uuid.uuid4().hex)
            if memory == "off":
                session = uuid.uuid4().hex
            start = time.perf_counter()
            try:
                detail = service.respond(
                    step["ask"], session, prompt_variant=service.eval_prompt
                )
            except ServiceUnavailable as exc:
                print("  service error:", exc)
                detail = None
            yield number, step, detail, time.perf_counter() - start


def build_service(config, client, library, setup, seed):
    config = copy.deepcopy(config)
    config["default_model"], prompt, _, without = setup
    # Ledia's search skips the reranker when there is no minimum score.
    options = {"min_score": None} if without == "reranker" else {}
    config["generation"]["seed"] = seed

    def retrieve(query, budget):
        return find_evidence(query, budget, search=library.search, **options)

    service = ChatbotService(config, client=client, retrieve_fn=retrieve)
    service.eval_prompt = prompt
    switch_off(service, without)
    return service


def git_commit():
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=HERE.parents[1], capture_output=True, text=True
        ).stdout.strip()

    # Only code that can change an answer matters here.
    dirty = git(
        "status",
        "--porcelain",
        "chatbot",
        "knowledge",
        "retrieval",
        ":(exclude)*/experiment_view.py",
    )
    return git("rev-parse", "--short", "HEAD") + ("+edits" if dirty else "")


def model_gb(client, tag):
    model = next((m for m in client.ps().get("models", []) if m["name"] == tag), None)
    if model is None:
        return 0
    if model.get("size_vram", 0) < model["size"]:
        print("  Warning: the model is only partly on the GPU, so times will be slow.")
    return round(model["size"] / 1e9, 1)


def run(preset, repeats, client, config, write):
    # Imported here so scoring can be tested without loading the search model.
    from knowledge.api import Library

    data = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    conversations = preset == "memory"
    cases = (
        data["conversations"]
        if conversations
        else [{"id": q["id"], "steps": [q]} for q in data["questions"]]
    )
    installed = {model["name"] for model in client.tags().get("models", [])}
    base = {
        "preset": preset,
        "commit": git_commit(),
        "date": date.today(),
    }
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        shared = Library(Path(folder) / "shared")
        fill(shared, data["policies"])
        for setup in setups(preset, config):
            model, prompt, memory, without = setup
            if model not in installed:
                print(f"Skipped {model}: not installed. Run: ollama pull {model}")
                continue
            print(
                f"\n{model}, {prompt} prompt, memory {memory}, "
                f"without {without or 'nothing'}"
            )
            client.unload_others(model)
            # A policy question loads the AI and ranking models, so that is not timed.
            build_service(config, client, shared, setup, SEEDS[0]).respond(
                "When should I report a missed exam?", "w"
            )
            size = model_gb(client, model)
            for seed in SEEDS[:repeats]:
                for case in cases:
                    library = shared
                    if conversations:
                        library = Library(Path(folder) / uuid.uuid4().hex)
                        fill(library, data["policies"])
                    service = build_service(config, client, library, setup, seed)
                    client.tokens_in = client.tokens_out = 0
                    for number, step, detail, seconds in play(
                        case["steps"], service, library, memory
                    ):
                        versions = {
                            p["title"]: p["version"] for p in library.policies()
                        }
                        outcome = score(step, detail, versions)
                        detail = detail or {}
                        write(
                            {
                                **base,
                                "model": model,
                                "prompt": prompt,
                                "memory": memory,
                                "without": without,
                                "seed": seed,
                                "case": case["id"],
                                "step": number,
                                "question": step["ask"],
                                "expect": step["expect"],
                                "outcome": outcome,
                                "status": detail.get("status", ""),
                                "reason": detail.get("reason") or "",
                                "reply": detail.get("answer", ""),
                                "cited": "; ".join(
                                    f"{s['title']} v{s['version']}"
                                    for s in detail.get("sources", [])
                                ),
                                "seconds": round(seconds, 2),
                                "tokens_in": client.tokens_in,
                                "tokens_out": client.tokens_out,
                                "model_gb": size,
                            }
                        )
                        client.tokens_in = client.tokens_out = 0
                        print(f"  {outcome:14} {step['ask']}")
                    if library is not shared:
                        library.db.close()
        shared.db.close()


def _correct(group, kind):
    """Return correct replies out of the total, or nothing if none were asked."""
    outcomes = [row["outcome"] for row in group if row["expect"] == kind]
    return f"{outcomes.count('correct')}/{len(outcomes)}" if outcomes else ""


def summarize(rows):
    """One row per setup, with each kind of question counted separately."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in GROUP), []).append(row)
    summary = []
    for key, group in groups.items():
        outcomes = [row["outcome"] for row in group]
        seconds = [float(row["seconds"]) for row in group]
        summary.append(
            {
                **dict(zip(GROUP, key)),
                "questions": len(group),
                "correct": outcomes.count("correct"),
                "refused": outcomes.count("false_refusal")
                + outcomes.count("asked_back"),
                "wrong": outcomes.count("wrong") + outcomes.count("missed_refusal"),
                "errors": outcomes.count("error"),
                "answers": _correct(group, "answer"),
                "conflicts": _correct(group, "conflict"),
                "refusals": _correct(group, "refuse"),
                "chat": _correct(group, "chat"),
                "ask_backs": _correct(group, "ask_back"),
                "median_s": round(statistics.median(seconds), 1),
                "slowest_s": round(max(seconds), 1),
                "avg_tokens_in": round(
                    statistics.mean(int(r["tokens_in"]) for r in group)
                ),
                "avg_tokens_out": round(
                    statistics.mean(int(r["tokens_out"]) for r in group)
                ),
                "model_gb": group[0]["model_gb"],
                "runs": len({row["seed"] for row in group}),
            }
        )
    return summary


def write_summary(folder=RESULTS):
    rows = []
    for path in sorted(folder.glob("*.csv")):
        if path.name != "summary.csv":
            with path.open(encoding="utf-8", newline="") as file:
                rows.extend(csv.DictReader(file))
    summary = summarize(rows)
    if summary:
        with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=PRESETS)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()

    # The example config keeps results independent of personal settings.
    config = load_config(EXAMPLE_CONFIG_PATH)
    client = CountingClient.from_config(config)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.preset}.csv"
    try:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()

            def write(row):
                writer.writerow(row)
                file.flush()

            run(args.preset, args.repeats, client, config, write)
    finally:
        write_summary()
    print(f"\nSaved {path} and {RESULTS / 'summary.csv'}")


if __name__ == "__main__":
    main()
