import csv
import json
from pathlib import Path

from .config import EXAMPLE_CONFIG_PATH

RESULTS = Path(__file__).parents[1] / "experiments" / "chatbot" / "results"
# Two questions out of 40. A smaller gap could be chance.
TOO_CLOSE = 0.05
EXPERIMENTS = {
    "models": (
        "Which model is best?",
        "Each model answers the same questions.",
    ),
    "parts": (
        "Does each part help?",
        "The whole chatbot, then the same chatbot with one part switched off.",
    ),
    "prompts": (
        "Do the long instructions help?",
        "The full rules with examples, against one short paragraph.",
    ),
    "memory": (
        "Does memory help?",
        "Short conversations with follow-up questions.",
    ),
}


def _setup_name(preset, row, labels):
    if preset == "models":
        return labels.get(row["model"], row["model"])
    if preset == "parts":
        return f"Without the {row['without']}" if row["without"] else "Whole chatbot"
    if preset == "prompts":
        return "Full rules" if row["prompt"] == "few_shot" else "Short paragraph"
    return f"Memory {row['memory']}"


def _share(row, key):
    count, total = int(row[key]), int(row["questions"])
    return f"{round(100 * count / total)}% ({count}/{total})"


def _section(preset, rows, labels):
    title, about = EXPERIMENTS[preset]
    shares = [int(row["correct"]) / int(row["questions"]) for row in rows]
    best = [
        _setup_name(preset, row, labels)
        for row, share in zip(rows, shares)
        if max(shares) - share < TOO_CLOSE
    ]
    result = f"Most correct: {' and '.join(best)}"
    result += ", too close to separate." if len(best) > 1 else "."
    lines = [
        f"### {title}",
        f"{about} **{result}**",
        "",
        "| Setup | Correct | No answer | Wrong | Typical time |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {_setup_name(preset, row, labels)} | {_share(row, 'correct')} "
        f"| {_share(row, 'refused')} | {_share(row, 'wrong')} | {row['median_s']} s |"
        for row in rows
    ]
    return "\n".join(lines)


def load_results(folder=RESULTS):
    """Return (Markdown with one table per experiment, CSV paths)."""
    summary = folder / "summary.csv"
    if not summary.exists():
        return (
            "No results yet. Run "
            "`python -m experiments.chatbot.run_eval --preset models` in a terminal.",
            [],
        )
    with summary.open(encoding="utf-8", newline="") as file:
        saved = list(csv.DictReader(file))
    config = json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
    labels = {model["tag"]: model["label"] for model in config["models"]}
    sections = []
    for preset in EXPERIMENTS:
        rows = [row for row in saved if row["preset"] == preset]
        if rows and preset in ("parts", "prompts"):
            # These are compared with the whole chatbot, which `models` already ran.
            whole = (
                r
                for r in saved
                if r["preset"] == "models" and r["model"] == rows[0]["model"]
            )
            rows = [*whole, *rows]
        if rows:
            sections.append(_section(preset, rows, labels))
    return "\n\n".join(sections), [str(path) for path in sorted(folder.glob("*.csv"))]


def generation_experiment_view(guard):
    """Show saved evaluation results. `guard(request)` must enforce admin access."""
    import gradio as gr

    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## Compare chatbot answers\n"
            "Tested on made-up policies with known answers. "
            "**No answer** means it refused or asked back. "
            "**Wrong** means it gave an answer that was not right."
        )
        show = gr.Button("Show results", variant="primary")
        tables = gr.Markdown(elem_id="experiment-results")
        files = gr.File(label="Every question and reply (CSV)", visible=False)

        def load(request: gr.Request = None):
            guard(request)
            text, paths = load_results()
            return text, gr.update(value=paths, visible=bool(paths))

        show.click(load, outputs=[tables, files])
    return load
