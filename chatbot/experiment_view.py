import csv
from pathlib import Path

RESULTS = Path(__file__).parents[1] / "experiments" / "chatbot" / "results"
COLUMNS = {
    "label": "Run",
    "model": "Model",
    "prompt": "Prompt",
    "memory": "Memory",
    "answers": "Answers",
    "conflicts": "Conflicts",
    "refusals": "Refusals",
    "chat": "Chat",
    "ask_backs": "Asked back",
    "false_refusals": "False refusals",
    "median_s": "Median (s)",
    "slowest_s": "Slowest (s)",
    "model_gb": "Model (GB)",
    "runs": "Repeats",
}


def load_results(folder=RESULTS):
    """Return (message, table rows, CSV paths) for the saved runs."""
    summary = folder / "summary.csv"
    if not summary.exists():
        return (
            "No results yet. Run "
            "`python -m experiments.chatbot.run_eval --preset models` in a terminal.",
            [],
            [],
        )
    with summary.open(encoding="utf-8", newline="") as file:
        rows = [[row[key] for key in COLUMNS] for row in csv.DictReader(file)]
    files = [str(path) for path in sorted(folder.glob("*.csv"))]
    return "Each cell shows correct replies out of the total.", rows, files


def generation_experiment_view(guard):
    """Show saved evaluation results. `guard(request)` must enforce admin access."""
    import gradio as gr

    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## Compare chatbot answers\n"
            "Models, prompts and memory, tested on made-up policies with known answers."
        )
        show = gr.Button("Show latest results", variant="primary")
        message = gr.Markdown()
        table = gr.Dataframe(
            headers=list(COLUMNS.values()),
            column_widths=[90, 190, 100] + [105] * (len(COLUMNS) - 3),
            interactive=False,
        )
        files = gr.File(label="Download CSV files", interactive=False)

        def load(request: gr.Request = None):
            guard(request)
            return load_results()

        show.click(load, outputs=[message, table, files])
    return load
