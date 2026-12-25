import os
from html import escape


os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from chatbot.chat_view import chat_view
from chatbot.config import EXAMPLE_CONFIG_PATH, load_config, validate_credentials
from chatbot.errors import ConfigError
from chatbot.experiment_view import generation_experiment_view
from chatbot.onboarding import build_setup_app, system_check_view
from knowledge.api import library, candidates
from knowledge.index import METHODS, MODELS, STORES, split
from knowledge.benchmark import compare
from retrieval.experiment_view import retrieval_experiment_view

CSS = """
.gradio-container {max-width:1140px!important;margin:auto!important;padding:24px!important}
#brand {display:flex;align-items:center;gap:14px;margin-bottom:14px}
#brand b {background:#106456;color:white;padding:12px;border-radius:14px;font-size:20px}
#brand h1 {font-size:26px;letter-spacing:-1px;margin:0}
#brand small {font-size:12px;letter-spacing:1.6px;color:var(--body-text-color-subdued)}
.tab-nav button {font-weight:600!important;padding:12px 18px!important}
.card {background:var(--block-background-fill);border:1px solid var(--border-color-primary);
border-radius:18px;padding:22px!important;gap:15px!important}
#library button {text-align:left}
#library label {width:100%;padding:12px!important}
#library .wrap {gap:8px}
#library {max-height:380px;overflow:auto}
#notice {color:var(--body-text-color-subdued);font-size:14px}
#topbar {align-items:center!important;justify-content:space-between!important;gap:14px}
#account-bar {align-items:center!important;justify-content:flex-end!important;gap:8px}
#profile-badge {display:flex;align-items:center;gap:10px;padding:6px 12px 6px 6px;border:1px solid var(--border-color-primary);border-radius:999px;background:var(--block-background-fill)}
#profile-badge .avatar {width:32px;height:32px;border-radius:50%;background:#106456;color:white;display:flex;align-items:center;justify-content:center;font-weight:700}
#profile-badge .who {display:flex;flex-direction:column;line-height:1.15}
#profile-badge small {font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:var(--body-text-color-subdued)}
#profile-badge b {font-size:13px}
#logout-btn {max-width:110px}
footer {display:none!important}
@media(max-width:700px){.gradio-container{padding:10px!important}.card{padding:14px!important}}
"""


def load_layout_config(path=None):
    try:
        return load_config(path)
    except ConfigError:
        return load_config(EXAMPLE_CONFIG_PATH)


def runtime_config(path=None):
    config = load_config(path)
    validate_credentials(config)
    return config


def auth_entries(config):
    return [
        (
            config["auth"]["student"]["username"],
            config["auth"]["student"]["password"],
        ),
        (
            config["auth"]["admin"]["username"],
            config["auth"]["admin"]["password"],
        ),
    ]


def _username(request):
    return getattr(request, "username", None) if request is not None else None


def is_admin_request(request, admin_username):
    return bool(admin_username) and _username(request) == admin_username


def require_admin(request, admin_username):
    if not is_admin_request(request, admin_username):
        raise gr.Error("Admin access required.")


def role_flags(config, request):
    username = _username(request)
    student_user = config["auth"]["student"]["username"]
    admin_user = config["auth"]["admin"]["username"]
    is_student = username == student_user
    is_admin = username == admin_user
    return (is_student or is_admin, is_admin, is_admin, is_admin)


def profile_badge(config, request):
    username = _username(request)
    if not username:
        return ""
    if username == config["auth"]["admin"]["username"]:
        role = "Admin"
    elif username == config["auth"]["student"]["username"]:
        role = "Student"
    else:
        return ""
    initial = username[:1].upper() or "?"
    return (
        '<div id="profile-badge">'
        f'<span class="avatar">{escape(initial)}</span>'
        f'<span class="who"><small>{escape(role)}</small>'
        f"<b>{escape(username)}</b></span></div>"
    )


def admin_view(admin_username=None):
    lib = library()
    key = gr.State((None, None))

    def toggle_confirm(checked, request: gr.Request = None):
        require_admin(request, admin_username)
        return gr.update(interactive=checked)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="card"):
            count = gr.Markdown("## Policies")
            query = gr.Textbox(
                show_label=False,
                placeholder="Search by title, category or ID",
                container=False,
            )
            hint = gr.Markdown()
            choice = gr.Radio(
                choices=[], show_label=False, elem_id="library", interactive=True
            )
            new = gr.Button("+ Add a policy")
        with gr.Column(scale=6, min_width=300, elem_classes="card"):
            heading = gr.Markdown("## Add a policy")
            with gr.Row():
                title = gr.Textbox(
                    label="Policy title", placeholder="e.g. Missing an exam", scale=3
                )
                category = gr.Dropdown(
                    [
                        "Exams",
                        "Attendance",
                        "Registration",
                        "Fees",
                        "Graduation",
                        "Academic conduct",
                    ],
                    value=None,
                    allow_custom_value=True,
                    label="Category",
                    elem_id="policy-category",
                    scale=2,
                )
            body = gr.Textbox(
                lines=6,
                label="Policy text",
                placeholder="Enter the rule, deadlines and any exceptions here.",
            )
            save = gr.Button("Save policy", variant="primary")
            notice = gr.Textbox(
                show_label=False,
                container=False,
                interactive=False,
                elem_id="notice",
                value="Saved policies become searchable automatically.",
            )
            with gr.Group(visible=False) as danger:
                confirm = gr.Checkbox(label="I want to remove this policy from search")
                delete = gr.Button(
                    "Delete this policy", variant="stop", interactive=False
                )
                confirm.change(toggle_confirm, confirm, delete)
    with gr.Accordion("View previous versions", open=False):
        history = gr.Dataframe(
            headers=["Saved (UTC)", "Title", "Version", "State", "Policy text"],
            interactive=False,
        )

    def listing(term, selected, request: gr.Request = None):
        require_admin(request, admin_username)
        all_rows = lib.policies()
        rows = [
            p
            for p in all_rows
            if term.strip().lower()
            in " ".join(p[k] for k in ("title", "category", "policy_id")).lower()
        ]
        options = [
            (f"{p['title']}  ·  {p['category']}  ·  v{p['version']}", p["policy_id"])
            for p in rows
        ]
        label = (
            "Choose a policy to view or edit."
            if rows
            else (
                "No matches. Try a different search."
                if all_rows
                else "No policies yet. Fill in the form to add your first one."
            )
        )
        return (
            f"## Policies ({len(all_rows)})",
            label,
            gr.update(
                choices=options,
                value=selected[0]
                if any(i == selected[0] for _, i in options)
                else None,
            ),
        )

    def editor(pid=None, request: gr.Request = None):
        require_admin(request, admin_username)
        p = next((p for p in lib.policies() if p["policy_id"] == pid), {})
        if pid and not p:
            raise gr.Error("This policy was removed. Refresh the page.")
        return (
            (pid, p.get("version")),
            p.get("title", ""),
            p.get("category"),
            p.get("text", ""),
            False,
            gr.update(visible=bool(pid)),
            "## Edit policy" if pid else "## Add a policy",
            gr.update(value="Save changes" if pid else "Save policy"),
            f"{pid}  ·  Version {p['version']}"
            if pid
            else "Saved policies become searchable automatically.",
        )

    fields = [key, title, category, body, confirm]
    form = fields + [danger, heading, save, notice]
    sidebar = [count, hint, choice]
    query.input(listing, [query, key], sidebar, show_progress="hidden")
    choice.input(editor, choice, form)
    outputs = sidebar + form + [history]

    def reset(term, request: gr.Request = None):
        if not is_admin_request(request, admin_username):
            return (
                "## Policies (0)",
                "Admin access required.",
                gr.update(choices=[], value=None),
                (None, None),
                "",
                None,
                "",
                False,
                gr.update(visible=False),
                "## Add a policy",
                gr.update(value="Save policy"),
                "Admin access required.",
                [],
            )
        revisions = [
            [
                p["created"],
                p["title"],
                p["version"],
                "Current" if p["active"] else "Archived",
                p["text"],
            ]
            for p in lib.policies(True)
        ]
        return (*listing(term, (None, None), request), *editor(request=request), revisions)

    new.click(reset, query, outputs)

    def change(state, t, c, b, checked, remove, request: gr.Request = None):
        require_admin(request, admin_username)
        if remove and not checked:
            raise gr.Error("Confirm removal first.")
        try:
            msg = lib.change(t or "", c or "", b or "", *state, delete=remove)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            raise gr.Error(
                "Could not update the library. Check the server and retry."
            ) from exc
        data = list(reset("", request=request))
        data[-2] = (
            "Policy removed."
            if remove
            else "Policy saved. Select it in Policies to make changes."
        )
        if "cleanup" in msg:
            data[-2] += " Inactive vectors require cleanup."
        gr.Info(data[-2])
        return "", *data

    for button, remove in [(save, False), (delete, True)]:
        button.click(change, fields + [gr.State(remove)], [query] + outputs)
    return reset, query, outputs


def search_view(admin_username=None):
    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## Test a student question\nSee which saved rules match your question. This preview shows the original passages."
        )
        q = gr.Textbox(
            label="Question", placeholder="How long do I have to report a missed exam?"
        )
        button = gr.Button("Find matching policies", variant="primary")
        matches = gr.Textbox(label="Matching passages", interactive=False, lines=6)

        def search(question, request: gr.Request = None):
            require_admin(request, admin_username)
            if not question.strip():
                return "Enter a question first."
            return (
                "\n\n".join(
                    f"{i}. {p['title']} · {p['category']} · v{p['version']}\n{p['text']}"
                    for i, p in enumerate(candidates(question, 3), 1)
                )
                or "No matches. Try another question or add a policy."
            )

        gr.on([button.click, q.submit], search, q, matches)


def indexing_experiment_view(admin_username=None):
    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## Compare search methods\nThese tests use 50 sample policies and 100 questions. Your saved policies stay unchanged."
        )
        mode = gr.Radio(
            [
                ("How policies are split", "Chunking"),
                ("Embedding models", "Models"),
                ("Vector databases", "Stores"),
                ("One setup", "Single"),
            ],
            value="Chunking",
            label="What would you like to test?",
        )
        explanation = gr.Markdown(
            "All five splitting methods will use the same model and database."
        )
        method = gr.Dropdown(
            METHODS,
            value="Structure",
            label="Splitting method",
            visible=False,
            interactive=True,
        )
        model = gr.Dropdown(
            MODELS, value=MODELS[0], label="Embedding model", interactive=True
        )
        store = gr.Dropdown(
            STORES, value="Chroma", label="Vector database", interactive=True
        )
        with gr.Accordion("Passage length", open=False) as lengths:
            size = gr.Slider(
                32,
                512,
                128,
                step=16,
                label="Maximum tokens per passage",
                interactive=True,
            )
            overlap = gr.Slider(
                0,
                128,
                16,
                step=8,
                label="Repeated tokens for Overlap only",
                interactive=True,
            )
        with gr.Accordion("Preview this setup", open=False, visible=False) as example:
            sample = gr.Textbox(
                label="Example policy",
                value="Report an absence within 3 days.\n\nExceptions:\nHospitalized students have 7 days.",
            )
            preview = gr.Textbox(label="Passages", interactive=False)

            def show(sample, method, model, size, overlap, request: gr.Request = None):
                require_admin(request, admin_username)
                return "\n\n".join(
                    f"{i}. {s}"
                    for i, s in enumerate(split(sample, method, model, size, overlap), 1)
                )

            gr.Button("Preview split").click(
                show, [sample, method, model, size, overlap], preview
            )

        def settings(test, split_method, request: gr.Request = None):
            require_admin(request, admin_username)
            descriptions = {
                "Chunking": "All five splitting methods will use the same model and database.",
                "Models": "All three embedding models will use the same split and database.",
                "Stores": "Both databases will use the same split and model.",
                "Single": "Choose one setup to preview or test.",
            }
            return (
                descriptions[test],
                gr.update(visible=test != "Chunking"),
                gr.update(visible=test != "Models"),
                gr.update(visible=test != "Stores"),
                gr.update(visible=test == "Chunking" or split_method != "Whole"),
                gr.update(visible=test == "Chunking" or split_method == "Overlap"),
                gr.update(visible=test == "Single"),
            )

        gr.on(
            [mode.input, method.input],
            settings,
            [mode, method],
            [explanation, method, model, store, lengths, overlap, example],
            show_progress="hidden",
        )
        run = gr.Button("Run test", variant="primary")
        summary = gr.Markdown(
            "Run a test to see results and download the complete CSV."
        )
        results = gr.HTML()
        export = gr.File(
            label="Download complete CSV", visible=False, interactive=False
        )
        inputs = [mode, method, model, store, size, overlap]
        outputs = [summary, results, export]

        def clear_results(request: gr.Request = None):
            require_admin(request, admin_username)
            return (
                "Run a test for these settings.",
                "",
                gr.update(value=None, visible=False),
            )

        def evaluate(
            test,
            split_method,
            encoder,
            database,
            tokens,
            repeated,
            progress=gr.Progress(),
            request: gr.Request = None,
        ):
            require_admin(request, admin_username)
            from html import escape

            titles = {
                "Chunking": "Splitting methods",
                "Models": "Embedding models",
                "Stores": "Vector databases",
                "Single": "Single setup",
            }
            total = {
                "Chunking": len(METHODS),
                "Models": len(MODELS),
                "Stores": len(STORES),
                "Single": 1,
            }[test]
            yield "Testing…", "", gr.update(value=None, visible=False)
            progress(0, desc="Preparing test")
            for rows, path in compare(
                test, split_method, encoder, database, tokens, repeated
            ):
                progress(len(rows) / total, desc=f"{len(rows)} of {total} complete")
                if path is None:
                    yield (
                        f"Testing {titles[test].lower()} · {len(rows)} of {total} complete",
                        "",
                        gr.skip(),
                    )
                    continue

                def label(row):
                    model_name = row["model"].split("/")[-1]
                    return escape(
                        str(
                            {
                                "Chunking": row["method"],
                                "Models": model_name,
                                "Stores": row["store"],
                                "Single": row["method"],
                            }[test]
                        )
                    )

                fixed = [
                    x
                    for key, x in [
                        ("Chunking", split_method),
                        ("Models", encoder.split("/")[-1]),
                        ("Stores", database),
                    ]
                    if key != test
                ]
                html = "<p>" + escape(" · ".join(fixed)) + "</p>"
                for key, title, unit in [
                    ("hit3", "Evidence in the first three results", " / 100"),
                    ("hit1", "Evidence in the first result", " / 100"),
                    ("mean_ms", "Average search time", " ms"),
                    ("build_s", "Indexing time", " s"),
                    ("disk_bytes", "Disk space", " KB"),
                ]:
                    values = [
                        r[key] / 1000 if key == "disk_bytes" else r[key] for r in rows
                    ]
                    quality = key.startswith("hit")
                    best = (max if quality else min)(values)
                    scale = 100 if quality else max(values) or 1
                    html += f'<h4 style="margin:18px 0 6px">{title} · {"higher" if quality else "lower"} is better</h4>'
                    for row, v in zip(rows, values):
                        color = "#0d9488" if v == best else "#94a3b8"
                        html += f"""<div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto;gap:10px;align-items:center;padding:4px 0">
                        <span style="overflow-wrap:anywhere">{label(row)}</span>
                        <div style="background:#94a3b830;border-radius:5px"><div style="height:10px;border-radius:5px;background:{color};width:{100 * v / scale}%"></div></div>
                        <strong>{round(v, 2)}{unit}</strong></div>"""
                yield (
                    f"**{titles[test]} · {total} of {total} complete** — Best values in teal.",
                    html,
                    gr.update(value=path, visible=True),
                )

        job = run.click(evaluate, inputs, outputs, trigger_mode="once")
        gr.on(
            [x.input for x in inputs],
            clear_results,
            outputs=outputs,
            cancels=[job],
            show_progress="hidden",
            queue=False,
        )


def build(config=None):
    config = config if config is not None else load_layout_config()
    admin_username = config["auth"]["admin"]["username"]

    def require_admin_for_app(request: gr.Request = None):
        require_admin(request, admin_username)

    with gr.Blocks(
        title="Policy Desk", theme=gr.themes.Soft(primary_hue="teal"), css=CSS
    ) as app:
        with gr.Row(elem_id="topbar"):
            with gr.Column(scale=8, min_width=260):
                gr.HTML(
                    '<div id="brand"><b>PD</b><div><small>ACADEMIC AFFAIRS</small><h1>Policy Desk</h1></div></div>'
                )
            with gr.Column(scale=2, min_width=220):
                with gr.Row(elem_id="account-bar"):
                    profile = gr.HTML("")
                    logout = gr.Button(
                        "Logout", size="sm", elem_id="logout-btn"
                    )
        logout.click(
            None,
            js="() => { window.location.href = '/logout'; }",
            queue=False,
        )
        with gr.Tab("Ask a policy", visible=False) as chat_tab:
            chat_view(config)
        with gr.Tab("Policies", visible=False) as policies_tab:
            init, term, outputs = admin_view(admin_username)
            app.load(init, term, outputs)
        with gr.Tab("Test search", visible=False) as search_tab:
            search_view(admin_username)
        with gr.Tab("Experiments", visible=False) as experiments_tab:
            with gr.Tabs():
                with gr.Tab("Indexing"):
                    indexing_experiment_view(admin_username)
                with gr.Tab("Retrieval"):
                    retrieval_experiment_view()
                with gr.Tab("Generation"):
                    generation_experiment_view()
                with gr.Tab("System check"):
                    system_check_view(guard=require_admin_for_app, config=config)

        def role_update(request: gr.Request = None):
            flags = role_flags(config, request)
            return (
                *tuple(gr.update(visible=flag) for flag in flags),
                gr.update(value=profile_badge(config, request)),
            )

        app.load(
            role_update,
            inputs=None,
            outputs=[chat_tab, policies_tab, search_tab, experiments_tab, profile],
        )
    return app


def main():
    try:
        config = runtime_config()
    except ConfigError:
        build_setup_app().launch(
            server_name="127.0.0.1", share=False, show_error=False
        )
        return
    build(config).launch(
        server_name="127.0.0.1",
        share=False,
        show_error=False,
        auth=auth_entries(config),
    )


if __name__ == "__main__":
    main()
