"""Explicit Gradio Blocks student chat view and reply rendering."""

import logging
import queue
import re
import threading
import uuid

import gradio as gr

from .config import is_cloud, save_api_key
from .errors import CloudUnavailable, ConfigError, ModelNotInstalled, ServiceUnavailable
from .service import get_service

LOGGER = logging.getLogger(__name__)
EXAMPLE_QUESTIONS = (
    "I was sick and missed my exam. What now?",
    "Can I still drop a course?",
    "How do I appeal a grade?",
    "What happens if I pay tuition late?",
)


def model_options(config):
    """List cloud models only when there is a key, or when one is the default."""
    return [
        (entry["label"], entry["tag"])
        for entry in config["models"]
        if config["opencode_api_key"].strip()
        or entry["tag"] == config["default_model"]
        or not is_cloud(config, entry["tag"])
    ]


def key_status(config):
    """Show enough of the key to recognise it, but not enough to use it."""
    key = config["opencode_api_key"].strip()
    if not key:
        return "**Active key:** none. The cloud model cannot answer without one."
    ending = key[-4:] if len(key) >= 12 else ""
    return f"**Active key:** `••••••••{ending}`"


def settings_view(config, require_admin, model):
    """Let an admin add or remove the OpenCode key. The full key is never sent back."""
    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## Cloud model\nWith an OpenCode Go API key, the chat can use DeepSeek "
            "instead of a model on this computer. Student questions and the matching "
            "policy text are then sent to OpenCode."
        )
        status = gr.Markdown()
        key = gr.Textbox(
            label="New OpenCode API key",
            type="password",
            placeholder="Paste a key to add or replace it",
            max_length=500,
        )
        with gr.Row():
            save = gr.Button("Save key", variant="primary")
            remove = gr.Button("Remove key")

    def store(value):
        try:
            save_api_key(value)
        except ConfigError as exc:
            raise gr.Error(str(exc)) from exc
        # The running app uses it too, so no restart is needed.
        config["opencode_api_key"] = value
        get_service().cloud_client.api_key = value

    def save_key(value, request: gr.Request = None):
        require_admin(request)
        value = (value or "").strip()
        if not value:
            raise gr.Error("Paste a key first.")
        if not re.fullmatch(r"[!-~]+", value):
            raise gr.Error("A key has no spaces or special letters. Copy it again.")
        store(value)
        return "", key_status(config), gr.update(choices=model_options(config))

    def remove_key(request: gr.Request = None):
        require_admin(request)
        store("")
        return (
            "",
            key_status(config),
            gr.update(choices=model_options(config), value=config["default_model"]),
        )

    outputs = [key, status, model]
    gr.on([save.click, key.submit], save_key, key, outputs)
    remove.click(remove_key, None, outputs)
    return status


def _escape_md(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("<", "\\<")
        .replace(">", "\\>")
    )


def render_reply(detail):
    """Show the reply, then the exact policy text behind it."""
    answer = detail.get("answer", "")
    labels = {
        passage_id: label
        for label, passage_id in (detail.get("passage_labels") or {}).items()
    }
    sources = detail.get("sources") or []
    if detail.get("status") == "conflict":
        sources = []  # the reply already quotes each policy
    lines = []
    for number, source in enumerate(sources, 1):
        # One source needs no number; several are numbered in the order shown.
        marker = f"[{number}] " if len(sources) > 1 else ""
        label = labels.get(source["passage_id"])
        if label:
            answer = answer.replace(f"[{label}]", marker.strip())
        quote = f"\n> {_escape_md(source['quote'])}" if source.get("quote") else ""
        lines.append(
            f"> {marker}**{_escape_md(source['title'])}**, version {source['version']}{quote}"
        )
    parts = [re.sub(r" +([.,!?])", r"\1", answer).strip(), "\n>\n".join(lines)]
    if detail.get("status") == "partial" and detail.get("missing"):
        missing = "; ".join(_escape_md(item).rstrip(".") for item in detail["missing"])
        parts.append(f"*Not covered by the policy: {missing}.*")
    return "\n\n".join(filter(None, parts))


def friendly_error(exc):
    if isinstance(exc, ModelNotInstalled):
        return str(exc) + " Then click Retry."
    if isinstance(exc, CloudUnavailable):
        return str(exc)
    if isinstance(exc, ServiceUnavailable):
        return (
            "Policy search or generation is temporarily unavailable. "
            "Please try again with Retry."
        )
    return "Something went wrong while answering. Please try again with Retry."


def _event_stream(service, question, session_id):
    """Run the service in a thread so its progress can be shown while it works."""
    events = queue.Queue()

    def worker():
        try:
            detail = service.respond(
                question,
                session_id,
                progress=lambda stage: events.put(("status", stage)),
            )
            events.put(("result", detail))
        except Exception as exc:
            events.put(("error", exc))

    threading.Thread(target=worker, daemon=True).start()
    while True:
        kind, payload = events.get()
        yield kind, payload
        if kind != "status":
            return


def chat_view(config, service=None):
    """Build the chat components in the current Gradio Blocks context."""

    def resolve_service():
        return service if service is not None else get_service()

    with gr.Column(elem_id="chat-view"):
        chatbot = gr.Chatbot(
            type="messages",
            show_label=False,
            height="calc(100dvh - 240px)",
            min_height=260,
            layout="bubble",
            placeholder="## Ask about a policy\nEvery answer comes from a current policy and shows you which one.",
            examples=[{"text": question} for question in EXAMPLE_QUESTIONS],
            sanitize_html=True,
            allow_tags=False,
            show_copy_button=True,
            elem_id="policy-chat",
        )
        # One line, so Enter sends and Shift+Enter adds a new line.
        message = gr.Textbox(
            show_label=False,
            label="Question",
            placeholder="Ask in your own words",
            lines=1,
            max_lines=6,
            max_length=1000,
            submit_btn=True,
            autofocus=True,
            elem_id="question",
        )
        with gr.Row(elem_id="chat-tools"):
            retry = gr.Button("Retry", variant="primary", size="sm", visible=False)
            clear = gr.Button("New chat", size="sm")
            model = gr.Dropdown(
                choices=model_options(config),
                value=config["default_model"],
                label="Model",
                container=False,
                interactive=True,
                elem_id="chat-model",
            )
    session_id = gr.State(value="")
    pending = gr.State(value="")

    def resolve_session_id(sid, request=None):
        if isinstance(sid, str) and sid.strip():
            return sid
        base = getattr(request, "session_hash", "") if request is not None else ""
        return (base + "-" if base else "") + uuid.uuid4().hex

    def log_error(exc):
        LOGGER.error(
            "Chat request failed. %s",
            getattr(exc, "detail", ""),
            exc_info=(type(exc), exc, exc.__traceback__),
        )

    def reply(question, history, sid, selected_model):
        """Answer the question at the end of `history`."""
        try:
            svc = resolve_service()
            svc.set_model(sid, selected_model)
            for kind, payload in _event_stream(svc, question, sid):
                if kind == "status":
                    pending_bubble = {"role": "assistant", "content": f"*{payload}…*"}
                    yield (
                        history + [pending_bubble],
                        "",
                        "",
                        gr.update(visible=False),
                        sid,
                    )
                elif kind == "result":
                    bubble = {"role": "assistant", "content": render_reply(payload)}
                    yield history + [bubble], "", "", gr.update(visible=False), sid
                else:
                    raise payload
        except Exception as exc:
            log_error(exc)
            bubble = {"role": "assistant", "content": friendly_error(exc)}
            yield history + [bubble], "", question, gr.update(visible=True), sid

    def submit(question, history, sid, selected_model, request: gr.Request = None):
        question = (question or "").strip()
        sid = resolve_session_id(sid, request)
        history = list(history or [])
        if not question:
            yield history, "", "", gr.update(), sid
            return
        history.append({"role": "user", "content": question})
        yield history, "", "", gr.update(visible=False), sid
        yield from reply(question, history, sid, selected_model)

    def submit_example(
        event: gr.SelectData, history, sid, selected_model, request: gr.Request = None
    ):
        yield from submit(event.value["text"], history, sid, selected_model, request)

    def retry_failed(
        question, history, sid, selected_model, request: gr.Request = None
    ):
        sid = resolve_session_id(sid, request)
        history = list(history or [])
        if history and history[-1]["role"] == "assistant":
            history.pop()  # the error message
        yield from reply(question, history, sid, selected_model)

    def clear_chat(sid):
        if isinstance(sid, str) and sid.strip():
            # Clearing waits for a reply in progress, so do not hold up the screen.
            threading.Thread(target=forget, args=(sid,), daemon=True).start()
        return [], "", "", gr.update(visible=False), uuid.uuid4().hex

    def forget(sid):
        try:
            resolve_service().clear_session(sid)
        except Exception as exc:
            log_error(exc)

    outputs = [chatbot, message, pending, retry, session_id]
    shared = {"outputs": outputs, "show_progress": "hidden", "concurrency_limit": 8}
    running = [
        message.submit(submit, [message, chatbot, session_id, model], **shared),
        chatbot.example_select(submit_example, [chatbot, session_id, model], **shared),
        retry.click(retry_failed, [pending, chatbot, session_id, model], **shared),
    ]
    clear.click(
        clear_chat, [session_id], outputs, show_progress="hidden", cancels=running
    )
    return {
        "chatbot": chatbot,
        "message": message,
        "retry": retry,
        "clear": clear,
        "model": model,
        "session_id": session_id,
        "pending": pending,
        "on_submit": submit,
        "on_example": submit_example,
        "on_retry": retry_failed,
        "on_clear": clear_chat,
    }
