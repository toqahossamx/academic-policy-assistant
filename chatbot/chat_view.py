"""Explicit Gradio Blocks student chat view and reply rendering."""

import logging
import queue
import threading
import uuid

import gradio as gr

from .errors import ModelNotInstalled, ServiceUnavailable
from .service import get_service

LOGGER = logging.getLogger(__name__)


def model_options(config):
    return [(entry["label"], entry["tag"]) for entry in config["models"]]


def _escape_md(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("<", "\\<")
        .replace(">", "\\>")
    )


def render_reply(detail, config):
    labels = {entry["tag"]: entry["label"] for entry in config["models"]}
    lines = [detail.get("answer", "")]
    if detail.get("status") == "partial" and detail.get("missing"):
        missing = "; ".join(_escape_md(item) for item in detail["missing"])
        lines.append(f"**Missing:** {missing}")
    sources = detail.get("sources") or []
    if sources:
        inverse_labels = {
            passage_id: label
            for label, passage_id in (detail.get("passage_labels") or {}).items()
        }
        source_lines = []
        for index, source in enumerate(sources, 1):
            label = inverse_labels.get(source["passage_id"])
            prefix = f"[{label}] " if label else f"{index}. "
            source_lines.append(
                f"{prefix}{_escape_md(source['title'])} — "
                f"{_escape_md(source['policy_id'])} · v{source['version']} · "
                f"passage {_escape_md(source['passage_id'])}"
            )
        lines.append("**Sources**\n" + "\n".join(source_lines))
    model = detail.get("model")
    model_label = labels.get(model, model) if model else "—"
    lines.append(f"Model: {model_label} · status: {detail.get('status', '?')}")
    return "\n\n".join(line for line in lines if line)


def friendly_error(exc):
    if isinstance(exc, ModelNotInstalled):
        return str(exc) + " Then click Retry."
    if isinstance(exc, ServiceUnavailable):
        return (
            "Policy search or generation is temporarily unavailable. "
            "Please try again with Retry."
        )
    return "Something went wrong while answering. Please try again with Retry."


def _event_stream(service_obj, question, session_id, show_progress):
    if not show_progress:
        try:
            yield "result", service_obj.respond(question, session_id)
        except Exception as exc:
            yield "error", exc
        return
    events = queue.Queue()
    outcome = {}

    def progress(stage):
        events.put(("status", stage))

    def worker():
        try:
            outcome["detail"] = service_obj.respond(
                question, session_id, progress=progress
            )
        except Exception as exc:
            outcome["error"] = exc
        finally:
            events.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()
    while True:
        kind, payload = events.get()
        if kind == "status":
            yield kind, payload
        elif kind == "done":
            if "error" in outcome:
                yield "error", outcome["error"]
            else:
                yield "result", outcome["detail"]
            return


def chat_view(config, service=None):
    """Build the chat components in the current Gradio Blocks context."""

    def resolve_service():
        return service if service is not None else get_service()

    with gr.Column(elem_id="chat-view", elem_classes="card"):
        gr.Markdown(
            "## Ask about a policy\nAnswers use only current saved policy passages and cite their sources."
            + (
                "\n\n*Temporary search: relevance and conflict checks are not connected yet.*"
                if config["retrieval"]["mode"] == "sample"
                else ""
            )
        )
        chatbot = gr.Chatbot(
            type="messages",
            show_label=False,
            height=320,
            placeholder="Ask about a deadline, exception, or policy…",
            sanitize_html=True,
            allow_tags=False,
            show_copy_button=True,
            elem_id="policy-chat",
        )
        with gr.Row():
            model = gr.Dropdown(
                choices=model_options(config),
                value=config["default_model"],
                label="Model",
                interactive=True,
                scale=3,
            )
            show_progress = gr.Checkbox(
                value=False, label="Show progress", scale=1
            )
        status_line = gr.Markdown("")
        message = gr.Textbox(
            label="Question",
            placeholder="e.g. When should I report a missed exam?",
            lines=2,
        )
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            retry = gr.Button("Retry", visible=False)
            clear = gr.Button("Clear chat")
    session_id = gr.State(value="")
    pending = gr.State(value="")

    def resolve_session_id(sid, request=None):
        if isinstance(sid, str) and sid.strip():
            return sid
        base = getattr(request, "session_hash", "") if request is not None else ""
        return (base + "-" if base else "") + uuid.uuid4().hex

    def log_error(exc):
        LOGGER.error(
            "Chat request failed",
            exc_info=(type(exc), exc, exc.__traceback__),
        )

    def submit(question, history, sid, selected_model, progress_on, request: gr.Request = None):
        question = (question or "").strip()
        sid = resolve_session_id(sid, request)
        if not question:
            gr.Warning("Enter a question first.")
            yield history, question, "", "", gr.update(), sid
            return
        history = list(history or [])
        history.append({"role": "user", "content": question})
        yield history, "", "", "", gr.update(visible=False), sid
        try:
            svc = resolve_service()
            for kind, payload in _event_stream(svc, question, sid, progress_on):
                if kind == "status":
                    yield history, "", f"*{payload}…*", "", gr.update(visible=False), sid
                elif kind == "result":
                    history = history + [
                        {"role": "assistant", "content": render_reply(payload, config)}
                    ]
                    yield history, "", "", "", gr.update(visible=False), sid
                else:
                    log_error(payload)
                    error_text = friendly_error(payload)
                    history = history + [
                        {"role": "assistant", "content": error_text}
                    ]
                    yield history, "", "", question, gr.update(visible=True), sid
        except Exception as exc:
            log_error(exc)
            history = history + [
                {"role": "assistant", "content": friendly_error(exc)}
            ]
            yield history, "", "", question, gr.update(visible=True), sid

    def retry_failed(pending_question, history, sid, selected_model, progress_on, request: gr.Request = None):
        question = (pending_question or "").strip()
        sid = resolve_session_id(sid, request)
        history = list(history or [])
        if not question:
            gr.Warning("No failed question to retry.")
            yield history, "", "", "", gr.update(visible=False), sid
            return
        if progress_on:
            yield history, "", "Retrying…", question, gr.update(visible=True), sid
        else:
            yield history, "", "", question, gr.update(visible=True), sid
        try:
            svc = resolve_service()
            for kind, payload in _event_stream(svc, question, sid, progress_on):
                if kind == "status":
                    yield history, "", f"*{payload}…*", question, gr.update(visible=True), sid
                elif kind == "result":
                    history = history + [
                        {"role": "assistant", "content": render_reply(payload, config)}
                    ]
                    yield history, "", "", "", gr.update(visible=False), sid
                else:
                    log_error(payload)
                    error_text = friendly_error(payload)
                    history = history + [
                        {"role": "assistant", "content": error_text}
                    ]
                    yield history, "", "", question, gr.update(visible=True), sid
        except Exception as exc:
            log_error(exc)
            history = history + [
                {"role": "assistant", "content": friendly_error(exc)}
            ]
            yield history, "", "", question, gr.update(visible=True), sid

    def clear_chat(sid, request: gr.Request = None):
        old_id = sid if isinstance(sid, str) and sid.strip() else None
        if old_id:
            try:
                resolve_service().clear_session(old_id)
            except Exception as exc:
                log_error(exc)
                gr.Warning("Could not clear the chat. Please try again.")
        new_id = uuid.uuid4().hex
        return [], "", "", "", new_id, gr.update(visible=False)

    def change_model(sid, selected_model, request: gr.Request = None):
        sid = resolve_session_id(sid, request)
        try:
            resolve_service().set_model(sid, selected_model)
        except Exception as exc:
            log_error(exc)
            gr.Warning("Could not select that model. Check setup and try again.")
        return sid

    submit_outputs = [chatbot, message, status_line, pending, retry, session_id]
    gr.on(
        [send.click, message.submit],
        submit,
        inputs=[message, chatbot, session_id, model, show_progress],
        outputs=submit_outputs,
        show_progress="hidden",
    )
    retry.click(
        retry_failed,
        inputs=[pending, chatbot, session_id, model, show_progress],
        outputs=submit_outputs,
        show_progress="hidden",
    )
    clear.click(
        clear_chat,
        inputs=[session_id],
        outputs=[chatbot, message, status_line, pending, session_id, retry],
        show_progress="hidden",
    )
    model.change(
        change_model,
        inputs=[session_id, model],
        outputs=[session_id],
        show_progress="hidden",
    )
    return {
        "chatbot": chatbot,
        "message": message,
        "send": send,
        "retry": retry,
        "clear": clear,
        "model": model,
        "show_progress": show_progress,
        "status": status_line,
        "session_id": session_id,
        "pending": pending,
        "on_submit": submit,
        "on_retry": retry_failed,
        "on_clear": clear_chat,
        "on_model": change_model,
    }
