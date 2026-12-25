import unittest

import gradio as gr

from chatbot.chat_view import (
    _event_stream,
    chat_view,
    friendly_error,
    model_options,
    render_reply,
)
from chatbot.config import EXAMPLE_CONFIG_PATH, load_config
from chatbot.errors import ModelNotInstalled, ServiceUnavailable


class TestChatViewHelpers(unittest.TestCase):
    def setUp(self):
        self.config = load_config(EXAMPLE_CONFIG_PATH)

    def test_model_options(self):
        options = model_options(self.config)
        self.assertEqual(len(options), 4)
        self.assertEqual(options[0][1], "qwen3.5:9b-q4_K_M")
        self.assertIn("Qwen3.5 9B", options[0][0])

    def test_render_reply_out_of_order_sources_and_partial(self):
        detail = {
            "status": "answer",
            "answer": "Rule one [P2]. Rule two [P1].",
            "citations": ["EX-02-v1-01", "EX-01-v2-01"],
            "sources": [
                {
                    "title": "Exam clash",
                    "policy_id": "EX-02",
                    "version": 1,
                    "passage_id": "EX-02-v1-01",
                },
                {
                    "title": "Exam absence",
                    "policy_id": "EX-01",
                    "version": 2,
                    "passage_id": "EX-01-v2-01",
                },
            ],
            "passage_labels": {"P1": "EX-01-v2-01", "P2": "EX-02-v1-01"},
            "model": "qwen3.5:9b-q4_K_M",
            "missing": [],
        }
        text = render_reply(detail, self.config)
        self.assertIn("Rule one [P2]. Rule two [P1].", text)
        self.assertIn("> [P2] **Exam clash**, version 1 (passage EX-02-v1-01)", text)
        self.assertIn("> [P1] **Exam absence**, version 2 (passage EX-01-v2-01)", text)
        self.assertIn("*Answered by Qwen3.5 9B*", text)
        self.assertNotIn("<script", text)

        partial = dict(
            detail,
            status="partial",
            missing=["Hospital exception not found."],
        )
        text = render_reply(partial, self.config)
        self.assertIn("**Missing:** Hospital exception not found.", text)

        missing = {
            "status": "insufficient",
            "answer": "No rule.",
            "citations": [],
            "sources": [],
            "passage_labels": {},
            "model": None,
            "missing": [],
        }
        text = render_reply(missing, self.config)
        self.assertEqual(text, "No rule.")

    def test_render_escapes_source_metadata(self):
        detail = {
            "status": "answer",
            "answer": "Answer [P1].",
            "citations": ["P1"],
            "sources": [
                {
                    "title": "[bad](https://evil.example)",
                    "policy_id": "P1",
                    "version": 1,
                    "passage_id": "P<1>",
                }
            ],
            "passage_labels": {"P1": "P<1>"},
            "model": "qwen3.5:4b",
            "missing": [],
        }
        text = render_reply(detail, self.config)
        self.assertIn("\\[bad\\](https://evil.example)", text)
        self.assertIn("P\\<1\\>", text)

    def test_friendly_error(self):
        missing = friendly_error(ModelNotInstalled("qwen3.5:4b"))
        self.assertIn("ollama pull qwen3.5:4b", missing)
        self.assertIn("Retry", missing)
        service = friendly_error(ServiceUnavailable("internal detail"))
        self.assertNotIn("internal detail", service)
        self.assertIn("temporarily unavailable", service)
        other = friendly_error(RuntimeError("boom"))
        self.assertNotIn("boom", other)
        self.assertIn("Something went wrong", other)

    def test_event_stream_sync_and_progress(self):
        class SyncService:
            def respond(self, question, session_id, progress=None):
                return {"answer": "ok"}

        events = list(_event_stream(SyncService(), "Q", "s", False))
        self.assertEqual(events, [("result", {"answer": "ok"})])

        class ProgressService:
            def respond(self, question, session_id, progress=None):
                if progress:
                    progress("Searching current policies")
                    progress("Checking quotes and sources")
                return {"answer": "progress ok"}

        events = list(_event_stream(ProgressService(), "Q", "s", True))
        self.assertEqual(
            events,
            [
                ("status", "Searching current policies"),
                ("status", "Checking quotes and sources"),
                ("result", {"answer": "progress ok"}),
            ],
        )

        class FailingService:
            def respond(self, question, session_id, progress=None):
                raise ServiceUnavailable("down")

        events = list(_event_stream(FailingService(), "Q", "s", True))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], ServiceUnavailable)

    def test_chat_view_builds(self):
        class FakeService:
            pass

        with gr.Blocks():
            components = chat_view(self.config, service=FakeService())
        self.assertEqual(
            set(components),
            {
                "chatbot",
                "message",
                "retry",
                "clear",
                "model",
                "show_progress",
                "status",
                "session_id",
                "pending",
                "on_submit",
                "on_example",
                "on_retry",
                "on_clear",
            },
        )
        self.assertIsInstance(components["chatbot"], gr.Chatbot)
        self.assertIsInstance(components["model"], gr.Dropdown)
        # Gradio sends on Enter only when the box starts at one line.
        self.assertEqual(components["message"].lines, 1)
        self.assertTrue(components["message"].submit_btn)

    def test_callbacks_submit_retry_clear_and_model(self):
        detail = {
            "status": "answer",
            "answer": "Report within 3 days [P1].",
            "citations": ["EX-01-v1-01"],
            "sources": [
                {
                    "title": "Exam absence",
                    "policy_id": "EX-01",
                    "version": 1,
                    "passage_id": "EX-01-v1-01",
                }
            ],
            "passage_labels": {"P1": "EX-01-v1-01"},
            "model": "qwen3.5:9b-q4_K_M",
            "missing": [],
        }

        class FakeService:
            def __init__(self, fail=False, progress_events=False):
                self.fail = fail
                self.progress_events = progress_events
                self.cleared = []
                self.models = []

            def respond(self, question, session_id, progress=None):
                if progress and self.progress_events:
                    progress("Searching current policies")
                if self.fail:
                    raise ServiceUnavailable("down")
                return detail

            def clear_session(self, session_id):
                self.cleared.append(session_id)

            def set_model(self, session_id, model):
                self.models.append((session_id, model))

        service = FakeService()
        with gr.Blocks():
            components = chat_view(self.config, service=service)
        submitted = list(
            components["on_submit"](
                "When should I report?", [], "sid-1", "qwen3.5:9b-q4_K_M", False
            )
        )
        final_history = submitted[-1][0]
        self.assertEqual(final_history[0]["role"], "user")
        self.assertEqual(final_history[1]["role"], "assistant")
        self.assertIn("Report within 3 days [P1].", final_history[1]["content"])
        self.assertIn("[P1] **Exam absence**", final_history[1]["content"])
        self.assertEqual(submitted[-1][1], "")
        self.assertEqual(submitted[-1][3], "")
        self.assertFalse(submitted[-1][4].get("visible", True))

        event = type("Event", (), {"value": {"text": "Can I drop a course?"}})()
        example = list(
            components["on_example"](event, [], "sid-1", "qwen3.5:9b-q4_K_M", False)
        )
        self.assertEqual(example[-1][0][0]["content"], "Can I drop a course?")
        self.assertEqual(len(example[-1][0]), 2)

        retry_events = list(
            components["on_retry"](
                "Retry me?", [], "sid-1", "qwen3.5:9b-q4_K_M", False
            )
        )
        self.assertEqual(len(retry_events[-1][0]), 1)
        self.assertEqual(retry_events[-1][0][0]["role"], "assistant")
        self.assertEqual(retry_events[-1][3], "")

        failing = FakeService(fail=True)
        with gr.Blocks():
            fail_components = chat_view(self.config, service=failing)
        failed = list(
            fail_components["on_submit"](
                "Broken?", [], "sid-2", "qwen3.5:9b-q4_K_M", False
            )
        )
        self.assertIn("temporarily unavailable", failed[-1][0][-1]["content"])
        self.assertEqual(failed[-1][3], "Broken?")
        self.assertTrue(failed[-1][4].get("visible"))

        progress_service = FakeService(progress_events=True)
        with gr.Blocks():
            progress_components = chat_view(self.config, service=progress_service)
        progress_events = list(
            progress_components["on_submit"](
                "Progress?", [], "sid-3", "qwen3.5:9b-q4_K_M", True
            )
        )
        statuses = [event[2] for event in progress_events if event[2]]
        self.assertTrue(any("Searching current policies" in s for s in statuses))
        self.assertEqual(progress_events[-1][2], "")

        cleared = components["on_clear"]("sid-1")
        self.assertEqual(service.cleared, ["sid-1"])
        self.assertEqual(cleared[0], [])
        self.assertEqual(cleared[3], "")
        self.assertNotEqual(cleared[4], "sid-1")
        self.assertFalse(cleared[5].get("visible", True))

        service.models.clear()
        for handler in ("on_submit", "on_retry"):
            list(components[handler]("Again?", [], cleared[4], "qwen3.5:4b", False))
        self.assertEqual(service.models, [(cleared[4], "qwen3.5:4b")] * 2)


if __name__ == "__main__":
    unittest.main()
