import threading
import unittest

import gradio as gr

from chatbot.chat_view import (
    _event_stream,
    chat_view,
    friendly_error,
    key_status,
    model_options,
    render_reply,
)
from chatbot.config import EXAMPLE_CONFIG_PATH, load_config
from chatbot.errors import CloudUnavailable, ModelNotInstalled, ServiceUnavailable


class TestChatViewHelpers(unittest.TestCase):
    def setUp(self):
        self.config = load_config(EXAMPLE_CONFIG_PATH)

    def test_model_options(self):
        options = model_options(self.config)
        self.assertEqual(len(options), 4)
        self.assertEqual(options[0][1], "qwen3.5:9b-q4_K_M")
        self.assertIn("Qwen3.5 9B", options[0][0])
        # Without a key, a cloud model could only fail.
        self.config["opencode_api_key"] = "key"
        self.assertEqual(model_options(self.config)[4][1], "deepseek-v4.1-flash")
        # The default is always listed, so the app can open before a key is added.
        self.config.update(opencode_api_key="", default_model="deepseek-v4.1-flash")
        self.assertEqual(model_options(self.config)[4][1], "deepseek-v4.1-flash")

    def test_key_status_shows_only_the_ending(self):
        self.assertIn("none", key_status(self.config))
        for key, ending in (("sk-abcdefgh1234", "1234"), ("short", "")):
            self.config["opencode_api_key"] = key
            self.assertEqual(
                key_status(self.config), f"**Active key:** `••••••••{ending}`"
            )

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
        detail["sources"][0]["quote"] = "Report a clash."
        text = render_reply(detail)
        # Numbered in the order the sources are listed, whatever the passage labels were.
        self.assertIn("Rule one [1]. Rule two [2].", text)
        self.assertIn("> [1] **Exam clash**, version 1\n> Report a clash.", text)
        self.assertIn("> [2] **Exam absence**, version 2", text)
        self.assertNotIn("[P", text)
        self.assertNotIn("<script", text)

        one = dict(detail, answer="Rule two [P1].", sources=detail["sources"][1:])
        self.assertTrue(render_reply(one).startswith("Rule two.\n\n> **Exam absence**"))

        partial = dict(detail, status="partial", missing=["Hospital exception."])
        self.assertIn(
            "*Not covered by the policy: Hospital exception.*", render_reply(partial)
        )

        conflict = dict(detail, status="conflict", answer="They disagree.")
        self.assertEqual(render_reply(conflict), "They disagree.")
        self.assertEqual(render_reply({"status": "chat", "answer": "Hey!"}), "Hey!")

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
        detail["sources"][0]["quote"] = "Do <b>this</b>"
        text = render_reply(detail)
        self.assertIn("\\[bad\\](https://evil.example)", text)
        self.assertIn("Do \\<b\\>this", text)

    def test_friendly_error(self):
        missing = friendly_error(ModelNotInstalled("qwen3.5:4b"))
        self.assertIn("ollama pull qwen3.5:4b", missing)
        self.assertIn("Retry", missing)
        service = friendly_error(ServiceUnavailable("internal detail"))
        self.assertNotIn("internal detail", service)
        self.assertIn("temporarily unavailable", service)
        cloud = friendly_error(CloudUnavailable("Check the key.", detail="HTTP 401"))
        self.assertEqual(cloud, "Check the key.")
        other = friendly_error(RuntimeError("boom"))
        self.assertNotIn("boom", other)
        self.assertIn("Something went wrong", other)

    def test_event_stream(self):
        class ProgressService:
            def respond(self, question, session_id, progress=None):
                if progress:
                    progress("Searching current policies")
                    progress("Checking quotes and sources")
                return {"answer": "progress ok"}

        events = list(_event_stream(ProgressService(), "Q", "s"))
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

        events = list(_event_stream(FailingService(), "Q", "s"))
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
                self.forgot = threading.Event()
                self.models = []

            def respond(self, question, session_id, progress=None):
                if progress and self.progress_events:
                    progress("Searching current policies")
                if self.fail:
                    raise ServiceUnavailable("down")
                return detail

            def clear_session(self, session_id):
                self.cleared.append(session_id)
                self.forgot.set()

            def set_model(self, session_id, model):
                self.models.append((session_id, model))

        service = FakeService()
        with gr.Blocks():
            components = chat_view(self.config, service=service)
        tag = "qwen3.5:9b-q4_K_M"
        submitted = list(
            components["on_submit"]("When should I report?", [], "sid-1", tag)
        )
        self.assertEqual(submitted[0][0][-1]["role"], "user")
        final_history = submitted[-1][0]
        self.assertEqual([m["role"] for m in final_history], ["user", "assistant"])
        self.assertIn("Report within 3 days.", final_history[1]["content"])
        self.assertIn("**Exam absence**", final_history[1]["content"])
        self.assertEqual(submitted[-1][1:3], ("", ""))
        self.assertFalse(submitted[-1][3].get("visible", True))

        empty = list(components["on_submit"]("  ", [], "sid-1", tag))
        self.assertEqual(empty[-1][0], [])

        event = type("Event", (), {"value": {"text": "Can I drop a course?"}})()
        example = list(components["on_example"](event, [], "sid-1", tag))
        self.assertEqual(example[-1][0][0]["content"], "Can I drop a course?")
        self.assertEqual(len(example[-1][0]), 2)

        failing = FakeService(fail=True)
        with gr.Blocks():
            fail_components = chat_view(self.config, service=failing)
        failed = list(fail_components["on_submit"]("Broken?", [], "sid-2", tag))
        self.assertIn("temporarily unavailable", failed[-1][0][-1]["content"])
        self.assertEqual(failed[-1][2], "Broken?")
        self.assertTrue(failed[-1][3].get("visible"))

        # Retrying replaces the error message with the answer.
        retried = list(components["on_retry"]("Broken?", failed[-1][0], "sid-2", tag))
        self.assertEqual([m["role"] for m in retried[-1][0]], ["user", "assistant"])
        self.assertIn("Report within 3 days.", retried[-1][0][1]["content"])
        self.assertEqual(retried[-1][2], "")

        slow = FakeService(progress_events=True)
        with gr.Blocks():
            slow_components = chat_view(self.config, service=slow)
        bubbles = [
            event[0][-1]["content"]
            for event in slow_components["on_submit"]("Progress?", [], "sid-3", tag)
        ]
        self.assertIn("*Searching current policies…*", bubbles)
        self.assertNotIn("Searching", bubbles[-1])

        cleared = components["on_clear"]("sid-1")
        self.assertTrue(service.forgot.wait(2))
        self.assertEqual(service.cleared, ["sid-1"])
        self.assertEqual(cleared[:3], ([], "", ""))
        self.assertFalse(cleared[3].get("visible", True))
        self.assertNotIn(cleared[4], ("", "sid-1"))

        service.models.clear()
        for handler in ("on_submit", "on_retry"):
            list(components[handler]("Again?", [], cleared[4], "qwen3.5:4b"))
        self.assertEqual(service.models, [(cleared[4], "qwen3.5:4b")] * 2)


if __name__ == "__main__":
    unittest.main()
