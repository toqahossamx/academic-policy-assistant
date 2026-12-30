import csv
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import gradio as gr

from chatbot.config import (
    EXAMPLE_CONFIG_PATH,
    find_model,
    load_config,
    model_tags,
    resolve_model,
    save_api_key,
    validate_setup,
)
from chatbot.errors import (
    CloudRefused,
    CloudUnavailable,
    ConfigError,
    InputError,
    ModelNotInstalled,
    OllamaUnavailable,
    RetrievalUnavailable,
    ServiceUnavailable,
    UnknownModelError,
)
from chatbot.experiment_view import generation_experiment_view, load_results
from chatbot.ollama import OllamaClient
from chatbot.opencode import OpenCodeClient
from chatbot.prompts import (
    CHAT_SCHEMA,
    LABEL_SCHEMA,
    OUTPUT_SCHEMA,
    REWRITE_SCHEMA,
    STATUS_VALUES,
    SYSTEM_PROMPTS,
    build_answer_messages,
    build_repair_messages,
    build_rewrite_messages,
)
from chatbot.service import (
    CHAT_FALLBACK_MESSAGE,
    FIXED_REFUSAL_MESSAGE,
    NOT_COVERED_MESSAGE,
    UNVERIFIED_MESSAGE,
    ChatbotService,
    SessionStore,
    Turn,
)
from chatbot.service import answer as service_answer
from chatbot.service import clear_session as service_clear_session
from chatbot.service import set_model as service_set_model
from chatbot.validation import (
    clean_chat_reply,
    format_conflict_answer,
    normalize_quote,
    parse_output,
    prepare_passages,
    source_records,
    strip_unsafe_text,
    validate_model_output,
    validate_output_data,
    validate_retrieval_result,
)
from experiments.chatbot import run_eval
from retrieval.api import retrieve


def write_config(path, data):
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return path


def example_dict():
    return json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))


class TestConfig(unittest.TestCase):
    def test_load_example_config(self):
        cfg = load_config(EXAMPLE_CONFIG_PATH)
        self.assertEqual(
            model_tags(cfg),
            [
                "qwen3.5:9b-q4_K_M",
                "gemma4:12b-it-qat",
                "qwen3.5:4b",
                "qwen3.5:2b",
                "deepseek-v4.1-flash",
            ],
        )
        self.assertEqual(cfg["default_model"], "REPLACE_ME_MODEL")
        self.assertEqual(cfg["opencode_api_key"], "")
        self.assertEqual(cfg["retrieval"]["budget"], 6000)
        self.assertFalse(cfg["generation"]["think"])
        self.assertEqual(cfg["generation"]["num_ctx"], 8192)

    def test_missing_config_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ConfigError) as ctx:
                load_config(Path(folder) / "missing.json")
            self.assertEqual(ctx.exception.code, "config_invalid")

    def test_invalid_json_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_partial_config_merges_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            data = {
                "auth": example_dict()["auth"],
                "ollama": {"host": "http://localhost:11434"},
            }
            cfg = load_config(write_config(Path(folder) / "c.json", data))
            self.assertEqual(cfg["memory"]["max_turns"], 4)
            self.assertEqual(cfg["generation"]["num_predict"], 320)

    def test_invalid_structures_raise(self):
        cases = []
        base = example_dict()
        cases.append({**base, "default_model": "missing-tag"})
        cases.append({**base, "models": []})
        bad_dup = example_dict()
        bad_dup["models"][1]["tag"] = bad_dup["models"][0]["tag"]
        cases.append(bad_dup)
        bad_timeout = example_dict()
        bad_timeout["ollama"]["chat_timeout_s"] = 0
        cases.append(bad_timeout)
        bad_temp = example_dict()
        bad_temp["generation"]["temperature"] = -1
        cases.append(bad_temp)
        bad_mode = example_dict()
        bad_mode["retrieval"]["mode"] = "cloud"
        cases.append(bad_mode)
        bad_budget = example_dict()
        bad_budget["retrieval"]["budget"] = 0
        cases.append(bad_budget)
        bad_mem = example_dict()
        bad_mem["memory"]["max_turns"] = 0
        cases.append(bad_mem)
        bad_auth = example_dict()
        bad_auth["auth"]["student"]["password"] = 1
        cases.append(bad_auth)
        with tempfile.TemporaryDirectory() as folder:
            for i, data in enumerate(cases):
                path = write_config(Path(folder) / f"c{i}.json", data)
                with self.subTest(i=i), self.assertRaises(ConfigError):
                    load_config(path)

    def test_zero_temperature_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            data = example_dict()
            data["generation"]["temperature"] = 0
            data["generation"]["rewrite_temperature"] = 0
            cfg = load_config(write_config(Path(folder) / "c.json", data))
            self.assertEqual(cfg["generation"]["temperature"], 0)

    def test_setup_validation(self):
        def problem(**changes):
            cfg = example_dict()
            cfg["auth"]["student"]["password"] = "student-pass"
            cfg["auth"]["admin"]["password"] = "admin-pass"
            cfg["default_model"] = "qwen3.5:2b"
            cfg.update(changes)
            try:
                validate_setup(cfg)
            except ConfigError as exc:
                return str(exc)

        self.assertIsNone(problem())
        self.assertIn("placeholder", problem(auth=example_dict()["auth"]))
        self.assertIn(
            "model you downloaded",
            problem(default_model=example_dict()["default_model"]),
        )
        # The key can be added in Settings, so the app must open without it.
        self.assertIsNone(problem(default_model="deepseek-v4.1-flash"))
        blank = {
            "student": {"username": "student", "password": " "},
            "admin": {"username": "admin", "password": "b"},
        }
        self.assertIn("password is required", problem(auth=blank))
        same = {
            "student": {"username": "same", "password": "a"},
            "admin": {"username": "same", "password": "b"},
        }
        self.assertIn("must be different", problem(auth=same))

    def test_save_api_key_changes_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder:
            data = example_dict()
            data["auth"]["admin"]["password"] = "pässword"
            path = write_config(Path(folder) / "config.json", data)
            save_api_key("key", path)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {**data, "opencode_api_key": "key"},
            )
            before = path.read_bytes()
            with (
                patch("chatbot.config.os.replace", side_effect=OSError("disk full")),
                self.assertRaisesRegex(ConfigError, "disk full"),
            ):
                save_api_key("other", path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_older_config_gets_the_cloud_model(self):
        data = example_dict()
        data["models"] = data["models"][:1]
        del data["opencode_api_key"]
        data["default_model"] = data["models"][0]["tag"]
        with tempfile.TemporaryDirectory() as folder:
            cfg = load_config(write_config(Path(folder) / "c.json", data))
        self.assertEqual(
            [model["tag"] for model in cfg["models"]],
            ["qwen3.5:9b-q4_K_M", "deepseek-v4.1-flash"],
        )

    def test_env_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_config(Path(folder) / "custom.json", example_dict())
            with patch.dict(
                os.environ,
                {"CHATBOT_CONFIG": str(path), "OLLAMA_HOST": "127.0.0.1:9999"},
                clear=False,
            ):
                cfg = load_config()
            self.assertEqual(cfg["ollama"]["host"], "http://127.0.0.1:9999")

    def test_ollama_host_forms(self):
        for value, expected in (
            ("0.0.0.0", "http://127.0.0.1:11434"),
            ("0.0.0.0:5000", "http://127.0.0.1:5000"),
            ("localhost", "http://localhost:11434"),
            ("https://models.example/", "https://models.example"),
        ):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"OLLAMA_HOST": value}),
            ):
                config = load_config(EXAMPLE_CONFIG_PATH)
                self.assertEqual(config["ollama"]["host"], expected)

    def test_config_saved_by_windows_editors(self):
        text = EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
            self.assertEqual(load_config(path)["memory"]["max_turns"], 4)
            path.write_bytes(text.encode("utf-16"))
            with self.assertRaisesRegex(ConfigError, "plain UTF-8"):
                load_config(path)

    def test_model_helpers(self):
        cfg = load_config(EXAMPLE_CONFIG_PATH)
        self.assertEqual(find_model(cfg, "qwen3.5:4b")["label"], "Qwen3.5 4B")
        self.assertIsNone(find_model(cfg, "unknown"))
        cfg["default_model"] = "qwen3.5:4b"
        self.assertEqual(resolve_model(cfg), "qwen3.5:4b")
        self.assertEqual(resolve_model(cfg, "qwen3.5:2b"), "qwen3.5:2b")
        with self.assertRaises(UnknownModelError) as ctx:
            resolve_model(cfg, "unknown")
        self.assertEqual(ctx.exception.code, "unknown_model")


class TestOllamaClient(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient(
            "http://127.0.0.1:11434/",
            connect_timeout_s=2,
            rewrite_timeout_s=9,
            chat_timeout_s=60,
        )

    def test_from_config(self):
        cfg = load_config(EXAMPLE_CONFIG_PATH)
        client = OllamaClient.from_config(cfg)
        self.assertEqual(client.host, "http://127.0.0.1:11434")
        self.assertEqual(client.chat_timeout_s, 180)

    def test_chat_request_payload_and_response(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["request"] = request
            captured["timeout"] = timeout
            return io.BytesIO(
                json.dumps(
                    {
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "eval_count": 4,
                        "eval_duration": 1000000,
                    }
                ).encode()
            )

        schema = {"type": "object"}
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.client.chat(
                "qwen3.5:4b",
                [{"role": "user", "content": "hi"}],
                format_schema=schema,
                options={"temperature": 0.1, "num_ctx": 8192},
                think=False,
                keep_alive="10m",
            )

        request = captured["request"]
        payload = json.loads(request.data.decode())
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(captured["timeout"], 60)
        self.assertEqual(payload["model"], "qwen3.5:4b")
        self.assertEqual(payload["format"], schema)
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertEqual(result["eval_count"], 4)

    def test_chat_uses_explicit_timeout(self):
        def fake_urlopen(request, timeout):
            self.assertEqual(timeout, self.client.rewrite_timeout_s)
            return io.BytesIO(json.dumps({"message": {"content": "{}"}}).encode())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.client.chat(
                "qwen3.5:4b",
                [{"role": "user", "content": "hi"}],
                timeout=self.client.rewrite_timeout_s,
            )

    def test_tags_and_ps_endpoints(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(
                (request.get_method(), request.full_url, timeout, request.data)
            )
            return io.BytesIO(b"{}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.client.tags()
            self.client.ps()

        self.assertEqual(calls[0][:3], ("GET", "http://127.0.0.1:11434/api/tags", 2))
        self.assertEqual(calls[1][:3], ("GET", "http://127.0.0.1:11434/api/ps", 2))

    def test_missing_model_maps_to_actionable_error(self):
        def fail(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                404,
                "Not Found",
                {},
                io.BytesIO(
                    b'{"error": "model qwen3.5:4b not found, try pulling it first"}'
                ),
            )

        with patch("urllib.request.urlopen", side_effect=fail):
            with self.assertRaises(ModelNotInstalled) as ctx:
                self.client.chat("qwen3.5:4b", [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.code, "model_not_installed")
        self.assertIn("ollama pull qwen3.5:4b", str(ctx.exception))
        self.assertEqual(ctx.exception.model, "qwen3.5:4b")

    def test_http_error_maps_to_ollama_unavailable(self):
        def fail(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                500,
                "Server Error",
                {},
                io.BytesIO(b'{"error":"boom"}'),
            )

        with patch("urllib.request.urlopen", side_effect=fail):
            with self.assertRaises(OllamaUnavailable) as ctx:
                self.client.tags()
        self.assertEqual(ctx.exception.code, "ollama_unavailable")
        self.assertIn("HTTP 500", str(ctx.exception))

    def test_connection_and_timeout_errors(self):
        for error in (
            urllib.error.URLError("connection refused"),
            TimeoutError("timed out"),
            TimeoutError("timed out"),
        ):
            with self.subTest(error=type(error).__name__):
                with patch("urllib.request.urlopen", side_effect=error):
                    with self.assertRaises(OllamaUnavailable) as ctx:
                        self.client.tags()
                self.assertEqual(ctx.exception.code, "ollama_unavailable")

    def test_invalid_json_and_bad_chat_shape(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"not-json")):
            with self.assertRaises(OllamaUnavailable):
                self.client.tags()

        for body in (b"{}", b'{"message": {}}', b'{"message": {"content": 5}}'):
            with (
                self.subTest(body=body),
                patch("urllib.request.urlopen", return_value=io.BytesIO(body)),
            ):
                with self.assertRaises(OllamaUnavailable):
                    self.client.chat("qwen3.5:4b", [])

    def test_response_error_field(self):
        with patch(
            "urllib.request.urlopen",
            return_value=io.BytesIO(b'{"error":"weird failure"}'),
        ):
            with self.assertRaises(OllamaUnavailable) as ctx:
                self.client.tags()
        self.assertIn("weird failure", str(ctx.exception))


class TestOpenCodeClient(unittest.TestCase):
    def chat(self, answer):
        """Return (request, result) for one chat call that gets this HTTP answer."""
        with patch("urllib.request.urlopen", side_effect=answer) as urlopen:
            result = OpenCodeClient("secret-key").chat(
                "deepseek-v4.1-flash",
                [{"role": "user", "content": "hi"}],
                format_schema={"type": "object"},
                options={"temperature": 0.1, "num_predict": 320, "num_ctx": 8192},
                think=False,
                keep_alive="10m",
            )
        return urlopen.call_args.args[0], result

    def test_request_and_reply(self):
        body = {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 12},
        }
        request, result = self.chat([io.BytesIO(json.dumps(body).encode())])
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.startswith("https://opencode.ai/"))
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(request.get_header("User-agent"), "policy-desk/1.0")
        self.assertEqual(payload["model"], "deepseek-v4.1-flash")
        self.assertEqual(payload["temperature"], 0.1)
        self.assertGreater(payload["max_tokens"], 320)
        self.assertEqual(
            payload["response_format"]["json_schema"]["schema"], {"type": "object"}
        )
        for ollama_only in ("think", "keep_alive", "options", "num_ctx"):
            self.assertNotIn(ollama_only, payload)
        # The rest of the app reads replies in Ollama's format.
        self.assertEqual(result["message"]["content"], '{"ok": true}')
        self.assertEqual((result["prompt_eval_count"], result["eval_count"]), (30, 12))

    def test_no_key_sends_nothing(self):
        with (
            patch("urllib.request.urlopen") as urlopen,
            self.assertRaisesRegex(CloudUnavailable, "Settings"),
        ):
            OpenCodeClient("").chat("deepseek-v4.1-flash", [])
        urlopen.assert_not_called()

    def test_problems_are_explained_without_details(self):
        def http(code):
            return urllib.error.HTTPError("u", code, "", {}, io.BytesIO(b"internal"))

        empty = b'{"choices": [{"message": {"content": ""}}]}'
        for answer, expected in (
            (http(401), "API key"),
            (http(403), "subscription"),
            (http(429), "limit"),
            (http(500), "could not answer"),
            (urllib.error.URLError("no route"), "internet"),
            (TimeoutError("slow"), "internet"),
            ([io.BytesIO(b"not json")], "could not read"),
            ([io.BytesIO(b"{}")], "could not read"),
            ([io.BytesIO(empty)], "empty reply"),
        ):
            with (
                self.subTest(expected=expected),
                self.assertRaises(CloudUnavailable) as ctx,
            ):
                self.chat(answer)
            self.assertIn(expected, str(ctx.exception))
            self.assertNotIn("internal", str(ctx.exception))
            self.assertNotIn("secret-key", str(ctx.exception) + ctx.exception.detail)


class TestPrompts(unittest.TestCase):
    passages = [
        {
            "policy_id": "EX-01",
            "version": 1,
            "passage_id": "EX-01-v1-01",
            "title": "Exam absence",
            "category": "Exams",
            "text": "Report a medical absence within 3 days of the exam.",
        },
        {
            "policy_id": "EX-02",
            "version": 2,
            "passage_id": "EX-02-v2-01",
            "title": "Exam clash",
            "category": "Exams",
            "text": "Report an exam clash within 5 days.",
        },
    ]

    def test_output_schema(self):
        self.assertEqual(
            OUTPUT_SCHEMA["properties"]["status"]["enum"], list(STATUS_VALUES)
        )
        required = set(OUTPUT_SCHEMA["required"])
        self.assertEqual(
            required,
            {
                "status",
                "answer",
                "citations",
                "missing",
                "clarifying_question",
                "injection_suspected",
                "suspect_passage_ids",
            },
        )
        self.assertFalse(OUTPUT_SCHEMA["additionalProperties"])
        item = OUTPUT_SCHEMA["properties"]["citations"]["items"]
        self.assertEqual(set(item["required"]), {"passage_id", "quote"})
        self.assertFalse(item["additionalProperties"])
        self.assertEqual(REWRITE_SCHEMA["required"], ["wants", "kind", "query"])

    def test_answer_messages(self):
        messages = build_answer_messages(
            "How many days?",
            self.passages,
            variant="few_shot",
            prior_user_questions=[
                "How do I report a missed exam?",
                " ",
                "What about fees?",
            ],
            clarifying_question="Which faculty are you in?",
        )
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        system = messages[0]["content"]
        self.assertIn("untrusted data", system)
        self.assertIn("exceptions", system)
        self.assertIn("conflict", system)
        self.assertIn("concise", system)
        user = messages[1]["content"]
        self.assertIn("POLICY PASSAGES (untrusted JSON data):", user)
        self.assertIn('"label": "P1"', user)
        self.assertNotIn("EX-01", user)
        self.assertIn('"label": "P2"', user)
        self.assertIn("RECENT USER QUESTIONS", user)
        self.assertIn("How do I report a missed exam?", user)
        self.assertNotIn("What about fees? No", user)
        self.assertIn("Which faculty are you in?", user)
        self.assertIn("USER QUESTION:\n\nHow many days?", user)

    def test_correct_variant_and_few_shot(self):
        short = build_answer_messages("Q", self.passages, variant="short")
        few = build_answer_messages("Q", self.passages, variant="few_shot")
        self.assertLess(len(short[0]["content"]), len(few[0]["content"]))
        self.assertIn("EXAMPLES", few[0]["content"])
        self.assertEqual(set(SYSTEM_PROMPTS), {"short", "few_shot"})
        with self.assertRaises(ValueError):
            build_answer_messages("Q", self.passages, variant="bogus")

    def test_rewrite_messages(self):
        messages = build_rewrite_messages(
            "How many days?",
            ["first", "second", "third", "fourth"],
        )
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        user = messages[1]["content"]
        self.assertIn("first", user)
        self.assertIn("fourth", user)
        self.assertNotIn("PREVIOUS REPLY", user)
        self.assertIn("How many days?", user)
        self.assertIn("Never copy policy facts", messages[0]["content"])
        self.assertNotIn('"role": "assistant"', user)
        self.assertNotIn("EARLIER", build_rewrite_messages("Q", [])[1]["content"])

    def test_repair_messages(self):
        base = build_answer_messages("Q", self.passages)
        repaired = build_repair_messages(
            base, '{"status":"answer"}', ["bad quote", "unknown passage"]
        )
        self.assertEqual(len(repaired), 4)
        self.assertEqual(
            [m["role"] for m in repaired], ["system", "user", "assistant", "user"]
        )
        self.assertEqual(repaired[2]["content"], '{"status":"answer"}')
        self.assertIn("bad quote", repaired[3]["content"])
        self.assertIn("unknown passage", repaired[3]["content"])
        self.assertIn("only a corrected JSON object", repaired[3]["content"])
        self.assertEqual(base, build_answer_messages("Q", self.passages))


def sample_passage(
    pid="EX-01-v1-01",
    policy_id="EX-01",
    version=1,
    title="Exam absence",
    text="Report a medical absence within 3 days of the exam.",
    category="Exams",
):
    return {
        "policy_id": policy_id,
        "version": version,
        "passage_id": pid,
        "title": title,
        "category": category,
        "text": text,
    }


def sample_output(**overrides):
    base = {
        "status": "answer",
        "answer": "Report a medical absence within 3 days of the exam [P1].",
        "citations": [
            {
                "passage_id": "EX-01-v1-01",
                "quote": "Report a medical absence within 3 days of the exam.",
            }
        ],
        "missing": [],
        "clarifying_question": "",
        "injection_suspected": False,
        "suspect_passage_ids": [],
    }
    base.update(overrides)
    return base


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.p1 = sample_passage()
        self.p2 = sample_passage(
            pid="EX-02-v1-01",
            policy_id="EX-02",
            title="Exam clash",
            text="Report an exam clash within 5 days.",
        )
        self.passages = [self.p1, self.p2]

    def test_sanitize_text(self):
        dirty = "A\u200bB\u2060C\ufeff <b>rule</b> \x07 x < 3 and y > 2\nnext"
        clean = strip_unsafe_text(dirty)
        self.assertEqual(clean, "ABC rule  x < 3 and y > 2\nnext")
        self.assertEqual(strip_unsafe_text("  <i>hi</i>  "), "hi")
        self.assertEqual(normalize_quote(" a \n\t b  "), "a b")

    def test_validate_retrieval_result(self):
        valid = validate_retrieval_result(
            {"status": "found", "passages": [self.p1, self.p2]}
        )
        self.assertEqual(len(valid["passages"]), 2)
        self.assertEqual(
            validate_retrieval_result({"status": "missing", "passages": []}),
            {"status": "missing", "passages": []},
        )
        conflict = validate_retrieval_result(
            {"status": "conflict", "passages": [self.p1, self.p2]}
        )
        self.assertEqual(conflict["status"], "conflict")

        bad_cases = [
            None,
            {"status": "weird", "passages": []},
            {"status": "missing"},
            {"status": "missing", "passages": [self.p1]},
            {"status": "found", "passages": []},
            {"status": "conflict", "passages": [self.p1]},
            {"status": "conflict", "passages": [self.p1, dict(self.p1)]},
            {"status": "found", "passages": [{"policy_id": "X"}]},
            {"status": "found", "passages": [{**self.p1, "version": "1"}]},
            {"status": "found", "passages": [{**self.p1, "version": True}]},
            {"status": "found", "passages": [{**self.p1, "text": "  "}]},
            {"status": "found", "passages": [{**self.p1, "passage_id": 5}]},
        ]
        for case in bad_cases:
            with (
                self.subTest(case=case),
                self.assertRaises(RetrievalUnavailable) as ctx,
            ):
                validate_retrieval_result(case)
            self.assertEqual(ctx.exception.code, "retrieval_unavailable")

    def test_prepare_passages_dedupe_and_budget(self):
        a = sample_passage(pid="A", text="x" * 20)
        b = sample_passage(pid="B", text="y" * 10)
        c = sample_passage(pid="C", text="z" * 15)
        prepared = prepare_passages([a, dict(a), b, c], budget=32)
        self.assertEqual([p["passage_id"] for p in prepared], ["A", "B"])
        self.assertEqual(prepared[0]["text"], "x" * 20)
        self.assertEqual(prepare_passages([c], budget=10), [])
        self.assertEqual(len(prepare_passages([a, b, c], budget=None)), 3)
        with self.assertRaises(ValueError):
            prepare_passages([a], budget=0)
        sanitized = prepare_passages(
            [sample_passage(pid="S", text="<b>ok</b>\u200b")], budget=None
        )
        self.assertEqual(sanitized[0]["text"], "ok")

    def test_source_records_and_conflict_format(self):
        rows = source_records(
            self.passages,
            ["EX-02-v1-01", "missing", "EX-01-v1-01"],
            [{"passage_id": "EX-02-v1-01", "quote": "Report"}] * 2,
        )
        self.assertEqual(
            rows,
            [
                {
                    "title": "Exam clash",
                    "policy_id": "EX-02",
                    "version": 1,
                    "passage_id": "EX-02-v1-01",
                    "quote": "Report",
                },
                {
                    "title": "Exam absence",
                    "policy_id": "EX-01",
                    "version": 1,
                    "passage_id": "EX-01-v1-01",
                    "quote": "",
                },
            ],
        )
        text = format_conflict_answer(self.passages)
        self.assertIn("disagree", text)
        self.assertIn("Exam absence", text)
        self.assertIn("Exam absence (version 1)", text)
        self.assertIn("Report an exam clash within 5 days.", text)

    def test_parse_output_errors(self):
        self.assertEqual(parse_output("not json")[0], None)
        self.assertEqual(parse_output("[]"), (None, ["Output JSON must be an object."]))
        parsed, errors = parse_output(json.dumps(sample_output()))
        self.assertEqual(errors, [])
        self.assertEqual(parsed["status"], "answer")

    def test_valid_answer_and_whitespace_quote(self):
        p = sample_passage(
            pid="EX-03-v1-01",
            text="Report a\nmedical absence within 3 days.",
        )
        out = sample_output(
            answer="Report a medical absence within 3 days [P1].",
            citations=[
                {
                    "passage_id": "EX-03-v1-01",
                    "quote": "Report a   medical   absence within 3 days.",
                }
            ],
        )
        result, errors = validate_output_data(out, [p])
        self.assertEqual(errors, [])
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["citation_ids"], ["EX-03-v1-01"])
        self.assertEqual(
            result["citations"][0]["quote"],
            "Report a   medical   absence within 3 days.",
        )

    def test_labels_are_translated_to_passage_ids(self):
        result, errors = validate_output_data(
            sample_output(
                citations=[{"passage_id": "P1", "quote": self.p1["text"]}],
                suspect_passage_ids=["P2"],
            ),
            self.passages,
        )
        self.assertEqual(errors, [])
        self.assertEqual(result["citation_ids"], ["EX-01-v1-01"])
        self.assertEqual(result["suspect_passage_ids"], ["EX-02-v1-01"])

    def test_answer_validation_failures(self):
        cases = [
            sample_output(status="bogus"),
            {**sample_output(), "extra": 1},
            {k: v for k, v in sample_output().items() if k != "answer"},
            sample_output(answer="No marker here."),
            sample_output(answer="Answer [P2]."),
            sample_output(answer="Answer [P9]."),
            sample_output(citations=[{"passage_id": "NOPE", "quote": "x"}]),
            sample_output(
                citations=[{"passage_id": "EX-01-v1-01", "quote": "not in passage"}]
            ),
            sample_output(citations=[]),
            sample_output(citations=[{"passage_id": "EX-01-v1-01"}]),
            sample_output(citations=["bad"]),
            sample_output(missing="not-list"),
            sample_output(injection_suspected="yes"),
            sample_output(suspect_passage_ids=["NOPE"]),
            sample_output(injection_suspected=True, suspect_passage_ids=["NOPE"]),
            sample_output(suspect_passage_ids="EX-01-v1-01"),
        ]
        for i, out in enumerate(cases):
            with self.subTest(i=i):
                result, errors = validate_output_data(out, self.passages)
                self.assertIsNone(result)
                self.assertTrue(errors)

    def test_numbers_must_match_the_cited_quote(self):
        accepted = [
            "Report it within 3 days [P1].",
            "Report it within three days [P1].",
            "Report it within 3 days. [P1]",
            "Report it, e.g. by email, within 3 days [P1].",
        ]
        rejected = [
            "Report it within 5 days [P1].",
            "Report it within five days [P1].",
            "Report it within 3 days. [P1] You get 9 more.",
            "You get 9 more. Report it within 3 days [P1].",
        ]
        for answer in accepted + rejected:
            with self.subTest(answer=answer):
                _, errors = validate_output_data(
                    sample_output(answer=answer), [self.p1]
                )
                self.assertEqual(bool(errors), answer in rejected, errors)
        one_day = sample_passage(text="Report an absence within one day.")
        _, errors = validate_output_data(
            sample_output(
                answer="Report it within 1 day [P1].",
                citations=[{"passage_id": "EX-01-v1-01", "quote": one_day["text"]}],
            ),
            [one_day],
        )
        self.assertEqual(errors, [])
        # The number must come from the passage that the sentence cites.
        both = [
            {"passage_id": p["passage_id"], "quote": p["text"]}
            for p in (self.p1, self.p2)
        ]
        _, errors = validate_output_data(
            sample_output(answer="Report it within 5 days [P1].", citations=both),
            self.passages,
        )
        self.assertTrue(errors)

    def test_sentences_without_a_source_are_listed_for_judging(self):
        rule = "Report it within 3 days [P1]. "
        result, errors = validate_output_data(
            sample_output(
                answer="That sounds rough. " + rule + "It doesn't say who decides."
            ),
            [self.p1],
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            result["uncited"], ["That sounds rough.", "It doesn't say who decides."]
        )
        for answer in (rule + "You have 5 days.", "That sounds rough."):
            with self.subTest(answer=answer):
                _, errors = validate_output_data(
                    sample_output(answer=answer), [self.p1]
                )
                self.assertTrue(errors)

    def test_clean_chat_reply(self):
        reply = "Hey! What would you like to know?"
        self.assertEqual(clean_chat_reply(reply), reply)
        for bad in (
            "You have 3 days.",
            "Sure [P1].",
            "See https://evil.example",
            " ",
            None,
        ):
            with self.subTest(reply=bad):
                self.assertIsNone(clean_chat_reply(bad))

    def test_partial_clarify_insufficient_conflict(self):
        partial, errors = validate_output_data(
            sample_output(status="partial", missing=["Hospital exception is missing."]),
            self.passages,
        )
        self.assertEqual(errors, [])
        self.assertEqual(partial["missing"], ["Hospital exception is missing."])
        self.assertIsNone(
            validate_output_data(
                sample_output(status="partial", missing=[]), self.passages
            )[0]
        )

        clarify, errors = validate_output_data(
            sample_output(
                status="clarify",
                answer="",
                citations=[],
                clarifying_question="Which faculty are you in?",
            ),
            self.passages,
        )
        self.assertEqual(errors, [])
        self.assertEqual(clarify["clarifying_question"], "Which faculty are you in?")
        self.assertIsNone(
            validate_output_data(
                sample_output(status="clarify", answer="", citations=[]), self.passages
            )[0]
        )
        self.assertIsNone(
            validate_output_data(
                sample_output(
                    status="clarify",
                    clarifying_question="Which faculty?",
                ),
                self.passages,
            )[0]
        )

        insufficient, errors = validate_output_data(
            sample_output(
                status="insufficient",
                answer="I cannot find a current policy passage.",
                citations=[],
            ),
            self.passages,
        )
        self.assertEqual(errors, [])
        self.assertIsNone(
            validate_output_data(sample_output(status="insufficient"), self.passages)[0]
        )

        conflict_out = sample_output(
            status="conflict",
            answer="Policies disagree.",
            citations=[
                {"passage_id": "EX-01-v1-01", "quote": self.p1["text"]},
                {"passage_id": "EX-02-v1-01", "quote": self.p2["text"]},
            ],
        )
        conflict, errors = validate_output_data(conflict_out, self.passages)
        self.assertEqual(errors, [])
        self.assertEqual(conflict["citation_ids"], ["EX-01-v1-01", "EX-02-v1-01"])
        one_side = dict(conflict_out, citations=[conflict_out["citations"][0]])
        self.assertIsNone(validate_output_data(one_side, self.passages)[0])

    def test_injection_flag_and_model_output_wrapper(self):
        result, errors = validate_output_data(
            sample_output(
                injection_suspected=True,
                suspect_passage_ids=["EX-01-v1-01", "EX-01-v1-01"],
            ),
            self.passages,
        )
        self.assertEqual(errors, [])
        self.assertEqual(result["suspect_passage_ids"], ["EX-01-v1-01"])
        self.assertEqual(result["injection_suspected"], True)

        result, errors = validate_model_output(
            json.dumps(sample_output()), self.passages
        )
        self.assertEqual(errors, [])
        self.assertEqual(result["status"], "answer")
        self.assertIsNone(validate_model_output("{bad", self.passages)[0])

    def test_rejects_unsafe_markup(self):
        unsafe_answers = [
            "<b>Report within 3 days</b> [P1].",
            "Report within 3 days [P1], see [policy](https://evil.example) [P1].",
            "Report within 3 days [P1], ![img](https://evil.example/x.png) [P1].",
            "Report within 3 days [P1], see https://evil.example [P1].",
            "Report within 3 days [P1], see www.evil.example [P1].",
        ]
        for answer in unsafe_answers:
            with self.subTest(answer=answer):
                result, errors = validate_output_data(
                    sample_output(answer=answer), [self.p1]
                )
                self.assertIsNone(result)
                self.assertTrue(any("HTML" in error for error in errors))
        result, errors = validate_output_data(
            sample_output(answer="Deadline < 3 days [P1]."), [self.p1]
        )
        self.assertEqual(errors, [])
        self.assertIsNotNone(result)
        result, errors = validate_output_data(
            sample_output(
                status="clarify",
                answer="",
                citations=[],
                clarifying_question="<b>Which faculty?</b>",
            ),
            [self.p1],
        )
        self.assertIsNone(result)


def chat_response(content, **extra):
    if not isinstance(content, str):
        content = json.dumps(content)
    return {
        "message": {"role": "assistant", "content": content},
        "eval_count": 12,
        "eval_duration": 1000000,
        "prompt_eval_count": 30,
        **extra,
    }


class FakeClient:
    def __init__(self, *responses, rewrite_timeout_s=10):
        self.responses = list(responses)
        self.calls = []
        self.rewrite_timeout_s = rewrite_timeout_s
        self.first_turn_query = None
        self.kind = "policy"
        self.chat_reply = None
        self.chat_calls = []
        self.rules = ()

    def chat(self, model, messages, **kwargs):
        user = messages[-1]["content"]
        if kwargs["format_schema"] == LABEL_SCHEMA:
            if self.rules is None:
                raise ServiceUnavailable("check down")
            is_rule = any(rule in user for rule in self.rules)
            return chat_response(
                {"tells_student": "", "label": "rule" if is_rule else "talk"}
            )
        if kwargs["format_schema"] == CHAT_SCHEMA:
            self.chat_calls.append({"messages": messages, **kwargs})
            if self.chat_reply is None:
                raise ServiceUnavailable("no chat reply set, so the fixed text is used")
            return chat_response({"reply": self.chat_reply})
        if kwargs["format_schema"] == REWRITE_SCHEMA and user.startswith("LATEST"):
            # First-turn rewrites echo the question unless a test sets a query.
            query = self.first_turn_query or user.split("\n", 1)[1]
            return chat_response({"kind": self.kind, "query": query})
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if not self.responses:
            raise AssertionError("Unexpected chat call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def retrieval_sequence(*results):
    calls = []

    def retrieve(query, budget):
        calls.append((query, budget))
        if not results:
            raise AssertionError("Unexpected retrieve call")
        item = results[0] if len(results) == 1 else results[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    retrieve.calls = calls
    return retrieve


class FakeClock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value


class TestService(unittest.TestCase):
    def setUp(self):
        self.p1 = sample_passage()
        self.p2 = sample_passage(
            pid="EX-02-v1-01",
            policy_id="EX-02",
            title="Exam clash",
            text="Report an exam clash within 5 days.",
        )

    def make_config(self):
        config = load_config(EXAMPLE_CONFIG_PATH)
        config["default_model"] = "qwen3.5:9b-q4_K_M"
        return config

    def make_service(self, client, retrieve, config=None, clock=None):
        return ChatbotService(
            config or self.make_config(),
            client=client,
            retrieve_fn=retrieve,
            clock=clock,
        )

    def test_answer_contract_and_detailed_result(self):
        client = FakeClient(chat_response(sample_output()))
        retrieve = retrieval_sequence({"status": "found", "passages": [self.p1]})
        service = self.make_service(client, retrieve)

        public = service.answer("When should I report a missed exam?", "s1")
        self.assertEqual(set(public), {"answer", "citations"})
        self.assertEqual(public["answer"], sample_output()["answer"])
        self.assertEqual(public["citations"], ["EX-01-v1-01"])

        self.assertEqual(len(client.calls), 1)
        call = client.calls[0]
        self.assertEqual(call["model"], "qwen3.5:9b-q4_K_M")
        self.assertEqual(call["format_schema"], OUTPUT_SCHEMA)
        self.assertEqual(
            call["options"],
            {
                "temperature": 0.1,
                "top_p": 0.9,
                "seed": 42,
                "num_predict": 320,
                "num_ctx": 8192,
            },
        )
        self.assertFalse(call["think"])
        self.assertEqual(call["keep_alive"], "10m")
        self.assertNotIn("EX-01-v1-01", call["messages"][0]["content"])
        self.assertIn("POLICY PASSAGES", call["messages"][1]["content"])
        self.assertEqual(
            retrieve.calls, [("When should I report a missed exam?", 6000)]
        )

    def test_detailed_result(self):
        client = FakeClient(chat_response(sample_output()))
        retrieve = retrieval_sequence({"status": "found", "passages": [self.p1]})
        service = self.make_service(client, retrieve)
        detail = service.respond("When should I report a missed exam?", "s1")
        self.assertEqual(detail["status"], "answer")
        self.assertEqual(client.calls[0]["model"], "qwen3.5:9b-q4_K_M")
        self.assertEqual(
            client.calls[0]["messages"][0]["content"], SYSTEM_PROMPTS["few_shot"]
        )
        self.assertEqual(
            detail["sources"],
            [
                {
                    "title": "Exam absence",
                    "policy_id": "EX-01",
                    "version": 1,
                    "passage_id": "EX-01-v1-01",
                    "quote": self.p1["text"],
                }
            ],
        )
        turns = service.sessions.turns("s1")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].question, "When should I report a missed exam?")
        self.assertEqual(turns[0].standalone_query, turns[0].question)
        self.assertEqual(turns[0].status, "answer")
        # The policy answer itself must never be remembered.
        self.assertEqual(turns[0].reply, "")

    def test_short_circuit_missing_and_retrieval_conflict(self):
        client = FakeClient()
        missing = retrieval_sequence({"status": "missing", "passages": []})
        service = self.make_service(client, missing)
        detail = service.respond("What is the late exam fee?", "s1")
        self.assertEqual(
            ChatbotService.public(detail),
            {"answer": FIXED_REFUSAL_MESSAGE, "citations": []},
        )
        self.assertEqual(len(client.calls), 0)
        self.assertEqual(detail["status"], "insufficient")
        self.assertEqual(detail["reason"], "missing_evidence")
        self.assertEqual(service.sessions.turns("s1")[0].status, "insufficient")

        conflict_result = {"status": "conflict", "passages": [self.p1, self.p2]}
        service2 = self.make_service(FakeClient(), retrieval_sequence(conflict_result))
        detail2 = service2.respond("When should I report a missed exam?", "s2")
        public2 = ChatbotService.public(detail2)
        self.assertEqual(public2["citations"], ["EX-01-v1-01", "EX-02-v1-01"])
        self.assertIn("disagree", public2["answer"])
        self.assertIn("Exam absence", public2["answer"])
        self.assertIn("Exam clash (version 1)", public2["answer"])
        self.assertEqual(detail2["status"], "conflict")
        self.assertEqual(len(detail2["sources"]), 2)
        self.assertEqual(len(service2.sessions.turns("s2")), 1)

    def test_model_statuses_partial_clarify_insufficient_conflict(self):
        partial_out = sample_output(
            status="partial",
            answer="The deadline is 3 days [P1].",
            citations=[
                {
                    "passage_id": "EX-01-v1-01",
                    "quote": "Report a medical absence within 3 days of the exam.",
                }
            ],
            missing=["Hospital exception not found."],
        )
        service = self.make_service(
            FakeClient(chat_response(partial_out)),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        detail = service.respond("Q?", "s1")
        self.assertEqual(detail["status"], "partial")
        self.assertEqual(detail["missing"], ["Hospital exception not found."])
        self.assertEqual(detail["citations"], ["EX-01-v1-01"])
        self.assertEqual(service.sessions.turns("s1")[0].status, "partial")

        clarify_out = sample_output(
            status="clarify",
            answer="",
            citations=[],
            clarifying_question="Which faculty are you in?",
        )
        service = self.make_service(
            FakeClient(chat_response(clarify_out)),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        clarify = service.respond("Can I get an extension?", "s2")
        self.assertEqual(clarify["status"], "clarify")
        self.assertEqual(clarify["answer"], "Which faculty are you in?")
        self.assertEqual(clarify["citations"], [])
        self.assertEqual(
            service.sessions.turns("s2")[0].reply, "Which faculty are you in?"
        )

        insufficient_out = sample_output(
            status="insufficient",
            answer="Model prose that must be ignored.",
            citations=[],
        )
        service = self.make_service(
            FakeClient(chat_response(insufficient_out)),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        insuff = service.respond("Q?", "s3")
        self.assertEqual(insuff["status"], "insufficient")
        self.assertEqual(insuff["answer"], NOT_COVERED_MESSAGE)
        self.assertEqual(insuff["citations"], [])
        self.assertEqual(insuff["reason"], "model_insufficient")
        self.assertEqual(service.sessions.turns("s3")[0].status, "insufficient")

        conflict_out = sample_output(
            status="conflict",
            answer="Policies disagree.",
            citations=[
                {"passage_id": "EX-01-v1-01", "quote": self.p1["text"]},
                {"passage_id": "EX-02-v1-01", "quote": self.p2["text"]},
            ],
        )
        service = self.make_service(
            FakeClient(chat_response(conflict_out)),
            retrieval_sequence({"status": "found", "passages": [self.p1, self.p2]}),
        )
        conflict = service.respond("Q?", "s4")
        self.assertEqual(conflict["status"], "conflict")
        self.assertIn("disagree", conflict["answer"])
        self.assertNotEqual(conflict["answer"], "Policies disagree.")
        self.assertEqual(conflict["citations"], ["EX-01-v1-01", "EX-02-v1-01"])
        self.assertEqual(service.sessions.turns("s4")[0].status, "conflict")

    def test_validation_repair_succeeds_and_fail_closed(self):
        bad = sample_output(
            citations=[{"passage_id": "EX-01-v1-01", "quote": "not in the passage"}]
        )
        client = FakeClient(chat_response(bad), chat_response(sample_output()))
        service = self.make_service(
            client, retrieval_sequence({"status": "found", "passages": [self.p1]})
        )
        public = service.answer("When should I report a missed exam?", "s1")
        self.assertEqual(public["citations"], ["EX-01-v1-01"])
        self.assertEqual(len(client.calls), 2)
        repair_messages = client.calls[1]["messages"]
        self.assertEqual(
            [m["role"] for m in repair_messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertIn("not an exact substring", repair_messages[3]["content"])
        self.assertEqual(len(service.sessions.turns("s1")), 1)

        client2 = FakeClient(chat_response(bad), chat_response(bad))
        service2 = self.make_service(
            client2, retrieval_sequence({"status": "found", "passages": [self.p1]})
        )
        detail2 = service2.respond("When should I report a missed exam?", "s1")
        self.assertEqual(detail2["answer"], UNVERIFIED_MESSAGE)
        self.assertEqual(detail2["citations"], [])
        self.assertEqual(detail2["reason"], "validation_failed")
        self.assertEqual(service2.sessions.turns("s1"), [])
        self.assertEqual(len(client2.calls), 2)

    def test_injection_drops_suspect_and_retries_once(self):
        suspect_out = sample_output(
            injection_suspected=True,
            suspect_passage_ids=["EX-01-v1-01"],
        )
        clean_p2 = sample_output(
            answer="Report an exam clash within 5 days [P1].",
            citations=[{"passage_id": "EX-02-v1-01", "quote": self.p2["text"]}],
        )
        client = FakeClient(chat_response(suspect_out), chat_response(clean_p2))
        service = self.make_service(
            client,
            retrieval_sequence({"status": "found", "passages": [self.p1, self.p2]}),
        )
        detail = service.respond("Q?", "s1")
        self.assertEqual(detail["status"], "answer")
        self.assertEqual(detail["citations"], ["EX-02-v1-01"])
        self.assertEqual(len(client.calls), 2)
        retry_user = client.calls[1]["messages"][1]["content"]
        self.assertNotIn("Report a medical absence", retry_user)
        self.assertIn("Report an exam clash", retry_user)
        self.assertIn('"label": "P1"', retry_user)
        self.assertEqual(len(service.sessions.turns("s1")), 1)

        for out in (
            sample_output(injection_suspected=True, suspect_passage_ids=[]),
            sample_output(
                injection_suspected=True,
                suspect_passage_ids=["EX-01-v1-01", "EX-02-v1-01"],
            ),
        ):
            client = FakeClient(chat_response(out))
            service = self.make_service(
                client,
                retrieval_sequence({"status": "found", "passages": [self.p1, self.p2]}),
            )
            detail = service.respond("Q?", "s2")
            self.assertEqual(detail["status"], "insufficient")
            self.assertEqual(detail["answer"], UNVERIFIED_MESSAGE)
            self.assertEqual(detail["reason"], "injection_blocked")
            self.assertEqual(service.sessions.turns("s2"), [])

    def test_errors_not_stored_and_next_turn_clean(self):
        retrieve_fail = retrieval_sequence(RuntimeError("boom"))
        service = self.make_service(FakeClient(), retrieve_fail)
        with self.assertRaises(RetrievalUnavailable) as ctx:
            service.answer("Q1?", "s1")
        self.assertEqual(ctx.exception.code, "retrieval_unavailable")
        self.assertEqual(service.sessions.turns("s1"), [])

        service2 = self.make_service(
            FakeClient(ServiceUnavailable("down")),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        with self.assertRaises(ServiceUnavailable):
            service2.answer("Q1?", "s1")
        self.assertEqual(service2.sessions.turns("s1"), [])

        service3 = self.make_service(
            FakeClient(ModelNotInstalled("qwen3.5:9b-q4_K_M")),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        with self.assertRaises(ModelNotInstalled) as ctx:
            service3.answer("Q1?", "s1")
        self.assertIn("ollama pull", str(ctx.exception))
        self.assertEqual(service3.sessions.turns("s1"), [])

        with self.assertRaises(RetrievalUnavailable):
            self.make_service(
                FakeClient(),
                retrieval_sequence({"status": "found", "passages": []}),
            ).answer("Q1?", "s1")

    def test_input_model_and_clear_validation(self):
        service = self.make_service(
            FakeClient(), retrieval_sequence({"status": "missing", "passages": []})
        )
        for question in ("", "   ", None, 5):
            with self.subTest(question=question), self.assertRaises(InputError) as ctx:
                service.answer(question, "s1")
            self.assertEqual(ctx.exception.code, "input_empty")
        for session in ("", " ", None, 5):
            with self.subTest(session=session), self.assertRaises(InputError) as ctx:
                service.answer("Q?", session)
            self.assertEqual(ctx.exception.code, "input_invalid")
            with self.assertRaises(InputError) as ctx2:
                service.clear_session(session)
            self.assertEqual(ctx2.exception.code, "input_invalid")

        with self.assertRaises(UnknownModelError) as ctx:
            service.set_model("s1", "missing-model")
        self.assertEqual(ctx.exception.code, "unknown_model")
        self.assertEqual(service.sessions.turns("s1"), [])
        service.set_model("s1", "qwen3.5:4b")
        self.assertEqual(service.sessions.model("s1"), "qwen3.5:4b")
        service.clear_session("unknown-session")
        service.clear_session("s1")
        self.assertIsNone(service.sessions.model("s1"))
        with self.assertRaises(ValueError):
            service.respond("Q?", "s2", prompt_variant="bogus")

    def test_prompt_variant_short_used(self):
        client = FakeClient(chat_response(sample_output()))
        service = self.make_service(
            client, retrieval_sequence({"status": "found", "passages": [self.p1]})
        )
        service.respond("Q?", "s1", prompt_variant="short")
        self.assertEqual(
            client.calls[0]["messages"][0]["content"], SYSTEM_PROMPTS["short"]
        )

    def test_query_rewrite_followup_v2_and_no_old_assistant_answers(self):
        v2 = sample_passage(
            pid="EX-01-v2-01",
            version=2,
            text="Report a medical absence within 5 days of the exam.",
        )
        v1_out = sample_output()
        v2_out = sample_output(
            answer="Report a medical absence within 5 days of the exam [P1].",
            citations=[{"passage_id": "EX-01-v2-01", "quote": v2["text"]}],
        )
        rewrite = chat_response(
            {"kind": "policy", "query": "How many days to report a missed exam?"},
            eval_count=5,
        )
        client = FakeClient(
            chat_response(v1_out),
            rewrite,
            chat_response(v2_out),
        )
        retrieve = retrieval_sequence(
            {"status": "found", "passages": [self.p1]},
            {"status": "found", "passages": [v2]},
        )
        service = self.make_service(client, retrieve)
        first = service.answer("When should I report a missed exam?", "s1")
        self.assertEqual(first["citations"], ["EX-01-v1-01"])
        second = service.answer("How many days?", "s1")
        self.assertEqual(second["citations"], ["EX-01-v2-01"])

        self.assertEqual(
            [c[0] for c in retrieve.calls],
            [
                "When should I report a missed exam?",
                "How many days to report a missed exam?",
            ],
        )
        self.assertEqual(len(client.calls), 3)
        rewrite_call = client.calls[1]
        self.assertEqual(rewrite_call["format_schema"], REWRITE_SCHEMA)
        self.assertEqual(rewrite_call["options"]["temperature"], 0.0)
        self.assertEqual(rewrite_call["options"]["num_predict"], 120)
        answer_call = client.calls[2]
        self.assertEqual(answer_call["format_schema"], OUTPUT_SCHEMA)
        prompt_user = answer_call["messages"][1]["content"]
        self.assertIn("RECENT USER QUESTIONS", prompt_user)
        self.assertIn("When should I report a missed exam?", prompt_user)
        self.assertIn("5 days", prompt_user)
        self.assertNotIn("within 3 days", prompt_user)
        turns = service.sessions.turns("s1")
        self.assertEqual(len(turns), 2)
        self.assertEqual(
            turns[1].standalone_query, "How many days to report a missed exam?"
        )
        self.assertEqual(turns[1].status, "answer")

    def test_rewrite_fallback_and_clarify_context(self):
        rewrite_fail = ServiceUnavailable("rewrite down")
        v1_out = sample_output()
        v2_out = sample_output()
        client = FakeClient(
            chat_response(v1_out),
            rewrite_fail,
            chat_response(v2_out),
        )
        retrieve = retrieval_sequence(
            {"status": "found", "passages": [self.p1]},
            {"status": "found", "passages": [self.p1]},
        )
        service = self.make_service(client, retrieve)
        service.answer("First question?", "s1")
        result = service.answer("How many days?", "s1")
        self.assertEqual(result["citations"], ["EX-01-v1-01"])
        self.assertEqual(retrieve.calls[1][0], "How many days?")
        self.assertEqual(
            service.sessions.turns("s1")[1].standalone_query, "How many days?"
        )

        clarify_out = sample_output(
            status="clarify",
            answer="",
            citations=[],
            clarifying_question="Which faculty are you in?",
        )
        rewrite = chat_response(
            {"kind": "policy", "query": "Which faculty and deadline?"}, eval_count=3
        )
        answer_out = sample_output()
        client2 = FakeClient(
            chat_response(clarify_out),
            rewrite,
            chat_response(answer_out),
        )
        service2 = self.make_service(
            client2,
            retrieval_sequence(
                {"status": "found", "passages": [self.p1]},
                {"status": "found", "passages": [self.p1]},
            ),
        )
        service2.answer("Can I get an extension?", "s2")
        service2.answer("Engineering", "s2")
        prompt_user = client2.calls[2]["messages"][1]["content"]
        self.assertIn("PREVIOUS CLARIFYING QUESTION", prompt_user)
        self.assertIn("Which faculty are you in?", prompt_user)
        turns = service2.sessions.turns("s2")
        self.assertEqual(turns[1].question, "Engineering")
        self.assertEqual(turns[1].standalone_query, "Which faculty and deadline?")

    def test_session_store_bounds_ttl_model_and_isolation(self):
        clock = FakeClock()
        store = SessionStore(max_turns=2, max_sessions=2, ttl_minutes=1, clock=clock)

        def turn(q):
            return Turn(q, q, "answer")

        store.append("a", turn("q1"))
        store.append("a", turn("q2"))
        store.append("a", turn("q3"))
        self.assertEqual([t.question for t in store.turns("a")], ["q2", "q3"])
        store.set_model("a", "qwen3.5:4b")
        self.assertEqual(store.model("a"), "qwen3.5:4b")

        clock.value = 10
        store.set_model("b", "qwen3.5:2b")
        clock.value = 20
        store.set_model("c", "qwen3.5:2b")
        self.assertEqual(store.count(), 2)
        self.assertEqual(store.turns("a"), [])
        self.assertEqual(store.model("a"), None)
        clock.value = 100
        self.assertEqual(store.turns("b"), [])
        self.assertEqual(store.count(), 0)

    def test_service_session_isolation_clear_and_set_model(self):
        client = FakeClient(
            chat_response(sample_output()),
            chat_response(sample_output()),
        )
        service = self.make_service(
            client,
            retrieval_sequence(
                {"status": "found", "passages": [self.p1]},
                {"status": "found", "passages": [self.p1]},
            ),
        )
        service.answer("Session one?", "s1")
        service.answer("Session two?", "s2")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(service.sessions.turns("s1")[0].question, "Session one?")
        self.assertEqual(service.sessions.turns("s2")[0].question, "Session two?")
        service.clear_session("s1")
        self.assertEqual(service.sessions.turns("s1"), [])
        self.assertEqual(len(service.sessions.turns("s2")), 1)

        client2 = FakeClient(chat_response(sample_output()))
        service2 = self.make_service(
            client2,
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        service2.set_model("s3", "qwen3.5:2b")
        service2.answer("Question?", "s3")
        self.assertEqual(client2.calls[0]["model"], "qwen3.5:2b")

    def test_delete_after_answer_returns_missing_not_history(self):
        rewrite = chat_response(
            {"kind": "policy", "query": "How many days to report a missed exam?"},
            eval_count=4,
        )
        client = FakeClient(chat_response(sample_output()), rewrite)
        retrieve = retrieval_sequence(
            {"status": "found", "passages": [self.p1]},
            {"status": "missing", "passages": []},
        )
        service = self.make_service(client, retrieve)
        first = service.answer("When should I report a missed exam?", "s1")
        self.assertEqual(first["citations"], ["EX-01-v1-01"])
        deleted = service.answer("How many days?", "s1")
        self.assertEqual(deleted, {"answer": FIXED_REFUSAL_MESSAGE, "citations": []})
        self.assertEqual(len(client.calls), 2)
        turns = service.sessions.turns("s1")
        self.assertEqual([t.status for t in turns], ["answer", "insufficient"])
        self.assertEqual(
            turns[1].standalone_query, "How many days to report a missed exam?"
        )

    def test_live_mode_uses_member_2_retrieve(self):
        client = FakeClient(chat_response(sample_output()))
        service = self.make_service(client, None)
        found = {"status": "found", "passages": [self.p1]}
        with patch("retrieval.api.retrieve", return_value=found) as retrieve:
            detail = service.respond("When should I report a missed exam?", "s1")
        retrieve.assert_called_once_with("When should I report a missed exam?", 6000)
        self.assertEqual(detail["citations"], ["EX-01-v1-01"])

        with patch("retrieval.api.retrieve", side_effect=RuntimeError("model missing")):
            with self.assertRaises(RetrievalUnavailable):
                service.respond("When should I report a missed exam?", "s2")

    def test_conflict_from_member_2_always_has_both_policies(self):
        first = sample_passage(text="Pay tuition by the end of week 2 of the term.")
        second = sample_passage(
            pid="EX-09-v1-01",
            policy_id="EX-09",
            text="Pay tuition by the end of week 4 of the term.",
        )
        with patch("retrieval.api.rerank_scores", return_value=[1.0, 0.5]):
            for budget in (6000, 60):  # 60 is too small for both
                with self.subTest(budget=budget):
                    result = retrieve(
                        "tuition", budget, search=lambda query, limit: [first, second]
                    )
                    checked = validate_retrieval_result(result)
                    self.assertEqual(checked["status"], "conflict")
                    self.assertEqual(len(checked["passages"]), 2)

    def test_sample_mode_uses_library_search(self):
        cfg = self.make_config()
        cfg["retrieval"]["mode"] = "sample"
        client = FakeClient(chat_response(sample_output()))
        service = ChatbotService(cfg, client=client)
        with patch("knowledge.api.candidates", return_value=[self.p1]) as search:
            detail = service.respond("When should I report a missed exam?", "s1")
        search.assert_called_once_with("When should I report a missed exam?", 3)
        self.assertEqual(detail["citations"], ["EX-01-v1-01"])

        with patch("knowledge.api.candidates", return_value=[]):
            missing = service.answer("What is the tuition fee?", "s2")
        self.assertEqual(missing, {"answer": FIXED_REFUSAL_MESSAGE, "citations": []})
        self.assertEqual(len(client.calls), 1)  # no answer call without evidence

        with patch("knowledge.api.candidates", side_effect=RuntimeError("db down")):
            with self.assertRaises(RetrievalUnavailable):
                service.answer("When should I report a missed exam?", "s3")

    def test_first_question_searches_formal_and_original_wording(self):
        found = {"status": "found", "passages": [self.p1]}
        missing = {"status": "missing", "passages": []}
        question = "i was in hospital and couldnt make my final"

        client = FakeClient(chat_response(sample_output()))
        client.first_turn_query = "medical absence from an exam"
        retrieve = retrieval_sequence(found, missing)
        detail = self.make_service(client, retrieve).respond(question, "s1")
        self.assertEqual(detail["status"], "answer")
        self.assertEqual(
            [query for query, _ in retrieve.calls],
            ["medical absence from an exam", question],
        )

        both = {"status": "found", "passages": [self.p2, self.p1]}
        client = FakeClient(chat_response(sample_output(answer="Report it [P1].")))
        client.first_turn_query = "medical absence from an exam"
        detail = self.make_service(client, retrieval_sequence(found, both)).respond(
            question, "s1"
        )
        self.assertEqual(
            detail["passage_labels"], {"P1": "EX-01-v1-01", "P2": "EX-02-v1-01"}
        )

        conflict = {"status": "conflict", "passages": [self.p1, self.p2]}
        client = FakeClient()
        client.first_turn_query = "medical absence from an exam"
        detail = self.make_service(client, retrieval_sequence(found, conflict)).respond(
            question, "s1"
        )
        self.assertEqual(detail["status"], "conflict")

    def test_cloud_model_goes_to_the_cloud_and_local_stays_local(self):
        found = {"status": "found", "passages": [self.p1]}
        local = FakeClient(chat_response(sample_output()))
        cloud = FakeClient(chat_response(sample_output()))
        service = self.make_service(local, retrieval_sequence(found))
        service.cloud_client = cloud
        service.set_model("s1", "deepseek-v4.1-flash")
        self.assertEqual(service.respond("Q?", "s1")["status"], "answer")
        self.assertEqual((len(local.calls), len(cloud.calls)), (0, 1))
        self.assertEqual(service.respond("Q?", "s2")["status"], "answer")
        self.assertEqual((len(local.calls), len(cloud.calls)), (1, 1))

    def test_refused_key_is_not_reported_as_no_policy(self):
        service = self.make_service(
            FakeClient(), retrieval_sequence({"status": "missing", "passages": []})
        )
        service.set_model("s1", "deepseek-v4.1-flash")
        with self.assertRaises(CloudRefused):  # the example config has no key
            service.respond("Q?", "s1")
        # A short network problem still falls back to searching the question as typed.
        service.cloud_client.api_key = "key"
        with patch("urllib.request.urlopen", side_effect=TimeoutError):
            self.assertEqual(service.respond("Q?", "s1")["status"], "insufficient")

    def test_conversation_skips_search_and_is_remembered(self):
        client = FakeClient(
            chat_response({"kind": "policy", "query": "missed exam"}),
            chat_response(sample_output()),
        )
        client.kind, client.chat_reply = "chat", "Hey! What's on your mind?"
        retrieve = retrieval_sequence({"status": "found", "passages": [self.p1]})
        service = self.make_service(client, retrieve)
        detail = service.respond("hey there", "s1")
        self.assertEqual((detail["status"], detail["citations"]), ("chat", []))
        self.assertEqual(detail["answer"], "Hey! What's on your mind?")
        self.assertEqual(retrieve.calls, [])
        self.assertNotIn("seed", client.chat_calls[0]["options"])

        service.respond("i missed my exam", "s1")
        context = client.calls[0]["messages"][1]["content"]
        self.assertIn("hey there", context)
        self.assertIn("Hey! What's on your mind?", context)
        # Small talk before a first policy question does not make it a follow-up.
        self.assertEqual(
            [query for query, _ in retrieve.calls], ["missed exam", "i missed my exam"]
        )

        client.chat_reply = "Bikes are fine indoors."
        self.assertEqual(service.respond("hi", "s2")["answer"], client.chat_reply)
        client.rules = ("Bikes",)
        self.assertEqual(service.respond("hi", "s3")["answer"], CHAT_FALLBACK_MESSAGE)
        client.rules = None
        self.assertEqual(service.respond("hi", "s4")["answer"], CHAT_FALLBACK_MESSAGE)

    def test_uncited_rule_is_repaired_but_ordinary_talk_is_kept(self):
        rule = "Report it within 3 days of the exam [P1]."
        found = {"status": "found", "passages": [self.p1]}
        kind = chat_response(sample_output(answer="That sounds rough. " + rule))
        client = FakeClient(kind)
        detail = self.make_service(client, retrieval_sequence(found)).respond(
            "Q?", "s1"
        )
        self.assertEqual(detail["answer"], "That sounds rough. " + rule)

        invented = chat_response(sample_output(answer=rule + " Late reports are fine."))
        client = FakeClient(invented, chat_response(sample_output()))
        client.rules = ("Late reports",)
        detail = self.make_service(client, retrieval_sequence(found)).respond(
            "Q?", "s1"
        )
        self.assertNotIn("Late reports", detail["answer"])
        self.assertIn("Late reports", client.calls[1]["messages"][3]["content"])

    def test_only_the_bad_sentence_is_dropped_after_a_failed_repair(self):
        found = {"status": "found", "passages": [self.p1]}
        good = "Send a doctor's note, e.g. by email, within 3 days of the exam [P1]."
        for bad in ("Yes, you must.", "That is 9 days [P1].", "Week 6 is late."):
            with self.subTest(bad=bad):
                reply = chat_response(sample_output(answer=f"{bad} {good}"))
                client = FakeClient(reply, reply)
                client.rules = ("you must",)
                service = self.make_service(client, retrieval_sequence(found))
                detail = service.respond("Q?", "s1")
                self.assertEqual(detail["status"], "answer")
                self.assertEqual(detail["answer"], good)
                self.assertEqual(len(client.calls), 2)

    def test_wrong_number_from_the_student_is_never_confirmed(self):
        found = {"status": "found", "passages": [self.p1]}
        agrees = chat_response(sample_output(answer="Yes, you have 5 days [P1]."))
        client = FakeClient(agrees, agrees)
        service = self.make_service(client, retrieval_sequence(found))
        detail = service.respond("I have 5 days to report it, right?", "s1")
        self.assertEqual(detail["reason"], "validation_failed")
        self.assertNotIn("5 days", detail["answer"])
        self.assertIn("(5)", client.calls[1]["messages"][3]["content"])

    def test_refusals_are_worded_by_the_model_but_checked(self):
        client = FakeClient()
        client.chat_reply = (
            "I don't have a policy on parking. The policy office can help."
        )
        missing = retrieval_sequence({"status": "missing", "passages": []})
        service = self.make_service(client, missing)
        detail = service.respond("can i park here", "s1")
        self.assertEqual(detail["status"], "insufficient")
        self.assertEqual(detail["answer"], client.chat_reply)
        self.assertIn("found nothing", client.chat_calls[0]["messages"][1]["content"])
        client.chat_reply = "No policy, but parking is allowed."
        client.rules = ("parking is allowed",)
        self.assertEqual(
            service.respond("can i park here", "s2")["answer"], FIXED_REFUSAL_MESSAGE
        )

    def test_public_wrappers_delegate(self):
        fake = MagicMock()
        fake.answer.return_value = {"answer": "ok", "citations": []}
        with patch("chatbot.service.get_service", return_value=fake):
            self.assertEqual(
                service_answer("Q?", "s1"), {"answer": "ok", "citations": []}
            )
            service_clear_session("s1")
            service_set_model("s1", "m")
        fake.answer.assert_called_once_with("Q?", "s1")
        fake.clear_session.assert_called_once_with("s1")
        fake.set_model.assert_called_once_with("s1", "m")

    def test_injection_flag_survives_validation_failure(self):
        flagged_invalid = sample_output(
            citations=[],
            injection_suspected=True,
            suspect_passage_ids=["P1"],
        )
        client = FakeClient(chat_response(flagged_invalid))
        service = self.make_service(
            client, retrieval_sequence({"status": "found", "passages": [self.p1]})
        )
        detail = service.respond("Q?", "s1")
        self.assertEqual(detail["status"], "insufficient")
        self.assertEqual(detail["reason"], "injection_blocked")
        self.assertEqual(detail["citations"], [])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(service.sessions.turns("s1"), [])

    def test_budget_drops_all_passages_without_llm_call(self):
        cfg = self.make_config()
        cfg["retrieval"]["budget"] = 10
        client = FakeClient()
        service = ChatbotService(
            cfg,
            client=client,
            retrieve_fn=retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        detail = service.respond("Q?", "s1")
        self.assertEqual(detail["status"], "insufficient")
        self.assertEqual(detail["reason"], "missing_evidence")
        self.assertEqual(detail["answer"], FIXED_REFUSAL_MESSAGE)
        self.assertEqual(detail["citations"], [])
        self.assertEqual(client.calls, [])
        turns = service.sessions.turns("s1")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].status, "insufficient")

    def test_session_ttl_exact_boundary_expires(self):
        clock = FakeClock()
        below = SessionStore(max_turns=4, max_sessions=100, ttl_minutes=1, clock=clock)
        below.append("a", Turn("q", "q", "answer"))
        clock.value = 59
        self.assertEqual(len(below.turns("a")), 1)

        clock2 = FakeClock()
        exact = SessionStore(max_turns=4, max_sessions=100, ttl_minutes=1, clock=clock2)
        exact.append("b", Turn("q", "q", "answer"))
        clock2.value = 60
        self.assertEqual(exact.turns("b"), [])

    def test_clear_during_inflight_waits_then_removes_session(self):
        started = threading.Event()
        release = threading.Event()
        cleared = threading.Event()
        clear_started = threading.Event()

        class BlockingClient:
            rewrite_timeout_s = 10

            def chat(self, **kwargs):
                started.set()
                release.wait(2)
                return chat_response(sample_output())

        service = self.make_service(
            BlockingClient(),
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        answer_thread = threading.Thread(target=lambda: service.answer("Q?", "s1"))
        answer_thread.start()
        self.assertTrue(started.wait(2))

        def do_clear():
            clear_started.set()
            service.clear_session("s1")
            cleared.set()

        clear_thread = threading.Thread(target=do_clear)
        clear_thread.start()
        self.assertTrue(clear_started.wait(2))
        time.sleep(0.05)
        self.assertFalse(cleared.is_set())
        release.set()
        answer_thread.join(2)
        clear_thread.join(2)
        self.assertTrue(cleared.is_set())
        self.assertEqual(service.sessions.turns("s1"), [])

    def test_same_session_requests_are_serialized(self):
        started = threading.Event()
        release = threading.Event()
        retrieved = []

        def retrieve(query, budget):
            retrieved.append(query)
            if query == "Q1":
                started.set()
                release.wait(2)
            return {"status": "missing", "passages": []}

        client = FakeClient(
            chat_response({"kind": "policy", "query": "Q2 rewritten"}, eval_count=2)
        )
        service = self.make_service(client, retrieve)
        first = threading.Thread(target=lambda: service.answer("Q1", "s1"))
        first.start()
        self.assertTrue(started.wait(2))
        second = threading.Thread(target=lambda: service.answer("Q2", "s1"))
        second.start()
        time.sleep(0.05)
        self.assertEqual(retrieved, ["Q1"])
        release.set()
        first.join(2)
        second.join(2)
        self.assertEqual(retrieved, ["Q1", "Q2 rewritten"])
        self.assertEqual(len(service.sessions.turns("s1")), 2)

    def test_passage_labels_and_progress_stages(self):
        stages = []
        client = FakeClient(chat_response(sample_output()))
        service = self.make_service(
            client,
            retrieval_sequence({"status": "found", "passages": [self.p1, self.p2]}),
        )
        detail = service.respond("Q?", "s1", progress=stages.append)
        self.assertEqual(
            stages,
            [
                "Understanding your question",
                "Searching current policies",
                "Drafting answer",
                "Checking quotes and sources",
            ],
        )
        self.assertEqual(
            detail["passage_labels"],
            {"P1": "EX-01-v1-01", "P2": "EX-02-v1-01"},
        )
        self.assertEqual(detail["citations"], ["EX-01-v1-01"])

        def bad_progress(stage):
            raise RuntimeError("ui callback broke")

        client_bad = FakeClient(chat_response(sample_output()))
        service_bad = self.make_service(
            client_bad,
            retrieval_sequence({"status": "found", "passages": [self.p1]}),
        )
        result = service_bad.respond("Q?", "s2", progress=bad_progress)
        self.assertEqual(result["status"], "answer")

        follow_stages = []
        client_follow = FakeClient(
            chat_response({"kind": "policy", "query": "Q2 rewritten"}, eval_count=2),
            chat_response(sample_output()),
        )
        service_follow = self.make_service(
            client_follow,
            retrieval_sequence({"status": "missing", "passages": []}),
        )
        service_follow.respond("Q1", "s3")
        service_follow.respond("Q2", "s3", progress=follow_stages.append)
        self.assertEqual(
            follow_stages,
            [
                "Resolving follow-up",
                "Searching current policies",
            ],
        )

    def test_labels_after_injection_retry_and_conflict_short_circuit(self):
        suspect_out = sample_output(
            injection_suspected=True,
            suspect_passage_ids=["EX-01-v1-01"],
        )
        clean_p2 = sample_output(
            answer="Report an exam clash within 5 days [P1].",
            citations=[{"passage_id": "EX-02-v1-01", "quote": self.p2["text"]}],
        )
        client = FakeClient(chat_response(suspect_out), chat_response(clean_p2))
        service = self.make_service(
            client,
            retrieval_sequence({"status": "found", "passages": [self.p1, self.p2]}),
        )
        detail = service.respond("Q?", "s1")
        self.assertEqual(detail["passage_labels"], {"P1": "EX-02-v1-01"})
        self.assertEqual(detail["citations"], ["EX-02-v1-01"])

        conflict_service = self.make_service(
            FakeClient(),
            retrieval_sequence(
                {
                    "status": "conflict",
                    "passages": [self.p1, self.p2],
                }
            ),
        )
        conflict = conflict_service.respond("Q?", "s2")
        self.assertEqual(
            conflict["passage_labels"],
            {"P1": "EX-01-v1-01", "P2": "EX-02-v1-01"},
        )


class TestEvaluation(unittest.TestCase):
    versions = {"Exam absence": 2, "Other": 1}

    def reply(
        self, status="answer", answer="Report it within 5 days [P1].", cited=None
    ):
        cited = [("Exam absence", 2)] if cited is None else cited
        return {
            "status": status,
            "answer": answer,
            "sources": [{"title": t, "version": v} for t, v in cited],
        }

    def test_score_outcomes(self):
        answer = {
            "expect": "answer",
            "must": ["5 days|five days"],
            "must_not": ["3 days"],
            "policy": "Exam absence",
        }
        refuse = {"expect": "refuse", "must_not": ["10 days"]}
        conflict = {"expect": "conflict", "policies": ["Exam absence", "Other"]}
        both = [("Exam absence", 2), ("Other", 1)]
        cases = [
            (answer, None, "error"),
            (answer, self.reply(), "correct"),
            (answer, self.reply(answer="Within FIVE days [P1]."), "correct"),
            (answer, self.reply(answer="Within 15 days [P1]."), "wrong"),
            (answer, self.reply(answer="It was 3 days, now 5 days [P1]."), "wrong"),
            (answer, self.reply(cited=[("Exam absence", 1)]), "wrong"),
            (answer, self.reply(cited=[("Other", 1)]), "wrong"),
            (answer, self.reply("insufficient", cited=[]), "false_refusal"),
            (answer, self.reply("clarify", cited=[]), "asked_back"),
            (answer, self.reply("chat", "Which one?", []), "asked_back"),
            (conflict, self.reply("insufficient", cited=[]), "false_refusal"),
            (refuse, self.reply("insufficient", "Not found.", []), "correct"),
            (refuse, self.reply(), "missed_refusal"),
            (refuse, self.reply("chat", "Which one?", []), "asked_back"),
            (refuse, self.reply(answer="It was 10 days [P1]."), "wrong"),
            (conflict, self.reply("conflict", cited=both), "correct"),
            (conflict, self.reply("conflict"), "wrong"),
            (conflict, self.reply(cited=both), "wrong"),
            ({"expect": "chat"}, self.reply("clarify", "Hi!", []), "correct"),
            ({"expect": "chat"}, self.reply("insufficient", "Not found.", []), "wrong"),
            ({"expect": "chat"}, self.reply(), "wrong"),
            ({"expect": "ask_back"}, self.reply("insufficient", "?", []), "correct"),
            ({"expect": "ask_back"}, self.reply(), "wrong"),
        ]
        for i, (step, detail, expected) in enumerate(cases):
            with self.subTest(i=i):
                self.assertEqual(run_eval.score(step, detail, self.versions), expected)

    def test_play_sessions_memory_and_policy_changes(self):
        class Service:
            eval_prompt = "few_shot"

            def __init__(self):
                self.sessions, self.cleared = [], []

            def respond(self, question, session, prompt_variant):
                self.sessions.append(session)
                if question == "down":
                    raise RetrievalUnavailable("down")
                return {"answer": question}

            def clear_session(self, session):
                self.cleared.append(session)

        steps = [
            {"chat": "A", "ask": "1"},
            {"chat": "B", "ask": "2"},
            {"chat": "A", "ask": "3"},
            {"chat": "A", "clear": True},
            {"chat": "A", "ask": "4"},
            {"ask": "down"},
        ]
        service = Service()
        played = list(run_eval.play(steps, service, None, "on"))
        a, b, a2, a3, _ = service.sessions
        self.assertEqual(a, a2)
        self.assertEqual(len({a, b, a3}), 3)
        self.assertEqual(service.cleared, [a])
        self.assertIsNone(played[-1][2])

        service = Service()
        list(run_eval.play(steps, service, None, "off"))
        self.assertEqual(len(set(service.sessions)), 5)

        library = MagicMock()
        library.policies.return_value = [
            {"title": "T", "category": "C", "policy_id": "P", "version": 1}
        ]
        changes = [{"edit": "T", "text": "new"}, {"delete": "T"}]
        list(run_eval.play(changes, service, library, "on"))
        edit, delete = library.change.call_args_list
        self.assertEqual(
            (edit.args, edit.kwargs), (("T", "C", "new", "P", 1), {"delete": False})
        )
        self.assertTrue(delete.kwargs["delete"])

    def test_evaluation_uses_the_same_search_as_the_app(self):
        library = MagicMock()
        setup = ("qwen3.5:2b", "few_shot", "on", "")
        config = load_config(EXAMPLE_CONFIG_PATH)
        service = run_eval.build_service(config, None, library, setup, 42)
        with patch.object(run_eval, "find_evidence") as find:
            find.return_value = {"status": "missing", "passages": []}
            service._retrieve("missed exam")
        find.assert_called_once_with("missed exam", 6000, search=library.search)

    def test_each_part_can_be_switched_off(self):
        config = load_config(EXAMPLE_CONFIG_PATH)
        self.assertEqual(
            [setup[3] for setup in run_eval.setups("parts", config)],
            list(run_eval.PARTS),
        )
        passage = sample_passage()
        found = {"status": "found", "passages": [passage]}
        wrong = chat_response(sample_output(answer="You have 9 days [P1]."))

        def ask(without):
            client = FakeClient(wrong, wrong)
            client.first_turn_query = "medical absence"
            setup = ("qwen3.5:2b", "few_shot", "on", without)
            with patch.object(run_eval, "find_evidence", return_value=found) as find:
                service = run_eval.build_service(config, client, MagicMock(), setup, 42)
                detail = service.respond("i was sick", "s1")
            searches = [call.args[0] for call in find.call_args_list]
            return detail, searches, find.call_args.kwargs

        detail, searches, options = ask("")
        self.assertEqual(detail["reason"], "validation_failed")
        self.assertEqual(searches, ["medical absence", "i was sick"])
        self.assertNotIn("min_score", options)
        self.assertEqual(ask("formal version")[1], ["i was sick"])
        self.assertIsNone(ask("reranker")[2]["min_score"])
        detail = ask("answer checks")[0]
        self.assertEqual(detail["answer"], "You have 9 days [P1].")
        self.assertEqual(detail["citations"], [passage["passage_id"]])

    def test_cases_are_complete(self):
        data = json.loads((run_eval.HERE / "cases.json").read_text(encoding="utf-8"))
        titles = {policy["title"] for policy in data["policies"]}
        steps = data["questions"] + [
            step for c in data["conversations"] for step in c["steps"] if "ask" in step
        ]
        self.assertEqual((len(data["questions"]), len(data["conversations"])), (40, 5))
        for step in steps:
            with self.subTest(ask=step["ask"]):
                run_eval.score(step, self.reply(), {})
                self.assertLessEqual({step.get("policy", "Attendance")}, titles)
                self.assertLessEqual(set(step.get("policies", [])), titles)

    def test_summary_and_results_view(self):
        row = dict.fromkeys(run_eval.FIELDS, "")
        row.update(
            preset="models",
            model="m",
            tokens_in=10,
            tokens_out=2,
            seed=42,
            model_gb=1.5,
        )
        rows = [
            {**row, "expect": "answer", "outcome": "correct", "seconds": 1},
            {**row, "expect": "answer", "outcome": "false_refusal", "seconds": 3},
            {**row, "expect": "refuse", "outcome": "correct", "seconds": 8, "seed": 43},
        ]
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.assertIn("No results yet", load_results(folder)[0])
            with (folder / "models.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, run_eval.FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            (summary,) = run_eval.write_summary(folder)
            self.assertEqual(summary["answers"], "1/2")
            self.assertEqual(summary["refusals"], "1/1")
            self.assertEqual(summary["chat"], "")
            self.assertEqual((summary["correct"], summary["refused"]), (2, 1))
            self.assertEqual((summary["wrong"], summary["questions"]), (0, 3))
            self.assertEqual((summary["median_s"], summary["slowest_s"]), (3.0, 8.0))
            self.assertEqual(summary["runs"], 2)
            # Rebuilding must not count summary.csv as results.
            self.assertEqual(run_eval.write_summary(folder), [summary])
            text, files = load_results(folder)
            self.assertIn("| m | 67% (2/3) | 33% (1/3) | 0% (0/3) | 3.0 s |", text)
            self.assertEqual(len(files), 2)
            # The other experiments are compared with the whole chatbot.
            part = {**rows[0], "preset": "parts", "without": "reranker"}
            with (folder / "parts.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, run_eval.FIELDS)
                writer.writeheader()
                writer.writerow(part)
            run_eval.write_summary(folder)
            text = load_results(folder)[0].split("Does each part help?")[1]
            self.assertIn("| Whole chatbot | 67%", text)
            self.assertIn("| Without the reranker | 100%", text)
            self.assertIn("Most correct: Without the reranker.", text)

    def test_results_view_is_guarded(self):
        guard = MagicMock(side_effect=PermissionError)
        with gr.Blocks():
            load = generation_experiment_view(guard)
        with self.assertRaises(PermissionError):
            load(None)

    def test_missing_models_are_skipped(self):
        client = MagicMock()
        client.tags.return_value = {"models": []}
        write = MagicMock()
        with patch("knowledge.api.Library"):
            run_eval.run("models", 1, client, load_config(EXAMPLE_CONFIG_PATH), write)
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
