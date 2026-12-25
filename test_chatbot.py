import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chatbot.config import (
    EXAMPLE_CONFIG_PATH,
    find_model,
    load_config,
    model_tags,
    resolve_model,
    validate_credentials,
)
from chatbot.errors import ConfigError, UnknownModelError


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
            ],
        )
        self.assertEqual(cfg["default_model"], "qwen3.5:9b-q4_K_M")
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
            self.assertEqual(cfg["default_model"], "qwen3.5:9b-q4_K_M")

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

    def test_credentials_validation(self):
        cfg = example_dict()
        with self.assertRaises(ConfigError) as ctx:
            validate_credentials(cfg)
        self.assertEqual(ctx.exception.code, "config_invalid")

        cfg["auth"]["student"]["password"] = "student-pass"
        cfg["auth"]["admin"]["password"] = "admin-pass"
        validate_credentials(cfg)

        empty = example_dict()
        empty["auth"]["student"]["password"] = " "
        empty["auth"]["admin"]["password"] = "admin-pass"
        with self.assertRaises(ConfigError):
            validate_credentials(empty)

        duplicate = example_dict()
        duplicate["auth"] = {
            "student": {"username": "same", "password": "a"},
            "admin": {"username": "same", "password": "b"},
        }
        with self.assertRaises(ConfigError):
            validate_credentials(duplicate)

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

    def test_model_helpers(self):
        cfg = load_config(EXAMPLE_CONFIG_PATH)
        self.assertEqual(find_model(cfg, "qwen3.5:4b")["label"], "Qwen3.5 4B")
        self.assertIsNone(find_model(cfg, "unknown"))
        self.assertEqual(resolve_model(cfg), "qwen3.5:9b-q4_K_M")
        self.assertEqual(resolve_model(cfg, "qwen3.5:2b"), "qwen3.5:2b")
        with self.assertRaises(UnknownModelError) as ctx:
            resolve_model(cfg, "unknown")
        self.assertEqual(ctx.exception.code, "unknown_model")


if __name__ == "__main__":
    unittest.main()
