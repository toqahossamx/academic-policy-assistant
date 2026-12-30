import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import gradio as gr

import app
from chatbot.config import EXAMPLE_CONFIG_PATH, load_config
from chatbot.errors import ConfigError


def example_config():
    return load_config(EXAMPLE_CONFIG_PATH)


def request(username):
    return type("Req", (), {"username": username})()


class TestAppHelpers(unittest.TestCase):
    def test_runtime_config_requires_finished_settings(self):
        with self.assertRaises(ConfigError):
            app.runtime_config(EXAMPLE_CONFIG_PATH)
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.json"
            with self.assertRaises(ConfigError):
                app.runtime_config(missing)
            config = example_config()
            config["auth"]["student"]["password"] = "student-secret"
            config["auth"]["admin"]["password"] = "admin-secret"
            config["default_model"] = "qwen3.5:2b"
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            loaded = app.runtime_config(path)
            self.assertEqual(loaded["default_model"], "qwen3.5:2b")

    def test_load_layout_config_falls_back_to_example(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.json"
            config = app.load_layout_config(missing)
            self.assertEqual(len(config["models"]), 5)

    def test_auth_entries(self):
        config = example_config()
        config["auth"]["student"]["password"] = "sp"
        config["auth"]["admin"]["password"] = "ap"
        self.assertEqual(
            app.auth_entries(config),
            [("student", "sp"), ("admin", "ap")],
        )

    def test_role_flags_and_admin_guard(self):
        config = example_config()
        self.assertEqual(
            app.role_flags(config, request("student")),
            (True, False, False, False, False),
        )
        self.assertEqual(
            app.role_flags(config, request("admin")), (True, True, True, True, True)
        )
        self.assertEqual(
            app.role_flags(config, request("other")),
            (False, False, False, False, False),
        )
        self.assertEqual(
            app.role_flags(config, None), (False, False, False, False, False)
        )
        student_badge = app.profile_badge(config, request("student"))
        self.assertIn("Student", student_badge)
        self.assertIn("student", student_badge)
        self.assertIn('class="avatar"', student_badge)
        admin_badge = app.profile_badge(config, request("admin"))
        self.assertIn("Admin", admin_badge)
        self.assertEqual(app.profile_badge(config, request("other")), "")
        self.assertEqual(app.profile_badge(config, None), "")
        config["auth"]["student"]["username"] = "<b>evil</b>"
        escaped = app.profile_badge(config, request("<b>evil</b>"))
        self.assertNotIn("<b>evil</b>", escaped)
        self.assertIn("&lt;b&gt;evil&lt;/b&gt;", escaped)
        self.assertTrue(app.is_admin_request(request("admin"), "admin"))
        self.assertFalse(app.is_admin_request(request("student"), "admin"))
        self.assertFalse(app.is_admin_request(None, "admin"))
        app.require_admin(request("admin"), "admin")
        for bad in (request("student"), request("other"), None):
            with self.assertRaises(gr.Error):
                app.require_admin(bad, "admin")

    def test_policy_list_loads_before_the_search_box_has_a_value(self):
        library = MagicMock()
        library.policies.return_value = [
            {
                "policy_id": "P-1",
                "title": "Exam absence",
                "category": "Exams",
                "version": 1,
                "text": "Report it.",
                "active": 1,
                "created": "2026-12-26",
            }
        ]
        with patch("app.library", return_value=library), gr.Blocks():
            load, _, _ = app.admin_view("admin")
        self.assertEqual(load(None, request("admin"))[0], "## Policies (1)")

    def test_every_staff_tool_checks_for_the_admin(self):
        """Hidden tabs are not protection: any signed-in user can call the server."""
        public = {"submit", "submit_example", "retry_failed", "clear_chat"}
        public |= {"reset", "role_update"}  # these check the account themselves
        built = app.build(example_config())
        for block_fn in built.fns.values():
            name = getattr(block_fn.fn, "__name__", None)
            if block_fn.fn is None or name in public:
                continue
            with self.subTest(tool=name):
                parameters = inspect.signature(block_fn.fn).parameters
                self.assertIn("request", parameters)
                blanks = [""] * (len(parameters) - 1)
                with self.assertRaisesRegex(gr.Error, "Admin access required"):
                    result = block_fn.fn(*blanks, request=request("student"))
                    if inspect.isgenerator(result):
                        next(result)

    def test_admin_adds_and_removes_the_cloud_key(self):
        config = example_config()
        config["default_model"] = "qwen3.5:2b"
        service = MagicMock()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            tools = {
                getattr(block_fn.fn, "__name__", ""): block_fn.fn
                for block_fn in app.build(config).fns.values()
            }
            admin = request("admin")
            with (
                patch.dict("os.environ", {"CHATBOT_CONFIG": str(path)}),
                patch("chatbot.chat_view.get_service", return_value=service),
            ):
                for bad in ("", "  ", "two words", "key\nX-Other: 1", "kéy"):
                    with self.subTest(bad=bad), self.assertRaises(gr.Error):
                        tools["save_key"](bad, request=admin)
                self.assertEqual(load_config(path)["opencode_api_key"], "")

                shown = tools["save_key"](" secret-key ", request=admin)
                self.assertEqual(load_config(path)["opencode_api_key"], "secret-key")
                self.assertEqual(service.cloud_client.api_key, "secret-key")
                self.assertNotIn("secret-key", str(shown))
                self.assertIn("••••", shown[1])
                self.assertEqual(tools["role_update"](admin)[-1], shown[1])
                self.assertEqual(tools["role_update"](request("student"))[-1], "")
                # A page opened later offers the cloud model too.
                self.assertIn(
                    "deepseek-v4.1-flash", str(tools["role_update"](request("student")))
                )

                shown = tools["remove_key"](request=admin)
                self.assertEqual(load_config(path)["opencode_api_key"], "")
                self.assertEqual(service.cloud_client.api_key, "")
                self.assertNotIn("deepseek", str(shown))

    def test_build_returns_blocks(self):
        with patch("chatbot.chat_view.get_service", return_value=MagicMock()):
            built = app.build(example_config())
        self.assertIsInstance(built, gr.Blocks)

    def test_main_explains_setup_when_config_is_missing_or_unfinished(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = str(Path(folder) / "config.json")
            unfinished = str(EXAMPLE_CONFIG_PATH)
            for path, problem in (
                (missing, "not found"),
                (unfinished, "example placeholder"),
            ):
                with (
                    self.subTest(path=path),
                    patch.dict("os.environ", {"CHATBOT_CONFIG": path}),
                    patch("app.build") as build,
                    self.assertRaises(SystemExit) as stopped,
                ):
                    app.main()
                message = str(stopped.exception)
                self.assertIn(problem, message)
                self.assertIn("chatbot/config.json", message)
                build.assert_not_called()

    def test_main_launches_authenticated_app_with_valid_config(self):
        config = example_config()
        config["auth"]["student"]["password"] = "sp"
        config["auth"]["admin"]["password"] = "ap"
        built = MagicMock()
        with (
            patch("app.runtime_config", return_value=config),
            patch("app.build", return_value=built),
        ):
            app.main()
        built.launch.assert_called_once_with(
            server_name="127.0.0.1",
            share=False,
            show_error=False,
            auth=[("student", "sp"), ("admin", "ap")],
            auth_message="Sign in with your student or admin account to open Policy Desk.",
        )


if __name__ == "__main__":
    unittest.main()
