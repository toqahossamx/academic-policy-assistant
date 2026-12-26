import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr

from chatbot.config import EXAMPLE_CONFIG_PATH, load_config
from chatbot.errors import (
    ConfigError,
    OllamaUnavailable,
    ServiceUnavailable,
    UnknownModelError,
)
from chatbot.onboarding import (
    _stream_download,
    build_config_from_wizard,
    build_setup_app,
    detect_hardware,
    download_precheck,
    format_model_choices,
    format_profile_summary,
    iter_pull_model,
    model_choices,
    nvidia_smi_path,
    ollama_binary_path,
    ollama_status,
    parse_nvidia_smi,
    platform_help,
    recommend_model,
    run_nvidia_smi,
    save_default_model,
    system_check_view,
    write_config_file,
)


def make_config():
    return load_config(EXAMPLE_CONFIG_PATH)


def profile(vram=None, ram=32.0, disk=50.0):
    return {
        "os": "Linux",
        "cpu_count": 8,
        "ram_total_gb": ram,
        "ram_available_gb": ram / 2,
        "disk_free_gb": disk,
        "gpus": (
            []
            if vram is None
            else [{"name": "Test GPU", "vram_total_gb": vram, "vram_free_gb": vram}]
        ),
        "gpu_detection": "nvidia" if vram is not None else "unknown",
    }


class TestOnboardingDetection(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        text = (
            "NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227, 11620\n"
            "Other GPU, 8192, 4096\n"
            "bad line\n"
            "No Mem, N/A, N/A\n"
        )
        gpus = parse_nvidia_smi(text)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 5070 Ti Laptop GPU")
        self.assertAlmostEqual(gpus[0]["vram_total_gb"], 11.94, places=2)
        self.assertAlmostEqual(gpus[0]["vram_free_gb"], 11.35, places=2)
        self.assertEqual(gpus[1]["vram_total_gb"], 8.0)

    def test_nvidia_smi_path(self):
        self.assertEqual(
            nvidia_smi_path("Linux", which=lambda name: "/usr/bin/nvidia-smi"),
            "/usr/bin/nvidia-smi",
        )
        with patch.dict(os.environ, {"WINDIR": r"C:\Windows"}, clear=False):
            result = nvidia_smi_path(
                "Windows",
                which=lambda name: None,
                exists=lambda path: path.endswith("nvidia-smi.exe"),
            )
        self.assertIn("System32", result)
        self.assertIsNone(
            nvidia_smi_path("Linux", which=lambda name: None, exists=lambda p: False)
        )

    def test_run_nvidia_smi(self):
        calls = {}

        def runner(command, **kwargs):
            calls["command"] = command
            calls["kwargs"] = kwargs
            return SimpleNamespace(
                returncode=0,
                stdout="NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227, 11620\n",
            )

        gpus = run_nvidia_smi("/usr/bin/nvidia-smi", runner=runner, system="Linux")
        self.assertEqual(len(gpus), 1)
        self.assertEqual(calls["command"][0], "/usr/bin/nvidia-smi")
        self.assertEqual(
            calls["command"][1:],
            [
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
        )
        self.assertEqual(calls["kwargs"]["timeout"], 5)
        self.assertNotIn("shell", calls["kwargs"])
        self.assertNotIn("creationflags", calls["kwargs"])

        def failing_runner(command, **kwargs):
            raise OSError("no nvidia")

        self.assertEqual(run_nvidia_smi("/x", runner=failing_runner), [])

    def test_detect_hardware_profile(self):
        with tempfile.TemporaryDirectory():
            disk = SimpleNamespace(free=50 * 1024**3)
            with (
                patch("chatbot.onboarding.platform.system", return_value="Linux"),
                patch("chatbot.onboarding.platform.release", return_value="6.0"),
                patch("chatbot.onboarding.platform.machine", return_value="x86_64"),
                patch("chatbot.onboarding.psutil.cpu_count", return_value=8),
                patch(
                    "chatbot.onboarding.psutil.virtual_memory",
                    return_value=SimpleNamespace(
                        total=32 * 1024**3, available=20 * 1024**3
                    ),
                ),
                patch("chatbot.onboarding.shutil.disk_usage", return_value=disk),
                patch(
                    "chatbot.onboarding.nvidia_smi_path",
                    return_value="/usr/bin/nvidia-smi",
                ),
                patch(
                    "chatbot.onboarding.run_nvidia_smi",
                    return_value=[
                        {
                            "name": "GPU",
                            "vram_total_gb": 11.94,
                            "vram_free_gb": 11.35,
                        }
                    ],
                ),
            ):
                found = detect_hardware()
        self.assertEqual(found["os"], "Linux")
        self.assertEqual(found["cpu_count"], 8)
        self.assertAlmostEqual(found["ram_total_gb"], 32.0)
        self.assertAlmostEqual(found["disk_free_gb"], 50.0)
        self.assertEqual(found["gpu_detection"], "nvidia")
        self.assertEqual(found["gpus"][0]["vram_total_gb"], 11.94)

    def test_detect_hardware_without_gpu(self):
        with (
            patch("chatbot.onboarding.platform.system", return_value="Linux"),
            patch("chatbot.onboarding.psutil.virtual_memory") as mem,
            patch("chatbot.onboarding.shutil.disk_usage") as disk,
            patch("chatbot.onboarding.nvidia_smi_path", return_value=None),
        ):
            mem.side_effect = RuntimeError("no psutil")
            disk.side_effect = RuntimeError("no disk")
            found = detect_hardware()
        self.assertEqual(found["gpus"], [])
        self.assertEqual(found["gpu_detection"], "unknown")
        self.assertEqual(found["ram_total_gb"], 0.0)
        self.assertEqual(found["disk_free_gb"], 0.0)


class TestRecommendation(unittest.TestCase):
    def setUp(self):
        self.config = make_config()

    def test_vram_thresholds(self):
        self.assertEqual(
            recommend_model(profile(vram=11.94), self.config)["tag"],
            "qwen3.5:9b-q4_K_M",
        )
        self.assertEqual(
            recommend_model(profile(vram=11.5), self.config)["tag"], "qwen3.5:9b-q4_K_M"
        )
        self.assertEqual(
            recommend_model(profile(vram=11.49), self.config)["tag"], "qwen3.5:4b"
        )
        self.assertEqual(
            recommend_model(profile(vram=8.0), self.config)["tag"], "qwen3.5:4b"
        )
        self.assertEqual(
            recommend_model(profile(vram=7.5), self.config)["tag"], "qwen3.5:4b"
        )
        self.assertEqual(
            recommend_model(profile(vram=7.49), self.config)["tag"], "qwen3.5:2b"
        )
        for vram in (0.1, 4.0, 7.49):
            self.assertNotEqual(
                recommend_model(profile(vram=vram), self.config)["tag"],
                "gemma4:12b-it-qat",
            )

    def test_cpu_thresholds_and_never_gemma_default(self):
        self.assertEqual(
            recommend_model(profile(ram=32), self.config)["tag"], "qwen3.5:4b"
        )
        self.assertEqual(
            recommend_model(profile(ram=16), self.config)["tag"], "qwen3.5:4b"
        )
        self.assertEqual(
            recommend_model(profile(ram=15.9), self.config)["tag"], "qwen3.5:2b"
        )
        self.assertEqual(
            recommend_model(profile(ram=8), self.config)["tag"], "qwen3.5:2b"
        )
        low = recommend_model(profile(ram=7.9), self.config)
        self.assertEqual(low["tag"], "qwen3.5:2b")
        self.assertIsNotNone(low["warning"])
        self.assertIn("tight", low["reason"].lower())

    def test_disk_check_and_choices(self):
        low_disk = recommend_model(profile(vram=11.94, disk=5.0), self.config)
        self.assertFalse(low_disk["disk_ok"])
        self.assertIn("free disk", low_disk["warning"])
        self.assertGreater(low_disk["required_disk_gb"], 8.0)
        choices = model_choices(
            profile(vram=11.94, disk=50), self.config, installed={"qwen3.5:4b"}
        )
        self.assertEqual(len(choices), 4)
        recommended = [c for c in choices if c["recommended"]]
        self.assertEqual([c["tag"] for c in recommended], ["qwen3.5:9b-q4_K_M"])
        self.assertTrue(
            next(c for c in choices if c["tag"] == "qwen3.5:4b")["installed"]
        )
        gemma = next(c for c in choices if c["tag"] == "gemma4:12b-it-qat")
        self.assertFalse(gemma["recommended"])
        self.assertIn("alternative", gemma["fit"].lower())

    def test_missing_standard_model_is_config_error(self):
        bad = make_config()
        bad["models"] = [m for m in bad["models"] if m["tag"] != "qwen3.5:2b"]
        with self.assertRaises(ConfigError):
            recommend_model(profile(vram=4), bad)


class TestOllamaAndConfigHelpers(unittest.TestCase):
    def setUp(self):
        self.config = make_config()

    def test_platform_help_is_os_specific(self):
        self.assertIn("ollama.com/download/windows", platform_help("Windows"))
        self.assertIn("install.sh", platform_help("Linux"))
        self.assertIn("ollama.com/download", platform_help("Darwin"))

    def test_ollama_binary_path(self):
        self.assertEqual(
            ollama_binary_path("Linux", which=lambda name: "/usr/local/bin/ollama"),
            "/usr/local/bin/ollama",
        )
        with patch.dict(
            os.environ, {"LOCALAPPDATA": r"C:\Users\u\AppData\Local"}, clear=False
        ):
            found = ollama_binary_path(
                "Windows",
                which=lambda name: None,
                exists=lambda path: path.endswith("ollama.exe"),
            )
        self.assertIn("Ollama", found)
        self.assertIsNone(
            ollama_binary_path("Linux", which=lambda name: None, exists=lambda p: False)
        )

    def test_ollama_status(self):
        class Client:
            def tags(self):
                return {
                    "models": [
                        {"name": "qwen3.5:4b"},
                        {"model": "qwen3.5:2b"},
                        {"bad": 1},
                    ]
                }

        with patch("chatbot.onboarding.ollama_binary_path", return_value="/bin/ollama"):
            status = ollama_status(self.config, client=Client())
        self.assertTrue(status["binary_found"])
        self.assertTrue(status["server_running"])
        self.assertEqual(status["installed_models"], ["qwen3.5:2b", "qwen3.5:4b"])
        self.assertIsNone(status["error"])

        class DownClient:
            def tags(self):
                raise ServiceUnavailable("down")

        with patch("chatbot.onboarding.ollama_binary_path", return_value=None):
            down = ollama_status(self.config, client=DownClient())
        self.assertFalse(down["binary_found"])
        self.assertFalse(down["server_running"])
        self.assertEqual(down["installed_models"], [])
        self.assertIn("down", down["error"])

    def test_build_config_from_wizard(self):
        config = build_config_from_wizard(
            self.config,
            "qwen3.5:4b",
            "suser",
            "spassword",
            "auser",
            "apassword",
        )
        self.assertEqual(config["default_model"], "qwen3.5:4b")
        self.assertEqual(config["auth"]["student"]["username"], "suser")
        self.assertEqual(config["auth"]["admin"]["password"], "apassword")
        self.assertEqual(self.config["default_model"], "qwen3.5:9b-q4_K_M")

        with self.assertRaises(UnknownModelError):
            build_config_from_wizard(self.config, "nope", "s", "sp", "a", "ap")
        for args in (
            ("qwen3.5:4b", "same", "sp", "same", "ap"),
            ("qwen3.5:4b", "student", "", "admin", "ap"),
            ("qwen3.5:4b", "student", "REPLACE_ME_X", "admin", "ap"),
        ):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                build_config_from_wizard(self.config, *args)

    def test_write_config_atomic_and_save_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            wrote = write_config_file(self.config, path)
            self.assertEqual(wrote, path)
            self.assertTrue(path.exists())
            self.assertEqual(
                json.loads(path.read_text())["default_model"], "qwen3.5:9b-q4_K_M"
            )
            self.assertEqual(list(Path(folder).iterdir()), [path])
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

            saved = save_default_model("qwen3.5:2b", path)
            self.assertEqual(saved["default_model"], "qwen3.5:2b")
            reloaded = load_config(path)
            self.assertEqual(reloaded["default_model"], "qwen3.5:2b")
            self.assertEqual(
                reloaded["auth"]["student"]["password"],
                self.config["auth"]["student"]["password"],
            )
            before = path.read_text()
            with self.assertRaises(UnknownModelError):
                save_default_model("nope", path)
            self.assertEqual(path.read_text(), before)

            with self.assertRaises(ConfigError):
                bad = make_config()
                bad["models"] = []
                write_config_file(bad, Path(folder) / "bad.json")
            self.assertFalse((Path(folder) / "bad.json").exists())

    def test_pull_model_stream(self):
        captured = {}

        class FakeProcess:
            def __init__(self, lines, code=0):
                self.stdout = lines
                self.code = code

            def wait(self):
                return self.code

        def fake_popen(command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            return FakeProcess(["pulling manifest\n", "pulling 1: 50%\r\n"])

        lines = list(
            iter_pull_model(
                "qwen3.5:4b",
                self.config,
                binary="/bin/ollama",
                popen=fake_popen,
            )
        )
        self.assertEqual(
            lines,
            ["pulling manifest", "pulling 1: 50%", "Downloaded qwen3.5:4b."],
        )
        self.assertEqual(captured["command"], ["/bin/ollama", "pull", "qwen3.5:4b"])
        self.assertNotIn("shell", captured["kwargs"])
        self.assertEqual(captured["kwargs"]["stderr"], -2)

        with self.assertRaises(UnknownModelError):
            iter_pull_model("nope", self.config, binary="/bin/ollama", popen=fake_popen)
        with patch("chatbot.onboarding.ollama_binary_path", return_value=None):
            with self.assertRaises(OllamaUnavailable):
                iter_pull_model("qwen3.5:4b", self.config, popen=fake_popen)

        def failing_popen(command, **kwargs):
            return FakeProcess([], code=2)

        with self.assertRaises(OllamaUnavailable):
            list(
                iter_pull_model(
                    "qwen3.5:4b",
                    self.config,
                    binary="/bin/ollama",
                    popen=failing_popen,
                )
            )

        def raise_popen(command, **kwargs):
            raise OSError("cannot spawn")

        with self.assertRaises(OllamaUnavailable):
            iter_pull_model(
                "qwen3.5:4b",
                self.config,
                binary="/bin/ollama",
                popen=raise_popen,
            )

    def test_summary_precheck_and_choices_text(self):
        profile_state = profile(vram=11.94, disk=5.0)
        status = {
            "binary_path": "/bin/ollama",
            "binary_found": True,
            "server_running": True,
            "installed_models": ["qwen3.5:4b"],
            "error": None,
        }
        rec = recommend_model(profile_state, self.config)
        summary = format_profile_summary(profile_state, self.config, status, rec)
        self.assertIn("Detected machine", summary)
        self.assertIn("Test GPU", summary)
        self.assertIn("Ollama", summary)
        self.assertIn("qwen3.5:4b", summary)
        self.assertIn("Recommended model", summary)
        self.assertIn("Warning", summary)
        choices = model_choices(profile_state, self.config, ["qwen3.5:4b"])
        options = format_model_choices(choices)
        self.assertEqual(len(options), 4)
        self.assertTrue(any("installed" in label for label, _ in options))
        self.assertTrue(any("low disk" in label for label, _ in options))

        self.assertIsNone(
            download_precheck(
                "qwen3.5:4b", profile(vram=11.94, disk=50), self.config, status
            )
        )
        low_disk = download_precheck(
            "qwen3.5:4b", profile(vram=11.94, disk=1), self.config, status
        )
        self.assertIn("Not enough free disk", low_disk)
        no_server = download_precheck(
            "qwen3.5:4b",
            profile(vram=11.94, disk=50),
            self.config,
            {**status, "server_running": False, "error": "down"},
        )
        self.assertIn("Re-check", no_server)
        self.assertIn("down", no_server)
        with self.assertRaises(UnknownModelError):
            download_precheck("nope", profile(), self.config, status)

    def test_stream_download_and_gradio_builders(self):
        status = {
            "binary_path": "/bin/ollama",
            "binary_found": True,
            "server_running": True,
            "installed_models": [],
            "error": None,
        }
        profile_state = profile(vram=11.94, disk=50)
        with patch(
            "chatbot.onboarding.iter_pull_model",
            return_value=iter(["line one", "line two"]),
        ) as pull:
            lines = list(
                _stream_download("qwen3.5:4b", profile_state, self.config, status)
            )
        self.assertIn("Starting download", lines[0])
        self.assertEqual(lines[1:3], ["line one", "line two"])
        self.assertIn("Download finished", lines[-1])
        pull.assert_called_once()

        blocked = list(
            _stream_download(
                "qwen3.5:4b",
                profile_state,
                self.config,
                {**status, "server_running": False},
            )
        )
        self.assertEqual(len(blocked), 1)
        self.assertIn("Ollama", blocked[0])

        with (
            patch("chatbot.onboarding.detect_hardware", return_value=profile_state),
            patch("chatbot.onboarding.ollama_status", return_value=status),
        ):
            setup = build_setup_app(config=self.config)
            self.assertIsInstance(setup, gr.Blocks)
            with gr.Blocks():
                system = system_check_view(
                    guard=lambda request: None, config=self.config
                )
            self.assertEqual(len(system), 6)


if __name__ == "__main__":
    unittest.main()
