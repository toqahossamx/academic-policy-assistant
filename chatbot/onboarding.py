"""Cross-platform hardware detection and first-run setup helpers."""

import copy
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import gradio as gr
import psutil

from .config import (
    DEFAULT_CONFIG_PATH,
    EXAMPLE_CONFIG_PATH,
    find_model,
    load_config,
    model_tags,
    validate_config,
    validate_credentials,
)
from .errors import (
    ConfigError,
    OllamaUnavailable,
    ServiceUnavailable,
    UnknownModelError,
)
from .ollama import OllamaClient
from .ui_style import CSS, THEME

GIB = 1024 ** 3
MODEL_9B = "qwen3.5:9b-q4_K_M"
MODEL_GEMMA = "gemma4:12b-it-qat"
MODEL_4B = "qwen3.5:4b"
MODEL_2B = "qwen3.5:2b"
DISK_HEADROOM_GB = 2.0


def nvidia_smi_path(system=None, which=shutil.which, exists=None):
    system = system or platform.system()
    found = which("nvidia-smi")
    if found:
        return found
    if system == "Windows":
        exists = exists or (lambda path: Path(path).exists())
        windir = os.environ.get("WINDIR", r"C:\Windows")
        candidate = os.path.join(windir, "System32", "nvidia-smi.exe")
        if exists(candidate):
            return candidate
    return None


def parse_nvidia_smi(output):
    gpus = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.rsplit(",", 2)]
        if len(parts) != 3:
            continue
        name, total, free = parts
        try:
            total_mib = float(total)
            free_mib = float(free)
        except ValueError:
            continue
        if not name or total_mib <= 0:
            continue
        gpus.append(
            {
                "name": name,
                "vram_total_gb": round(total_mib / 1024, 2),
                "vram_free_gb": round(free_mib / 1024, 2),
            }
        )
    return gpus


def run_nvidia_smi(path, runner=None, system=None):
    if not path:
        return []
    system = system or platform.system()
    runner = runner or subprocess.run
    command = [
        path,
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": 5,
    }
    if system == "Windows":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = runner(command, **kwargs)
    except Exception:
        return []
    if getattr(result, "returncode", 1) != 0:
        return []
    return parse_nvidia_smi(getattr(result, "stdout", "") or "")


def detect_hardware(system=None):
    system = system or platform.system()
    try:
        memory = psutil.virtual_memory()
        ram_total_gb = round(memory.total / GIB, 2)
        ram_available_gb = round(memory.available / GIB, 2)
    except Exception:
        ram_total_gb = 0.0
        ram_available_gb = 0.0
    try:
        disk = shutil.disk_usage(Path(__file__).resolve().parent.parent)
        disk_free_gb = round(disk.free / GIB, 2)
    except Exception:
        disk_free_gb = 0.0
    path = nvidia_smi_path(system=system)
    gpus = run_nvidia_smi(path, system=system) if path else []
    return {
        "os": system,
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu_count": psutil.cpu_count(),
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
        "disk_free_gb": disk_free_gb,
        "gpus": gpus,
        "gpu_detection": "nvidia" if gpus else "unknown",
    }


def max_vram_gb(profile):
    gpus = profile.get("gpus") or []
    return max((gpu.get("vram_total_gb", 0) for gpu in gpus), default=0.0)


def recommend_model(profile, config):
    tags = set(model_tags(config))
    for tag in (MODEL_9B, MODEL_GEMMA, MODEL_4B, MODEL_2B):
        if tag not in tags:
            raise ConfigError(f"Configured models are missing {tag}.")
    vram = max_vram_gb(profile)
    ram = profile.get("ram_total_gb", 0)
    warning = None
    if profile.get("gpus"):
        if vram >= 11.5:
            tag = MODEL_9B
            reason = f"NVIDIA GPU has {vram:.1f} GiB VRAM (>= 11.5 GiB)."
        elif vram >= 7.5:
            tag = MODEL_4B
            reason = f"NVIDIA GPU has {vram:.1f} GiB VRAM (7.5-11.5 GiB)."
        else:
            tag = MODEL_2B
            reason = f"NVIDIA GPU has {vram:.1f} GiB VRAM (< 7.5 GiB)."
    else:
        if ram >= 16:
            tag = MODEL_4B
            reason = f"No NVIDIA GPU detected; {ram:.1f} GiB RAM allows CPU fallback 4B (slower)."
        elif ram >= 8:
            tag = MODEL_2B
            reason = f"No NVIDIA GPU detected; {ram:.1f} GiB RAM suits the lightweight 2B model."
        else:
            tag = MODEL_2B
            reason = (
                f"No NVIDIA GPU detected and only {ram:.1f} GiB RAM; memory is tight, "
                "using the lightweight 2B model."
            )
            warning = "Memory is tight for running a local model; close other apps."
    entry = find_model(config, tag)
    required_disk = round(entry["size_gb"] + DISK_HEADROOM_GB, 2)
    disk_free = profile.get("disk_free_gb", 0)
    disk_ok = disk_free >= required_disk
    disk_warning = None
    if not disk_ok:
        disk_warning = (
            f"Need about {required_disk:.1f} GiB free disk for {tag}; "
            f"only {disk_free:.1f} GiB free."
        )
    return {
        "tag": tag,
        "label": entry["label"],
        "reason": reason,
        "disk_ok": disk_ok,
        "required_disk_gb": required_disk,
        "warning": warning or disk_warning,
    }


def model_choices(profile, config, installed=()):
    installed_set = set(installed)
    recommended = recommend_model(profile, config)
    choices = []
    vram = max_vram_gb(profile)
    for entry in config["models"]:
        tag = entry["tag"]
        required_disk = round(entry["size_gb"] + DISK_HEADROOM_GB, 2)
        disk_ok = profile.get("disk_free_gb", 0) >= required_disk
        if tag == recommended["tag"]:
            fit = "Recommended"
        elif tag == MODEL_GEMMA:
            fit = "Optional slower alternative" if vram >= 11.5 else "Available manually"
        else:
            fit = "Available manually"
        choices.append(
            {
                "tag": tag,
                "label": entry["label"],
                "size_gb": entry["size_gb"],
                "installed": tag in installed_set,
                "recommended": tag == recommended["tag"],
                "disk_ok": disk_ok,
                "required_disk_gb": required_disk,
                "fit": fit,
            }
        )
    return choices


def platform_help(system=None):
    system = system or platform.system()
    if system == "Windows":
        return (
            "Ollama is not installed/running on Windows. Install it from "
            "https://ollama.com/download/windows, open the Ollama app so the local "
            "server runs at http://127.0.0.1:11434, then click Re-check. "
            "This wizard does not install software automatically."
        )
    if system == "Linux":
        return (
            "Ollama is not installed/running on Linux. Install it with:\n"
            "  curl -fsSL https://ollama.com/install.sh | sh\n"
            "Start it with:\n"
            "  systemctl --user start ollama   (or run: ollama serve)\n"
            "Then click Re-check. This wizard does not install software automatically."
        )
    return (
        "Ollama is not available. Install it from https://ollama.com/download and "
        "start the local server at http://127.0.0.1:11434, then click Re-check."
    )


def ollama_binary_path(system=None, which=shutil.which, exists=None):
    system = system or platform.system()
    found = which("ollama")
    if found:
        return found
    exists = exists or (lambda path: Path(path).exists())
    candidates = [Path.home() / ".local" / "bin" / "ollama"]
    if system == "Windows":
        local = os.environ.get("LOCALAPPDATA")
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        if local:
            candidates.append(
                Path(local) / "Programs" / "Ollama" / "ollama.exe"
            )
        candidates.append(Path(program_files) / "Ollama" / "ollama.exe")
    for candidate in candidates:
        if exists(str(candidate)):
            return str(candidate)
    return None


def ollama_status(config, client=None, system=None):
    binary = ollama_binary_path(system=system)
    client = client or OllamaClient.from_config(config)
    server_running = False
    installed_models = []
    error = None
    try:
        data = client.tags()
        server_running = True
        for item in data.get("models", []) if isinstance(data, dict) else []:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name:
                installed_models.append(name)
    except ServiceUnavailable as exc:
        error = str(exc)
    except Exception as exc:
        error = str(exc)
    return {
        "binary_path": binary,
        "binary_found": bool(binary),
        "server_running": server_running,
        "installed_models": sorted(set(installed_models)),
        "error": error,
    }


def build_config_from_wizard(
    base_config,
    selected_tag,
    student_username,
    student_password,
    admin_username,
    admin_password,
):
    config = copy.deepcopy(base_config)
    if find_model(config, selected_tag) is None:
        raise UnknownModelError(f"Unknown model: {selected_tag}")
    config["default_model"] = selected_tag
    config["auth"] = {
        "student": {
            "username": student_username.strip() if isinstance(student_username, str) else student_username,
            "password": student_password,
        },
        "admin": {
            "username": admin_username.strip() if isinstance(admin_username, str) else admin_username,
            "password": admin_password,
        },
    }
    validate_config(config)
    validate_credentials(config)
    return config


def write_config_file(config, path=None):
    validate_config(config)
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".config-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(json.dumps(config, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            os.chmod(temp_path, 0o600)
        os.replace(temp_path, target)
    except Exception:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
    return target


def save_default_model(tag, path=None):
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    config = load_config(target)
    if find_model(config, tag) is None:
        raise UnknownModelError(f"Unknown model: {tag}")
    config["default_model"] = tag
    write_config_file(config, target)
    return config


def iter_pull_model(tag, config, binary=None, popen=None, system=None):
    if find_model(config, tag) is None:
        raise UnknownModelError(f"Unknown model: {tag}")
    binary = binary or ollama_binary_path(system=system)
    if not binary:
        raise OllamaUnavailable(
            "Ollama command was not found. Install Ollama and click Re-check."
        )
    popen = popen or subprocess.Popen
    try:
        process = popen(
            [binary, "pull", tag],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise OllamaUnavailable(f"Could not start Ollama download: {exc}") from exc

    def stream():
        try:
            for line in process.stdout or ():
                yield str(line).rstrip("\r\n")
            code = process.wait()
            if code != 0:
                raise OllamaUnavailable(
                    f"Ollama download failed with exit code {code}."
                )
            yield f"Downloaded {tag}."
        finally:
            stdout = getattr(process, "stdout", None)
            if stdout is not None and hasattr(stdout, "close"):
                try:
                    stdout.close()
                except OSError:
                    pass

    return stream()


_PULL_LOCK = threading.Lock()


def format_profile_summary(profile, config, status, recommendation):
    lines = [
        "### Detected machine",
        f"- OS: {profile.get('os', '?')} {profile.get('os_release', '')} ({profile.get('machine', '?')})",
        f"- CPU cores: {profile.get('cpu_count', '?')}",
        f"- RAM: {profile.get('ram_total_gb', 0):.1f} GiB total, {profile.get('ram_available_gb', 0):.1f} GiB available",
        f"- Free disk: {profile.get('disk_free_gb', 0):.1f} GiB",
    ]
    gpus = profile.get("gpus") or []
    if gpus:
        gpu_text = "; ".join(
            f"{gpu.get('name', 'GPU')} — {gpu.get('vram_total_gb', 0):.1f} GiB VRAM "
            f"({gpu.get('vram_free_gb', 0):.1f} GiB free)"
            for gpu in gpus
        )
        lines.append(f"- GPU: {gpu_text}")
    else:
        lines.append(
            "- GPU: No NVIDIA GPU detected (using RAM/CPU recommendation; manual override allowed)"
        )
    binary = status.get("binary_path")
    lines.extend(
        [
            "### Ollama",
            f"- CLI: {'found at ' + binary if binary else 'not found'}",
            f"- Server: {'reachable' if status.get('server_running') else 'not reachable'}",
            "- Installed models: "
            + (", ".join(status.get("installed_models") or []) or "none"),
        ]
    )
    if status.get("error"):
        lines.append(f"- Status detail: {status['error']}")
    lines.extend(
        [
            "### Recommended model",
            f"- **{recommendation['label']}** (`{recommendation['tag']}`) — {recommendation['reason']}",
        ]
    )
    if recommendation.get("warning"):
        lines.append(f"- **Warning:** {recommendation['warning']}")
    lines.append(
        f"- Current default: `{config.get('default_model', '?')}`"
    )
    return "\n".join(lines)


def format_model_choices(choices):
    option_choices = []
    for choice in choices:
        flags = []
        if choice["installed"]:
            flags.append("installed")
        if choice["recommended"]:
            flags.append("recommended")
        if not choice["disk_ok"]:
            flags.append("low disk")
        suffix = f" · {', '.join(flags)}" if flags else ""
        label = f"{choice['label']} ({choice['size_gb']} GB){suffix}"
        option_choices.append((label, choice["tag"]))
    return option_choices


def download_precheck(tag, profile, config, status):
    if find_model(config, tag) is None:
        raise UnknownModelError(f"Unknown model: {tag}")
    if not status.get("binary_found") or not status.get("server_running"):
        help_text = platform_help(profile.get("os"))
        if status.get("error"):
            help_text += f"\n\nDetails: {status['error']}"
        return help_text
    entry = find_model(config, tag)
    required = entry["size_gb"] + DISK_HEADROOM_GB
    if profile.get("disk_free_gb", 0) < required:
        return (
            f"Not enough free disk for {entry['label']}: need about {required:.1f} GiB, "
            f"only {profile.get('disk_free_gb', 0):.1f} GiB free."
        )
    return None


def _stream_download(tag, profile, config, status):
    if not _PULL_LOCK.acquire(blocking=False):
        yield "A model download is already running. Please wait for it to finish."
        return
    try:
        error = download_precheck(tag, profile, config, status)
        if error:
            yield error
            return
        yield f"Starting download for {tag}..."
        for line in iter_pull_model(
            tag, config, binary=status.get("binary_path")
        ):
            yield line
        yield f"Download finished for {tag}. Click Re-check to refresh installation status."
    except Exception as exc:
        yield f"Download failed: {exc}"
    finally:
        _PULL_LOCK.release()


def _refresh_setup_state(config, selected=None, system=None, client=None):
    profile = detect_hardware(system=system)
    status = ollama_status(config, client=client, system=system)
    recommendation = recommend_model(profile, config)
    choices = model_choices(profile, config, status.get("installed_models") or [])
    valid_tags = {choice["tag"] for choice in choices}
    value = selected if selected in valid_tags else recommendation["tag"]
    summary = format_profile_summary(profile, config, status, recommendation)
    options = format_model_choices(choices)
    return profile, status, recommendation, choices, summary, gr.update(
        choices=options, value=value
    )


def build_setup_app(config=None, path=None):
    base_config = config or load_config(EXAMPLE_CONFIG_PATH)
    profile = detect_hardware()
    status = ollama_status(base_config)
    recommendation = recommend_model(profile, base_config)
    choices = model_choices(
        profile, base_config, status.get("installed_models") or []
    )
    summary_text = format_profile_summary(profile, base_config, status, recommendation)
    help_text = (
        platform_help(profile.get("os"))
        if (not status.get("server_running") or not status.get("binary_found"))
        else "Ollama is reachable. You can choose a model and download it if needed."
    )
    with gr.Blocks(
        title="Policy Desk Setup",
        theme=THEME,
        css=CSS,
    ) as app:
        gr.HTML(
            '<div id="brand"><b>PD</b><h1>Policy Desk setup</h1></div>',
            container=False,
            padding=False,
        )
        gr.Markdown(
            "Set up the student chat locally. Nothing is installed automatically; "
            "downloads only start when you click the download button."
        )
        with gr.Column(visible=True, elem_classes="card") as form:
            summary = gr.Markdown(summary_text)
            help_box = gr.Markdown(help_text)
            model = gr.Dropdown(
                choices=format_model_choices(choices),
                value=recommendation["tag"],
                label="Choose a model",
            )
            with gr.Row():
                recheck = gr.Button("Re-check")
                download = gr.Button("Download selected model")
            output = gr.Textbox(
                label="Download / setup output",
                interactive=False,
                lines=5,
            )
            gr.Markdown("### Login accounts")
            with gr.Row():
                student_user = gr.Textbox(
                    value=base_config["auth"]["student"]["username"] or "student",
                    label="Student username",
                )
                student_pw = gr.Textbox(
                    type="password", label="Student password", value=""
                )
            with gr.Row():
                admin_user = gr.Textbox(
                    value=base_config["auth"]["admin"]["username"] or "admin",
                    label="Admin username",
                )
                admin_pw = gr.Textbox(
                    type="password", label="Admin password", value=""
                )
            finish = gr.Button("Finish setup", variant="primary")
        done = gr.Markdown(visible=False)

        def refresh(selected):
            profile_state, status_state, _, _, summary_value, model_update = (
                _refresh_setup_state(base_config, selected=selected)
            )
            help_value = (
                platform_help(profile_state.get("os"))
                if (
                    not status_state.get("server_running")
                    or not status_state.get("binary_found")
                )
                else "Ollama is reachable. You can choose a model and download it if needed."
            )
            return summary_value, help_value, model_update

        recheck.click(
            refresh,
            inputs=[model],
            outputs=[summary, help_box, model],
        )

        def download_selected(selected):
            current_profile = detect_hardware()
            current_status = ollama_status(base_config)
            yield from _stream_download(
                selected, current_profile, base_config, current_status
            )

        download.click(download_selected, inputs=[model], outputs=[output])

        def finish_setup(selected, suser, spw, auser, apw):
            try:
                config = build_config_from_wizard(
                    base_config, selected, suser, spw, auser, apw
                )
                target = write_config_file(config, path)
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
            warning = ""
            try:
                status_now = ollama_status(config)
                if (
                    not status_now.get("server_running")
                    or selected not in (status_now.get("installed_models") or [])
                ):
                    warning = (
                        "\n\nWarning: Ollama or the selected model is not installed yet. "
                        "Install Ollama and download the model before using chat."
                    )
            except Exception:
                warning = (
                    "\n\nWarning: could not confirm Ollama/model status; verify before using chat."
                )
            done_text = (
                f"Setup saved to `{target}`.\n\n"
                "Restart the app: stop this server and run `python app.py` again. "
                "The next launch opens the login screen."
                + warning
            )
            return (
                "Setup saved." + warning,
                gr.update(value=done_text, visible=True),
                gr.update(visible=False),
            )

        finish.click(
            finish_setup,
            inputs=[model, student_user, student_pw, admin_user, admin_pw],
            outputs=[output, done, form],
        )
    return app


def _load_system_config(path=None, fallback=None):
    try:
        return load_config(path)
    except ConfigError:
        if fallback is not None:
            return fallback
        raise


def system_check_view(path=None, guard=None, config=None):
    """Staff-only System Check panel. `guard(request)` must enforce admin access."""

    def require(request):
        if guard is not None:
            guard(request)

    initial_config = _load_system_config(path, fallback=config)
    initial_options = [
        (entry["label"], entry["tag"]) for entry in initial_config["models"]
    ]
    with gr.Column(elem_classes="card"):
        gr.Markdown(
            "## System check\nDetected hardware, Ollama status and local model downloads."
            + (
                "\n\nThe chat uses a temporary policy search. "
                "Relevance and conflict checks are not connected yet."
                if initial_config["retrieval"]["mode"] == "sample"
                else ""
            )
        )
        summary = gr.Markdown("Click **Re-check** to inspect this machine.")
        model = gr.Dropdown(
            choices=initial_options,
            value=initial_config["default_model"],
            label="Model",
            interactive=True,
        )
        with gr.Row():
            recheck = gr.Button("Re-check", variant="primary")
            download = gr.Button("Download selected model")
            set_default = gr.Button("Set as default")
        output = gr.Textbox(
            label="System check output", interactive=False, lines=6
        )

        def refresh(request: gr.Request = None, selected=None):
            require(request)
            config_now = _load_system_config(path, fallback=config)
            profile, status, recommendation, choices, summary_text, model_update = (
                _refresh_setup_state(config_now, selected=selected)
            )
            message = ""
            if not status.get("binary_found") or not status.get("server_running"):
                message = platform_help(profile.get("os"))
                if status.get("error"):
                    message += f"\n\nDetails: {status['error']}"
            return summary_text, model_update, message

        recheck.click(
            refresh,
            inputs=[model],
            outputs=[summary, model, output],
        )

        def download_selected(request: gr.Request = None, selected=None):
            require(request)
            config_now = _load_system_config(path, fallback=config)
            profile = detect_hardware()
            status = ollama_status(config_now)
            yield from _stream_download(selected, profile, config_now, status)

        download.click(
            download_selected,
            inputs=[model],
            outputs=[output],
        )

        def set_default_model(request: gr.Request = None, selected=None):
            require(request)
            if not selected:
                return "Select a model first."
            config_now = _load_system_config(path, fallback=config)
            status = ollama_status(config_now)
            if selected not in (status.get("installed_models") or []):
                raise gr.Error(
                    f"Model {selected} is not installed. Download it first."
                )
            save_default_model(selected, path)
            return f"Default model set to {selected}. Restart the app to use it as the default for new sessions."

        set_default.click(
            set_default_model,
            inputs=[model],
            outputs=[output],
        )
    return summary, model, output, recheck, download, set_default
