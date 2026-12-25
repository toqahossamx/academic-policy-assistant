"""Cross-platform hardware detection and first-run setup helpers."""

import copy
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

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
