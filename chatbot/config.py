"""Load and validate the untracked local chatbot configuration."""

import copy
import json
import os
from pathlib import Path

from .errors import ConfigError, UnknownModelError

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
EXAMPLE_CONFIG_PATH = Path(__file__).with_name("config.example.json")

DEFAULT_CONFIG = {
    "models": [
        {
            "tag": "qwen3.5:9b-q4_K_M",
            "label": "Qwen3.5 9B (Default)",
            "size_gb": 6.6,
        },
        {"tag": "gemma4:12b-it-qat", "label": "Gemma 4 12B QAT", "size_gb": 7.2},
        {"tag": "qwen3.5:4b", "label": "Qwen3.5 4B", "size_gb": 4.0},
        {"tag": "qwen3.5:2b", "label": "Qwen3.5 2B", "size_gb": 3.1},
    ],
    "default_model": "qwen3.5:9b-q4_K_M",
    "ollama": {
        "host": "http://127.0.0.1:11434",
        "connect_timeout_s": 3,
        "rewrite_timeout_s": 30,
        "chat_timeout_s": 180,
    },
    "generation": {
        "temperature": 0.1,
        "top_p": 0.9,
        "seed": 42,
        "num_predict": 320,
        "num_ctx": 8192,
        "keep_alive": "10m",
        "think": False,
        "rewrite_temperature": 0.0,
        "rewrite_num_predict": 120,
    },
    "retrieval": {"mode": "live", "budget": 6000},
    "memory": {"max_turns": 4, "max_sessions": 100, "ttl_minutes": 60},
}

PLACEHOLDER_PREFIX = "REPLACE_ME"


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _is_positive_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _is_non_negative_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _require_object(value, name):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a JSON object.")
    return value


def _validate_models(config):
    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ConfigError("models must be a non-empty list.")
    seen = set()
    for i, entry in enumerate(models):
        _require_object(entry, f"models[{i}]")
        tag = entry.get("tag")
        label = entry.get("label")
        if not isinstance(tag, str) or not tag.strip():
            raise ConfigError(f"models[{i}].tag must be a non-empty string.")
        if not isinstance(label, str) or not label.strip():
            raise ConfigError(f"models[{i}].label must be a non-empty string.")
        if tag in seen:
            raise ConfigError(f"Duplicate model tag: {tag}")
        seen.add(tag)
        if not _is_positive_number(entry.get("size_gb")):
            raise ConfigError(f"models[{i}].size_gb must be a positive number.")
    if config.get("default_model") not in seen:
        raise ConfigError("default_model must match one of the configured model tags.")


def _validate_auth(config):
    auth = config.get("auth")
    if not isinstance(auth, dict):
        raise ConfigError("auth must be a JSON object.")
    for role in ("student", "admin"):
        entry = auth.get(role)
        if not isinstance(entry, dict):
            raise ConfigError(f"auth.{role} must be a JSON object.")
        for key in ("username", "password"):
            if not isinstance(entry.get(key), str):
                raise ConfigError(f"auth.{role}.{key} must be a string.")


def _validate_ollama(config):
    ollama = _require_object(config.get("ollama"), "ollama")
    host = ollama.get("host")
    if not isinstance(host, str) or not host.startswith(("http://", "https://")):
        raise ConfigError("ollama.host must start with http:// or https://.")
    for key in ("connect_timeout_s", "rewrite_timeout_s", "chat_timeout_s"):
        if not _is_positive_number(ollama.get(key)):
            raise ConfigError(f"ollama.{key} must be a positive number.")


def _validate_generation(config):
    gen = _require_object(config.get("generation"), "generation")
    temp = gen.get("temperature")
    if not _is_non_negative_number(temp) or temp > 2:
        raise ConfigError("generation.temperature must be between 0 and 2.")
    if not _is_positive_number(gen.get("top_p")) or gen.get("top_p") > 1:
        raise ConfigError("generation.top_p must be greater than 0 and at most 1.")
    if not _is_int(gen.get("seed")):
        raise ConfigError("generation.seed must be an integer.")
    for key in ("num_predict", "num_ctx", "rewrite_num_predict"):
        if not _is_int(gen.get(key)) or gen[key] < 1:
            raise ConfigError(f"generation.{key} must be a positive integer.")
    if not isinstance(gen.get("keep_alive"), (str, int)) or isinstance(
        gen.get("keep_alive"), bool
    ):
        raise ConfigError("generation.keep_alive must be a string or integer.")
    if not isinstance(gen.get("think"), bool):
        raise ConfigError("generation.think must be a boolean.")
    rewrite_temp = gen.get("rewrite_temperature")
    if not _is_non_negative_number(rewrite_temp) or rewrite_temp > 2:
        raise ConfigError("generation.rewrite_temperature must be between 0 and 2.")


def _validate_retrieval(config):
    retrieval = _require_object(config.get("retrieval"), "retrieval")
    if retrieval.get("mode") not in ("live", "sample"):
        raise ConfigError("retrieval.mode must be 'live' or 'sample'.")
    if not _is_int(retrieval.get("budget")) or retrieval["budget"] < 1:
        raise ConfigError("retrieval.budget must be a positive integer.")


def _validate_memory(config):
    memory = _require_object(config.get("memory"), "memory")
    for key in ("max_turns", "max_sessions"):
        if not _is_int(memory.get(key)) or memory[key] < 1:
            raise ConfigError(f"memory.{key} must be a positive integer.")
    if not _is_positive_number(memory.get("ttl_minutes")):
        raise ConfigError("memory.ttl_minutes must be a positive number.")


def validate_config(config):
    _require_object(config, "config")
    _validate_auth(config)
    _validate_models(config)
    _validate_ollama(config)
    _validate_generation(config)
    _validate_retrieval(config)
    _validate_memory(config)
    return config


def validate_credentials(config):
    """Reject empty, placeholder or duplicate login credentials."""
    _validate_auth(config)
    usernames = set()
    for role in ("student", "admin"):
        username = config["auth"][role]["username"].strip()
        password = config["auth"][role]["password"]
        if not username:
            raise ConfigError(f"auth.{role}.username is required.")
        if not password.strip():
            raise ConfigError(f"auth.{role}.password is required.")
        if password.startswith(PLACEHOLDER_PREFIX):
            raise ConfigError(
                f"auth.{role}.password still uses the example placeholder; replace it."
            )
        if username in usernames:
            raise ConfigError("Student and admin usernames must be different.")
        usernames.add(username)
    return config


def _resolve_path(path):
    if path is not None:
        return Path(path).expanduser()
    env_path = os.environ.get("CHATBOT_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_CONFIG_PATH


def load_config(path=None):
    """Load JSON config, merge non-secret defaults, apply env overrides and validate."""
    config_path = _resolve_path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Config file not found: {config_path}. Run the first-run setup to create it."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Could not read config file {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a JSON object.")

    config = _merge(DEFAULT_CONFIG, raw)

    host_override = os.environ.get("OLLAMA_HOST")
    if host_override:
        host_override = host_override.strip()
        if not host_override.startswith(("http://", "https://")):
            host_override = "http://" + host_override
        config["ollama"]["host"] = host_override.rstrip("/")

    return validate_config(config)


def model_tags(config):
    return [entry["tag"] for entry in config["models"]]


def model_entries(config):
    return list(config["models"])


def find_model(config, tag):
    return next((entry for entry in config["models"] if entry["tag"] == tag), None)


def resolve_model(config, tag=None):
    selected = tag if tag is not None else config["default_model"]
    if find_model(config, selected) is None:
        raise UnknownModelError(f"Unknown model: {selected}")
    return selected
