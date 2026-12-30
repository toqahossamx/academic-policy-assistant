"""Load and validate the untracked local chatbot configuration."""

import copy
import json
import os
import tempfile
from pathlib import Path

from .errors import ConfigError, UnknownModelError

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
EXAMPLE_CONFIG_PATH = Path(__file__).with_name("config.example.json")

PLACEHOLDER_PREFIX = "REPLACE_ME"
MODEL_PLACEHOLDER = "REPLACE_ME_MODEL"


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
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
    )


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
        if entry.get("provider", "ollama") not in ("ollama", "opencode"):
            raise ConfigError(f"models[{i}].provider must be 'ollama' or 'opencode'.")
        if tag in seen:
            raise ConfigError(f"Duplicate model tag: {tag}")
        seen.add(tag)
    # The placeholder is allowed here so the example file loads; validate_setup rejects it.
    if config.get("default_model") not in seen | {MODEL_PLACEHOLDER}:
        raise ConfigError(f"default_model must be one of: {', '.join(sorted(seen))}.")
    if not isinstance(config.get("opencode_api_key"), str):
        raise ConfigError(
            "opencode_api_key must be a string. Leave it empty if unused."
        )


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


def validate_setup(config):
    """Reject settings a new user has not filled in: logins and the default model."""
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
    if config["default_model"] == MODEL_PLACEHOLDER:
        raise ConfigError(
            "default_model still uses the example placeholder; replace it with the "
            "model you downloaded, such as qwen3.5:2b."
        )
    return config


def _resolve_path(path):
    if path is not None:
        return Path(path).expanduser()
    env_path = os.environ.get("CHATBOT_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_CONFIG_PATH


def _read_file(config_path):
    try:
        # Some Windows editors start the file with an invisible marker (a BOM).
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {config_path}.") from exc
    except (OSError, ValueError) as exc:
        raise ConfigError(
            f"Could not read {config_path}: {exc}. Save it as plain UTF-8 text."
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a JSON object.")
    return raw


def save_api_key(key, path=None):
    """Change only the OpenCode key in the config file. An empty key removes it."""
    config_path = _resolve_path(path).resolve()
    raw = _read_file(config_path)
    raw["opencode_api_key"] = key
    temp = None
    try:
        # Replace the file in one step, so a crash cannot lose the passwords in it.
        # The temporary file is private to this user, and Git ignores its name.
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=config_path.parent,
            prefix="config.json.",
            delete=False,
        ) as file:
            temp = Path(file.name)
            json.dump(raw, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temp, config_path)
    except OSError as exc:
        if temp is not None:
            temp.unlink(missing_ok=True)
        raise ConfigError(f"Could not save {config_path}: {exc}.") from exc


def load_config(path=None):
    """Load JSON config, merge non-secret defaults, apply env overrides and validate."""
    raw = _read_file(_resolve_path(path))

    # The example file holds the defaults, but its placeholder logins must not be used.
    defaults = json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
    del defaults["auth"]
    config = _merge(defaults, raw)

    host_override = os.environ.get("OLLAMA_HOST")
    if host_override:
        host = host_override.strip().rstrip("/")
        if not host.startswith(("http://", "https://")):
            name, _, port = host.partition(":")
            host = f"http://{name}:{port or 11434}"
        # Ollama listens on 0.0.0.0, but Windows cannot connect to that address.
        config["ollama"]["host"] = host.replace("//0.0.0.0", "//127.0.0.1")

    validate_config(config)
    # Older config files list only local models. A cloud model stays hidden without a key.
    config["models"] += [
        entry
        for entry in defaults["models"]
        if entry.get("provider") == "opencode" and not find_model(config, entry["tag"])
    ]
    return config


def model_tags(config):
    return [entry["tag"] for entry in config["models"]]


def find_model(config, tag):
    return next((entry for entry in config["models"] if entry["tag"] == tag), None)


def is_cloud(config, tag):
    model = find_model(config, tag)
    return model is not None and model.get("provider") == "opencode"


def resolve_model(config, tag=None):
    selected = tag if tag is not None else config["default_model"]
    if find_model(config, selected) is None:
        raise UnknownModelError(f"Unknown model: {selected}")
    return selected
