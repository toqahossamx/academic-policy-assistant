"""Stable chatbot exceptions with machine-readable codes."""


class ChatbotError(Exception):
    code = "chatbot_error"

    def __init__(self, message, *, code=None):
        super().__init__(message)
        if code is not None:
            self.code = code


class ConfigError(ChatbotError):
    code = "config_invalid"


class ServiceUnavailable(ChatbotError):
    code = "service_unavailable"


class ModelNotInstalled(ServiceUnavailable):
    code = "model_not_installed"

    def __init__(self, model):
        super().__init__(
            f"Ollama model '{model}' is not installed. Run: ollama pull {model}"
        )
        self.model = model


class OllamaUnavailable(ServiceUnavailable):
    code = "ollama_unavailable"


class CloudUnavailable(ServiceUnavailable):
    """The message is safe to show; `detail` is only for the log."""

    code = "cloud_unavailable"

    def __init__(self, message, *, detail=""):
        super().__init__(message)
        self.detail = detail


class CloudRefused(CloudUnavailable):
    """The key or subscription is the problem, so the next call would fail as well."""


class RetrievalUnavailable(ServiceUnavailable):
    code = "retrieval_unavailable"


class InputError(ValueError):
    def __init__(self, message, *, code="input_invalid"):
        super().__init__(message)
        self.code = code


class UnknownModelError(ValueError):
    code = "unknown_model"
