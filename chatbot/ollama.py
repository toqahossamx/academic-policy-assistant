"""Minimal standard-library HTTP client for the local Ollama service."""

import json
import socket
import urllib.error
import urllib.request

from .errors import ModelNotInstalled, OllamaUnavailable


class OllamaClient:
    def __init__(
        self,
        host,
        *,
        connect_timeout_s=3,
        rewrite_timeout_s=10,
        chat_timeout_s=180,
    ):
        self.host = host.rstrip("/")
        self.connect_timeout_s = connect_timeout_s
        self.rewrite_timeout_s = rewrite_timeout_s
        self.chat_timeout_s = chat_timeout_s

    @classmethod
    def from_config(cls, config):
        section = config["ollama"]
        return cls(
            section["host"],
            connect_timeout_s=section["connect_timeout_s"],
            rewrite_timeout_s=section["rewrite_timeout_s"],
            chat_timeout_s=section["chat_timeout_s"],
        )

    def _request(self, method, path, payload=None, timeout=3, model_tag=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.host + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            raw = ""
            try:
                raw = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            detail = raw.strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed.get("error"):
                    detail = str(parsed["error"])
            except (ValueError, TypeError):
                pass
            lower = detail.lower()
            if model_tag and (
                "not found" in lower or "try pulling" in lower or "pull" in lower
            ):
                raise ModelNotInstalled(model_tag) from exc
            message = f"Ollama request failed (HTTP {exc.code})"
            if detail:
                message += f": {detail}"
            raise OllamaUnavailable(message) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaUnavailable(
                f"Could not reach Ollama at {self.host}: {reason}"
            ) from exc

        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaUnavailable("Ollama returned invalid JSON.") from exc
        if not isinstance(parsed, dict):
            raise OllamaUnavailable("Ollama returned an unexpected response.")
        if parsed.get("error"):
            raise OllamaUnavailable(f"Ollama error: {parsed['error']}")
        return parsed

    def tags(self):
        return self._request(
            "GET", "/api/tags", timeout=self.connect_timeout_s
        )

    def show(self, model):
        return self._request(
            "POST",
            "/api/show",
            payload={"model": model},
            timeout=self.connect_timeout_s,
            model_tag=model,
        )

    def ps(self):
        return self._request("GET", "/api/ps", timeout=self.connect_timeout_s)

    def chat(
        self,
        model,
        messages,
        *,
        format_schema=None,
        options=None,
        think=False,
        keep_alive="10m",
        timeout=None,
    ):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": bool(think),
            "keep_alive": keep_alive,
            "options": dict(options or {}),
        }
        if format_schema is not None:
            payload["format"] = format_schema
        response = self._request(
            "POST",
            "/api/chat",
            payload=payload,
            timeout=self.chat_timeout_s if timeout is None else timeout,
            model_tag=model,
        )
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise OllamaUnavailable("Ollama returned a chat response without text.")
        return response
