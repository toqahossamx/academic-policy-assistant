"""Send the same messages to a cloud model through OpenCode Go instead of Ollama."""

import json
import urllib.error
import urllib.request
import uuid

from .errors import CloudRefused, CloudUnavailable

URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
# These models think before they answer, and that counts towards the reply limit.
THINKING_TOKENS = 4000
PROBLEMS = {
    401: "OpenCode did not accept the API key. An admin can change it in Settings.",
    403: "OpenCode refused this model. Check that the Go subscription is active and that "
    "its privacy settings allow the model.",
    429: "The OpenCode usage limit is reached. Try again later or choose a local model.",
}


class OpenCodeClient:
    def __init__(self, api_key, *, chat_timeout_s=180):
        self.api_key = api_key
        self.chat_timeout_s = chat_timeout_s
        # shortcut: one ID for the whole app; send one per chat if OpenCode asks for it.
        self.session = uuid.uuid4().hex

    def chat(
        self,
        model,
        messages,
        *,
        format_schema=None,
        options=None,
        timeout=None,
        **_ollama_only,
    ):
        """Take the arguments of OllamaClient.chat and return a reply in its format."""
        if not self.api_key:
            raise CloudRefused(
                "There is no OpenCode API key yet. An admin can add one in Settings."
            )
        options = options or {}
        payload = {
            "model": model,
            "messages": messages,
            "reasoning_effort": "low",
            "max_tokens": options.get("num_predict", 0) + THINKING_TOKENS,
        }
        for key in ("temperature", "top_p", "seed"):
            if key in options:
                payload[key] = options[key]
        if format_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": True,
                    "schema": format_schema,
                },
            }
        request = urllib.request.Request(
            URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "policy-desk/1.0",
                "x-opencode-session": self.session,
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout or self.chat_timeout_s
            ) as response:
                reply = json.loads(response.read())
            content = reply["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            error = CloudRefused if exc.code in PROBLEMS else CloudUnavailable
            problem = PROBLEMS.get(exc.code, "OpenCode could not answer.")
            raise error(problem, detail=f"HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            raise CloudUnavailable(
                "Could not reach OpenCode. Check your internet connection.",
                detail=str(exc),
            ) from exc
        except (ValueError, LookupError, TypeError) as exc:
            raise CloudUnavailable(
                "OpenCode sent a reply the app could not read.", detail=repr(exc)
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise CloudUnavailable("OpenCode sent an empty reply.")
        usage = reply.get("usage") or {}
        return {
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }
