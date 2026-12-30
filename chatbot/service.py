"""Chatbot orchestration, bounded session memory and public API."""

import json
import threading
import time
from dataclasses import dataclass, field
from itertools import zip_longest

from .config import find_model, is_cloud, load_config, resolve_model
from .errors import (
    CloudRefused,
    InputError,
    OllamaUnavailable,
    RetrievalUnavailable,
    ServiceUnavailable,
    UnknownModelError,
)
from .ollama import OllamaClient
from .opencode import OpenCodeClient
from .prompts import (
    CHAT_SCHEMA,
    LABEL_SCHEMA,
    OUTPUT_SCHEMA,
    PROMPT_VARIANTS,
    REWRITE_SCHEMA,
    build_answer_messages,
    build_chat_messages,
    build_label_messages,
    build_repair_messages,
    build_rewrite_messages,
)
from .validation import (
    clean_chat_reply,
    format_conflict_answer,
    label_to_id,
    parse_output,
    prepare_passages,
    source_records,
    split_sentences,
    validate_model_output,
    validate_retrieval_result,
)

FIXED_REFUSAL_MESSAGE = (
    "I couldn't find a current policy about that. Try adding a detail, such as "
    "the exam, fee or deadline you mean, or ask the policy office."
)
NOT_COVERED_MESSAGE = (
    "I found policies on similar topics, but none of them answer your question. "
    "The policy office can help with this one."
)
UNVERIFIED_MESSAGE = (
    "I found policies that may apply, but I couldn't confirm an answer against "
    "their text, so I'd rather not guess. Try asking in a different way, or check "
    "with the policy office."
)
CHAT_FALLBACK_MESSAGE = (
    "I can help with questions about university policies, such as exams, fees or "
    "attendance. What would you like to know?"
)


@dataclass(frozen=True)
class Turn:
    question: str
    standalone_query: str
    status: str
    # Only chat replies and clarifying questions. Policy answers are never kept,
    # so an outdated rule cannot come back from memory.
    reply: str = ""


@dataclass
class Session:
    """One conversation."""

    last_used: float
    turns: list[Turn] = field(default_factory=list)
    model: str | None = None


class SessionStore:
    """Lock-protected bounded in-memory session memory."""

    def __init__(
        self,
        *,
        max_turns=4,
        max_sessions=100,
        ttl_minutes=60,
        clock=None,
    ):
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_minutes * 60
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._sessions = {}

    def _prune_expired_locked(self, now):
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_used >= self.ttl_seconds
        ]
        for session_id in expired:
            del self._sessions[session_id]

    def _get_or_create_locked(self, session_id, now):
        self._prune_expired_locked(now)
        session = self._sessions.get(session_id)
        if session is None:
            if len(self._sessions) >= self.max_sessions:
                oldest = min(
                    self._sessions,
                    key=lambda key: self._sessions[key].last_used,
                )
                del self._sessions[oldest]
            session = Session(last_used=now)
            self._sessions[session_id] = session
        else:
            session.last_used = now
        return session

    def _get_locked(self, session_id, now):
        self._prune_expired_locked(now)
        session = self._sessions.get(session_id)
        if session is not None:
            session.last_used = now
        return session

    def model(self, session_id):
        now = self._clock()
        with self._lock:
            session = self._get_locked(session_id, now)
            return None if session is None else session.model

    def set_model(self, session_id, model):
        now = self._clock()
        with self._lock:
            session = self._get_or_create_locked(session_id, now)
            session.model = model

    def append(self, session_id, turn):
        now = self._clock()
        with self._lock:
            session = self._get_or_create_locked(session_id, now)
            session.turns.append(turn)
            if len(session.turns) > self.max_turns:
                session.turns = session.turns[-self.max_turns :]

    def turns(self, session_id):
        now = self._clock()
        with self._lock:
            session = self._get_locked(session_id, now)
            if session is None:
                return []
            return list(session.turns)

    def clear(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)

    def count(self):
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._sessions)


class ChatbotService:
    def __init__(self, config, *, client=None, retrieve_fn=None, clock=None):
        self.config = config
        self.client = client or OllamaClient.from_config(config)
        self.cloud_client = OpenCodeClient(
            config["opencode_api_key"].strip(),
            chat_timeout_s=config["ollama"]["chat_timeout_s"],
        )
        self._retrieve_fn = retrieve_fn
        memory = config["memory"]
        self.sessions = SessionStore(
            max_turns=memory["max_turns"],
            max_sessions=memory["max_sessions"],
            ttl_minutes=memory["ttl_minutes"],
            clock=clock,
        )
        self.retrieval_mode = config["retrieval"]["mode"]
        self.budget = config["retrieval"]["budget"]
        self._session_locks = [threading.Lock() for _ in range(64)]

    def _lock_for(self, session_id):
        return self._session_locks[hash(session_id) % len(self._session_locks)]

    def _validate_session_id(self, session_id):
        if not isinstance(session_id, str) or not session_id.strip():
            raise InputError("session_id must be a non-empty string.")
        return session_id

    def _validate_question(self, question):
        if not isinstance(question, str) or not question.strip():
            raise InputError("Question is required.", code="input_empty")
        return question.strip()

    def clear_session(self, session_id):
        self._validate_session_id(session_id)
        with self._lock_for(session_id):
            self.sessions.clear(session_id)

    def set_model(self, session_id, model):
        self._validate_session_id(session_id)
        if not isinstance(model, str) or find_model(self.config, model) is None:
            raise UnknownModelError(f"Unknown model: {model}")
        with self._lock_for(session_id):
            self.sessions.set_model(session_id, model)

    def answer(self, question, session_id):
        return self.public(self.respond(question, session_id))

    @staticmethod
    def public(detail):
        return {
            "answer": detail["answer"],
            "citations": list(detail["citations"]),
        }

    def _sample_retrieve(self, query, budget):
        # Backup without Ledia's ranking model: no relevance or conflict checks.
        from knowledge.api import candidates

        passages = prepare_passages(candidates(query, 3), budget=budget)
        return {"status": "found" if passages else "missing", "passages": passages}

    def _live_retrieve(self, query, budget):
        from retrieval.api import retrieve

        return retrieve(query, budget)

    def _retrieve(self, query):
        try:
            if self._retrieve_fn is not None:
                result = self._retrieve_fn(query, self.budget)
            elif self.retrieval_mode == "sample":
                result = self._sample_retrieve(query, self.budget)
            else:
                result = self._live_retrieve(query, self.budget)
        except RetrievalUnavailable:
            raise
        except Exception as exc:
            raise RetrievalUnavailable(f"Policy retrieval failed: {exc}") from exc
        return validate_retrieval_result(result)

    def _search(self, queries):
        """Search each distinct query; a conflict wins, otherwise merge by rank."""
        results = [self._retrieve(query) for query in dict.fromkeys(queries)]
        for result in results:
            if result["status"] == "conflict":
                return result
        ranks = zip_longest(*(result["passages"] for result in results))
        passages = [passage for rank in ranks for passage in rank if passage]
        return {"status": "found" if passages else "missing", "passages": passages}

    def _generation_options(self, *, rewrite=False):
        gen = self.config["generation"]
        return {
            "temperature": (
                gen["rewrite_temperature"] if rewrite else gen["temperature"]
            ),
            "top_p": gen["top_p"],
            "seed": gen["seed"],
            "num_predict": (
                gen["rewrite_num_predict"] if rewrite else gen["num_predict"]
            ),
            "num_ctx": gen["num_ctx"],
        }

    def _chat(self, model, messages, *, format_schema, options, timeout=None):
        gen = self.config["generation"]
        kwargs = {
            "model": model,
            "messages": messages,
            "format_schema": format_schema,
            "options": options,
            "think": gen["think"],
            "keep_alive": gen["keep_alive"],
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        cloud = is_cloud(self.config, model)
        client = self.cloud_client if cloud else self.client
        try:
            response = client.chat(**kwargs)
        except ServiceUnavailable:
            raise
        except Exception as exc:
            raise OllamaUnavailable(f"Ollama request failed: {exc}") from exc
        if not isinstance(response, dict):
            raise OllamaUnavailable("Ollama returned an unexpected response.")
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaUnavailable("Ollama returned a response without text.")
        return response

    def _understand(self, model, question, prior_questions, last_reply):
        """Return (is_policy, search query). Most failures mean: search as typed."""
        timeout = getattr(
            self.client,
            "rewrite_timeout_s",
            self.config["ollama"]["rewrite_timeout_s"],
        )
        try:
            response = self._chat(
                model,
                build_rewrite_messages(question, prior_questions, last_reply),
                format_schema=REWRITE_SCHEMA,
                options=self._generation_options(rewrite=True),
                timeout=timeout,
            )
            parsed, errors = parse_output(response["message"]["content"])
            if errors:
                raise ValueError("invalid JSON")
            is_policy = {"policy": True, "chat": False}[parsed["kind"]]
            query = parsed["query"].strip()
            if is_policy and not query:
                raise ValueError("empty query")
            return is_policy, query if is_policy else ""
        except CloudRefused:
            raise  # otherwise the student reads "no policy found"
        except Exception:
            return True, question

    def _chat_reply(
        self, model, question, prior_questions, last_reply, fallback, refusal=None
    ):
        """Let the model word a reply that contains no policy facts."""
        options = self._generation_options()
        # Conversation should vary; only policy answers need to be repeatable.
        options["temperature"] = 0.7
        del options["seed"]
        try:
            response = self._chat(
                model,
                build_chat_messages(question, prior_questions, last_reply, refusal),
                format_schema=CHAT_SCHEMA,
                options=options,
            )
            parsed, _ = parse_output(response["message"]["content"])
            reply = clean_chat_reply(parsed["reply"])
        except Exception:
            return fallback
        return fallback if not reply or self._states_rule(model, reply) else reply

    def _states_rule(self, model, text):
        """Judge by meaning whether text without a source claims a university rule."""
        try:
            response = self._chat(
                model,
                build_label_messages(text),
                format_schema=LABEL_SCHEMA,
                options=self._generation_options(rewrite=True),
            )
            parsed, _ = parse_output(response["message"]["content"])
            return parsed["label"] not in ("talk", "not_covered")
        except Exception:
            return True

    def _validate(self, model, content, passages):
        result, errors = validate_model_output(content, passages)
        if not errors:
            errors = [
                f"End this sentence with the [P#] marker of the policy that supports it, "
                f"or remove it: {sentence[:80]}"
                for sentence in result["uncited"]
                if self._states_rule(model, sentence)
            ]
        return (None if errors else result), errors

    def _keep_good_sentences(self, model, raw, passages):
        """Drop the sentences that fail on their own, so one does not spoil the rest."""

        def check(answer):
            return self._validate(
                model, json.dumps({**raw, "answer": answer}), passages
            )

        if not raw or not isinstance(raw.get("answer"), str):
            return None, ["There is no answer to keep."]
        sentences = split_sentences(raw["answer"])
        return check(" ".join(s for s in sentences if not check(s)[1]))

    @staticmethod
    def _emit(progress, stage):
        if progress is None:
            return
        try:
            progress(stage)
        except Exception:
            pass

    @staticmethod
    def _detail(
        status, answer, *, passages=(), citations=(), quotes=(), missing=(), reason=None
    ):
        return {
            "status": status,
            "answer": answer,
            "citations": list(citations),
            "sources": source_records(passages, citations, quotes),
            "passage_labels": label_to_id(passages),
            "missing": list(missing),
            "reason": reason,
        }

    def _generate(self, model, passages, ask, progress):
        """Return (checked result, failure reason, passages used).

        `ask(passages)` builds the prompt. A failed check gets one repair, then sentences
        that still fail are dropped. Passages that try to give the model instructions
        are dropped for one more attempt.
        """

        def attempt(messages, passages):
            response = self._chat(
                model,
                messages,
                format_schema=OUTPUT_SCHEMA,
                options=self._generation_options(),
            )
            self._emit(progress, "Checking quotes and sources")
            content = response["message"]["content"]
            raw, _ = parse_output(content)
            suspicious = bool(raw) and raw.get("injection_suspected") is True
            result, errors = self._validate(model, content, passages)
            return content, raw, suspicious, result, errors

        messages = ask(passages)
        content, raw, suspicious, result, errors = attempt(messages, passages)
        if errors and not suspicious:
            messages = build_repair_messages(messages, content, errors)
            content, raw, suspicious, result, errors = attempt(messages, passages)
            if errors and not suspicious:
                result, errors = self._keep_good_sentences(model, raw, passages)
        if not suspicious:
            return result, "validation_failed" if errors else None, passages

        suspects = raw.get("suspect_passage_ids")
        suspects = suspects if isinstance(suspects, list) else []
        safe = [
            passage
            for label, passage in zip(label_to_id(passages), passages)
            if label not in suspects and passage["passage_id"] not in suspects
        ]
        if safe and len(safe) < len(passages):
            *_, suspicious, result, errors = attempt(ask(safe), safe)
            if not errors and not suspicious:
                return result, None, safe
        return None, "injection_blocked", passages

    def respond(
        self, question, session_id, *, prompt_variant="few_shot", progress=None
    ):
        if prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"Unknown prompt variant: {prompt_variant}")
        question = self._validate_question(question)
        session_id = self._validate_session_id(session_id)
        with self._lock_for(session_id):
            return self._respond_locked(
                question, session_id, prompt_variant, progress=progress
            )

    def _respond_locked(self, question, session_id, prompt_variant, progress=None):
        model = self.sessions.model(session_id) or self.config["default_model"]
        resolve_model(self.config, model)
        turns = self.sessions.turns(session_id)
        last = turns[-1] if turns else None
        earlier = [turn.question for turn in turns]
        context = last and (
            last.reply
            or f"You answered a policy question about: {last.standalone_query}"
        )

        # 1. Is this a policy question, and what should we search for?
        self._emit(
            progress, "Resolving follow-up" if turns else "Understanding your question"
        )
        is_policy, query = self._understand(model, question, earlier, context)

        def finish(status, answer, **extra):
            """Remember the turn and return the reply."""
            reply = answer if status in ("chat", "clarify") else ""
            self.sessions.append(session_id, Turn(question, query, status, reply))
            return self._detail(status, answer, **extra)

        def talk(fallback, refusal=None):
            return self._chat_reply(
                model, question, earlier, context, fallback, refusal
            )

        def disagree(passages):
            ids = list(dict.fromkeys(p["passage_id"] for p in passages))
            return finish(
                "conflict",
                format_conflict_answer(passages),
                passages=passages,
                citations=ids,
            )

        if not is_policy:
            return finish("chat", talk(CHAT_FALLBACK_MESSAGE))

        # 2. Find the policies.
        self._emit(progress, "Searching current policies")
        # A follow-up such as "how many days?" is too vague to search as typed.
        # Small talk such as "hi" does not make the next question a follow-up.
        follow_up = any(turn.status != "chat" for turn in turns)
        found = self._search([query] if follow_up else [query, question])
        if found["status"] == "conflict":
            return disagree(prepare_passages(found["passages"]))
        passages = prepare_passages(found["passages"], budget=self.budget)
        if not passages:
            answer = talk(FIXED_REFUSAL_MESSAGE, "missing")
            return finish("insufficient", answer, reason="missing_evidence")

        # 3. Write an answer from them and check it.
        self._emit(progress, "Drafting answer")

        def ask(passages):
            return build_answer_messages(
                question,
                passages,
                variant=prompt_variant,
                prior_user_questions=earlier,
                clarifying_question=(
                    last.reply if last and last.status == "clarify" else None
                ),
            )

        result, failure, passages = self._generate(model, passages, ask, progress)
        if failure:
            # Not remembered, so a failed attempt cannot confuse the next question.
            return self._detail("insufficient", UNVERIFIED_MESSAGE, reason=failure)
        status = result["status"]
        if status == "conflict":
            by_id = {passage["passage_id"]: passage for passage in passages}
            return disagree([by_id[id_] for id_ in result["citation_ids"]])
        if status == "clarify":
            return finish("clarify", result["clarifying_question"])
        if status == "insufficient":
            answer = talk(NOT_COVERED_MESSAGE, "not_covered")
            return finish("insufficient", answer, reason="model_insufficient")
        return finish(
            status,
            result["answer"],
            passages=passages,
            citations=result["citation_ids"],
            quotes=result["citations"],
            missing=result["missing"],
        )


_default_service = None
_default_lock = threading.Lock()


def get_service():
    global _default_service
    with _default_lock:
        if _default_service is None:
            _default_service = ChatbotService(load_config())
        return _default_service


def answer(question, session_id):
    return get_service().answer(question, session_id)


def clear_session(session_id):
    get_service().clear_session(session_id)


def set_model(session_id, model):
    get_service().set_model(session_id, model)
