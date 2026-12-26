"""Chatbot orchestration, bounded session memory and public API."""

import threading
import time
from dataclasses import dataclass
from importlib import import_module
from itertools import zip_longest

from .config import find_model, load_config, resolve_model
from .errors import (
    InputError,
    OllamaUnavailable,
    RetrievalUnavailable,
    ServiceUnavailable,
    UnknownModelError,
)
from .ollama import OllamaClient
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
    parse_output,
    prepare_passages,
    source_records,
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
USAGE_FIELDS = (
    "prompt_eval_count",
    "eval_count",
    "prompt_eval_duration",
    "eval_duration",
    "load_duration",
    "total_duration",
)


@dataclass(frozen=True)
class Turn:
    question: str
    standalone_query: str
    status: str
    citations: tuple
    model: str | None
    clarifying_question: str
    timestamp: float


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
            for session_id, entry in self._sessions.items()
            if now - entry["last_used"] >= self.ttl_seconds
        ]
        for session_id in expired:
            del self._sessions[session_id]

    def _get_or_create_locked(self, session_id, now):
        self._prune_expired_locked(now)
        entry = self._sessions.get(session_id)
        if entry is None:
            if len(self._sessions) >= self.max_sessions:
                oldest = min(
                    self._sessions,
                    key=lambda key: self._sessions[key]["last_used"],
                )
                del self._sessions[oldest]
            entry = {"turns": [], "model": None, "last_used": now}
            self._sessions[session_id] = entry
        else:
            entry["last_used"] = now
        return entry

    def _get_locked(self, session_id, now):
        self._prune_expired_locked(now)
        entry = self._sessions.get(session_id)
        if entry is not None:
            entry["last_used"] = now
        return entry

    def model(self, session_id):
        now = self._clock()
        with self._lock:
            entry = self._get_locked(session_id, now)
            return None if entry is None else entry["model"]

    def set_model(self, session_id, model):
        now = self._clock()
        with self._lock:
            entry = self._get_or_create_locked(session_id, now)
            entry["model"] = model

    def append(self, session_id, turn):
        now = self._clock()
        with self._lock:
            entry = self._get_or_create_locked(session_id, now)
            entry["turns"].append(turn)
            if len(entry["turns"]) > self.max_turns:
                entry["turns"] = entry["turns"][-self.max_turns :]

    def turns(self, session_id):
        now = self._clock()
        with self._lock:
            entry = self._get_locked(session_id, now)
            if entry is None:
                return []
            return list(entry["turns"])

    def clear(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)

    def now(self):
        return self._clock()

    def count(self):
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._sessions)


class ChatbotService:
    def __init__(self, config, *, client=None, retrieve_fn=None, clock=None):
        self.config = config
        self.client = client or OllamaClient.from_config(config)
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
        # shortcut: no relevance or conflict checks, use "live" once Member 2's retrieve() exists
        from knowledge.api import candidates

        passages = prepare_passages(candidates(query, 3), budget=budget)
        return {"status": "found" if passages else "missing", "passages": passages}

    def _live_retrieve(self, query, budget):
        try:
            module = import_module("retrieval")
        except Exception as exc:
            raise RetrievalUnavailable(
                f"Policy retrieval module is unavailable: {exc}"
            ) from exc
        retrieve = getattr(module, "retrieve", None)
        if not callable(retrieve):
            raise RetrievalUnavailable(
                "Member 2 retrieval.retrieve(query, budget) is not implemented yet."
            )
        try:
            return retrieve(query, budget)
        except RetrievalUnavailable:
            raise
        except Exception as exc:
            raise RetrievalUnavailable(
                f"Policy retrieval failed: {exc}"
            ) from exc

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
            raise RetrievalUnavailable(
                f"Policy retrieval failed: {exc}"
            ) from exc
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
        try:
            response = self.client.chat(**kwargs)
        except ServiceUnavailable:
            raise
        except Exception as exc:
            raise OllamaUnavailable(f"Ollama request failed: {exc}") from exc
        if not isinstance(response, dict):
            raise OllamaUnavailable("Ollama returned an unexpected response.")
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise OllamaUnavailable("Ollama returned a response without text.")
        return response

    @staticmethod
    def _usage(response):
        return {
            key: response[key] for key in USAGE_FIELDS if key in response
        }

    def _understand(self, model, question, prior_questions, last_reply):
        """Return (is_policy, search query, ms). A failure means: search as typed."""
        timeout = getattr(
            self.client,
            "rewrite_timeout_s",
            self.config["ollama"]["rewrite_timeout_s"],
        )
        start = time.perf_counter()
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
            return is_policy, query, round((time.perf_counter() - start) * 1000, 2)
        except Exception:
            return True, question, None

    def _chat_reply(self, model, question, prior_questions, last_reply, fallback, refusal=None):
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
                f"This sentence states a rule but has no [P#] marker: {sentence[:80]}"
                for sentence in result["uncited"]
                if self._states_rule(model, sentence)
            ]
        return (None if errors else result), errors

    @staticmethod
    def _emit(progress, stage):
        if progress is None:
            return
        try:
            progress(stage)
        except Exception:
            pass

    @staticmethod
    def _labels(passages):
        return {
            f"P{index}": passage["passage_id"]
            for index, passage in enumerate(passages, 1)
        }

    def _base_detail(
        self,
        *,
        status,
        answer,
        citations,
        model=None,
        prompt_variant="few_shot",
        retrieval_status="found",
        missing=(),
        clarifying_question="",
        reason=None,
        injection_suspected=False,
        usage=None,
        timings=None,
        sources=None,
        passage_labels=None,
    ):
        return {
            "status": status,
            "retrieval_status": retrieval_status,
            "retrieval_mode": self.retrieval_mode,
            "answer": answer,
            "citations": list(citations),
            "sources": list(sources or []),
            "passage_labels": dict(passage_labels or {}),
            "missing": list(missing),
            "clarifying_question": clarifying_question,
            "model": model,
            "prompt_variant": prompt_variant,
            "usage": dict(usage or {}),
            "timings": dict(timings or {}),
            "reason": reason,
            "injection_suspected": bool(injection_suspected),
        }

    def _store_turn(
        self,
        session_id,
        *,
        question,
        standalone_query,
        status,
        citations,
        model,
        clarifying_question="",
    ):
        self.sessions.append(
            session_id,
            Turn(
                question=question,
                standalone_query=standalone_query,
                status=status,
                citations=tuple(citations),
                model=model,
                clarifying_question=clarifying_question,
                timestamp=self.sessions.now(),
            ),
        )

    def _run_injection_retry(
        self,
        *,
        model,
        question,
        prepared,
        suspects,
        prior_questions,
        clarify_question,
        prompt_variant,
        usage,
        timings,
        progress=None,
    ):
        valid_ids = {passage["passage_id"] for passage in prepared}
        labels = self._labels(prepared)
        clean_suspects = []
        for suspect in suspects:
            suspect = labels.get(suspect, suspect) if isinstance(suspect, str) else None
            if (
                isinstance(suspect, str)
                and suspect in valid_ids
                and suspect not in clean_suspects
            ):
                clean_suspects.append(suspect)
        if not clean_suspects:
            return None, "injection_blocked", usage, timings, prepared
        remaining = [
            passage
            for passage in prepared
            if passage["passage_id"] not in set(clean_suspects)
        ]
        if not remaining:
            return None, "injection_blocked", usage, timings, prepared
        retry_messages = build_answer_messages(
            question,
            remaining,
            variant=prompt_variant,
            prior_user_questions=prior_questions,
            clarifying_question=clarify_question,
        )
        start = time.perf_counter()
        response = self._chat(
            model,
            retry_messages,
            format_schema=OUTPUT_SCHEMA,
            options=self._generation_options(rewrite=False),
        )
        timings["injection_retry_ms"] = round(
            (time.perf_counter() - start) * 1000, 2
        )
        usage = self._usage(response)
        self._emit(progress, "Checking quotes and sources")
        result, errors = self._validate(
            model, response["message"]["content"], remaining
        )
        if errors or result["injection_suspected"]:
            return None, "injection_blocked", usage, timings, prepared
        return result, None, usage, timings, remaining

    def _generate_validated(
        self,
        *,
        model,
        question,
        prepared,
        prior_questions,
        clarify_question,
        prompt_variant,
        progress=None,
    ):
        messages = build_answer_messages(
            question,
            prepared,
            variant=prompt_variant,
            prior_user_questions=prior_questions,
            clarifying_question=clarify_question,
        )
        start = time.perf_counter()
        response = self._chat(
            model,
            messages,
            format_schema=OUTPUT_SCHEMA,
            options=self._generation_options(rewrite=False),
        )
        timings = {"chat_ms": round((time.perf_counter() - start) * 1000, 2)}
        usage = self._usage(response)
        content = response["message"]["content"]
        self._emit(progress, "Checking quotes and sources")
        result, errors = self._validate(model, content, prepared)

        if errors:
            raw, _ = parse_output(content)
            if isinstance(raw, dict) and raw.get("injection_suspected") is True:
                suspects = raw.get("suspect_passage_ids")
                return self._run_injection_retry(
                    model=model,
                    question=question,
                    prepared=prepared,
                    suspects=suspects if isinstance(suspects, list) else [],
                    prior_questions=prior_questions,
                    clarify_question=clarify_question,
                    prompt_variant=prompt_variant,
                    usage=usage,
                    timings=timings,
                    progress=progress,
                )
            repair_messages = build_repair_messages(messages, content, errors)
            start = time.perf_counter()
            response = self._chat(
                model,
                repair_messages,
                format_schema=OUTPUT_SCHEMA,
                options=self._generation_options(rewrite=False),
            )
            timings["repair_ms"] = round(
                (time.perf_counter() - start) * 1000, 2
            )
            usage = self._usage(response)
            content = response["message"]["content"]
            self._emit(progress, "Checking quotes and sources")
            result, errors = self._validate(model, content, prepared)
            if errors:
                return None, "validation_failed", usage, timings, prepared

        if result["injection_suspected"]:
            return self._run_injection_retry(
                model=model,
                question=question,
                prepared=prepared,
                suspects=result["suspect_passage_ids"],
                prior_questions=prior_questions,
                clarify_question=clarify_question,
                prompt_variant=prompt_variant,
                usage=usage,
                timings=timings,
                progress=progress,
            )

        return result, None, usage, timings, prepared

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
        selected_model = (
            self.sessions.model(session_id) or self.config["default_model"]
        )
        resolve_model(self.config, selected_model)
        turns = self.sessions.turns(session_id)
        prior_questions = [turn.question for turn in turns]
        # Safe to remember: clarifying questions and chat replies hold no policy facts.
        last_reply = turns[-1].clarifying_question if turns else None
        if turns and not last_reply:
            last_reply = (
                f"You answered a policy question about: {turns[-1].standalone_query}"
            )
        clarify_question = (
            last_reply if turns and turns[-1].status == "clarify" else None
        )

        def refuse(refusal, fallback):
            return self._chat_reply(
                selected_model, question, prior_questions, last_reply, fallback, refusal
            )

        timings = {}
        self._emit(
            progress, "Resolving follow-up" if turns else "Understanding your question"
        )
        is_policy, standalone_query, rewrite_ms = self._understand(
            selected_model, question, prior_questions, last_reply
        )
        if rewrite_ms is not None:
            timings["rewrite_ms"] = rewrite_ms

        if not is_policy:
            answer = self._chat_reply(
                selected_model, question, prior_questions, last_reply, CHAT_FALLBACK_MESSAGE
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query="",
                status="chat",
                citations=[],
                model=selected_model,
                clarifying_question=answer,
            )
            return self._base_detail(
                status="chat",
                answer=answer,
                citations=[],
                model=selected_model,
                prompt_variant=prompt_variant,
                retrieval_status="not_needed",
                timings=timings,
            )

        self._emit(progress, "Searching current policies")
        # A follow-up such as "how many days?" is too vague to search as typed.
        queries = [standalone_query] if turns else [standalone_query, question]
        retrieval = self._search(queries)
        retrieval_status = retrieval["status"]

        if retrieval_status == "missing":
            detail = self._base_detail(
                status="insufficient",
                answer=refuse("missing", FIXED_REFUSAL_MESSAGE),
                citations=[],
                model=None,
                prompt_variant=prompt_variant,
                retrieval_status="missing",
                reason="missing_evidence",
                timings=timings,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="insufficient",
                citations=[],
                model=None,
            )
            return detail

        if retrieval_status == "conflict":
            passages = prepare_passages(retrieval["passages"], budget=None)
            citation_ids = []
            for passage in passages:
                if passage["passage_id"] not in citation_ids:
                    citation_ids.append(passage["passage_id"])
            detail = self._base_detail(
                status="conflict",
                answer=format_conflict_answer(passages),
                citations=citation_ids,
                sources=source_records(passages, citation_ids),
                passage_labels=self._labels(passages),
                model=None,
                prompt_variant=prompt_variant,
                retrieval_status="conflict",
                timings=timings,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="conflict",
                citations=citation_ids,
                model=None,
            )
            return detail

        prepared = prepare_passages(retrieval["passages"], budget=self.budget)
        if not prepared:
            detail = self._base_detail(
                status="insufficient",
                answer=FIXED_REFUSAL_MESSAGE,
                citations=[],
                model=None,
                prompt_variant=prompt_variant,
                retrieval_status="found",
                reason="no_usable_passage",
                timings=timings,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="insufficient",
                citations=[],
                model=None,
            )
            return detail

        self._emit(progress, "Drafting answer")
        result, failure, usage, chat_timings, prepared = self._generate_validated(
            model=selected_model,
            question=question,
            prepared=prepared,
            prior_questions=prior_questions,
            clarify_question=clarify_question,
            prompt_variant=prompt_variant,
            progress=progress,
        )
        timings.update(chat_timings)

        if failure:
            detail = self._base_detail(
                status="insufficient",
                answer=UNVERIFIED_MESSAGE,
                citations=[],
                model=selected_model,
                prompt_variant=prompt_variant,
                retrieval_status="found",
                reason=failure,
                injection_suspected=(failure == "injection_blocked"),
                usage=usage,
                timings=timings,
                passage_labels=self._labels(prepared),
            )
            return detail

        status = result["status"]
        by_id = {passage["passage_id"]: passage for passage in prepared}
        labels = self._labels(prepared)

        if status == "conflict":
            conflict_passages = [
                by_id[passage_id]
                for passage_id in result["citation_ids"]
                if passage_id in by_id
            ]
            answer = format_conflict_answer(conflict_passages)
            citations = list(result["citation_ids"])
            detail = self._base_detail(
                status="conflict",
                answer=answer,
                citations=citations,
                sources=source_records(prepared, citations),
                passage_labels=labels,
                model=selected_model,
                prompt_variant=prompt_variant,
                retrieval_status="found",
                usage=usage,
                timings=timings,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="conflict",
                citations=citations,
                model=selected_model,
            )
            return detail

        if status == "clarify":
            answer = result["clarifying_question"]
            detail = self._base_detail(
                status="clarify",
                answer=answer,
                citations=[],
                model=selected_model,
                prompt_variant=prompt_variant,
                retrieval_status="found",
                clarifying_question=answer,
                usage=usage,
                timings=timings,
                passage_labels=labels,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="clarify",
                citations=[],
                model=selected_model,
                clarifying_question=answer,
            )
            return detail

        if status == "insufficient":
            detail = self._base_detail(
                status="insufficient",
                answer=refuse("not_covered", NOT_COVERED_MESSAGE),
                citations=[],
                model=selected_model,
                prompt_variant=prompt_variant,
                retrieval_status="found",
                missing=result["missing"],
                reason="model_insufficient",
                usage=usage,
                timings=timings,
                passage_labels=labels,
            )
            self._store_turn(
                session_id,
                question=question,
                standalone_query=standalone_query,
                status="insufficient",
                citations=[],
                model=selected_model,
            )
            return detail

        citations = list(result["citation_ids"])
        detail = self._base_detail(
            status=status,
            answer=result["answer"],
            citations=citations,
            sources=source_records(prepared, citations, result["citations"]),
            passage_labels=labels,
            model=selected_model,
            prompt_variant=prompt_variant,
            retrieval_status="found",
            missing=result["missing"],
            usage=usage,
            timings=timings,
        )
        self._store_turn(
            session_id,
            question=question,
            standalone_query=standalone_query,
            status=status,
            citations=citations,
            model=selected_model,
        )
        return detail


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
