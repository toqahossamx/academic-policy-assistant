"""Deterministic evidence-gate validation and source rendering."""

import json
import re
import unicodedata

from .errors import RetrievalUnavailable
from .prompts import OUTPUT_SCHEMA, STATUS_VALUES

REQUIRED_PASSAGE_FIELDS = (
    "policy_id",
    "version",
    "passage_id",
    "title",
    "category",
    "text",
)
REQUIRED_OUTPUT_FIELDS = tuple(OUTPUT_SCHEMA["required"])
_HTML_RE = re.compile(
    r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?>",
    re.DOTALL,
)
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\([^)]*\)", re.DOTALL)
_URL_RE = re.compile(r"(?i)\b(?:https?://|ftp://|www\.)")
_MARKER_RE = re.compile(r"\[(P\d+)\]")
_MATERIAL_RE = re.compile(r"[A-Za-z0-9]")
_MARKER_AFTER_STOP_RE = re.compile(r"([.!?])((?:\s*\[P\d+\])+)")
_ABBREVIATION_RE = re.compile(r"\b(e\.g|i\.e|dr|mr|mrs|ms|prof|vs)\.", re.IGNORECASE)
_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        2,
    )
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90"}
_NUMBER_RE = re.compile(
    r"\d+(?:[.,]\d+)*|\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE
)


def strip_unsafe_text(text):
    """Normalize newlines and remove invisible/control Unicode and HTML tags."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = []
    for char in text:
        if char in "\n\t":
            cleaned.append(char)
            continue
        category = unicodedata.category(char)
        if category in ("Cf", "Cc"):
            continue
        cleaned.append(char)
    text = "".join(cleaned)
    text = _HTML_RE.sub("", text)
    return text.strip()


def normalize_quote(text):
    return re.sub(r"\s+", " ", text).strip()


sanitize_text = strip_unsafe_text


def _clean_passage(passage):
    if not isinstance(passage, dict):
        raise RetrievalUnavailable("Retrieval returned a non-object passage.")
    for field in REQUIRED_PASSAGE_FIELDS:
        if field not in passage:
            raise RetrievalUnavailable(f"Retrieval passage is missing '{field}'.")
    if not isinstance(passage["version"], int) or isinstance(
        passage["version"], bool
    ):
        raise RetrievalUnavailable("Retrieval passage version must be an integer.")
    for field in ("policy_id", "passage_id", "title", "category", "text"):
        value = passage[field]
        if not isinstance(value, str) or not value.strip():
            raise RetrievalUnavailable(
                f"Retrieval passage '{field}' must be a non-empty string."
            )
    cleaned = {
        "policy_id": strip_unsafe_text(passage["policy_id"]),
        "version": passage["version"],
        "passage_id": strip_unsafe_text(passage["passage_id"]),
        "title": strip_unsafe_text(passage["title"]),
        "category": strip_unsafe_text(passage["category"]),
        "text": strip_unsafe_text(passage["text"]),
    }
    if not all(
        cleaned[field]
        for field in ("policy_id", "passage_id", "title", "category", "text")
    ):
        raise RetrievalUnavailable("Retrieval passage became empty after sanitizing.")
    return cleaned


def _identity(passage):
    return (passage["policy_id"], passage["version"], passage["passage_id"])


def validate_retrieval_result(result):
    if not isinstance(result, dict):
        raise RetrievalUnavailable("Retrieval must return an object.")
    if result.get("status") not in ("found", "missing", "conflict"):
        raise RetrievalUnavailable("Retrieval status must be found, missing or conflict.")
    passages = result.get("passages")
    if not isinstance(passages, list):
        raise RetrievalUnavailable("Retrieval passages must be a list.")
    cleaned = [_clean_passage(passage) for passage in passages]
    status = result["status"]
    if status == "missing":
        if cleaned:
            raise RetrievalUnavailable("Retrieval 'missing' must not include passages.")
        return {"status": status, "passages": []}
    if status == "found":
        if not cleaned:
            raise RetrievalUnavailable("Retrieval 'found' must include passages.")
        return {"status": status, "passages": cleaned}
    distinct = {_identity(passage) for passage in cleaned}
    if len(distinct) < 2:
        raise RetrievalUnavailable(
            "Retrieval 'conflict' must include at least two distinct passages."
        )
    return {"status": status, "passages": cleaned}


def prepare_passages(passages, budget=None):
    """Dedupe, sanitize and keep whole passages within an optional character budget."""
    if budget is not None and (
        not isinstance(budget, int) or isinstance(budget, bool) or budget < 1
    ):
        raise ValueError("budget must be a positive integer or None.")
    prepared = []
    seen = set()
    used = 0
    for raw in passages:
        passage = _clean_passage(raw)
        identity = _identity(passage)
        if identity in seen:
            continue
        seen.add(identity)
        text_len = len(passage["text"])
        if budget is not None and used + text_len > budget:
            continue
        prepared.append(passage)
        used += text_len
    return prepared


def source_records(passages, citation_ids, quotes=()):
    """`quotes` are the checked {"passage_id", "quote"} citations, if there are any."""
    by_id = {passage["passage_id"]: passage for passage in passages}
    records = []
    for passage_id in citation_ids:
        passage = by_id.get(passage_id)
        if passage:
            records.append(
                {
                    "title": passage["title"],
                    "policy_id": passage["policy_id"],
                    "version": passage["version"],
                    "passage_id": passage["passage_id"],
                    "quote": " … ".join(
                        dict.fromkeys(
                            q["quote"] for q in quotes if q["passage_id"] == passage_id
                        )
                    ),
                }
            )
    return records


def format_conflict_answer(passages):
    lines = [
        "I found current policies that disagree on this, so please check with the "
        "policy office before you rely on either one:\n"
    ]
    for passage in passages:
        lines.append(
            f"- {passage['title']} (version {passage['version']}): \"{passage['text']}\""
        )
    return "\n".join(lines)


def parse_output(content):
    try:
        parsed = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        return None, [f"Output is not valid JSON: {exc}"]
    if not isinstance(parsed, dict):
        return None, ["Output JSON must be an object."]
    return parsed, []


def _validate_output_types(data):
    errors = []
    missing = [field for field in REQUIRED_OUTPUT_FIELDS if field not in data]
    if missing:
        errors.append("Missing required fields: " + ", ".join(missing))
    extra = sorted(set(data) - set(REQUIRED_OUTPUT_FIELDS))
    if extra:
        errors.append("Unexpected fields: " + ", ".join(extra))
    if data.get("status") not in STATUS_VALUES:
        errors.append(
            "status must be one of: " + ", ".join(STATUS_VALUES)
        )
    for field in ("answer", "clarifying_question"):
        if not isinstance(data.get(field), str):
            errors.append(f"{field} must be a string.")
    if not isinstance(data.get("citations"), list):
        errors.append("citations must be a list.")
    if not isinstance(data.get("missing"), list) or not all(
        isinstance(item, str) for item in (data.get("missing") or [])
    ):
        errors.append("missing must be a list of strings.")
    if not isinstance(data.get("injection_suspected"), bool):
        errors.append("injection_suspected must be a boolean.")
    if not isinstance(data.get("suspect_passage_ids"), list) or not all(
        isinstance(item, str)
        for item in (data.get("suspect_passage_ids") or [])
    ):
        errors.append("suspect_passage_ids must be a list of strings.")
    return errors


def _label_to_id(passages):
    return {f"P{i}": passage["passage_id"] for i, passage in enumerate(passages, 1)}


def _sentences(answer):
    text = _MARKER_AFTER_STOP_RE.sub(r"\2\1", answer.strip())
    text = _ABBREVIATION_RE.sub(r"\1", text)
    return re.split(r"(?<=[.!?])\s+|\n+", text)


def _numbers(text):
    return {
        _NUMBER_WORDS.get(number.lower(), number.replace(",", ""))
        for number in _NUMBER_RE.findall(text)
    }


def clean_chat_reply(reply):
    """Return safe plain text for a reply without sources, or None."""
    reply = strip_unsafe_text(reply) if isinstance(reply, str) else ""
    unsafe = (
        not reply
        or _numbers(reply)
        or _MARKER_RE.search(reply)
        or _MARKDOWN_LINK_RE.search(reply)
        or _URL_RE.search(reply)
    )
    return None if unsafe else reply


def _validate_markers(answer, passages, citations):
    """Return errors, and the sentences without a source that still need judging."""
    errors = []
    uncited = []
    citation_ids = {citation["passage_id"] for citation in citations}
    titles = {passage["passage_id"]: passage["title"] for passage in passages}
    label_to_id = _label_to_id(passages)
    all_markers = _MARKER_RE.findall(answer)
    for marker in all_markers:
        if marker not in label_to_id:
            errors.append(f"Unknown passage marker [{marker}].")
        elif label_to_id[marker] not in citation_ids:
            errors.append(
                f"Marker [{marker}] does not map to a verified citation entry."
            )
    if not all_markers:
        errors.append("The answer has no [P#] citation marker.")
    for sentence in _sentences(answer):
        plain = _MARKER_RE.sub("", sentence)
        if not _MATERIAL_RE.search(plain):
            continue
        markers = _MARKER_RE.findall(sentence)
        if not markers:
            if _numbers(sentence):
                errors.append(f"Sentence has a number but no [P#] marker: {sentence[:80]}")
            else:
                uncited.append(sentence)
            continue
        cited_ids = {label_to_id.get(marker) for marker in markers}
        evidence = " ".join(
            [titles[passage_id] for passage_id in cited_ids if passage_id]
            + [c["quote"] for c in citations if c["passage_id"] in cited_ids]
        )
        # "one" is often a pronoun, so count it as a number only in the evidence.
        evidence = re.sub(r"\bone\b", "1", evidence, flags=re.IGNORECASE)
        unsupported = sorted(_numbers(plain) - _numbers(evidence))
        if unsupported:
            errors.append(
                f"Numbers not found in the cited quotes ({', '.join(unsupported)}): "
                f"{sentence[:80]}"
            )
    return errors, uncited


def validate_output_data(data, passages):
    errors = _validate_output_types(data)
    if errors:
        return None, errors

    passage_by_id = {passage["passage_id"]: passage for passage in passages}
    valid_ids = set(passage_by_id)
    # The model sees labels such as P1; everything after this uses real IDs.
    label_to_id = _label_to_id(passages)

    suspect_ids = []
    for label in data["suspect_passage_ids"]:
        passage_id = label_to_id.get(label, label)
        if passage_id not in valid_ids:
            errors.append(f"Unknown suspect passage ID: {passage_id}")
        elif passage_id not in suspect_ids:
            suspect_ids.append(passage_id)

    citations = []
    citation_ids = []
    for index, item in enumerate(data["citations"]):
        if not isinstance(item, dict):
            errors.append(f"citations[{index}] must be an object.")
            continue
        if set(item) != {"passage_id", "quote"}:
            errors.append(
                f"citations[{index}] must contain only passage_id and quote."
            )
            continue
        passage_id = item.get("passage_id")
        if isinstance(passage_id, str):
            passage_id = label_to_id.get(passage_id, passage_id)
        quote = item.get("quote")
        if not isinstance(passage_id, str) or passage_id not in valid_ids:
            errors.append(
                f"citations[{index}].passage_id is not from this turn: {passage_id}"
            )
            continue
        if not isinstance(quote, str) or not normalize_quote(quote):
            errors.append(f"citations[{index}].quote must be a non-empty string.")
            continue
        passage = passage_by_id[passage_id]
        if normalize_quote(quote) not in normalize_quote(passage["text"]):
            errors.append(
                f"citations[{index}].quote is not an exact substring of passage {passage_id}."
            )
            continue
        citations.append({"passage_id": passage_id, "quote": quote.strip()})
        if passage_id not in citation_ids:
            citation_ids.append(passage_id)

    status = data.get("status")
    answer = data.get("answer", "").strip()
    missing = [item.strip() for item in data.get("missing", []) if item.strip()]
    clarifying_question = data.get("clarifying_question", "").strip()

    for field_name, text in (
        ("answer", answer),
        ("clarifying_question", clarifying_question),
    ):
        if text and (
            _HTML_RE.search(text)
            or _MARKDOWN_LINK_RE.search(text)
            or _URL_RE.search(text)
        ):
            errors.append(
                f"{field_name} must not contain HTML, Markdown links/images, or URLs."
            )

    uncited = []
    if status in ("answer", "partial"):
        if not citations:
            errors.append(f"status '{status}' requires at least one valid citation.")
        if not answer:
            errors.append(f"status '{status}' requires non-empty answer text.")
        elif citations:
            marker_errors, uncited = _validate_markers(answer, passages, citations)
            errors.extend(marker_errors)
    if status == "partial" and not missing:
        errors.append("status 'partial' requires at least one missing item.")
    if status == "clarify":
        if citations:
            errors.append("status 'clarify' must not include citations.")
        if not clarifying_question:
            errors.append("status 'clarify' requires a clarifying_question.")
    if status == "insufficient" and citations:
        errors.append("status 'insufficient' must not include citations.")
    if status == "conflict":
        if len(citation_ids) < 2:
            errors.append(
                "status 'conflict' requires at least two distinct cited passages."
            )

    if errors:
        return None, errors
    return {
        "status": status,
        "answer": answer,
        "citations": citations,
        "citation_ids": citation_ids,
        "missing": missing,
        "clarifying_question": clarifying_question,
        "injection_suspected": data["injection_suspected"],
        "suspect_passage_ids": suspect_ids,
        "uncited": uncited,
    }, []


def validate_model_output(content, passages):
    parsed, errors = parse_output(content)
    if errors:
        return None, errors
    return validate_output_data(parsed, passages)
