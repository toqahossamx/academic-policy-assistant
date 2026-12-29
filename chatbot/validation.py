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


def _clean_passage(passage):
    if not isinstance(passage, dict):
        raise RetrievalUnavailable("Retrieval returned a non-object passage.")
    for field in REQUIRED_PASSAGE_FIELDS:
        if field not in passage:
            raise RetrievalUnavailable(f"Retrieval passage is missing '{field}'.")
    if not isinstance(passage["version"], int) or isinstance(passage["version"], bool):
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
        raise RetrievalUnavailable(
            "Retrieval status must be found, missing or conflict."
        )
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
            f'- {passage["title"]} (version {passage["version"]}): "{passage["text"]}"'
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
        errors.append("status must be one of: " + ", ".join(STATUS_VALUES))
    for field in ("answer", "clarifying_question"):
        if not isinstance(data.get(field), str):
            errors.append(f"{field} must be a string.")
    if not isinstance(data.get("citations"), list):
        errors.append("citations must be a list.")
    if not isinstance(data.get("injection_suspected"), bool):
        errors.append("injection_suspected must be a boolean.")
    for field in ("missing", "suspect_passage_ids"):
        items = data.get(field)
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            errors.append(f"{field} must be a list of strings.")
    return errors


def label_to_id(passages):
    return {f"P{i}": passage["passage_id"] for i, passage in enumerate(passages, 1)}


def split_sentences(answer):
    text = _MARKER_AFTER_STOP_RE.sub(r"\2\1", answer.strip())
    # Hide the dots in "e.g." and similar while splitting.
    text = _ABBREVIATION_RE.sub(lambda m: m[0].replace(".", "\0"), text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.replace("\0", ".") for part in parts]


def _numbers(text):
    return {
        _NUMBER_WORDS.get(number.lower(), number.replace(",", ""))
        for number in _NUMBER_RE.findall(text)
    }


def _has_markup(text):
    return any(p.search(text) for p in (_HTML_RE, _MARKDOWN_LINK_RE, _URL_RE))


def clean_chat_reply(reply):
    """Return safe plain text for a reply without sources, or None."""
    reply = strip_unsafe_text(reply) if isinstance(reply, str) else ""
    if not reply or _numbers(reply) or _MARKER_RE.search(reply) or _has_markup(reply):
        return None
    return reply


def _check_sentences(answer, passages, citations):
    """Return errors, and the sentences without a source that still need judging."""
    errors = []
    uncited = []
    citation_ids = {citation["passage_id"] for citation in citations}
    titles = {passage["passage_id"]: passage["title"] for passage in passages}
    ids = label_to_id(passages)
    all_markers = _MARKER_RE.findall(answer)
    for marker in all_markers:
        if marker not in ids:
            errors.append(f"Unknown passage marker [{marker}].")
        elif ids[marker] not in citation_ids:
            errors.append(
                f"Marker [{marker}] does not map to a verified citation entry."
            )
    if not all_markers:
        errors.append("The answer has no [P#] citation marker.")
    for sentence in split_sentences(answer):
        plain = _MARKER_RE.sub("", sentence)
        if not _MATERIAL_RE.search(plain):
            continue
        markers = _MARKER_RE.findall(sentence)
        if not markers:
            if _numbers(sentence):
                errors.append(
                    f"Sentence has a number but no [P#] marker: {sentence[:80]}"
                )
            else:
                uncited.append(sentence)
            continue
        cited_ids = {ids.get(marker) for marker in markers}
        evidence = " ".join(
            [titles[passage_id] for passage_id in cited_ids if passage_id]
            + [c["quote"] for c in citations if c["passage_id"] in cited_ids]
        )
        # "one" is often a pronoun, so count it as a number only in the evidence.
        evidence = re.sub(r"\bone\b", "1", evidence, flags=re.IGNORECASE)
        unsupported = sorted(_numbers(plain) - _numbers(evidence))
        if unsupported:
            errors.append(
                f"Remove these numbers, which are not in the cited quotes "
                f"({', '.join(unsupported)}): "
                f"{sentence[:80]}"
            )
    return errors, uncited


def _check_citations(items, passages):
    """Return errors and the citations whose quote really is in the policy."""
    errors = []
    citations = []
    ids = label_to_id(passages)
    texts = {passage["passage_id"]: passage["text"] for passage in passages}
    for index, item in enumerate(items):
        name = f"citations[{index}]"
        if not isinstance(item, dict) or set(item) != {"passage_id", "quote"}:
            errors.append(f"{name} must be an object with only passage_id and quote.")
            continue
        label, quote = item["passage_id"], item["quote"]
        if not isinstance(label, str) or ids.get(label, label) not in texts:
            errors.append(f"{name}.passage_id is not from this turn: {label}")
            continue
        if not isinstance(quote, str) or not normalize_quote(quote):
            errors.append(f"{name}.quote must be a non-empty string.")
            continue
        passage_id = ids.get(label, label)
        if normalize_quote(quote) not in normalize_quote(texts[passage_id]):
            errors.append(f"{name}.quote is not an exact substring of passage {label}.")
            continue
        citations.append({"passage_id": passage_id, "quote": quote.strip()})
    return errors, citations


def _check_status(status, answer, question, missing, cited):
    """Check that the reply has what its status needs. `cited` counts the policies."""
    rules = {
        "answer": [
            (cited >= 1, "at least one valid citation"),
            (answer, "non-empty answer text"),
        ],
        "partial": [
            (cited >= 1, "at least one valid citation"),
            (answer, "non-empty answer text"),
            (missing, "at least one missing item"),
        ],
        "clarify": [
            (cited == 0, "no citations"),
            (question, "a clarifying_question"),
        ],
        "insufficient": [(cited == 0, "no citations")],
        "conflict": [(cited >= 2, "at least two distinct cited passages")],
    }
    return [
        f"status '{status}' requires {need}." for ok, need in rules[status] if not ok
    ]


def validate_output_data(data, passages):
    """Check a reply from the model. Return (clean result, []) or (None, errors)."""
    errors = _validate_output_types(data)
    if errors:
        return None, errors

    status = data["status"]
    answer = data["answer"].strip()
    question = data["clarifying_question"].strip()
    missing = [item.strip() for item in data["missing"] if item.strip()]
    errors, citations = _check_citations(data["citations"], passages)
    citation_ids = list(dict.fromkeys(c["passage_id"] for c in citations))

    # The model sees labels such as P1; everything after this uses real IDs.
    ids = label_to_id(passages)
    suspects = [ids.get(label, label) for label in data["suspect_passage_ids"]]
    suspects = list(dict.fromkeys(suspects))
    errors += [
        f"Unknown suspect passage ID: {suspect}"
        for suspect in suspects
        if suspect not in ids.values()
    ]
    errors += [
        f"{name} must not contain HTML, Markdown links/images, or URLs."
        for name, text in (("answer", answer), ("clarifying_question", question))
        if _has_markup(text)
    ]
    errors += _check_status(status, answer, question, missing, len(citation_ids))

    uncited = []
    if status in ("answer", "partial") and answer and citations:
        sentence_errors, uncited = _check_sentences(answer, passages, citations)
        errors += sentence_errors
    if errors:
        return None, errors
    return {
        "status": status,
        "answer": answer,
        "citations": citations,
        "citation_ids": citation_ids,
        "missing": missing,
        "clarifying_question": question,
        "injection_suspected": data["injection_suspected"],
        "suspect_passage_ids": suspects,
        "uncited": uncited,
    }, []


def validate_model_output(content, passages):
    parsed, errors = parse_output(content)
    if errors:
        return None, errors
    return validate_output_data(parsed, passages)
