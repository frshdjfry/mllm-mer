"""Read one saved answer: which values the model gave, and one label for what became of the request.

    raw_output.jsonl, one line          ->  read_answer   ->  Answer
    rejected_requests.jsonl, one line   ->  read_failure  ->  Answer

The labels and the four repairs are the same for every model, and are defined in
docs/results-table.md. Only where a vendor puts things differs: the reasoning, the token
counts and the reason for a refusal.

Nothing here changes a file. An answer that still does not fit is labelled, for a person to look at.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

# Why a model stopped, in the vendors' words. Gemini: FinishReason in the google-genai package
# 2.17.0. Qwen: finish_reason in the openai package 3.74.1. GPT: IncompleteDetails in the same package,
# or "completed". Models on our own GPU: flamingo.py, qwen_omni.py and moss_music.py.
REFUSED_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "content_filter"}
LENGTH_REASONS = {"MAX_TOKENS", "length", "max_output_tokens"}
USUAL_REASONS = {"STOP", "stop", "completed"}

# The error codes with which OpenAI blocks a request because of its content (ResponseError in the openai package).
# Not "invalid_prompt": that can also be a mistake in the request, so it stays an error, and a person reads the message.
GPT_POLICY_CODES = {"bio_policy", "misalignment_policy_violation"}
# What must not be sent to OpenAI again: anything its checks blocked. With "invalid_prompt" we cannot tell, but if
# the request is at fault, the same one would fail again anyway.
GPT_NEVER_AGAIN = {*GPT_POLICY_CODES, "invalid_prompt", "content_filter"}

# How Qwen says that its content inspection refused a song, before or in the middle of an answer.
CONTENT_INSPECTION_MARKS = ("inappropriate content", "data_inspection_failed", "datainspectionfailed")

# The whole answer inside one code block: ```json, the answer, ```
CODE_BLOCK = re.compile(r"```\w*[ \t]*\n(.*)\n[ \t]*```", re.DOTALL)


@dataclass(frozen=True)
class Answer:
    """What one results row says about the answer."""

    result: str  # ok, incomplete, empty, refused, cut_off, error, missing or unexpected
    note: str = ""
    repairs: str = "none"
    values: dict[str, Any] = field(default_factory=dict)  # the fields listed in the prompt file
    extra_fields: dict[str, Any] = field(default_factory=dict)  # any other field the model added
    raw_answer: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    model_served: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None  # without the reasoning
    reasoning_tokens: int | None = None
    never_again: bool = False  # the vendor does not allow the same request to be sent again (GPT only)


def read_answer(line: dict[str, Any], response_schema: dict[str, Any]) -> Answer:
    """One line of raw_output.jsonl, from any model. response_schema: the prompt file's fields and their types."""
    is_gpt = "error" in line or "body" in (line.get("response") or {})
    failure, about = read_gpt(line) if is_gpt else read_candidate(line)
    if failure:
        result, note = failure
        return Answer(result, note=note, **about)
    result, note, repairs, fields = label(about["raw_answer"], about["finish_reason"], response_schema)
    return Answer(
        result, note=note, repairs=repairs,
        values={name: value for name, value in fields.items() if name in response_schema},
        extra_fields={name: value for name, value in fields.items() if name not in response_schema},
        **about,
    )


def model_served(response: dict[str, Any]) -> str:
    """The model's name as the vendor reported it."""
    return response.get("modelVersion") or (response.get("body") or {}).get("model") or ""


def read_candidate(line: dict[str, Any]) -> tuple[tuple[str, str] | None, dict[str, Any]]:
    """Gemini's layout, in which we also save the answers of Qwen and of the models on our own GPU.

    Returns why there is no answer to read (label and note), or None, and the columns about the answer.
    """
    response = line.get("response") or {}
    candidate = (response.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    thoughts = "\n".join(part.get("text") or "" for part in parts if part.get("thought"))  # Gemini, and models on our own GPU
    finish_reason = candidate.get("finishReason") or ""
    about = {
        "raw_answer": "".join(part.get("text") or "" for part in parts if not part.get("thought")),
        "reasoning": (line.get("qwen") or {}).get("reasoning") or thoughts,
        "finish_reason": finish_reason,
        "model_served": model_served(response),
        **count_tokens(response.get("usageMetadata") or {}),
    }
    if line.get("status"):  # Gemini puts the error of a failed request here; it is "" otherwise
        return ("error", str(line["status"])), about
    blocked = (response.get("promptFeedback") or {}).get("blockReason")  # Gemini refused the request itself
    if blocked or finish_reason in REFUSED_REASONS:
        return ("refused", f"Reason given: {blocked or finish_reason}"), about
    return None, about


def read_gpt(line: dict[str, Any]) -> tuple[tuple[str, str] | None, dict[str, Any]]:
    """OpenAI's layout: a line of a batch's output file or of its error file. Returns the same as read_candidate."""
    response = line.get("response") or {}
    body = response.get("body") or {}
    output = body.get("output") or []
    # The model may also comment while it works ("commentary"); only the final message is its answer.
    content = [part for item in output if item.get("type") == "message" and item.get("phase") != "commentary"
               for part in item.get("content") or []]
    finish_reason = (body.get("incomplete_details") or {}).get("reason") or body.get("status") or ""
    about = {
        "raw_answer": "".join(part.get("text") or "" for part in content if part.get("type") == "output_text"),
        "reasoning": "\n".join(part.get("text") or "" for item in output if item.get("type") == "reasoning"
                               for part in item.get("summary") or []),
        "finish_reason": finish_reason,
        "model_served": model_served(response),
        **count_tokens(body.get("usage") or {}),
    }
    error = line.get("error") or body.get("error")  # the first if the request was not run, the second if it failed
    code = (error.get("code") or error.get("type") or "no code given") if error else ""
    about["never_again"] = bool({code, finish_reason} & GPT_NEVER_AGAIN)
    if error:
        note = f"{code}: {error.get('message') or 'no message given'}"
        return ("missing" if code == "batch_expired" else "refused" if code in GPT_POLICY_CODES else "error", note), about
    refusal = " ".join(part.get("refusal") or "" for part in content if part.get("type") == "refusal")
    if refusal or finish_reason in REFUSED_REASONS:
        return ("refused", f"Reason given: {refusal or finish_reason}"), about
    return None, about


def read_failure(record: dict[str, Any], others_answered: bool) -> Answer:
    """One line of rejected_requests.jsonl: a request for which Qwen gave an error instead of an answer.

    others_answered: were other requests in the same run answered? Then the account and the
    settings are fine, so a bare "Error code: 400" is about this song.
    """
    message = record["error"]
    if any(mark in message.lower() for mark in CONTENT_INSPECTION_MARKS):
        return Answer("refused", note=message)
    if message.strip() == "Error code: 400" and others_answered:
        return Answer("refused", note=f"{message.strip()}, no reason given")
    return Answer("error", note=message)


def label(text: str, finish_reason: str, response_schema: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """The label of an answer that arrived, with its note, its repairs and the fields it has."""
    try:
        content, repairs = read_json(text)
        problem = ""
    except ValueError as error:
        content, repairs, problem = None, "none", str(error)

    fields = content if isinstance(content, dict) else {}
    respelt = match_names(fields, response_schema)
    if respelt != fields:
        fields, repairs = respelt, "field_name" if repairs == "none" else f"{repairs}+field_name"
    wrong = check_fields(fields, response_schema)
    if fields and not wrong:
        return "ok", "", repairs, fields
    if finish_reason in LENGTH_REASONS:
        return "cut_off", f"Length limit reached ({finish_reason})", repairs, fields
    # Worth knowing when an answer is not ok, e.g. Gemini's OTHER.
    stopped = f"; stopped because: {finish_reason or 'not reported'}" if finish_reason not in USUAL_REASONS else ""
    if not text.strip():
        return "empty", f"no text{stopped}", repairs, fields
    if not problem and content in ([], {}):
        return "empty", f"{json.dumps(content)}{stopped}", repairs, fields
    if fields:
        return "incomplete", f"{wrong}{stopped}", repairs, fields
    if isinstance(content, list):
        problem = f"a list of {len(content)}, not one answer"
    return "unexpected", f"{problem or 'JSON, but not an object with fields'}{stopped}", repairs, fields


def read_json(text: str) -> tuple[Any, str]:
    """The JSON in an answer, after at most three repairs, and which ones. ValueError if it is not JSON.

    Like match_names, all are for answers that models of ours really gave. Anything else is flagged, not guessed.
    """
    repairs = []
    text = text.strip()
    inside = CODE_BLOCK.fullmatch(text)
    if inside:
        text = inside[1]
        repairs.append("code_block")
    try:
        try:
            content = strict_json(text)
        except json.JSONDecodeError:
            if '"' in text:
                raise
            content = strict_json(text.replace("'", '"'))
            repairs.append("single_quotes")
    except json.JSONDecodeError:
        raise ValueError("not JSON, or other text around it") from None
    except RecursionError:  # e.g. a model that repeats "[" until its length limit
        raise ValueError("too many brackets inside each other to read") from None
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        content = content[0]
        repairs.append("list")
    return content, "+".join(repairs) or "none"


def strict_json(text: str) -> Any:
    """Python's reader, without the three things that it allows and we do not: repeated fields, NaN and Infinity."""
    return json.loads(text, object_pairs_hook=without_repeats, parse_constant=not_a_number)


def without_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Python would keep the last of two values for one field, and say nothing."""
    fields = dict(pairs)
    if len(fields) < len(pairs):
        names = [name for name, _ in pairs]
        raise ValueError(f"given more than once: {', '.join(name for name in fields if names.count(name) > 1)}")
    return fields


def not_a_number(constant: str) -> None:
    """Python accepts NaN and Infinity, which are not JSON."""
    raise ValueError(f"{constant} is not JSON")


def match_names(fields: dict[str, Any], response_schema: dict[str, Any]) -> dict[str, Any]:
    """The same fields and values, with "in_love" called "in love" if that is the name in the prompt file, or the reverse.

    Only underscores and spaces count as the same. Only where the right name is missing and one name fits:
    otherwise we cannot tell which was meant, and nothing is changed.
    """
    def same(one: str, other: str) -> bool:
        return one.replace("_", " ") == other.replace("_", " ")

    respelt = {}
    for written, value in fields.items():
        meant = [name for name in response_schema if same(name, written)]
        rivals = [name for name in fields if same(name, written)]
        respelt[meant[0] if len(meant) == len(rivals) == 1 else written] = value
    return respelt


def check_fields(fields: dict[str, Any], response_schema: dict[str, Any]) -> str:
    """Which of the prompt file's fields are missing or have the wrong type. "" if none."""
    missing = [name for name in response_schema if name not in fields]
    wrong = [f"{name} ({json.dumps(fields[name], ensure_ascii=False)})" for name, kind in response_schema.items()
             if name in fields and not has_type(fields[name], kind)]
    return "; ".join([
        *([f"missing: {', '.join(missing)}"] if missing else []),
        *([f"wrong type: {', '.join(wrong)}"] if wrong else []),
    ])


def has_type(value: Any, kind: Any) -> bool:
    """Only the four types in docs/results-table.md are checked; prompts.py refuses any other."""
    if kind in ("number", "integer"):
        if isinstance(value, float):  # 1e999 is valid JSON, but becomes infinity
            return math.isfinite(value) and (kind == "number" or value.is_integer())
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    return True


def count_tokens(usage: dict[str, Any]) -> dict[str, int | None]:
    """The vendor's own counts. None where it gives none."""
    if "completion_tokens" in usage:  # Qwen: its output count includes the reasoning
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        return {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage["completion_tokens"] - (reasoning or 0),
                "reasoning_tokens": reasoning}
    if "input_tokens" in usage:  # GPT: the same. Also the models on our own GPU; Flamingo has no reasoning
        reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
        return {"input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"] - (reasoning or 0),
                "reasoning_tokens": reasoning}
    return {  # Gemini
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "reasoning_tokens": usage.get("thoughtsTokenCount"),
    }
