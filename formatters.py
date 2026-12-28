"""Turn a shared request line into what one model receives.

    native = format_request(line, load_model("gemini-4-neon"), "gs://bucket/emma")

A request line (neutral_requests.py) is the same for every model. Each model wants
it in its own layout, so there is one formatter per backend. A formatter changes the
layout only: the prompt text and the order of the parts come from the line, and the
settings from config/models.yaml. Nothing else is added or left out silently.

audio_folder is where the dataset's audio is for this run: a gs:// address for
Gemini, a local folder for the others.

Used by run_experiment.py.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

from model_config import ModelConfig, on_own_gpu
from neutral_requests import SCHEMA_VERSION

# The audio types OpenAI accepts. FLAC is not among them, and we do not convert (docs/decisions.md, 2026-12-20).
GPT_AUDIO_TYPES = {"audio/wav", "audio/mpeg", "audio/mp4", "audio/ogg"}
# Qwen's name for each audio type.
QWEN_AUDIO_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/flac": "flac", "audio/ogg": "ogg"}
# The text with which each family's template marks where the audio goes.
AUDIO_MARKS = {"flamingo": ["<sound>"], "qwen-open": ["<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"],
               # MOSS-Music's code writes the first three, and uses the numbers that its tokenizer calls by the last three.
               "moss": ["<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>", "<|system|>", "<|vision_pad|>", "<|user|>"]}


def format_request(
    line: dict[str, Any], model: ModelConfig, audio_folder: str, include_audio: bool = False,
    upload_ids: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The native request for one line.

    Qwen's paid API receives the audio inside the request. By default the bytes are left out and
    only named, for the record in native_requests.jsonl; include_audio=True puts them in,
    for sending. Gemini and the models on our own GPU are given the file's location instead.

    GPT receives the ID that OpenAI gave the uploaded file. That ID is new for each upload, so the
    record names the file instead; upload_ids (audio path in the line -> ID) puts them in, for sending.
    """
    if line["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{line['request_id']}: schema_version {line['schema_version']} is not known (expected {SCHEMA_VERSION})")
    audio_path = f"{str(audio_folder).rstrip('/')}/{line['audio']['path']}" if line["audio"] else ""
    if model.backend == "vertex":
        return format_gemini(line, model, audio_path)
    if model.backend == "openai":
        return format_gpt(line, model, audio_path, upload_ids)
    if model.backend == "qwen-closed":
        return format_qwen(line, model, audio_path, include_audio)
    if on_own_gpu(model.backend):
        return format_conversation(line, model, audio_path)
    raise ValueError(f"No formatter for backend {model.backend!r}")


def format_gemini(line: dict[str, Any], model: ModelConfig, audio_path: str) -> dict[str, Any]:
    """One line of a Gemini batch file. Gemini reads the audio from Cloud Storage."""
    if line["audio"] and not audio_path.startswith("gs://"):
        raise ValueError(f"Gemini reads audio from Cloud Storage (gs://...), not {audio_path}")
    parts = [
        {"file_data": {"mime_type": line["audio"]["mime_type"], "file_uri": audio_path}}
        if part["type"] == "audio" else {"text": part["text"]}
        for part in line["parts"]
    ]
    request: dict[str, Any] = {
        "model": f"publishers/google/models/{model.model_name}",
        "contents": [{"role": "user", "parts": parts}],
    }
    if model.settings_sent.get("include_thoughts"):
        request["generationConfig"] = {"thinkingConfig": {"includeThoughts": True}}
    return {"custom_id": line["request_id"], "method": "generateContent", "request": request}


def format_gpt(line: dict[str, Any], model: ModelConfig, audio_path: str, upload_ids: dict[str, str] | None) -> dict[str, Any]:
    """One line of an OpenAI batch file, for the Responses API."""
    content: list[dict[str, Any]] = []
    for part in line["parts"]:
        if part["type"] == "audio":
            if line["audio"]["mime_type"] not in GPT_AUDIO_TYPES:
                raise ValueError(f"{line['request_id']}: OpenAI does not accept audio type {line['audio']['mime_type']}")
            upload_id = f"<upload ID of {audio_path}>" if upload_ids is None else upload_ids[line["audio"]["path"]]
            content.append({"type": "input_audio", "file_id": upload_id})
        else:
            content.append({"type": "input_text", "text": part["text"]})
    return {"custom_id": line["request_id"], "method": "POST", "url": "/v1/responses", "body": {
        "model": model.model_name,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"summary": model.settings_sent["reasoning_summary"]},
        "store": model.settings_sent["store"],
        "prompt_cache_options": {"mode": model.settings_sent["prompt_cache_mode"]},
    }}


def format_qwen(line: dict[str, Any], model: ModelConfig, audio_path: str, include_audio: bool) -> dict[str, Any]:
    """The arguments of one Chat Completions call. The ID is kept beside them and not sent."""
    content: list[dict[str, Any]] = []
    for part in line["parts"]:
        if part["type"] == "audio":
            if line["audio"]["mime_type"] not in QWEN_AUDIO_FORMATS:
                raise ValueError(f"{line['request_id']}: Qwen has no name for audio type {line['audio']['mime_type']}")
            data = f"<audio bytes of {audio_path}>"
            if include_audio:
                audio = Path(audio_path).read_bytes()
                # Checked here too, because a run can take hours after the check at the start.
                if hashlib.sha256(audio).hexdigest() != line["audio"]["sha256"]:
                    raise ValueError(f"{audio_path} was changed after the run started; nothing was sent for {line['request_id']}.")
                data = "data:;base64," + base64.b64encode(audio).decode("ascii")
            content.append({
                "type": "input_audio",
                "input_audio": {"data": data, "format": QWEN_AUDIO_FORMATS[line["audio"]["mime_type"]]},
            })
        else:
            content.append({"type": "text", "text": part["text"]})
    return {"custom_id": line["request_id"], "chat_kwargs": {
        "model": model.model_name,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text"],  # text answer only; no speech output
        "stream": True,  # Qwen Omni models only answer in streaming mode
        "stream_options": {"include_usage": True},
    }}


def format_conversation(line: dict[str, Any], model: ModelConfig, audio_path: str) -> dict[str, Any]:
    """The conversation given to a model on our own GPU."""
    types = [part["type"] for part in line["parts"]]
    if model.limits.get("audio_first_only") and "audio" in types[1:]:
        raise ValueError(
            f"{line['request_id']}: {model.key} always gets the audio before the text, whatever order we ask for. "
            "Use a prompt spec with audio_position: before."
        )
    content = []
    for part in line["parts"]:
        if part["type"] == "audio":
            content.append({"type": "audio", "path": audio_path})
        else:
            mark = next((mark for mark in AUDIO_MARKS[model.backend] if mark in part["text"]), None)
            if mark:
                raise ValueError(
                    f"{line['request_id']}: the text contains {mark!r}, which {model.key} reads as "
                    "a second, empty audio slot. Remove it."
                )
            content.append({"type": "text", "text": part["text"]})
    return {"custom_id": line["request_id"], "conversation": [{"role": "user", "content": content}]}
