"""Build the request lines that every model shares (requests.jsonl, docs/request-schema.md).

One line per song x prompt x trial. A line says what to ask about which music,
and nothing about any model: the formatters add that later.

    songs = load_audio_list("audio_list.csv", "/data/emma")   # or load_transcriptions(...)
    lines = build_request_lines(songs, load_prompt_spec("prompt.yaml"), experiment_id=..., dataset_id=...)
    save_request_lines(lines, "requests.jsonl")

Used by experiment.py (`cli.py build-requests`).
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from prompts import expand_prompt_instances
from provenance import sha256_file
from schemas import PromptSpec

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Song:
    """One row of the audio list or of the transcriptions file."""
    file_id: str
    trials: int = 1
    audio: dict[str, Any] | None = None  # path, sha256, mime_type, duration_s
    transcription: str | None = None


# --- step 1: read the list of songs ------------------------------------------


def load_audio_list(csv_path: str | Path, audio_folder: str | Path) -> list[Song]:
    """Read the audio list, and check each file against its checksum before measuring its length."""
    songs = []
    for where, row in read_rows(csv_path, required=["item_id", "audio_path", "sha256"], optional=["trials"]):
        audio_path = row["audio_path"]
        relative = PurePosixPath(audio_path)
        if "://" in audio_path or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{where}: audio_path must be a path inside the dataset folder, not {audio_path!r}")
        file = Path(audio_folder) / relative
        if not file.is_file():
            raise ValueError(f"{where}: audio file not found: {file}")
        sha256 = sha256_file(file)
        if sha256 != row["sha256"].lower():
            raise ValueError(f"{where}: {file} is not the file in the audio list (its sha256 is different)")
        audio = {
            "path": str(relative),
            "sha256": sha256,
            "mime_type": infer_mime_type(audio_path),
            "duration_s": measure_duration(file),
        }
        songs.append(Song(file_id=row["item_id"], trials=read_trials(where, row), audio=audio))
    return check_songs(csv_path, songs)


def load_transcriptions(csv_path: str | Path) -> list[Song]:
    """Read the transcriptions file of a text-only experiment."""
    return check_songs(csv_path, [
        Song(file_id=row["file_id"], trials=read_trials(where, row), transcription=row["transcription"])
        for where, row in read_rows(csv_path, required=["file_id", "transcription"], optional=["trials"])
    ])


def read_rows(csv_path: str | Path, required: list[str], optional: list[str]) -> list[tuple[str, dict[str, str]]]:
    """The rows of a CSV that has exactly the agreed columns, each with a label for error messages."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = [name for name in required if name not in columns]
        # Refused rather than ignored: a misspelt "trials" would otherwise quietly mean 1 trial.
        unexpected = [name for name in columns if name not in required + optional]
        if missing or unexpected:
            raise ValueError(
                f"{path.name}: needs the columns {', '.join(required)} (optional: {', '.join(optional)}). "
                f"Missing: {missing}. Not expected: {unexpected}."
            )
        rows = []
        for row in reader:
            where = f"{path.name}, line {reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{where}: number of values does not match the number of columns")
            clean = {name: value.strip() for name, value in row.items()}
            empty = [name for name in required if not clean[name]]
            if empty:
                raise ValueError(f"{where}: no value for {', '.join(empty)}")
            rows.append((where, clean))
    return rows


def read_trials(where: str, row: dict[str, str]) -> int:
    value = row.get("trials") or "1"
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{where}: trials must be a whole number of at least 1, not {value!r}")
    return int(value)


def check_songs(csv_path: str | Path, songs: list[Song]) -> list[Song]:
    if not songs:
        raise ValueError(f"{Path(csv_path).name} lists no songs.")
    seen: set[str] = set()
    for song in songs:
        if song.file_id in seen:
            raise ValueError(f"{Path(csv_path).name}: {song.file_id!r} is listed twice. Use the trials column to repeat a song.")
        seen.add(song.file_id)
    return songs


def measure_duration(path: Path) -> float:
    import soundfile

    try:
        return round(soundfile.info(str(path)).duration, 3)
    except soundfile.SoundFileError as error:
        raise ValueError(f"Cannot read {path} as audio. Use WAV, MP3, FLAC or OGG. ({error})") from error


# --- step 2: build the request lines -----------------------------------------


def build_request_lines(songs: list[Song], spec: PromptSpec, experiment_id: str, dataset_id: str) -> list[dict[str, Any]]:
    lines = []
    for song in songs:
        for instance in expand_prompt_instances(spec):
            # A simple prompt has one version, so it needs no suffix.
            instance_id = spec.prompt_id if spec.kind == "simple" else instance.prompt_instance_id
            for trial in range(1, song.trials + 1):
                lines.append({
                    "schema_version": SCHEMA_VERSION,
                    "request_id": f"{song.file_id}__{instance_id}__t{trial}",
                    "experiment_id": experiment_id,
                    "dataset_id": dataset_id,
                    "file_id": song.file_id,
                    "source_type": "audio" if song.audio else "text",
                    "audio": song.audio,
                    "transcription": song.transcription,
                    "prompt_id": spec.prompt_id,
                    "prompt_instance_id": instance_id,
                    "variables": instance.variables,
                    "prompt_text_sha256": hashlib.sha256(instance.prompt_text.encode("utf-8")).hexdigest(),
                    "parts": build_parts(song, instance.prompt_text, spec),
                    "response_schema": spec.response_schema,
                    "trial": trial,
                })
    seen: set[str] = set()
    for line in lines:
        # E.g. the prompt variables "a b" and "a-b" give the same ID.
        if line["request_id"] in seen:
            raise ValueError(f"Two requests have the same ID: {line['request_id']}")
        seen.add(line["request_id"])
    return lines


def build_parts(song: Song, prompt_text: str, spec: PromptSpec) -> list[dict[str, str]]:
    """What the model is given, in the order it receives it. By default the music comes first."""
    if song.audio:
        parts = [{"type": "audio"}, {"type": "text", "text": prompt_text}]
        return parts if spec.audio_position == "before" else parts[::-1]
    texts = [song.transcription or "", prompt_text]
    return [{"type": "text", "text": "\n\n".join(texts if spec.text_position == "before" else texts[::-1])}]


def save_request_lines(lines: list[dict[str, Any]], path: str | Path) -> None:
    # ensure_ascii=False keeps other languages readable in the file.
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    Path(path).write_text(text, encoding="utf-8")


def infer_mime_type(audio_path: str) -> str:
    types = {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
        ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg",
    }
    return types.get(PurePosixPath(audio_path.lower()).suffix, "application/octet-stream")
