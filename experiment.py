"""Build an experiment: the folder holding one set of requests, to send to any number of models.

    outputs/experiments/emma__gems_felt_simple_v2__20261218T1430/
        inputs/            the prompt spec and the song list, copied unchanged
        requests.jsonl     one line per song x prompt x trial, the same for every model
        experiment.json    how it was built: date, code version, checksums, counts

Nothing is sent here. Layout and fields: docs/request-schema.md.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neutral_requests import (
    SCHEMA_VERSION, build_request_lines, load_audio_list, load_transcriptions, save_request_lines,
)
from prompts import load_prompt_spec
from provenance import code_version, sha256_file


def build_experiment(
    dataset_id: str,
    prompt_spec_path: str | Path,
    experiments_root: str | Path,
    audio_list: str | Path | None = None,
    audio_folder: str | Path | None = None,
    transcriptions: str | Path | None = None,
    now: datetime | None = None,
) -> Path:
    """Build one experiment folder and return its path.

    Give audio_list and audio_folder for an audio experiment, or transcriptions for a
    text-only one. Everything is read and checked before the folder is made, so a
    mistake in the inputs leaves nothing behind.
    """
    if bool(audio_list) == bool(transcriptions):
        raise ValueError("Give either an audio list or a transcriptions file, not both.")
    if bool(audio_list) != bool(audio_folder):
        raise ValueError("An audio list needs the audio folder its paths start from; a transcriptions file has none.")

    spec = load_prompt_spec(prompt_spec_path)
    for name, value in (("dataset", dataset_id), ("prompt_id", spec.prompt_id)):
        # They become part of a folder name, also on the HPC, where spaces cause trouble.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
            raise ValueError(f"{name} may contain only letters, digits, '.', '_' and '-': {value!r}")
    songs = load_audio_list(audio_list, audio_folder) if audio_list else load_transcriptions(transcriptions)

    now = now or datetime.now(timezone.utc)
    experiment_id = f"{dataset_id}__{spec.prompt_id}__{now:%Y%m%dT%H%M}"
    lines = build_request_lines(songs, spec, experiment_id=experiment_id, dataset_id=dataset_id)

    folder = Path(experiments_root) / experiment_id
    if folder.exists():
        raise ValueError(f"{folder} already exists. Experiments are never overwritten; try again in a minute.")
    (folder / "inputs").mkdir(parents=True)
    song_list = "inputs/audio_list.csv" if audio_list else "inputs/transcriptions.csv"
    shutil.copyfile(prompt_spec_path, folder / "inputs/prompt_spec.yaml")
    shutil.copyfile(audio_list or transcriptions, folder / song_list)
    save_request_lines(lines, folder / "requests.jsonl")

    record: dict[str, Any] = {
        "experiment_id": experiment_id,
        "created_at": now.isoformat(),
        "dataset_id": dataset_id,
        "prompt_id": spec.prompt_id,
        "source_type": "audio" if audio_list else "text",
        "schema_version": SCHEMA_VERSION,
        "counts": {
            "songs": len(songs),
            "prompts": len({line["prompt_instance_id"] for line in lines}),
            "requests": len(lines),
            # How many songs have 1 trial, how many have 2, ...
            "songs_by_trials": {str(trials): n for trials, n in sorted(Counter(song.trials for song in songs).items())},
        },
        "audio_seconds": round(sum(song.audio["duration_s"] for song in songs), 3) if audio_list else None,
        # Where the checked audio was. Each run is told where its own copy is; this one is
        # used to check a Cloud Storage copy (docs/decisions.md, 2026-12-18).
        "audio_folder": str(Path(audio_folder).resolve()) if audio_folder else None,
        "sha256": {name: sha256_file(folder / name) for name in ("requests.jsonl", "inputs/prompt_spec.yaml", song_list)},
        "code_version": code_version(),
    }
    # Written last: a folder without experiment.json was not finished.
    (folder / "experiment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return folder


def describe_experiment(folder: Path) -> str:
    """A short summary to check by eye before sending anything."""
    record = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    counts = record["counts"]
    with (folder / "requests.jsonl").open(encoding="utf-8") as handle:
        first = json.loads(next(handle))
    lines = [
        f"Experiment: {record['experiment_id']}",
        f"Folder:     {folder}",
        f"Requests:   {counts['requests']} per model ({counts['songs']} songs, {counts['prompts']} prompts, "
        f"trials: {trials_text(counts)})",
    ]
    if record["audio_seconds"] is not None:
        lines.append(f"Audio:      {record['audio_seconds'] / 60:.1f} minutes in total, every file matches its checksum")
    lines += ["", f"What the model is given for the first request ({first['request_id']}), in this order:"]
    for part in first["parts"]:
        lines.append(f"[audio: {first['audio']['path']}]" if part["type"] == "audio" else part["text"].rstrip())
    return "\n".join([*lines, "", "Nothing was sent."])


def trials_text(counts: dict[str, Any]) -> str:
    by_trials = counts["songs_by_trials"]
    if len(by_trials) == 1:
        return f"{next(iter(by_trials))} each"
    return ", ".join(f"{trials} for {songs} of the songs" for trials, songs in by_trials.items())
