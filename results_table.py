"""Make results.csv for one experiment: one row per request per run, whatever the model.

    requests.jsonl                                   which rows there are
    runs/<run>/run_info.json                         which model, and whether the run has ended
    runs/<run>/raw_output.jsonl                      the answers
    runs/<run>/rejected_requests.jsonl (Qwen)        the requests that got an error instead
        ->  results.csv

The rows come from the list of requests, so a lost answer still has a row. Only results.csv is
written; everything else is only read. The labels and columns are defined in docs/results-table.md.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from answers import Answer, read_answer, read_failure
from run_experiment import PARTIAL_OUTPUT, RAW_OUTPUT, REJECTED, RUN_INFO, load_experiment, read_json
from schemas import ANSWER_COLUMNS, LAST_COLUMNS, REQUEST_COLUMNS, RUN_COLUMNS, write_whole

RESULTS = "results.csv"
ENDED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def build_results_table(experiment_folder: Path) -> tuple[bool, str]:
    """Write results.csv from every run that has ended. Returns whether there was one, and a summary to show."""
    _, _, requests = load_experiment(experiment_folder.name, experiment_folder.parent)
    runs = [(path.parent, read_json(path)) for path in (experiment_folder / "runs").glob(f"*/{RUN_INFO}")]
    rows: list[dict[str, Any]] = []
    summary = []
    for folder, info in sorted(runs, key=lambda run: (run[1]["started_at"], run[0].name)):
        unfinished = why_unfinished(folder, info)
        if unfinished:
            summary.append(f"  {folder.name}: LEFT OUT, {unfinished}")
            continue
        answers, unknown = read_run(folder, info, requests)
        rows += [make_row(request, info, answers[request["request_id"]]) for request in requests]
        summary.append(f"  {folder.name}: {count_labels(answers)}")
        if unknown:
            summary.append(f"  WARNING: answers in {folder.name} that belong to no request: {first_few(unknown)}")
    if not rows:
        return False, "\n".join([f"{experiment_folder.name}: no table, because no run has ended", *summary])
    save_table(rows, requests, experiment_folder / RESULTS)
    return True, "\n".join([f"{experiment_folder / RESULTS}: {len(rows)} rows", *summary])


def why_unfinished(folder: Path, info: dict[str, Any]) -> str:
    """"" for a run that has ended."""
    if info["status"] not in ENDED:
        return f"it has not ended or was not collected ({info['status']})"
    if (folder / PARTIAL_OUTPUT).exists():  # e.g. Music Flamingo ran out of time
        return f"it stopped part-way ({info['status']}); its answers so far are in {PARTIAL_OUTPUT}"
    return ""


def read_run(folder: Path, info: dict[str, Any], requests: list[dict[str, Any]]) -> tuple[dict[str, Answer], list[str]]:
    """What became of each request of one run, by request ID; and the IDs of answers to no request of ours."""
    lines = lines_by_request(folder / RAW_OUTPUT)
    failures = lines_by_request(folder / REJECTED)
    answers = {}
    for request in requests:
        request_id = request["request_id"]
        if request_id in lines:
            answers[request_id] = choose([read_answer(line, request["response_schema"]) for line in lines[request_id]])
        elif request_id in failures:
            answers[request_id] = read_failure(failures[request_id][-1], others_answered=bool(lines))
        else:
            answers[request_id] = Answer("missing", note=f"No answer came back; the run ended with {info['status']}")
    return answers, sorted((lines.keys() | failures.keys()) - answers.keys())


def lines_by_request(path: Path) -> dict[str, list[dict[str, Any]]]:
    """The lines of a JSONL file, by request ID. Empty if there is no such file."""
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if path.is_file():
        # Only "\n" ends a line: splitlines() would also split at rare characters inside an answer.
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                record = json.loads(line)
                found[str(record.get("custom_id"))].append(record)
    return dict(found)


def choose(answers: list[Answer]) -> Answer:
    """Normally there is one. If a vendor answered twice, the first that is ok, and the note says so."""
    chosen = next((answer for answer in answers if answer.result == "ok"), answers[0])
    if len(answers) == 1:
        return chosen
    note = f"{len(answers)} answers came back; this is number {answers.index(chosen) + 1}"
    return replace(chosen, note=f"{chosen.note}. {note}" if chosen.note else note)


def make_row(request: dict[str, Any], info: dict[str, Any], answer: Answer) -> dict[str, Any]:
    audio = request["audio"] or {}
    ours = {
        "experiment_id": request["experiment_id"], "run_id": info["run_id"], "request_id": request["request_id"],
        "dataset_id": request["dataset_id"], "file_id": request["file_id"],
        "audio_path": audio.get("path"), "audio_sha256": audio.get("sha256"),
        "prompt_id": request["prompt_id"], "prompt_instance_id": request["prompt_instance_id"],
        "prompt_text_sha256": request["prompt_text_sha256"], "trial": request["trial"],
        **request["variables"],
        "model": info["model"]["key"], "model_served": answer.model_served,
        "thinking": info["model"]["documented_defaults"]["thinking"],
        "submitted_at": info["job"]["submitted_at"],
        "result": answer.result, "repairs": answer.repairs, "note": answer.note,
        # There is no retry-run yet, so every row is a first attempt.
        "attempt": 1, "first_failure": "" if answer.result == "ok" else answer.result, "retry_run_id": "",
        "finish_reason": answer.finish_reason, "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens, "reasoning_tokens": answer.reasoning_tokens,
    }
    last = {"raw_answer": answer.raw_answer, "reasoning": answer.reasoning}
    # A field with the name of one of our columns never replaces it.
    taken = {*ours, *last, "extra_fields"}
    values = {name: value for name, value in answer.values.items() if name not in taken}
    extra = {**{name: value for name, value in answer.values.items() if name in taken}, **answer.extra_fields}
    return {**ours, **{name: as_cell(value) for name, value in values.items()},
            "extra_fields": json.dumps(extra, ensure_ascii=False) if extra else "", **last}


def as_cell(value: Any) -> str:
    """Text as it is; anything else as JSON, so that true, null and 55 look as the model wrote them."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def save_table(rows: list[dict[str, Any]], requests: list[dict[str, Any]], path: Path) -> None:
    variables = dict.fromkeys(name for request in requests for name in request["variables"])
    fixed = {*REQUEST_COLUMNS, *variables, *RUN_COLUMNS, *ANSWER_COLUMNS, *LAST_COLUMNS}
    fields = dict.fromkeys(name for request in requests for name in request["response_schema"] if name not in fixed)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, [*REQUEST_COLUMNS, *variables, *RUN_COLUMNS, *ANSWER_COLUMNS, *fields, *LAST_COLUMNS])
    writer.writeheader()
    writer.writerows(rows)
    write_whole(path, text.getvalue())


def count_labels(answers: dict[str, Answer]) -> str:
    """E.g. "2 ok, 1 refused (song__prompt__t1)". Every label but ok names its requests."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for request_id, answer in answers.items():
        by_label[answer.result].append(request_id)
    return ", ".join(f"{len(ids)} {result}" + ("" if result == "ok" else f" ({first_few(ids)})")
                     for result, ids in sorted(by_label.items(), key=lambda item: item[0] != "ok"))


def first_few(ids: list[str]) -> str:
    return ", ".join(ids[:5]) + (f", and {len(ids) - 5} more" if len(ids) > 5 else "")
