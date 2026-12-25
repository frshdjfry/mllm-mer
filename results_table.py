"""Make results.csv for one experiment: one row per request per run, whatever the model.

    requests.jsonl                                   which rows there are
    runs/<run>/run_info.json                         which model, and whether the run has ended
    runs/<run>/raw_output.jsonl                      the answers
    runs/<run>/rejected_requests.jsonl (Qwen)        the requests that got an error instead
        ->  results.csv

The rows come from the list of requests, so a lost answer still has a row. What became of each
run's requests is also added to its run_info.json. Everything else is only read. The labels and
columns are defined in docs/results-table.md.

The table is made each time answers arrive (update_table), and again with rebuild-results.
"""

from __future__ import annotations

import csv
import io
import json
import shlex
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from answers import Answer, read_answer, read_failure
from experiment_files import (
    DEFAULT_ARTIFACTS_ROOT, PARTIAL_OUTPUT, RAW_OUTPUT, RESULTS, RUN_INFO, load_experiment, only_one_writer, read_json,
    requests_sent, save_json,
)
from model_config import current_backend
from qwen_api import REJECTED_FILENAME, in_use
from schemas import ANSWER_COLUMNS, LAST_COLUMNS, REQUEST_COLUMNS, RUN_COLUMNS, write_whole

ENDED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
SENDING = "sending"  # until we know that it was sent. A Flamingo model on this computer: until it has ended
TOKEN_COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
INTERRUPTED = "interrupted"  # Ctrl-C while a Flamingo model was answering on this computer


@dataclass(frozen=True)
class RunAnswers:
    """What became of the requests of one run."""

    by_request: dict[str, Answer]  # every request, in the order of requests.jsonl
    answered_twice: list[str]
    unknown: list[str]  # IDs of answers to no request of ours
    tokens: dict[str, int | None]  # of every answer that came back, whatever its label


def update_table(run_folder: Path) -> str:
    """Make the table of a run's experiment, now that the run has ended. Returns a summary of this run.

    The raw answers are already saved, so a problem with the table is shown, not raised.
    """
    try:
        build_results_table(run_folder.parent.parent)
    except Exception as error:  # noqa: BLE001 - the run itself went well and must be recorded as such
        print(f"WARNING: the results table could not be made: {type(error).__name__}: {error}", file=sys.stderr)
    return summarise_run(run_folder)


def describe_result(run_folder: Path) -> str:
    """What became of the requests of one run, e.g. "2 ok, 1 refused (song__prompt__t1)"."""
    info = read_json(run_folder / RUN_INFO)
    unfinished = why_unfinished(run_folder, info)
    if unfinished:
        return f"{run_folder.name}: LEFT OUT of the table: {unfinished}"
    if "results" not in info:
        return (f"{run_folder.name}: not in the table yet. Its answers are saved in {run_folder}; "
                f"make the table with:\n  {rebuild_command(run_folder.parent.parent)}")
    name = run_folder.name + (f" (retry of {info['retry_of']})" if info.get("retry_of") else "")
    counts = ", ".join(f"{count} {label}" + (f" ({first_few(info['requests_not_ok'][label])})" if label != "ok" else "")
                       for label, count in info["results"].items())
    ended = "" if info["status"] == "JOB_STATE_SUCCEEDED" else f". The job ended with {info['status']}"
    if is_stopped_retry(run_folder, info):
        unanswered = info["requests"] - sum(info["results"].values())
        ended = f". It stopped part-way ({info['status']})"
        if unanswered:
            ended += f"; retry-run can send the {unanswered} requests without an answer again"
    twice, unknown = info["requests_answered_twice"], info["answers_to_no_request"]
    return (f"{name}: {counts}{ended}"
            + (f"\n  WARNING: answered more than once: {first_few(twice)}" if twice else "")
            + (f"\n  WARNING: answers that belong to no request: {first_few(unknown)}" if unknown else ""))


def rebuild_command(experiment_folder: Path) -> str:
    """The command for this experiment only. Without --experiment, the tables of every old experiment would be made again too."""
    command = ["python", "cli.py", "rebuild-results", "--experiment", experiment_folder.name]
    if experiment_folder.parent.resolve() != DEFAULT_ARTIFACTS_ROOT.resolve():
        command += ["--artifacts-root", str(experiment_folder.parent.resolve())]
    return shlex.join(command)


def summarise_run(run_folder: Path) -> str:
    """describe_result, and where the table is."""
    table = run_folder.parent.parent / RESULTS
    return describe_result(run_folder) + (f"\n  Results table: {table}" if table.is_file() else "")


def build_results_table(experiment_folder: Path) -> tuple[bool, str]:
    """Write results.csv from every run that has ended. Returns whether there was one, and a summary to show."""
    with only_one_writer(experiment_folder):
        return write_results_table(experiment_folder)


def write_results_table(experiment_folder: Path) -> tuple[bool, str]:
    _, _, requests = load_experiment(experiment_folder.name, experiment_folder.parent)
    runs = [(path.parent, read_json(path)) for path in (experiment_folder / "runs").glob(f"*/{RUN_INFO}")]
    runs.sort(key=lambda run: (run[1]["started_at"], run[0].name))
    ended = [(folder, info, read_run(folder, info, requests_sent(folder, info, requests)))
             for folder, info in runs if not why_unfinished(folder, info)]
    # A retry has no rows of its own: it fills in the rows of the run it belongs to. Each request is in one
    # retry at most, but a run can have two: the second sends what a stopped retry did not get to.
    second_answers: dict[tuple[str, str], tuple[Answer, str]] = {}
    for _, info, answers in ended:
        if info.get("retry_of"):
            for request_id, answer in answers.by_request.items():
                second_answers.setdefault((info["retry_of"], request_id), (answer, info["run_id"]))
    rows = []
    for _, info, answers in ended:
        if not info.get("retry_of"):
            for request in requests:
                second, retry_id = second_answers.get((info["run_id"], request["request_id"]), (None, ""))
                rows.append(make_row(request, info, answers.by_request[request["request_id"]], second, retry_id))
    if rows:
        save_table(rows, requests, experiment_folder / RESULTS)
    for folder, info, answers in ended:
        now = read_json(folder / RUN_INFO)  # its own command may have added to it since
        counted = {**now, **count_results(answers)}
        if counted != now:
            save_json(counted, folder / RUN_INFO)
    first_line = f"{experiment_folder / RESULTS}: {len(rows)} rows" if rows else f"{experiment_folder.name}: no table, because no run has ended"
    first_runs = {info["run_id"] for _, info, _ in ended if not info.get("retry_of")}
    alone = [f"  WARNING: {info['run_id']} is a retry of {info['retry_of']}, which is not in the table, so its answers are not either"
             for _, info, _ in ended if info.get("retry_of") and info["retry_of"] not in first_runs]
    return bool(rows), "\n".join([first_line, *(f"  {describe_result(folder)}" for folder, _ in runs), *alone])


def count_results(answers: RunAnswers) -> dict[str, Any]:
    """The part of run_info.json that says what became of the requests."""
    by_label: dict[str, list[str]] = {"ok": []}
    for request_id, answer in answers.by_request.items():
        by_label.setdefault(answer.result, []).append(request_id)
    return {
        "results": {label: len(ids) for label, ids in by_label.items()},
        "requests_not_ok": {label: ids for label, ids in by_label.items() if label != "ok"},
        "requests_answered_twice": answers.answered_twice,
        "answers_to_no_request": answers.unknown,
        "tokens": answers.tokens,
    }


def why_unfinished(folder: Path, info: dict[str, Any]) -> str:
    """"" for a run that has ended, and for a stopped retry, whose answers so far are used."""
    if is_stopped_retry(folder, info):
        return ""
    if info["status"] not in ENDED:
        return f"it has not ended or was not collected ({info['status']})"
    if (folder / PARTIAL_OUTPUT).exists():  # e.g. a Flamingo job ran out of time
        return f"it stopped part-way ({info['status']}); its answers so far are in {PARTIAL_OUTPUT}"
    return ""


def is_stopped_retry(folder: Path, info: dict[str, Any]) -> bool:
    """A retry on a Flamingo model that ended before its last request. It cannot be continued.

    So its answers so far are used, and prepare_retry sends the other requests again.
    """
    if not info.get("retry_of") or current_backend(info["model"].get("backend")) != "flamingo":
        return False
    if info["status"] == SENDING:  # the window was closed or the computer restarted, unless it is still answering
        return (info.get("machine_config") or {}).get("launcher") == "local" and not in_use(folder)
    return info["status"] in {*ENDED, INTERRUPTED} and not (folder / RAW_OUTPUT).exists()


def read_run(folder: Path, info: dict[str, Any], requests: list[dict[str, Any]]) -> RunAnswers:
    """What became of these requests. Of a stopped retry, only those it answered."""
    if is_stopped_retry(folder, info):
        complete = (folder / RAW_OUTPUT).exists()  # only we were stopped, after the last answer
        lines = lines_by_request(folder / (RAW_OUTPUT if complete else PARTIAL_OUTPUT), unfinished=not complete)
        requests = [request for request in requests if request["request_id"] in lines]
    else:
        lines = lines_by_request(folder / RAW_OUTPUT)
    failures = lines_by_request(folder / REJECTED_FILENAME)
    answers, received = {}, []
    for request in requests:
        request_id = request["request_id"]
        if request_id in lines:
            read = [read_answer(line, request["response_schema"]) for line in lines[request_id]]
            received += read
            answers[request_id] = choose(read)
        elif request_id in failures:
            answers[request_id] = read_failure(failures[request_id][-1], others_answered=bool(lines))
        else:
            answers[request_id] = Answer("missing", note=f"No answer came back; the run ended with {info['status']}")
    return RunAnswers(answers, answered_twice=[request_id for request_id in answers if len(lines.get(request_id, [])) > 1],
                      unknown=sorted((lines.keys() | failures.keys()) - answers.keys()), tokens=add_tokens(received))


def add_tokens(answers: list[Answer]) -> dict[str, int | None]:
    """The tokens of a whole run, for reporting what it took. None if the vendor does not count them."""
    # Gemini gives no output count when it wrote nothing, but its input and thinking are still charged.
    counted = [answer for answer in answers if any(getattr(answer, name) is not None for name in TOKEN_COUNTS)]
    totals: dict[str, int | None] = {"answers_counted": len(counted)}
    for name in TOKEN_COUNTS:
        numbers = [getattr(answer, name) for answer in counted if getattr(answer, name) is not None]
        totals[name] = sum(numbers) if numbers else None
    return totals


def lines_by_request(path: Path, unfinished: bool = False) -> dict[str, list[dict[str, Any]]]:
    """The lines of a JSONL file, by request ID. Empty if there is no such file.

    unfinished: the last line may be half written, and is then left out.
    """
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if path.is_file():
        # Only "\n" ends a line: splitlines() would also split at rare characters inside an answer.
        lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        for number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if not unfinished or number < len(lines):
                    raise
            else:
                found[str(record.get("custom_id"))].append(record)
    return dict(found)


def choose(answers: list[Answer]) -> Answer:
    """Normally there is one. If a vendor answered twice, the first that is ok, and the note says so."""
    chosen = next((answer for answer in answers if answer.result == "ok"), answers[0])
    if len(answers) == 1:
        return chosen
    note = f"{len(answers)} answers came back; this is number {answers.index(chosen) + 1}"
    return replace(chosen, note=f"{chosen.note}. {note}" if chosen.note else note)


def make_row(
    request: dict[str, Any], info: dict[str, Any], first: Answer, second: Answer | None = None, retry_id: str = "",
) -> dict[str, Any]:
    """One row. second: the answer of the retry, if this request was sent again; used only if the first is not ok and it is."""
    answer, attempt = first, 1
    if second and first.result != "ok":
        if second.result == "ok":
            answer, attempt = second, 2
        else:
            answer = replace(first, note=f"{first.note.rstrip('.')}. Retry: {second.result}")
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
        "attempt": attempt, "first_failure": "" if first.result == "ok" else first.result,
        "retry_run_id": retry_id if second else "",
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
    # Half an emoji code ("\ud83d") is allowed in JSON but not in a text file, so it is written out as those six characters.
    write_whole(path, text.getvalue().encode("utf-8", "backslashreplace").decode("utf-8"))


def first_few(ids: list[str]) -> str:
    return ", ".join(ids[:5]) + (f", and {len(ids) - 5} more" if len(ids) > 5 else "")
