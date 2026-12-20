"""Tests of making results.csv (results_table.py). The rules are in docs/results-table.md."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cli  # noqa: E402
import results_table  # noqa: E402
from collect import run_rebuild_results  # noqa: E402
from schemas import ANSWER_COLUMNS, LAST_COLUMNS, REQUEST_COLUMNS, RUN_COLUMNS  # noqa: E402

NAME = "example__p__20260102T0304"
SONGS = ["a", "b", "c"]
IDS = [f"{song}__p__t1" for song in SONGS]


def gemini(request_id: str, text: str, **others) -> dict:
    return {"custom_id": request_id, "status": "", "response": {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}], "modelVersion": "served"}, **others}


class ResultsTableTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "outputs/experiments"
        self.registry = Path(folder.name) / "outputs/registry/jobs.csv"
        self.folder = self.root / NAME

    def make(self, schema: dict | None = None, variables: dict | None = None, name: str = NAME) -> None:
        requests = [{
            "request_id": request_id, "experiment_id": name, "dataset_id": "example", "file_id": song,
            "audio": {"path": f"{song}.mp3", "sha256": song * 64}, "prompt_id": "p", "prompt_instance_id": "p",
            "variables": variables or {}, "prompt_text_sha256": "f" * 64, "response_schema": schema or {"joy": "number"}, "trial": 1,
        } for song, request_id in zip(SONGS, IDS, strict=True)]
        text = "".join(json.dumps(request) + "\n" for request in requests)
        (self.root / name / "runs").mkdir(parents=True)
        (self.root / name / "requests.jsonl").write_text(text)
        (self.root / name / "experiment.json").write_text(
            json.dumps({"sha256": {"requests.jsonl": hashlib.sha256(text.encode()).hexdigest()}}))

    def run_of(self, model: str, lines: list[dict] | None, status: str = "JOB_STATE_SUCCEEDED", started: str = "2026-01-02T03:04",
               rejected: list[dict] | None = None, name: str = NAME) -> Path:
        folder = self.root / name / "runs" / f"{model}__{started}"
        folder.mkdir()
        (folder / "run_info.json").write_text(json.dumps({
            "run_id": folder.name, "started_at": started, "status": status, "job": {"submitted_at": started},
            "model": {"key": model, "documented_defaults": {"thinking": "HIGH"}}}))
        for file, content in (("raw_output.jsonl", lines), ("rejected_requests.jsonl", rejected)):
            if content is not None:
                (folder / file).write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in content), encoding="utf-8")
        return folder

    def build(self, only: str | None = None) -> tuple[list[str], str]:
        with contextlib.redirect_stderr(io.StringIO()) as messages:
            return run_rebuild_results(self.registry, self.root, only), messages.getvalue()

    def table(self) -> list[dict[str, str]]:
        self.build()
        with (self.folder / "results.csv").open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    # --- nothing is lost silently ---------------------------------------------------

    def test_a_lost_answer_still_has_a_row_and_is_named(self) -> None:
        self.make()
        self.run_of("m", [gemini(IDS[2], '{"joy": 3}'), gemini(IDS[0], "[]")], status="JOB_STATE_EXPIRED")
        rows = self.table()
        self.assertEqual([(row["request_id"], row["result"], row["note"], row["joy"]) for row in rows], [
            (IDS[0], "empty", "[]", ""),
            (IDS[1], "missing", "No answer came back; the run ended with JOB_STATE_EXPIRED", ""),
            (IDS[2], "ok", "", "3")])
        self.assertEqual([row["first_failure"] for row in rows], ["empty", "missing", ""])
        self.assertIn(f"1 ok, 1 empty ({IDS[0]}), 1 missing ({IDS[1]})", self.build()[1])

    def test_a_run_without_any_answer_has_its_rows(self) -> None:
        self.make()
        self.run_of("m", None, status="JOB_STATE_FAILED")
        self.assertEqual([row["result"] for row in self.table()], ["missing"] * 3)

    def test_what_qwen_refused(self) -> None:
        self.make()
        bare, named = "Error code: 400", "Output data may contain inappropriate content."
        self.run_of("m", [gemini(IDS[0], '{"joy": 1}')],
                    rejected=[{"custom_id": IDS[1], "error": bare}, {"custom_id": IDS[2], "error": named}])
        self.assertEqual([(row["result"], row["note"]) for row in self.table()],
                         [("ok", ""), ("refused", f"{bare}, no reason given"), ("refused", named)])

    def test_an_unfinished_run_is_left_out_and_named(self) -> None:
        self.make()
        self.run_of("waiting", None, status="JOB_STATE_PENDING")
        cut = self.run_of("cut", None, status="JOB_STATE_FAILED")
        (cut / "raw_output.jsonl.partial").write_text(json.dumps(gemini(IDS[0], '{"joy": 1}')) + "\n")
        made, messages = self.build()
        self.assertEqual(made, [])
        self.assertFalse((self.folder / "results.csv").exists())
        self.assertRegex(messages, "waiting.*LEFT OUT.*JOB_STATE_PENDING")
        self.assertRegex(messages, "cut.*LEFT OUT.*answers so far are in raw_output.jsonl.partial")
        self.run_of("done", [gemini(request_id, '{"joy": 1}') for request_id in IDS])
        self.assertEqual({row["model"] for row in self.table()}, {"done"})
        self.assertIn("LEFT OUT", self.build()[1])

    def test_an_answer_to_no_request_is_named(self) -> None:
        self.make()
        self.run_of("m", [gemini(request_id, '{"joy": 1}') for request_id in [*IDS, "stranger"]])
        self.assertEqual(len(self.table()), 3)
        self.assertRegex(self.build()[1], "WARNING.*belong to no request: stranger")

    def test_an_answer_that_came_twice(self) -> None:
        self.make()
        self.run_of("m", [gemini(IDS[0], '{"joy": 1}'), gemini(IDS[0], '{"joy": 2}'), gemini(IDS[1], ""), gemini(IDS[1], '{"joy": 3}'),
                          gemini(IDS[2], '{"joy": 4}')])
        self.assertEqual([(row["result"], row["joy"], row["note"]) for row in self.table()], [
            ("ok", "1", "2 answers came back; this is number 1"), ("ok", "3", "2 answers came back; this is number 2"), ("ok", "4", "")])

    def test_a_changed_request_list_is_refused_and_the_others_are_still_made(self) -> None:
        self.make()
        self.run_of("m", [])
        self.make(name="other")
        self.run_of("m", [], name="other")
        (self.folder / "requests.jsonl").write_text("")
        made, messages = self.build()
        self.assertEqual(made, ["other"])
        self.assertRegex(messages, f"Could not make the table of {NAME}.*was changed after it was built")

    # --- retries --------------------------------------------------------------------------

    def retry(self, of: Path, lines: list[dict] | None, sent: list[str], **others) -> Path:
        folder = self.run_of("m", lines, started="2026-01-03", **others)
        info = json.loads((folder / "run_info.json").read_text())
        (folder / "run_info.json").write_text(json.dumps({**info, "retry_of": of.name}))
        (folder / "native_requests.jsonl").write_text("".join(json.dumps({"custom_id": request_id}) + "\n" for request_id in sent))
        return folder

    def shown(self) -> list[tuple]:
        return [tuple(row[name] for name in ("result", "note", "attempt", "first_failure", "joy")) for row in self.table()]

    def test_a_retry_fills_in_only_what_was_not_ok(self) -> None:
        self.make()
        first = self.run_of("m", [gemini(IDS[0], '{"joy": 1}'), gemini(IDS[1], "[]")])
        retry = self.retry(first, [gemini(IDS[1], '{"joy": 2}'), gemini(IDS[2], "Sorry")], sent=IDS[1:])
        self.assertEqual(self.shown(), [
            ("ok", "", "1", "", "1"), ("ok", "", "2", "empty", "2"),
            ("missing", "No answer came back; the run ended with JOB_STATE_SUCCEEDED. Retry: unexpected", "1", "missing", "")])
        rows = self.table()
        self.assertEqual([row["retry_run_id"] for row in rows], ["", retry.name, retry.name])
        self.assertEqual({row["run_id"] for row in rows}, {first.name})
        counts = [json.loads((folder / "run_info.json").read_text())["results"] for folder in (first, retry)]
        self.assertEqual(counts, [{"ok": 1, "empty": 1, "missing": 1}, {"ok": 1, "unexpected": 1}])  # each run its own
        self.assertIn(f"{retry.name} (retry of {first.name}): 1 ok, 1 unexpected", self.build()[1])

    def test_a_good_first_answer_is_never_replaced(self) -> None:
        self.make()
        first = self.run_of("m", [gemini(request_id, '{"joy": 1}') for request_id in IDS])
        self.retry(first, [gemini(request_id, '{"joy": 2}') for request_id in IDS], sent=IDS)
        self.assertEqual(self.shown(), [("ok", "", "1", "", "1")] * 3)

    def test_if_both_attempts_fail_the_row_describes_the_first(self) -> None:
        self.make()
        first = self.run_of("m", [gemini(IDS[0], '{"joy": "high"}'), gemini(IDS[1], '{"joy": 1}'), gemini(IDS[2], '{"joy": 1}')])
        self.retry(first, None, sent=[IDS[0]], status="JOB_STATE_EXPIRED")
        row = self.table()[0]
        self.assertEqual((row["result"], row["joy"], row["raw_answer"]), ("incomplete", "high", '{"joy": "high"}'))
        self.assertEqual(row["note"], 'wrong type: joy ("high"). Retry: missing')

    def test_an_unfinished_retry_changes_nothing_yet(self) -> None:
        self.make()
        first = self.run_of("m", [gemini(IDS[0], "[]")])
        before = self.table()
        self.retry(first, None, sent=IDS, status="JOB_STATE_PENDING")
        self.assertEqual(self.table(), before)
        self.assertRegex(self.build()[1], "2026-01-03: LEFT OUT")

    def test_a_retry_whose_first_run_is_gone_is_named(self) -> None:
        self.make()
        first = self.run_of("m", [])
        self.retry(first, [gemini(IDS[0], '{"joy": 2}')], sent=IDS)
        shutil.rmtree(first)
        self.assertIn(f"is a retry of {first.name}, which is not in the table", self.build()[1])

    # --- columns and values -----------------------------------------------------------

    def test_columns(self) -> None:
        self.make(schema={"rating": "number", "why": "string"}, variables={"item": "joy"})
        self.run_of("second", [gemini(request_id, '{"rating": 7.50, "why": "x"}') for request_id in IDS], started="2026-01-03")
        self.run_of("first", [gemini(request_id, '{"rating": null}') for request_id in IDS])
        rows = self.table()
        self.assertEqual(list(rows[0]), [*REQUEST_COLUMNS, "item", *RUN_COLUMNS, *ANSWER_COLUMNS, "rating", "why", *LAST_COLUMNS])
        self.assertEqual([(row["model"], row["file_id"]) for row in rows],
                         [(model, song) for model in ("first", "second") for song in SONGS])
        self.assertEqual({key: rows[3][key] for key in ("item", "rating", "why", "audio_path", "model_served", "thinking", "attempt")}, {
            "item": "joy", "rating": "7.5", "why": "x", "audio_path": "a.mp3", "model_served": "served", "thinking": "HIGH", "attempt": "1"})
        self.assertEqual((rows[0]["rating"], rows[0]["result"]), ("null", "incomplete"))

    def test_a_model_can_never_replace_our_columns(self) -> None:
        self.make(schema={"joy": "number", "model": "string", "item": "string"}, variables={"item": "ours"})
        self.run_of("m", [gemini(request_id, '{"joy": 1, "model": "x", "item": "y", "file_id": "z"}') for request_id in IDS])
        row = self.table()[0]
        self.assertEqual((row["model"], row["item"], row["file_id"], row["result"]), ("m", "ours", "a", "ok"))
        self.assertEqual(json.loads(row["extra_fields"]), {"model": "x", "item": "y", "file_id": "z"})

    def test_answers_are_kept_exactly(self) -> None:
        self.make()
        texts = ['```json\r\n{"joy": 1}\r\n```', 'Café, "quoted"\u2028; 音楽\r', "=1+1"]
        self.run_of("m", [gemini(request_id, text) for request_id, text in zip(IDS, texts, strict=True)])
        self.assertEqual([row["raw_answer"] for row in self.table()], texts)

    def test_one_odd_answer_never_keeps_the_others_out_of_the_table(self) -> None:
        self.make()
        half_an_emoji = json.dumps({"joy": 2, "why": "\ud83d"})
        # At every depth: reading and writing must give up at the same one, or writing the table would fail.
        for depth in (10, *range(900, 1010, 5), 3000):
            deep = '{"joy": 1, "more": ' + "[" * depth + "]" * depth + "}"
            shutil.rmtree(self.folder / "runs")
            (self.folder / "runs").mkdir()
            self.run_of("m", [gemini(IDS[0], deep), gemini(IDS[1], half_an_emoji), gemini(IDS[2], '{"joy": 3}')])
            rows = self.table()
            self.assertEqual([(row["result"], row["joy"]) for row in rows[1:]], [("ok", "2"), ("ok", "3")], depth)
            self.assertEqual(rows[0]["result"], "ok" if depth == 10 else rows[0]["result"])
        self.assertEqual(rows[0]["result"], "unexpected")
        self.assertEqual(json.loads(rows[1]["extra_fields"]), {"why": "\ud83d"})

    def test_one_problem_experiment_does_not_stop_the_others(self) -> None:
        for name in (NAME, "other"):
            self.make(name=name)
            self.run_of("m", [], name=name)
        real = results_table.read_run
        with mock.patch.object(results_table, "read_run", lambda folder, *rest: 1 / 0 if NAME in str(folder) else real(folder, *rest)):
            made, messages = self.build()
        self.assertEqual(made, ["other"])
        self.assertIn(f"Could not make the table of {NAME}: ZeroDivisionError", messages)

    def test_two_runs_that_end_together_are_both_in_the_table(self) -> None:
        self.make()
        answers = [gemini(request_id, '{"joy": 1}') for request_id in IDS]
        self.run_of("first", answers)
        second = self.run_of("second", answers, status="running", started="2026-01-03")
        real, others = results_table.save_table, []

        def while_the_second_ends(*arguments) -> None:
            if not others:
                info = json.loads((second / "run_info.json").read_text())
                (second / "run_info.json").write_text(json.dumps({**info, "status": "JOB_STATE_SUCCEEDED"}))
                others.append(threading.Thread(target=results_table.update_table, args=(second,)))
                others[0].start()
                others[0].join(timeout=0.3)  # it has to wait for us
            real(*arguments)

        with mock.patch.object(results_table, "save_table", while_the_second_ends):
            results_table.build_results_table(self.folder)
            others[0].join(timeout=10)
        with (self.folder / "results.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual({row["model"] for row in csv.DictReader(handle)}, {"first", "second"})

    # --- the command --------------------------------------------------------------------

    def test_only_the_table_and_the_counts_are_written_and_the_same_each_time(self) -> None:
        self.make()
        run = self.run_of("m", [gemini(IDS[0], '{"joy": 1}')], rejected=[{"custom_id": IDS[1], "error": "Error code: 400"}])
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(self.build()[0], [NAME])
        after = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual({path for path in after if after[path] != before.get(path)}, {self.folder / "results.csv", run / "run_info.json"})
        info, old_info = json.loads(after[run / "run_info.json"]), json.loads(before[run / "run_info.json"])
        self.assertEqual(info, {**old_info, "results": {"ok": 1, "refused": 1, "missing": 1},
                                "requests_not_ok": {"refused": [IDS[1]], "missing": [IDS[2]]},
                                "requests_answered_twice": [], "answers_to_no_request": [],
                                "tokens": {"answers_counted": 0, "input_tokens": None, "output_tokens": None, "reasoning_tokens": None}})
        self.build()
        self.assertEqual({path: path.read_bytes() for path in after}, after)

    def test_the_tokens_of_a_run_include_every_answer_that_came_back(self) -> None:
        """Also one that is not ok, and both of two answers to one request: each was paid for."""
        self.make()
        lines = [gemini(IDS[0], '{"joy": 1}'), gemini(IDS[0], '{"joy": 2}'), gemini(IDS[1], "no")]
        for number, line in enumerate(lines, start=1):
            line["response"]["usageMetadata"] = {"promptTokenCount": 100, "candidatesTokenCount": number}
        lines[0]["response"]["usageMetadata"]["thoughtsTokenCount"] = 50
        run = self.run_of("m", [*lines, gemini(IDS[2], "")])  # the last without a count
        self.build()
        self.assertEqual(json.loads((run / "run_info.json").read_text())["tokens"],
                         {"answers_counted": 3, "input_tokens": 300, "output_tokens": 6, "reasoning_tokens": 50})

    def test_the_tokens_of_an_answer_without_text_are_counted_too(self) -> None:
        """Gemini gives no output count when it wrote nothing, e.g. when it blocked the request; the input is still charged."""
        self.make()
        blocked = gemini(IDS[0], "")
        blocked["response"].update(promptFeedback={"blockReason": "PROHIBITED_CONTENT"}, usageMetadata={"promptTokenCount": 100})
        thinking = gemini(IDS[1], "")
        thinking["response"]["usageMetadata"] = {"promptTokenCount": 100, "thoughtsTokenCount": 900}
        run = self.run_of("m", [blocked, thinking])
        self.build()
        self.assertEqual(json.loads((run / "run_info.json").read_text())["tokens"],
                         {"answers_counted": 2, "input_tokens": 200, "output_tokens": None, "reasoning_tokens": 900})

    def test_every_experiment_only_when_asked(self) -> None:
        """It would also write the tables of the old experiments again, with other columns."""
        self.make()
        self.run_of("m", [])
        where = ["--artifacts-root", str(self.root), "--registry-path", str(self.registry)]
        for choice, made in (([], False), (["--all"], True)):
            with mock.patch.object(sys, "argv", ["cli.py", "rebuild-results", *choice, *where]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with contextlib.nullcontext() if made else self.assertRaises(SystemExit):
                    cli.main()
            self.assertEqual((self.folder / "results.csv").is_file(), made)

    def test_one_experiment(self) -> None:
        for name in (NAME, "other"):
            self.make(name=name)
            self.run_of("m", [], name=name)
        self.assertEqual(self.build(only="other")[0], ["other"])
        self.assertFalse((self.folder / "results.csv").exists())
        with self.assertRaisesRegex(ValueError, "No experiment at"):
            self.build(only="typo")


if __name__ == "__main__":
    unittest.main()
