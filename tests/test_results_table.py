"""Tests of making results.csv (results_table.py). The rules are in docs/results-table.md."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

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
                                "requests_answered_twice": [], "answers_to_no_request": []})
        self.build()
        self.assertEqual({path: path.read_bytes() for path in after}, after)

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
