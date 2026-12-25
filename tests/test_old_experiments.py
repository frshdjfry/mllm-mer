"""Experiments made before run-experiment (2026-12-18) must still collect and rebuild as they did.

Their folders hold request_metadata.csv, prompt_instances.json, input_manifest.json and
experiment_spec.json, with the answers in results/.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import collect  # noqa: E402
from registry import append_registry_record, read_registry  # noqa: E402
from schemas import BatchJobRecord  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
NAME = "example-dataset__perceived_simple_v1__1700000000"


class OldExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "outputs/experiments"
        self.registry = self.tmp / "outputs/registry/jobs.csv"
        self.folder = self.root / NAME
        self.raw = self.folder / "results/raw_output.jsonl"

    def make(self, backend: str, fixture: str, **files: dict) -> str:
        """An old experiment folder, as the old submit commands left it. Returns its raw answers."""
        (self.folder / "results").mkdir(parents=True)
        shutil.copyfile(FIXTURES / f"{fixture}_request_metadata_v1.csv", self.folder / "request_metadata.csv")
        (self.folder / "experiment_spec.json").write_text(json.dumps({"code_version": {"commit": "a" * 40}}))
        for name, content in files.items():
            (self.folder / name.replace("__", "/")).with_suffix(".json").write_text(json.dumps(content))
        append_registry_record(self.registry, BatchJobRecord(
            NAME, "job-1", "2026-01-01", "JOB_STATE_PENDING", "", "", "false", "d", "m", "p", 1, "1.0", "", backend))
        return (FIXTURES / f"{fixture}_raw_output_v1.jsonl").read_text(encoding="utf-8")

    def table(self) -> list[dict]:
        with (self.folder / "results/parsed_long.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual((self.folder / "results/parsed_long.csv").read_bytes(),
                         (self.root.parent / f"experiment_results/{NAME}.csv").read_bytes())
        return [{key: value for key, value in row.items() if key != "created_at"} for row in rows]

    def test_gemini_collects_and_rebuilds_to_the_same_table(self) -> None:
        answers = self.make("vertex", "gemini")
        client = mock.Mock(**{"get_job_status.return_value": "JOB_STATE_SUCCEEDED", "job_is_finished.return_value": True,
                              "job_succeeded.return_value": True, "download_job_output_text.return_value": answers})
        with mock.patch.object(collect, "VertexBatchClient", return_value=client):
            self.assertEqual(collect.run_collect_results(self.registry, self.root, "project", "global"), [NAME])
        self.assertEqual(self.raw.read_text(encoding="utf-8"), answers)
        self.assertEqual(read_registry(self.registry)[0].result_collected, "true")
        collected = self.table()
        self.assertEqual(len(collected), 3)
        self.assertEqual({(row["backend"], row["model_served"], row["code_commit"], row["hardware"]) for row in collected},
                         {("vertex", "gemini-3.8-flash", "a" * 40, "google_hosted")})

        self.assertEqual(collect.run_rebuild_results(self.registry, self.root), [NAME])
        self.assertEqual(self.table(), collected)
        self.assertEqual(self.raw.read_text(encoding="utf-8"), answers)  # only read

    def rebuild(self, answers: str) -> list[dict]:
        self.raw.write_text(answers, encoding="utf-8")
        records = read_registry(self.registry)
        records[0].result_collected = "true"
        from registry import write_registry

        write_registry(self.registry, records)
        collect.run_rebuild_results(self.registry, self.root)
        return self.table()

    def test_a_qwen_run_resumed_with_newer_code_says_so(self) -> None:
        attempts = [{"code_version": {"commit": letter * 40}, "answered_this_attempt": 1} for letter in "bc"]
        for row in self.rebuild(self.make("qwen", "qwen", results__run_info={"attempts": attempts})):
            self.assertTrue(row["code_commit"].startswith(f"mixed: {'b' * 40}, {'c' * 40}"), row["code_commit"])
            self.assertEqual(row["hardware"], "alibaba_hosted")

    def test_music_flamingo_rows_name_the_model_and_gpu(self) -> None:
        info = {"model": "nvidia/music-flamingo-hf@abc", "gpu": "NVIDIA A100", "code_version": {"commit": "d" * 40}}
        for row in self.rebuild(self.make("music-flamingo", "gemini", results__run_info=info)):
            self.assertEqual((row["hardware"], row["code_commit"]), ("NVIDIA A100", "d" * 40))
            self.assertEqual(row["backend"], "music-flamingo")  # the name of that time, not today's


if __name__ == "__main__":
    unittest.main()
