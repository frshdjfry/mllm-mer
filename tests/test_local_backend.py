"""Offline tests for starting Slurm jobs and reading their state (no Slurm, no GPU).

Whole runs of the Flamingo models are in test_run_experiment_flamingo.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from collect import run_collect_results  # noqa: E402
from local_backend import LocalGpuClient, parse_sacct_gpu_time, parse_sacct_state  # noqa: E402
from registry import append_registry_record, read_registry  # noqa: E402
from schemas import BatchJobRecord  # noqa: E402

SLURM = {"account": "test-account", "partition": "ampere", "time": "00:30:00", "python": "/env/bin/python"}


class LocalBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def script(self, name: str = "test", folder: Path | None = None, **slurm) -> str:
        return LocalGpuClient({"launcher": "slurm", "slurm": {**SLURM, **slurm}}).slurm_script(name, folder or self.tmp)

    def test_gpu_unless_the_config_says_none(self) -> None:
        self.assertIn("#SBATCH --gres=gpu:1", self.script())
        self.assertNotIn("--gres", self.script(gres=None))  # a CPU-only job

    def test_empty_yaml_keys_and_unsafe_names(self) -> None:
        # Keys left empty in YAML are null, not missing.
        script = self.script("EMMA clips__p;rm -rf x", extra_sbatch=None, setup=None)
        self.assertNotIn("None", script)
        self.assertIn("#SBATCH -J EMMA_clips__p_rm_-rf_x\n", script)
        with self.assertRaisesRegex(ValueError, "spaces"):
            self.script(folder=self.tmp / "EMMA clips")

    def test_slurm_states(self) -> None:
        for state, expected in (("", "PENDING"), ("RUNNING\n", "RUNNING"), ("COMPLETED\n", "SUCCEEDED"),
                                ("CANCELLED by 1234\n", "CANCELLED"), ("REQUEUE_HOLD", "PENDING")):
            self.assertEqual(parse_sacct_state(state), f"JOB_STATE_{expected}")
        for failed in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"):
            self.assertEqual(parse_sacct_state(failed), "JOB_STATE_FAILED")
        # Paused, preempted or unknown states are not the end of the job: collect checks again later.
        for paused in ("SUSPENDED", "PREEMPTED", "STOPPED", "RESIZING", "SOME_FUTURE_STATE"):
            self.assertFalse(LocalGpuClient().job_is_finished(parse_sacct_state(paused)), paused)

    def test_gpu_hours(self) -> None:
        # The first is Slurm's real record of a five-song run in November 2026.
        self.assertEqual(parse_sacct_gpu_time("558|billing=32,cpu=32,gres/gpu=1,mem=250G,node=1\n"), (558, 1))
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="1800|cpu=64,gres/gpu=2,mem=500G\n")) as run:
            self.assertEqual(LocalGpuClient().gpu_time("slurm:1"),
                             {"gpu_hours": 1.0, "seconds": 1800, "gpus": 2, "source": "Slurm's record of the job"})
        # Another column, or a line for each step of the job, would give a wrong cost without an error.
        self.assertEqual(run.call_args.args[0],
                         ["sacct", "-j", "1", "-X", "--noheader", "--parsable2", "--format=ElapsedRaw,AllocTRES"])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(LocalGpuClient().gpu_time(f"local:{self.tmp}")["gpu_hours"])  # no machine_info.json
        for ended in ("finished_at", "failed_at"):
            (self.tmp / "machine_info.json").write_text(json.dumps(
                {"started_at": "2026-01-02T03:00:00+00:00", "gpu_count": 1, ended: "2026-01-02T03:15:00+00:00"}))
            self.assertEqual(LocalGpuClient().gpu_time(f"local:{self.tmp}")["gpu_hours"], 0.25)

    def test_completed_without_output_is_not_a_success(self) -> None:
        with mock.patch.object(LocalGpuClient, "_sacct_state", return_value="JOB_STATE_SUCCEEDED"):
            self.assertEqual(LocalGpuClient().get_job_status("slurm:4242", str(self.tmp)), "JOB_STATE_RUNNING")
            (self.tmp / "raw_output.jsonl").write_text("")
            self.assertEqual(LocalGpuClient().get_job_status("slurm:4242", str(self.tmp)), "JOB_STATE_SUCCEEDED")

    def test_collect_goes_on_after_a_job_whose_status_cannot_be_checked(self) -> None:
        registry = self.tmp / "jobs.csv"
        for name, job_id in (("first", "slurm:99"), ("second", f"local:{self.tmp}")):
            append_registry_record(registry, BatchJobRecord(name, job_id, "", "JOB_STATE_PENDING", "", str(self.tmp), "false",
                                                            "d", "m", "p", 1, backend="flamingo"))
        with mock.patch.object(LocalGpuClient, "_sacct_state", side_effect=FileNotFoundError("sacct")), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            run_collect_results(registry, self.tmp / "experiments", project=None, location="global")
        self.assertIn("Skipped first", errors.getvalue())
        self.assertEqual([record.status for record in read_registry(registry)], ["JOB_STATE_PENDING", "JOB_STATE_RUNNING"])


class ProvenanceTest(unittest.TestCase):
    def test_new_untracked_code_counts_as_uncommitted(self) -> None:
        from provenance import has_uncommitted_code
        self.assertFalse(has_uncommitted_code(""))
        self.assertFalse(has_uncommitted_code("?? notes.txt\n?? work/x.wav"))
        self.assertTrue(has_uncommitted_code("?? new_backend.py"))
        self.assertTrue(has_uncommitted_code(" M cli.py"))


if __name__ == "__main__":
    unittest.main()
