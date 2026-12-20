# Reproducibility: what each run records

Maps the items that reproducibility checklists (e.g. NeurIPS, ACL Responsible
NLP) ask for to where they are recorded. Paths are relative to
`outputs/experiments/<experiment>/`; `<run>` is `runs/<model>__<time>/`.

| Checklist item | Where it is recorded |
|---|---|
| Exact model and version | `<run>/run_info.json` → `model` (the whole entry from `config/models.yaml`, with the pinned revision for Music Flamingo) and `models_served` (what the provider said answered; also on every line of `<run>/raw_output.jsonl`). Qwen only repeats back the name requested. |
| Full prompts | `inputs/prompt_spec.yaml`; `requests.jsonl` (every rendered prompt, with `prompt_text_sha256`); `<run>/native_requests.jsonl` (exactly what was sent). |
| Settings | None are sent, except that Gemini is asked for a summary of its reasoning. `run_info.json` → `model.settings_sent`, and `model.documented_defaults` with their sources and the date checked. Music Flamingo: `<run>/machine_info.json` → `generation_config`. |
| Random seeds | None: seeds did not make answers repeatable (`docs/decisions.md`). |
| Number of runs and variability | `trials` per song in `inputs/`; every trial is its own line. |
| Failed requests and retries | `results.csv` → `result`, `note`, `first_failure` and `attempt`, with one row for every request; `<run>/run_info.json` → `results` and `requests_not_ok`. Failure rates come from the first attempt. One retry at most (`docs/decisions.md`). |
| How answers became data | `docs/results-table.md`: the same rules for every model. `results.csv` → `repairs` says what was taken off around an answer, and `raw_answer` holds the original. |
| Dates and run times | `experiment.json` → `created_at`; `run_info.json` → `started_at`, `job.submitted_at`, `collected_at`; Qwen: `attempts`; Music Flamingo: `machine_info.json`. |
| Compute | Music Flamingo: GPU, host and Slurm job in `machine_info.json`. Gemini and Qwen: token counts in `raw_output.jsonl`. |
| Software versions | Music Flamingo: `<run>/environment.txt` (every package) and `machine_info.json`. Qwen: Python and `openai` versions in `run_info.json` → `attempts`. |
| Which code produced the result | `experiment.json`, `run_info.json` and `machine_info.json` → `code_version` (git commit, branch, and whether there were uncommitted changes). With uncommitted changes, the commit alone does not reproduce the run. |
| Exactly which data | `inputs/audio_list.csv`: every file with its SHA-256, checked when the experiment is built and again before each run (`run_info.json` → `audio_check`). |
| Requests unchanged since they were built | `experiment.json` → `sha256`, checked before each run. |
| Licences | Music Flamingo: NVIDIA OneWay Noncommercial (research only). Dataset licences belong to the project using this code. |
| Raw outputs kept unaltered | `<run>/raw_output.jsonl`. Gemini's lines are as returned. Qwen's and Music Flamingo's hold the answer text as returned, in the same layout as Gemini's. |

Known limits: models behind an API (Gemini, Qwen) can change or be retired, so an
exact re-run is not possible in the long term. Report the model served, the run dates
and the variability across trials. Music Flamingo can be re-run from the pinned
revision and `environment.txt`.

Experiments made before 2026-12-18 use an older layout. This file at the git tag
`old-submit-commands` describes it.
