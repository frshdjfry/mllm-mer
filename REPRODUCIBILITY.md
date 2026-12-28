# Reproducibility: what each run records

Maps the items that reproducibility checklists (e.g. NeurIPS, ACL Responsible
NLP) ask for to where they are recorded. Paths are relative to
`outputs/experiments/<experiment>/`; `<run>` is `runs/<model>__<time>/`.

| Checklist item | Where it is recorded |
|---|---|
| Exact model and version | `<run>/run_info.json` → `model` (the whole entry from `config/models.yaml`, with the pinned revision for the models on our own GPU, Flamingo, Qwen3-Omni and MOSS-Music) and `models_served` (what the provider said answered; also on every line of `<run>/raw_output.jsonl`). Qwen's paid API only repeats back the name requested. |
| Full prompts | `inputs/prompt_spec.yaml`; `requests.jsonl` (every rendered prompt, with `prompt_text_sha256`); `<run>/native_requests.jsonl` (exactly what was sent; for Qwen's paid API and GPT, the audio is named instead of included). |
| Settings | Three that change how a model answers. MOSS-Music is given a longest answer, 1,024 or 2,048 tokens, from its makers' examples, and time markers, which its makers' examples turn on. And random sampling is switched on for Qwen3-Omni Thinking. Its settings file has the values for sampling but not the switch, so this is our reading of what Qwen meant (`docs/decisions.md`, 2026-12-25). Gemini and GPT are asked for a summary of their reasoning, and OpenAI not to keep GPT's answers or cache its requests. `run_info.json` → `model.settings_sent`, and `model.documented_defaults` with their sources and the date checked. Our own GPU: `<run>/machine_info.json` → `settings_used`, and for MOSS-Music `time_markers`. |
| Random seeds | None: seeds did not make answers repeatable (`docs/decisions.md`). |
| Number of runs and variability | `trials` per song in `inputs/`; every trial is its own line. |
| Failed requests and retries | `results.csv` → `result`, `note`, `first_failure` and `attempt`, with one row for every request; `<run>/run_info.json` → `results` and `requests_not_ok`. Failure rates come from the first attempt. One retry at most (`docs/decisions.md`). |
| How answers became data | `docs/results-table.md`: the same rules for every model. `results.csv` → `repairs` says what was put right before an answer was read, and `raw_answer` holds the original. |
| Dates and run times | `experiment.json` → `created_at`; `run_info.json` → `started_at`, `job.submitted_at`, `collected_at`; Qwen's paid API: `attempts`; our own GPU: `machine_info.json`. |
| Compute | Our own GPU: GPU hours in `run_info.json` → `gpu_time`; GPU, its peak memory, host and Slurm job in `machine_info.json`. The others: each run's total tokens in `run_info.json` → `tokens`, and the price per million on the day it was checked in `model.price`. |
| Software versions | Our own GPU: `<run>/environment.txt` (every package) and `machine_info.json`; for MOSS-Music also `moss_music_code`, the commit of its makers' code, and `ffmpeg`, the version that read the songs. Qwen's paid API: Python and `openai` versions in `run_info.json` → `attempts`. |
| Which code produced the result | `experiment.json`, `run_info.json` and `machine_info.json` → `code_version` (git commit, branch, and whether there were uncommitted changes). With uncommitted changes, the commit alone does not reproduce the run. |
| Exactly which data | `inputs/audio_list.csv`: every file with its SHA-256, checked when the experiment is built and again before each run (`run_info.json` → `audio_check`). |
| Requests unchanged since they were built | `experiment.json` → `sha256`, checked before each run. |
| Licences | Flamingo models: NVIDIA OneWay Noncommercial (research only). Qwen3-Omni: Apache 2.0. MOSS-Music: weights Apache 2.0; its makers' code has no licence file and is not copied here. Dataset licences belong to the project using this code. |
| Raw outputs kept unaltered | `<run>/raw_output.jsonl`. Gemini's and GPT's lines are as returned; GPT's failed requests, which OpenAI returns in a second file, come after the answers. Those of Qwen's paid API and of our own GPU hold the answer text as returned, in the same layout as Gemini's. |

Known limits: models behind an API (Gemini, GPT, Qwen Omni) can change or be retired, so an
exact re-run is not possible in the long term. Report the model served, the run dates
and the variability across trials. The models on our own GPU can be re-run from the pinned
revision and `environment.txt`.

Experiments made before 2026-12-18 use an older layout. This file at the git tag
`old-submit-commands` describes it.
