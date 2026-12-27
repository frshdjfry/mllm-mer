# Neutral request schema (`requests.jsonl`) and experiment folder — agreed 2026-12-18

Refactor item C13. Drafted 2026-12-17 from the code of that time (`schemas.py`
`RequestItem`, `request_builder.py`, `prompts.py`, `datasets.py`); agreed
2026-12-18 (decision in `docs/decisions.md`, same date). `neutral_requests.py`
builds the file, `python cli.py build-requests` (`experiment.py`) makes the
experiment folder, and `formatters.py` turns each line into a model's own format (C14).
`python cli.py run-experiment` (`run_experiment.py`) sends it.

## What the file is

One JSON line per **song × prompt instance × trial**. It says *what* to ask
about *which* music, and nothing about *how* a particular model is called.
Each backend's formatter (C14) turns a line into that model's native request,
using the model's entry in `config/models.yaml`, and writes what was actually
sent to `native_requests.jsonl`.

Before 2026-12-18, `requests.jsonl` was Gemini's batch format, and the Qwen and
Music Flamingo runners translated *from Gemini's format*. The neutral file
removed that detour.

## Rules

1. **No model settings.** No model name, temperature, seed, top_p, maximum
   output tokens, thinking setting, JSON mode or system prompt. Those come from
   the registry entry and are recorded in `native_requests.jsonl` and
   `run_info.json` (A1, A4).
2. **The same file goes to every model.** Every
   model then provably got the same input: `run_info.json` records the file's
   SHA-256.
3. **The order of the parts is written out**, not worked out by each
   formatter: `parts` is the list in the order the model receives it.
   `audio_position` / `text_position` from the prompt spec decide that order
   when the file is built.
4. **`schema_version` on every line.** Any change to a field's name, type or
   meaning raises it by one. Formatters refuse a version they don't know.

## Fields

| Field | Type | Example | Notes |
|---|---|---|---|
| `schema_version` | int | `1` | |
| `request_id` | str | `P100__gems_felt_simple_v2__t1` | `{file_id}__{prompt_instance_id}__t{trial}`. Unique within an experiment. Goes in the vendor's `custom_id`, never in the message (decisions.md 2026-12-17). |
| `experiment_id` | str | `emma__gems_felt_simple_v2__20261218T1430` | Names this set of requests (dataset × prompt spec, date and time), shared by every model it is sent to. No longer part of `request_id`. |
| `dataset_id` | str | `emma` | |
| `file_id` | str | `P100` | `item_id` in the audio list; `file_id` in a transcriptions file. |
| `source_type` | `"audio"` \| `"text"` | `"audio"` | |
| `audio` | object \| null | see below | Null for text-only lines. |
| `audio.path` | str | `clips/P100.wav` | Path inside the dataset's audio folder (see "Where the audio lives"). |
| `audio.sha256` | str | `9b1f…` | From the audio list (A9); carried into every output. |
| `audio.mime_type` | str | `audio/wav` | From the file extension (`infer_mime_type`). |
| `audio.duration_s` | float | `30.0` | Measured by mllm-mer from the file when `requests.jsonl` is built. `run-experiment` compares it with the model's limit before sending. |
| `transcription` | str \| null | | Text-only lines only. |
| `prompt_id` | str | `gems_felt_simple_v2` | |
| `prompt_instance_id` | str | `gems_felt_simple_v2` | Simple prompts: the `prompt_id` (the old `__base` suffix goes). Templated: `{prompt_id}__item-joy`. |
| `variables` | object | `{}` or `{"item": "joy"}` | Template values; become results columns. |
| `prompt_text_sha256` | str | | SHA-256 of the rendered prompt (today `prompt_text_hash` in `request_metadata.csv`). |
| `parts` | list | see below | What the model is given, in order. |
| `response_schema` | object | `{"wonder": "number", …}` | **Not sent to any model** (A2 option A). Used only to check the answers afterwards: each field and its type (`answers.py`). Each field becomes a column of `results.csv`. |
| `trial` | int | `1` | Counts from 1 (today `trial_index` counts from 0). Number of trials per song from the audio list's `trials` column (A6). |

### `parts`

Each part is one of:

- `{"type": "audio"}` — the line's `audio` (the file itself is described once, in `audio`).
- `{"type": "text", "text": "…"}`

Audio line, default `audio_position: before`:

```json
[{"type": "audio"}, {"type": "text", "text": "Listen to the audio excerpt.\n…"}]
```

Text-only line, default `text_position: before` (one text part, as today,
but transcription first):

```json
[{"type": "text", "text": "<transcription>\n\n<prompt text>"}]
```

## Input files: the song lists

mllm-mer reads these CSV files; lalm-mer-bench writes them. They must have
exactly these columns. A missing or extra column stops the program, so that a
misspelt `trials` cannot quietly mean one trial.

**Audio list** (audio runs), one row per song:

| Column | Required | Example | Notes |
|---|---|---|---|
| `item_id` | yes | `P100` | Unique in the file. Becomes `file_id` in the request lines. |
| `audio_path` | yes | `clips/P100.wav` | Path inside the dataset folder. Not a full path and not a `gs://` address. |
| `sha256` | yes | `9b1f…` | Checksum of the audio file. A file that doesn't match stops the program. |
| `trials` | no | `2` | Times to ask each prompt about this song. Empty or no column: 1. |

**Transcriptions file** (text-only runs): `file_id`, `transcription`, and
optionally `trials`.

Audio must be WAV, MP3, FLAC or OGG, so that its duration can be measured.

## Full example lines

```json
{"schema_version": 1, "request_id": "P100__gems_felt_simple_v2__t1", "experiment_id": "emma__gems_felt_simple_v2__20261218", "dataset_id": "emma", "file_id": "P100", "source_type": "audio", "audio": {"path": "clips/P100.wav", "sha256": "9b1f…", "mime_type": "audio/wav", "duration_s": 30.0}, "transcription": null, "prompt_id": "gems_felt_simple_v2", "prompt_instance_id": "gems_felt_simple_v2", "variables": {}, "prompt_text_sha256": "4c2a…", "parts": [{"type": "audio"}, {"type": "text", "text": "Listen to the audio excerpt.\n…"}], "response_schema": {"wonder": "number", "transcendence": "number"}, "trial": 1}
{"schema_version": 1, "request_id": "L007__lyrics_felt_v1__item-joy__t1", "experiment_id": "lyrics__lyrics_felt_v1__20261218", "dataset_id": "lyrics", "file_id": "L007", "source_type": "text", "audio": null, "transcription": "Example transcription line.", "prompt_id": "lyrics_felt_v1", "prompt_instance_id": "lyrics_felt_v1__item-joy", "variables": {"item": "joy"}, "prompt_text_sha256": "71e0…", "parts": [{"type": "text", "text": "Example transcription line.\n\nRate this felt emotion from 0 to 100: joy"}], "response_schema": {"score": "number"}, "trial": 1}
```

(Shortened with `…`; real lines are complete.)

## Where the audio lives

- **One master copy** of each dataset's audio, in a local folder (for full
  datasets: the per-user folder under `/Data` on a CMS research-room PC).
- **Gemini's Cloud Storage bucket is a copy of that folder**, uploaded from it
  with the same layout, so `clips/P100.wav` is at
  `gs://<bucket>/<dataset>/clips/P100.wav`.
- **A machine that runs a local model** (rr-pc03, Cambridge HPC) also needs a
  copy, since a job can only read files on that machine.
- So each line stores only the path inside the dataset folder. When a run
  starts, it is told where that folder is on this machine or in the bucket.
- **Every copy is checked against the checksums** in the audio list before a
  run. A copy that differs stops the run.
- **One checksum type is stored: SHA-256** (A9). Cloud Storage reports only
  MD5 (and CRC32C) for its files, so the bucket check computes the master's
  MD5 on the fly and compares it with the bucket's; the MD5 is never stored.

## Folder layout

```
outputs/
├── experiments/
│   └── emma__gems_felt_simple_v2__20261218T1430/   one folder per experiment
│       ├── inputs/                                 what lalm-mer-bench sent, copied unchanged
│       │   ├── prompt_spec.yaml
│       │   └── audio_list.csv                      (text-only runs: transcriptions.csv)
│       ├── requests.jsonl                          built from inputs/, the same for every model
│       ├── experiment.json                         build record: ID, date, code commit,
│       │                                           schema_version, checksums, counts, and
│       │                                           the local audio folder it was built from
│       ├── results.csv                             the answers of every run, made from raw_output.jsonl
│       │                                           (docs/results-table.md)
│       └── runs/                                   one folder per model run
│           ├── <model_key>__20261218T1500/
│           │   ├── run_info.json                   model, settings sent, audio location,
│           │   │                                   checksum check, dates, model served, and
│           │   │                                   what became of the requests
│           │   ├── machine_info.json               our own GPU only: GPU and software used
│           │   ├── native_requests.jsonl
│           │   ├── raw_output.jsonl
│           │   └── rejected_requests.jsonl         Qwen's paid API only, if any: requests that got an error
│           └── <another model_key>__20261219T0900/
└── registry/                                       job list
```

- The audio itself is never in the experiment folder: only the list is
  copied. The audio stays in its master folder and its checked copies.
- Run folders carry the run's date and time (UTC), so running a model again
  adds a folder instead of overwriting the first. A run that crashed and
  resumes continues in its own folder.
- A retry (`retry-run`) is a run folder of its own. Its `run_info.json` names the
  run it belongs to in `retry_of`, and its `native_requests.jsonl` holds only the
  requests that were sent again.

Replaces `input_manifest.json`, `prompt_instances.json`,
`experiment_spec.json` and `request_metadata.csv`: their content is in
`requests.jsonl`, `experiment.json` or `run_info.json`.

## What changes for what the models receive

Every change this makes to what a model receives is already on the "Expected
snapshot changes" list in the local refactor to-do (request IDs, no sampling
settings, text-only order). The 0→1 trial count and the dropped `__base` only
change the request ID, which that list covers.

## Questions answered (2026-12-18)

1. **One `requests.jsonl` for all models:** yes, with no model field.
2. **Where the audio is:** one master folder plus checked copies; each line
   stores the path inside the dataset folder, and each run is told where that
   folder is (see "Where the audio lives").
3. **Text-only lines:** one text part, transcription first, then the prompt,
   separated by a blank line.
4. **Experiment versus run:** an experiment is the set of requests; a run is
   that experiment sent to one model, in `runs/<model_key>__<date>/`.
5. **Fewer files:** `input_manifest.json`, `prompt_instances.json`,
   `experiment_spec.json` and `request_metadata.csv` are dropped (see
   "Folder layout").
