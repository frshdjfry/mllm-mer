# mllm-mer: listening experiments with audio language models

Plays songs to audio language models, asks them questions about the music, and keeps a
complete record of what each model was given and what it answered. The same questions go
to every model:

| Model | Runs on | Names in `config/models.yaml` |
|---|---|---|
| Gemini | Google Cloud (Vertex AI), as a batch job | `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-helium`, `gemini-4-carbon`, `gemini-3.5-flash-lite` |
| GPT | OpenAI, as a batch job | `gpt-6.3-astra` |
| Qwen Omni | Alibaba Cloud (Model Studio), one request at a time | `qwen3.5-omni-plus-2026-03-15`, `qwen3.8-omni-flash` |
| Music Flamingo, Audio Flamingo Next | a GPU of your own, directly or through Slurm | `music-flamingo-2601-hf`, `audio-flamingo-next-hf` |
| Qwen3-Omni, Qwen's open models | the same | `qwen3-omni-30b-a3b-instruct`, `qwen3-omni-30b-a3b-thinking` |
| MOSS-Music, the OpenMOSS team's open models | the same | `moss-music-8b-instruct`, `moss-music-8b-thinking` |

Why things are as they are: `docs/decisions.md`. Every field of the request file:
`docs/request-schema.md`. Every label and column of the results table: `docs/results-table.md`.

## How it works

1. **`build-requests`** makes an experiment: one request per song × prompt × trial. Sends nothing.
2. **`run-experiment`** checks everything and shows what one model would receive. It sends
   only with `--send`. Run it once per model; every model gets the same requests.
3. **`collect-results`** fetches the answers of Gemini, GPT and Slurm runs when they are ready.
   Qwen's paid API answers while the command runs, so there is nothing to collect.
4. **`results.csv`** is made each time answers arrive: one table per experiment, for all models.
5. **`retry-run`** sends the requests without a usable answer once more, if you want.

## Setup

```bash
git clone https://github.com/frshdjfry/mllm-mer.git
cd mllm-mer
python -m venv .venv
source .venv/bin/activate
pip install google-genai google-cloud-storage PyYAML soundfile "openai>=3.74.1"
```

**Gemini.** Install the [gcloud CLI](https://docs.cloud.google.com/sdk/docs/install-sdk), enable
Vertex AI for your project, then:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-project-id"
```

**GPT.** Copy `.env.example` to `.env` (gitignored) and fill in `OPENAI_API_KEY`. If your computer already
sets `OPENAI_API_KEY`, that one is used instead.

**Qwen Omni.** Copy `.env.example` to `.env` (gitignored) and fill in `DASHSCOPE_API_KEY` and
`QWEN_BASE_URL`. Singapore and Beijing have different keys and addresses.

**Flamingo, Qwen3-Omni and MOSS-Music.** See [below](#models-on-your-own-gpu).

## 1. Build an experiment

```bash
python cli.py build-requests --dataset emma --prompt-spec examples/templated_emotion_prompt.yaml \
  --audio-list audio_list.csv --audio-folder /Data/you/emma
```

It prints the experiment's name, `<dataset>__<prompt_id>__<date and time in UTC>`, and the
first request. Nothing is built if an audio file is missing or does not match its checksum.

**The audio list** is a CSV with exactly these columns:

| Column | Meaning |
|---|---|
| `item_id` | The song's ID, unique in the list. The model never sees it. |
| `audio_path` | Path inside `--audio-folder`, e.g. `clips/P100.wav` |
| `sha256` | The file's SHA-256 checksum |
| `trials` | Optional: how often each prompt is asked about this song (default 1) |

**For a text-only experiment,** give `--transcriptions` instead: a CSV with `file_id`,
`transcription` and optionally `trials` ([example](examples/transcriptions.csv)). Not for
the models on your own GPU.

**The prompt spec** is a YAML file: one fixed question ([example](examples/simple_prompt.yaml)),
or a template asked once per value ([example](examples/templated_emotion_prompt.yaml)).

- **Ask for JSON, and name the answer's fields, in the prompt text.** `response_schema` is not
  sent to any model. It lists each field with its type (`number`, `integer`, `string` or
  `boolean`; no other type is accepted), to check the answers afterwards. Each field becomes a column of the results table.
- `audio_position: before` (default) or `after` the prompt text. The Flamingo models always get
  the audio first, so they refuse `after`.
- `text_position: before` (default) or `after`: the same for transcriptions.

## 2. Run it on a model

```bash
python cli.py run-experiment --experiment <name> --model qwen3.8-omni-flash --audio-folder /Data/you/emma
```

This checks and shows, and sends nothing. Add `--send` to send it. `--audio-folder` is where
*this model* reads the audio:

| Model | `--audio-folder` | Also needed |
|---|---|---|
| Gemini | `gs://bucket/folder`, a copy of the folder the experiment was built from | The original folder, on the same computer: the bucket's files are checked against it. Without audio: `--batch-folder gs://...` |
| GPT | a local folder; wav, mp3, m4a or ogg, each file up to 100 MB | |
| Qwen Omni | a local folder; each file under 10 MB once encoded | |
| Flamingo, Qwen3-Omni, MOSS-Music | a local folder on the computer with the GPU | `--machine-config` |

**A clip longer than the model accepts** stops the run, and the clips are named: 20 minutes
for Music Flamingo and GPT, 30 minutes for Audio Flamingo Next, 40 minutes
for Qwen3-Omni, 10 minutes for MOSS-Music (its makers name no limit: see `config/models.yaml`), 3 hours for Qwen Omni, 8.4 hours for Gemini.

**No settings are sent.** Temperature, answer length and the rest stay at each model's own
defaults, listed with their sources in `config/models.yaml`. Three exceptions change how a model answers. MOSS-Music is
given a longest answer (1,024 tokens for Instruct, 2,048 for Thinking), without which it would stop after 20. It also gets time
markers, the number of seconds after every 2 seconds of audio: it was trained with them, but its makers' code leaves them off
unless asked (`docs/decisions.md`, 2026-12-28). And we turn random sampling on for Qwen3-Omni Thinking, because Qwen's settings file has the values for it but not the switch
(`docs/decisions.md`, 2026-12-25). The others do not: Gemini and GPT are asked for a summary of their reasoning, and for GPT, OpenAI is asked not to keep
the answers for later use and not to cache the requests, which would cost extra. There is no seed option, because seeds did not make
answers repeatable; use `trials` to measure how much they vary.

### What happens to the songs in a GPT run

- With `--send`, each song is uploaded to OpenAI once, under part of its checksum instead of its name.
  OpenAI deletes the songs after two days. Check first that you may share them with OpenAI.
- All requests go in one batch job, which takes 24 hours at most. Requests that OpenAI did not get to in
  time are `missing`, and `retry-run` can send them again.
- **Long songs:** OpenAI accepts 64 MB of audio per request after decoding. Uncompressed CD quality reaches
  that after about 6 minutes. The code does not check this; such a request would come back as `error`.
- **If OpenAI rejects the whole request file,** it says so only after the job was made. `collect-results`
  then shows the reason. No song was processed, so fix the problem and send it again: `run-experiment`, or `retry-run` if it was a retry.

### If a run on Qwen's paid API stops

The answers so far are kept, and the command to continue is printed:

```bash
python cli.py resume-run --experiment <name> --run <run name> --send
```

It asks the requests that were not asked yet, with the settings the run started with. Only the
request in progress when it stopped can be charged twice.

A request that fails, for whatever reason, is noted in `rejected_requests.jsonl` and shown on
screen, and the run goes on. Five failed requests in a row stop the run, because the problem is
then probably the account or the connection: solve it before you resume. `resume-run` does not
send the failed requests again; [`retry-run`](#5-send-failed-requests-once-more) does.

The paid API only repeats back the model name we asked for, so it does not prove which version
answered. Use names with a date where they exist; `qwen3.8-omni-flash` has none.

### Models on your own GPU

These need a GPU, and a pinned Python environment for each family on that computer:

| | Flamingo (Music Flamingo, Audio Flamingo Next) | Qwen3-Omni (Instruct, Thinking) | MOSS-Music (Instruct, Thinking) |
|---|---|---|---|
| Environment | `requirements-music-flamingo.txt` | `requirements-qwen-omni.txt` | `requirements-moss-music.txt`, and the makers' code (below) |
| GPU memory | 17.3 GB at most, for three clips of 22 to 68 seconds; longer songs have not been tried | 65.2 GB (Instruct) and 64.8 GB (Thinking) at most, for the same three clips | 19.7 GB at most, for the same three clips |
| Licence | NVIDIA OneWay Noncommercial: non-commercial research only | Apache 2.0 | weights Apache 2.0; the code on GitHub has no licence file |

Qwen3-Omni Instruct answers directly. Thinking writes its reasoning first, which goes into the column `reasoning`.
On Cambridge HPC, they took 8 and 17 minutes to load, and then about 20 and 90 seconds per clip. Set `time` in the
machine config to match: a job that takes longer is stopped.

**MOSS-Music needs its makers' own code,** which is not in this repository. On the computer with the GPU, outside this folder:

```bash
git clone https://github.com/OpenMOSS/MOSS-Music.git
git -C MOSS-Music checkout fb6f00169c3b6d469c8c22720df949e047aad1e5
```

Then, in the machine config's `setup` lines, set `MOSS_MUSIC_CODE` to that folder and let it find FFmpeg (both lines
are in `config/cambridge-hpc.example.yaml`). The job stops if the code is at another commit or has changed files.
On Cambridge HPC, Instruct and Thinking took 4 and 1 minutes to load, and about 13 seconds per clip.

To make the environment on Cambridge HPC for Flamingo or Qwen3-Omni, load the module `miniconda/3` only for `conda create`, and
unload it before you install the packages: its older libraries stop `git` from working, and `transformers` is installed with
`git`. For MOSS-Music, that module is too old: follow the steps at the top of `requirements-moss-music.txt`.

Copy `config/cambridge-hpc.example.yaml`, fill it in (copies are gitignored), and give it
with `--machine-config`. It says how to start a job on that computer: `launcher: slurm`
submits a Slurm job, `launcher: local` runs straight away. Run `collect-results` on the
cluster, where `sacct` can see the job.

The chat template of each Flamingo model adds a system prompt of its own (quoted in `config/models.yaml`). Qwen3-Omni's adds none. MOSS-Music's makers' code adds "You are a helpful assistant."

## 3. Collect the answers

```bash
python cli.py collect-results
```

Run it again later if a job is not finished yet. It needs no experiment name: it looks at every
job that was sent and not collected. OpenAI deletes GPT's answers after 30 days, so collect them before that.

## 4. Read the results

`outputs/experiments/<experiment>/results.csv` has one row per request per run, also for a
request whose answer was lost. Look at `result` first:

| `result` | Meaning |
|---|---|
| `ok` | Every field in the prompt spec was answered, with the right type |
| `incomplete` | A field is missing or has the wrong type |
| `empty` | No text, `[]` or `{}` |
| `refused` | The vendor blocked it because of its content, or the model declined to answer |
| `cut_off` | The model reached its length limit |
| `error`, `missing` | The vendor reported an error, or nothing came back |
| `unexpected` | Anything else, e.g. text around the JSON: look at `raw_answer` |

- **Two runs of the same model** are both in the table. Choose by `run_id` before analysing.
- **Never edit `results.csv`:** it is made again each time answers arrive. Work in a copy.
- **Before sharing it,** remove the `reasoning` column, which can quote lyrics.

To make the table again from the saved raw answers, which are only read:

```bash
python cli.py rebuild-results --experiment <name>
```

## 5. Send failed requests once more

```bash
python cli.py retry-run --experiment <name> --run <run name>
```

This shows which requests of a finished run are not `ok`, and sends nothing. Add `--send` to send
them once more, with the same audio, prompt and settings. For Gemini, GPT and Slurm, then run
`collect-results` again.

- **Once at most,** and never because of a rating's value.
- **An `ok` answer is never replaced.** The table says which attempt a row shows (`attempt`) and
  how the first one failed (`first_failure`). Count failure rates from `first_failure`.
- **The run must have ended.** If a run on Qwen's paid API stopped, use `resume-run` first.
- **What OpenAI's own checks blocked is never sent again,** because OpenAI does not allow it.
- **If a Gemini or GPT retry loses the connection or is killed while it is being sent,** the vendor may still have
  it. The next `retry-run` then says which job to look for. If it is not there, add
  `--not-received <run>`. If it is, no command collects its answers yet.
- **A retry on your own GPU that stopped part-way** keeps its answers. Use `retry-run` on the first
  run again for the others.
- **The Flamingo models, Qwen3-Omni Instruct and MOSS-Music** do not answer at random by default, so they will probably answer the same.

## What is saved

```
outputs/experiments/<experiment>/
├── inputs/                  the prompt spec and song list, copied unchanged
├── requests.jsonl           the requests, the same for every model
├── experiment.json          how it was built: date, code version, checksums, counts
├── results.csv              the answers of every run, made from the files below
└── runs/<model>__<time>/    one folder per run; a retry has its own, marked with retry_of
    ├── run_info.json        model, settings, audio folder, checks, job, dates, count of each label
    ├── native_requests.jsonl  exactly what was sent (Qwen's paid API, GPT: with the audio named, not included)
    ├── upload_ids.json      GPT only: the ID that OpenAI gave each song
    ├── raw_output.jsonl     the answers as returned
    ├── rejected_requests.jsonl  Qwen's paid API only, if any failed: the requests that got an error instead
    └── machine_info.json    models on your own GPU only: GPU, software and the settings used
outputs/registry/experiments_registry.csv    every job sent
```

`REPRODUCIBILITY.md` maps this to what reproducibility checklists ask for.

## Code

| File | What it does |
|---|---|
| `cli.py` | The commands |
| `experiment.py`, `neutral_requests.py`, `prompts.py` | Build an experiment |
| `config/models.yaml`, `model_config.py` | The models and their documented defaults; reads and checks them |
| `formatters.py` | Turn a request into each model's own format |
| `run_experiment.py` | Check, send, resume, retry and record a run |
| `vertex_batch.py`, `openai_batch.py`, `qwen_api.py`, `local_backend.py`, `gpu_runner.py`, `flamingo.py`, `qwen_omni.py`, `moss_music.py` | Talk to each model |
| `collect.py`, `registry.py` | Fetch answers, list the jobs |
| `answers.py`, `results_table.py` | Read and label each answer; make `results.csv` |
| `experiment_files.py`, `schemas.py` | The files of an experiment, and their columns |
| `parser.py` | Results tables of experiments made before 2026-12-18 |

Tests need no network, GPU or key: `python -m unittest discover -s tests`. Snapshots in
`tests/golden/` show exactly what each model is sent. After an intended change, rewrite them
with `UPDATE_GOLDEN=1` and review the difference.

## Experiments made before 2026-12-18

They were made with `submit-experiment` and `submit-text-experiment`, which are gone. The
last version that has them is the git tag `old-submit-commands`. Their results can still be
collected, and rebuilt from the saved raw answers (which are only read):

```bash
python cli.py rebuild-results --experiment <name>
```

With `--all` instead of `--experiment`, every table is made again, old and new. Old tables from before
2026-11-25 then get other column names (`answer_wonder` instead of `wonder`), so copy them first if you
still use them.

Their folders hold `input_manifest.json`, `experiment_spec.json`, `prompt_instances.json`,
`requests.jsonl`, `request_metadata.csv` and `results/`, with the table in
`results/parsed_long.csv`.

### Columns of the older results tables

Every row has the same provenance columns for every backend:

| Column | Gemini (`vertex`) | Music Flamingo |
|---|---|---|
| `backend` | `vertex` | `music-flamingo` |
| `model_served` | `modelVersion` from that response line | pinned `id@revision` |
| `settings_source` | `as sent; Vertex does not report the settings used` | `effective; see results/run_info.json` |
| `code_commit` | commit at submit time | commit the runner ran |
| `hardware` | `google_hosted` | GPU name (`cpu` without one) |

Unknown values are named, never blank: `not_recorded` (e.g. runs from
before code commits were recorded), `vertex_default` for a temperature that
was never sent to Gemini, `not_set` for a seed that was never sent, and
`vertex_default` / `model_default` for a top_p that was never sent.
`code_commit` ends in `+uncommitted` if the code had uncommitted changes.

`schema_keys` says whether the answer used the prompt's `response_schema`
field names. In these older runs Gemini was forced to use them; Music Flamingo
was only asked to, and may write e.g. `"joyful activation"` for `joyful_activation`. Keys are
never respelled (only prefixed with `answer_`): prevent such answers in the
prompt (one spelling per field name), and check every row that is not
`exact` before analysis. `schema_keys` compares the model's own key names,
without the prefix.

| `schema_keys` | Meaning |
|---|---|
| `exact` | every key is a schema name |
| `missing: …` | schema fields not answered (also when the answer could not be parsed) |
| `extra: …` | keys not in the schema, kept as returned |
| `not_checked` | no saved schema, or the answer is not a JSON object |

What each column of `results/parsed_long.csv` holds and where it comes from.
One row per request: one song × one prompt instance × one trial.

**What we sent to the model.** The model hears the audio and reads the
prompt text; it never sees file names, paths or ids.

| Column | Meaning |
|---|---|
| `file_uri` | Where the audio was read from: a `gs://` address (Gemini), or the full local path on the machine that ran the job (Qwen, Music Flamingo). |
| `model` | The model requested. |
| prompt variables, e.g. `item` | The value put into the prompt template for this request (templated prompts only). |
| `temperature`, `top_p`, `seed` | Decoding settings, or a marker saying none was sent (see above). |

The prompt text itself is not a column: `prompt_instance_id` and
`prompt_text_hash` identify it in `prompt_instances.json`.

**Identifiers (ours; never sent to the model).**

| Column | Meaning |
|---|---|
| `experiment_id` | One submitted run. |
| `dataset_id` | The audio folder or bucket the songs came from. |
| `file_id` | The song's id within the dataset: the file name without extension (local datasets) or the name in the bucket (Gemini). It can differ between backends for the same song. |
| `audio_sha256` | SHA-256 checksum of the audio file's bytes, from `input_manifest.json`. The same audio has the same checksum on every backend and machine, so use it to join results across backends. `not_recorded` where the manifest has none (Cloud Storage datasets so far). |
| `prompt_id`, `prompt_instance_id` | The prompt spec, and the expanded prompt (one per combination of variable values). |
| `trial_index` | Repeat number of the same request (0, 1, …). |
| `job_id` | Backend job that ran the request. |
| `submitted_at`, `created_at` | When the run was submitted; when this table was built. |
| `prompt_text_hash` | SHA-256 of the rendered prompt text. |

**Run provenance (facts we record about the run):** `backend`,
`model_served`, `settings_source`, `code_commit`, `hardware` (table above).

**From the model.**

| Column | Meaning |
|---|---|
| `raw_response_json` | The model's answer exactly as returned (the parsed JSON, or the whole response if it could not be read as JSON). |
| `answer_<key>` | One column per key in the answer, e.g. `answer_wonder`. The prefix marks every column the model wrote, so an answer can never overwrite one of ours: a model's `"file_id"` goes to `answer_file_id`. Values are as returned; key names are never respelled. |
| `answer_candidates` | Present when the answer was not valid JSON: the unparsed response. |
| `answer_value` | The answer, when it was valid JSON but not an object (e.g. a bare list). |
| `schema_keys` | Our check of the answer's key names against the prompt's `response_schema` (table above). |

Tables built before 2026-11-25 have no `answer_` prefix and no
`audio_sha256`, and an answer key could overwrite a column of the same name:
in Gemini runs whose prompt asked for `"file_id"`, the `file_id` column holds
the model's guess. `rebuild-results` (above) rebuilds them from the saved raw
output.
