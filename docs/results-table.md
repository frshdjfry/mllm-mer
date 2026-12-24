# The results table (`results.csv`)

The table is made each time answers arrive: at the end of a Qwen run, and by `collect-results`.
`python cli.py rebuild-results --experiment <experiment>` makes it again.

Why the rules are as they are: `docs/decisions.md`, 2026-12-20.

`outputs/experiments/<experiment>/results.csv` holds the answers of every model the experiment
was sent to. It is made from the saved raw answers, which are only read. It can be made again at
any time, so never edit it by hand.

**One row per request per run.** The rows come from the list of requests, not from the answers,
so a request whose answer was lost still has a row. If a model was run twice, both runs are in
the table: choose by `run_id` before analysing.

A run that is still going, or stopped before it ended, is left out and named on screen. If a vendor
sends two answers to one request, the row shows the first that is `ok`, and `note` says so.

## `result`: what became of the request

Each row has one label: the first in this list that fits.

| `result` | Meaning |
|---|---|
| `missing` | Nothing came back for this request, e.g. because the job expired. |
| `refused` | The vendor blocked it because of its content, or GPT declined to answer. Also a Qwen "Error code: 400" that gives no reason, if other requests in the same run were answered; `note` then says that no reason was given. |
| `error` | The vendor reported any other error, or the answer broke off on the way. Also GPT's `invalid_prompt`, which can be a block or a mistake in the request: read `note`. |
| `ok` | The answer has every field listed in the prompt file, each of the type given there. |
| `cut_off` | The model reached its length limit, and the answer is not `ok`. |
| `empty` | No text (reasoning alone is not an answer), `[]` or `{}`. |
| `incomplete` | JSON was read, but a field is missing or has the wrong type. `note` says which. |
| `unexpected` | Anything else, e.g. text around the JSON, or a list of several answers. |

**`unexpected` is a flag for a person.** The answer is kept in `raw_answer` and named on screen,
and no code tries to rescue it. If one kind becomes common, we decide on one rule for every
model and add it here.

**Types.** `number` is any number, `integer` a whole number, `string` text, `boolean` true or
false. `build-requests` refuses any other type. A number written as text (`"71"`) is the wrong type: it is
kept as it is and the row is `incomplete`. Whether a number is inside the scale (e.g. 0 to 100)
is not checked here; that belongs in lalm-mer-bench.

## `note`: the details

Every row that is not `ok` has a note. An `ok` row has one only if two answers came back.

| `result` | What `note` says |
|---|---|
| `missing` | How the job ended, e.g. expired. |
| `refused` | The vendor's reason, or that none was given. |
| `error` | The vendor's error message. |
| `cut_off` | That the length limit was reached. |
| `empty` | What came back: no text, `[]` or `{}`. |
| `incomplete` | Which fields are missing or have the wrong type. |
| `unexpected` | What did not fit, e.g. text around the JSON. |

## The same labels in `run_info.json`

| Field | What it holds |
|---|---|
| `results` | How many requests got each label. |
| `requests_not_ok` | The request IDs of every label except `ok`. |
| `requests_answered_twice` | The requests that got two answers. |
| `answers_to_no_request` | IDs of answers that belong to no request of ours. This should be empty. |
| `tokens` | The input, output and reasoning tokens of the whole run, and how many answers had a count. Use these for what a run took, not the sum of a column in `results.csv`: that shows one attempt per request. A retry has its own total. |

## `repairs`: what was put right before reading

The same four repairs for every model. They change the wrapping, the way of writing or a field's name, never a value.

| `repairs` | Meaning |
|---|---|
| `none` | Read as it was, or there was nothing to read. |
| `code_block` | The whole answer was inside a code block: a line with three backticks before and after it. Those lines were taken off. |
| `python_dict` | The answer was written as a Python dictionary instead of JSON, e.g. `{'joy': 7}` with single quotes, or with a comma after the last value. It was read as one. |
| `list` | The answer was a list holding exactly one object. The object was taken out. |
| `field_name` | A field had the right name but for spaces, hyphens, underscores or capitals, e.g. `joyful activation` for `joyful_activation`. It was given the right name. |
| `code_block+list`, ... | More than one of these. |

## Columns

**What was asked** (from `requests.jsonl`, found by the request ID; never from the model)

| Column | Meaning |
|---|---|
| `experiment_id`, `run_id`, `request_id` | Which request, in which run. Settings, code version and hardware of the run are in its `run_info.json`. |
| `dataset_id`, `file_id`, `audio_path`, `audio_sha256` | Which song. The checksum is the same for the same audio everywhere. |
| `prompt_id`, `prompt_instance_id`, `prompt_text_sha256` | Which prompt. |
| `trial` | 1, 2, ... when a prompt is asked more than once. |
| prompt variables, e.g. `item` | Templated prompts only: the value filled in. |

**Who answered**

| Column | Meaning |
|---|---|
| `model` | The model's name in `config/models.yaml`. |
| `model_served` | The model name the vendor reported. Qwen only repeats the name we asked for. |
| `thinking` | The documented default thinking setting. We never send one. |
| `submitted_at` | When the run was sent (UTC). |

**What came back**

| Column | Meaning |
|---|---|
| `result`, `repairs` | See above. |
| `note` | See above. |
| `attempt`, `first_failure`, `retry_run_id` | See "Retries". |
| `finish_reason` | Why the model stopped, in the vendor's own word. |
| `input_tokens`, `output_tokens`, `reasoning_tokens` | As counted by the vendor. `output_tokens` is without the reasoning, for every model. Empty if not reported. GPT counts audio double in `input_tokens`, because that is how it is charged. |
| one column per field in the prompt file, e.g. `wonder` | The value as the model gave it. Empty if the answer does not have it. |
| `extra_fields` | Fields the prompt file does not list, as JSON. A field with the name of one of our own columns also goes here. |
| `raw_answer` | The model's answer exactly as it wrote it, without the reasoning. |
| `reasoning` | Qwen: its reasoning. Gemini and GPT: a summary of it; GPT gives none if it did not reason. Can quote lyrics: **remove this column before sharing the table.** |

**Field names.** The repair `field_name` is only made if the right name is missing and exactly one field fits
it. Any other name, such as `joy` for `joyful_activation`, goes to `extra_fields`, and the row is `incomplete`.

## Retries

A request that is not `ok` may be sent once more, unchanged, after the whole run has ended
(`retry-run`). Never because of a rating's value. The retry is a run folder of its own, marked
with the run it belongs to. It has no rows of its own: once it has ended, it fills in the rows of
the first run. A first answer that is `ok` is never replaced.

A Music Flamingo retry that stopped part-way cannot be continued. The answers it gave are used, and
`retry-run` sends only the others again. So one run can have two retries, but never two for one request.

GPT requests that OpenAI's own checks blocked are never sent again, because OpenAI does not allow it.
They stay `refused`, or `error` if the code was `invalid_prompt`. The other trials of the same song and
prompt are not sent again either.

| Column | Meaning |
|---|---|
| `attempt` | Which attempt the row shows: 1, or 2 if the first was not `ok` and the second was. |
| `first_failure` | The first attempt's `result` if it was not `ok`; otherwise empty. |
| `retry_run_id` | The retry that sent this request again; otherwise empty. |

If the second attempt fails too, every column about the answer (`result`, `finish_reason`, the
tokens, `raw_answer`, `reasoning`, ...) still describes the first. `note` adds how the second
failed. The second's own answer, if any, is in the `raw_output.jsonl` of the retry's folder. For
example, a request that was refused, and then came back empty:

| `result` | `note` | `attempt` | `first_failure` | `retry_run_id` | `wonder` | `raw_answer` |
|---|---|---|---|---|---|---|
| refused | Output data may contain inappropriate content. Retry: empty | 1 | refused | the retry's run | | |

**Failure rates** are counted from `first_failure`, so a retry cannot hide a failure. Report
`error` and `missing` apart from the others: those are mostly about the connection, the account
or the job, not about how the model answered.

## Tables made before 2026-12-18

These have other columns, described in the README, and stay as they are, unless you make them again
with `rebuild-results --experiment <experiment>` or `--all`.
