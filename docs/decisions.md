# Decisions log

Dated record of analysis decisions and the reasons for them. Record each decision
before looking at the results it affects. Mark any later change as a deviation
and give the reason.

## 2027-01-02 — A list that holds one answer is opened

**Status:** decided by the user. **Deviation:** it reverses the removal of `list` in "An answer is only repaired in ways that
models we run now need" (2026-12-24).

**Decision.** A fourth repair, `list`, the same for every model and counted in `repairs`: a JSON list that holds exactly one
object is opened, and the object is then checked like any other answer. So it is `ok` only if every field is there with the
right type. An empty list is still `empty`. A list of two or more, or of one thing that is not an object, is still
`unexpected`, because we cannot tell what is meant. No value is changed, and `raw_answer` keeps what the model wrote.

**Why.**
- All 27 such answers so far came from Qwen 3.8 Omni Flash in November 2026, with its JSON mode on. The repair was removed
  because we no longer use that mode. But we still run that model, and it may answer like this again.
- Each of the 27 lists holds exactly one complete answer, so there is only one way to read it.
- It is better to set the rule before the full runs of this model than after seeing its answers. The rule looks only at the
  format, so it cannot favour one rating over another.

**Consequence for retries.** If such an answer is complete, it is now `ok`, so it is not sent again.

**Effect on earlier results.** We read the 13,147 different answers saved on the user's Mac with the old and the new code. 27
changed, all from `unexpected` to `ok`: the 27 above. Each now has exactly the fields and values that the model wrote. Two
answers of a Qwen retry could not be compared, because their prompt file is not beside them, but neither is a list. Nor is
any of the 552 answers that are only on Cambridge HPC. Tables that exist already were not made again.

## 2027-01-02 — Underscores and spaces in a field name are the same

**Status:** decided by the user. **Deviation:** decided after three answers of Gemini 3.5 Flash-Lite had failed, and after their
ratings had been seen. It adds to "An answer is only repaired in ways that models we run now need" (2026-12-24).

**Decision.** A third repair, `field_name`, the same for every model and counted in `repairs`: a field called `in_love` is read
as `in love` if that is the name in the prompt file, or the reverse. Nothing else counts as the same: no capitals, hyphens or
similar words. Nothing is changed if the answer also has the right name, or if more than one name fits. `raw_answer` keeps
what the model wrote.

**Why.**
- In the first EMMA run with 45 terms, 3 of Flash-Lite's 266 answers had every rating, but underscores in the five terms of more than one
  word. They were labelled `incomplete`. Asked once more, one of the three did it again.
- The words are the same, so there is only one field each can mean. The rule looks only at names, so it cannot favour one
  rating over another.

**Consequence for retries.** A first answer that is now `ok` counts, and the retry's answer is no longer used.

**Effect on earlier results.** We read the 13,147 different answers saved on the user's Mac with the old and the new code. 32 changed, all from
`incomplete` to `ok`, none in a value: the three above, one of their retries, and 28 of the original Music Flamingo checkpoint
(November 2026, `joyful activation`). On Cambridge HPC (1,005 answers, checked after the code was committed), only answers of
that checkpoint changed: the same 28 and 2 more. None of the six open models we run now is affected.

## 2026-12-28 — MOSS-Music on 30 clips, in both orders of the emotions

**Status:** run on a GPU. No setting and no parser rule was changed.

The same 30 EMMA clips as the four other open models had, with the same two prompts: one, and the same one with the nine
emotions in the opposite order. One answer per clip and prompt, one A100 (80 GB) each, at most 19.6 GB of GPU memory
reserved, code at `983de22`. The comparison with
listeners is not part of this repository.

| Model, order of the emotions | Answers | GPU hours | Tokens: input, output (of which reasoning) |
|---|---|---|---|
| Instruct, first | 30 `ok`, no repair | 0.118 | 24,772, 2,162 (0) |
| Thinking, first | 29 `ok`, 1 `cut_off` | 0.242 | 24,772, 16,030 (13,926) |
| Instruct, reversed | 30 `ok`, no repair | 0.087 | 24,772, 2,099 (0) |
| Thinking, reversed | 30 `ok`, no repair | 0.167 | 24,772, 15,034 (12,833) |

**The answer that was cut off** (Thinking, first order): the reasoning repeated the same sentences until it reached the
longest answer, so there are no ratings. It was shown to the user and has not been retried. The rule fixed before any
run, to consider the makers' sampling values, was about the three test clips. Whether to turn sampling on because of
this answer is **not decided**, and it stays off meanwhile.

**Format:** all other answers were plain JSON that needed no repair.

## 2026-12-28 — MOSS-Music: the first run

**Status:** run on a GPU. Nothing in the settings or the parser was changed after it.

The same three clips and prompt as the four other open models, on one A100 (80 GB) each.

| | Instruct | Thinking |
|---|---|---|
| Answers | 3 `ok`, no repair | 3 `ok`, no repair |
| GPU memory reserved, at most | 19.7 GB | 19.7 GB |
| Loading the model | 4.0 minutes | 0.9 minutes |
| Three answers | 38 seconds | 41 seconds |
| GPU hours | 0.086 | 0.028 |
| Tokens: input, answer, reasoning | 2,569, 222, 0 | 2,569, 214, 872 |

No answer was cut off, repeated itself or was not JSON, so by the rule fixed before the run, sampling stays off.

**Seen in Thinking's answers, and noted for write-ups.** Three songs say nothing about how good a model is.
- For one of the three clips it did not reason at all, and gave 0 for all nine emotions. The answer counts as `ok`,
  because every field is there.
- In one answer, the reasoning settled on 90 for one emotion and the answer says 100. So the reasoning is not a
  reliable account of the numbers.
- In the same answer, the reasoning named a title and an artist. We have not checked them. As for Qwen3-Omni, a rating
  can then rest on what the model knows, not only on what it hears.

## 2026-12-28 — MOSS-Music: what running it on Cambridge HPC needed

**Status:** checked on the login node with our code, the real library, processor and three clips, and a tiny model with
random weights (the script is not in the repository). It adds to the entry below. The first run on a GPU is the entry above.

**The environment.** The makers' own words:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/README.md?plain=1#L302
> We recommend Python 3.12 with a clean Conda environment.

https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/README.md?plain=1#L311-L315
```
conda create -n moss-music python=3.12 -y
conda install -c conda-forge "ffmpeg=7" -y
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[torch-runtime]"
```
(lines 311, 314 and 315 of the file)

We use Python 3.12 and FFmpeg 7 (7.1.1). Every installed version is in `requirements-moss-music.txt`.

**One departure: `torchcodec`, which reads the songs, is the CPU version** (user, 2026-12-28). The makers' command gives the
GPU version. It did not load on HPC: it needs a newer NVIDIA image library than the one we found there. The library's
documentation, https://github.com/pytorch/torchcodec/blob/v0.9.1/README.md :
> Note that without passing in the `--index-url` parameter, `pip` installs
> the CPU-only version of TorchCodec.

We found no statement in it, or in the makers' README, that the two versions read audio differently. We could not compare
them. Instead, for the three test clips, the samples read with the CPU version were identical to those of FFmpeg itself.
The model still runs on the GPU.

**Checked.** A clip of 68 seconds takes 850 audio tokens, and 64 more input tokens with time markers. `transformers`
4.57.1 has no function that tells what it fills in, so the record of settings reads them from an empty settings object:
no sampling, temperature 1.0, top-p 1.0, top-k 50, one beam, no repetition penalty, and 20 tokens unless we say more.

**Three more words are refused in a prompt.** The makers' code marks the audio with the numbers that its tokenizer calls
`<|system|>`, `<|vision_pad|>` and `<|user|>`, so a text holding them would be read as audio.

## 2026-12-28 — MOSS-Music: what its makers say about settings, word for word, and what we use

**Status:** decided before any run. In the code since 2026-12-28. The user decided on the two models and on no random sampling
(2026-12-28). The rest of the table is part of the plan that the user agreed to.

**Models.** `OpenMOSS-Team/MOSS-Music-8B-Instruct` at `bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a`, and
`OpenMOSS-Team/MOSS-Music-8B-Thinking` at `bd5c62b632c9b0f2ef36717ead22f8041c36a8c6`. Apache 2.0, 18.1 GB each. Their cards, code and settings
files are the same, so every quote from the card below holds for both. (Corrected on 2026-12-28: not every file is. Thinking
also has a `tokenizer.json`, which is not used, and its `vocab.json` is written differently, with the same content.)

| | We use | Where it comes from |
|---|---|---|
| Random sampling | off | the makers' usage guide; their two demos turn it on |
| Longest answer, reasoning included | Instruct 1,024 tokens, Thinking 2,048 | the makers' examples |
| Time markers | on | every script by the makers |
| System prompt | "You are a helpful assistant." | added by the makers' code |
| Program | `transformers` | the makers recommend SGLang |

Quotes were copied on 2026-12-28. Links to files are fixed to one version. Discussions on GitHub can change.

### The settings file says almost nothing

The whole file, the same for both models:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/generation_config.json#L1-L6
```json
{
  "_from_model_config": true,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "transformers_version": "4.57.1"
}
```

It names the tokens that start and end a text. What happens with everything else depends on the program that runs the model:
- **`transformers` 4.57.1** does not sample, and stops after 20 tokens:
  https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/configuration_utils.py#L335-L344
- **SGLang** does sample, at temperature 1.0:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/sglang/python/sglang/srt/entrypoints/openai/protocol.py#L648-L654
```python
_DEFAULT_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
}
```

So "no sampling" is not "the vendor's default". In the paper, say whose setting it is.

### Random sampling: the makers do both

**Off, in the usage guide for SGLang.** Temperature 0 means always the most likely next token. All its examples that set a
temperature use 0, whatever the task. For describing music:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/moss_music_usage_guide.md?plain=1#L113-L118
```
"text": "Please give a detailed musical description of this clip.",
"audio_data": "/path/to/music.wav",
"sampling_params": {
  "max_new_tokens": 1024,
  "temperature": 0.0
}
```

For writing down lyrics:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/moss_music_usage_guide.md?plain=1#L128-L133
```
"text": "Transcribe the lyrics of this song.",
"audio_data": "/path/to/song.wav",
"sampling_params": {
  "max_new_tokens": 1024,
  "temperature": 0.0
}
```

**On, in `infer.py`**, a small demo for `transformers`:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/infer.py#L10-L12
```python
TEMPERATURE = 1.0
TOP_P = 0.8
TOP_K = 50
```

https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/infer.py#L45-L50
```python
max_new_tokens=1024,
do_sample=True,
num_beams=1,
temperature=TEMPERATURE,
top_p=TOP_P,
top_k=TOP_K,
```

Its task is writing down lyrics. The prompt means "Write down the lyrics of this song":
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/infer.py#L32
```python
prompt = "转录出这首歌的歌词"
```

The makers' GitHub page calls it a quick check:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/README.md?plain=1#L363
```
For a quick local sanity check without SGLang, simply run:
```

**On, in `app.py`**, a demo page for any question. It uses SGLang unless told otherwise:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/app.py#L19-L24
```python
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_TOP_K = 50
VIDEO_EXTENSIONS = {".mp4"}
DEFAULT_BACKEND = "sglang"
```

Its ready-made question is close to our task. It means "Describe this music in terms of style and tempo, key and harmony,
instruments, structure and overall emotion":
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/app.py#L18
```python
DEFAULT_QUESTION = "请从风格与速度、调性与和声、乐器编配、结构安排以及整体情绪几个方面描述这段音乐。"
```

**So neither the task nor the program explains the difference** (user's question, 2026-12-28: is sampling only meant for writing
down lyrics?). Lyrics are asked for with sampling in `infer.py` and without it in the guide. SGLang is used with sampling in
`app.py` and without it in the guide.

**The only reason they give** is about `infer.py`, in the message of the change that added it (2026-05-09):
https://github.com/OpenMOSS/MOSS-Music/commit/64cbc02e6d05be2f704ce111bb880e3220f87ad3
```
- infer.py: switch default sampling to temperature=1.0, top_p=0.8 (the
  low-temperature defaults caused poor generations).
```
It does not say what was poor, or how low the temperature was. The same change also repaired how `transformers` reads the
audio (below), so the cause may have been that. Lyrics are also a much longer answer than our JSON.

**For the sister model MOSS-Audio**, a collaborator of the project advised sampling to a user with odd speech transcripts
(2026-07-10): https://github.com/OpenMOSS/MOSS-Audio/issues/27#issuecomment-4932202392
> Try `temperature=1.0`, `top_k=50`, and simplify the prompt to just `Transcribe the audio.`

**Which one they used for their own published scores:** we found no statement, in the card, the usage guide, the GitHub
discussions that we read, or a keyword search of the MOSS-Audio paper (arXiv 2606.01802).

**Decided (user, 2026-12-28): off,** as in the usage guide, which is the makers' documentation and does so for every task. Our other
open models whose settings file asks for no sampling run in the same way (2026-11-24). In the paper: "We used no random
sampling, following the makers' usage guide; their demos do sample."
**Fixed before any run:** if an answer to the three test songs is cut off, repeats itself or is not JSON, we show it to the user and
consider the values of `infer.py`. Agreement with listeners plays no part in this choice.

### Longest answer

We have to set one, because `transformers` would stop after 20 tokens. The makers use 1,024 for describing music (first quote of the
usage guide above, and `infer.py`). Where a model reasons first, they use 2,048:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/moss_music_usage_guide.md?plain=1#L245-L254
```
    "content": "Please analyze the harmonic structure and emotional progression of this piece."
  }
],
"max_tokens": 2048,
"temperature": 0.0,
"separate_reasoning": true,
"custom_logit_processor": "<processor_str>",
"custom_params": {
  "thinking_budget": 50
}
```

That request is about a piece of music but has no audio in it, and it also limits the reasoning to 50 tokens, which we do not do.
An answer that reaches the limit is flagged `cut_off`.

### Time markers

The model was trained with the time written between the pieces of audio:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/README.md?code=true#L134-L137
```
Time is a critical dimension in music understanding. To enhance explicit
temporal awareness, we adopt a **time-marker insertion** strategy during
pre-training: explicit time tokens are inserted between audio frame
representations at fixed time intervals to indicate temporal positions.
```

All the makers' own scripts turn this on. `infer.py`:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/infer.py#L24-L28
```python
processor = MossMusicProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    enable_time_marker=True,
)
```

**But the code leaves it off unless asked**, so we have to ask:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/processing_moss_music.py#L142
```python
enable_time_marker = kwargs.pop("enable_time_marker", False)
```

With it on, the model gets the number of seconds after every 2 seconds of audio. Checked on 2026-12-28 with the makers' code:
a song of 68 seconds takes 850 audio tokens, and 64 more for the times.

**Recorded with each run** in `machine_info.json` (`time_markers`), with the FFmpeg version (`ffmpeg`), since the independent
review of 2026-12-28. The six runs before it, on 3 and 30 clips, had time markers and FFmpeg 7.1.1, but their files do not say so.

### System prompt

The makers' code adds one by itself. We leave it in, as for the Flamingo models:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/processing_moss_music.py#L287-L292
```python
"<|im_start|>system\n"
"You are a helpful assistant.<|im_end|>\n"
"<|im_start|>user\n"
"<|audio_bos|><|AUDIO|><|audio_eos|>\n"
f"{text}<|im_end|>\n"
"<|im_start|>assistant\n"
```

### The program: SGLang or `transformers`

The makers recommend SGLang. The model card:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/README.md?code=true#L346-L347
```
> To achieve the best generation quality and fully leverage the model's capabilities, we
> **strongly recommend using SGLang Serving for inference**.
```

Their GitHub page, about `transformers`:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/README.md?plain=1#L374-L376
```
> This Transformers path is mainly for quick verification and debugging.
> For best generation quality and throughput, please prefer
> [SGLang Serving](#sglang-serving).
```

**Why we use `transformers` all the same:** it runs our other open models, so the same code checks the songs and records settings,
tokens and GPU time. A user had met a fault in it (the same words over and over). It has been repaired, as a collaborator of the
project wrote on 2026-05-13:
https://github.com/OpenMOSS/MOSS-Music/issues/1#issuecomment-4438797845
> Previously, using Hugging Face for inference might have caused some issues, leading to repetitive looping in outputs. The
> model works fine with SGLang. However, we’ve just fixed the Hugging Face inference, and it should work properly now.

The repair makes `transformers` read a song in pieces of 4 seconds, as SGLang does. **It is only on GitHub:** the file
`modeling_moss_music.py` beside the weights on Hugging Face is still the old one, so we must not use that.

The versions the makers ask for:
https://github.com/OpenMOSS/MOSS-Music/blob/fb6f00169c3b6d469c8c22720df949e047aad1e5/pyproject.toml#L31-L34
```toml
"torch==2.9.1+cu128",
"torchaudio==2.9.1+cu128",
"torchcodec==0.9.*",
"transformers==4.57.1",
```

**Their code is not copied into this repository.** The weights are Apache 2.0, but the code on GitHub has no licence file (asked in
https://github.com/OpenMOSS/MOSS-Music/issues/8, no answer on 2026-12-28). We download it, at
`fb6f00169c3b6d469c8c22720df949e047aad1e5`.

### Limitations to state in write-ups

- Part of the text that MOSS-Music was trained on was written by models that we also test, or by relatives of them. So when
  they agree, that is not fully independent evidence:
https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct/blob/bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a/README.md?code=true#L170-L172
```
segmentation, lyrics ASR, metadata cleanup, and ALM-driven caption / query
generation with models such as Qwen3-Omni, MusicFlamingo, and other
audio-language models.
```

- We run it with a program that its makers do not recommend for the best quality.
- We found no longest song in the makers' documents. For MOSS-Audio, on which MOSS-Music is built, a collaborator recommends audio of up
  to 10 minutes (2026-06-02): https://github.com/OpenMOSS/MOSS-Audio/issues/21#issuecomment-4599794273
  > 推荐10分钟以内的音频

  ("Audio of up to 10 minutes is recommended.")

## 2026-12-26 — The paid Qwen API is now the backend `qwen-closed`

**Status:** in the code.

**Decision.** The backend `qwen` is renamed `qwen-closed`. Qwen's open models, which run on our own GPU, are
`qwen-open`. Records of earlier runs keep the old name, and the code reads both.

**Why.** The two are run in different ways: one through Alibaba's paid API, the other by us. "Qwen" alone no longer says which.

**Also changed.** `collect-results` treated every backend that it did not know as a job on our own GPU. It now names the
problem and goes on with the other jobs.

## 2026-12-25 — Qwen's open models run with the settings Qwen used in its own tests

**Status:** in the code, and run on three real clips on 2026-12-27. Applies to `Qwen3-Omni-30B-A3B-Instruct` and `Qwen3-Omni-30B-A3B-Thinking`
(backend `qwen-open`).

**Decision.** We choose no values ourselves.

| | Instruct | Thinking |
|---|---|---|
| Random sampling | off (greedy decoding: always the most likely next token) | on |
| Temperature, top-p, top-k | do nothing without sampling | 0.6, 0.95, 20 |
| Repetition penalty | none | 1.0, which means none |
| Longest answer, reasoning included | 1,024 tokens | 32,768 tokens |

**Why: this is what Qwen says it did.** From the model card, section "Setting for Evaluation":

> **Decoding Strategy**: For the Qwen3-Omni series across all evaluation benchmarks, `Instruct` models use greedy
> decoding during generation without sampling. For `Thinking` models, the decoding parameters should be taken from the
> `generation_config.json` file in the checkpoint.

**Sources** (read on 2026-12-25 and 26). Links to the models' files and to code are fixed to one version, so they will not
change. Discussions on GitHub and Hugging Face can:
- The quote, line 2009 of the card, the same for both models:
  - Thinking: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking/blob/2f443cfc4c54b14a815c0e2bb9a9d6cbcd9a748b/README.md?code=true#L2009
  - Instruct: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/README.md?code=true#L2009
- The same for Instruct, confirmed on 2025-10-09 by a collaborator of Qwen's GitHub project, who was asked about it: "Yes, we
  indeed use greedy decoding during instruction model evaluation."
  https://github.com/QwenLM/Qwen3-Omni/issues/63#issuecomment-3384529596
- The values for Thinking: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking/blob/2f443cfc4c54b14a815c0e2bb9a9d6cbcd9a748b/generation_config.json
- To cite the models: Xu et al. (2025), Qwen3-Omni Technical Report, https://arxiv.org/abs/2509.17765. We found nothing about
  these settings in the paper, so cite the card for them.

**How the settings reach the model.** They are not part of the prompt, and the model never sees them.
- `transformers`, the library that runs the model, applies the Flamingo models' settings files by itself. For Qwen3-Omni it
  does not. If we passed nothing, Thinking would run without sampling and stop at 1,024 tokens, against the quote above.
- So the runner reads the values from Qwen's file and passes them on. None of them is typed into our code.
- **One thing is ours:** `do_sample: true` for Thinking. Qwen's file has the three sampling values but not the switch that
  turns sampling on, and without it they are ignored. Qwen says nowhere that we found that sampling was on in its tests: that
  is our reading of the values. A user reported the missing switch to Qwen, without a reply so far:
  https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking/discussions/12
  Qwen's text-only Thinking model has the same three values together with `do_sample: true`, which suggests that the switch
  was forgotten here:
  https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507/blob/144afc2f379b542fdd4e85a1fcd5e1f79112d95d/generation_config.json
- For Instruct we pass nothing. Its file has settings for speech only (`talker_...`). A separate part of the model, the Thinker,
  writes the text, so these do not apply to it (paper, Figure 2). The 1,024 comes from `transformers`:
  https://github.com/huggingface/transformers/blob/aadc005711da266af1f75c33185172af9d9f19bf/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py#L3902
- The longest answer is only where the program stops. It does not ask the model to write that much.

**Where the reasoning goes.** Thinking writes `<think>`, its reasoning, `</think>`, and then the answer. Only what comes after
the last `</think>` is read as the answer, as in the model's own chat template. The rest goes into `reasoning`, and its tokens
into `reasoning_tokens`. If the reasoning never ends, there is no answer: the request is
flagged `cut_off` if it reached the length limit, and `empty` if the model stopped by itself. Without any `<think>` mark, the
text counts as an answer, which is then flagged because it is not JSON.

**The part that speaks is left out.** Instruct can also answer in speech. We do not load that part, which saves about 10 GB
of GPU memory (model card). Thinking was published without it. The text is written
before the speech and does not depend on it.

**The first run (2026-12-27).** The same three clips and prompt as the two Flamingo models, on one A100 (80 GB) each.

| | Instruct | Thinking |
|---|---|---|
| Answers | 3 `ok`, all inside a code block (repair `code_block`) | 3 `ok`, no repair |
| GPU memory reserved, at most | 65.2 GB | 64.8 GB |
| Loading the model | 7.6 minutes | 16.6 minutes |
| Three answers | 1.1 minutes | 4.5 minutes |
| GPU hours | 0.149 | 0.362 |
| Tokens: input, answer, reasoning | 2,479, 269, 0 | 2,479, 257, 1,815 |

The two loaded on different computers of the cluster, so the difference in loading time need not come from the models.
The parser was not changed.

**A warning in Thinking's log is harmless.** `transformers` says that temperature, top-p and top-k "are not valid and may be
ignored". It says so when it reads Qwen's settings file, which lacks the switch for sampling. We pass the switch afterwards.
Checked once, on 2026-12-27, with our code and a tiny model with random weights (the script is not in the repository): the same question four times gave four different
answers with Thinking's settings, and four times the same with Instruct's.

**Limitations to state in write-ups.**
- Thinking may recognise a song, or believe that it does: in one of the three answers, its reasoning named a title and an
  artist. We have not checked whether they were right. A rating can then rest on what the model knows, not only on what it hears.
- The quote is about Qwen's own benchmarks. Its usage examples and demo sample at 0.6, 0.95 and 20 for Instruct too:
  https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/web_demo.py#L190
- Without sampling a model can repeat itself without end. A collaborator of Qwen's project suggested sampling to a user with that
  problem (https://github.com/QwenLM/Qwen3-Omni/issues/4). Such an answer would stop at the limit and be flagged `cut_off`.
- A difference between the ratings of Instruct and Thinking can come from sampling as well as from reasoning.
- Thinking's ratings can differ between runs.

## 2026-12-24 — Audio Flamingo Next is added, and runs like Music Flamingo

**Status:** in the code, and run on three real clips on 2026-12-25.

**Decision.**
- **`nvidia/audio-flamingo-next-hf` is added**, the version that NVIDIA recommends for questions and following
  instructions. Its sister models, for written-out reasoning (`-think-hf`) and long descriptions (`-captioner-hf`),
  are not.
- **It uses the same code and pinned software as Music Flamingo.** NVIDIA first published it under a class of its
  own. In May 2026 it published it again under Music Flamingo's, with exactly the same weights
  (https://github.com/huggingface/transformers/pull/44830).
- **We send no settings** (2026-11-24). NVIDIA's own example and demo set a repetition penalty of 1.2, which makes a
  model less likely to write again what it has already written. The settings file published with the model has none, so
  we send none.
- **The backend `music-flamingo` is now called `flamingo`**, because two models use it. Records of earlier runs keep
  the old name, and the code reads both.

**Why no repetition penalty.** The other models get no settings from us either. Also, nine ratings in JSON have to
repeat quotes, commas and digits, so a penalty could change the ratings themselves.

**The first run (2026-12-25).** The same three clips and prompt as Music Flamingo, on one A100 (80 GB), for 5 min 49 s, or
0.097 GPU hours. Loading took about 4.5 minutes and the three answers 53 seconds. It reserved 17.3 GB of GPU memory at
most. All three answers are `ok`, with the `single_quotes` repair, and none repeated itself. The parser was not changed.

**A warning in the log is harmless.** `transformers` says that the text is longer than "the model's predefined maximum
length (1200)", for both Flamingo models. 1200 is a constant for how they track time in the audio; the language model's
own limit, in its settings file, is 131,072 tokens for Audio Flamingo Next and 32,768 for Music Flamingo.

**Limitations.**
- Without the penalty, the model may repeat itself until it reaches its length limit. Such an answer is normally
  labelled `cut_off`, and is shown to a person.
- NVIDIA's paper (https://arxiv.org/abs/2604.10905) does not test how well the model rates emotions. Neither
  its main text nor its appendix (only in the PDF) says which settings the model answered with in its tests. The results
  in its Table 1 are averages of three runs.

## 2026-12-24 — An answer is only repaired in ways that models we run now need

**Status:** in the code. **Deviation:** decided after seeing the first three answers of Music Flamingo 2601. It
changes the entry "One results table per experiment" of 2026-12-20.

**Decision.** The parser has two repairs, the same for every model and counted in `repairs`:
- **`code_block`**, as before: a code block around the answer is taken off.
- **`single_quotes`**, new: if an answer is not JSON, single quotes are swapped for double ones and it is read once more.

An answer that still cannot be read is flagged (`unexpected` or `incomplete`), and `raw_answer` keeps it. A person
then decides whether to accept that kind of answer, which means a new rule for every model, or to discard it. We do
not add rules for answers that no model has given.

**Why.**
- In the first run of Music Flamingo 2601 (three EMMA clips) all three answers had all nine ratings under the right
  names, but in single quotes. A retry would not help: this model does not sample at random, so it would probably
  write the same again.
- The rule looks only at how an answer is written, so it cannot favour one rating over another.

**What was removed.**
- **`list`** (2026-12-20), which opened a list holding one answer. All 27 such answers came from Qwen 3.8 Omni Flash
  in November 2026, with its JSON mode on. We no longer use that mode.
- **`field_name`**, which read `joyful activation` as `joyful_activation`. It was only on this branch, for a few
  hours. All 28 such answers came from the original Music Flamingo checkpoint in November 2026.

**Effect on earlier results.** We read 11,651 saved answers with the code of `master` and the new code. 30 changed:
the three new ones from `unexpected` to `ok`, and the 27 lists of November from `ok` to `unexpected`. No Gemini or GPT
answer changed. Two small files of Qwen retries were not checked, because their prompt file is not beside them.

**The first run.** One A100 (80 GB) for 4 min 53 s, or 0.081 GPU hours. Loading took about 3.5 minutes and the three
answers 57 seconds. It reserved 17.3 GB of GPU memory at most; the README had said roughly 40.

## 2026-12-24 — What a Music Flamingo run costs, and the settings it used

**Status:** in the code. It adds to "Reporting what a model costs to run" (2026-12-20).

**Decision.**
- **GPU hours** are the time the job held its GPUs times the number of GPUs, so loading the model counts. For
  a Slurm job both come from Slurm's own record. They are in `run_info.json` → `gpu_time`, also for a job that failed.
  If they cannot be found, `gpu_hours` is empty (`null`) and the answers are collected all the same.
- `machine_info.json` also gets the number of GPUs and the most GPU memory that was reserved.
- **`settings_used`** in `machine_info.json` lists the settings that applied. The model's own file only sets the
  answer length (2048). `transformers` fills in the rest: no random sampling, so temperature, top-p and top-k do
  nothing. The model card has an example with temperature 0.7, but that is not the default.

**Limitation.** What `transformers` fills in could change with its version, so it is pinned.

## 2026-12-20 — How GPT-6.3 Astra runs

**Status:** in the code. Tested with three real songs, 2026-12-20: all `ok`. Refusals, cut-off answers, errors and
expired or rejected jobs have only been tested with a pretend OpenAI.

**Decision: how it is sent.**
- **As a batch job, like Gemini**, through OpenAI's Responses API. One run is one job.
- **Each song is uploaded once per run**, and the requests refer to it by the ID OpenAI gives it.
  The uploaded songs are set to expire after two days; a job takes 24 hours at most. A retry uploads
  its songs again. A song is uploaded under part of its checksum instead of its own name, so that the
  name cannot tell the model which song it is.
- **Our record of what was sent names each song by its path**, because the upload ID is new each time.
  The IDs are kept separately.
- **Only the words of the prompt ask for JSON**, as for every model. We send no response schema and do not
  switch on JSON mode, so nothing forces the form of the answer.
- **Files in a format OpenAI does not list, such as FLAC, are refused before anything is sent.** We do
  not convert them, because the models would then not all get the same file.

**Decision: what we set.** Temperature, top-p, reasoning effort and answer length stay at OpenAI's
defaults (2026-11-24). We set three things, and none changes how the model answers:
- a summary of the model's reasoning is asked for, as for Gemini;
- `store: false`, so that answers are not kept on OpenAI's servers for later requests;
- prompt caching is off (`prompt_cache_options.mode: explicit`, with nothing marked to be cached).
  Writing to the cache costs 1.25 times the normal input price. By default OpenAI saves the song and the
  prompt together, so another prompt about the same song cannot use it. With caching on, 2,745 of 3,440
  input tokens of our three test songs were charged at the higher price, and nothing was used again. With it
  off, the same songs had the same number of input tokens and no such charge. Only repeated `trials` could
  save money, and in a batch they may all run before anything is saved.

**Decision: when something goes wrong.** The rules of the next entry hold, with these additions:
- **OpenAI checks the request file only after it has accepted the job.** If the job then gets the status
  `failed`, no song was processed. It counts as not sent, so it does not use up the one retry.
- **Connection lost while the job was being made:** as for Gemini, another retry is refused until the
  user has looked for the job at OpenAI.
- **Requests that fail come back in a separate file**, which is kept with the answers. Those that ran out
  of time are `missing`, blocked ones `refused`, and all others `error`.

**Why.**
- A batch costs half as much as sending the requests one by one.
- The retry rules know only whether a run was sent, not sent, or maybe sent. A run of several jobs could
  be half sent. Audio put inside the requests quickly reaches the 200 MB that a request file may hold
  (98 clips of 22-68 seconds are 136 MB), so a full dataset would have needed several jobs.
- The docs do not say whether a batch accepts songs by upload ID, so we tried it on three clips
  (2026-12-20): 3 of 3 were answered, with the same number of input tokens as when the audio was inside
  the request.

**Limitations.**
- The model decides how much it reasons. In the nine test answers (three clips, sent three times) it used no
  reasoning tokens at all. Gemini 4 reasons more by default (`HIGH`). This is a difference between the
  models as their makers offer them, and should be reported with the results.
- `gpt-6.3-astra` has no dated version, so OpenAI could change it without notice.
- OpenAI may keep requests and answers for up to 30 days to check for abuse, even with `store: false`.
- The answers of a job stay at OpenAI for 30 days, so collect them before that.
- Not tried yet: refusals, answers that are cut off, jobs that expire or fail.

## 2026-12-20 — Reporting what a model costs to run

**Status:** in the code.

**Decision.**
- **Models behind an API:** report input, output and reasoning tokens per song, the average clip length,
  and the price per million tokens with its date. Prices are in `config/models.yaml` and are copied into
  `run_info.json` with each run, which also gets the run's total tokens.
- **Music Flamingo:** report the GPU and the running time. Both are in the run's `machine_info.json`.
  Since 2026-12-24 the GPU hours are in `run_info.json`.
  `model_loaded_at` separates loading the model from answering.

**Why.** Prices change, so a price alone soon says little. With the tokens, readers can work out the cost
at the prices of their day.

**Limitations.**
- Vendors count audio differently, and GPT counts it double. Compare costs between vendors, not tokens.
- `qwen3.5-omni-plus` charges more for audio than for text, so its total input tokens are not enough to
  work out the cost. The split is in `raw_output.jsonl`.
- These are list prices: free quotas, credits and tax are left out. So are requests that failed without a count.
- Our GPU time is not a price: what it costs depends on who owns the GPU.

## 2026-12-20 — One results table per experiment, and one way to handle failed requests

**Status:** in the code. Every label and column: `docs/results-table.md`.

**Decision: the table.**
- **One `results.csv` per experiment**, with the answers of all its model runs, and one row per
  request per run. There is no `normalised.jsonl`: the table holds the same things.
- **Columns come from the prompt file.** Each field in its `response_schema` is a column under
  its own name, without the `answer_` prefix of 2026-11-25. Any other field a model adds goes to
  one column, `extra_fields`. So does a field with the name of one of our own columns.
- **One label per request** (`result`): ok, incomplete, empty, refused, cut_off, error, missing or
  unexpected.
- **Two repairs (changed 2026-12-24), the same for every model, and counted:** a code block around the answer is
  taken off, and a list holding one answer is opened. Any other text around the JSON makes the
  answer `unexpected`. It is kept and shown, not rescued by special code.
- `run_info.json` counts each label and names the requests that are not ok.

**Decision: failed requests (Qwen).** This replaces three special cases with one rule.
1. A request that fails, for whatever reason, is noted, and the run goes on.
2. Five failed requests in a row stop the run. `resume-run` goes on with the requests that were
   not asked yet.
3. Only when there was no reply at all (rate limit, server error, lost connection) does the code
   wait a few seconds and ask again, up to five times in total, before noting a failure.

An answer that breaks off part-way did get a reply, so rule 1 holds: it is noted as `error` and not
asked again at once, as it was until now. This includes a connection that is lost after Qwen accepted
the request, even before the first word of the answer. A problem on our own side, such as an audio file that
changed, still stops the run at once.

**Decision: the retry.** The rule of 2026-12-19 covers every request that is not `ok`. It adds
`incomplete`, `cut_off`, `error` and `missing` to refused, empty and unreadable answers. Still
once, unchanged, after the run, started on purpose, and never because of a rating's value.
`retry-run` takes the settings, the audio folder and the bucket from the first run's own record,
and refuses if the audio or the request text is no longer the same. A retry that could not be sent
at all does not count as the one retry.

**Revision (2026-12-20, after two independent reviews, before any main run).** When a retry goes wrong:
- **Qwen:** if no request of the retry reached Qwen, because there was no connection, it does not
  count. If only some did not, those are used up, and stay `error`.
- **Gemini:** if the connection was lost while the job was being made, or the command was killed while
  sending, Google may have it. Another retry is then refused, until the user has looked at Google's
  list of jobs and adds `--not-received` with the name of that retry. Each such retry has to be named.
  If the upload failed or Google refused the job, the retry does not count.
- **GPT:** as for Gemini. A job that OpenAI made and then rejected, because the request file did not pass
  its check, does not count either: no song was processed.
- **Music Flamingo** cannot continue a run that stopped. The answers the retry did give are used, and
  `retry-run` can send the others again. Otherwise a time limit would end the retry for good. The
  same holds if the window was closed, once the model's program has ended too.
- **Two windows:** whether a request was already retried is checked again just before sending, so the
  same retry started twice is sent once.

Also from that review: `build-requests` refuses a field type other than the four that are checked,
because an answer of `null` would count as `ok`. `rebuild-results` needs `--experiment` or `--all`,
because it also makes the old tables again, with the columns of 2026-11-25.

**Exception (2026-12-20): what OpenAI's own checks blocked is never retried.** Its error guide says not
to send the same input again after a policy or moderation block. This covers the codes `bio_policy` and
`misalignment_policy_violation`, and answers stopped by its content filter. It also covers
`invalid_prompt`, which can be a block or a mistake in the request: the same request would then fail again
anyway. The rule is about the input, so the other trials of the same song and prompt are not retried
either. When GPT itself declines to answer, without a block, the usual one retry holds.

**Why.**
- Rows made from the list of requests cannot leave out a lost answer silently.
- With fixed columns, a misspelt field shows up as an `incomplete` row instead of a new column.
  In 11,471 saved answers of six Gemini and Qwen models, no field was missing or misspelt. Music
  Flamingo has not been tried.
- The prefix kept a model's `file_id` from replacing ours. Fixed columns do that too.
- An empty list counted as an answer until now: 8 of the 11 saved answers without ratings were
  `[]` or `{}`.
- One rule for failed requests is easier to check, and to describe in a paper, than several. It
  also means that one song cannot stop a run for good, as a refusal without a reason could.
- Five in a row points to the account or the connection rather than to the songs: in the Qwen
  runs of November 2026, no two failures came in a row.
- Without the wait in rule 3, a few seconds without a connection would fail five songs at once.

**Limitations.**
- Blocked songs get a second chance with Gemini and Qwen but not with GPT. Compare models on
  `first_failure`, which is not affected.
- Only `retry-run` leaves blocked songs out. A new run of the same songs would send them again, so take
  them off the song list first.
- Music Flamingo does not sample at random by default, so its second answer will probably be the
  same as its first.
- An account or connection problem uses up the first attempt of five requests each time, so solve
  it before resuming. They are labelled `error`, which is reported apart from the model's failures.
- A retry holds only requests that already failed, so five refusals in a row, which stop the run,
  are more likely there. `resume-run` then goes on with the rest.
- If Google does have a job whose sending did not end well, no command can collect it yet. Its answers
  stay in the bucket, in the folder of that run, and its requests stay `missing` in the table.
- If the command is killed in the moment that it submits a Music Flamingo retry to Slurm, that retry
  stays at `sending`, and `retry-run` refuses another.
- If Qwen ever gave a bare "Error code: 400" for an account problem in the middle of a run, those
  requests would be labelled `refused`. `note` says that no reason was given.

## 2026-12-19 — One retry when a request gets no usable answer

**Status:** in the code (`retry-run`). Extended 2026-12-20 to every request that is not `ok`.

**Decision.** A request that was refused, or whose answer is empty or unreadable, may be sent
once more, unchanged: same audio, prompt and settings. This holds for every model. Both
attempts are kept. The second is used only if the first gave no usable answer, and results
say which attempt they come from. Failure rates are reported from the first attempt.

**Why.**
- It is the rule lalm-mer-bench already used for its preliminary runs. The refactor plan of
  2026-12-16 said never to ask again, which contradicted it.
- A retry can help: Qwen answered 2 of 3 requests whose first answer its content inspection
  had stopped, but 0 of 4 where it refused the song itself (November 2026; small numbers).
- The limit of one, and never retrying because of the ratings, keep this from becoming
  re-running until the results look better.

## 2026-12-19 — What happens when a run goes wrong

**Status:** in the code, after an independent review of pull request 7. The first three points
were replaced by the rules and labels of 2026-12-20.

- **Refused songs.** Only a refusal by Qwen's content inspection is logged and passed over.
  `resume-run` does not send it again (see the retry rule above). Any other error stops the
  run, because an account or settings problem would be the same for every song. The run can
  be resumed, and the request it stopped at then goes last.
- **An answer that breaks off** (no reason given for stopping) is a failed call and is
  asked for again, like a lost connection. This can be charged twice.
- **A request counts as answered** only if it has answer text. Reasoning alone, an empty
  answer or a blocked one does not count. `run_info.json` names the requests without an
  answer and any that were answered twice.
- **Gemini jobs that expired, were cancelled or only partly succeeded** are collected with
  the answers they have, and their status is recorded.
- **Audio is checked again when it is used:** each file just before it is sent to Qwen or
  given to Music Flamingo. For Gemini it is only checked before sending, because Google
  reads the bucket later: do not change files there while a job is running.

## 2026-12-19 — A clip longer than the model accepts stops the whole run (R3)

**Status:** in the code (refactor item C16).

**Decision.** `run-experiment` compares every clip's length with the model's
`max_audio_seconds` in `config/models.yaml`. If any clip is longer, it names the clips
and stops before anything is sent. A clip exactly at the limit is accepted.

**Why.**
- Music Flamingo cuts off everything after 20 minutes and gives only a warning in its
  log, so the answer would be about part of the song.
- The earlier plan (R3) was to leave out only the long clips and record an error for each.
  Then one model would have rated fewer songs than the others, which is easy to miss in
  the results. Stopping means the song list is changed on purpose, for every model.

## 2026-12-18 — The temperature, top-p and seed options are removed (R7)

**Status:** in the code (refactor items C14b and C15).

**Decision.** No command can set a temperature, top-p or seed any more, for any model.
The old submit commands are removed with them. The last version that has them is the git
tag `old-submit-commands`.

**This replaces** one line of the 2026-11-24 decision on vendor defaults, which kept
`--temperature` and `--top-p` as explicit overrides.

**Why.**
- Gemini 4 ignores these settings, so the option would have looked as if it worked.
- Neither a seed nor temperature 0 made answers repeatable (2026-11-24 decision).
  Repeated trials measure the variation instead.
- An option that exists can be used by accident. An experiment about temperature would be
  a new decision here, and a new entry in `config/models.yaml`.

**Older experiments** still collect and rebuild as before.

## 2026-12-18 — How Music Flamingo 2601 runs

**Status:** in the code, tested with fakes only. Check on the first real run (C17).

- **Software:** the public `transformers` package has had the model's class
  (`MusicFlamingoForConditionalGeneration`) since version 5.5.0, and so does the
  development version pinned in `requirements-music-flamingo.txt`. NVIDIA's own
  copy, which the model card mentions, is not needed.
- **Settings:** the model is given the request and nothing else. Its answer
  length (2048) and number format (bfloat16) are the ones published with it. The
  old runner set 1024 and bfloat16 itself.
- **Where it runs** is in a machine config (`--machine-config`, example in
  `config/cambridge-hpc.example.yaml`), which may not name a model: that comes
  from `config/models.yaml` only.
- **An answer cut off at the length limit** is marked `MAX_TOKENS` in the raw
  output, so it can be counted later.
- **Text-only experiments are refused** until we decide whether to do them.
- **A run that stops cannot be resumed yet;** it has to be started again.

## 2026-12-18 — Building an experiment and sending it are two commands

**Status:** agreed and in the code for all three backends (refactor item C14b).
Music Flamingo has only been tested with fakes; its first real run is C17.

**Decision.**
- `build-requests` makes the experiment folder and sends nothing.
- `run-experiment` sends one experiment to one model. It checks everything,
  shows what would be sent, and stops; it sends only with `--send`.
- `run-experiment` takes `--audio-folder` for every model: where that model reads
  the audio (a local folder, or a `gs://` address for Gemini). It is recorded in
  `run_info.json`.
- Gemini's request file and answers go to `gemini-batch-runs/` in the audio's
  bucket, as before. Without audio there is no bucket to use, so a text-only run
  names one with `--batch-folder`.
- `collect-results` finds a run's folder by the job ID in `run_info.json`, and
  saves the raw answers there. The job list keeps its columns. Their
  results table came with the output refactor: see 2026-12-20.
- A Qwen run that stops is continued with `resume-run`. It keeps the answers it
  has, and uses the model settings and audio folder saved in `run_info.json`. If
  the code would now write the requests differently, it refuses: one run never
  mixes two versions. It also refuses while the run is still going in another
  window. Only the request in progress when a run stopped can be charged twice.
- `experiment.json` also records the local folder the experiment was built
  from. It is used only to check the files in Cloud Storage.
- Run folders carry the time as well as the date (the folder layout below said
  date only), so one model can be run twice on one day.

**Why.**
- One set of requests goes to every model, so it is built once and then sent
  several times.
- Nothing is paid for, and no audio leaves the computer, by a mistyped command.
- The audio folder differs between computers, so it is given for each run
  instead of being written into the requests.

## 2026-12-18 — One fixed format for the audio list; what was sent is kept as JSONL

**Status:** agreed. The audio list is read by `neutral_requests.py`. The record
of what was sent comes with refactor item C14b.

**Decision.**
- lalm-mer-bench writes the audio list in one fixed CSV format: `item_id`,
  `audio_path`, `sha256` and an optional `trials`. mllm-mer refuses any other
  columns. Details: `docs/request-schema.md`, "Input files".
- `native_requests.jsonl`, our record of what each model was sent, is JSONL.
- The code that turns a request line into one model's format is called a
  *formatter* (entries below said "translator"; the wording is updated).

**Why.**
- One fixed format means no guessing. A misspelt optional column would
  otherwise be ignored and quietly change the number of trials.
- Only Gemini's batch jobs need a JSONL file. We use it for every model because
  a record needs one line per request, saved as the run goes, so a crashed run
  keeps what it has and each line can be matched to its answer.

## 2026-12-18 — Music Flamingo uses its own maximum answer length

**Status:** agreed. It is in `config/models.yaml`. The runner still sends 1024
until it reads that file (refactor item C14b).

**Decision.** Send Music Flamingo no maximum answer length, so its own default
of 2048 tokens applies (`max_new_tokens` in `generation_config.json`, revision
`6b5be086d52f65a1e204cb0faf70bf54e2741ecd` of `nvidia/music-flamingo-2601-hf`).
This replaces the 1024 in our backend config (see 2026-11-24, open-weight models).

**Why.** 1024 was kept because we thought the model needed a value from us. It
doesn't. Sending nothing applies the same rule to every model, and makes it less
likely that a long answer is cut off.

**Timing.** Decided before any run of this checkpoint. Earlier Music Flamingo
runs used the original checkpoint with 1024, and were already not comparable.

**Also found while checking (no decision needed).**
- When we send no system prompt, the model's chat template adds its own, which
  begins "You are Music Flamingo, a multimodal assistant". This is the vendor's
  default, so we keep it; the full text is in `config/models.yaml`.
- The chat template always puts the audio before the text. `audio_position:
  after` therefore has no effect on Music Flamingo, in this checkpoint or the
  original one.

## 2026-12-18 — One neutral request file per experiment, sent unchanged to every model

**Status:** agreed. It will be built in the input refactor (C14). Fields,
examples and folder tree: `docs/request-schema.md`.

**Decision.**
- **One `requests.jsonl` per experiment**, one line per song × prompt
  instance × trial, with `schema_version` on every line. It holds no model
  name and no model settings; each model's formatter adds those from the
  model registry. The same file goes to every model.
- **Request IDs** are `{file_id}__{prompt_instance_id}__t{trial}`, with
  trials counted from 1. The experiment ID gets the date and time.
- **Audio:** one master copy (on `/Data` on a CMS PC) and copies with the
  same layout (the Cloud Storage bucket for Gemini, a GPU machine for local
  models). Each line stores the path inside the dataset folder; each run is
  told where that folder is. Before a run, every copy is checked against
  the audio list's checksums, and a mismatch stops the run. Only SHA-256 is
  stored; for the bucket, the master's MD5 is computed on the spot and
  compared with the MD5 Cloud Storage reports.
- **Text-only lines:** one text part, transcription first, then the prompt.
- **Experiment folder:** `inputs/` (the prompt spec and audio list, copied
  unchanged), `requests.jsonl`, `experiment.json` (ID, date, code commit,
  `schema_version`, checksums, counts), and `runs/<model_key>__<date>/` for
  each model run (`run_info.json`, native requests, raw output, normalised
  records). `input_manifest.json`, `prompt_instances.json`,
  `experiment_spec.json` and `request_metadata.csv` are dropped.

**Why.**
- Sending one file to every model shows that all models got the same
  input: each run can check the file's checksum against `experiment.json`.
- Paths inside the dataset folder let one file work on every machine;
  checking checksums makes the copies safe to use.
- Cloud Storage reports MD5 but not SHA-256, so comparing MD5 avoids
  downloading every bucket file, while one stored checksum type (SHA-256,
  as in lalm-mer-bench) keeps the records simple.
- The dropped files repeat what `requests.jsonl` holds, so they could only
  disagree with it. The copied inputs and the code commit are enough to
  rebuild `requests.jsonl` exactly.
- Model and settings belong to a run, not to the experiment, because one
  experiment goes to several models. Run folders carry the date, so a later
  run of the same model adds a folder instead of overwriting the first.

**Not yet decided.** ~~Where the shared results table goes (output side, D20),~~
and whether the new code still reads folders in the old layout. The table was decided
2026-12-20; `normalised.jsonl` was dropped then.

## 2026-12-17 — Every model is pinned to a dated snapshot where one exists

**Status:** agreed. It goes into the model registry (`config/models.yaml`) in the input refactor.

**Decision.** For every model, not only Qwen (see 2026-11-25), request a dated
snapshot name wherever the vendor offers one. Where there is none, use the plain
name and record the run date plus anything the API reports about the version
(e.g. Gemini's `modelVersion`). For open-weight models, pin the exact checkpoint
revision (the Hugging Face commit).

**Why.** A plain model name is an alias that the vendor can point at a newer
version without telling us, so the same name could give different answers on
different dates. A dated name stays fixed.

**Current state (checked 2026-12-17).**
- `qwen3.5-omni-plus-2026-03-15` is the newest Chat Completions snapshot.
  Source: https://www.alibabacloud.com/help/en/model-studio/omni
- `qwen3.8-omni-flash` has no snapshot.
- Gemini 4 Hydrogen, Gemini 4 Neon and Gemini 3.5 Flash-Lite have no snapshots
  (audit addendum 2026-12-16, N9).

**Consequence.** Results from models without a snapshot can only be tied to a
date, not to a fixed version.

## 2026-12-17 — Every batch request line carries a custom ID

**Status:** in the code for Gemini batches and the Qwen runner
(request_builder.py:137, qwen_api.py). It stays in the input refactor.

**Decision.** Each request line in a batch job carries a unique ID, our
`request_id` (experiment, file, prompt and trial), in the vendor's ID field
(`custom_id`). Answers are matched to requests by this ID only, never by their
order.

**Why.** Batch jobs can return answers in a different order from the requests.
The ID lets us match each answer to its song, prompt and trial. The model
never sees it: the ID sits beside the request, not inside the message.

## 2026-12-17 — Text-only runs: the position of the text is set in the prompt spec

**Status:** agreed. It will be built with the text-only formatters (refactor C18).

**Decision.** A prompt-spec field `text_position` (like the existing
`audio_position`) says whether the transcription comes before or after the
prompt. ~~The default is `after` (prompt first, then the transcription), which is
what the code already does (request_builder.py:167–168).~~ See the revision below.

**Why.** The order of the parts can change the answers, so it must be a
recorded choice for each experiment rather than hidden in the code.

**Revision (2026-12-17, same day, before any text-only run).** The default is
`before`: the transcription comes first, then the prompt. Audio and text-only
runs then share one rule, music first, then the question. The `after`
default above would have put the audio first in audio runs but the
transcription last in text-only runs, so a difference between the two could
partly come from the order.
- The audio default (`audio_position: before`) is unchanged, so the prelim
  audio runs stay comparable on this point.
- Most of Gemini's documentation examples also put the audio before the text
  (backend audit G12).
- This changes the code: request_builder.py:167–168 currently puts the prompt
  first. The README already describes transcription first.
- No text-only results existed, so this is a correction, not a deviation.

## 2026-11-25 — Answer columns get an `answer_` prefix; results gain `audio_sha256`

**Status:** in the code (parser.py), for experiments made before 2026-12-18. The new table has no
prefix: see 2026-12-20.

**Decision.** Every key in a model's JSON answer becomes a column named
`answer_<key>` (e.g. `answer_wonder`). Our own columns keep their names.
Prompt variables may not use a results column name or the `answer_` prefix.
Each row also gets `audio_sha256`, the audio file's checksum from
`input_manifest.json`.

**Why.**
- The parser used to copy answer keys into the row under their own names, so
  an answer could overwrite our columns. The old prompts asked Gemini for a
  `"file_id"`; its guesses (e.g. `"audio.mp3"`, `"00:00"`) replaced the real
  `file_id` in every row of 26 Gemini experiments (9,086 of 10,330 rows
  checked on 2026-11-25; scan of `raw_output.jsonl` against
  `request_metadata.csv`). An answer key named like a run setting
  (`temperature`, `seed`, `backend`, …) would instead have hidden the setting.
- One fixed, documented prefix makes clashes impossible and shows at a glance
  which columns the model wrote. Prefixing only clashing keys would have
  kept old column names but made the rule depend on the answer.
- `file_id` and `file_uri` differ between backends and machines for the same
  song; the checksum identifies the exact audio everywhere.

**Unchanged.** `raw_response_json` keeps the answer exactly as returned; key
names are never respelled; `schema_keys` still compares the model's own key
names.

**Existing tables** are not rebuilt yet. Until they are, match on `file_uri`
(as decided in audio-manip-mer on 2026-10-04), not `file_id`.

## 2026-11-24 — Closed (API) models run at their vendor's default decoding settings

**Status:** in the code since 2026-12-18.

**Decision.** For closed models served through a vendor API (Gemini, Qwen Omni,
and any added later), mllm-mer sends no decoding settings. It omits
`temperature`, `top_p`, `top_k`, presence and repetition penalties, and `seed`,
so each model runs as its vendor serves it by default.

**Why.**
- We can't fully control decoding on a closed model. Vendors apply settings we
  never send. Examples from Alibaba's docs:
  - Qwen Omni applies a presence penalty (1.5 for Qwen3.5-Omni).
  - qwen3.8-omni-flash thinks by default.
  - The docs suggest further defaults (top_k 20, repetition penalty 1.05); these
    are inferred, not stated for these models.
  - Setting only `temperature` creates a mix nobody designed or tested: our value
    plus the vendor's hidden defaults. For example, our CLI default of 1.0 is
    above Qwen3.5-Omni's documented default of 0.7.
- The research question becomes clear and realistic: how does each model rate
  music emotion as its vendor serves it?
- One rule covers every closed model.
- Fixing settings doesn't buy repeatability. On 2026-11-24, temperature 0 on
  Alibaba's API gave a different answer every time it was repeated:
  - EMMA: 3 clips, 2 runs each, on qwen3.5-omni-plus and qwen3.8-omni-flash.
  - A text-only test on qwen3.5-omni-plus: 4 different answers in 5 repeats.
- A seed doesn't buy repeatability either. Both EMMA temperature-0 runs sent
  `seed: 0` and still differed on every clip. Alibaba promises only results that
  match "as much as possible" (from a summary of the docs, not a direct quote).
  So `seed` is left out like the other settings.

**What each run must record**, because defaults are invisible and can change
without notice:
- the run date;
- the model version the API reports serving;
- the vendor's documented defaults on that date, with the URL of the page they
  came from. Mark any value that is inferred rather than stated for the model.
  Sources for Qwen:
  - https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions
  - https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope

  So far these values come from a research agent's quotes. Check them against
  the live pages before citing them.

**Limitations to state in write-ups.**
- Models are compared at different decoding settings, each at its own vendor's
  default. The exact values are not reported by the APIs: Alibaba's
  `system_fingerprint` is always null. So the methods section can only cite the
  documented defaults on the run date.

**Not covered by this entry:**
- open-weight models run on our own hardware (e.g. Music Flamingo), which have no
  vendor default;
- non-decoding request options, such as Flash's thinking mode and JSON mode.

**Code changes needed:**
- `--temperature` must stop defaulting to 1.0 and must not be sent unless given.
- ~~`--temperature` and `--top-p` may stay as explicit overrides for experiments.~~
  Replaced 2026-12-18: both are removed, see that entry.
  Any run that uses them deviates from this decision and must be logged here.
- These are shared CLI and backend files. Make the change on top of `master`
  after the pending backend PRs are merged, not only on `qwen-backend`.

## 2026-11-24 — Open-weight models run at their own published generation settings

**Status:** agreed. The runner supports it now (requests without a
temperature); the CLI still always sends one until the vendor-defaults change
above is made.

**Decision.** For open-weight models that we run ourselves (Music Flamingo),
mllm-mer chooses no decoding settings. When a request has no temperature,
the model uses the generation settings its developers publish with the
weights (`generation_config.json`).

**Why.** This is the same principle as for closed models: each model runs as
its developers intend, not at a value we picked. An open model has no vendor
API to apply defaults, so its published settings file plays that role.

**What it means for Music Flamingo.** At the pinned revision
(`nvidia/music-flamingo-hf@e560c33247f20e2f735c87ce9adebb8e53befe69`), the
file sets no sampling options, so the Hugging Face software uses greedy
decoding (checked 2026-11-24). Its `max_new_tokens` (2048) is overridden by
our backend config (1024). The settings actually used are recorded per run in
`results/run_info.json` (`effective_generation_config`, key `model_default`).

**Note.** The model card's own example (as quoted in our README, not rechecked) samples at temperature 0.7 and top_p
0.9. That example is not the published default, so we don't follow it.

## 2026-11-25 — Qwen runs name a dated model snapshot where one exists

**Status:** agreed. The documentation and examples changed; nothing in the code enforces it.

**Decision.** Request `qwen3.5-omni-plus-2026-03-15`, not `qwen3.5-omni-plus`.
`qwen3.8-omni-flash` has no dated snapshot (models list, 2026-11-24), so it
keeps its plain name, and its runs record the date.

**Why.**
- Model Studio's `model` field only repeats the requested name. In all 24 saved
  EMMA answers and in a test call to the snapshot, it matched what we sent. So
  `model_served` for Qwen is not evidence of which version answered.
- A plain name is an alias Alibaba can point at a newer version, while a dated
  name stays fixed, at least by name.
- On 2026-11-25 the snapshot name answered a short text test.

**Consequence.** The EMMA checks run so far used the plain name. Results from
them and from snapshot runs may not come from the same model version.
