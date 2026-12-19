# RTX 4050 long-context inference baseline

Run from PowerShell. The command uses the existing Unsloth build and cached model on this laptop.

```powershell
$unsloth = "$env:USERPROFILE/.unsloth"
$model = Get-ChildItem "$env:USERPROFILE/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-GGUF/snapshots" -Recurse -Filter '*IQ2_XXS.gguf' |
    Select-Object -First 1 -ExpandProperty FullName
./long-context/Run-Benchmark.ps1 `
    -Bench "$unsloth/llama.cpp/build/bin/Release/llama-bench.exe" `
    -CudaDllDirectory "$unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib" `
    -Model $model
```

Each run writes a new timestamped directory under `results`. It contains raw llama-bench JSON with repetition samples, command arguments, allocation logs, a summary CSV, the model SHA-256, and before/after GPU telemetry.

The sweep holds weight quantization and Flash Attention constant and varies KV precision and context length. Each case uses one sequence, with a 512-token prompt processing chunk size and 64 decode tokens. The decode timer starts with the requested prefix already in cache. Its reported milliseconds per token are computed from the mean 64-token block duration.

This synthetic workload measures prompt and decode throughput. It does not measure request TTFT, per-token p95 latency, sampling overhead, answer quality, request concurrency, or application peak VRAM. The verbose logs give the runtime's GPU buffer allocation sizes. Before/after device memory readings include other processes on Windows. Qwen3.5-9B is a hybrid attention and recurrent-state model, so cache scaling should also be tested on a model that uses attention in every layer before generalizing.

## Capacity and retrieval study

Download the [SQuAD 1.1 validation set](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) to `long-context/assets/squad-dev-v1.1.json`. After setting `$unsloth` and `$model` as above, run:

```powershell
& "$unsloth/studio/unsloth_studio/Scripts/python.exe" -B long-context/context_study.py `
    --server "$unsloth/llama.cpp/build/bin/Release/llama-server.exe" `
    --cuda "$unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib" `
    --model $model --dataset long-context/assets/squad-dev-v1.1.json `
    --out long-context/results/my-context-study
```

Capacity is measured for one fully GPU-offloaded sequence, a 512-token prefill chunk, Flash Attention, 32 output tokens and two server guard tokens. Probes search in 4,096-token increments. The highest passing candidate must process the entire prompt and generate all 32 tokens. The admission check reserves 256 MiB of dedicated VRAM and checks both logged CUDA allocations plus idle device usage and the sampled device peak. The shared-memory limit is 160 MiB plus 1 MiB per 1,024 configured context tokens. Low-pressure calibration on this laptop showed 118 MiB plus the same context-dependent slope. The extra 42 MiB above that trend is an operational allowance for shared allocations. This screens for substantial paging. It does not prove that every cache page remains in dedicated VRAM. The Windows GPU performance counters must be available to the shell running the study.

The `nvidia-smi` monitor samples device-wide dedicated memory at 200 ms intervals and includes the desktop. The Windows performance counters sample dedicated and shared memory for the server PID at one-second intervals. Both measurements can miss shorter spikes. The raw device CSV records used and total MiB. The process CSV records dedicated and shared MiB. Dedicated memory capacity depends on concurrent desktop GPU usage.

The retrieval test scores each answer against every annotated answer after SQuAD-style normalization (case, punctuation and the articles a/an/the removed) and keeps the best of three measures: `exact` match, `contains` (the whole gold answer appears in order inside the answer, so a full-sentence answer can still count) and token `f1`, which gives partial credit. `answer_words` is recorded so that long `contains` matches stay visible. Run `python -B long-context/rescore.py <result dir>...` to re-score saved `answers.csv` or `retrieval.csv` files. It writes `rescored.csv` and `rescored-summary.csv` and leaves the originals unchanged. Each prompt asks one question. By default 48 seeded SQuAD questions are tested at each length (`--retrieval-cases`, a multiple of 3). They come from 12 source articles, four each from different paragraphs. Each question's original Wikipedia evidence goes near the start, middle or end of the prompt, one third of the questions at each position. The other 36 articles supply the distractor passages, so no distractor comes from a question's own article. Each question gets its own window into that distractor pool. Each format receives identical prompt token IDs, greedy decoding, and no prefix reuse. `retrieval-summary.csv` gives exact, contains and mean F1 by format, length and position. For 8-bit runs it also counts answers identical to the FP16 answer on the same prompt. Both CSVs are rewritten after every server group. Runs before this change used a different six-question set, so their scores are not directly comparable. These are controlled document-retrieval prompts derived from SQuAD. The event log preserves each answer, question ID, reference answers, and prompt fingerprint. The output directory must be new.

To repeat the 64K and near-limit retrieval-only run, append `--stage retrieval --retrieval-lengths 65536 --q8-extra-lengths 118528` and use a new output directory. Each 48-question group takes about 45 minutes at 64K and about 110 minutes at 118K on this laptop. It runs the two 65,536-token groups before the 118,528-token 8-bit group. A separate server and VRAM trace are used for each group. The CSV reports prefill time per uncached request, and the JSONL records the peak memory for each group.

Each request may take up to its prompt length divided by 25 tokens per second (at least 600 s; about 79 minutes at 118,528 tokens). A slowdown, for example when Windows pages part of the GPU allocation into system RAM, therefore makes the run slower but does not end it. A prompt that runs at under half the group's median prefill speed is logged as a `slow_prefill` event in `events.jsonl`. Its answer is still valid, but its timing and memory readings are not. The per-process memory counter restarts itself if Windows stops it. Each restart is noted in the `.process-vram.csv` file.

If a retrieval run stops partway, run the same command again with `--resume` added. The run continues in the same output directory and skips every group already saved in `retrieval.csv`. A group that was cut off part-way through starts over. Resume refuses to continue if the saved results came from a different question count or different length options.

To analyse results, run `python -B long-context/analyze.py <result dir> [<more dirs>] [--out DIR]`. Directories with the same question set can be combined, for example a 2K baseline run and a long run. The script writes three files:

- `analysis.csv`: exact and contains rates with 95% Wilson intervals, and mean F1 with a bootstrap interval, for each format, length and evidence position.
- `paired.csv`: exact McNemar tests on the same questions, for f16 against q8_0 at each length and for each length against the shortest one.
- `report.html`: the findings, an accuracy-by-length chart, the score tables and every missed answer.

The p-values are not adjusted for multiple comparisons.

Add `--include-partial` to include a group that stopped before finishing. Its answered prompts are read from `events.jsonl`, since `retrieval.csv` holds only complete groups. A prompt answered in both a crashed run and its resume is counted once, and the script refuses to continue if the two prompts differ. The report labels such a group "partial n/48", draws it as a hollow marker and notes it in the findings. Each comparison with it uses only the questions both groups answered. The question order is shuffled when the set is built, so the answered prompts are an unbiased subset with a wider interval.

### No-evidence control

SQuAD comes from Wikipedia, which the model has partly memorized, so some questions can be answered without reading the evidence. To measure this, run the study with `--stage control` and a new output directory. It asks the same 48 questions in two ways, both with FP16 KV:

- **closed_book**: the question alone, with no passages at all. A correct answer here comes from memory.
- **distractors_only**: the retrieval prompt at each `--control-lengths` length (default 32768) with the evidence paragraph removed. A correct answer here comes from memory or from the distractor text. The distractor window starts in the same place as in the retrieval prompt, but it is longer by the length of the removed evidence.

Results go to `control.csv`. Every distractor-only and retrieval row also records `gold_in_distractors`: whether a gold answer appears word for word in that prompt's distractor text. This is a plain word match, so common answers such as "four" or "government" count. The distractors-only score shows whether such matches actually change the answers.

Pass `--control <control dir>` to `analyze.py` to add the control results to the report. The report then marks every question answered in either control as answerable without its evidence. It shows those questions and adds a second score table and `analysis-needs-evidence.csv`, which leave them out. The chart gets a dashed line at the closed-book score.

For the rotated study, use `long-context/rotated_retrieval.py` with the same five required path arguments and a new output directory. Each prompt contains all six seeded questions and their original evidence paragraphs. Three rotations place each question once near 10%, 50%, and 90%, with two evidence passages per position in every prompt. The distractor token sequence and question order stay fixed across rotations at each length. The model generates six ordered short answers in a JSON array. This packs six questions into one prefill, so timings are per prompt and shared by the positions. A malformed response scores as six misses. The 64K prompt fingerprints must match across cache formats.
