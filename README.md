# long-context

How much of a long document can a small LLM actually read on a 6 GB laptop GPU, and what do the different KV-cache options cost in speed and accuracy?

I ran these experiments on an RTX 4050 Laptop (6 GB, about 1 GB of it taken by Windows) with Llama 3.2 3B and Qwen3.5-9B. The write-up is in [docs/REPORT.md](docs/REPORT.md). Every script option is in [docs/MANUAL.md](docs/MANUAL.md).

## Results

Decode speed and maximum context for Llama 3.2 3B (Q4_K_M weights, llama.cpp with FlashAttention):

| KV cache | 2K | 16K | 32K | Max context that fits |
|---|---:|---:|---:|---:|
| f16 | 64.6 tok/s | 41.3 tok/s | 2.7 tok/s (spilled to RAM) | 24,576 |
| q8_0 | 66.1 tok/s | 52.1 tok/s | 32.5 tok/s | 49,152 |
| q4_0 | 67.5 tok/s | 56.3 tok/s | 35.6 tok/s | 90,112 |

What I found:

- The KV cache is what runs out, not the weights. At 32K the f16 cache didn't fit, and Windows moved it into system RAM without raising an error. Decoding dropped from 41 to 2.7 tok/s.
- q4_0 is close to free. It fits 3.7x more context than f16, runs faster, and matched f16 on 30 paired questions (23/30 each).
- Going below 4 bits hurt retrieval before it saved much memory. A packed 2-bit cache kept 4 of 12 answers where q4_0 kept 9. Token dropping (SnapKV and others) at 80% kept 0 of 3.
- Plain BM25 retrieval over a 112,640-token document sent about 3,800 tokens to the model and answered in about 1.2 s. Just reading a 32K prompt took 24 s.

The sample sizes are small in places (3 to 12 questions for some screens). The report lists them next to each result.

## How the tests work

- SQuAD v1.1 questions, with the paragraph containing the answer hidden inside unrelated Wikipedia text at 10%, 50% or 90% depth.
- 48 questions from 12 articles, drawn with a fixed seed (4905), so every run uses the same set.
- Prompts are identical token for token across cache formats and engines. Each run checks a SHA-256 of the prompt tokens.
- Scored by `contains` (the gold answer appears in the reply) and `exact`. Formats are compared on the same questions with McNemar's test.
- Closed-book and distractors-only runs check how much the model answers from memory.

## Files

```
Run-Benchmark.ps1       llama-bench speed sweep (prefill/decode x context x KV type)
context_study.py        capacity, retrieval accuracy and control runs (llama.cpp)
kv_compress.py          the same prompts with NVIDIA kvpress compression methods
kv_lowbit.py            packed 2- and 3-bit KV cache prototypes (PyTorch)
kv_capacity.py          capacity probe for the PyTorch prototypes
retrieve_4k.py          BM25 / keyword retrieval with a 4,096-token budget
rotated_retrieval.py    older six-question rotated test
analyze.py              confidence intervals, McNemar tests, HTML report
rescore.py              re-score saved answers
evaluate_plan.py        sample size planning
Start-*.ps1             launchers for individual experiments
assets/                 SQuAD v1.1 dev set
results/                one folder per run
```

## Running it

You need Windows with an NVIDIA GPU, a CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp), Python 3.11+ and a GGUF model. The PyTorch experiments also need `torch`, `transformers`, `bitsandbytes` and [kvpress](https://github.com/NVIDIA/kvpress).

```powershell
$server = "C:\path\to\llama-server.exe"
$bench  = "C:\path\to\llama-bench.exe"
$cuda   = "C:\path\to\cuda\dlls"
$model  = "C:\path\to\Llama-3.2-3B-Instruct-Q4_K_M.gguf"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# speed sweep
./Run-Benchmark.ps1 -Bench $bench -CudaDllDirectory $cuda -Model $model -Context 2048,8192,16384,32768 -Cache f16,q8_0,q4_0

# retrieval accuracy at 32K with a q4_0 cache
python -B context_study.py --server $server --cuda $cuda --model $model --dataset assets/squad-dev-v1.1.json --out results/my-run --stage retrieval --retrieval-lengths 32768 --kv-types q4_0 --template llama3

# compare runs
python -B analyze.py results/run-a results/run-b --out results/my-analysis
```

A run that stops partway can be continued with `--resume`. Output folders must be new; nothing is overwritten.

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp), [NVIDIA kvpress](https://github.com/NVIDIA/kvpress), [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0), Llama 3.2 (Meta) and Qwen3.5.

Code is MIT licensed. Datasets and models keep their own licenses.
