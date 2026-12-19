# Are you paying for context you don't need?

### Measured: long context vs retrieval, and what KV-cache compression really costs, on a 6 GB laptop GPU

*Gokul · December 2026*

---

## Summary

I tested how much of a long document a small LLM can read on a 6 GB laptop GPU, what that costs in speed, and whether there's a cheaper way to get the same answers.

1. **Memory runs out first, and on Windows it fails silently.** With Llama 3.2 3B at 32K tokens, the default f16 cache didn't fit. Windows spilled it into system RAM, and decoding slowed from 41 tokens/s (at 16K) to **2.7 tokens/s**. No error was raised.
2. **A 4-bit KV cache (llama.cpp `q4_0`) was close to free.** It gave **3.7× more context** than f16 (90,112 vs 24,576 tokens) and was faster at every length. Accuracy matched f16 on 30 paired questions (23/30 each).
3. **Going below 4 bits broke retrieval before it saved much memory.** A 2-bit cache kept 4/12 answers where q4_0 kept 9/12. Every format below q4_0 that I tested either lost answers or saved too little memory to matter.
4. **Retrieval beat stuffing the whole document into the prompt.** From a 112,640-token source, plain BM25 search sent about **3,800 tokens** (roughly 30× fewer) to the model. A question took **about 1.2 s once the document was indexed**. Just reading a 32K prompt took **24 s** on the same GPU.

**What this means if you pay for LLM APIs:** input tokens are usually most of the bill. Before you pay for long context, test whether retrieval gives the same answers on *your* questions. In this test, when the model failed with retrieval, the cause was usually which passages were picked, not the model itself.

---

## The setup

| | |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop, 6 GB (about 1 GB already used by Windows and the display) |
| Main model | Llama 3.2 3B Instruct, Q4_K_M weights, llama.cpp with FlashAttention |
| Second model | Qwen3.5-9B (hybrid attention), UD-IQ2_XXS weights |
| Task | Questions from SQuAD with the answer buried in a long document full of distractor text. The answer sits at 10%, 50% or 90% of the way through. |
| Scoring | **contains** (the gold answer appears in the reply) is the main measure; **exact** match is also reported |
| Fairness checks | Prompts are token-identical across formats and engines, checked by SHA-256 hash. Formats are compared on the **same questions** (paired), not on different question sets. |

---

## Finding 1: the KV cache, not the model, is what limits long context

At long context, the model weights stay the same size but the KV cache (the model's working memory of the prompt) grows with every token.

**Llama 3.2 3B, decode speed by KV-cache format:**

| KV-cache format | 2K tokens | 16K tokens | 32K tokens | KV-cache size at 32K |
|---|---|---|---|---|
| f16 (default) | 64.6 tok/s | 41.3 tok/s | **2.7 tok/s** (spilled to RAM) | 3,584 MiB |
| q8_0 (8-bit) | 66.1 tok/s | 52.1 tok/s | 32.5 tok/s | 1,904 MiB |
| q4_0 (4-bit) | 67.5 tok/s | 56.3 tok/s | 35.6 tok/s | 1,008 MiB |

**Watch for silent spills.** Near the memory limit, Windows doesn't return an out-of-memory error. It moves GPU memory into system RAM and everything runs 10–25× slower. If a long-context benchmark on Windows looks inexplicably slow, check for this first.

**Not every model has this problem.** On Qwen3.5-9B, which uses mostly a cheaper attention type, decode speed stayed flat (33–36 tok/s) from 2K to 16K. In that model, the weights limit speed, not the cache. **Measure before you optimize.**

---

## Finding 2: a 4-bit KV cache costs almost nothing

**Maximum context that fits on the 6 GB GPU (Llama 3.2 3B):**

| KV-cache format | Max tokens | vs f16 |
|---|---|---|
| f16 | 24,576 | 1× |
| q8_0 | 49,152 | 2× |
| **q4_0** | **90,112** | **3.7×** |

**Accuracy at 32K tokens:**
- On 30 prompts where both formats ran on identical inputs, f16 and q4_0 each answered **23/30** (contains). Each got one question right that the other missed.
- Across the full 48-question set, q4_0 scored **38/48 contains, 35/48 exact**.

On the second model, q8_0 and f16 gave **identical answers on 46–48 of 48 questions** at every length tested.

**Takeaway:** if you self-host and haven't turned on KV-cache quantization, you're leaving context (or money) on the table. In llama.cpp, it's two flags: `--cache-type-k q4_0 --cache-type-v q4_0`.

---

## Finding 3: going below 4 bits broke retrieval first

I tested several ways of shrinking the KV cache further. Each was compared with q4_0 on the **same 32K prompts** (identical hashes).

| Method | Memory vs q4_0 | Answers kept (contains) | Verdict |
|---|---|---|---|
| Packed 2-bit KV | about 32% less | **4/12** (q4_0: 9/12) | Lost 5 answers q4_0 got, gained none |
| Packed 3-bit KV | about 10% less | 10/12 (q4_0: 9/12) | Kept accuracy, but saved too little; ran out of memory at 112K tokens |
| TurboQuant 3-bit (symmetric) | smaller | **1/3** (q4_0: 3/3) | Lost 2 of 3 answers |
| Mixed 4-bit keys / 2-bit values | 27% less | 2/4 (q4_0: 3/4) | Lost a retrieval hit on fresh questions |
| Token dropping (SnapKV and others) at 80% dropped | about 80% less | **0/3** (uncompressed: 2/3) | Failed at the compression level needed |

**Takeaway:** compression that looks fine on average can quietly destroy **needle-in-a-haystack retrieval**, which is often the reason you wanted long context in the first place. **Test compressed models on the abilities your product depends on, using paired questions.** Averages over benchmark suites won't show this.

*Note: the 2-bit and 3-bit prototypes ran in PyTorch with NF4 weights, while q4_0 ran in llama.cpp with Q4_K_M weights. The prompts were identical, but the runtimes differed. The TurboQuant and token-dropping screens are small (3–4 questions); they were used to decide whether to stop, not as final estimates.*

---

## Finding 4: retrieval matched long context on these tests, using about 30× fewer tokens

Instead of giving the model the whole document, I built a **112,640-token** source (larger than q4_0's maximum on this GPU). I searched it with **BM25**, a decades-old keyword-ranking method, and sent only the top passages to the model, capped at 4,096 tokens. To make it harder, the distractor text came from the **same article** as the answer, so the passages around the answer were on the same topic.

| | Full long context (q4_0, 32K) | BM25 retrieval (112,640-token source) |
|---|---|---|
| Tokens sent to the model | 32,768 | **about 3,500–3,900** |
| Time to process the prompt | **about 24 s** (prefill only) | **about 1.2 s** per question (search + full answer), after a one-time 4 s indexing step |
| Max document size on 6 GB | 90,112 tokens | Limited by disk, not GPU memory |

**Accuracy:**

| Test | Result |
|---|---|
| 4 questions the 32K setup answered correctly | Retrieval also answered **4/4** (contains and exact), from a source 3.5× larger |
| 8 new held-out questions (chosen before running) | BM25 **6/8**; simple keyword search 5/8. The right passage reached the model in 8/8 vs 7/8. |
| A second set of 8 fresh questions, repeated | BM25 6/8 again |
| Adding a small CPU reranker (MiniLM) | 7/8 vs BM25 6/8 on 8 more fresh questions (a 1-question gain) |

**Why did retrieval miss?** On two missed questions, giving the model only the correct paragraph produced the right answer **2/2** times. In those failures, **the model could answer the question; it just wasn't given the right passage, or it was distracted by passages next to the right one.** Better passage selection would help more than a bigger model or more context.

**Takeaway for API users:** you pay for input tokens. If your app sends whole documents, contracts or chat histories to the model, retrieval may give the same answers for **a fraction of the token bill** and with much lower latency. But "may" is the key word: run it on your own questions first.

---

## What I would do if I ran an AI product

1. **Build a test set from real requests:** 100–300 with known correct answers. Without one, you can't tell if any change helped or hurt.
2. **Compare options on the same questions,** one change at a time. Paired comparisons show differences that are invisible when you compare averages from different question sets.
3. **Try the cheap options before the expensive ones:**
   - retrieval instead of full context
   - a smaller model for easy requests
   - prompt caching
   - KV-cache quantization if you self-host
4. **Check retrieval separately from answering.** Track "did the right passage reach the model?" as its own number. It tells you whether to fix search or the model.
5. **Watch tail latency and memory, not just averages,** especially on Windows or consumer GPUs, where memory spills fail silently.

---

## Limits of this study

- **Small samples.** Many comparisons use 4–12 questions. They're good enough to rule out clearly bad options, not to estimate small differences. The 48-question and 30-question paired results are the most reliable.
- **One GPU and mostly one 3B model.** Results may differ on bigger models, other GPUs or other engines.
- **The documents are SQuAD articles with planted distractors,** not real contracts, codebases or chat logs. Real documents are messier, so retrieval could do better or worse there.
- **The retrieval vs long-context timing compares different jobs:** prompt-reading time at 32K against total time with retrieval at 4K. There's no full 112K long-context baseline, because it doesn't fit on 6 GB.
- **The 4/4 retrieval result** is on questions the long-context setup had already answered correctly, so it's a check, not a fair head-to-head. The held-out 8-question sets are the fairer test.

---

## Method notes (for anyone reproducing this)

- llama.cpp with CUDA and FlashAttention, full GPU offload (29/29 layers)
- PyTorch/transformers with NVIDIA kvpress for the token-dropping and packed low-bit experiments
- Prompts are built token-for-token identical across engines and checked against a saved SHA-256 hash before every run
- The 48 questions are drawn with a fixed seed from 12 SQuAD articles (4 each), with evidence placed at 10/50/90% depth
- Pairwise comparisons on the same questions (McNemar for the larger paired sets)
- Retrieval: BM25 over passages of the 112,640-token source, top passages packed up to a 4,096-token cap, then the original answer prompt
- Raw CSVs with every prompt hash, answer and timing are in [`results/`](../results/) in this repository.

---

Questions, corrections or results from other GPUs are welcome. Open an issue on this repository.
