"""Test KV-cache compression methods (NVIDIA kvpress) on the same 48 retrieval questions
that context_study.py ran in llama.cpp, so the answers can be compared directly.

The prompt is split where a real app would split it: the passages are compressed during
prefill, then the instruction and question arrive afterwards (the compressor never sees
the question). Results append to <out>/kvpress.csv after every prompt; re-running skips
what is already there, so the run can be stopped and restarted at any time.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (AttentionInterface, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, DynamicCache)
import kvpress
from kvpress.attention_patch import attention_patch

sys.path.insert(0, str(Path(__file__).parent))
from context_study import DECODE, TEMPLATES, retrieval_questions, score  # noqa: E402

PRESSES = {
    "snapkv": kvpress.SnapKVPress,
    "expected_attention": kvpress.ExpectedAttentionPress,
    "knorm": kvpress.KnormPress,
    "streaming_llm": kvpress.StreamingLLMPress,
    "tova": kvpress.TOVAPress,
    "keydiff": kvpress.KeyDiffPress,
}
FIELDS = ["method", "ratio", "context", "case", "squad_id", "evidence_fraction", "gold",
          "answer", "exact", "contains", "f1", "answer_words", "kept_tokens", "prefill_seconds",
          "peak_mib", "prompt_matches_llama_cpp"]


def lean_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """SDPA that keeps PyTorch on its memory-efficient kernel on Windows. The stock path
    passes shared key heads (GQA) or a mask tensor, which falls back to the math kernel
    and builds the whole length x length attention matrix (6 GB at 8K tokens)."""
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    q_len, k_len = query.shape[2], key.shape[2]
    if q_len == k_len:
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
    elif q_len == 1:
        out = F.scaled_dot_product_attention(query, key, value, scale=scaling)
    else:  # the question after a (possibly compressed) cache: every cached token is earlier
        mask = torch.ones(q_len, k_len, dtype=torch.bool, device=query.device).tril(k_len - q_len)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("lean_sdpa", attention_patch(lean_sdpa))


def sliced(forward, size=4096):
    """Run a per-token layer (the MLP) over 4K-token slices: identical output, but the
    32K x 8192 intermediate (512 MB each) never exists all at once."""
    def run(hidden):
        if hidden.shape[1] <= size:
            return forward(hidden)
        return torch.cat([forward(part) for part in hidden.split(size, dim=1)], dim=1)
    return run


def build(tokenizer, selected, distractors, length):
    """Same token sequence as context_study.retrieval, split into context and question."""
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    begin, end = TEMPLATES["llama3"]
    filler = encode(distractors)
    opening = encode(begin + "Read the Wikipedia passages below.\n\n")
    for case, (_, paragraph, qa) in enumerate(selected):
        evidence = encode("\n\n" + paragraph["context"] + "\n\n")
        suffix = encode("\n\nAnswer with the shortest exact phrase from the passages. "
                        "Write only the answer.\nQuestion: " + qa["question"] + end)
        fraction = (.1, .5, .9)[case % 3]
        padding = length - len(opening) - len(evidence) - len(suffix)
        position = int(padding * fraction)
        start = case * 4096 % (len(filler) - padding + 1)
        fill = filler[start:start + padding]
        context = opening + fill[:position] + evidence + fill[position:]
        fingerprint = hashlib.sha256(json.dumps(context + suffix).encode()).hexdigest()
        yield case, qa, fraction, context, suffix, fingerprint


@torch.inference_mode()
def answer(model, tokenizer, context, question, press, cache=None):
    device = model.device
    # The uncompressed reference keeps all 32K tokens, which only fits if layers sit in RAM.
    if cache is None:
        cache = DynamicCache(offloading=press is None)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    began = time.perf_counter()
    with press(model) if press else contextlib.nullcontext():
        model.model(input_ids=torch.tensor([context], device=device), past_key_values=cache)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - began
    kept = cache.get_seq_length()
    position = torch.arange(len(context), len(context) + len(question), device=device)[None]
    out = model(input_ids=torch.tensor([question], device=device), past_key_values=cache,
                position_ids=position, logits_to_keep=1)
    stop = set(model.generation_config.eos_token_id)
    tokens = [out.logits[0, -1].argmax()]
    position = position[:, -1:] + 1
    for step in range(DECODE - 1):
        if tokens[-1].item() in stop:
            break
        out = model(input_ids=tokens[-1].view(1, 1), past_key_values=cache,
                    position_ids=position + step)
        tokens.append(out.logits[0, -1].argmax())
    text = tokenizer.decode(torch.stack(tokens), skip_special_tokens=True).strip()
    return text, kept, prefill, torch.cuda.max_memory_allocated() // 2**20


def load_model(path, quantization_config=None):
    if quantization_config is None:
        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="cuda:0", attn_implementation="lean_sdpa", dtype=torch.bfloat16,
        quantization_config=quantization_config)
    for layer in model.model.layers:
        layer.mlp.forward = sliced(layer.mlp.forward)
        layer.input_layernorm.forward = sliced(layer.input_layernorm.forward)
        layer.post_attention_layernorm.forward = sliced(layer.post_attention_layernorm.forward)
    model.model.norm.forward = sliced(model.model.norm.forward)
    # Load first, then fail fast if inference exceeds the memory budget.
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.92)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--methods", nargs="+", default=list(PRESSES),
                        choices=["none", *PRESSES])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.8, 0.875],
                        help="fraction of KV entries removed. 0.8 keeps 20%%: in 16-bit that is 25%% less memory than llama.cpp q4_0")
    parser.add_argument("--cases", type=int, default=48, help="run only the first N questions")
    parser.add_argument("--llama-cpp", type=Path,
                        help="retrieval.csv from context_study, to check prompts are identical")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "kvpress.csv"

    done = set()
    if table.exists():
        with table.open(encoding="utf-8") as handle:
            done = {(r["method"], float(r["ratio"]), int(r["case"])) for r in csv.DictReader(handle)}
    reference = {}
    if args.llama_cpp:
        with args.llama_cpp.open(encoding="utf-8") as handle:
            reference = {int(r["case"]): r["prompt_sha256"] for r in csv.DictReader(handle)
                         if int(r["context"]) == args.length}

    articles = json.loads(args.dataset.read_text(encoding="utf-8"))["data"]
    selected, distractors = retrieval_questions(articles, 48)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = list(build(tokenizer, selected, distractors, args.length))[:args.cases]
    if reference:
        same = sum(reference.get(case) == fp for case, *_, fp in prompts)
        print(f"prompts identical to llama.cpp: {same}/{len(prompts)}", flush=True)

    model = load_model(args.model)
    plan =[("none", 0.0)] if "none" in args.methods else []
    plan += [(m, r) for r in args.ratios for m in args.methods if m != "none"]

    new = not table.exists()
    with table.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if new:
            writer.writeheader()
        for method, ratio in plan:
            press = None if method == "none" else PRESSES[method](compression_ratio=ratio)
            hits = runs = 0
            for case, qa, fraction, context, question, fingerprint in prompts:
                if (method, ratio, case) in done:
                    continue
                try:
                    text, kept, prefill, peak = answer(model, tokenizer, context, question, press)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{method} {ratio}: out of GPU memory, skipping this method", flush=True)
                    break
                gold = [item["text"] for item in qa["answers"]]
                row = {"method": method, "ratio": ratio, "context": len(context) + len(question),
                       "case": case, "squad_id": qa["id"], "evidence_fraction": fraction,
                       "gold": json.dumps(gold), "answer": text, **score(text, gold),
                       "kept_tokens": kept, "prefill_seconds": round(prefill, 2),
                       "peak_mib": peak,
                       "prompt_matches_llama_cpp": reference.get(case) == fingerprint if reference else ""}
                writer.writerow(row)
                handle.flush()
                runs += 1
                hits += row["contains"]
                print(f"{method} {ratio} case {case}: {'ok  ' if row['contains'] else 'MISS'} "
                      f"{text[:40]!r} | {prefill:.0f}s, peak {peak} MiB, contains {hits}/{runs}",
                      flush=True)


if __name__ == "__main__":
    main()
