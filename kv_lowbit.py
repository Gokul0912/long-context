"""Paired 32K retrieval test of packed 2-bit and 3-bit KV versus saved llama.cpp q4_0."""

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer

from analyze import mcnemar
from kv_compress import answer, build, load_model, retrieval_questions, score

LENGTH = 32768
GROUP = 32
RESIDUAL = 128


def pack(tensor, bits, group_size):
    """Quantize groups on the last axis. Store eight codes in 2 or 3 bytes."""
    groups = tensor.unflatten(-1, (-1, group_size)).float()
    minimum = groups.amin(dim=-1, keepdim=True)
    levels = (1 << bits) - 1
    scale = (groups.amax(dim=-1, keepdim=True) - minimum) / levels
    scale.masked_fill_(scale == 0, 1)
    groups.sub_(minimum).div_(scale).round_().clamp_(0, levels)

    code_shifts = bits * torch.arange(8, device=tensor.device, dtype=torch.int32)
    codes = groups.to(torch.int32).unflatten(-1, (-1, 8))
    words = (codes << code_shifts).sum(dim=-1, dtype=torch.int32)
    byte_shifts = 8 * torch.arange(bits, device=tensor.device, dtype=torch.int32)
    packed = (words.unsqueeze(-1) >> byte_shifts).to(torch.uint8)
    return packed, minimum.to(tensor.dtype), scale.to(tensor.dtype)


def unpack(block, bits):
    packed, minimum, scale = block
    byte_shifts = 8 * torch.arange(bits, device=packed.device, dtype=torch.int32)
    words = (packed.to(torch.int32) << byte_shifts).sum(dim=-1, dtype=torch.int32)
    code_shifts = bits * torch.arange(8, device=packed.device, dtype=torch.int32)
    codes = ((words.unsqueeze(-1) >> code_shifts) & ((1 << bits) - 1)).flatten(-2)
    return codes.to(scale.dtype).mul_(scale).add_(minimum).flatten(-2)


class PackedPrefixLayer(DynamicLayer):
    """Pack the prefilled passage once and keep the short trailing region in bf16."""

    def __init__(self, bits, group_size):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.prefix_length = 0

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.prefix_length = (key_states.shape[-2] - RESIDUAL) // self.group_size * self.group_size
            split = self.prefix_length
            # Key groups span tokens within a channel. Value groups span channels within a token.
            self.packed_keys = pack(key_states[..., :split, :].transpose(-1, -2), self.bits, self.group_size)
            self.packed_values = pack(value_states[..., :split, :], self.bits, self.group_size)
            self.keys = key_states[..., split:, :].clone()
            self.values = value_states[..., split:, :].clone()
            return key_states, value_states

        keys, values = super().update(key_states, value_states, cache_kwargs)
        return (
            torch.cat((unpack(self.packed_keys, self.bits).transpose(-1, -2), keys), dim=-2),
            torch.cat((unpack(self.packed_values, self.bits), values), dim=-2),
        )

    def get_seq_length(self):
        return self.prefix_length + super().get_seq_length()

    def storage_bytes(self):
        tensors = (*self.packed_keys, *self.packed_values, self.keys, self.values)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def report(rows, bits):
    for metric in ("contains", "exact"):
        paired = [(row[metric], row[f"q4_0_{metric}"]) for row in rows]
        lowbit_only = sum(low and not ref for low, ref in paired)
        q4_only = sum(ref and not low for low, ref in paired)
        lowbit_hits = sum(low for low, _ in paired)
        q4_hits = sum(ref for _, ref in paired)
        count = len(paired)
        print(f"{bits}-bit {metric}: {lowbit_hits}/{count} vs q4_0 {q4_hits}/{count}; "
              f"unique hits {lowbit_only} vs {q4_only}, McNemar p={mcnemar(lowbit_only, q4_only):.3g}",
              flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results folder")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", type=int, choices=range(1, 13), default=12)
    selection.add_argument("--case-ids", type=int, nargs="+", choices=range(12),
                           help="zero-based case IDs from the original 12-prompt run")
    parser.add_argument("--bits", type=int, nargs="+", choices=(2, 3), default=(2, 3))
    parser.add_argument("--group-size", type=int, choices=(32, 64), default=GROUP)
    parser.add_argument("--verify-only", action="store_true", help="verify prompt hashes without loading the model")
    args = parser.parse_args()
    case_ids = set(args.case_ids if args.case_ids is not None else range(args.cases))

    model_path = root.parent / "models" / "Llama-3.2-3B-Instruct"
    dataset = root / "assets" / "squad-dev-v1.1.json"
    baseline_path = root / "results" / "llama-retrieval-32k-b" / "retrieval.csv"
    with baseline_path.open(newline="", encoding="utf-8") as handle:
        baseline = {int(row["case"]): row for row in csv.DictReader(handle)
                    if row["kv"] == "q4_0" and int(row["context"]) == LENGTH}
    articles = json.loads(dataset.read_text(encoding="utf-8"))["data"]
    selected, distractors = retrieval_questions(articles, 48)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [prompt for prompt in build(tokenizer, selected[:max(case_ids) + 1], distractors, LENGTH)
               if prompt[0] in case_ids]
    for case, qa, _, _, _, fingerprint in prompts:
        ref = baseline.get(case)
        if ref is None or ref["prompt_sha256"] != fingerprint or ref["squad_id"] != qa["id"]:
            raise ValueError(f"Missing or mismatched q4_0 baseline for case {case}")
    print(f"Verified cases {', '.join(str(prompt[0]) for prompt in prompts)} against q4_0 "
          f"prompt hashes at {LENGTH} tokens.", flush=True)
    if args.verify_only:
        return

    args.out.mkdir(parents=True, exist_ok=False)
    model = load_model(model_path)
    fields = ("bits", "group_size", "case", "squad_id", "context", "evidence_fraction", "prompt_sha256",
              "gold", "answer", "exact", "contains", "f1", "answer_words",
              "q4_0_answer", "q4_0_exact", "q4_0_contains", "kv_mib", "peak_mib", "prefill_seconds")
    with (args.out / "lowbit.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for bits in args.bits:
            rows = []
            for case, qa, fraction, context, question, fingerprint in prompts:
                layers = [PackedPrefixLayer(bits, args.group_size) for _ in model.model.layers]
                cache = Cache(layers=layers)
                try:
                    text, kept, prefill, peak = answer(model, tokenizer, context, question, None, cache)
                except torch.OutOfMemoryError as error:
                    raise SystemExit(f"CUDA out of memory on {bits}-bit case {case}. "
                                     f"Completed rows are saved in {handle.name}. {error}") from None
                if kept != len(context):
                    raise RuntimeError(f"Packed cache kept {kept} of {len(context)} passage tokens")
                kv_mib = sum(layer.storage_bytes() for layer in layers) / 2**20
                del cache, layers
                torch.cuda.empty_cache()
                gold = [item["text"] for item in qa["answers"]]
                ref = baseline[case]
                row = dict(bits=bits, group_size=args.group_size, case=case, squad_id=qa["id"], context=LENGTH,
                           evidence_fraction=fraction, prompt_sha256=fingerprint, gold=json.dumps(gold),
                           answer=text, **score(text, gold), q4_0_answer=ref["answer"],
                           q4_0_exact=ref["exact"] == "True", q4_0_contains=ref["contains"] == "True",
                           kv_mib=round(kv_mib, 1), peak_mib=peak, prefill_seconds=round(prefill, 1))
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"{bits}-bit case {case}: contains={row['contains']} vs q4_0={row['q4_0_contains']}; "
                      f"KV {kv_mib:.1f} MiB, prefill {prefill:.1f}s", flush=True)
            report(rows, bits)


if __name__ == "__main__":
    main()
