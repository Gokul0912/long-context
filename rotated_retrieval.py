"""Rotate six Wikipedia evidence passages across three positions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from context_study import (complete, memory_rows, record, retrieval_corpus, score,
                           server, tokenize)


POSITIONS = ("start", "middle", "end")
FRACTIONS = (.1, .5, .9)
SCHEMA = {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 6}


def make_prompt(opening, filler, passages, suffix, length, rotation):
    padding = length - len(opening) - sum(map(len, passages)) - len(suffix)
    if not 0 <= padding <= len(filler):
        raise ValueError(f"cannot make {length} tokens with the available Wikipedia passages")
    prompt = list(opening)
    previous = 0
    placements = {}
    for slot, fraction in enumerate(FRACTIONS):
        offset = int(fraction * padding)
        prompt.extend(filler[previous:offset])
        for case, passage in enumerate(passages):
            if (case % 3 + rotation) % 3 == slot:
                placements[case] = (POSITIONS[slot], len(prompt))
                prompt.extend(passage)
        previous = offset
    prompt.extend(filler[previous:padding])
    prompt.extend(suffix)
    return prompt, placements


def run_group(args, selected, distractors, length, kv, paired):
    name = f"rotation-{kv}-{length}"
    answers = []
    times = []
    with server(args, name, length + 256, kv) as (port, _, _, _, monitor):
        opening = tokenize(port, "<|im_start|>user\nRead the Wikipedia passages below.\n\n", True)
        filler = tokenize(port, distractors)
        passages = [tokenize(port, "\n\n" + passage["context"] + "\n\n")
                    for _, passage, _ in selected]
        questions = "\n".join(f"{i + 1}. {qa['question']}" for i, (_, _, qa) in enumerate(selected))
        suffix = tokenize(port, "\n\nAnswer the six numbered questions with the shortest "
                          "exact phrases from the passages. Return a JSON array with six "
                          "strings in question order.\n" + questions +
                          "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", True)

        for rotation in range(3):
            prompt, placements = make_prompt(opening, filler, passages, suffix, length, rotation)
            fingerprint = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            key = (length, rotation)
            if kv == "f16":
                paired[key] = fingerprint
            elif key in paired and paired[key] != fingerprint:
                raise RuntimeError("paired FP16 and 8-bit prompt tokens differ")
            result = complete(port, prompt, 192, schema=SCHEMA)
            try:
                prediction = json.loads(result["content"])
            except json.JSONDecodeError:
                prediction = None
            valid = (isinstance(prediction, list) and len(prediction) == len(selected)
                     and all(isinstance(answer, str) for answer in prediction))
            seconds = result["timings"]["prompt_ms"] / 1000
            times.append(seconds)
            record(args, {"phase": "prompt", "kv": kv, "context": length, "rotation": rotation,
                          "prompt_sha256": fingerprint, "prefill_seconds": seconds,
                          "valid_response": valid, "response": result["content"],
                          "timings": result["timings"]})
            for case, (_, _, qa) in enumerate(selected):
                position, token_index = placements[case]
                gold = [a["text"] for a in qa["answers"]]
                answer = prediction[case] if valid else ""
                row = {"kv": kv, "context": length, "rotation": rotation, "position": position,
                       "evidence_token_index": token_index, "squad_id": qa["id"],
                       "question": qa["question"], "gold": json.dumps(gold), "answer": answer,
                       **score(answer, gold),
                       "prompt_sha256": fingerprint, "prefill_seconds": seconds}
                answers.append(row)

    device_peak = max(d for d, _ in memory_rows(monitor))
    process_samples = memory_rows(args.out / f"{name}.process-vram.csv")
    summary = []
    for position in POSITIONS:
        rows = [row for row in answers if row["position"] == position]
        if len(rows) != len(selected) or len({row["squad_id"] for row in rows}) != len(selected):
            raise RuntimeError("each question must appear at each position exactly once")
        summary.append({"kv": kv, "context": length, "position": position,
                        "exact": sum(row["exact"] for row in rows),
                        "contains": sum(row["contains"] for row in rows),
                        "mean_f1": round(sum(row["f1"] for row in rows) / len(rows), 3),
                        "questions": len(rows),
                        "median_prefill_seconds": round(median(times), 2),
                        "min_prefill_seconds": round(min(times), 2),
                        "max_prefill_seconds": round(max(times), 2),
                        "peak_server_dedicated_mib": max(d for d, _ in process_samples),
                        "peak_device_mib": device_peak,
                        "peak_server_shared_mib": max(s for _, s in process_samples)})
    for row in summary:
        record(args, {"phase": "position_summary", **row})
    return answers, summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "cuda", "dataset", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    articles = json.loads(args.dataset.read_text(encoding="utf-8"))["data"]
    selected, distractors = retrieval_corpus(articles)
    plan = [(2048, "f16")] if args.smoke else [
        (65536, "f16"), (65536, "q8_0"), (118528, "q8_0")]
    paired = {}
    answer_rows = []
    summary_rows = []
    for length, kv in plan:
        answers, summary = run_group(args, selected, distractors, length, kv, paired)
        answer_rows.extend(answers)
        summary_rows.extend(summary)
        write_csv(args.out / "answers.csv", answer_rows)
        write_csv(args.out / "summary.csv", summary_rows)


if __name__ == "__main__":
    main()
