"""Measure single-slot context capacity and paired retrieval on llama-server."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request


GPU_QUERY = "--query-gpu=memory.used,memory.total"
GPU_FORMAT = "--format=csv,noheader,nounits"
HTTP = build_opener(ProxyHandler({}))
DECODE = 32
SERVER_MARGIN = 2
STEP = 4096
CONTEXT_LIMIT = 262144
# Chat markup around one user turn: (text before the user message, text after it).
TEMPLATES = {
    "qwen": ("<|im_start|>user\n", "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    "llama3": ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
}


def api(port, path, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(f"http://127.0.0.1:{port}{path}", data,
                      {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=timeout) as response:
        return json.load(response)


def memory_rows(path):
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if re.fullmatch(r"\s*\d+,\s*\d+\s*", line):
            rows.append(tuple(map(int, line.split(","))))
    return rows


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextlib.contextmanager
def server(args, name, context, kv):
    log = args.out / f"{name}.log"
    monitor = args.out / f"{name}.vram.csv"
    process_monitor = args.out / f"{name}.process-vram.csv"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    env["PATH"] = str(args.cuda) + os.pathsep + env["PATH"]
    # Ask CUDA to remain in local video memory on drivers that support this setting.
    env["CUDA_DISABLE_GPU_MEMORY_FALLBACK"] = "1"
    command = [
        str(args.server), "-m", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "-c", str(context), "-dev", "CUDA0",
        "-ngl", str(getattr(args, "gpu_layers", 999)),
        "-np", "1", "-fit", "off", "-fa", "on", "-b", "512", "-ub", "512",
        "-ctk", getattr(args, "retrieval_key_cache", None) or kv, "-ctv", kv,
        "--no-context-shift", "--cache-ram", "0", "--verbose",
    ]
    (args.out / f"{name}.command.json").write_text(json.dumps(command, indent=2))
    flags = subprocess.CREATE_NO_WINDOW
    with log.open("wb") as output, monitor.open("wb") as samples:
        telemetry = subprocess.Popen(["nvidia-smi", "-i", "0", GPU_QUERY, GPU_FORMAT,
                                      "-lms", "200"], stdout=samples,
                                     stderr=subprocess.STDOUT, creationflags=flags)
        try:
            deadline = time.monotonic() + 10
            while not memory_rows(monitor) and time.monotonic() < deadline:
                time.sleep(.1)
            rows = memory_rows(monitor)
            if not rows:
                raise RuntimeError("GPU telemetry did not start")
            baseline, total = rows[-1]
            process = subprocess.Popen(command, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, creationflags=flags)
            try:
                deadline = time.monotonic() + 75
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        if api(port, "/health", timeout=2).get("status") == "ok":
                            break
                    except OSError:
                        pass
                    time.sleep(.25)
                else:
                    raise RuntimeError(f"server did not become ready (exit {process.poll()})")
                settings = log.read_text(errors="replace")
                offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", settings)
                if not offload:
                    raise RuntimeError("CUDA layer placement was not confirmed")
                placed, available = map(int, offload.groups())
                expected = min(getattr(args, "gpu_layers", 999), available)
                if placed != expected:
                    raise RuntimeError(f"expected {expected}/{available} layers on CUDA, got {placed}/{available}")
                props = api(port, "/props")
                if props["default_generation_settings"]["n_ctx"] != context:
                    raise RuntimeError(f"server did not configure {context} tokens")
                # WDDM can page CUDA buffers through system RAM even with full layer offload.
                # Get-Counter can stop with CounterApiError partway through a long group, so
                # restart it after any error. Non-numeric lines are ignored by memory_rows.
                counter_script = rf"""
$ErrorActionPreference = 'Stop'
while ($true) {{
    try {{
        Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -Continuous |
            ForEach-Object {{
                $samples = $_.CounterSamples | Where-Object InstanceName -Like 'pid_{process.pid}_*'
                if ($samples) {{
                    $dedicated = ($samples | Where-Object Path -Like '*\dedicated usage' |
                        Measure-Object CookedValue -Sum).Sum
                    $shared = ($samples | Where-Object Path -Like '*\shared usage' |
                        Measure-Object CookedValue -Sum).Sum
                    '{{0}}, {{1}}' -f [math]::Ceiling($dedicated / 1MB), [math]::Ceiling($shared / 1MB)
                }}
            }}
    }} catch {{
        '# counter restarted after: ' + $_.Exception.Message
        Start-Sleep -Seconds 1
    }}
}}
"""
                with process_monitor.open("wb") as counters:
                    sampler = subprocess.Popen(
                        ["powershell.exe", "-NoProfile", "-Command", counter_script],
                        stdout=counters, stderr=subprocess.STDOUT, creationflags=flags,
                    )
                    try:
                        allow_missing = getattr(args, "allow_missing_process_telemetry", False)
                        deadline = time.monotonic() + (5 if allow_missing else 15)
                        while not memory_rows(process_monitor) and time.monotonic() < deadline:
                            if sampler.poll() is not None:
                                break
                            time.sleep(.2)
                        if not memory_rows(process_monitor):
                            if not allow_missing:
                                raise RuntimeError("Windows process GPU memory counters unavailable")
                            stop(sampler)
                            print("Windows process counters unavailable. Continuing with device telemetry "
                                  "for this retrieval test.", flush=True)
                        yield port, baseline, total, log, monitor
                        time.sleep(1.1)
                    finally:
                        stop(sampler)
            finally:
                stop(process)
        finally:
            stop(telemetry)


def tokenize(port, content, special=False):
    return api(port, "/tokenize", {"content": content, "add_special": False,
                                  "parse_special": special})["tokens"]


def complete(port, tokens, predict, force=False, schema=None, timeout=None):
    request = {
        "prompt": tokens, "n_predict": predict, "temperature": 0, "seed": 123,
        "cache_prompt": False, "ignore_eos": force,
    }
    if schema is not None:
        request["json_schema"] = schema
    # Healthy prefill here runs at roughly 900-1,400 tokens per second. Allow 25 tokens per
    # second, so a slowdown such as WDDM paging makes a run slower instead of ending it.
    result = api(port, "/completion", request, timeout=timeout or max(600, len(tokens) / 25))
    timings = result["timings"]
    if result.get("truncated") or timings["prompt_n"] != len(tokens) or timings["cache_n"]:
        raise RuntimeError(f"expected {len(tokens)} uncached prompt tokens, got {timings}")
    if force and timings["predicted_n"] != predict:
        raise RuntimeError(f"decode ended before {predict} tokens")
    return result


def check_speed(args, speeds, result, **where):
    """Record a slow_prefill event when a prompt runs at under half the group's median
    prefill speed so far. Accuracy is unaffected; timings and memory figures are suspect."""
    speed = result["timings"]["prompt_per_second"]
    if len(speeds) >= 3:
        typical = sorted(speeds)[len(speeds) // 2]
        if speed < typical / 2:
            record(args, {"phase": "slow_prefill", **where, "tokens_per_second": round(speed, 1),
                          "group_median_tokens_per_second": round(typical, 1)})
    speeds.append(speed)


def allocations(log):
    buffers = re.findall(r"CUDA0\s+(\w+) buffer size\s*=\s*([\d.]+) MiB",
                         log.read_text(errors="replace"))
    return {name: float(size) for name, size in buffers}


def record(args, row):
    print(json.dumps(row), flush=True)
    with (args.out / "events.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")


def capacity_probe(args, corpus, kv, context, infer=False):
    phase = "full" if infer else "startup"
    name = f"{phase}-{kv}-{context}"
    row = {"phase": phase, "kv": kv, "context": context}
    monitor = args.out / f"{name}.vram.csv"
    log = args.out / f"{name}.log"
    try:
        with server(args, name, context, kv) as (port, baseline, total, log, monitor):
            row.update(baseline_mib=baseline, total_mib=total)
            buffers = allocations(log)
            if not {"model", "KV", "compute"}.issubset(buffers):
                raise RuntimeError("required CUDA buffer allocations missing")
            row["buffers_mib"] = buffers
            if baseline + sum(buffers.values()) + args.reserve > total:
                raise RuntimeError("CUDA buffers plus baseline exceed dedicated VRAM budget")
            block = tokenize(port, corpus if infer else corpus[:8192])
            if infer:
                target = context - DECODE - SERVER_MARGIN
                tokens = (block * ((target + len(block) - 1) // len(block)))[:target]
                result = complete(port, tokens, DECODE, force=True)
                row["timings"] = result["timings"]
            else:
                complete(port, block[:512], 4, force=True)
            row["status"] = "pass"
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        row.update(status="fail", reason=str(error))
    samples = memory_rows(monitor)
    row["peak_device_mib"] = max((used for used, _ in samples), default=None)
    row["vram_samples"] = len(samples)
    process_samples = memory_rows(args.out / f"{name}.process-vram.csv") if (
        args.out / f"{name}.process-vram.csv").exists() else []
    row["peak_process_dedicated_mib"] = max((d for d, _ in process_samples), default=None)
    row["peak_process_shared_mib"] = max((s for _, s in process_samples), default=None)
    # The low-pressure probes showed 118 MiB of base shared usage plus 1 MiB
    # per 1,024 context tokens. Leave headroom above that staging-memory trend.
    row["shared_limit_mib"] = args.shared_base + context / 1024
    if row["status"] == "pass" and row["peak_process_shared_mib"] > row["shared_limit_mib"]:
        row.update(status="fail", reason="process exceeded WDDM shared memory allowance")
    if row["status"] == "pass" and row["peak_device_mib"] + args.reserve > row["total_mib"]:
        row.update(status="fail", reason="sampled GPU peak exceeded reserved VRAM budget")
    record(args, row)
    return row["status"] == "pass"


def find_capacity(args, corpus, kv):
    low, high = 0, args.context_limit // STEP + 1
    while high - low > 1:
        middle = (low + high) // 2
        if capacity_probe(args, corpus, kv, middle * STEP):
            low = middle
        else:
            high = middle
    while low and not capacity_probe(args, corpus, kv, low * STEP, infer=True):
        low -= 1
    if not low:
        raise RuntimeError(f"{kv} has no validated capacity")
    record(args, {"phase": "capacity", "kv": kv, "context": low * STEP,
                  "startup_upper_bound_exclusive": high * STEP,
                  "model_context_limit": args.context_limit})
    return low * STEP


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def answer_tokens(text):
    """SQuAD-style normalization: case, punctuation and English articles removed."""
    return [word for word in re.findall(r"\w+", text.casefold()) if word not in ("a", "an", "the")]


def token_f1(answer, gold):
    predicted, reference = answer_tokens(answer), answer_tokens(gold)
    common = sum(min(predicted.count(w), reference.count(w)) for w in set(predicted))
    if not common:
        return 0.0
    precision, recall = common / len(predicted), common / len(reference)
    return 2 * precision * recall / (precision + recall)


def contains(answer, gold):
    """True when every token of the gold answer appears, in order and adjacent, in the answer."""
    predicted, reference = answer_tokens(answer), answer_tokens(gold)
    width = len(reference)
    return bool(width) and any(predicted[i:i + width] == reference
                               for i in range(len(predicted) - width + 1))


def text_has_answer(text, gold):
    """True when any gold answer appears as whole words anywhere in text."""
    words = " " + " ".join(answer_tokens(text)) + " "
    return any(f" {' '.join(answer_tokens(g))} " in words for g in gold if answer_tokens(g))


def score(answer, gold):
    """Best match over every annotated answer: exact, gold-contained-in-answer, and token F1."""
    return {"exact": any(answer_tokens(answer) == answer_tokens(g) for g in gold),
            "contains": any(contains(answer, g) for g in gold),
            "f1": round(max(token_f1(answer, g) for g in gold), 4),
            "answer_words": len(answer_tokens(answer))}


def retrieval_corpus(articles):
    rng = random.Random(4905)
    paragraphs = [(i, paragraph) for i, article in enumerate(articles)
                  for paragraph in article["paragraphs"]]
    selected = []
    for index in rng.sample(range(len(articles)), 6):
        candidates = [p for i, p in paragraphs if i == index]
        choices = [(p, q) for p in candidates for q in p["qas"]
                   if len(normalize(q["answers"][0]["text"]).split()) in range(1, 7)]
        selected.append((index, *rng.choice(choices)))
    source_ids = {item[0] for item in selected}
    distractors = "\n\n".join(p["context"] for i, p in paragraphs if i not in source_ids)
    return selected, distractors


def retrieval_questions(articles, count, source_articles=12, seed=4905):
    """Pick count short-answer questions, at most one per paragraph, spread evenly over
    source_articles articles. Every other article becomes distractor text, so no
    distractor passage shares a topic with any question."""
    rng = random.Random(seed)
    pools = []
    for index in sorted(rng.sample(range(len(articles)), source_articles)):
        pool = []
        for paragraph in articles[index]["paragraphs"]:
            choices = [q for q in paragraph["qas"]
                       if len(normalize(q["answers"][0]["text"]).split()) in range(1, 7)]
            if choices:
                pool.append((index, paragraph, rng.choice(choices)))
        rng.shuffle(pool)
        pools.append(pool)
    per_article = -(-count // source_articles)
    if any(len(pool) < per_article for pool in pools):
        raise ValueError(f"an article has fewer than {per_article} usable paragraphs")
    selected = [pool[depth] for depth in range(per_article) for pool in pools][:count]
    rng.shuffle(selected)  # evidence position follows case order, so mix articles first
    source_ids = {item[0] for item in selected}
    distractors = "\n\n".join(p["context"] for i, article in enumerate(articles)
                              if i not in source_ids for p in article["paragraphs"])
    return selected, distractors


def retrieval_summary(rows):
    """Per kv/length/position scores, plus agreement with f16 on the same prompts."""
    groups = {}
    for row in rows:
        for position in (POSITION_NAMES[row["evidence_fraction"]], "all"):
            groups.setdefault((row["kv"], row["context"], position), []).append(row)
    f16 = {(r["context"], r["case"]): r for r in rows if r["kv"] == "f16"}
    summary = []
    for (kv, context, position), group in sorted(groups.items(), key=lambda item: (
            item[0][1], item[0][0], ("start", "middle", "end", "all").index(item[0][2]))):
        pairs = [(r, f16[(context, r["case"])]) for r in group if (context, r["case"]) in f16]
        summary.append({
            "kv": kv, "context": context, "position": position, "questions": len(group),
            "exact": sum(r["exact"] for r in group),
            "contains": sum(r["contains"] for r in group),
            "mean_f1": round(sum(r["f1"] for r in group) / len(group), 3),
            "same_answer_as_f16": (sum(normalize(r["answer"]) == normalize(f["answer"])
                                       for r, f in pairs) if kv != "f16" and pairs else ""),
            "median_prefill_seconds": round(sorted(r["prefill_seconds"] for r in group)
                                            [len(group) // 2], 2)})
    return summary


def write_retrieval(args, rows):
    fields = ["kv", "context", "case", "squad_id", "question", "evidence_fraction",
              "gold", "answer", "exact", "contains", "f1", "answer_words",
              "gold_in_distractors", "prompt_sha256", "prefill_seconds"]
    with (args.out / "retrieval.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "gold": json.dumps(row["gold"])} for row in rows)
    summary = retrieval_summary(rows)
    with (args.out / "retrieval-summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


POSITION_NAMES = {.1: "start", .5: "middle", .9: "end"}


def load_completed(args, selected, case_ids, plan):
    """Rows of the groups already in retrieval.csv. That file is rewritten only after a
    whole group finishes, so it never holds a partial group."""
    path = args.out / "retrieval.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    rows = []
    for row in saved:
        case = int(row["case"])
        if case not in case_ids or row["squad_id"] != selected[case][2]["id"]:
            raise RuntimeError("saved results use a different question set: "
                               "match --retrieval-cases or use a new --out")
        rows.append({**row, "context": int(row["context"]), "case": case,
                     "evidence_fraction": float(row["evidence_fraction"]),
                     "gold": json.loads(row["gold"]), "exact": row["exact"] == "True",
                     "contains": row["contains"] == "True", "f1": float(row["f1"]),
                     "answer_words": int(row["answer_words"]),
                     # absent from files written before this column existed
                     "gold_in_distractors": {"True": True, "False": False}.get(
                         row.get("gold_in_distractors"), ""),
                     "prefill_seconds": float(row["prefill_seconds"])})
    counts = {}
    for row in rows:
        counts[(row["kv"], row["context"])] = counts.get((row["kv"], row["context"]), 0) + 1
    if any(count != len(case_ids) for count in counts.values()):
        raise RuntimeError("retrieval.csv holds an incomplete group")
    if set(counts) - {(kv, length) for length, kv in plan}:
        raise RuntimeError("retrieval.csv has groups outside this plan: "
                           "resume with the same length options")
    return rows


def retrieval(args, articles, lengths):
    selected, distractors = retrieval_questions(articles, args.retrieval_cases)
    case_ids = sorted(set(args.retrieval_case_ids or range(len(selected))))
    plan = [(length, kv) for length in lengths for kv in args.kv_types]
    plan += [(length, "q8_0") for length in args.q8_extra_lengths]
    case_rows = load_completed(args, selected, case_ids, plan) if args.resume else []
    done = {(row["kv"], row["context"]) for row in case_rows}
    saved_reference = {}
    if args.retrieval_reference:
        with args.retrieval_reference.open(encoding="utf-8", newline="") as handle:
            saved_reference = {(int(row["context"]), int(row["case"])): row
                               for row in csv.DictReader(handle) if row["kv"] == "q4_0"}
        for length, _ in plan:
            for case in case_ids:
                row = saved_reference.get((length, case))
                if not row or row["squad_id"] != selected[case][2]["id"] or not row["prompt_sha256"]:
                    raise RuntimeError(f"Missing or mismatched saved q4_0 prompt for {length} tokens, case {case}")
    reference = {key: row["prompt_sha256"] for key, row in saved_reference.items()}
    for row in case_rows:
        key = (row["context"], row["case"])
        if reference.setdefault(key, row["prompt_sha256"]) != row["prompt_sha256"]:
            raise RuntimeError(f"Saved results disagree on the prompt hash for {key}")
    if args.resume:
        record(args, {"phase": "resume", "completed_groups": sorted(
            f"{kv}-{length}" for kv, length in done)})
    for length, kv in plan:
        if (kv, length) in done:
            continue
        name = f"retrieval-{kv}-{length}"
        with server(args, name, length + 256, kv) as (port, _, _, _, monitor):
            filler = tokenize(port, distractors)
            record(args, {"phase": "retrieval_group", "kv": kv, "context": length,
                          "questions": len(case_ids), "distractor_tokens": len(filler)})
            opening = tokenize(port, TEMPLATES[args.template][0] + "Read the Wikipedia passages below.\n\n", True)
            speeds = []
            for case in case_ids:
                _, paragraph, qa = selected[case]
                evidence = tokenize(port, "\n\n" + paragraph["context"] + "\n\n")
                suffix = tokenize(port,
                    "\n\nAnswer with the shortest exact phrase from the passages. "
                    "Write only the answer.\nQuestion: " + qa["question"] +
                    TEMPLATES[args.template][1], True)
                fraction = (.1, .5, .9)[case % 3]
                padding = length - len(opening) - len(evidence) - len(suffix)
                position = int(padding * fraction)
                if len(filler) < padding:
                    raise RuntimeError("not enough unique Wikipedia distractor tokens")
                # Give each question its own distractor window, wrapping around the pool.
                start = case * 4096 % (len(filler) - padding + 1)
                fill = filler[start:start + padding]
                prompt = opening + fill[:position] + evidence + fill[position:] + suffix
                fingerprint = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                key = (length, case)
                if reference.setdefault(key, fingerprint) != fingerprint:
                    raise RuntimeError(f"{kv} prompt hash mismatch at {length} tokens, case {case}")
                if args.retrieval_reference:
                    print(f"{kv} case {case}: verified {length}-token prompt against saved q4_0 hash",
                          flush=True)
                result = complete(port, prompt, DECODE, timeout=args.retrieval_timeout)
                check_speed(args, speeds, result, kv=kv, context=length, case=case)
                answer = result["content"].strip()
                gold = [item["text"] for item in qa["answers"]]
                window = api(port, "/detokenize", {"tokens": fill})["content"]
                row = {"phase": "retrieval", "kv": kv, "context": length,
                       "case": case, "squad_id": qa["id"], "question": qa["question"],
                       "evidence_fraction": fraction, "prompt_sha256": fingerprint,
                       "gold": gold, "answer": answer, **score(answer, gold),
                       "gold_in_distractors": text_has_answer(window, gold),
                       "prefill_seconds": result["timings"]["prompt_ms"] / 1000,
                       "timings": result["timings"]}
                case_rows.append(row)
                record(args, row)
        process_rows = memory_rows(args.out / f"{name}.process-vram.csv")
        record(args, {"phase": "retrieval_peak", "kv": kv, "context": length,
                      "peak_device_mib": max(used for used, _ in memory_rows(monitor)),
                      "peak_process_dedicated_mib": max((d for d, _ in process_rows), default=None),
                      "peak_process_shared_mib": max((s for _, s in process_rows), default=None)})
        write_retrieval(args, case_rows)  # after every group, so a late failure keeps results
    for row in retrieval_summary(case_rows):
        record(args, {"phase": "retrieval_summary", **row})
    for length in lengths:
        q4 = {row["case"]: row for row in case_rows if row["context"] == length and row["kv"] == "q4_0"}
        turbo = {row["case"]: row for row in case_rows if row["context"] == length and row["kv"] == "turbo3"}
        if q4 and q4.keys() == turbo.keys():
            for metric in ("contains", "exact"):
                record(args, {"phase": "paired_summary", "context": length, "metric": metric,
                              "questions": len(q4), "q4_0_hits": sum(row[metric] for row in q4.values()),
                              "turbo3_hits": sum(row[metric] for row in turbo.values()),
                              "turbo3_lost_hits": [case for case in q4 if q4[case][metric] and not turbo[case][metric]],
                              "turbo3_gained_hits": [case for case in q4 if turbo[case][metric] and not q4[case][metric]]})


CONTROL_FIELDS = ["control", "context", "case", "squad_id", "question", "evidence_fraction",
                  "gold", "answer", "exact", "contains", "f1", "answer_words",
                  "gold_in_distractors", "prompt_sha256", "prefill_seconds"]


def control(args, articles):
    """Ask the retrieval questions without their evidence paragraph.

    closed_book has no passages at all, so a correct answer comes from the model's memory.
    distractors_only is the retrieval prompt at each --control-lengths length with the
    evidence removed, so a correct answer comes from memory or from the distractor text.
    Both use FP16 KV and the same question set as the retrieval stage."""
    selected, distractors = retrieval_questions(articles, args.retrieval_cases)
    rows = []
    plan = [("closed_book", 2048)] + [("distractors_only", n) for n in args.control_lengths]
    for kind, length in plan:
        with server(args, f"control-{kind}-{length}", length + 256, "f16") as (port, *_):
            passages = kind == "distractors_only"
            filler = tokenize(port, distractors) if passages else []
            opening = tokenize(port, TEMPLATES[args.template][0] +
                               ("Read the Wikipedia passages below.\n\n" if passages else ""), True)
            speeds = []
            for case, (_, _, qa) in enumerate(selected):
                suffix = tokenize(port,
                    ("\n\nAnswer with the shortest exact phrase from the passages. " if passages
                     else "Answer with the shortest exact phrase. ") +
                    "Write only the answer.\nQuestion: " + qa["question"] +
                    TEMPLATES[args.template][1], True)
                gold = [item["text"] for item in qa["answers"]]
                leak = ""
                prompt = opening + suffix
                if passages:
                    padding = length - len(opening) - len(suffix)
                    if len(filler) < padding:
                        raise RuntimeError("not enough unique Wikipedia distractor tokens")
                    start = case * 4096 % (len(filler) - padding + 1)  # as in retrieval
                    fill = filler[start:start + padding]
                    prompt = opening + fill + suffix
                    leak = text_has_answer(api(port, "/detokenize", {"tokens": fill})["content"], gold)
                result = complete(port, prompt, DECODE)
                if passages:
                    check_speed(args, speeds, result, control=kind, context=length, case=case)
                answer = result["content"].strip()
                row = {"phase": "control", "control": kind,
                       "context": length if passages else 0, "case": case,
                       "squad_id": qa["id"], "question": qa["question"],
                       "evidence_fraction": (.1, .5, .9)[case % 3], "gold": gold,
                       "answer": answer, **score(answer, gold), "gold_in_distractors": leak,
                       "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                       "prefill_seconds": result["timings"]["prompt_ms"] / 1000}
                rows.append(row)
                record(args, row)
        group = [r for r in rows if r["control"] == kind and (not passages or r["context"] == length)]
        record(args, {"phase": "control_summary", "control": kind, "context": length,
                      "questions": len(group), "exact": sum(r["exact"] for r in group),
                      "contains": sum(r["contains"] for r in group),
                      "gold_in_distractors": sum(r["gold_in_distractors"] is True for r in group)})
        with (args.out / "control.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CONTROL_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({**r, "gold": json.dumps(r["gold"])} for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "cuda", "dataset", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reserve", type=int, default=256)
    parser.add_argument("--gpu-layers", type=int, default=999,
                        help="CUDA layer count for retrieval only; defaults to full offload")
    parser.add_argument("--shared-base", type=int, default=160)
    parser.add_argument("--retrieval-lengths", type=int, nargs="+", default=[16384, 32768])
    parser.add_argument("--q8-extra-lengths", type=int, nargs="*", default=[])
    parser.add_argument("--retrieval-cases", type=int, default=48,
                        help="questions per length; a multiple of 3 balances the positions")
    parser.add_argument("--retrieval-case-ids", type=int, nargs="+",
                        help="zero-based subset from the seeded question set")
    parser.add_argument("--retrieval-reference", type=Path,
                        help="saved q4_0 retrieval.csv whose prompt hashes must match before inference")
    parser.add_argument("--retrieval-key-cache", choices=("f16", "q8_0", "q4_0", "turbo3", "turbo4"),
                        help="override K format for a single retrieval cache configuration")
    parser.add_argument("--retrieval-timeout", type=int, help="per-prompt retrieval deadline in seconds")
    parser.add_argument("--allow-missing-process-telemetry", action="store_true",
                        help="allow retrieval-only runs if Windows per-process counters are unavailable")
    parser.add_argument("--stage", choices=("all", "capacity", "retrieval", "control"),
                        default="all", help="control asks the questions without their evidence")
    parser.add_argument("--control-lengths", type=int, nargs="*", default=[32768],
                        help="distractors-only control lengths, besides the closed-book prompt")
    parser.add_argument("--kv-types", nargs="+", default=["f16", "q8_0"],
                        choices=("f16", "q8_0", "q4_0", "turbo3", "turbo2"), help="KV cache formats to test")
    parser.add_argument("--context-limit", type=int, default=CONTEXT_LIMIT,
                        help="largest context to probe; use the model's trained length")
    parser.add_argument("--template", choices=sorted(TEMPLATES), default="qwen",
                        help="chat markup for retrieval and control prompts")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped retrieval run in the same --out directory, "
                             "skipping the groups it finished; repeat the original options")
    args = parser.parse_args()
    if args.resume and args.stage != "retrieval":
        parser.error("--resume works only with --stage retrieval")
    if args.gpu_layers != 999 and (args.stage != "retrieval" or args.gpu_layers < 1):
        parser.error("partial CUDA offload requires --stage retrieval and at least one GPU layer")
    if args.retrieval_timeout is not None and args.retrieval_timeout <= 0:
        parser.error("--retrieval-timeout must be positive")
    if args.retrieval_key_cache and (args.stage != "retrieval" or len(args.kv_types) != 1
                                     or args.q8_extra_lengths or args.resume):
        parser.error("--retrieval-key-cache requires one retrieval cache configuration in a new run")
    if args.allow_missing_process_telemetry and args.stage != "retrieval":
        parser.error("--allow-missing-process-telemetry works only with --stage retrieval")
    requested_lengths = args.retrieval_lengths + args.q8_extra_lengths
    if any(n < 2048 or n + 256 > args.context_limit for n in args.control_lengths):
        parser.error("control length must be between 2048 and the model limit less 256 tokens")
    if any(length < 2048 or length + 256 > args.context_limit for length in requested_lengths):
        parser.error("retrieval length must be between 2048 and the model limit less 256 tokens")
    if args.retrieval_cases < 3 or args.retrieval_cases % 3:
        parser.error("--retrieval-cases must be a positive multiple of 3")
    if args.retrieval_case_ids and any(case not in range(args.retrieval_cases) for case in args.retrieval_case_ids):
        parser.error("--retrieval-case-ids must be within the selected question set")
    if len(set(requested_lengths)) != len(requested_lengths):
        parser.error("retrieval lengths must be unique across both options")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    articles = json.loads(args.dataset.read_text(encoding="utf-8"))["data"]
    corpus = "\n\n".join(p["context"] for a in articles[:4] for p in a["paragraphs"])
    if args.stage in ("all", "capacity"):
        for kv in args.kv_types:
            find_capacity(args, corpus, kv)
    if args.stage in ("all", "retrieval"):
        retrieval(args, articles, args.retrieval_lengths)
    if args.stage == "control":
        control(args, articles)


if __name__ == "__main__":
    main()
