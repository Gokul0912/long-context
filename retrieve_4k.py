"""Screen keyword retrieval from long sources with a 4K input cap."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import random
from time import perf_counter

from context_study import (
    DECODE, TEMPLATES, api, complete, record, retrieval_questions, score, server,
    text_has_answer, tokenize,
)


CASES = (1, 4, 8, 11)
SOURCE_TOKENS = 32768
INPUT_LIMIT = 4096
CHUNK_SIZE = 384
STRIDE = 320
TOPICAL_BUDGET = 4096
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L2-v2"
CROSS_REVISION = "1b5cd67b15209f24824c50370e0397743aa9b787"
CROSS_SHORTLIST = 24
ANSWER_INSTRUCTION = "\n\nAnswer with the shortest exact phrase from the passages. "
PRECISION_GUIDANCE = ("Match the requested answer type and qualifiers. For a highest or "
                      "lowest value, look for a stated extreme rather than an average, "
                      "range, or difference. ")


def fingerprint(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def terms(text):
    return set(re.findall(r"\b\w+\b", text.casefold()))


def topical_distractors(port, article, evidence, question, gold, separator):
    query = terms(question)
    candidates = []
    for paragraph in article["paragraphs"]:
        passage = paragraph["context"]
        if passage != evidence and not text_has_answer(passage, gold):
            candidates.append((len(query & terms(passage)), passage))
    candidates.sort(key=lambda item: -item[0])
    packed = []
    count = 0
    for _, passage in candidates:
        tokens = (separator if packed else []) + tokenize(port, passage)
        if len(packed) + len(tokens) <= TOPICAL_BUDGET:
            packed.extend(tokens)
            count += 1
    if not packed or text_has_answer(api(port, "/detokenize", {"tokens": packed})["content"], gold):
        raise RuntimeError("Expected same-article distractors without a gold answer phrase")
    return packed, count


def build_index(port, source):
    chunks = []
    frequencies = Counter()
    texts = {}
    for start in range(0, len(source), STRIDE):
        tokens = source[start:start + CHUNK_SIZE]
        text = api(port, "/detokenize", {"tokens": tokens})["content"]
        texts[start] = text
        words = Counter(re.findall(r"\b\w+\b", text.casefold()))
        frequencies.update(words.keys())
        chunks.append((start, tokens, words))
    mean_length = sum(words.total() for _, _, words in chunks) / len(chunks)
    return chunks, frequencies, mean_length, texts


def retrieve(port, source, question, budget, separator, ranker, shortlist_size=0, index=None,
             rerank=None):
    if index is None:
        index = build_index(port, source)
    chunks, frequencies, mean_length, texts = index
    query = terms(question)

    def rank(chunk):
        words = chunk[2]
        matches = sorted(words.keys() & query)
        if ranker in ("bm25", "bm25-first"):
            normalization = 1.2 * (0.25 + 0.75 * words.total() / mean_length)
            return sum(
                math.log1p((len(chunks) - frequencies[word] + 0.5) / (frequencies[word] + 0.5))
                * (words[word] * 2.2) / (words[word] + normalization)
                for word in matches
            )
        return sum(math.log((len(chunks) + 1) / (frequencies[word] + 1)) for word in matches)

    ranked = sorted(chunks, key=rank, reverse=True)
    if rerank is not None:
        candidates = ranked[:CROSS_SHORTLIST]
        scores = rerank(question, [texts[start] for start, _, _ in candidates])
        ranked = [chunk for _, chunk in sorted(zip(scores, candidates), key=lambda pair: pair[0],
                                               reverse=True)]
    if shortlist_size:
        return [(start, start + len(tokens)) for start, tokens, _ in ranked[:shortlist_size]]
    selected = []
    for start, tokens, _ in ranked:
        cost = len(tokens) + (len(separator) if selected else 0)
        if cost <= budget:
            selected.append((start, tokens))
            budget -= cost
    # Merge overlaps before choosing the order of the resulting passages.
    spans = []
    for start, tokens in sorted(selected):
        end = start + len(tokens)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    if ranker == "bm25-first":
        # Each merged passage inherits its best constituent chunk rank.
        ranks = {start: index for index, (start, _, _) in enumerate(ranked)}
        spans.sort(key=lambda span: min(ranks[start] for start, _ in selected
                                        if span[0] <= start < span[1]))
    packed = []
    for start, end in spans:
        if packed:
            packed.extend(separator)
        packed.extend(source[start:end])
    return packed, spans


def load_cross_encoder(cache_dir):
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    try:
        checkpoint = snapshot_download(CROSS_ENCODER, revision=CROSS_REVISION,
                                       cache_dir=cache_dir, local_files_only=True)
        if not (Path(checkpoint) / "model.safetensors").is_file():
            raise LocalEntryNotFoundError("MiniLM weights are missing from the cached snapshot")
    except LocalEntryNotFoundError:
        checkpoint = snapshot_download(
            CROSS_ENCODER, revision=CROSS_REVISION, cache_dir=cache_dir,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                            "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True).to("cpu").eval()

    def rerank(question, passages):
        scores = []
        with torch.inference_mode():
            for start in range(0, len(passages), 8):
                batch = passages[start:start + 8]
                features = tokenizer([question] * len(batch), batch, padding=True,
                                     truncation="only_second", max_length=512, return_tensors="pt")
                scores.extend(model(**features).logits[:, 0].tolist())
        return scores

    return rerank


def semantic_top_passage(port, source, question, separator):
    candidates = retrieve(port, source, question, 0, separator, "bm25", shortlist_size=24)
    opening, closing = TEMPLATES["llama3"]
    instruction = tokenize(
        port, opening + "Select the passage that most directly answers the question. "
        "Prefer a passage that explicitly supports the requested answer. "
        "Reply with only the passage number.\nQuestion: " + question + "\n", True)
    ending = tokenize(port, closing, True)

    def choose(group):
        prompt = instruction.copy()
        for number, (start, end) in enumerate(group, 1):
            prompt.extend(tokenize(port, f"\n\nPassage {number}:\n"))
            prompt.extend(source[start:end])
        prompt.extend(ending)
        if len(prompt) > INPUT_LIMIT:
            raise RuntimeError("Reranking prompt exceeded the 4K cap")
        result = complete(port, prompt, 8, timeout=60)["content"].strip()
        pick = re.fullmatch(r"(?:Passage\s+)?(\d+)\.?", result, flags=re.IGNORECASE)
        if not pick or not 1 <= int(pick[1]) <= len(group):
            raise RuntimeError(f"Unexpected passage choice: {result!r}")
        return group[int(pick[1]) - 1]

    finalists = [choose(candidates[i:i + 8]) for i in range(0, len(candidates), 8)]
    start, end = choose(finalists)
    return source[start:end], [(start, end)]


def held_out_questions(articles, excluded, seed=64112):
    rng = random.Random(seed)
    article_ids = sorted(set(range(len(articles))) - excluded)
    rng.shuffle(article_ids)
    chosen = []
    for article_id in article_ids:
        paragraphs = articles[article_id]["paragraphs"]
        candidates = []
        for paragraph in paragraphs:
            for qa in paragraph["qas"]:
                gold = [item["text"] for item in qa["answers"]]
                if 1 <= len(gold[0].split()) <= 6 and sum(
                    other is not paragraph and not text_has_answer(other["context"], gold)
                    for other in paragraphs
                ) >= 5:
                    candidates.append((article_id, paragraph, qa))
        if candidates:
            chosen.append(rng.choice(candidates))
        if len(chosen) == 8:
            return chosen
    raise RuntimeError("Need eight eligible held-out articles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "cuda", "model", "dataset", "reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-tokens", type=int, choices=(32768, 112640), default=32768)
    parser.add_argument("--on-topic", action="store_true")
    parser.add_argument("--ranker", choices=("keyword", "bm25"), default="keyword")
    parser.add_argument("--case", type=int, choices=CASES, help="run a single case")
    parser.add_argument("--held-out", action="store_true", help="pair both rankers on eight new articles")
    parser.add_argument("--precision-check", action="store_true",
                        help="try answer-type guidance with BM25 on held-out misses 3 and 5")
    parser.add_argument("--prompt-pair", action="store_true",
                        help="pair both BM25 prompts on eight fresh held-out articles")
    parser.add_argument("--miss-check", action="store_true",
                        help="test targeted retrieval changes on prompt-pair misses 3 and 7")
    parser.add_argument("--evidence-only", action="store_true",
                        help="give prompt-pair misses 3 and 7 only their gold paragraph")
    parser.add_argument("--rank-first", action="store_true",
                        help="try BM25 relevance order on misses before expanding to all eight")
    parser.add_argument("--semantic-top", action="store_true",
                        help="rerank BM25 candidates with the local model and answer from its top passage")
    parser.add_argument("--cache-compare", action="store_true",
                        help="compare building and reusing the same in-memory BM25 index")
    parser.add_argument("--cross-encoder", action="store_true",
                        help="compare cached BM25 with CPU MiniLM reranking on a fresh eight-case set")
    args = parser.parse_args()
    cases = CASES if args.case is None else (args.case,)
    if args.on_topic and args.source_tokens != 112640:
        parser.error("--on-topic requires --source-tokens 112640")
    if args.held_out and (not args.on_topic or args.case is not None):
        parser.error("--held-out requires --on-topic and runs all eight cases")
    if args.precision_check and not args.held_out:
        parser.error("--precision-check requires --held-out")
    if args.prompt_pair and (not args.held_out or args.precision_check):
        parser.error("--prompt-pair requires --held-out and cannot be combined with --precision-check")
    if args.miss_check and not args.prompt_pair:
        parser.error("--miss-check requires --prompt-pair")
    if args.evidence_only and (not args.prompt_pair or args.miss_check):
        parser.error("--evidence-only requires --prompt-pair without --miss-check")
    if args.rank_first and (not args.prompt_pair or args.miss_check or args.evidence_only):
        parser.error("--rank-first requires --prompt-pair and runs its own two-case gate")
    if args.semantic_top and (not args.prompt_pair or args.rank_first or args.miss_check or args.evidence_only):
        parser.error("--semantic-top requires --prompt-pair and runs its own two-case gate")
    if args.cache_compare and (not args.prompt_pair or any(
            (args.rank_first, args.semantic_top, args.miss_check, args.evidence_only))):
        parser.error("--cache-compare requires the full --prompt-pair case set")
    if args.cross_encoder and (not args.held_out or args.prompt_pair or args.precision_check):
        parser.error("--cross-encoder requires --held-out without other comparison modes")
    args.allow_missing_process_telemetry = True
    articles = json.loads(args.dataset.read_text(encoding="utf-8"))["data"]
    selected, distractors = retrieval_questions(articles, 48)
    with args.reference.open(encoding="utf-8", newline="") as handle:
        baseline = {int(row["case"]): row for row in csv.DictReader(handle)
                    if row["context"] == str(SOURCE_TOKENS) and row["kv"] == "q4_0"}
    for case in cases:
        row = baseline.get(case)
        if not row or row["squad_id"] != selected[case][2]["id"] or row["contains"] != "True":
            raise RuntimeError(f"Missing verified q4_0 hit for case {case}")
    if args.held_out:
        excluded = {item[0] for item in selected}
        selected = held_out_questions(articles, excluded)
        if args.prompt_pair or args.cross_encoder:
            excluded.update(item[0] for item in selected)
            selected = held_out_questions(articles, excluded, seed=64113)
        if args.cross_encoder:
            selected = held_out_questions(articles, excluded | {item[0] for item in selected}, seed=64114)
        cases = (3, 7) if args.miss_check or args.evidence_only else (
            (3, 5) if args.precision_check else tuple(range(len(selected))))
        if args.rank_first or args.semantic_top:
            cases = (3, 7, *(case for case in cases if case not in (3, 7)))
        excluded = {item[0] for item in selected}
        distractors = "\n\n".join(
            paragraph["context"] for i, article in enumerate(articles) if i not in excluded
            for paragraph in article["paragraphs"])

    args.out.mkdir(parents=True)
    if args.held_out:
        manifest = [{"case": case, "article": articles[selected[case][0]]["title"],
                     "squad_id": selected[case][2]["id"]} for case in cases]
        (args.out / "held-out.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.cross_encoder:
        started = perf_counter()
        rerank = load_cross_encoder(args.model.parent / ".hf-cache")
        record(args, {"phase": "reranker_setup", "model": CROSS_ENCODER, "revision": CROSS_REVISION,
                      "device": "cpu", "threads": 4, "seconds": perf_counter() - started})
    rows = []
    with server(args, "indexed-q4_0", INPUT_LIMIT + 256, "q4_0") as (port, _, _, _, _):
        markup_start, markup_end = TEMPLATES["llama3"]
        opening = tokenize(port, markup_start + "Read the Wikipedia passages below.\n\n", True)
        separator = tokenize(port, "\n\n")
        filler = tokenize(port, distractors)
        for case in cases:
            if (args.rank_first or args.semantic_top) and len(rows) == 2:
                passed = all(row["contains"] for row in rows)
                record(args, {"phase": "two_case_gate", "passed": passed})
                if not passed:
                    break
            article_id, paragraph, qa = selected[case]
            gold = [item["text"] for item in qa["answers"]]
            evidence = tokenize(port, "\n\n" + paragraph["context"] + "\n\n")
            question_suffix = "Write only the answer.\nQuestion: " + qa["question"] + markup_end
            suffix = tokenize(port, ANSWER_INSTRUCTION + question_suffix, True)
            fraction = (.1, .5, .9)[case % 3]
            padding = SOURCE_TOKENS - len(opening) - len(evidence) - len(suffix)
            start = case * INPUT_LIMIT
            position = int(padding * fraction)
            historical = filler[start:start + position] + evidence + filler[start + position:start + padding]
            baseline_hash = "" if args.held_out else fingerprint(opening + historical + suffix)
            if not args.held_out and baseline_hash != baseline[case]["prompt_sha256"]:
                raise RuntimeError(f"32K source prompt hash mismatch for case {case}")
            source = historical
            if args.source_tokens != SOURCE_TOKENS:
                padding = args.source_tokens - len(evidence)
                if start + padding > len(filler):
                    raise RuntimeError(f"Not enough distractor tokens for case {case}")
                position = int(padding * fraction)
                source = filler[start:start + position] + evidence + filler[start + position:start + padding]
            topical, topical_count, topical_start = [], 0, 0
            if args.on_topic:
                topical, topical_count = topical_distractors(
                    port, articles[article_id], paragraph["context"], qa["question"], gold, separator)
                # Replace background in place so source length and evidence position stay fixed.
                topical_start = len(source) // 4
                source[topical_start:topical_start + len(topical)] = topical
            source_hash = fingerprint(opening + source + suffix)
            variants = [(ranker, "original", suffix) for ranker in (
                ("keyword", "bm25") if args.held_out else (args.ranker,))]
            prepared = None
            if args.cross_encoder:
                started = perf_counter()
                index = build_index(port, source)
                index_seconds = perf_counter() - started
                methods = (("bm25", None), ("minilm-l2", rerank))
                if case % 2:
                    methods = methods[::-1]
                for name, scorer in methods:
                    started = perf_counter()
                    packed, spans = retrieve(port, source, qa["question"],
                                             INPUT_LIMIT - len(opening) - len(suffix), separator,
                                             "bm25", index=index, rerank=scorer)
                    prepared = (packed, spans, perf_counter() - started)
                    row = evaluate(port, source, qa, gold, opening, suffix, separator,
                                   position, len(evidence), name, prepared)
                    row.pop("spans")
                    row.update(case=case, source_tokens=len(source), source_prompt_sha256=source_hash,
                               index_build_seconds=index_seconds, prompt_variant="original")
                    rows.append(row)
                    record(args, {"phase": "cross_encoder_comparison", **row})
                continue
            if args.cache_compare:
                # Preserve the excerpt budget used by the original arm of the saved prompt pair.
                revised_length = len(tokenize(
                    port, ANSWER_INSTRUCTION + PRECISION_GUIDANCE + question_suffix, True))
                budget = INPUT_LIMIT - len(opening) - max(len(suffix), revised_length)
                started = perf_counter()
                index = build_index(port, source)
                build_seconds = perf_counter() - started
                results = {}
                for state in ("cold", "warm"):
                    started = perf_counter()
                    packed, spans = retrieve(
                        port, source, qa["question"], budget, separator, "bm25", index=index)
                    search_seconds = perf_counter() - started
                    results[state] = (packed, spans, search_seconds)
                if results["cold"][:2] != results["warm"][:2]:
                    raise RuntimeError(f"Cached BM25 changed the retrieved excerpts for case {case}")
                states = ("warm", "cold") if case % 2 else ("cold", "warm")
                paired = []
                for state in states:
                    packed, spans, search_seconds = results[state]
                    indexing = build_seconds if state == "cold" else 0.0
                    row = evaluate(port, source, qa, gold, opening, suffix, separator, position,
                                   len(evidence), "bm25", (packed, spans, indexing + search_seconds))
                    row.pop("spans")
                    row.update(case=case, cache_state=state, source_tokens=len(source),
                               source_prompt_sha256=source_hash, index_build_seconds=indexing,
                               index_search_seconds=search_seconds, prompt_variant="original")
                    paired.append(row)
                for field in ("indexed_prompt_sha256", "answer", "contains", "exact"):
                    if paired[0][field] != paired[1][field]:
                        raise RuntimeError(f"Cache comparison changed {field} for case {case}")
                rows.extend(paired)
                for row in paired:
                    record(args, {"phase": "cache_comparison", **row})
                continue
            if args.semantic_top:
                started = perf_counter()
                packed, spans = semantic_top_passage(port, source, qa["question"], separator)
                prepared = (packed, spans, perf_counter() - started)
                variants = [("semantic-top", "original", suffix)]
            elif args.rank_first:
                variants = [("bm25-first", "original", suffix)]
            elif args.evidence_only:
                prepared = (evidence, [(position, position + len(evidence))], 0.0)
                variants = [("gold-evidence", "original", suffix)]
            elif args.miss_check:
                started = perf_counter()
                query = qa["question"]
                if case == 7:
                    query += " congregation founded established parish continues present name"
                packed, spans = retrieve(port, source, query,
                                         INPUT_LIMIT - len(opening) - len(suffix), separator, "bm25")
                if case == 3:
                    text = api(port, "/detokenize", {"tokens": packed})["content"]
                    sentences = re.split(r"(?<=[.!?])\s+|\n\n", text)
                    query_terms = terms(query)
                    focus = max(sentences, key=lambda sentence: len(terms(sentence) & query_terms))
                    packed = tokenize(port, focus)
                prepared = (packed, spans, perf_counter() - started)
                variants = [("bm25", "original", suffix)]
            elif args.precision_check or args.prompt_pair:
                revised = tokenize(port, ANSWER_INSTRUCTION + PRECISION_GUIDANCE + question_suffix, True)
                variants = [("bm25", "revised", revised)]
                if args.prompt_pair:
                    variants.insert(0, ("bm25", "original", suffix))
                    started = perf_counter()
                    packed, spans = retrieve(port, source, qa["question"], INPUT_LIMIT - len(opening)
                                             - max(len(suffix), len(revised)), separator, "bm25")
                    prepared = (packed, spans, perf_counter() - started)
            if args.held_out and case % 2:
                variants.reverse()
            for ranker, variant, prompt_suffix in variants:
                row = evaluate(port, source, qa, gold, opening, prompt_suffix, separator, position,
                               len(evidence), ranker, prepared)
                if args.miss_check and case == 3:
                    # The spans describe BM25 candidates before sentence focusing.
                    row["full_evidence_retrieved"] = None
                    row["gold_phrase_from_evidence"] = None
                row.update({
                    "case": case, "prompt_variant": variant,
                    "retrieval_variant": "gold-evidence" if args.evidence_only else (
                        ("sentence-focus" if case == 3 else "expanded-query") if args.miss_check else "original"),
                    "source_tokens": len(source), "baseline_prompt_sha256": baseline_hash,
                    "source_prompt_sha256": source_hash, "topical_distractor_paragraphs": topical_count,
                    "topical_distractor_tokens": len(topical),
                    "topical_tokens_retrieved": sum(max(
                        0, min(hi, topical_start + len(topical)) - max(lo, topical_start))
                        for lo, hi in row.pop("spans")),
                    "baseline_prefill_seconds": "" if args.held_out else float(baseline[case]["prefill_seconds"]),
                })
                rows.append(row)
                record(args, {"phase": "indexed_retrieval", **row})
    settings = (args.out / "indexed-q4_0.log").read_text(errors="replace")
    if (not re.search(r"CUDA0\s+KV buffer size", settings)
            or "K (q4_0)" not in settings or "V (q4_0)" not in settings
            or re.search(r"converting K and V to f16|no FlashAttention vector kernel compiled", settings)):
        raise RuntimeError("q4_0 KV placement on CUDA was not confirmed")
    with (args.out / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["ranker"], row["prompt_variant"], row.get("cache_state")), []).append(row)
    for (ranker, variant, cache_state), group in groups.items():
        record(args, {"phase": "summary", "ranker": ranker, "prompt_variant": variant,
                      "cache_state": cache_state,
                      "contains": sum(row["contains"] for row in group),
                      "exact": sum(row["exact"] for row in group), "cases": len(group)})
    print(f"Results: {args.out}")


def evaluate(port, source, qa, gold, opening, suffix, separator, position, evidence_length,
             ranker, prepared=None):
    started = perf_counter()
    if prepared is None:
        packed, spans = retrieve(port, source, qa["question"],
                                 INPUT_LIMIT - len(opening) - len(suffix), separator, ranker)
        retrieval_seconds = perf_counter() - started
    else:
        packed, spans, retrieval_seconds = prepared
    prompt = opening + packed + suffix
    if len(prompt) > INPUT_LIMIT:
        raise RuntimeError(f"Model input exceeded {INPUT_LIMIT} tokens")
    started = perf_counter()
    result = complete(port, prompt, DECODE, timeout=60)
    generation_seconds = perf_counter() - started
    answer = result["content"].strip()
    evidence_end = position + evidence_length
    excerpts = [
        api(port, "/detokenize", {"tokens": source[max(lo, position):min(hi, evidence_end)]})["content"]
        for lo, hi in spans if lo < evidence_end and hi > position
    ]
    return {
        "ranker": ranker, "squad_id": qa["id"], "spans": spans,
        "indexed_prompt_sha256": fingerprint(prompt), "input_tokens": len(prompt),
        "retrieved_tokens_sha256": fingerprint(packed),
        "answer": answer, "gold": gold, **score(answer, gold),
        "full_evidence_retrieved": any(lo <= position and hi >= evidence_end for lo, hi in spans),
        "gold_phrase_retrieved": text_has_answer(
            api(port, "/detokenize", {"tokens": packed})["content"], gold),
        "gold_phrase_from_evidence": any(text_has_answer(excerpt, gold) for excerpt in excerpts),
        "first_passage_gold_from_evidence": bool(
            spans and spans[0][0] < evidence_end and spans[0][1] > position
            and text_has_answer(excerpts[0], gold)),
        "retrieval_seconds": round(retrieval_seconds, 3),
        "prefill_seconds": result["timings"]["prompt_ms"] / 1000,
        "decode_seconds": result["timings"]["predicted_ms"] / 1000,
        "generation_seconds": round(generation_seconds, 3),
        "total_seconds": round(retrieval_seconds + generation_seconds, 3),
    }


if __name__ == "__main__":
    main()
