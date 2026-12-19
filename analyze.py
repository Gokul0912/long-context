"""Turn retrieval.csv files into confidence intervals, paired tests and an HTML report.

Usage: python -B long-context/analyze.py <result dir> [<result dir>...] [--control DIR] [--out DIR]

Several directories can be combined, such as a 2K smoke run and a long run, provided
they used the same question set. Writes analysis.csv, paired.csv and report.html.
--control adds a no-evidence control run (control.csv): the report then shows which
questions the model answers without their evidence, and re-scores the rest.
--include-partial adds groups that stopped before finishing, read from events.jsonl;
the report labels them partial and compares them only on the questions they finished.
"""
import argparse
import csv
import html
import json
import math
import random
from pathlib import Path

POSITIONS = ("start", "middle", "end", "all")
POSITION_OF = {"0.1": "start", "0.5": "middle", "0.9": "end"}
METRICS = ("exact", "contains", "f1")
PARTIAL = {}  # (kv, context) -> (answered, questions) for groups that stopped early


def length_label(kv, context):
    if (kv, context) in PARTIAL:
        done, total = PARTIAL[(kv, context)]
        return f"{tokens(context)} (partial {done}/{total})"
    return tokens(context)


def partial_rows(directory, complete):
    """Answered prompts of groups that never reached retrieval.csv, from events.jsonl.
    A prompt that ran twice (a crashed run and its resume) is kept once, and only if both
    runs saw identical prompt tokens."""
    path = directory / "events.jsonl"
    if not path.exists():
        return []
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:  # a line still being written by a running study
                continue
            if event.get("phase") != "retrieval" or (event["kv"], event["context"]) in complete:
                continue
            key = (event["kv"], event["context"], event["case"])
            if key in found and found[key]["prompt_sha256"] != event["prompt_sha256"]:
                raise SystemExit(f"{path}: case {event['case']} ran twice with different prompts")
            found[key] = event
    return [{"kv": e["kv"], "context": e["context"], "case": e["case"],
             "squad_id": e["squad_id"], "question": e["question"], "answer": e["answer"],
             "gold": json.dumps(e["gold"]), "position": POSITION_OF[str(e["evidence_fraction"])],
             "exact": e["exact"], "contains": e["contains"], "f1": e["f1"],
             "prefill_seconds": e["prefill_seconds"], "leak": e.get("gold_in_distractors") is True}
            for e in found.values()]


def load(directories, include_partial=False):
    """Rows of every group, and {group: answered count} for groups that are partial."""
    rows, sources, partial = [], {}, {}
    for directory in directories:
        path = directory / "retrieval.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        with path.open(encoding="utf-8", newline="") as handle:
            saved = list(csv.DictReader(handle))
        if saved and "exact" not in saved[0]:
            raise SystemExit(f"{path} uses the old single-score format; run rescore.py on it")
        groups = {(row["kv"], int(row["context"])) for row in saved}
        for group in groups:
            if group in sources:
                raise SystemExit(f"{group[0]} at {group[1]} tokens appears in both "
                                 f"{sources[group]} and {directory}")
            sources[group] = directory
        for row in saved:
            rows.append({"kv": row["kv"], "context": int(row["context"]),
                         "case": int(row["case"]), "squad_id": row["squad_id"],
                         "question": row["question"], "answer": row["answer"],
                         "gold": row["gold"],
                         "position": POSITION_OF[row["evidence_fraction"]],
                         "exact": row["exact"] == "True", "contains": row["contains"] == "True",
                         "f1": float(row["f1"]), "prefill_seconds": float(row["prefill_seconds"]),
                         "leak": row.get("gold_in_distractors") == "True"})
        if include_partial:
            extra = partial_rows(directory, groups)
            for group in {(r["kv"], r["context"]) for r in extra}:
                if group in sources:
                    raise SystemExit(f"{group[0]} at {group[1]} tokens appears in both "
                                     f"{sources[group]} and {directory}")
                sources[group] = directory
                partial[group] = sum((r["kv"], r["context"]) == group for r in extra)
            rows.extend(extra)
    questions = {}
    for row in rows:
        if questions.setdefault(row["case"], row["squad_id"]) != row["squad_id"]:
            raise SystemExit("the directories use different question sets and cannot be combined")
    full = {g for g in {(r["kv"], r["context"]) for r in rows} if g not in partial}
    total = max((sum((r["kv"], r["context"]) == g for r in rows) for g in full), default=0)
    return rows, {g: (n, total) for g, n in partial.items() if n < total or not total}


def load_control(directory, rows):
    path = directory / "control.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    with path.open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    questions = {r["case"]: r["squad_id"] for r in rows}
    control = []
    for row in saved:
        case = int(row["case"])
        if case in questions and questions[case] != row["squad_id"]:
            raise SystemExit("the control run used a different question set")
        control.append({"control": row["control"], "context": int(row["context"]), "case": case,
                        "question": row["question"], "gold": row["gold"],
                        "answer": row["answer"], "exact": row["exact"] == "True",
                        "contains": row["contains"] == "True", "f1": float(row["f1"]),
                        "leak": row["gold_in_distractors"] == "True"})
    return control


def control_groups(control):
    groups = {}
    for row in control:
        groups.setdefault((row["control"], row["context"]), []).append(row)
    return sorted(groups.items(), key=lambda item: (item[0][0] != "closed_book", item[0][1]))


def control_findings(control, known, rows):
    lines = []
    for (kind, context), group in control_groups(control):
        where = ("with no passage at all" if kind == "closed_book" else
                 f"from {tokens(context)} of distractor text with the evidence removed")
        lines.append(f"Without the evidence, {where}, the model answered {sum(r['contains'] for r in group)} "
                     f"of {len(group)} questions (exact: {sum(r['exact'] for r in group)}).")
    if known:
        lines.append(f"{len(known)} questions can be answered without their evidence. "
                     f"The second score table leaves them out, so it measures retrieval only.")
    return lines


def leak_findings(rows):
    lines = []
    for context in sorted({r["context"] for r in rows}):
        group = [r for r in rows if r["context"] == context and r["kv"] == min(
            k for k, c in {(x["kv"], x["context"]) for x in rows} if c == context)]
        flagged = [r for r in group if r["leak"]]
        if flagged:
            lines.append(f"At {tokens(context)}, a gold answer string also appears in the distractor text "
                         f"for {len(flagged)} of {len(group)} questions. This is a plain word match, so "
                         f"common answers like numbers count. The distractors-only control shows "
                         f"whether it matters.")
    return lines


def wilson(hits, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_mean(values, draws=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return means[int(.025 * draws)], means[int(.975 * draws) - 1]


def mcnemar(only_first, only_second):
    """Exact two-sided McNemar test on the discordant pairs."""
    n = only_first + only_second
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def scores(rows):
    groups = {}
    for row in rows:
        for position in (row["position"], "all"):
            groups.setdefault((row["kv"], row["context"], position), []).append(row)
    table = []
    for (kv, context, position), group in sorted(groups.items(), key=lambda item: (
            item[0][1], item[0][0], POSITIONS.index(item[0][2]))):
        n = len(group)
        entry = {"kv": kv, "context": context, "position": position, "questions": n,
                 "partial": "{}/{}".format(*PARTIAL[(kv, context)]) if (kv, context) in PARTIAL else ""}
        for metric in ("exact", "contains"):
            hits = sum(r[metric] for r in group)
            low, high = wilson(hits, n)
            entry.update({metric: hits, f"{metric}_rate": round(hits / n, 4),
                          f"{metric}_low": round(low, 4), f"{metric}_high": round(high, 4)})
        f1 = [r["f1"] for r in group]
        low, high = bootstrap_mean(f1)
        entry.update({"f1_mean": round(sum(f1) / n, 4), "f1_low": round(low, 4),
                      "f1_high": round(high, 4),
                      "median_prefill_seconds": round(sorted(
                          r["prefill_seconds"] for r in group)[n // 2], 2)})
        table.append(entry)
    return table


def compare(rows, first, second, label):
    """Paired comparison of two groups that asked the same questions."""
    a = {r["case"]: r for r in rows if (r["kv"], r["context"]) == first}
    b = {r["case"]: r for r in rows if (r["kv"], r["context"]) == second}
    cases = sorted(a.keys() & b.keys())
    result = {"comparison": label, "first": f"{first[0]} {first[1]}",
              "second": f"{second[0]} {second[1]}", "questions": len(cases),
              "identical_answers": sum(a[c]["answer"].strip().casefold() ==
                                       b[c]["answer"].strip().casefold() for c in cases)}
    for metric in ("exact", "contains"):
        only_first = sum(a[c][metric] and not b[c][metric] for c in cases)
        only_second = sum(b[c][metric] and not a[c][metric] for c in cases)
        result.update({f"{metric}_first": sum(a[c][metric] for c in cases),
                       f"{metric}_second": sum(b[c][metric] for c in cases),
                       f"{metric}_only_first": only_first, f"{metric}_only_second": only_second,
                       f"{metric}_p": round(mcnemar(only_first, only_second), 4)})
    result["f1_difference"] = round(sum(b[c]["f1"] - a[c]["f1"] for c in cases) /
                                    max(1, len(cases)), 4)
    return result


def comparisons(rows):
    groups = sorted({(r["kv"], r["context"]) for r in rows}, key=lambda g: (g[1], g[0]))
    paired = []
    for context in sorted({c for _, c in groups}):
        if ("f16", context) in groups and ("q8_0", context) in groups:
            paired.append(compare(rows, ("f16", context), ("q8_0", context), "kv format"))
    for kv in ("f16", "q8_0"):
        lengths = sorted(c for k, c in groups if k == kv)
        for context in lengths[1:]:
            paired.append(compare(rows, (kv, lengths[0]), (kv, context), "context length"))
    return paired


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def tokens(n):
    return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"


def pct(x):
    return f"{100 * x:.0f}%"


def p_text(p):
    return "p < 0.001" if p < .001 else f"p = {p:.3f}"


def findings(table, paired):
    lines = [f"{kv} at {tokens(context)} tokens is partial: the run stopped after {done} of {total} "
             f"questions. Its scores cover only those, and each comparison with it uses only "
             f"the questions both groups answered." for (kv, context), (done, total) in sorted(PARTIAL.items())]
    for p in paired:
        if p["comparison"] == "kv format":
            lines.append(
                f"At {tokens(int(p['first'].split()[1]))}, q8_0 and f16 gave identical answers on "
                f"{p['identical_answers']} of {p['questions']} questions. Exact match: "
                f"{p['exact_first']} vs {p['exact_second']} (McNemar {p_text(p['exact_p'])}).")
    for p in paired:
        if p["comparison"] == "context length":
            kv, short = p["first"].split()
            long = p["second"].split()[1]
            change = p["exact_second"] - p["exact_first"]
            verdict = ("a significant change" if p["exact_p"] < .05 else
                       "not distinguishable from noise at this sample size")
            lines.append(
                f"{kv}, {tokens(int(short))} → {tokens(int(long))}: exact match "
                f"{p['exact_first']} → {p['exact_second']} of {p['questions']} "
                f"({change:+d}; {p_text(p['exact_p'])}, {verdict}).")
    return lines


def table_html(headers, body):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
                   for r in body)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def interval(entry, metric):
    if metric == "f1":
        return f"{entry['f1_mean']:.2f} ({entry['f1_low']:.2f}–{entry['f1_high']:.2f})"
    return (f"{entry[metric]}/{entry['questions']} = {pct(entry[metric + '_rate'])} "
            f"({pct(entry[metric + '_low'])}–{pct(entry[metric + '_high'])})")


def report(table, paired, rows, directories, control=(), adjusted=(), known=frozenset()):
    chart = [{"kv": e["kv"], "context": e["context"], "n": e["questions"], "partial": e["partial"],
              "exact": [e["exact_rate"], e["exact_low"], e["exact_high"], e["exact"]],
              "contains": [e["contains_rate"], e["contains_low"], e["contains_high"],
                           e["contains"]],
              "f1": [e["f1_mean"], e["f1_low"], e["f1_high"], None]}
             for e in table if e["position"] == "all"]
    score_rows = [[e["kv"], length_label(e["kv"], e["context"]), e["position"], interval(e, "exact"),
                   interval(e, "contains"), interval(e, "f1"), e["median_prefill_seconds"]]
                  for e in table]
    paired_rows = [[p["comparison"], p["first"], p["second"], p["questions"],
                    p["identical_answers"], f"{p['exact_first']} / {p['exact_second']}",
                    f"{p['exact_only_first']} / {p['exact_only_second']}", p["exact_p"],
                    f"{p['contains_first']} / {p['contains_second']}", p["contains_p"],
                    f"{p['f1_difference']:+.3f}"] for p in paired]
    misses = [[r["kv"], tokens(r["context"]), r["position"], r["question"],
               ", ".join(list(dict.fromkeys(json.loads(r["gold"])))[:2]), r["answer"][:80]]
              for r in sorted(rows, key=lambda r: (r["context"], r["kv"], r["case"]))
              if not r["contains"]]
    lines = findings(table, paired) + control_findings(control, known, rows) + leak_findings(rows)
    bullets = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
    closed = [r for r in control if r["control"] == "closed_book"]
    reference = ({"exact": sum(r["exact"] for r in closed) / len(closed),
                  "contains": sum(r["contains"] for r in closed) / len(closed),
                  "f1": sum(r["f1"] for r in closed) / len(closed)} if closed else None)
    control_section = ""
    if control:
        summary = [[kind.replace("_", " "), "none" if kind == "closed_book" else tokens(context),
                    len(group), sum(r["exact"] for r in group), sum(r["contains"] for r in group),
                    f"{sum(r['f1'] for r in group) / len(group):.2f}",
                    sum(r["leak"] for r in group) if kind != "closed_book" else ""]
                   for (kind, context), group in control_groups(control)]
        answered = [[r["control"].replace("_", " "), r["question"],
                     ", ".join(list(dict.fromkeys(json.loads(r["gold"])))[:2]), r["answer"][:80]]
                    for r in sorted(control, key=lambda r: (r["case"], r["control"])) if r["contains"]]
        control_section = (
            "<h2>Questions asked without their evidence</h2><div class=\"card scroll\">" +
            table_html(["Control", "Distractor text", "Questions", "Exact", "Contains", "Mean F1",
                        "Gold string in distractors"], summary) + "</div>" +
            "<h2>Answered without the evidence</h2><div class=\"card scroll\">" +
            (table_html(["Control", "Question", "Gold", "Answer"], answered) if answered
             else "<p>None.</p>") + "</div>")
        if adjusted:
            control_section += (
                f"<h2>Scores on the {len({r['case'] for r in rows}) - len(known)} questions that need their evidence"
                "</h2><div class=\"card scroll\">" +
                table_html(["KV", "Length", "Evidence", "Exact (95% CI)", "Contains (95% CI)",
                            "Mean F1 (95% CI)", "Median prefill s"],
                           [[e["kv"], length_label(e["kv"], e["context"]), e["position"], interval(e, "exact"),
                             interval(e, "contains"), interval(e, "f1"),
                             e["median_prefill_seconds"]] for e in adjusted]) + "</div>")
    sources = ", ".join(html.escape(str(d)) for d in directories)
    return TEMPLATE.format(
        sources=sources, bullets=bullets or "<li>Only one group is present, so there is nothing to compare yet.</li>",
        data=json.dumps(chart), reference=json.dumps(reference), control_section=control_section,
        scores=table_html(["KV", "Length", "Evidence", "Exact (95% CI)", "Contains (95% CI)",
                           "Mean F1 (95% CI)", "Median prefill s"], score_rows),
        paired=table_html(["Comparison", "First", "Second", "Questions", "Identical answers",
                           "Exact first / second", "Only first / only second right", "Exact p",
                           "Contains first / second", "Contains p", "F1 change"], paired_rows),
        misses=table_html(["KV", "Length", "Evidence", "Question", "Gold", "Answer"], misses))


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Long-context retrieval report</title>
<style>
.viz-root {{ color-scheme: light; --surface-1: #ffffff; --page: #f9f9f9; --text-primary: #191919;
  --text-secondary: #666666; --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,.10);
  --series-1: #257de0; --series-2: #f47230; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{
  color-scheme: dark; --surface-1: #191919; --page: #0b0b0b; --text-primary: #efefef;
  --text-secondary: #9c9c9c; --grid: #303030; --axis: #474747; --border: rgba(255,255,255,.10);
  --series-1: #338ced; --series-2: #e76624; }} }}
:root[data-theme="dark"] .viz-root {{ color-scheme: dark; --surface-1: #191919; --page: #0b0b0b;
  --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #303030; --axis: #474747;
  --border: rgba(255,255,255,.10); --series-1: #338ced; --series-2: #e76624; }}
body {{ margin: 0; }}
.viz-root {{ background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 24px; box-sizing: border-box; }}
main {{ max-width: 1040px; margin: 0 auto; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 32px 0 8px; }}
.sub, .note {{ color: var(--text-secondary); }} .note {{ font-size: 12px; }}
.card {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }}
.controls {{ display: flex; gap: 16px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }}
.controls button {{ font: inherit; color: var(--text-primary); background: transparent;
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
.controls button[aria-pressed="true"] {{ background: var(--text-primary); color: var(--surface-1); }}
.legend {{ display: flex; gap: 16px; color: var(--text-secondary); margin-left: auto; }}
.legend span::before {{ content: ""; display: inline-block; width: 10px; height: 10px;
  border-radius: 50%; margin-right: 6px; background: var(--c); vertical-align: -1px; }}
svg {{ width: 100%; height: auto; display: block; overflow: visible; }}
.tick {{ fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }}
.label {{ fill: var(--text-primary); font-size: 12px; }}
#tip {{ position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12px;
  box-shadow: 0 2px 8px rgba(0,0,0,.15); display: none; white-space: nowrap; }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
th {{ color: var(--text-secondary); font-weight: 600; }}
ul {{ padding-left: 20px; }} li {{ margin: 4px 0; }}
</style></head>
<body><div class="viz-root"><main>
<h1>Long-context retrieval report</h1>
<div class="sub">Qwen3.5-9B IQ2_XXS · one SQuAD question per prompt · source: {sources}</div>

<h2>Findings</h2>
<ul>{bullets}</ul>
<p class="note">Ranges are 95% intervals: Wilson for match rates, bootstrap for mean F1.
p-values are exact two-sided McNemar tests on paired questions, not adjusted for multiple comparisons.</p>

<h2>Accuracy by context length</h2>
<div class="card">
  <div class="controls" role="group" aria-label="Metric">
    <button data-metric="exact" aria-pressed="true">Exact match</button>
    <button data-metric="contains" aria-pressed="false">Contains</button>
    <button data-metric="f1" aria-pressed="false">Mean F1</button>
    <div class="legend"><span style="--c: var(--series-1)">f16 KV</span><span style="--c: var(--series-2)">q8_0 KV</span></div>
  </div>
  <svg id="chart" viewBox="0 0 720 340" role="img" aria-label="Accuracy by context length for each KV cache format"></svg>
  <p class="note">Bars show the 95% interval. All evidence positions are pooled. A hollow marker is a partial group that answered only some of the questions. When a control run is included, the dashed line is the score with no passage at all. The tables below have the exact values.</p>
</div>
<div id="tip"></div>

<h2>Scores</h2><div class="card scroll">{scores}</div>
<h2>Paired comparisons</h2><div class="card scroll">{paired}</div>
{control_section}
<h2>Answers that missed (not even contained)</h2><div class="card scroll">{misses}</div>
</main></div>
<script>
const DATA = {data};
const REFERENCE = {reference};
const SERIES = [["f16", "--series-1"], ["q8_0", "--series-2"]];
const svg = document.getElementById("chart"), tip = document.getElementById("tip");
const W = 720, H = 340, M = {{l: 48, r: 72, t: 12, b: 36}};
const lengths = [...new Set(DATA.map(d => d.context))].sort((a, b) => a - b);
const x = c => M.l + (lengths.length === 1 ? (W - M.l - M.r) / 2 :
  lengths.indexOf(c) * (W - M.l - M.r) / (lengths.length - 1));
const y = v => M.t + (1 - v) * (H - M.t - M.b);
const k = c => c % 1024 ? c.toLocaleString("en-US") : c / 1024 + "K";
const fmt = (m, v) => m === "f1" ? v.toFixed(2) : Math.round(v * 100) + "%";
const NS = "http://www.w3.org/2000/svg";
function el(name, attrs, parent) {{
  const e = document.createElementNS(NS, name);
  for (const [a, v] of Object.entries(attrs)) e.setAttribute(a, v);
  (parent || svg).appendChild(e); return e;
}}
function draw(metric) {{
  svg.replaceChildren();
  for (const v of [0, .25, .5, .75, 1]) {{
    el("line", {{x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)", "stroke-width": 1}});
    el("text", {{x: M.l - 8, y: y(v) + 4, "text-anchor": "end", class: "tick"}}).textContent = fmt(metric, v);
  }}
  if (REFERENCE) {{
    el("line", {{x1: M.l, x2: W - M.r, y1: y(REFERENCE[metric]), y2: y(REFERENCE[metric]),
      stroke: "var(--text-secondary)", "stroke-width": 1.5, "stroke-dasharray": "4 4"}});
    el("text", {{x: M.l + 6, y: y(REFERENCE[metric]) - 6, class: "tick"}}).textContent =
      "No passage at all: " + fmt(metric, REFERENCE[metric]);
  }}
  for (const c of lengths) el("text", {{x: x(c), y: H - M.b + 20, "text-anchor": "middle", class: "tick"}}).textContent = k(c) + " tokens";
  SERIES.forEach(([kv, color], i) => {{
    const pts = DATA.filter(d => d.kv === kv).sort((a, b) => a.context - b.context);
    if (!pts.length) return;
    const dx = (i - .5) * 10, px = d => x(d.context) + dx;
    el("path", {{d: pts.map((d, j) => (j ? "L" : "M") + px(d) + "," + y(d[metric][0])).join(""),
      fill: "none", stroke: `var(${{color}})`, "stroke-width": 2, "stroke-linejoin": "round"}});
    for (const d of pts) {{
      const [v, lo, hi, hits] = d[metric];
      el("line", {{x1: px(d), x2: px(d), y1: y(lo), y2: y(hi), stroke: `var(${{color}})`, "stroke-width": 2, "stroke-linecap": "round", opacity: .55}});
      // A partial group is drawn hollow: same hue, open marker.
      if (d.partial) el("circle", {{cx: px(d), cy: y(v), r: 5, fill: "var(--surface-1)", stroke: `var(${{color}})`, "stroke-width": 2}});
      else el("circle", {{cx: px(d), cy: y(v), r: 5, fill: `var(${{color}})`, stroke: "var(--surface-1)", "stroke-width": 2}});
      const hit = el("circle", {{cx: px(d), cy: y(v), r: 14, fill: "transparent", tabindex: 0}});
      const text = `${{kv}} KV · ${{k(d.context)}} tokens${{d.partial ? " · partial, " + d.partial + " questions" : ""}}<br>${{metric === "f1" ? "Mean F1 " + v.toFixed(2) :
        `${{hits}}/${{d.n}} = ${{fmt(metric, v)}}`}}<br>95% interval ${{fmt(metric, lo)}}–${{fmt(metric, hi)}}`;
      const show = e => {{ tip.innerHTML = text; tip.style.display = "block";
        const r = hit.getBoundingClientRect(), cx = e.clientX ?? r.x + r.width / 2;
        const left = cx + 14 + tip.offsetWidth > innerWidth - 8 ? cx - 14 - tip.offsetWidth : cx + 14;
        tip.style.left = left + "px";
        tip.style.top = (e.clientY ?? r.y) - 10 + "px"; }};
      hit.addEventListener("mousemove", show); hit.addEventListener("focus", show);
      hit.addEventListener("mouseleave", () => tip.style.display = "none");
      hit.addEventListener("blur", () => tip.style.display = "none");
    }}
    const last = pts[pts.length - 1];
    // A line that ends before the last length would collide with the other line there,
    // so its label sits above its last point instead of to the right.
    const atEnd = last.context === lengths[lengths.length - 1];
    el("text", atEnd ? {{x: px(last) + 12, y: y(last[metric][0]) + 4, class: "label"}}
      : {{x: px(last) - 8, y: y(last[metric][1]) - 8, "text-anchor": "end", class: "label"}}).textContent = kv;
  }});
}}
document.querySelectorAll("[data-metric]").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll("[data-metric]").forEach(o => o.setAttribute("aria-pressed", o === b));
  draw(b.dataset.metric);
}}));
draw("exact");
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="where to write the report (default: last directory)")
    parser.add_argument("--control", type=Path, help="a directory holding control.csv")
    parser.add_argument("--include-partial", action="store_true",
                        help="add groups that stopped before finishing, from events.jsonl")
    args = parser.parse_args()
    out = args.out or args.directories[-1]
    out.mkdir(parents=True, exist_ok=True)
    rows, partial = load(args.directories, args.include_partial)
    PARTIAL.update(partial)
    table, paired = scores(rows), comparisons(rows)
    write_csv(out / "analysis.csv", table)
    control = load_control(args.control, rows) if args.control else []
    known = frozenset(r["case"] for r in control if r["contains"])
    adjusted = scores([r for r in rows if r["case"] not in known]) if known else []
    if adjusted:
        write_csv(out / "analysis-needs-evidence.csv", adjusted)
    if paired:
        write_csv(out / "paired.csv", paired)
    (out / "report.html").write_text(report(table, paired, rows, args.directories,
                                            control, adjusted, known),
                                     encoding="utf-8")
    def console(text):  # the Windows console code page lacks arrows and en dashes
        print(text.replace("→", "->").replace("–", "-"))
    for line in findings(table, paired) + control_findings(control, known, rows) + leak_findings(rows):
        console(line)
    for e in table:
        if e["position"] == "all":
            console(f"  {e['kv']:5} {length_label(e['kv'], e['context']):>7}  exact {interval(e, 'exact')}  "
                    f"contains {interval(e, 'contains')}  F1 {interval(e, 'f1')}")
    console(f"wrote {out / 'report.html'}")


if __name__ == "__main__":
    main()
