"""Offline memory and quality screen for the recorded Llama 3.2 3B Windows setup."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FORMATS = {"f16": 16, "q8_0": 8.5, "q4_0": 4.5, "turbo3": 3.125}
RESERVE = 256


def evaluate(context, idle, total, config, calibration):
    elements = context * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]
    plans = []
    for name, bits in FORMATS.items():
        kv = elements * 2 * bits / 8 / 2**20
        if name == "turbo3":
            plans.append(dict(cache=name, raw_kv_mib=round(kv, 1), runtime="TurboQuant+ bcb85fc",
                              decision="stop: failed paired 32K retrieval screen; fork peak uncalibrated"))
            continue
        samples = sorted((row for row in calibration if row["phase"] == "startup" and row["kv"] == name
                          and row["context"] <= 81920 and "compute" in row.get("buffers_mib", {})),
                         key=lambda row: row["context"])
        first, last = samples[0], samples[-1]
        low, high = first["buffers_mib"], last["buffers_mib"]
        slope = (high["compute"] - low["compute"]) / (last["context"] - first["context"])
        workspace = max(0, low["compute"] + slope * (context - first["context"]))
        overhead = max(row["peak_device_mib"] - row["baseline_mib"] - sum(row["buffers_mib"].values())
                       for row in calibration if row["phase"] == "full" and row["kv"] in ("f16", "q8_0"))
        peak = idle + low["model"] + kv + workspace + low.get("rotation", 0) + overhead
        plans.append(dict(cache=name, raw_kv_mib=round(kv, 1), runtime="llama.cpp local baseline",
                          estimated_peak_mib=round(peak, 1), headroom_after_reserve_mib=round(total - RESERVE - peak, 1),
                          workspace_extrapolated=not first["context"] <= context <= last["context"],
                          decision="memory candidate" if peak + RESERVE <= total else "over estimated memory budget",
                          quality="q4_0 reference measured at 32K only" if name == "q4_0" else "unverified at target"))
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=112640)
    parser.add_argument("--idle-mib", type=int, default=450)
    parser.add_argument("--total-mib", type=int, default=6141)
    args = parser.parse_args()
    config = json.loads((ROOT.parent / "models/Llama-3.2-3B-Instruct/config.json").read_text())
    if not 1 <= args.context <= config["max_position_embeddings"] or not 0 <= args.idle_mib < args.total_mib:
        parser.error("context or GPU memory settings outside the supported range")
    rows = [json.loads(line) for line in (RESULTS / "llama-capacity/events.jsonl").read_text().splitlines()]
    held_out = [row for row in rows if row["phase"] == "full" and row["kv"] == "q4_0"]
    calibration = [row for row in rows if row not in held_out]
    checks = []
    for row in held_out:
        plan = next(p for p in evaluate(row["context"], row["baseline_mib"], row["total_mib"], config, calibration)
                    if p["cache"] == "q4_0")
        checks.append(dict(context=row["context"], estimated_peak_mib=plan["estimated_peak_mib"],
                           observed_peak_mib=row["peak_device_mib"], observed=row["status"],
                           observed_failure=row.get("reason"), prediction=plan["decision"]))
    print(json.dumps(dict(context=args.context, idle_mib=args.idle_mib, total_mib=args.total_mib,
                          reserve_mib=RESERVE, plans=evaluate(args.context, args.idle_mib, args.total_mib,
                                                               config, calibration),
                          historical_holdout=checks,
                          limits="Single sequence and recorded backend only. Estimates exclude shared-memory paging "
                                 "and do not establish usable context, retrieval quality, or p95."), indent=2))


if __name__ == "__main__":
    main()
