"""Probe the existing packed 3-bit, 64-entry cache at 112,640 tokens on Windows."""

import argparse
import contextlib
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import Cache

from context_study import DECODE, GPU_FORMAT, GPU_QUERY, SERVER_MARGIN, memory_rows, stop
from kv_lowbit import RESIDUAL, PackedPrefixLayer, build, load_model, retrieval_questions

CONTEXT = 112640
RESERVE_MIB = 256
SHARED_LIMIT_MIB = 160 + CONTEXT / 1024


def com_method(pointer, slot, result, *types):
    table = ct.cast(pointer, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(result, ct.c_void_p, *types)(table[slot])


def guid(value):
    return (ct.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


@contextlib.contextmanager
def dxgi_adapter():
    """Find the NVIDIA adapter and expose IDXGIAdapter3 video memory queries."""
    class Description(ct.Structure):
        _fields_ = [("name", ct.c_wchar * 128), ("vendor", ct.c_uint),
                    ("device", ct.c_uint), ("subsystem", ct.c_uint), ("revision", ct.c_uint),
                    ("dedicated_video", ct.c_size_t), ("dedicated_system", ct.c_size_t),
                    ("shared_system", ct.c_size_t), ("luid", ct.c_uint * 2), ("flags", ct.c_uint)]

    create = ct.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    create.restype = ct.c_long
    factory = ct.c_void_p()
    if create(guid("770aae78-f26f-4dba-a829-253c83d1b387"), ct.byref(factory)) < 0:
        raise RuntimeError("DXGI factory creation failed")
    try:
        enum = com_method(factory, 12, ct.c_long, ct.c_uint, ct.POINTER(ct.c_void_p))
        for index in range(16):
            adapter = ct.c_void_p()
            if enum(factory, index, ct.byref(adapter)) < 0:
                break
            try:
                desc = Description()
                get_desc = com_method(adapter, 10, ct.c_long, ct.POINTER(Description))
                if get_desc(adapter, ct.byref(desc)) < 0 or desc.vendor != 0x10DE:
                    continue
                adapter3 = ct.c_void_p()
                query = com_method(adapter, 0, ct.c_long, ct.c_void_p, ct.POINTER(ct.c_void_p))
                if query(adapter, guid("645967a4-1392-4310-a798-8053ce3e93fd"), ct.byref(adapter3)) < 0:
                    raise RuntimeError("NVIDIA adapter does not expose IDXGIAdapter3")
                try:
                    yield adapter3
                    return
                finally:
                    com_method(adapter3, 2, ct.c_ulong)(adapter3)
            finally:
                com_method(adapter, 2, ct.c_ulong)(adapter)
        raise RuntimeError("NVIDIA adapter not found through DXGI")
    finally:
        com_method(factory, 2, ct.c_ulong)(factory)


@contextlib.contextmanager
def sample_process(path):
    done = threading.Event()

    def run():
        with path.open("w", encoding="ascii", errors="backslashreplace", buffering=1) as output:
            try:
                with dxgi_adapter() as adapter:
                    query = com_method(adapter, 14, ct.c_long, ct.c_uint, ct.c_uint, ct.c_void_p)
                    while not done.is_set():
                        usage = []
                        for segment in (0, 1):
                            info = (ct.c_uint64 * 4)()
                            if query(adapter, 0, segment, ct.byref(info)) < 0:
                                raise RuntimeError("DXGI video memory query failed")
                            usage.append((info[1] + 2**20 - 1) // 2**20)
                        print(f"{usage[0]}, {usage[1]}", file=output)
                        done.wait(0.5)
            except (OSError, RuntimeError) as error:
                print(f"# {error}", file=output)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        yield worker
    finally:
        done.set()
        worker.join()


@contextlib.contextmanager
def sample(command, path):
    with path.open("wb") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            yield process
        finally:
            stop(process)


def wait_for_samples(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            rows = memory_rows(path)
        except FileNotFoundError:
            # The DXGI sampler opens its trace from a background thread.
            rows = []
        if rows:
            return rows
        time.sleep(0.2)
    raise RuntimeError(f"No GPU memory samples in {path.name}")


def check_memory(device_path, process_path):
    device_rows = memory_rows(device_path)
    process_rows = memory_rows(process_path)
    if not device_rows or not process_rows:
        raise RuntimeError("GPU telemetry incomplete")
    if max(shared for _, shared in process_rows) > SHARED_LIMIT_MIB:
        raise RuntimeError("Process exceeded WDDM shared memory allowance")
    if any(used + RESERVE_MIB > total for used, total in device_rows):
        raise RuntimeError("Sampled GPU usage exceeded reserved VRAM budget")


def save_report(row, device_path, process_path):
    device_rows = memory_rows(device_path) if device_path.exists() else []
    process_rows = memory_rows(process_path) if process_path.exists() else []
    row.update(peak_device_mib=max((used for used, _ in device_rows), default=None),
               peak_process_dedicated_mib=max((dedicated for dedicated, _ in process_rows), default=None),
               peak_process_shared_mib=max((shared for _, shared in process_rows), default=None),
               process_samples=len(process_rows), device_samples=len(device_rows))
    row["sampled_device_headroom_mib"] = min((total - used for used, total in device_rows), default=None)
    results = json.dumps(row, indent=2)
    (device_path.parent / "capacity.json").write_text(results + "\n", encoding="utf-8")
    print(results, flush=True)


@contextlib.contextmanager
def watchdog(check, abort, timeout_seconds):
    done = threading.Event()
    deadline = time.monotonic() + timeout_seconds

    def monitor():
        while not done.wait(0.5):
            try:
                check()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Prefill and decode exceeded the time limit")
            except (RuntimeError, OSError) as error:
                if not done.is_set():
                    abort(str(error))
                return

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


@torch.inference_mode()
def decode_fit(model, row, check):
    config = model.config
    device = model.device
    dtype = model.dtype
    history = CONTEXT - 1
    row["phase"] = "allocate_cache"
    row["history_tokens"] = history
    torch.cuda.reset_peak_memory_stats()

    def zero_block(shape, bits, group_size):
        # Same storage shapes as pack(), without materializing the long bf16 source.
        groups = (*shape[:-1], shape[-1] // group_size)
        return (
            torch.zeros((*groups, group_size // 8, bits), device=device, dtype=torch.uint8),
            torch.zeros((*groups, 1), device=device, dtype=dtype),
            torch.ones((*groups, 1), device=device, dtype=dtype),
        )

    layers = []
    try:
        for _ in model.model.layers:
            layer = PackedPrefixLayer(3, 64)
            split = (history - RESIDUAL) // layer.group_size * layer.group_size
            heads = config.num_key_value_heads
            width = config.head_dim
            tail_shape = (1, heads, history - split, width)
            layer.keys = torch.zeros(tail_shape, device=device, dtype=dtype)
            layer.values = torch.zeros_like(layer.keys)
            layer.dtype, layer.device = dtype, device
            layer.prefix_length = split
            layer.packed_keys = zero_block((1, heads, width, split), layer.bits, layer.group_size)
            layer.packed_values = zero_block((1, heads, split, width), layer.bits, layer.group_size)
            layer.is_initialized = True
            layers.append(layer)
        cache = Cache(layers=layers)
        if cache.get_seq_length() != history:
            raise RuntimeError("Synthetic cache has an unexpected history length")
        row["kv_mib"] = round(sum(layer.storage_bytes() for layer in layers) / 2**20, 2)
        torch.cuda.synchronize()
        check()

        row["phase"] = "decode"
        start = time.perf_counter()
        out = model(input_ids=torch.tensor([[config.bos_token_id]], device=device),
                    past_key_values=cache, logits_to_keep=1)
        if not torch.isfinite(out.logits).all().item() or cache.get_seq_length() != CONTEXT:
            raise RuntimeError("Decode produced invalid logits or an unexpected cache length")
        row["decode_seconds"] = round(time.perf_counter() - start, 2)
        row["generated_tokens"] = 1
    finally:
        row["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        row["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)


@torch.inference_mode()
def probe(model, prompt, row, check):
    cache = Cache(layers=[PackedPrefixLayer(3, 64) for _ in model.model.layers])
    torch.cuda.reset_peak_memory_stats()
    try:
        row["phase"] = "prefill"
        start = time.perf_counter()
        out = model(input_ids=torch.tensor([prompt], device=model.device),
                    past_key_values=cache, logits_to_keep=1)
        torch.cuda.synchronize()
        row["prefill_seconds"] = round(time.perf_counter() - start, 2)
        row["prefilled_tokens"] = cache.get_seq_length()
        if row["prefilled_tokens"] != len(prompt):
            raise RuntimeError("Cache did not retain the whole prompt")
        check()
        print(f"Prefill finished in {row['prefill_seconds']}s. Starting decode.", flush=True)

        row["phase"] = "decode"
        start = time.perf_counter()
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        row["generated_tokens"] = 1
        for _ in range(DECODE - 1):
            out = model(input_ids=token, past_key_values=cache, logits_to_keep=1)
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            row["generated_tokens"] += 1
        torch.cuda.synchronize()
        row["decode_seconds"] = round(time.perf_counter() - start, 2)
        row["kv_mib"] = round(sum(layer.storage_bytes() for layer in cache.layers) / 2**20, 2)
    finally:
        row["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decode-fit", action="store_true",
                        help="skip prefill and test one decode step with a full synthetic packed cache")
    parser.add_argument("--timeout-minutes", type=int, default=30,
                        help="stop prefill and decode after this many minutes (default: 30)")
    args = parser.parse_args()
    if args.timeout_minutes <= 0:
        parser.error("--timeout-minutes must be positive")
    root = Path(__file__).resolve().parent
    model_path = root.parent / "models" / "Llama-3.2-3B-Instruct"
    args.out.mkdir(parents=True, exist_ok=False)
    device_path = args.out / "device-vram.csv"
    process_path = args.out / "process-vram.csv"
    row = dict(context=CONTEXT, bits=3, group_size=64,
               mode="decode_fit" if args.decode_fit else "capacity",
               shared_limit_mib=SHARED_LIMIT_MIB, reserve_mib=RESERVE_MIB,
               process_telemetry="DXGI local and non-local usage",
               timeout_minutes=args.timeout_minutes, phase="setup")
    try:
        if not args.decode_fit:
            articles = json.loads((root / "assets" / "squad-dev-v1.1.json").read_text(encoding="utf-8"))["data"]
            questions, distractors = retrieval_questions(articles, 48)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            prompt_tokens = CONTEXT - DECODE - SERVER_MARGIN
            _, _, _, passage, question, fingerprint = next(build(tokenizer, questions[:1], distractors, prompt_tokens))
            prompt = passage + question
            if len(prompt) != prompt_tokens:
                raise RuntimeError("Unexpected prompt length")
            row.update(prompt_tokens=prompt_tokens, prompt_sha256=fingerprint)
        gpu_command = ["nvidia-smi", "-i", "0", GPU_QUERY, GPU_FORMAT]
        baseline = subprocess.check_output(gpu_command, text=True, timeout=10)
        row["baseline_mib"], row["device_total_mib"] = map(int, baseline.strip().split(","))
        model = load_model(model_path)
        with sample([*gpu_command, "-lms", "200"], device_path) as device:
            wait_for_samples(device_path, 10)
            with sample_process(process_path) as process:
                def check():
                    if device.poll() is not None or not process.is_alive():
                        raise RuntimeError("GPU telemetry stopped during the probe")
                    check_memory(device_path, process_path)

                def abort(reason):
                    # CUDA may still be inside prefill. Save evidence and end our own process
                    # after stopping its sampler instead of waiting for CUDA to return.
                    failure = dict(row, status="fail", reason=reason, stopped_early=True)
                    try:
                        save_report(failure, device_path, process_path)
                    finally:
                        try:
                            stop(device)
                        finally:
                            os._exit(1)

                wait_for_samples(process_path, 15)
                check()
                with watchdog(check, abort, args.timeout_minutes * 60):
                    if args.decode_fit:
                        print(f"Testing a single decode step at {CONTEXT} tokens.", flush=True)
                        decode_fit(model, row, check)
                    else:
                        print(f"Prefilling {prompt_tokens} tokens, then generating {DECODE}.", flush=True)
                        probe(model, prompt, row, check)
                    time.sleep(1.1)
                    check()
        row.update(status="pass", phase="complete")
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        row.update(status="fail", reason=str(error))
    finally:
        save_report(row, device_path, process_path)
    return 0 if row["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
