"""Latency (and, on a Jetson, energy) of one forecast call under one protocol.

    # one sweep; run it three times into three directories, then merge
    python -m benchmark.latency run --model tesseron:ckpt_avg8.pt --model kairos-10m --out sweep1 --precision fp32
    python -m benchmark.latency merge sweep1 sweep2 sweep3 --out merged

Protocol: the frozen GIFT-Eval contexts of ``data/bench_contexts_L1024.npz`` (1024 steps), already on the device;
each model in the inference configuration of its score (``benchmark/adapters.py``); 20 untimed warm-up calls,
then the median wall time of 100 calls, each bracketed by device synchronization; the reported value is the
median of three such sweeps. On a Jetson (``--energy``), whole-board input-rail energy is integrated over a further
run of calls. Each model family runs in its own environment (``environments.txt``), all writing into one ``--out``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import adapters as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def time_call(fn, is_cuda: bool, warmup: int = 20, iters: int = 100) -> dict:
    import torch
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return {"median_ms": statistics.median(samples), "p95_ms": samples[min(iters - 1, int(0.95 * iters))],
            "min_ms": samples[0], "max_ms": samples[-1], "iters": iters, "warmup": warmup}


def peak_memory_mb(fn, is_cuda: bool) -> float | None:
    if not is_cuda:
        return None
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024 ** 2


def memory_floor_mb() -> float:
    """Memory the CUDA libraries keep after a first matmul (cuBLAS workspace), subtracted from every peak."""
    import gc
    import torch
    if not torch.cuda.is_available():
        return 0.0
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    c = a @ a
    torch.cuda.synchronize()
    del a, c
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated() / 1024 ** 2


def measure_energy(sampler, call, is_cuda: bool, median_ms: float, iters: int, batch_size: int) -> dict:
    """Run calls for at least ~60 rail refreshes (or 4 s) and integrate board power over them."""
    import torch
    want_s = sampler.min_seconds_for(60) or 4.0
    n = max(iters, int(want_s * 1e3 / max(median_ms, 1e-3)))
    with sampler.measure() as m:
        done, t0 = 0, time.time()
        while True:
            call()
            if is_cuda:
                torch.cuda.synchronize()
            done += 1
            if (done >= n and time.time() - t0 >= want_s) or done >= 20 * n:
                break
    e = m.as_dict(done)
    e["energy_calls"] = done
    if e.get("energy_mj_per_call") is not None:
        e["energy_mj_per_series"] = round(e["energy_mj_per_call"] / batch_size, 4)
    return e


def sweep(adapter, a, floor_mb: float, sampler) -> list[dict]:
    import torch
    is_cuda = a.device.startswith("cuda")
    adapter.load(a.device, a.precision)
    meta = {"label": adapter.spec.label, "family": adapter.spec.family, "probabilistic": adapter.spec.probabilistic,
            "params": adapter.param_count(), "native_context": adapter.spec.native_context, "notes": adapter.spec.notes}
    print(f"\n=== {meta['label']}: {meta['params']} parameters | {adapter.call_path()}", flush=True)
    rows = []
    for bs in a.batch_sizes:
        if hasattr(adapter, "rebuild_for_batch"):
            adapter.rebuild_for_batch(bs)
        inp = adapter.prepare_input(bs, a.context, a.device)
        for H in a.horizons:
            if hasattr(adapter, "rebuild_for_horizon"):
                adapter.rebuild_for_horizon(H)
            call = lambda: adapter.forecast(inp, H)  # noqa: B023,E731
            try:
                call()
            except A.UnsupportedHorizon as exc:
                rows.append({**meta, "batch_size": bs, "horizon": H, "status": "unsupported", "error": str(exc)})
                continue
            except Exception as exc:  # noqa: BLE001  (an out-of-memory batch is a result, not a crash)
                status = "oom" if "out of memory" in str(exc).lower() else "failed"
                rows.append({**meta, "batch_size": bs, "horizon": H, "status": status, "error": f"{type(exc).__name__}: {exc}"})
                if is_cuda:
                    torch.cuda.empty_cache()
                continue
            t = time_call(call, is_cuda, a.warmup, a.iters)
            mem = peak_memory_mb(call, is_cuda)
            energy = measure_energy(sampler, call, is_cuda, t["median_ms"], a.iters, bs) if sampler else {}
            row = {**meta, "call_path": adapter.call_path(), "batch_size": bs, "horizon": H, "status": "ok", **t,
                   **energy, "peak_mem_mb": mem, "peak_above_floor_mb": None if mem is None else round(mem - floor_mb, 3),
                   "per_series_ms": t["median_ms"] / bs}
            rows.append(row)
            print(f"  batch {bs:<3} H {H:<4} median {t['median_ms']:9.3f} ms"
                  + (f"  {row['energy_mj_per_call']:8.2f} mJ" if row.get("energy_mj_per_call") else ""), flush=True)
        del inp
    adapter.teardown()
    return rows


def run(a) -> None:
    if a.device.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    torch.set_num_threads(a.cpu_threads)
    A.load_contexts(a.contexts)
    sampler, board = None, {}
    if a.energy:
        from benchmark import energy
        s = energy.EnergySampler()
        board = energy.platform_record()
        if s.available:
            sampler = s
            board["idle_power_w"] = s.idle_watts(3.0)
    floor = memory_floor_mb() if a.device.startswith("cuda") else 0.0
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "device": a.device, "precision": a.precision,
           "context": a.context, "cpu_threads": a.cpu_threads, "mem_floor_mb": floor, "board": board,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.model:
        adapter = A.build_adapter(spec)
        rows = sweep(adapter, a, floor, sampler)
        name = "".join(c if c.isalnum() or c in "-." else "_" for c in adapter.spec.label)
        (a.out / f"{name}.json").write_text(json.dumps({"environment": env, "rows": rows}, indent=1, default=str))


MERGED = ("median_ms", "p95_ms", "min_ms", "max_ms", "per_series_ms", "peak_mem_mb", "peak_above_floor_mb",
          "energy_j_total", "energy_mj_per_call", "energy_mj_per_series", "mean_power_w", "peak_power_w")


def merge(dirs: list[Path], out: Path) -> None:
    """Median of several sweeps, cell by cell (model, batch size, horizon)."""
    out.mkdir(parents=True, exist_ok=True)
    runs = [{p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} for d in dirs]
    for stem in sorted({s for r in runs for s in r}):
        blobs = [r[stem] for r in runs if stem in r]
        cells: dict[tuple, list[dict]] = {}
        for b in blobs:
            for row in b["rows"]:
                cells.setdefault((row["batch_size"], row["horizon"]), []).append(row)
        rows = []
        for key, rs in sorted(cells.items()):
            ok = [r for r in rs if r.get("status") == "ok"]
            row = dict((ok or rs)[0])
            for f in MERGED:
                vals = [r[f] for r in ok if r.get(f) is not None]
                if vals:
                    row[f] = statistics.median(vals)
            row["n_runs"] = len(ok)
            if ok:
                ms = [r["median_ms"] for r in ok]
                row["median_ms_runs"] = ms
                row["spread_pct"] = 100 * (max(ms) - min(ms)) / statistics.median(ms)
            rows.append(row)
        (out / f"{stem}.json").write_text(json.dumps({"environment": blobs[-1]["environment"], "rows": rows}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Latency of one forecast call.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", action="append", required=True, help="model spec (repeatable); see benchmark/adapters.py")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--precision", default="fp32", choices=("bf16", "fp32"))
    r.add_argument("--batch-sizes", default="1")
    r.add_argument("--horizons", default="48,720")
    r.add_argument("--context", type=int, default=1024)
    r.add_argument("--contexts", type=Path, default=ROOT / "data" / "bench_contexts_L1024.npz")
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--iters", type=int, default=100)
    r.add_argument("--cpu-threads", type=int, default=6)
    r.add_argument("--energy", action="store_true", help="Jetson whole-board energy")
    m = sub.add_parser("merge")
    m.add_argument("dirs", type=Path, nargs="+")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge(a.dirs, a.out)
        return
    a.batch_sizes = [int(x) for x in a.batch_sizes.split(",")]
    a.horizons = [int(x) for x in a.horizons.split(",")]
    run(a)


if __name__ == "__main__":
    main()
