"""Framework-level operations, FLOPs and parameters of one forecast, through the same call the latency benchmark times.

    CUDA_VISIBLE_DEVICES= python -m benchmark.count_ops --model tesseron:ckpt_avg8.pt --out results/ops

An operation is a top-level PyTorch operator call (an ``aten::`` op with no ``aten::`` op among its ancestors in the
profiler trace); on a GPU each launches one or more kernels. FLOPs are those of matrix products, convolutions and
attention (``torch.utils.flop_counter``). Counted on the CPU in fp32 at batch one, after one untimed call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import adapters as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def top_level(event) -> bool:
    p = event.cpu_parent
    while p is not None:
        if p.name.startswith("aten::"):
            return False
        p = p.cpu_parent
    return True


def count(adapter, horizon: int) -> dict:
    from torch.profiler import ProfilerActivity, profile
    from torch.utils.flop_counter import FlopCounterMode
    if hasattr(adapter, "rebuild_for_batch"):
        adapter.rebuild_for_batch(1)
    inp = adapter.prepare_input(1, 1024, "cpu")
    if hasattr(adapter, "rebuild_for_horizon"):
        adapter.rebuild_for_horizon(horizon)
    call = lambda: adapter.forecast(inp, horizon)  # noqa: E731
    try:
        call()
    except A.UnsupportedHorizon as exc:
        return {"horizon": horizon, "status": "unsupported", "error": str(exc)}
    with FlopCounterMode(display=False) as fc:
        call()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        call()
    ops = [e for e in prof.events() if e.name.startswith("aten::")]
    top = [e for e in ops if top_level(e)]
    return {"horizon": horizon, "status": "ok", "aten_top": len(top), "aten_all": len(ops),
            "gflops": fc.get_total_flops() / 1e9, "top_ops_by_name": dict(Counter(e.name for e in top).most_common(25))}


def main(argv=None) -> None:
    import torch
    ap = argparse.ArgumentParser(description="Operations and FLOPs of one forecast.")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--horizons", default="48,720")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--contexts", type=Path, default=ROOT / "data" / "bench_contexts_L1024.npz")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    A.load_contexts(a.contexts)
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.model:
        ad = A.build_adapter(spec)
        ad.load("cpu", "fp32")
        rec = {"spec": spec, "label": ad.spec.label, "params": ad.param_count(), "call_path": ad.call_path(),
               "torch": torch.__version__, "rows": [count(ad, int(h)) for h in a.horizons.split(",")]}
        print(rec["label"], rec["params"], [(r["horizon"], r.get("aten_top"), r.get("gflops")) for r in rec["rows"]])
        name = "".join(c if c.isalnum() or c in "-." else "_" for c in rec["label"])
        (a.out / f"{name}.json").write_text(json.dumps(rec, indent=1))
        ad.teardown()


if __name__ == "__main__":
    main()
