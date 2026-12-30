"""Synthetic training series from the TempoPFN generators, and the mixed (real + synthetic) corpus.

TempoPFN (Apache-2.0) is not vendored: clone it at the pinned commit and point ``TEMPOPFN_SRC`` at the clone::

    git clone https://github.com/automl/TempoPFN && git -C TempoPFN checkout 5969ec6ddbded5a8d2976d42504c1ae436a2f1b3
    export TEMPOPFN_SRC=$PWD/TempoPFN

Run generation in its own CPU environment (section [synth] of ``environments.txt``)::

    # the pool of the paper: 2.19M series of length 2560 (about 21 GB), chunk by chunk with fixed seeds
    python -m tesseron.synthetic pool --out $SYNTH_ROOT --procs 8
    # real datasets and synthetic chunks side by side (symlinks), plus the combined audit CSV
    python -m tesseron.synthetic mix --real-root $CORPUS --synth-root $SYNTH_ROOT \
        --audit-in data/per_logical_dataset_stage2.csv --out-root $CORPUS_MIX

Each series passes a light filter (finite, |x| <= 1e9, not near constant); each chunk writes Arrow shards in the
corpus format (``data-NNNNN-of-MMMMM.arrow`` + ``state.json``) and a ``manifest.json`` with its seed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TEMPOPFN_COMMIT = "5969ec6ddbded5a8d2976d42504c1ae436a2f1b3"
# (generator, number of series) in the order that fixes the seeds; chunks of 20,000 (5,000 for kernel and gp)
POOL = (("ou", 300_000), ("sine", 300_000), ("sawtooth", 300_000), ("step", 300_000), ("spikes", 300_000),
        ("anomaly", 300_000), ("forecastpfn", 300_000), ("kernel", 60_000), ("gp", 30_000))
LENGTH = 2560


def registry() -> dict:
    sys.path.insert(0, os.environ["TEMPOPFN_SRC"])
    from src.synthetic_generation.anomalies.anomaly_generator_wrapper import AnomalyGeneratorWrapper
    from src.synthetic_generation.forecast_pfn_prior.forecast_pfn_generator_wrapper import ForecastPFNGeneratorWrapper
    from src.synthetic_generation.generator_params import (
        AnomalyGeneratorParams, ForecastPFNGeneratorParams, GPGeneratorParams, KernelGeneratorParams,
        OrnsteinUhlenbeckProcessGeneratorParams, SawToothGeneratorParams, SineWaveGeneratorParams,
        SpikesGeneratorParams, StepGeneratorParams)
    from src.synthetic_generation.gp_prior.gp_generator_wrapper import GPGeneratorWrapper
    from src.synthetic_generation.kernel_synth.kernel_generator_wrapper import KernelGeneratorWrapper
    from src.synthetic_generation.ornstein_uhlenbeck_process.ou_generator_wrapper import OrnsteinUhlenbeckProcessGeneratorWrapper
    from src.synthetic_generation.sawtooth.sawtooth_generator_wrapper import SawToothGeneratorWrapper
    from src.synthetic_generation.sine_waves.sine_wave_generator_wrapper import SineWaveGeneratorWrapper
    from src.synthetic_generation.spikes.spikes_generator_wrapper import SpikesGeneratorWrapper
    from src.synthetic_generation.steps.step_generator_wrapper import StepGeneratorWrapper
    return {"ou": (OrnsteinUhlenbeckProcessGeneratorWrapper, OrnsteinUhlenbeckProcessGeneratorParams),
            "kernel": (KernelGeneratorWrapper, KernelGeneratorParams), "gp": (GPGeneratorWrapper, GPGeneratorParams),
            "forecastpfn": (ForecastPFNGeneratorWrapper, ForecastPFNGeneratorParams),
            "sawtooth": (SawToothGeneratorWrapper, SawToothGeneratorParams),
            "step": (StepGeneratorWrapper, StepGeneratorParams), "anomaly": (AnomalyGeneratorWrapper, AnomalyGeneratorParams),
            "spikes": (SpikesGeneratorWrapper, SpikesGeneratorParams), "sine": (SineWaveGeneratorWrapper, SineWaveGeneratorParams)}


def fast_kernel_sampler() -> None:
    """KernelSynth draws each series with an SVD (about 5 s at length 2560). Draw from the same Gaussian with a
    Cholesky factor (jitter 1e-8 to 1e-4) and an eigendecomposition fallback, as Chronos does."""
    from src.synthetic_generation.kernel_synth.kernel_synth import KernelSynthGenerator

    def sample(self, kernel, X, random_seed=None):
        X = X[:, None] if X.ndim == 1 else X
        cov = kernel(X)
        z = np.random.default_rng(random_seed).standard_normal(cov.shape[0])
        for jitter in (1e-8, 1e-6, 1e-4):
            try:
                return np.linalg.cholesky(cov + jitter * np.eye(cov.shape[0])) @ z
            except np.linalg.LinAlgError:
                continue
        w, V = np.linalg.eigh(cov)
        return V @ (np.sqrt(np.clip(w, 0.0, None)) * z)
    KernelSynthGenerator._sample_from_gp_prior = sample


def keep(x: np.ndarray) -> bool:
    if not np.isfinite(x).all() or np.abs(x).max() > 1e9:
        return False
    return float(x.std()) > 1e-6 * max(1.0, float(np.abs(x).mean()))


def write_shard(path: Path, rows) -> None:
    import pyarrow as pa
    table = pa.table({"target": pa.array([np.asarray(r, np.float32).tolist() for r in rows], type=pa.list_(pa.float32()))})
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)


def generate(generator: str, n: int, seed: int, out: Path, length: int = LENGTH, batch: int = 32,
             shard_rows: int = 5000) -> dict:
    """``n`` filtered series of one generator into ``out``."""
    if generator == "kernel":
        registry()
        fast_kernel_sampler()
    Wrap, Params = registry()[generator]
    wrapper = Wrap(Params(global_seed=seed, length=length))
    out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-n // shard_rows)
    kept = tried = call = 0
    rows, files, t0, lo, hi = [], [], time.time(), np.inf, -np.inf
    while kept < n:
        v = np.asarray(wrapper.generate_batch(batch_size=batch,
                                              seed=int(np.random.SeedSequence([seed, call]).generate_state(1)[0])).values)
        call += 1
        if v.ndim == 3:   # channels become separate univariate series
            v = v.transpose(0, 2, 1).reshape(-1, v.shape[1])
        for row in v:
            tried += 1
            if row.shape[0] != length or not keep(row):
                continue
            rows.append(row.astype(np.float32))
            kept += 1
            if len(rows) == shard_rows or kept == n:
                name = f"data-{len(files):05d}-of-{n_shards:05d}.arrow"
                write_shard(out / name, rows)
                files.append(name)
                lo, hi = min(lo, min(float(r.min()) for r in rows)), max(hi, max(float(r.max()) for r in rows))
                rows = []
            if kept == n:
                break
    (out / "state.json").write_text(json.dumps({"_data_files": [{"filename": f} for f in files], "_split": "train"}))
    manifest = dict(generator=generator, n=kept, tried=tried, length=length, seed=seed, tempopfn_commit=TEMPOPFN_COMMIT,
                    seconds=round(time.time() - t0, 1), keep_rate=round(kept / tried, 4), min=lo, max=hi,
                    shards=len(files))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def pool_jobs():
    """(generator, chunk index, size, seed) for the paper's pool; the seed of chunk k of the i-th generator
    (from 1) is 1000 i + k + 1 (+100000 per retry)."""
    for i, (g, n) in enumerate(POOL, start=1):
        size = 5000 if g in ("kernel", "gp") else 20_000
        for k in range(-(-n // size)):
            yield g, k, min(size, n - k * size), 1000 * i + k + 1


def pool(out: Path, procs: int) -> None:
    """Generate every chunk of the pool (finished chunks are skipped; a failed chunk is retried with a new seed)."""
    jobs = [j for j in pool_jobs() if not (out / f"synth_{j[0]}_{j[1]:03d}" / "manifest.json").exists()]
    running: list = []
    while jobs or running:
        while jobs and len(running) < procs:
            g, k, m, seed = jobs.pop(0)
            cmd = [sys.executable, "-m", "tesseron.synthetic", "chunk", g, str(m), str(seed),
                   str(out / f"synth_{g}_{k:03d}")]
            running.append((subprocess.Popen(cmd), (g, k, m, seed)))
        time.sleep(5)
        for p, job in list(running):
            if p.poll() is not None:
                running.remove((p, job))
                g, k, m, seed = job
                if p.returncode != 0 and seed < 300_000:
                    jobs.append((g, k, m, seed + 100_000))


def mix(real_root: Path, synth_root: Path, audit_in: Path, out_root: Path, context: int = 2048, patch: int = 32) -> None:
    """Symlink the real and synthetic dataset directories into ``out_root`` and write ``audit_with_synth.csv``."""
    out_root.mkdir(parents=True, exist_ok=True)
    for src in sorted([d for d in real_root.iterdir() if d.is_dir()] + [d for d in synth_root.iterdir() if d.is_dir()]):
        dst = out_root / src.name
        if not dst.exists():
            os.symlink(src.resolve(), dst)
    with open(audit_in, newline="") as fh:
        rd = csv.DictReader(fh)
        cols, rows = rd.fieldnames, list(rd)
    for d in sorted(synth_root.iterdir()):
        if not (d / "manifest.json").exists():
            continue
        m = json.loads((d / "manifest.json").read_text())
        n, L = m["n"], m["length"]
        n_win = n * ((L - context - patch) // context + 1) if L >= context + patch else 0
        row = {c: "0" for c in cols}
        row.update(logical_dataset=d.name, n_directories="1", n_shards=str(m["shards"]), n_rows=str(n),
                   n_series_channel_independent=str(n), n_observations=str(n * L), n_slots=str(n * L), observed_frac="1.0",
                   n_windows_L2048_s2048=str(n_win), n_windows_capped_L2048_s2048=str(n_win), min_len=str(L),
                   max_len=str(L), freqs="synth", target_ndims="1", target_dims="1", n_covariates="0", errors="",
                   transform="")
        rows.append(row)
    with open(out_root / "audit_with_synth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Synthetic series and the mixed corpus.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    c.add_argument("generator")
    c.add_argument("n", type=int)
    c.add_argument("seed", type=int)
    c.add_argument("out", type=Path)
    p = sub.add_parser("pool")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    m = sub.add_parser("mix")
    m.add_argument("--real-root", type=Path, required=True)
    m.add_argument("--synth-root", type=Path, required=True)
    m.add_argument("--audit-in", type=Path, required=True)
    m.add_argument("--out-root", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "chunk":
        print(json.dumps(generate(a.generator, a.n, a.seed, a.out)))
    elif a.cmd == "pool":
        pool(a.out, a.procs)
    else:
        mix(a.real_root, a.synth_root, a.audit_in, a.out_root)


if __name__ == "__main__":
    main()
