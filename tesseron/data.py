"""Pretraining data: GIFT-Eval-Pretrain (Arrow shards) plus synthetic series, sampled into training windows.

Sampling hierarchy, per draw:

    dataset   p_i proportional to n_i ** alpha (n_i = admitted windows, from the corpus audit CSV);
              synthetic datasets (``synth_*``) then receive a fixed share of the mass
    row       uniform, accepted in proportion to the number of windows it contributes
    variate   in proportion to the windows of each variate
    window    uniform over the series' non-overlapping L-step windows (geometric), or the whole
              series as one right-aligned window when it is shorter than L (padded)

A geometric window keeps its full context and a forecast target of a uniformly drawn number of
patches; a padded series is split into a context and a target of up to a quarter of its length.
The window is then augmented (resampling, amplitude change, censoring, spikes) and laid out as a
:class:`tesseron.model.Batch` row.

Every dataloader worker draws from its own generators seeded with ``(seed, rank, worker)``.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from tesseron.model import FORECAST, MAX_ABS, VISIBLE, Batch

MIN_OBSERVED = 32          # a window needs at least this many observed context steps
NEAR_CONSTANT = 1e-5       # windows whose observed context has a smaller standard deviation are rejected
MAX_ATTEMPTS = 10_000


# ------------------------------------------------------------------------------------- the corpus

class Shard:
    """One memory-mapped ``data-*.arrow`` shard with a ``target`` column (1-D or 2-D lists)."""

    def __init__(self, path: str) -> None:
        import pyarrow as pa
        try:
            table = pa.ipc.open_stream(pa.memory_map(path, "rb")).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(pa.memory_map(path, "rb")).read_all()
        column = table.column("target")
        self.chunks = list(getattr(column, "chunks", [column]))
        t, self.ndim = self.chunks[0].type, 0
        while pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
            self.ndim, t = self.ndim + 1, t.value_type
        self.chunk_ends = np.cumsum([len(c) for c in self.chunks], dtype=np.int64)
        self.n_rows = int(self.chunk_ends[-1])

    @staticmethod
    def offsets(array) -> np.ndarray:
        import pyarrow as pa
        if pa.types.is_fixed_size_list(array.type):
            w = array.type.list_size
            return np.arange(array.offset, array.offset + len(array) + 1, dtype=np.int64) * w
        return np.asarray(array.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)

    def locate(self, row: int):
        c = int(np.searchsorted(self.chunk_ends, row, side="right"))
        return self.chunks[c], row - int(self.chunk_ends[c - 1]) if c else row

    def variate_lengths(self, row: int) -> np.ndarray:
        chunk, local = self.locate(row)
        outer = self.offsets(chunk)
        lo, hi = int(outer[local]), int(outer[local + 1])
        if self.ndim == 1:
            return np.array([hi - lo], dtype=np.int64)
        return np.diff(self.offsets(chunk.values)[lo: hi + 1]).astype(np.int64)

    def read(self, row: int, variate: int) -> np.ndarray:
        """One series as float32, nulls as NaN."""
        chunk, local = self.locate(row)
        outer = self.offsets(chunk)
        lo, hi = int(outer[local]), int(outer[local + 1])
        if self.ndim == 1:
            values = chunk.values.slice(lo, hi - lo)
        else:
            inner = self.offsets(chunk.values)
            j = lo + variate
            values = chunk.values.values.slice(int(inner[j]), int(inner[j + 1]) - int(inner[j]))
        return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float32)


@lru_cache(maxsize=64)
def open_shard(path: str) -> Shard:
    return Shard(path)


def shard_files(directory: Path) -> list[str]:
    state = directory / "state.json"
    if state.is_file():
        files = [e["filename"] for e in json.loads(state.read_text()).get("_data_files", [])]
        if files:
            return files
    return sorted(p.name for p in directory.glob("data-*.arrow"))


class Corpus:
    """Logical datasets (directory names without a ``_YYYY`` suffix), their shards and row counts.

    Row counts are cached as JSON in ``cache_dir`` (default ``<root>/.row_counts``)."""

    def __init__(self, root, cache_dir=None) -> None:
        self.root = Path(root)
        self.cache = Path(cache_dir) if cache_dir else self.root / ".row_counts"
        self.datasets: dict[str, list[str]] = {}
        for d in sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            self.datasets.setdefault(re.sub(r"_\d{4}$", "", d), []).append(d)
        self._layout: dict[str, tuple[list[str], np.ndarray]] = {}
        self._rows: dict[str, int] = {}

    def layout(self, directory: str) -> tuple[list[str], np.ndarray]:
        """Shard filenames of a directory and the cumulative row count after each shard."""
        if directory not in self._layout:
            files = shard_files(self.root / directory)
            path = self.cache / f"{directory}.json"
            rows = None
            if path.is_file():
                saved = json.loads(path.read_text())
                if saved["shards"] == files:
                    rows = saved["rows_per_shard"]
            if rows is None:
                rows = [Shard(str(self.root / directory / f)).n_rows for f in files]
                self.cache.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"shards": files, "rows_per_shard": rows}))
            self._layout[directory] = (files, np.cumsum(rows, dtype=np.int64))
        return self._layout[directory]

    def n_rows(self, dataset: str) -> int:
        if dataset not in self._rows:
            self._rows[dataset] = sum(int(self.layout(d)[1][-1]) for d in self.datasets[dataset])
        return self._rows[dataset]

    def locate(self, dataset: str, row: int) -> tuple[str, int, int]:
        """Row index within a logical dataset -> (shard path, local row, directory)."""
        for d in self.datasets[dataset]:
            files, cum = self.layout(d)
            if row < cum[-1]:
                s = int(np.searchsorted(cum, row, side="right"))
                return str(self.root / d / files[s]), row - int(cum[s - 1]) if s else row, d
            row -= int(cum[-1])
        raise IndexError(row)


@dataclass(frozen=True)
class AuditRow:
    n_windows: float      # admitted windows n_i
    max_len: int
    target_dim: int


def read_audit(path) -> dict[str, AuditRow]:
    """The corpus audit: per logical dataset, admitted windows, longest series and number of variates."""
    num = lambda s: float(s) if s not in ("", "nan") else 0.0  # noqa: E731
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            base = int(num(r["n_windows_L2048_s2048"])) or int(num(r["n_series_channel_independent"]))
            out[r["logical_dataset"]] = AuditRow(base * (1.0 - num(r["pct_series_near_constant"]) / 100.0),
                                                 int(num(r["max_len"])), int(num(r["target_dims"])))
    return out


# ------------------------------------------------------------------------------- window admission

def observed_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values) & (np.abs(values) <= MAX_ABS)


def n_windows(length: int, L: int, p: int) -> int:
    """Non-overlapping L-step windows that leave at least one complete patch to forecast."""
    return 0 if length < L + p else (length - L - p) // L + 1


def contribution(length: int, L: int, p: int) -> int:
    """Windows one series contributes: its geometric windows, or one padded window if shorter than L."""
    n = n_windows(length, L, p)
    return n if n else (1 if length < L else 0)


def near_constant(values: np.ndarray, observed: np.ndarray) -> bool:
    v = values[observed]
    return v.size < 2 or bool(np.sqrt(((v - v.mean()) ** 2).mean()) < NEAR_CONSTANT)


@dataclass(frozen=True)
class Window:
    values: np.ndarray       # context followed by n_future complete patches (geometric), or the observed span (padded)
    observed: np.ndarray
    n_future: int            # complete future patches available (geometric windows)
    padded: bool


class Sampler:
    """Infinite stream of admitted windows."""

    def __init__(self, corpus: Corpus, audit: dict[str, AuditRow], *, L: int, p: int, T_fut: int, alpha: float,
                 synthetic_share: float | None, synthetic_weights: dict | None, rng: np.random.Generator) -> None:
        self.corpus, self.audit, self.L, self.p, self.T_fut, self.rng = corpus, audit, L, p, T_fut, rng
        missing = [n for n in audit if n not in corpus.datasets]
        if missing:
            raise ValueError(f"datasets of the audit missing from the corpus: {missing[:5]}")
        w = {n: (r.n_windows ** alpha if r.n_windows > 0 else 0.0) for n, r in audit.items()}
        total = sum(w.values())
        self.names = [n for n in audit if w[n] / total > 0]
        self.prob = np.array([w[n] / total for n in self.names], dtype=np.float64)
        self.prob /= self.prob.sum()
        if synthetic_share is not None:
            self.prob = self.synthetic_mass(self.names, self.prob, synthetic_share, synthetic_weights or {})
        self.envelope = {n: max(1, audit[n].target_dim) * max(1, n_windows(audit[n].max_len, L, p))
                         for n in self.names}

    @staticmethod
    def synthetic_mass(names, p, share, weights, prefix="synth_"):
        """Give the ``synth_*`` datasets total mass ``share``; a generator's weight is split over its chunks."""
        syn = np.array([n.startswith(prefix) for n in names])
        gens = [re.sub(r"_\d+$", "", n[len(prefix):]) if s else None for n, s in zip(names, syn)]
        chunks = {g: gens.count(g) for g in set(gens) if g is not None}
        w = np.array([float(weights.get(g, weights.get(n[len(prefix):], weights.get(n, 1.0)))) / chunks[g]
                      if s else 1.0 for n, s, g in zip(names, syn, gens)])
        out = np.zeros(len(names))
        out[~syn] = (1.0 - share) * p[~syn] / p[~syn].sum()
        ws = w * syn
        out[syn] = share * ws[syn] / ws[syn].sum()
        return out / out.sum()

    def __iter__(self):
        while True:
            for _ in range(MAX_ATTEMPTS):
                w = self.attempt()
                if w is not None:
                    yield w
                    break
            else:
                raise RuntimeError("no window admitted")

    def attempt(self) -> Window | None:
        L, p, rng = self.L, self.p, self.rng
        name = self.names[int(rng.choice(len(self.names), p=self.prob))]
        n_rows = self.corpus.n_rows(name)
        if n_rows == 0:
            return None
        path, row, _ = self.corpus.locate(name, int(rng.integers(n_rows)))
        shard = open_shard(path)
        # stage 1 (lengths only): accept the row in proportion to the windows it can contribute
        bounds = np.array([max(1, n_windows(int(n), L, p)) for n in shard.variate_lengths(row)], dtype=np.int64)
        total = int(bounds.sum())
        if total == 0 or rng.random() >= total / self.envelope[name]:
            return None
        variate = int(rng.choice(len(bounds), p=bounds / total))
        series = shard.read(row, variate)
        # stage 2 (values read): correct for leading and trailing missing values
        obs = observed_mask(series)
        idx = np.flatnonzero(obs)
        lo, hi = (int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0)
        span = hi - lo
        admitted = contribution(span, L, p)
        if admitted == 0 or rng.random() >= admitted / int(bounds[variate]):
            return None
        n_geo = n_windows(span, L, p)
        if n_geo:
            offset = int(rng.integers(n_geo)) * L
            start = lo + offset
            n_fut = min(self.T_fut, max(0, span - offset - L) // p)
            values = series[start: start + L + n_fut * p]
            observed = obs[start: start + L + n_fut * p]
            if (int(observed[:L].sum()) < MIN_OBSERVED or near_constant(values[:L], observed[:L])
                    or not observed[L:].any()):
                return None
            return Window(values, observed, n_fut, padded=False)
        values, observed = series[lo:hi], obs[lo:hi]
        if not (hi - lo < L and int(observed.sum()) >= MIN_OBSERVED) or near_constant(values, observed):
            return None
        return Window(values, observed, 0, padded=True)


# ------------------------------------------------------------------------------------ augmentation

def augment(values: np.ndarray, observed: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Resampling (p 0.5), amplitude modulation (p 0.3), censoring (p 0.1) and spikes (p 0.1), applied to the
    context and target together."""
    values, observed = np.asarray(values, dtype=np.float32).copy(), np.asarray(observed, dtype=bool).copy()
    n = values.size
    if rng.random() < 0.5:   # resampling: rebuild the window from its last n/r steps, r log-uniform on [1, 4]
        r = float(np.exp(rng.uniform(np.log(1.0), np.log(4.0))))
        src = max(2, int(round(n / r)))
        if src < n:
            sv, so = values[-src:], observed[-src:]
            grid = np.linspace(0.0, src - 1.0, n)
            left = np.floor(grid).astype(np.int64)
            right = np.minimum(left + 1, src - 1)
            new_obs = so[left] & so[right]
            if new_obs.any():
                values = np.where(new_obs, np.interp(grid, np.arange(src, dtype=np.float64), sv), 0.0).astype(np.float32)
                observed = new_obs
    if rng.random() < 0.3:   # amplitude: multiply by a piecewise-linear gain through 1-3 change points
        k = int(rng.integers(1, 4))
        knots = np.concatenate([[0], np.sort(rng.choice(n, size=k, replace=False)), [n - 1]])
        gains = np.exp(rng.uniform(np.log(0.5), np.log(2.0), size=knots.size))
        values = (values * np.interp(np.arange(n), knots, gains)).astype(np.float32)
    if rng.random() < 0.1:   # censoring at the 90-99% (or 1-10%) quantile
        live = values[observed]
        if live.size >= 2:
            q = float(rng.uniform(0.90, 0.99))
            upper = bool(rng.integers(2))
            t = float(np.quantile(live, q if upper else 1.0 - q))
            clipped = np.minimum(values, t) if upper else np.maximum(values, t)
            values = np.where(observed, clipped, values).astype(np.float32)
    if rng.random() < 0.1:   # spikes of 3-10 standard deviations at 0.1-1% of the observed steps
        live = np.flatnonzero(observed)
        sigma = float(values[observed].std()) if live.size >= 2 else 0.0
        if live.size >= 2 and np.isfinite(sigma) and sigma != 0.0:
            count = max(1, int(round(float(rng.uniform(0.001, 0.01)) * live.size)))
            where = rng.choice(live, size=min(count, live.size), replace=False)
            magnitude = rng.uniform(3.0, 10.0, size=where.size)
            sign = rng.choice(np.array([-1.0, 1.0]), size=where.size)
            values = values.copy()
            values[where] += (sign * magnitude * sigma).astype(np.float32)
    return values, observed


# -------------------------------------------------------------------------------- training examples

def training_example(w: Window, rng: np.random.Generator, *, L: int, p: int, H_max: int, T_fut: int,
                     do_augment: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a window into context and target, augment it, and lay it out as (values, observed, mask_kind)."""
    if w.padded:      # short series: the last k steps are the target, k uniform on [1, min(H_max, len // 4)]
        n = w.values.shape[0]
        k = int(rng.integers(1, min(H_max, n // 4) + 1))
        cv, co, tv, to = w.values[: n - k], w.observed[: n - k], w.values[n - k:], w.observed[n - k:]
    else:             # full context; target of n_tail patches, uniform from the first patch that holds data
        has = w.observed[L: L + w.n_future * p].reshape(w.n_future, p).any(axis=-1)
        n_tail = int(rng.integers(int(np.argmax(has)) + 1, min(T_fut, w.n_future) + 1))
        end = L + n_tail * p
        cv, co, tv, to = w.values[:L], w.observed[:L], w.values[L:end], w.observed[L:end]
    if do_augment:
        v, o = augment(np.concatenate([cv, tv]), np.concatenate([co, to]), rng)
        cv, tv, co, to = v[: cv.shape[0]], v[cv.shape[0]:], o[: cv.shape[0]], o[cv.shape[0]:]
    T = L // p + T_fut
    values = np.zeros(T * p, dtype=np.float32)
    observed = np.zeros(T * p, dtype=bool)
    values[L - cv.shape[0]: L], observed[L - cv.shape[0]: L] = cv, co
    values[L: L + tv.shape[0]], observed[L: L + tv.shape[0]] = tv, to
    np.copyto(values, 0.0, where=~observed)
    mask_kind = np.full(T, VISIBLE, dtype=np.int64)
    mask_kind[L // p:] = FORECAST
    return values.reshape(T, p), observed.reshape(T, p), mask_kind


@dataclass(frozen=True)
class DataConfig:
    corpus_root: str
    audit_csv: str
    L: int = 2048
    p: int = 16
    H_max: int = 1024
    alpha: float = 0.5
    synthetic_share: float | None = None
    synthetic_weights: dict | None = None
    augment: bool = True
    seed: int = 42
    cache_dir: str | None = None

    @property
    def T_fut(self) -> int:
        return -(-self.H_max // self.p)


class PretrainStream(IterableDataset):
    """Infinite stream of training examples; each dataloader worker has its own seeded generators."""

    def __init__(self, cfg: DataConfig, rank: int = 0) -> None:
        super().__init__()
        self.cfg, self.rank = cfg, rank

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = 0 if info is None else int(info.id)
        c = self.cfg
        sampler = Sampler(Corpus(c.corpus_root, c.cache_dir), read_audit(c.audit_csv), L=c.L, p=c.p, T_fut=c.T_fut,
                          alpha=c.alpha, synthetic_share=c.synthetic_share, synthetic_weights=c.synthetic_weights,
                          rng=np.random.default_rng([c.seed, self.rank, worker]))
        rng = np.random.default_rng([c.seed, self.rank, worker])      # horizons and augmentation
        for w in sampler:
            yield training_example(w, rng, L=c.L, p=c.p, H_max=c.H_max, T_fut=c.T_fut, do_augment=c.augment)


def collate(examples) -> Batch:
    v, o, m = zip(*examples)
    return Batch(torch.from_numpy(np.stack(v)), torch.from_numpy(np.stack(o)), torch.from_numpy(np.stack(m)))


def make_loader(cfg: DataConfig, batch_size: int, num_workers: int = 12, rank: int = 0) -> DataLoader:
    return DataLoader(PretrainStream(cfg, rank), batch_size=batch_size, num_workers=num_workers, collate_fn=collate,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
                      prefetch_factor=4 if num_workers > 0 else None)
