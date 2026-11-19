"""Pretraining.

    python -m tesseron.train --config configs/tesseron.json --seed 42

Writes ``<out>/<run>/``: ``train_log.jsonl``, ``ckpt_last.pt`` (resumable), the weight snapshots of the last
steps, and ``ckpt_avg8.pt``, their average, which is the model that is evaluated.

The loss (paper Section 3.4) is a pinball loss over the nine quantile levels in normalized space, on the
forecast steps only, with the median weighted 8 times the other levels and a horizon weight
w_t proportional to ln H_max - ln t (Kairos), normalized to mean 1 and floored at 0.25. Targets are clipped to
+-20 normalized units, and the loss-side scale is floored at 1e-3 times the absolute context mean.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from tesseron.data import DataConfig, make_loader
from tesseron.model import MEDIAN, Batch, build_model

TARGET_CLIP = 20.0
SCALE_FLOOR_REL = 1e-3
MEDIAN_WEIGHT = 8.0
HORIZON_FLOOR = 0.25


# --------------------------------------------------------------------------------------------- loss

def horizon_weights(H: int, floor: float = HORIZON_FLOOR, dtype=torch.float32, device=None) -> torch.Tensor:
    """(ln H - ln t) / H over the H forecast steps, normalized to mean 1, floored and renormalized."""
    t = torch.linspace(1.0 + 1e-5, H - 1e-3, H, dtype=dtype, device=device)
    w = (torch.log(torch.tensor(float(H), dtype=dtype, device=device)) - torch.log(t)) / H
    w = w / w.mean().clamp_min(1e-12)
    w = w.clamp_min(floor)
    return w / w.mean()


def level_weights(dtype=torch.float32, device=None) -> torch.Tensor:
    v = torch.ones(9, dtype=dtype, device=device)
    v[MEDIAN] = MEDIAN_WEIGHT
    return v / v.mean()


def forecast_loss(model, pred: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Weighted pinball loss of the forecast tokens. ``pred`` is the model output in data space."""
    _, mean, std = model.normalize(batch)
    std = torch.maximum(std, mean.abs() * SCALE_FLOOR_REL)
    pred = (pred - mean.unsqueeze(-1)) / std.unsqueeze(-1)
    T_ctx, T_fut, p = model.T_ctx, model.T_fut, model.p
    target = ((batch.values[:, T_ctx:] - mean) / std).clamp(-TARGET_CLIP, TARGET_CLIP)   # (B, T_fut, p)
    weight = batch.observed[:, T_ctx:].to(pred.dtype)
    weight = weight * horizon_weights(T_fut * p, dtype=pred.dtype, device=pred.device).view(T_fut, p)
    err = target.unsqueeze(-1) - pred[:, T_ctx:]
    lv = model.quantile_levels.to(pred.dtype)
    per_level = torch.maximum(lv * err, (lv - 1.0) * err)
    per_pos = (per_level * level_weights(pred.dtype, pred.device)).mean(dim=-1)
    denom = weight.sum()
    return torch.where(denom > 0, (per_pos * weight).sum() / denom.clamp_min(1.0),
                       torch.zeros((), dtype=per_pos.dtype, device=per_pos.device))


# ---------------------------------------------------------------------------------------- optimizer

class MuonAdamW:
    """Muon on the fc1/fc2 weight matrices of the mixer blocks, AdamW on all other parameters
    (decay on matrices only). Muon's step is rescaled to AdamW's update RMS (``match_rms_adamw``)."""

    def __init__(self, model, lr, weight_decay, betas, lr_mult):
        muon, decay, no_decay = [], [], []
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith("layers.") and name.endswith((".fc1.weight", ".fc2.weight")):
                muon.append(p)
            else:
                (decay if p.ndim >= 2 else no_decay).append(p)
        self.muon = torch.optim.Muon(muon, lr=lr * lr_mult, weight_decay=weight_decay, momentum=0.95,
                                     adjust_lr_fn="match_rms_adamw")
        self.adam = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                       {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=betas)
        for g in self.muon.param_groups:
            g["lr_scale"] = lr_mult
        for g in self.adam.param_groups:
            g["lr_scale"] = 1.0

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adam.param_groups

    def step(self):
        self.muon.step()
        self.adam.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])


def build_optimizer(model, c: "TrainConfig"):
    if c.optimizer == "muon":
        return MuonAdamW(model, c.lr, c.weight_decay, (0.9, 0.95), c.muon_lr_mult)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": c.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=c.lr, betas=(0.9, 0.95))


def lr_at(step: int, lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Linear warm-up, then cosine decay to ``min_lr``."""
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / (warmup + 1)
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


# --------------------------------------------------------------------------------------------- run

@dataclass
class TrainConfig:
    run_name: str
    model: dict                   # model_class, L, H_max, p, d, n_layers, plan, n_heads (see tesseron.model.build_model)
    corpus_root: str
    audit_csv: str
    steps: int = 762_646
    seed: int = 42
    global_batch: int = 256
    lr: float = 1e-3
    min_lr_frac: float = 0.1
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    optimizer: str = "muon"       # muon | adamw
    muon_lr_mult: float = 4.0
    alpha: float = 0.5            # dataset sampling temperature
    synthetic_share: float | None = 0.25
    synthetic_weights: dict | None = field(default_factory=lambda: {"ou": 2.0})
    augment: bool = True
    snapshot_every: int = 5000
    snapshot_count: int = 8
    ckpt_every: int = 10_000
    precision: str = "bf16"
    num_workers: int = 12
    log_every: int = 100
    out_root: str = "results/pretrain"


def snapshot_steps(total: int, every: int, count: int) -> list[int]:
    """The last ``count`` multiples of ``every`` counting back from ``total`` (completed-step counts)."""
    if every <= 0 or count <= 0:
        return []
    return [total - (count - 1) * every + i * every for i in range(count)]


def checkpoint_config(c: TrainConfig) -> dict:
    """What ``tesseron.model.load_model`` reads, plus the full training configuration."""
    m = {"model_class": "EchoMixer" if c.model.get("plan") else "Mixer", "L": 2048, "H_max": 1024, **c.model}
    return {**m, "train": asdict(c)}


def average_snapshots(run_dir: Path) -> Path:
    """Average the weight snapshots (in float64) into ``ckpt_avg<k>.pt``."""
    paths = sorted((run_dir / "snapshots").glob("snap_*.pt"))
    snaps = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    avg = {}
    for k, t0 in snaps[0]["model"].items():
        if t0.is_floating_point():
            acc = torch.zeros(t0.shape, dtype=torch.float64)
            for s in snaps:
                acc += s["model"][k].to(torch.float64)
            avg[k] = (acc / len(snaps)).to(t0.dtype)
        else:
            avg[k] = t0.clone()
    out = run_dir / f"ckpt_avg{len(snaps)}.pt"
    torch.save({"step": max(int(s["step"]) for s in snaps), "model": avg, "config": snaps[-1]["config"],
                "averaged_from": [int(s["step"]) for s in snaps], "kind": "average"}, out)
    return out


def train(c: TrainConfig, resume: bool = False) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(c.out_root) / c.run_name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(c.seed)
    model = build_model({"L": 2048, "H_max": 1024, **c.model}).to(device)
    opt = build_optimizer(model, c)
    cfg = checkpoint_config(c)
    start = 0
    if resume:
        ck = torch.load(out / "ckpt_last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start = int(ck["step"])
    # a resumed run cannot replay its sampler (draws are i.i.d.), so the stream is re-seeded at the resume step
    data = DataConfig(c.corpus_root, c.audit_csv, p=c.model["p"], alpha=c.alpha, synthetic_share=c.synthetic_share,
                      synthetic_weights=c.synthetic_weights, augment=c.augment, seed=c.seed + start)
    batches = iter(make_loader(data, c.global_batch, c.num_workers))
    (out / "config.json").write_text(json.dumps({**cfg, "n_parameters": model.count_parameters(),
                                                 "torch": torch.__version__}, indent=2))
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.precision == "bf16" and device.type == "cuda")
    warmup, min_lr = int(round(c.warmup_frac * c.steps)), c.lr * c.min_lr_frac
    snaps = set(snapshot_steps(c.steps, c.snapshot_every, c.snapshot_count))
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.monotonic()
    for step in range(start, c.steps):
        lr = lr_at(step, c.lr, min_lr, warmup, c.steps)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        batch = next(batches).to(device)
        with autocast:
            pred = model(batch)
        loss = forecast_loss(model, pred, batch)
        loss.backward()
        value = loss.detach().item()
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite loss at step {step}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % c.log_every == 0 or step + 1 == c.steps:
            rec = {"step": step, "loss": value, "lr": lr, "grad_norm": grad_norm, "elapsed_s": time.monotonic() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step + 1 in snaps:
            (out / "snapshots").mkdir(exist_ok=True)
            state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            torch.save({"step": step + 1, "model": state, "config": cfg, "kind": "snapshot"},
                       out / "snapshots" / f"snap_{step + 1:07d}.pt")
        if c.ckpt_every and (step + 1) % c.ckpt_every == 0 or step + 1 == c.steps:
            torch.save({"step": step + 1, "model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg},
                       out / "ckpt_last.pt")
    log.close()
    return average_snapshots(out) if snaps else out / "ckpt_last.pt"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Pretrain a Tesseron model.")
    ap.add_argument("--config", required=True, help="configs/<model>.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=None, help="override the configured step count")
    ap.add_argument("--corpus-root", default=os.environ.get("TESSERON_CORPUS"))
    ap.add_argument("--out-root", default="results/pretrain")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.config).read_text())
    corpus = a.corpus_root or spec.get("corpus_root")
    if not corpus:
        raise SystemExit("set --corpus-root or TESSERON_CORPUS")
    tc = TrainConfig(run_name=f"{Path(a.config).stem}_s{a.seed}", model=spec["model"], corpus_root=corpus,
                     audit_csv=str(Path(corpus) / spec["audit_csv"]) if "audit_csv" in spec else spec["audit_path"],
                     seed=a.seed, out_root=a.out_root, **spec.get("train", {}))
    if a.steps:
        tc.steps = a.steps
    print("wrote", train(tc, resume=a.resume))


if __name__ == "__main__":
    main()
