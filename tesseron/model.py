"""Tesseron and Tesseron-Lag: the complete model in one file.

Tesseron is a pretrained patch MLP-Mixer for probabilistic forecasting. A context of ``L`` steps is
normalized, cut into patches of ``p`` steps and embedded; ``H_max / p`` learned forecast tokens are
appended; ``n_blocks`` gated mixer blocks mix across tokens and then across channels; a shared head
maps every forecast token to ``p`` steps of nine non-crossing quantiles. Every horizon up to ``H_max``
is a slice of the same output, so one forward pass serves any horizon.

Tesseron-Lag (:class:`TesseronLag`) adds explicit periodic lag features to the embedding, uses an
attention-heavy block plan, and mixes the median quantile with anchors such as the last cycle.

The forward pass follows the equations of the paper (Section 3.3). Its sequence of tensor operations
is the one whose cost the paper measures (171 framework-level operations for one Tesseron forecast,
192 with flip equivariance and the clamp), so changes here change the reported operation counts.

Inference::

    model = load_model("ckpt_avg8.pt")
    batch = make_batch([context_1, context_2], model)       # 1-D numpy arrays
    q = model.forecast(batch, horizon=48)                   # (B, 48, 9), flip + clamp
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIAN = QUANTILE_LEVELS.index(0.5)
MIN_SPREAD = 1e-6        # floor on each quantile increment, keeps adjacent quantiles distinct
EPS = 1e-5               # the standard deviation of the context is floored at EPS
MAX_ABS = 1e16           # larger magnitudes are treated as missing values

# token kinds in Batch.mask_kind
VISIBLE, FORECAST, INFILL = 0, 1, 2


# --------------------------------------------------------------------------------------- input

@dataclass(frozen=True)
class Batch:
    """A window in patch form.

    values:    (B, T, p) float, unnormalized; zero where not observed.
    observed:  (B, T, p) bool, True where the time step exists in the series.
    mask_kind: (B, T) int64, VISIBLE for context tokens, FORECAST for forecast tokens, INFILL for
               context tokens hidden during pretraining.
    """

    values: Tensor
    observed: Tensor
    mask_kind: Tensor

    @property
    def is_masked(self) -> Tensor:
        return self.mask_kind != VISIBLE

    @property
    def is_infill(self) -> Tensor:
        return self.mask_kind == INFILL

    def to(self, device) -> "Batch":
        return Batch(self.values.to(device), self.observed.to(device), self.mask_kind.to(device))


def make_batch(contexts, model: "Tesseron", device: str | None = None) -> Batch:
    """Inference batch from a list of 1-D context arrays.

    A context longer than ``L`` keeps its last ``L`` steps; a shorter one is right-aligned and padded.
    Non-finite values and values above ``MAX_ABS`` in magnitude count as missing.
    """
    L, p, T_ctx, T = model.L, model.p, model.T_ctx, model.T
    values = np.zeros((len(contexts), T * p), dtype=np.float32)
    observed = np.zeros((len(contexts), T * p), dtype=bool)
    for i, c in enumerate(contexts):
        c = np.asarray(c, dtype=np.float32).reshape(-1)[-L:]
        ok = np.isfinite(c) & (np.abs(c) <= MAX_ABS)
        values[i, L - c.size: L] = np.where(ok, c, 0.0)
        observed[i, L - c.size: L] = ok
    mask_kind = np.full((len(contexts), T), VISIBLE, dtype=np.int64)
    mask_kind[:, T_ctx:] = FORECAST
    batch = Batch(torch.from_numpy(values.reshape(-1, T, p)), torch.from_numpy(observed.reshape(-1, T, p)),
                  torch.from_numpy(mask_kind))
    return batch.to(device) if device is not None else batch


# ------------------------------------------------------------------------------ building blocks

class TokenMixing(nn.Module):
    """Gated MLP across the T token positions, pre-normalized and residual."""

    def __init__(self, n_tokens: int, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(n_tokens, 2 * n_tokens)
        self.fc2 = nn.Linear(2 * n_tokens, n_tokens)
        self.gate = nn.Linear(n_tokens, n_tokens)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:                    # (B, T, d)
        h = self.norm(x).transpose(1, 2)                       # (B, d, T)
        h = self.fc2(self.drop(F.gelu(self.fc1(h))))
        h = h * F.softmax(self.gate(h), dim=-1)
        return x + h.transpose(1, 2)


class ChannelMixing(nn.Module):
    """Gated MLP across the d channels of each token, pre-normalized and residual."""

    def __init__(self, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)
        self.gate = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        h = h * F.softmax(self.gate(h), dim=-1)
        return x + h


class MixerBlock(nn.Module):
    """Token mixing, then channel mixing."""

    def __init__(self, n_tokens: int, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.token = TokenMixing(n_tokens, d, dropout)
        self.channel = ChannelMixing(d, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.channel(self.token(x))


def rope_tables(T: int, head_dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    h = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], dim=-1) * sin


class Attention(nn.Module):
    """Bidirectional multi-head self-attention with rotary position embeddings, pre-normalized and residual."""

    def __init__(self, n_tokens: int, d: int, n_heads: int) -> None:
        super().__init__()
        assert d % n_heads == 0 and (d // n_heads) % 2 == 0, "head dimension must be an even divisor of d"
        self.n_heads, self.dh = n_heads, d // n_heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        cos, sin = rope_tables(n_tokens, self.dh)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, T, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = self.cos.to(q.dtype), self.sin.to(q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return x + self.proj(o.transpose(1, 2).reshape(B, T, d))


class AttentionBlock(nn.Module):
    """Attention across tokens, then channel mixing."""

    def __init__(self, n_tokens: int, d: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = Attention(n_tokens, d, n_heads)
        self.channel = ChannelMixing(d, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.channel(self.attn(x))


def build_quantiles(raw: Tensor) -> Tensor:
    """Nine non-crossing quantiles from raw head outputs (..., 9): the median, plus softplus increments
    accumulated outward from it."""
    median = raw[..., MEDIAN: MEDIAN + 1]
    up = F.softplus(raw[..., MEDIAN + 1:]) + MIN_SPREAD
    upper = median + torch.cumsum(up, dim=-1)
    down = F.softplus(raw[..., :MEDIAN].flip(-1)) + MIN_SPREAD
    lower = (median - torch.cumsum(down, dim=-1)).flip(-1)
    return torch.cat([lower, median, upper], dim=-1)


# ----------------------------------------------------------------------------------------- Tesseron

class Tesseron(nn.Module):
    """Tesseron: L=2048, H_max=1024, p=16, d=144, five mixer blocks (1,517,280 parameters).

    Tesseron-Tiny is ``p=32, d=120`` (669,048) and the patch-32 baseline ``p=32, d=208`` (1,483,312).
    """

    def __init__(self, L: int = 2048, H_max: int = 1024, p: int = 16, d: int = 144, n_blocks: int = 5,
                 dropout: float = 0.0) -> None:
        super().__init__()
        assert L % p == 0 and H_max % p == 0
        self.L, self.H_max, self.p, self.d, self.Q = L, H_max, p, d, len(QUANTILE_LEVELS)
        self.T_ctx, self.T_fut = L // p, H_max // p
        self.T = self.T_ctx + self.T_fut
        self.embed_in = nn.Linear(2 * p, d)                    # [patch values * mask ; mask] -> d
        self.embed_res = nn.Linear(d, d)
        self.mask_tokens = nn.Parameter(torch.zeros(2, d))    # [forecast token, infill token]
        self.layers = nn.ModuleList(self.make_blocks(n_blocks, dropout))
        self.head_res = nn.Linear(d, d)
        self.head_out = nn.Linear(d, p * self.Q)
        self.register_buffer("quantile_levels", torch.tensor(QUANTILE_LEVELS, dtype=torch.float32))
        nn.init.normal_(self.mask_tokens, std=0.02)           # last, so a seed gives the original initialization

    def make_blocks(self, n_blocks: int, dropout: float) -> list[nn.Module]:
        return [MixerBlock(self.T, self.d, dropout) for _ in range(n_blocks)]

    def count_parameters(self) -> int:
        return sum(t.numel() for t in self.parameters())

    # -- forward pass

    def normalize(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
        """Instance normalization with the mean and standard deviation of the observed, unmasked context."""
        valid = batch.observed.clone()
        valid &= ~batch.is_masked.unsqueeze(-1)
        ctx = torch.zeros_like(valid)
        ctx[:, : self.T_ctx, :] = True
        valid &= ctx
        w = valid.to(batch.values.dtype)
        n = w.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        mean = (batch.values * w).sum(dim=(1, 2), keepdim=True) / n
        var = ((batch.values - mean) ** 2 * w).sum(dim=(1, 2), keepdim=True) / n
        std = var.clamp_min(EPS * EPS).sqrt()
        return (batch.values - mean) / std, mean, std

    def embed(self, x_norm: Tensor, batch: Batch) -> Tensor:
        """Context patches through the residual embedding; forecast tokens are copies of a learned vector."""
        obs = batch.observed[:, : self.T_ctx].to(x_norm.dtype)
        h = self.embed_in(torch.cat([x_norm[:, : self.T_ctx] * obs, obs], dim=-1))
        h = F.silu(self.embed_res(h)) + h                                          # (B, T_ctx, d)
        infill = self.mask_tokens[1].to(h.dtype)
        h = torch.where(batch.is_infill[:, : self.T_ctx].unsqueeze(-1), infill.expand_as(h), h)
        fut = self.mask_tokens[0].to(h.dtype).expand(h.shape[0], self.T_fut, self.d)
        return torch.cat([h, fut], dim=1)                                          # (B, T, d)

    def head(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Raw quantile outputs (B, T, p, 9), and the hidden state after the head's residual layer."""
        h = F.silu(self.head_res(h)) + h
        return self.head_out(h).reshape(h.shape[0], self.T, self.p, self.Q), h

    def forward(self, batch: Batch) -> Tensor:
        """Quantiles in data space for every token, (B, T, p, 9)."""
        x_norm, mean, std = self.normalize(batch)
        h = self.embed(x_norm, batch)
        for layer in self.layers:
            h = layer(h)
        q = build_quantiles(self.head(h)[0])
        return q * std.unsqueeze(-1) + mean.unsqueeze(-1)

    # -- inference

    @torch.no_grad()
    def predict(self, batch: Batch, horizon: int) -> Tensor:
        """Quantiles of the first ``horizon`` forecast steps, (B, horizon, 9), from one forward pass."""
        assert 1 <= horizon <= self.H_max
        q = self(batch)[:, self.T_ctx:]
        return q.reshape(q.shape[0], self.T_fut * self.p, self.Q)[:, :horizon]

    @torch.no_grad()
    def forecast(self, batch: Batch, horizon: int, flip: bool = True, clamp: bool = True) -> Tensor:
        """The scored inference configuration.

        Flip equivariance runs the series and its negation as one batch of two and averages
        q_tau(x) with -q_{1-tau}(-x). The clamp sets negative quantiles to zero when every observed
        context value is non-negative.
        """
        if flip:
            B = batch.values.shape[0]
            both = Batch(torch.cat([batch.values, -batch.values], 0),
                         torch.cat([batch.observed, batch.observed], 0),
                         torch.cat([batch.mask_kind, batch.mask_kind], 0))
            q2 = self.predict(both, horizon)
            q = 0.5 * (q2[:B] - q2[B:].flip(-1))
        else:
            q = self.predict(batch, horizon)
        if clamp:
            ok = (batch.values >= 0) | ~batch.observed
            nonneg = batch.observed.flatten(1).any(1) & ok.flatten(1).all(1)
            q = torch.where(nonneg[:, None, None], q.clamp_min(0), q)
        return q


# ------------------------------------------------------------------------------------- Tesseron-Lag

LAG_BANDS = ((2, 32), (32, 256), (256, 1025))   # [lo, hi) lag bands; the long band is capped at L // 2
N_ANCHORS = 2 + len(LAG_BANDS)                  # context mean, last value, one cycle anchor per band
MIN_OVERLAP = 8                                 # a lag needs at least this many observed pairs


def normalized_difference(x: Tensor, m: Tensor) -> Tensor:
    """YIN normalized difference d'(l) for every lag l < L, (B, L): about 1 for an aperiodic series,
    near 0 at a period, +inf where the lag is unusable. ``x`` must be zero where ``m`` is 0."""
    x, m = x.float() * m.float(), m.float()
    L = x.shape[-1]
    X, M, X2 = torch.fft.rfft(torch.stack([x, m, x * x]), n=2 * L, dim=-1).unbind(0)
    prods = torch.stack([X * X.conj(), M * M.conj(), X2 * M.conj(), M * X2.conj()])
    r, cnt, e1, e2 = torch.fft.irfft(prods, n=2 * L, dim=-1)[..., :L].unbind(0)
    cnt = cnt.round()
    d = ((e1 + e2 - 2.0 * r) / cnt.clamp_min(1.0)).clamp_min(0.0)
    lags = torch.arange(L, device=x.device)
    cum = torch.cumsum(d[:, 1:], dim=-1) / lags[1:].to(d.dtype)
    dn = torch.ones_like(d)
    dn[:, 1:] = d[:, 1:] / cum.clamp_min(1e-8)
    valid = (2 * lags.unsqueeze(0) <= m.sum(dim=-1, keepdim=True)) & (cnt >= MIN_OVERLAP)
    return torch.where(valid, dn, torch.full_like(dn, float("inf")))


_BAND_INDEX: dict = {}


def band_index(L: int, device) -> tuple[Tensor, Tensor]:
    """(K, W) gather index into d' for each lag band (L pads shorter bands) and the lag of each entry."""
    key = (L, str(device))
    if key not in _BAND_INDEX:
        spans = [(lo, min(hi, L // 2 + 1)) for lo, hi in LAG_BANDS]
        W = max(max(hi - lo, 1) for lo, hi in spans)
        g = torch.full((len(spans), W), L, dtype=torch.long)
        lag = torch.zeros((len(spans), W), dtype=torch.long)
        for k, (lo, hi) in enumerate(spans):
            lag[k] = lo
            if hi > lo:
                g[k, : hi - lo] = torch.arange(lo, hi)
                lag[k, : hi - lo] = torch.arange(lo, hi)
        _BAND_INDEX[key] = (g.to(device), lag.to(device))
    return _BAND_INDEX[key]


def pick_lags(x: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
    """The best lag in each band, (B, K) int64, and its confidence clamp(1 - d', 0, 1), (B, K)."""
    dn = normalized_difference(x, m)
    B, L = dn.shape
    gidx, lag_of = band_index(L, x.device)
    seg = torch.cat([dn, torch.full_like(dn[:, :1], float("inf"))], dim=-1)[:, gidx]   # (B, K, W)
    val, j = seg.min(dim=-1)
    lag = torch.gather(lag_of.expand(B, -1, -1), 2, j.unsqueeze(-1)).squeeze(-1)
    return lag, (1.0 - val).clamp(0.0, 1.0)


def lag_sources(lags: Tensor, L: int, H: int) -> Tensor:
    """(B, K, L + H) context index one lag earlier for every step; forecast steps tile the last cycle."""
    t = torch.arange(L + H, device=lags.device).view(1, 1, -1)
    l = lags.unsqueeze(-1).clamp_min(1)
    h = (t - L).clamp_min(0)
    k = torch.where(t >= L, torch.div(h + l, l, rounding_mode="floor"), torch.ones_like(t))
    return t - k * l


def gather_context(x: Tensor, m: Tensor, src: Tensor) -> tuple[Tensor, Tensor]:
    """Values (zero where invalid) and validity of the context at indices ``src``, (B, K, N)."""
    L = x.shape[-1]
    idx = src.clamp(0, L - 1)
    xv = torch.gather(x.unsqueeze(1).expand(-1, src.shape[1], -1), 2, idx)
    mv = torch.gather(m.unsqueeze(1).expand(-1, src.shape[1], -1), 2, idx)
    valid = (src >= 0) & mv
    return xv * valid.to(xv.dtype), valid


class TesseronLag(Tesseron):
    """Tesseron-Lag: L=2048, H_max=1024, p=16, d=152, blocks AAMAAM with 4 heads (1,531,909 parameters).

    Every token also receives, for each of three lag bands, the series value one detected period
    earlier and a confidence (forecast tokens see the last observed cycle tiled). The median quantile
    of each forecast step is shifted by a softmax-weighted mix of anchors: zero (the context mean),
    the last observed value, and per band the median of the last three cycles.
    """

    def __init__(self, L: int = 2048, H_max: int = 1024, p: int = 16, d: int = 152, plan: str = "AAMAAM",
                 n_heads: int = 4, dropout: float = 0.0) -> None:
        self.plan, self.n_heads = plan, n_heads
        super().__init__(L, H_max, p, d, len(plan), dropout)
        self.embed_in = nn.Linear((2 + 2 * len(LAG_BANDS)) * p, d)
        self.anchor_logits = nn.Linear(d, N_ANCHORS)

    def make_blocks(self, n_blocks: int, dropout: float) -> list[nn.Module]:
        return [MixerBlock(self.T, self.d, dropout) if c == "M" else AttentionBlock(self.T, self.d, self.n_heads, dropout)
                for c in self.plan]

    def lag_features(self, x_norm: Tensor, batch: Batch) -> dict[str, Tensor]:
        keep = batch.observed[:, : self.T_ctx] & ~batch.is_masked[:, : self.T_ctx].unsqueeze(-1)
        B = x_norm.shape[0]
        x = (x_norm[:, : self.T_ctx] * keep).reshape(B, self.L).float()
        m = keep.reshape(B, self.L)
        lags, conf = pick_lags(x, m)
        src = lag_sources(lags, self.L, self.H_max)                                # (B, K, L + H)
        N, H = src.shape[-1], self.H_max
        fsrc, l = src[..., self.L:], lags.unsqueeze(-1)
        g, gv = gather_context(x, m, torch.cat([src, fsrc - l, fsrc - 2 * l], dim=-1))
        lag_val, valid = g[..., :N], gv[..., :N]
        # anchors for the forecast steps: the median of the last three cycles where all three exist
        e0, v0 = lag_val[..., self.L:], valid[..., self.L:]
        e1, v1 = g[..., N:N + H], gv[..., N:N + H]
        e2, v2 = g[..., N + H:], gv[..., N + H:]
        med3 = e0 + e1 + e2 - torch.maximum(torch.maximum(e0, e1), e2) - torch.minimum(torch.minimum(e0, e1), e2)
        cycle = torch.where(v0 & v1 & v2, med3, e0)                                # (B, K, H)
        pos = torch.arange(self.L, device=x.device).expand_as(m)
        last = torch.where(m, pos, torch.full_like(pos, -1)).amax(dim=-1)
        has = last >= 0
        naive = torch.gather(x, 1, last.clamp_min(0).unsqueeze(-1)).squeeze(-1) * has
        anchors = torch.cat([torch.zeros(B, 1, H, device=x.device), naive.view(B, 1, 1).expand(B, 1, H), cycle], dim=1)
        anchor_ok = torch.cat([torch.ones(B, 1, H, dtype=torch.bool, device=x.device),
                               has.view(B, 1, 1).expand(B, 1, H), v0], dim=1)
        return {"lag_val": lag_val, "valid": valid, "conf": conf, "anchors": anchors, "anchor_ok": anchor_ok}

    def embed(self, x_norm: Tensor, batch: Batch, f: dict[str, Tensor] | None = None) -> Tensor:
        f = self.lag_features(x_norm, batch) if f is None else f
        B, dt, p, K2 = x_norm.shape[0], x_norm.dtype, self.p, 2 * len(LAG_BANDS)
        vc = f["valid"].to(f["lag_val"].dtype) * f["conf"].unsqueeze(-1)
        ch = torch.cat([f["lag_val"], vc], dim=1).transpose(1, 2).to(dt)           # (B, L + H, 2K)
        ch = ch.reshape(B, self.T, p, K2).transpose(2, 3).reshape(B, self.T, K2 * p)
        obs = batch.observed[:, : self.T_ctx].to(dt)
        ctx = torch.cat([x_norm[:, : self.T_ctx] * obs, obs, ch[:, : self.T_ctx]], dim=-1)
        fut = torch.cat([torch.zeros(B, self.T_fut, 2 * p, dtype=dt, device=x_norm.device), ch[:, self.T_ctx:]], dim=-1)
        h = self.embed_in(torch.cat([ctx, fut], dim=1))
        h = F.silu(self.embed_res(h)) + h                                          # (B, T, d)
        infill = self.mask_tokens[1].to(h.dtype)
        is_inf = torch.zeros(B, self.T, dtype=torch.bool, device=h.device)
        is_inf[:, : self.T_ctx] = batch.is_infill[:, : self.T_ctx]
        h = torch.where(is_inf.unsqueeze(-1), infill.expand_as(h), h)
        is_fut = torch.zeros(B, self.T, 1, dtype=h.dtype, device=h.device)
        is_fut[:, self.T_ctx:] = 1.0
        return h + is_fut * self.mask_tokens[0].to(h.dtype)

    def forward(self, batch: Batch) -> Tensor:
        x_norm, mean, std = self.normalize(batch)
        f = self.lag_features(x_norm, batch)
        h = self.embed(x_norm, batch, f)
        for layer in self.layers:
            h = layer(h)
        raw, h = self.head(h)
        B = h.shape[0]
        logits = self.anchor_logits(h[:, self.T_ctx:]).float().unsqueeze(2).expand(B, self.T_fut, self.p, N_ANCHORS)
        ok = f["anchor_ok"].transpose(1, 2).reshape(B, self.T_fut, self.p, N_ANCHORS)
        a = f["anchors"].transpose(1, 2).reshape(B, self.T_fut, self.p, N_ANCHORS)
        mix = (torch.softmax(logits.masked_fill(~ok, float("-inf")), dim=-1) * a).sum(-1)
        raw = raw.float()                                   # the anchor is added in fp32
        add = torch.zeros_like(raw)
        add[:, self.T_ctx:, :, MEDIAN] = mix
        q = build_quantiles(raw + add)
        return q * std.unsqueeze(-1) + mean.unsqueeze(-1)


# ---------------------------------------------------------------------------------------- loading

def build_model(cfg: dict) -> Tesseron:
    """Model from a configuration dict (``configs/*.json`` "model_args", or a checkpoint's config)."""
    if cfg.get("model_class") == "EchoMixer" or cfg.get("plan"):
        return TesseronLag(L=cfg.get("L", 2048), H_max=cfg.get("H_max", 1024), p=cfg["p"], d=cfg["d"],
                           plan=cfg["plan"], n_heads=cfg["n_heads"])
    return Tesseron(L=cfg.get("L", 2048), H_max=cfg.get("H_max", 1024), p=cfg["p"], d=cfg["d"],
                    n_blocks=cfg["n_layers"])


def load_model(path: str, device: str = "cpu") -> Tesseron:
    """Load a checkpoint written by ``train.py`` (or by the original training code, whose channel-mixing
    modules were named ``feature``)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"])
    state = {k.replace(".feature.", ".channel."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    return model.to(device).eval()
