"""One adapter per timed model: load it, build a device-resident input, run one forecast call.

Every adapter follows the comparison model's official inference code and its published inference
configuration; ``notes`` states where the timed call differs from the configuration behind the model's
GIFT-Eval score. The packages of different models conflict, so each family runs in its own environment
(``environments.txt``); every adapter imports its package lazily.

Model specs (``build_adapter``)::

    tesseron:<checkpoint>[:single|:flip|:flipclamp]      our models (default flipclamp, the scored configuration)
    chronos-bolt-{tiny,mini,small,base}  chronos-{small,base}  chronos2
    flowstate  flowstate-r1.1  moirai2-small  timesfm2.5[:noflip]  kairos-{10m,23m}[:noflip]
    ttm-r2[:<ctx>-<H>]  ttm-r2b:<branch>  ttm-r3[:<ctx>-<H>]  ttm-r3-lite[:<ctx>-<H>]
    timessm-2.5m  toto2-4m  timestral-5m[:noflip]  goia-nano  tinycast[:flip]  rmoirai2
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HORIZONS = (48, 720)
HF = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
SNAP = {  # pinned Hugging Face revisions
    "timessm": ("IUseAMouse/timessm-2.5m", "b0c5f6894652823201e56b82020dda55e39c57fb"),
    "toto2-4m": ("Datadog/Toto-2.0-4m", "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9"),
    "timestral-5m": ("mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"),
    "flowstate-r1.1": ("ibm-granite/granite-timeseries-flowstate-r1", "b80e0f1b1c2d90edebe3d4f243ad046a3f935daa"),
    "goia": ("gredio/goia-forecast-nano-v0", "a3d17d826118003e8e5f54addfc04fe39e966398"),
}
RMOIRAI2_CODE = Path(os.environ.get("RMOIRAI2_CODE", "external/recursive-tsfm"))
RMOIRAI2_SNAP = ("emiliocantuc/recursive-moirai-2", "0a6429521a0b4155127acac54445d63e62a2d17b")
FP32_NOTE = "published dtype float32 (protocol --precision not applied)"


def snapshot(key: str) -> Path:
    repo, rev = SNAP[key]
    p = HF / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not p.is_dir():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(repo, revision=rev))
    return p


# ------------------------------------------------------------------------------- frozen contexts

_CONTEXTS: np.ndarray | None = None


def load_contexts(path) -> None:
    """The frozen GIFT-Eval contexts every model receives (``data/bench_contexts_L1024.npz``)."""
    global _CONTEXTS
    _CONTEXTS = np.load(path, allow_pickle=False)["windows"]


def _context(batch_size: int, context_len: int) -> np.ndarray:
    """The first ``batch_size`` frozen windows, keeping their last ``context_len`` steps."""
    if _CONTEXTS is None:
        raise RuntimeError("call load_contexts() first")
    if batch_size > _CONTEXTS.shape[0] or context_len > _CONTEXTS.shape[1]:
        raise ValueError(f"the frozen contexts are {_CONTEXTS.shape}; asked for ({batch_size}, {context_len})")
    return _CONTEXTS[:batch_size, -context_len:].copy()


# ------------------------------------------------------------------------------------- adapters

class UnsupportedHorizon(RuntimeError):
    """The checkpoint fixes the horizon; recorded as ``unsupported`` for that cell."""


@dataclass
class Spec:
    label: str
    family: str
    probabilistic: bool
    pip: tuple[str, ...] = ()
    native_context: int | None = None
    notes: str = ""


class Adapter:
    spec: Spec

    def load(self, device: str, precision: str) -> None:
        raise NotImplementedError

    def param_count(self) -> int | None:
        return None

    def call_path(self) -> str:
        raise NotImplementedError

    def prepare_input(self, batch_size: int, context_len: int, device: str) -> Any:
        raise NotImplementedError

    def forecast(self, inp: Any, horizon: int) -> Any:
        raise NotImplementedError

    def teardown(self) -> None:
        """Release every attribute that may hold weights, so the next model's peak memory starts clean."""
        import gc
        import torch
        for attr in ("model", "net", "pipe", "predictor", "module", "_model"):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TesseronAdapter(Adapter):
    """Our checkpoints through ``Tesseron.forecast``: the single pass, flip equivariance, or flip + clamp.

    The batch is built outside the timed call (input resident on the device); flip and clamp are inside it."""

    def __init__(self, checkpoint: str, variant: str = "flipclamp", label: str | None = None):
        assert variant in ("single", "flip", "flipclamp"), variant
        self.checkpoint, self.flip, self.clamp = checkpoint, variant != "single", variant == "flipclamp"
        self.spec = Spec(label=label or f"{Path(checkpoint).parent.name} ({variant})", family="tesseron",
                         probabilistic=True, notes=f"one forward pass, nine quantiles; {variant}")
        self.model = None

    def load(self, device: str, precision: str) -> None:
        import torch
        from tesseron.model import load_model
        self.model = load_model(self.checkpoint, device)
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        if device.startswith("cuda") and precision == "bf16":
            self.model = self.model.to(self.dtype)
        self.spec.native_context = self.model.L

    def param_count(self) -> int | None:
        return self.model.count_parameters()

    def call_path(self) -> str:
        return f"Tesseron.forecast(batch, H, flip={self.flip}, clamp={self.clamp})"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch
        from tesseron.model import Batch, make_batch
        b = make_batch(list(_context(batch_size, context_len)), self.model, device)
        if device.startswith("cuda") and self.dtype == torch.bfloat16:
            b = Batch(b.values.to(self.dtype), b.observed, b.mask_kind)
        return b

    def forecast(self, inp: Any, horizon: int):
        return self.model.forecast(inp, horizon, flip=self.flip, clamp=self.clamp)


class ChronosAdapter(Adapter):

    CONTEXT_LENGTHS = {
        "amazon/chronos-bolt-small": 2048,
        "amazon/chronos-bolt-base": 2048,
        "amazon/chronos-bolt-mini": 2048,
        "amazon/chronos-bolt-tiny": 2048,
        "amazon/chronos-t5-small": 512,
        "amazon/chronos-t5-base": 512,
        "amazon/chronos-t5-large": 512,
        "amazon/chronos-t5-mini": 512,
        "amazon/chronos-t5-tiny": 512,
    }

    def __init__(self, model_id: str, label: str, num_samples: int = 20):
        self.model_id = model_id
        self.num_samples = num_samples
        self.cpu_context = "chronos-t5" in model_id
        notes = f"num_samples={num_samples} for the sampling variants"
        if self.cpu_context:
            notes += ("; context supplied on the host, as in the GIFT-Eval "
                      "notebook, so this row includes an H2D transfer and "
                      "CPU-side tokenisation that other rows exclude")
        self.spec = Spec(
            label=label, family="chronos", probabilistic=True,
            pip=("chronos-forecasting>=1.4",),
            native_context=self.CONTEXT_LENGTHS.get(model_id),
            notes=notes,
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        import torch
        from chronos import BaseChronosPipeline

        self.pipe = BaseChronosPipeline.from_pretrained(
            self.model_id,
            device_map=device,
            torch_dtype=torch.bfloat16 if precision == "bf16" else torch.float32,
        )
        self.model = self.pipe
        self.device = device

        inner = getattr(self.pipe, "model", None)
        cfg = getattr(getattr(inner, "config", None), "chronos_config", None)
        limit = (cfg or {}).get("context_length") if isinstance(cfg, dict) else None
        if limit is not None:
            if limit != self.spec.native_context:
                print(f"   ! {self.spec.label}: checkpoint context_length="
                      f"{limit}, table said {self.spec.native_context}",
                      file=sys.stderr)
            self.spec.native_context = limit
            self.spec.notes += (
                f"; predict_quantiles left-truncates the context to {limit}")

    def param_count(self) -> int | None:
        inner = getattr(self.pipe, "model", None)
        if inner is None:
            return None
        return sum(p.numel() for p in inner.parameters())

    def call_path(self) -> str:
        return "BaseChronosPipeline.predict_quantiles(context, prediction_length, quantile_levels)"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch

        if self.cpu_context:
            return torch.tensor(_context(batch_size, context_len))
        return torch.tensor(_context(batch_size, context_len), device=device)

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.pipe.predict_quantiles(
                context=inp,
                prediction_length=horizon,
                quantile_levels=list(QUANTILE_LEVELS),
            )


class FlowStateAdapter(Adapter):

    def __init__(self, model_id: str, label: str, *, revision: str | None = None,
                 scale_factor: float = 1.0):
        self.model_id = model_id
        self.revision = revision
        self.scale_factor = scale_factor
        self.spec = Spec(
            label=label, family="flowstate", probabilistic=True,
            pip=("granite-tsfm",),
            native_context=None,
            notes=(f"scale_factor={scale_factor} (no frequency metadata is "
                   f"supplied under this protocol); batch_first=False"),
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from tsfm_public import FlowStateForPrediction

        kw = {"revision": self.revision} if self.revision else {}
        self.net = FlowStateForPrediction.from_pretrained(self.model_id, **kw)
        self.net.config.min_context = 0
        self.net.to(device).eval()
        self.model = self.net
        self.device = device
        ctx = getattr(self.net.config, "context_length", None)
        if ctx:
            self.spec.native_context = ctx

    def param_count(self) -> int | None:
        return sum(p.numel() for p in self.net.parameters())

    def call_path(self) -> str:
        return ("FlowStateForPrediction(past_values, scale_factor, "
                f"prediction_length, batch_first=False) [scale_factor="
                f"{self.scale_factor}]")

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch

        arr = _context(batch_size, context_len)
        return torch.tensor(arr, dtype=torch.float32,
                            device=device).T.unsqueeze(-1).contiguous()

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.net(
                past_values=inp,
                scale_factor=self.scale_factor,
                prediction_length=horizon,
                batch_first=False,
            ).prediction_outputs


class Chronos2Adapter(Adapter):

    def __init__(self, model_id: str = "amazon/chronos-2", label: str = "Chronos-2"):
        self.model_id = model_id
        self.spec = Spec(
            label=label, family="chronos2", probabilistic=True,
            pip=("chronos-forecasting>=2.0",),
            native_context=8192,
            notes="predict_quantiles over a list of target arrays, per the notebook",
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from chronos import BaseChronosPipeline, Chronos2Pipeline

        self.pipe = BaseChronosPipeline.from_pretrained(self.model_id,
                                                        device_map=device)
        assert isinstance(self.pipe, Chronos2Pipeline), (
            f"{self.model_id} did not load as Chronos2Pipeline")
        self.model = self.pipe
        self.device = device

    def param_count(self) -> int | None:
        inner = getattr(self.pipe, "model", None)
        return None if inner is None else sum(p.numel() for p in inner.parameters())

    def call_path(self) -> str:
        return "Chronos2Pipeline.predict_quantiles(inputs=[{target}], prediction_length, quantile_levels)"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        return [{"target": row} for row in _context(batch_size, context_len)]

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.pipe.predict_quantiles(
                inputs=inp, prediction_length=horizon,
                quantile_levels=list(QUANTILE_LEVELS))


class MoiraiAdapter(Adapter):

    def __init__(self, model_id: str, label: str, *, moirai2: bool,
                 context_length: int = 1024, num_samples: int = 100,
                 patch_size: Any = "auto"):
        self.model_id = model_id
        self.moirai2 = moirai2
        self.context_length = context_length
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.spec = Spec(
            label=label, family="moirai", probabilistic=True,
            pip=("uni2ts",),
            native_context=context_length,
            notes=("Moirai-2 decodes quantiles directly" if moirai2
                   else f"sampling model, num_samples={num_samples}"),
        )
        self.model = None
        self._built_for = None

    def _build(self, prediction_length: int):
        if self.moirai2:
            from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

            net = Moirai2Forecast(
                module=Moirai2Module.from_pretrained(self.model_id),
                prediction_length=prediction_length,
                context_length=self.context_length,
                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
            )
        else:
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

            net = MoiraiForecast(
                module=MoiraiModule.from_pretrained(self.model_id),
                prediction_length=prediction_length,
                context_length=self.context_length,
                patch_size=self.patch_size,
                num_samples=self.num_samples,
                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
            )
        self.net = net.to(self.device).eval()
        self.model = self.net
        self._built_for = prediction_length

    def load(self, device: str, precision: str) -> None:
        self.device = device
        self._build(HORIZONS[0])

    def param_count(self) -> int | None:
        return sum(p.numel() for p in self.net.module.parameters())

    def call_path(self) -> str:
        return f"{type(self.net).__name__}.predict(list_of_target_arrays)"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        return [row for row in _context(batch_size, context_len)]

    def rebuild_for_horizon(self, horizon: int) -> None:
        if self._built_for != horizon:
            self._build(horizon)

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.net.predict(inp)


class TTMAdapter(Adapter):

    def __init__(self, model_id: str = "ibm-granite/granite-timeseries-ttm-r2",
                 label: str = "TTM-R2", revision: str | None = None,
                 context_length: int = 512, prediction_length: int = 96,
                 probabilistic: bool | None = None):
        self.model_id = model_id
        self.revision = revision
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.emits_quantiles: bool | None = None
        self.spec = Spec(
            label=label, family="ttm", probabilistic=bool(probabilistic),
            pip=("granite-tsfm",),
            native_context=context_length,
            notes=("fixed (context, horizon) per checkpoint; "
                   f"this row is {context_length}-{prediction_length}"
                   + (f", revision {revision}" if revision else "")),
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from tsfm_public.toolkit.get_model import get_model

        kwargs = {}
        if self.revision is not None:
            kwargs["model_revision"] = self.revision
        self.net = get_model(
            model_path=self.model_id,
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            **kwargs,
        ).to(device).eval()
        self.model = self.net
        self.device = device

        cfg = getattr(self.net, "config", None)
        emits = bool(getattr(cfg, "multi_quantile_head", False))
        if emits != self.spec.probabilistic:
            print(f"   ! {self.spec.label}: config says multi_quantile_head="
                  f"{emits}, spec said probabilistic={self.spec.probabilistic}"
                  f" -- taking the config", file=sys.stderr)
            self.spec.probabilistic = emits

    def param_count(self) -> int | None:
        return sum(p.numel() for p in self.net.parameters())

    def call_path(self) -> str:
        return "TinyTimeMixerForPrediction.forward(past_values)"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch

        ctx = _context(batch_size, self.context_length)
        return torch.tensor(ctx, device=device).unsqueeze(-1)

    def forecast(self, inp: Any, horizon: int):
        import torch

        if horizon > self.prediction_length:
            raise UnsupportedHorizon(
                f"{self.spec.label} emits {self.prediction_length} steps; "
                f"horizon {horizon} needs the {self.context_length}-{horizon} "
                f"revision")
        with torch.no_grad():
            out = self.net(past_values=inp)
        if self.emits_quantiles is None:
            self.emits_quantiles = getattr(out, "quantile_outputs", None) is not None
            if self.emits_quantiles != self.spec.probabilistic:
                print(f"   ! {self.spec.label}: forward returned "
                      f"quantile_outputs={self.emits_quantiles} but the row says"
                      f" probabilistic={self.spec.probabilistic}", file=sys.stderr)
        pred = getattr(out, "prediction_outputs", out)
        return pred[:, :horizon] if hasattr(pred, "__getitem__") else pred


class TTMBranchAdapter(TTMAdapter):
    """TTM-R2 on a pinned branch. The r2.1 ``-ft-`` branches need a ``freq_token``; the protocol carries no
    frequency, so token 7 (hourly) is passed: one embedding lookup whose cost does not depend on the value."""

    FREQ_TOKEN_H = 7

    def load(self, device: str, precision: str) -> None:
        super().load(device, precision)
        self.uses_freq = bool(getattr(self.net.config, "resolution_prefix_tuning", False))
        if self.uses_freq:
            self.spec.notes += "; resolution prefix tuning: freq_token fixed at 7 ('h')"

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch

        x = super().prepare_input(batch_size, context_len, device)
        if not self.uses_freq:
            return x
        return (x, torch.full((batch_size,), self.FREQ_TOKEN_H, device=device, dtype=torch.long))

    def forecast(self, inp: Any, horizon: int):
        import torch

        if not isinstance(inp, tuple):
            return super().forecast(inp, horizon)
        x, ft = inp
        if horizon > self.prediction_length:
            raise UnsupportedHorizon(f"{self.spec.label} emits {self.prediction_length} steps")
        with torch.no_grad():
            out = self.net(past_values=x, freq_token=ft)
        return out.prediction_outputs[:, :horizon]


class TimesFMAdapter(Adapter):

    def __init__(self, model_id: str = "google/timesfm-2.5-200m-pytorch",
                 label: str = "TimesFM-2.5", *, max_context: int = 1024,
                 max_horizon: int = 1024, flip_invariance: bool = True,
                 per_core_batch_size: int | None = None):
        self.model_id = model_id
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.flip_invariance = flip_invariance
        self.per_core_batch_size = per_core_batch_size
        self._built_for: int | None = None
        self.spec = Spec(
            label=label, family="timesfm", probabilistic=True,
            pip=("timesfm @ git+https://github.com/google-research/timesfm",),
            native_context=max_context,
            notes=(f"max_context={max_context}, max_horizon={max_horizon}, "
                   f"force_flip_invariance={flip_invariance} "
                   f"({'published config' if flip_invariance else 'single pass'}); "
                   f"per_core_batch_size="
                   f"{per_core_batch_size or 'matched to batch'}"),
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from timesfm.timesfm_2p5 import timesfm_2p5_torch

        self.net = timesfm_2p5_torch.TimesFM_2p5_200M_torch.from_pretrained(
            self.model_id)
        self.model = self.net
        self.device = device
        self._compile(self.per_core_batch_size or 1)

    def _compile(self, pcbs: int) -> None:
        from timesfm import configs

        self.net.compile(configs.ForecastConfig(
            max_context=self.max_context,
            max_horizon=self.max_horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=self.flip_invariance,
            infer_is_positive=True,
            fix_quantile_crossing=True,
            return_backcast=False,
            per_core_batch_size=pcbs,
        ))
        self._built_for = pcbs

    def rebuild_for_batch(self, batch_size: int) -> None:
        pcbs = self.per_core_batch_size or batch_size
        if pcbs != self._built_for:
            self._compile(pcbs)

    def param_count(self) -> int | None:
        for attr in ("model", "_model", "torch_model"):
            inner = getattr(self.net, attr, None)
            if inner is not None and hasattr(inner, "parameters"):
                return sum(p.numel() for p in inner.parameters())
        return None

    def call_path(self) -> str:
        return (f"TimesFM_2p5_200M_torch.forecast(horizon, inputs) "
                f"[flip={self.flip_invariance}, "
                f"per_core_batch_size={self._built_for}]")

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        return [row for row in _context(batch_size, min(context_len, self.max_context))]

    def forecast(self, inp: Any, horizon: int):
        if horizon > self.max_horizon:
            raise UnsupportedHorizon(
                f"{self.spec.label} compiled for max_horizon={self.max_horizon}")
        return self.net.forecast(horizon=horizon, inputs=inp)


class KairosAdapter(Adapter):

    def __init__(self, model_id: str, label: str, *, flip_invariance: bool = True,
                 pad_to: int = 2048):
        self.model_id = model_id
        self.flip_invariance = flip_invariance
        self.pad_to = pad_to
        self.spec = Spec(
            label=label, family="kairos", probabilistic=True,
            pip=("transformers", "torch"),
            native_context=pad_to,
            notes=(f"force_flip_invariance={flip_invariance}; notebook pads the "
                   f"context to {pad_to}"),
        )
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from transformers import AutoModel

        try:
            import tsfm.model.kairos
        except ImportError as exc:
            raise SystemExit(f"kairos: cannot import tsfm.model.kairos ({exc}); install Kairos (environments.txt)") from exc

        self.net = AutoModel.from_pretrained(self.model_id, trust_remote_code=True)
        self.net.to(device).eval()
        self.model = self.net
        self.device = device

    def param_count(self) -> int | None:
        return sum(p.numel() for p in self.net.parameters())

    def call_path(self) -> str:
        return (f"Kairos.forward(past_target, prediction_length, generation=True) "
                f"[flip={self.flip_invariance}]")

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import numpy as np
        import torch

        ctx = _context(batch_size, context_len)
        if ctx.shape[1] < self.pad_to:
            pad = np.repeat(ctx[:, :1], self.pad_to - ctx.shape[1], axis=1)
            ctx = np.concatenate([pad, ctx], axis=1)
        else:
            ctx = ctx[:, -self.pad_to:]
        return torch.tensor(ctx, device=device)

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.net(
                past_target=inp,
                prediction_length=horizon,
                generation=True,
                infer_is_positive=True,
                force_flip_invariance=self.flip_invariance,
            )["prediction_outputs"]


class TinyCastAdapter(Adapter):

    def __init__(self, label: str = "TinyCast"):
        self.spec = Spec(label=label, family="tinycast", probabilistic=True,
                            pip=("tinycast (git 628c0be)",), native_context=None,
                            notes="deployed path: fp32 weights, bf16 autocast, autoregressive "
                                  "rollout in output_token_len blocks, median fed back")
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from tinycast.checkpoint import load_checkpoint
        from tinycast.predictor import _BackboneAdapter

        tc, cfg = load_checkpoint(os.environ["TINYCAST_WEIGHTS"])
        self.tc, self.cfg = tc, cfg
        self.model = _BackboneAdapter(tc.model.to(device).eval()).to(device).eval()
        self.device, self.precision = device, precision
        self.spec.native_context = int(cfg.seq_len)
        self.block = int(cfg.output_token_len)

    def param_count(self) -> int | None:
        return sum(p.numel() for p in self.tc.parameters())

    def call_path(self) -> str:
        return (f"_BackboneAdapter(x[:, -seq_len:]) x ceil(H/{self.block}) "
                "[AR rollout, median fed back, autocast bf16]")

    def prepare_input(self, batch_size: int, context_len: int, device: str):
        import torch

        import numpy as np

        ctx = _context(batch_size, context_len)
        L = self.spec.native_context
        if ctx.shape[1] < L:
            ctx = np.pad(ctx, ((0, 0), (L - ctx.shape[1], 0)), mode="edge")
            if "edge-padded" not in self.spec.notes:
                self.spec.notes += f"; protocol context {context_len} edge-padded on the left to seq_len {L}"
        return torch.tensor(ctx, dtype=torch.float32, device=device).unsqueeze(-1)

    def forecast(self, inp: Any, horizon: int):
        import torch

        L = self.spec.native_context
        ctx = inp
        with torch.no_grad():
            for _ in range(math.ceil(horizon / self.block)):
                x = ctx[:, -L:]
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=self.precision == "bf16" and self.device.startswith("cuda")):
                    out = self.model(x, torch.zeros_like(x), None)
                q = out.shape[-1] // 2
                ctx = torch.cat([ctx, out[:, -self.block:, q:q + 1].float()], 1)
        return out


class TimeSSMAdapter(Adapter):
    def __init__(self, label: str = "TimeSSM-2.5M"):
        self.spec = Spec(label=label, family="timessm", probabilistic=True, pip=("timessm (git d4e5c83)",),
                            native_context=1024,
                            notes=("bare model, one pass, any H (one token per step: sequence = context + H); "
                                   "w=1.0 (hourly) fixed, no frequency metadata under this protocol; the leaderboard "
                                   "entry adds backtest resampling, 20-40 forecasts per series, not timed; " + FP32_NOTE))
        self.model = None

    def load(self, device: str, precision: str) -> None:
        from timessm import from_pretrained
        self.model = from_pretrained(str(snapshot("timessm")), device=device).eval()

    def param_count(self):
        return sum(p.numel() for p in self.model.parameters())

    def call_path(self):
        return "SSMForecaster.forecast(context, H, w=1.0)['quantiles_denorm']"

    def prepare_input(self, batch_size, context_len, device):
        import torch
        return torch.tensor(_context(batch_size, context_len), dtype=torch.float32, device=device)

    def forecast(self, inp, horizon):
        import torch
        with torch.no_grad():
            return self.model.forecast(inp, horizon, w=1.0)["quantiles_denorm"]


class Toto2Adapter(Adapter):
    def __init__(self, label: str = "Toto-2.0-4m"):
        self.spec = Spec(label=label, family="toto2", probabilistic=True, pip=("toto-2==2.0.0",),
                            native_context=4096,
                            notes=("Toto2Model.forecast with the GluonTS wrapper defaults (decode_block_size None: "
                                   "all horizon patches in one pass; has_missing_values True; scaler_fallback_min_obs "
                                   "8; quantile_real_cap_k 1e4); notebook context 4096, measured at the protocol 1024; "
                                   + FP32_NOTE))
        self.model = None

    def load(self, device, precision):
        from toto2 import Toto2Model
        self.model = Toto2Model.from_pretrained(str(snapshot("toto2-4m")), map_location=device).to(device).eval()

    def param_count(self):
        return sum(p.numel() for p in self.model.parameters())

    def call_path(self):
        return "Toto2Model.forecast({target, target_mask, series_ids}, H) [single pass]"

    def prepare_input(self, batch_size, context_len, device):
        import torch
        t = torch.tensor(_context(batch_size, context_len), dtype=torch.float32, device=device).unsqueeze(1)
        return {"target": t, "target_mask": torch.ones_like(t, dtype=torch.bool),
                "series_ids": torch.zeros(t.shape[:2], dtype=torch.long, device=device)}

    def forecast(self, inp, horizon):
        import torch
        with torch.no_grad():
            return self.model.forecast(inp, horizon, decode_block_size=None, has_missing_values=True,
                                       scaler_fallback_min_obs=8, quantile_real_cap_k=1e4)


class TimestralAdapter(Adapter):
    def __init__(self, label: str | None = None, flip: bool = True):
        self.flip = flip
        self.spec = Spec(label=label or ("Timestral-5M" if flip else "Timestral-5M (1 pass)"),
                            family="timestral", probabilistic=True, pip=("timestral (git a534bdb)",),
                            native_context=32768,
                            notes=(("published configuration: symmetric averaging (second pass on -x) + "
                                    "clip_nonnegative" if flip else "one pass (symmetric_averaging=False, "
                                    "clip_nonnegative=False)")
                                   + "; H <= 1024 is one decode block; 21 quantiles; " + FP32_NOTE))
        self.model = None

    def load(self, device, precision):
        from timestral import TimestralForecaster
        self.fc = TimestralForecaster.from_pretrained(str(snapshot("timestral-5m")), device=device)
        self.model = self.fc.model

    def param_count(self):
        return sum(p.numel() for p in self.fc.model.parameters())

    def call_path(self):
        return f"TimestralForecaster.forecast(context, H, symmetric_averaging={self.flip}, clip_nonnegative={self.flip})"

    def prepare_input(self, batch_size, context_len, device):
        import torch
        return torch.tensor(_context(batch_size, context_len), dtype=torch.float32, device=device)

    def forecast(self, inp, horizon):
        return self.fc.forecast(inp, horizon, symmetric_averaging=self.flip, clip_nonnegative=self.flip).quantiles

    def teardown(self):
        self.fc = None
        super().teardown()


class GoiaAdapter(Adapter):
    def __init__(self, label: str = "goia-forecast-nano"):
        self.spec = Spec(label=label, family="goia", probabilistic=True, pip=("inference.py (HF a3d17d8)",),
                            native_context=4096,
                            notes="one pass, native horizon 1024 (H <= 1024 needs no rollout); quantiles sorted; "
                                  + FP32_NOTE)
        self.model = None

    def load(self, device, precision):
        snap = snapshot("goia")
        spec = importlib.util.spec_from_file_location("goia_inference", snap / "inference.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.fc = mod.Forecaster(snap, device=device)
        self.model = self.fc.net

    def param_count(self):
        return self.fc.n_params

    def call_path(self):
        return "Forecaster._predict_padded(x, H) -> ForecastNet(x)[:, :H]"

    def prepare_input(self, batch_size, context_len, device):
        import torch
        return torch.tensor(_context(batch_size, context_len), dtype=torch.float32, device=device)

    def forecast(self, inp, horizon):
        return self.fc._predict_padded(inp, horizon)

    def teardown(self):
        self.fc = None
        super().teardown()


class FlowState11Adapter(FlowStateAdapter):
    def __init__(self, label: str = "FlowState-r1.1"):
        super().__init__("ibm-granite/granite-timeseries-flowstate-r1", label, revision=SNAP["flowstate-r1.1"][1])
        self.spec.pip = ("granite-tsfm==0.3.12",)
        self.spec.notes += ("; revision r1.1 (commit b80e0f1); decoder_patch_len 6 at scale_factor 1, so H > 6 is "
                            "served in the same forward by contiguous mask tokens (mask_n = H - 6); "
                            "quantile_outputs returned; " + FP32_NOTE)

    def forecast(self, inp: Any, horizon: int):
        import torch

        with torch.no_grad():
            return self.net(past_values=inp, scale_factor=self.scale_factor, prediction_length=horizon,
                            batch_first=False).quantile_outputs


class TinyCastFlipAdapter(TinyCastAdapter):

    def __init__(self, label: str = "TinyCast-146505 (flip)"):
        super().__init__(label)
        self.spec.notes += "; published flip: second rollout on -x, 0.5*(q - q_neg[..., ::-1])"

    def call_path(self) -> str:
        return "0.5*(rollout(x) - rollout(-x)[..., ::-1]) " + super().call_path()

    def forecast(self, inp: Any, horizon: int):
        q = super().forecast(inp, horizon)
        qn = super().forecast(-inp, horizon)
        return 0.5 * (q - qn.flip(-1))


class RecursiveMoirai2Adapter(Adapter):

    def __init__(self, label: str = "recursive-moirai-2"):
        self.spec = Spec(label=label, family="rmoirai2", probabilistic=True,
                            pip=("jax[cuda12]==0.10.1", "flax==0.12.7", "orbax-checkpoint==0.11.40"),
                            native_context=8192,
                            notes=("JAX/Flax NNX; nnx.jit(Model.predict) on a resident device array, block_until_ready "
                                   "in the timed call; one pass + ceil(H/64) latent rollouts (12 at H 720); scored at "
                                   "context 8192 NaN-left-padded (prep_eval_data.py), timed at the protocol 1024; "
                                   "published float32, JAX default matmul precision; peak memory not measured (JAX)"))
        self.model = None

    def load(self, device: str, precision: str) -> None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if not device.startswith("cuda"):
            os.environ["JAX_PLATFORMS"] = "cpu"
        sys.path.insert(0, str(RMOIRAI2_CODE))
        import json as _json
        from functools import partial

        import jax
        import orbax.checkpoint as ocp
        from flax import nnx
        from main import Model

        snap = HF / f"models--{RMOIRAI2_SNAP[0].replace('/', '--')}" / "snapshots" / RMOIRAI2_SNAP[1]
        if not snap.is_dir():
            from huggingface_hub import snapshot_download
            snap = Path(snapshot_download(RMOIRAI2_SNAP[0], revision=RMOIRAI2_SNAP[1]))
        cfg = _json.loads((snap / "config.json").read_text())
        model = Model(patch_size=cfg["patch_size"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                      d_model=cfg["d_model"], d_ff=cfg["d_ff"], n_pred_patches=cfg["n_pred_patches"],
                      max_unrolls=cfg["max_unrolls"], bptt_window=cfg["bptt_window"], quantiles=cfg["quantiles"],
                      rngs=nnx.Rngs(cfg["seed"]))
        mgr = ocp.CheckpointManager((snap / "checkpoints").resolve())
        restored = mgr.restore(mgr.latest_step(),
                               args=ocp.args.Composite(model=ocp.args.StandardRestore(nnx.state(model, nnx.Param))))
        nnx.update(model, restored["model"])
        self.jdev = jax.devices()[0]
        if device.startswith("cuda") and self.jdev.platform != "gpu":  # JAX falls back to CPU silently
            raise RuntimeError(f"JAX has no GPU here (devices: {jax.devices()}); refusing to time a CPU run as GPU")
        nnx.update(model, jax.device_put(nnx.state(model), self.jdev))
        self.net, self.jax = model, jax
        self.horizon_per_pass = cfg["n_pred_patches"] * cfg["patch_size"]

        @partial(nnx.jit, static_argnums=(2,))
        def _predict_batch(m, contexts, n_passes):
            return m.predict(contexts, n_passes * m.n_pred_patches * m.patch_size)

        self._fn = _predict_batch
        self.spec.notes += f"; jax {jax.__version__} on {self.jdev.platform}; matmul precision " \
                           f"{jax.config.jax_default_matmul_precision}"

    def param_count(self):
        from flax import nnx
        return sum(int(x.size) for x in self.jax.tree_util.tree_leaves(nnx.state(self.net, nnx.Param)))

    def call_path(self):
        return "nnx.jit(Model.predict)(x, ceil(H/64)*64).block_until_ready() [gifteval._predict_batch]"

    def prepare_input(self, batch_size, context_len, device):
        import numpy as np
        return self.jax.device_put(np.asarray(_context(batch_size, context_len), dtype=np.float32), self.jdev)

    def forecast(self, inp, horizon):
        out = self._fn(self.net, inp, max(math.ceil(horizon / self.horizon_per_pass), 1))[:, :, :horizon]
        out.block_until_ready()
        return out

    def teardown(self):
        self.net = None
        self._fn = None
        super().teardown()


# ------------------------------------------------------------------------------------- spec table

def build_adapter(spec: str) -> Adapter:
    """Parse a model spec (see the module docstring); ``spec=label`` sets the row label."""
    spec, label = spec.split("=", 1) if "=" in spec else (spec, None)
    head, _, arg = spec.partition(":")
    if head == "tesseron":
        ckpt, _, variant = arg.rpartition(":") if arg.endswith((":single", ":flip", ":flipclamp")) else (arg, "", "flipclamp")
        return TesseronAdapter(ckpt, variant, label)
    chronos = {f"chronos-bolt-{s}": f"amazon/chronos-bolt-{s}" for s in ("tiny", "mini", "small", "base")}
    chronos.update({f"chronos-{s}": f"amazon/chronos-t5-{s}" for s in ("small", "base", "large")})
    if head in chronos:
        return ChronosAdapter(chronos[head], label or head)
    if head == "chronos2":
        return Chronos2Adapter(label=label or "Chronos-2")
    if head == "flowstate":
        return FlowStateAdapter("ibm-granite/granite-timeseries-flowstate-r1", label or "FlowState-r1")
    if head == "flowstate-r1.1":
        return FlowState11Adapter(label or "FlowState-r1.1")
    if head == "moirai2-small":
        return MoiraiAdapter("Salesforce/moirai-2.0-R-small", label or "Moirai-2-small", moirai2=True)
    if head == "timesfm2.5":
        flip = arg != "noflip"
        return TimesFMAdapter(label=label or ("TimesFM-2.5" if flip else "TimesFM-2.5 (1 pass)"), flip_invariance=flip)
    if head in ("kairos-10m", "kairos-23m"):
        size, flip = head.split("-")[1], arg != "noflip"
        return KairosAdapter(f"mldi-lab/Kairos_{size}", label or f"Kairos-{size}" + ("" if flip else " (1 pass)"),
                             flip_invariance=flip)
    if head == "ttm-r2b":
        ctx, horizon = (int(x) for x in arg.split("-")[:2]) if arg != "main" else (512, 96)
        return TTMBranchAdapter(label=label or f"TTM-R2 ({arg})", revision=arg, context_length=ctx,
                                prediction_length=horizon, probabilistic=False)
    if head in ("ttm-r2", "ttm-r3", "ttm-r3-lite"):
        ctx, horizon = (int(x) for x in arg.split("-")) if arg else ((512, 96) if head == "ttm-r2" else (1024, 96))
        if head == "ttm-r2":
            return TTMAdapter(label=label or f"TTM-R2 ({ctx}-{horizon})", context_length=ctx,
                              prediction_length=horizon, probabilistic=False)
        lite = head == "ttm-r3-lite"
        return TTMAdapter(model_id="ibm-granite/granite-timeseries-ttm-r3",
                          label=label or f"{'TTM-R3-Lite' if lite else 'TTM-R3'} ({ctx}-{horizon})",
                          revision=f"{ctx}-{horizon}-lite-r3" if lite else f"{ctx}-{horizon}-r3",
                          context_length=ctx, prediction_length=horizon, probabilistic=True)
    if head == "timessm-2.5m":
        return TimeSSMAdapter(label or "TimeSSM-2.5M")
    if head == "toto2-4m":
        return Toto2Adapter(label or "Toto-2.0-4m")
    if head == "timestral-5m":
        return TimestralAdapter(label, flip=arg != "noflip")
    if head == "goia-nano":
        return GoiaAdapter(label or "goia-forecast-nano")
    if head == "tinycast":
        return TinyCastFlipAdapter(label or "TinyCast (flip)") if arg == "flip" else TinyCastAdapter(label or "TinyCast")
    if head == "rmoirai2":
        return RecursiveMoirai2Adapter(label or "recursive-moirai-2")
    raise SystemExit(f"unknown model spec {spec!r}\n{__doc__}")
