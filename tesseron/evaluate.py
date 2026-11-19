"""GIFT-Eval evaluation (97 configurations), the Seasonal Naive baseline, and the aggregate scores.

    # a Tesseron checkpoint, as scored in the paper (averaged weights, flip equivariance, clamp)
    python -m tesseron.evaluate model results/pretrain/tesseron_s42/ckpt_avg8.pt --out results/gift_eval/tesseron_s42
    # Seasonal Naive, which normalizes every score
    python -m tesseron.evaluate seasonal-naive --out results/gift_eval/seasonal_naive
    # the aggregate: geometric mean over configurations of MASE and CRPS, each divided by Seasonal Naive
    python -m tesseron.evaluate aggregate results/gift_eval/tesseron_s42 results/gift_eval/seasonal_naive
    # a seed-matched comparison with bootstrap intervals (e.g. patch-32 baseline -> Tesseron)
    python -m tesseron.evaluate compare --a patch32_s42 patch32_s43 patch32_s44 --b tesseron_s42 tesseron_s43 tesseron_s44

``--split val`` evaluates the same number of rolling windows placed immediately before the test windows,
used for model selection. Requires the ``gift-eval`` package and ``GIFT_EVAL`` pointing at its data.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger("tesseron.evaluate")
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# The 97 configurations: 55 short-term datasets, and 21 datasets at medium and long term.
SHORT = ("m4_yearly", "m4_quarterly", "m4_monthly", "m4_weekly", "m4_daily", "m4_hourly", "electricity/15T",
         "electricity/H", "electricity/D", "electricity/W", "solar/10T", "solar/H", "solar/D", "solar/W", "hospital",
         "covid_deaths", "us_births/D", "us_births/M", "us_births/W", "saugeenday/D", "saugeenday/M", "saugeenday/W",
         "temperature_rain_with_missing", "kdd_cup_2018_with_missing/H", "kdd_cup_2018_with_missing/D",
         "car_parts_with_missing", "restaurant", "hierarchical_sales/D", "hierarchical_sales/W", "LOOP_SEATTLE/5T",
         "LOOP_SEATTLE/H", "LOOP_SEATTLE/D", "SZ_TAXI/15T", "SZ_TAXI/H", "M_DENSE/H", "M_DENSE/D", "ett1/15T", "ett1/H",
         "ett1/D", "ett1/W", "ett2/15T", "ett2/H", "ett2/D", "ett2/W", "jena_weather/10T", "jena_weather/H",
         "jena_weather/D", "bitbrains_fast_storage/5T", "bitbrains_fast_storage/H", "bitbrains_rnd/5T",
         "bitbrains_rnd/H", "bizitobs_application", "bizitobs_service", "bizitobs_l2c/5T", "bizitobs_l2c/H")
MED_LONG = ("electricity/15T", "electricity/H", "solar/10T", "solar/H", "kdd_cup_2018_with_missing/H",
            "LOOP_SEATTLE/5T", "LOOP_SEATTLE/H", "SZ_TAXI/15T", "M_DENSE/H", "ett1/15T", "ett1/H", "ett2/15T", "ett2/H",
            "jena_weather/10T", "jena_weather/H", "bitbrains_fast_storage/5T", "bitbrains_rnd/5T",
            "bizitobs_application", "bizitobs_service", "bizitobs_l2c/5T", "bizitobs_l2c/H")
PRETTY = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
          "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}
COLUMNS = ("dataset", "model", "eval_metrics/MSE[mean]", "eval_metrics/MSE[0.5]", "eval_metrics/MAE[0.5]",
           "eval_metrics/MASE[0.5]", "eval_metrics/MAPE[0.5]", "eval_metrics/sMAPE[0.5]", "eval_metrics/MSIS",
           "eval_metrics/RMSE[mean]", "eval_metrics/NRMSE[mean]", "eval_metrics/ND[0.5]",
           "eval_metrics/mean_weighted_sum_quantile_loss", "domain", "num_variates")


def configurations(properties: dict) -> list[tuple[str, str, str]]:
    """(name passed to gift_eval, term, leaderboard name ``key/freq/term``), sorted by leaderboard name."""
    out = []
    for term, names in (("short", SHORT), ("medium", MED_LONG), ("long", MED_LONG)):
        for hf in names:
            raw, freq = hf.split("/", 1) if "/" in hf else (hf, None)
            key = PRETTY.get(raw.lower(), raw.lower())
            out.append((hf, term, f"{key}/{freq or properties[key]['frequency']}/{term}"))
    out.sort(key=lambda c: c[2])
    assert len(out) == 97
    return out


def metrics():
    from gluonts.ev.metrics import MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE, MeanWeightedSumQuantileLoss
    return [MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(), SMAPE(), MSIS(), RMSE(), NRMSE(),
            ND(), MeanWeightedSumQuantileLoss(quantile_levels=list(QUANTILES))]


def instances(dataset, split: str):
    if split == "test":
        return dataset.test_data
    from gluonts.dataset.split import split as gluonts_split
    pl, w = dataset.prediction_length, dataset.windows
    _, template = gluonts_split(dataset.gluonts_dataset, offset=-pl * 2 * w)
    return template.generate_instances(prediction_length=pl, windows=w, distance=pl)


# ----------------------------------------------------------------------------------------- predictors

class TesseronPredictor:
    """GluonTS predictor over a loaded model: batches of contexts, flip equivariance and the clamp."""

    def __init__(self, model, prediction_length: int, device: str, batch_size: int = 256,
                 flip: bool = True, clamp: bool = True) -> None:
        assert prediction_length <= model.H_max
        self.model, self.prediction_length, self.device = model, prediction_length, device
        self.batch_size, self.flip, self.clamp = batch_size, flip, clamp

    def predict(self, dataset, **kwargs):
        from gluonts.dataset.util import forecast_start
        batch = []
        for entry in dataset:
            batch.append(entry)
            if len(batch) == self.batch_size:
                yield from self._forecast(batch, forecast_start)
                batch = []
        if batch:
            yield from self._forecast(batch, forecast_start)

    def _forecast(self, entries, forecast_start):
        from gluonts.model.forecast import QuantileForecast
        from tesseron.model import make_batch
        b = make_batch([np.asarray(e["target"], dtype=np.float32) for e in entries], self.model, self.device)
        q = self.model.forecast(b, self.prediction_length, self.flip, self.clamp).float().cpu().numpy()
        for e, qi in zip(entries, q):                                       # qi: (H, 9)
            arrays = np.concatenate([qi[:, 4][None, :], qi.T], axis=0)       # the median doubles as the mean
            assert np.isfinite(arrays).all(), f"non-finite forecast for {e.get('item_id')}"
            yield QuantileForecast(forecast_arrays=arrays, forecast_keys=["mean"] + [str(x) for x in QUANTILES],
                                   start_date=forecast_start(e), item_id=e.get("item_id"))


class SeasonalNaive:
    """statsforecast SeasonalNaive with last-value imputation of missing context values, as in GIFT-Eval."""

    def __init__(self, prediction_length: int, season_length: int, freq: str, batch_size: int = 512) -> None:
        from statsforecast import StatsForecast
        from statsforecast.models import SeasonalNaive as SN
        self.prediction_length, self.freq, self.batch_size = prediction_length, freq, batch_size
        self.sf = StatsForecast(models=[SN(season_length=season_length)], freq=freq,
                                fallback_model=SN(season_length=season_length), n_jobs=1)

    def predict(self, dataset, **kwargs):
        import pandas as pd
        from gluonts.dataset.util import forecast_start
        from gluonts.model.forecast import QuantileForecast
        from gluonts.transform.feature import LastValueImputation
        impute = LastValueImputation()
        keys = ["SeasonalNaive"] + [f"SeasonalNaive-{'lo' if q < 0.5 else 'hi'}-{round(200 * (max(q, 1 - q) - 0.5))}"
                                    if q != 0.5 else "SeasonalNaive" for q in QUANTILES]
        frames = {}

        def flush():
            res = self.sf.forecast(df=pd.concat(frames.values()), h=self.prediction_length, level=[20, 40, 60, 80])
            res = res.set_index("unique_id")
            for uid in frames:
                r = res.loc[uid]
                yield QuantileForecast(forecast_arrays=np.stack([r.loc[:, k].to_numpy() for k in keys]),
                                       forecast_keys=["mean"] + [str(x) for x in QUANTILES],
                                       start_date=r.ds.iloc[0].to_period(freq=self.freq), item_id=uid)

        for e in dataset:
            y = np.asarray(e["target"], np.float32)
            if np.isnan(y).any():
                y = impute(y.copy())
            uid = f"{e['item_id']}_{forecast_start(e)}_{len(frames)}"
            frames[uid] = pd.DataFrame({"unique_id": uid, "y": y,
                                        "ds": pd.date_range(start=e["start"].to_timestamp(), periods=len(y),
                                                            freq=e["start"].freq).to_numpy()})
            if len(frames) == self.batch_size:
                yield from flush()
                frames = {}
        if frames:
            yield from flush()


# ------------------------------------------------------------------------------------------- running

def run(make_predictor, model_name: str, out: Path, gift_eval_repo: Path, split: str = "test",
        only: list[str] | None = None) -> Path:
    """Evaluate every configuration (skipping those already in ``out/all_results.csv``)."""
    from gift_eval.data import Dataset
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality
    properties = json.loads((gift_eval_repo / "notebooks" / "dataset_properties.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    path = out / "all_results.csv"
    done = set()
    if path.is_file():
        done = {r["dataset"] for r in csv.DictReader(path.open())}
    else:
        with path.open("w", newline="") as fh:
            csv.writer(fh).writerow(COLUMNS)
    for hf, term, name in configurations(properties):
        if name in done or (only and name not in only):
            continue
        ds = Dataset(name=hf, term=term, to_univariate=False)
        if ds.target_dim != 1:
            ds = Dataset(name=hf, term=term, to_univariate=True)
        season = get_seasonality(ds.freq)
        res = evaluate_model(make_predictor(ds, season), test_data=instances(ds, split), metrics=metrics(),
                             batch_size=512, axis=None, mask_invalid_label=True, allow_nan_forecast=False,
                             seasonality=season)
        key = name.split("/")[0]
        row = [name, model_name] + [res[c[len("eval_metrics/"):]][0] for c in COLUMNS[2:13]]
        row += [properties[key]["domain"], properties[key]["num_variates"]]
        with path.open("a", newline="") as fh:
            csv.writer(fh).writerow(row)
        log.info("%-44s MASE %.4f CRPS %.4f", name, res["MASE[0.5]"][0], res["mean_weighted_sum_quantile_loss"][0])
    return path


def aggregate(results: Path, seasonal_naive: Path) -> dict[str, float]:
    """Geometric mean over configurations of MASE and CRPS divided by Seasonal Naive (lower is better)."""
    def read(p):
        p = p / "all_results.csv" if p.is_dir() else p
        return {r["dataset"]: r for r in csv.DictReader(p.open())}
    a, b = read(results), read(seasonal_naive)
    out = {}
    for label, col in (("MASE", "eval_metrics/MASE[0.5]"), ("CRPS", "eval_metrics/mean_weighted_sum_quantile_loss")):
        logs = [math.log(float(a[k][col]) / float(b[k][col])) for k in a]
        out[label] = math.exp(sum(logs) / len(logs))
    out["configurations"] = len(a)
    return out


def compare(a_runs: list[Path], b_runs: list[Path], draws: int = 10_000, seed: int = 0) -> dict:
    """Seed-matched comparison of model B against model A (pairs of runs with the same seed).

    Per configuration, the log ratio log(B / A) is averaged over seeds; the change is the exponential of its mean
    over configurations, with a 95% interval from a bootstrap over configurations and one over whole datasets
    (all configurations of a resampled dataset are kept together). Negative means B is better."""
    def read(p):
        p = p / "all_results.csv" if p.is_dir() else p
        return {r["dataset"]: r for r in csv.DictReader(p.open())}
    rng = np.random.default_rng(seed)
    out = {}
    for label, col in (("MASE", "eval_metrics/MASE[0.5]"), ("CRPS", "eval_metrics/mean_weighted_sum_quantile_loss")):
        pairs = [(read(a), read(b)) for a, b in zip(a_runs, b_runs)]
        names = sorted(pairs[0][0])
        d = np.array([np.mean([math.log(float(b[n][col]) / float(a[n][col])) for a, b in pairs]) for n in names])
        groups = np.array([n.split("/")[0] for n in names])
        uniq = np.unique(groups)
        idx = {g: np.flatnonzero(groups == g) for g in uniq}
        by_cfg = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
        by_ds = [d[np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])].mean() for _ in range(draws)]
        pct = lambda x: 100 * (math.exp(x) - 1)  # noqa: E731
        out[label] = {"change_pct": pct(d.mean()),
                      "ci_configurations": [pct(np.percentile(by_cfg, 2.5)), pct(np.percentile(by_cfg, 97.5))],
                      "ci_datasets": [pct(np.percentile(by_ds, 2.5)), pct(np.percentile(by_ds, 97.5))]}
    return out


def main(argv=None) -> None:
    import os
    ap = argparse.ArgumentParser(description="GIFT-Eval evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("checkpoint")
    m.add_argument("--no-flip", action="store_true")
    m.add_argument("--no-clamp", action="store_true")
    m.add_argument("--device", default="cuda")
    sub.add_parser("seasonal-naive")
    for s in (m, sub.choices["seasonal-naive"]):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--split", choices=("test", "val"), default="test")
        s.add_argument("--gift-eval-repo", type=Path, default=Path(os.environ.get("GIFT_EVAL_REPO", "gift-eval")))
        s.add_argument("--only", nargs="*", default=None, help="leaderboard configuration names")
    g = sub.add_parser("aggregate")
    g.add_argument("results", type=Path)
    g.add_argument("seasonal_naive", type=Path)
    c = sub.add_parser("compare", help="seed-matched: --a runs of model A, --b runs of model B, same seed order")
    c.add_argument("--a", type=Path, nargs="+", required=True)
    c.add_argument("--b", type=Path, nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        print(json.dumps(compare(a.a, a.b), indent=2))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "aggregate":
        print(aggregate(a.results, a.seasonal_naive))
        return
    from dotenv import load_dotenv
    load_dotenv(a.gift_eval_repo / ".env")
    if a.cmd == "model":
        from tesseron.model import load_model
        model = load_model(a.checkpoint, a.device)
        make = lambda ds, season: TesseronPredictor(model, ds.prediction_length, a.device,  # noqa: E731
                                                    flip=not a.no_flip, clamp=not a.no_clamp)
        run(make, "tesseron", a.out, a.gift_eval_repo, a.split, a.only)
    else:
        make = lambda ds, season: SeasonalNaive(ds.prediction_length, season, ds.freq)  # noqa: E731
        run(make, "Seasonal_Naive", a.out, a.gift_eval_repo, a.split, a.only)


if __name__ == "__main__":
    main()
