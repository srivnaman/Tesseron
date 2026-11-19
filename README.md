# Tesseron

Code for *Tesseron: A Pretrained Time-Series Forecaster for Low-Latency Inference*.

## Contents

| Path | What |
|---|---|
| `tesseron/model.py` | The full model: Tesseron and Tesseron-Lag |
| `tesseron/data.py` | Pretraining data sampling and augmentation |
| `tesseron/train.py` | Training |
| `tesseron/evaluate.py` | GIFT-Eval evaluation, Seasonal Naive, aggregate scores, seed-matched comparisons |
| `tesseron/synthetic.py` | Synthetic training series (TempoPFN generators) |
| `benchmark/` | Latency, energy and operation counts for our models and the comparison models |
| `configs/` | Training configuration of each model |
| `data/` | Frozen benchmark contexts, corpus audit, timing audit, other experiments |
| `results/gift_eval_results.csv` | Our GIFT-Eval results for every run in the paper |
| `environments.txt` | Pinned packages of each environment |
| `tests/` | Model tests |

| Model | Parameters | Config |
|---|---|---|
| Tesseron | 1,517,280 | `configs/tesseron.json` |
| Tesseron-Tiny | 669,048 | `configs/tesseron_tiny.json` |
| patch-32 baseline | 1,483,312 | `configs/patch32.json` |
| Tesseron-Lag | 1,531,909 | `configs/tesseron_lag.json` |

## Install

Python 3.12.

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest -q tests
```

## Use a model

```python
from tesseron.model import load_model, make_batch

model = load_model("ckpt_avg8.pt")
batch = make_batch([series_1, series_2], model)     # 1-D numpy arrays
q = model.forecast(batch, horizon=48)               # (2, 48, 9): quantiles 0.1 ... 0.9
```

## Train

Data: GIFT-Eval-Pretrain (Hugging Face `Salesforce/GiftEvalPretrain`) plus synthetic series.

```bash
# synthetic series (separate CPU environment, section [synth] of environments.txt)
git clone https://github.com/automl/TempoPFN && git -C TempoPFN checkout 5969ec6ddbded5a8d2976d42504c1ae436a2f1b3
export TEMPOPFN_SRC=$PWD/TempoPFN
python -m tesseron.synthetic pool --out $SYNTH_ROOT --procs 8
python -m tesseron.synthetic mix --real-root $CORPUS --synth-root $SYNTH_ROOT \
    --audit-in data/per_logical_dataset_stage2.csv --out-root $CORPUS_MIX

# training (one GPU, about 9 hours); writes results/pretrain/tesseron_s42/ckpt_avg8.pt
python -m tesseron.train --config configs/tesseron.json --seed 42 --corpus-root $CORPUS_MIX
```

## Evaluate on GIFT-Eval

Needs a clone of `SalesforceAIResearch/gift-eval` with its data (`GIFT_EVAL` in its `.env`).

```bash
export GIFT_EVAL_REPO=/path/to/gift-eval
python -m tesseron.evaluate model results/pretrain/tesseron_s42/ckpt_avg8.pt --out results/gift_eval/tesseron_s42
python -m tesseron.evaluate seasonal-naive --out results/gift_eval/seasonal_naive
python -m tesseron.evaluate aggregate results/gift_eval/tesseron_s42 results/gift_eval/seasonal_naive
```

Add `--split val` for the validation windows used for model selection.

## Measure latency

Each comparison model runs in its own environment (sections of `environments.txt`).

```bash
# three sweeps, then the median
for i in 1 2 3; do
  python -m benchmark.latency run --model tesseron:ckpt_avg8.pt --model kairos-10m --precision fp32 --out sweep$i
done
python -m benchmark.latency merge sweep1 sweep2 sweep3 --out latency

# operations and FLOPs per forecast (CPU)
python -m benchmark.count_ops --model tesseron:ckpt_avg8.pt --out ops
```

Model names are listed at the top of `benchmark/adapters.py`. On a Jetson, add `--energy`.

## Notes

- Not timed: PDM-Femto, Metamorph1.0-4.5M (no public weights), TimeH2O-v1-tiny (gated weights), YingLong-6m (needs
  kernels not on any package index).
- Training is seeded but not bit-exact on a GPU. Tesseron-Lag's initialization differs from the original training
  code at the same seed.
- No checkpoints or training data are included.

## License

MIT.
