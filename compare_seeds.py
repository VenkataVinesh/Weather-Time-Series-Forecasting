"""Train the LSTM on several fixed seeds and compare each run with the baselines on the SYNTHETIC test split.

    python compare_seeds.py                          # seeds 0 to 4, 15 epochs, prints a report
    python compare_seeds.py --seeds 0 1 --epochs 1   # quick check
"""
from __future__ import annotations

import argparse

import numpy as np

from baselines import persistence, sarima_one_step, seasonal_naive
from data_loader import Scaler, chronological_split, generate_synthetic_weather
from train import train_one


def mae(pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y_true)))


def summarise(lstm_mae: list[float], baseline_mae: float) -> dict:
    """Per-seed LSTM minus baseline error, with its mean and sample standard deviation (n - 1)."""
    if len(lstm_mae) < 2:
        raise ValueError("at least two seeds are needed to measure a spread")
    diff = np.asarray(lstm_mae) - baseline_mae
    return {
        "diff": diff.tolist(),
        "mean": float(diff.mean()),
        "std": float(diff.std(ddof=1)),
        "lstm_better": int((diff < 0).sum()),
    }


def score_models(seeds: list[int], epochs: int) -> tuple[list[float], dict[str, float], int]:
    """MAE in °C of every LSTM run and every baseline on the same test hours."""
    features, target = generate_synthetic_weather()
    splits = chronological_split(len(target))
    train = splits[0]
    fx, ty = Scaler().fit(features[train]), Scaler().fit(target[train, None])
    features_s, target_s = fx.transform(features), ty.transform(target[:, None])[:, 0]

    idx = np.arange(splits[2].start, splits[2].stop)
    y_true = target[idx]
    lstm_mae = []
    for seed in seeds:
        run = train_one(seed, epochs, features_s, target_s, splits)
        if not np.array_equal(run[2], idx):
            raise RuntimeError("the LSTM and the baselines were not scored on the same test hours")
        lstm_mae.append(mae(run[0] * ty.std_[0] + ty.mean_[0], y_true))

    baseline_mae = {
        "persistence": mae(persistence(target, idx), y_true),
        "seasonal_naive_24h": mae(seasonal_naive(target, idx), y_true),
        "sarima_100_100_24": mae(sarima_one_step(target, train.stop, idx), y_true),
    }
    return lstm_mae, baseline_mae, len(idx)


def format_report(seeds: list[int], epochs: int, lstm_mae: list[float], baseline_mae: dict[str, float], n_test: int) -> str:
    summaries = {name: summarise(lstm_mae, m) for name, m in baseline_mae.items()}
    lines = [
        "Data: SYNTHETIC hourly temperature (data_loader.generate_synthetic_weather), not real weather.",
        f"Test MAE in °C over the same {n_test} test hours for every model. {epochs} epochs per seed.",
        "The epoch kept for each seed has the lowest validation loss. The test split chooses nothing.",
        "",
        "Baseline MAE (no training seed, one value each)",
        *(f"  {name:<20}{m:>8.3f}" for name, m in baseline_mae.items()),
        "",
        "LSTM MAE per seed, then LSTM minus each baseline (negative means the LSTM had lower error)",
        f"{'seed':>6}{'lstm':>10}" + "".join(f"{name:>21}" for name in summaries),
    ]
    for i, seed in enumerate(seeds):
        lines.append(f"{seed:>6}{lstm_mae[i]:>10.3f}" + "".join(f"{s['diff'][i]:>+21.3f}" for s in summaries.values()))
    lines += [
        f"{'mean':>6}{np.mean(lstm_mae):>10.3f}" + "".join(f"{s['mean']:>+21.3f}" for s in summaries.values()),
        f"{'std':>6}{np.std(lstm_mae, ddof=1):>10.3f}" + "".join(f"{s['std']:>21.3f}" for s in summaries.values()),
        "",
        *(f"LSTM had lower error than {name} on {s['lstm_better']} of {len(seeds)} seeds." for name, s in summaries.items()),
        "",
        "std is the sample standard deviation over seeds (n - 1). The baselines do not change with the seed,",
        "so the spread is the same in every column and comes only from LSTM training.",
        "Varying the training seed does not measure uncertainty about the data: every run uses the same",
        "synthetic series and the same test hours. A different series could give a different result.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="two or more different training seeds")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        ap.error("--seeds needs at least two different values")
    if args.epochs < 1:
        ap.error("--epochs must be at least 1")
    print(format_report(args.seeds, args.epochs, *score_models(args.seeds, args.epochs)))


if __name__ == "__main__":
    main()
