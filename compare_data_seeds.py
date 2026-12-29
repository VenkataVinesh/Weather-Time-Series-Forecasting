"""Compare the LSTM with the baselines on several SYNTHETIC series, keeping the training seed fixed.

    python compare_data_seeds.py                               # data seeds 0 to 9, training seed 0, 15 epochs
    python compare_data_seeds.py --data-seeds 0 1 --epochs 1   # quick check
"""
from __future__ import annotations

import argparse

import numpy as np

from baselines import persistence, sarima_one_step, seasonal_naive
from compare_seeds import mae, summarise
from data_loader import Scaler, chronological_split, generate_synthetic_weather
from train import train_one


def score_series(data_seed: int, train_seed: int, epochs: int) -> tuple[float, dict[str, float], int]:
    """MAE in °C of the LSTM and every baseline on the same test hours of one synthetic series."""
    features, target = generate_synthetic_weather(seed=data_seed)
    splits = chronological_split(len(target))
    train = splits[0]
    fx, ty = Scaler().fit(features[train]), Scaler().fit(target[train, None])
    features_s, target_s = fx.transform(features), ty.transform(target[:, None])[:, 0]

    idx = np.arange(splits[2].start, splits[2].stop)
    y_true = target[idx]
    run = train_one(train_seed, epochs, features_s, target_s, splits)
    if not np.array_equal(run[2], idx):
        raise RuntimeError("the LSTM and the baselines were not scored on the same test hours")
    baseline_mae = {
        "persistence": mae(persistence(target, idx), y_true),
        "seasonal_naive_24h": mae(seasonal_naive(target, idx), y_true),
        "sarima_100_100_24": mae(sarima_one_step(target, train.stop, idx), y_true),
    }
    return mae(run[0] * ty.std_[0] + ty.mean_[0], y_true), baseline_mae, len(idx)


def format_report(data_seeds: list[int], train_seed: int, epochs: int, scores: list[tuple[float, dict[str, float], int]]) -> str:
    lstm_mae = [s[0] for s in scores]
    baseline_mae = {name: [s[1][name] for s in scores] for name in scores[0][1]}
    # Each series has its own baseline error, so the differences are paired before they are summarised.
    summaries = {name: summarise(np.subtract(lstm_mae, m), 0.0) for name, m in baseline_mae.items()}
    header = "".join(f"{name:>21}" for name in baseline_mae)
    lines = [
        "Data: SYNTHETIC hourly temperature (data_loader.generate_synthetic_weather), not real weather.",
        f"{len(data_seeds)} series, one per data seed. Training seed {train_seed} and {epochs} epochs for every series.",
        f"Test MAE in °C over the same {scores[0][2]} test hours for every model within a series.",
        "The epoch kept for each series has the lowest validation loss. The test split chooses nothing.",
        "",
        "MAE per series",
        f"{'data seed':>9}{'lstm':>10}{header}",
    ]
    for i, seed in enumerate(data_seeds):
        lines.append(f"{seed:>9}{lstm_mae[i]:>10.3f}" + "".join(f"{m[i]:>21.3f}" for m in baseline_mae.values()))
    lines += ["", "LSTM minus each baseline (negative means the LSTM had lower error)", f"{'data seed':>9}{'':>10}{header}"]
    for i, seed in enumerate(data_seeds):
        lines.append(f"{seed:>9}{'':>10}" + "".join(f"{s['diff'][i]:>+21.3f}" for s in summaries.values()))
    lines += [
        f"{'mean':>9}{'':>10}" + "".join(f"{s['mean']:>+21.3f}" for s in summaries.values()),
        f"{'std':>9}{'':>10}" + "".join(f"{s['std']:>21.3f}" for s in summaries.values()),
        "",
    ]
    for name, s in summaries.items():
        not_better = [str(seed) for seed, d in zip(data_seeds, s["diff"]) if d >= 0]
        lines.append(
            f"LSTM had lower error than {name} on {s['lstm_better']} of {len(data_seeds)} series. "
            f"Data seeds where it did not: {', '.join(not_better) or 'none'}."
        )
    lines += [
        "",
        "std is the sample standard deviation over series (n - 1).",
        "Every series comes from the same generator, so this says nothing about real weather. With one training",
        "seed per series, it does not separate the effect of the series from the effect of LSTM training.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=list(range(10)), help="two or more different data seeds")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    if len(args.data_seeds) < 2 or len(set(args.data_seeds)) != len(args.data_seeds):
        ap.error("--data-seeds needs at least two different values")
    if min(args.data_seeds) < 0 or args.train_seed < 0:
        ap.error("seeds must not be negative")
    if args.epochs < 1:
        ap.error("--epochs must be at least 1")
    scores = [score_series(seed, args.train_seed, args.epochs) for seed in args.data_seeds]
    print(format_report(args.data_seeds, args.train_seed, args.epochs, scores))


if __name__ == "__main__":
    main()
