import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import train


class LagForecast(torch.nn.Module):
    def __init__(self, lag):
        super().__init__()
        self.lag = lag
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Keep the forecast fixed while exercising the normal training loop.
        return x[:, -self.lag, :1] + 0 * self.bias


def test_same_target_hours_in_celsius(monkeypatch, tmp_path):
    # Synthetic hourly temperatures. The only feature uses the same scale as the target.
    target = np.arange(40, dtype=float)
    target[32:] = [11, 13, 16, 12, 20, 17, 18, 24]
    hours = np.arange(34, 40)
    actual = target[hours]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--seeds", "1", "--epochs", "1"])
    monkeypatch.setattr(train, "generate_synthetic_weather", lambda: (target[:, None], target))
    monkeypatch.setattr(train.plt, "subplots", lambda **kwargs: (Mock(), Mock()))

    sarimax = Mock()
    monkeypatch.setattr("statsmodels.tsa.statespace.sarimax.SARIMAX", sarimax)
    full = sarimax.return_value.fit.return_value.apply.return_value
    markers = np.arange(len(target)) - 19
    full.get_prediction.return_value.predicted_mean = markers

    baselines = {}
    for name in ("persistence", "seasonal_naive", "sarima_one_step"):
        baselines[name] = Mock(wraps=getattr(train, name))
        monkeypatch.setattr(train, name, baselines[name])

    train_one = train.train_one

    def checked_run(*args):
        run = train_one(*args)
        np.testing.assert_array_equal(run[2], hours)
        return run

    monkeypatch.setattr(train, "train_one", checked_run)

    def evaluate(lag):
        monkeypatch.setattr(train, "WeatherForecastingLSTM", lambda **kwargs: LagForecast(lag))
        train.main()
        results = json.loads((tmp_path / "results.json").read_text())
        assert results["test_points"] == len(hours)
        return results["mae_degC"]

    scores = evaluate(2)
    for baseline in baselines.values():
        np.testing.assert_array_equal(baseline.call_args_list[0].args[-1], hours)
    for name, pred in {
        "persistence": target[hours - 1],
        "seasonal_naive_24h": target[hours - 24],
        "sarima_100_100_24": markers[hours],
    }.items():
        assert scores[name] == pytest.approx(np.mean(np.abs(pred - actual)))

    def check_lstm(values):
        assert values["lstm_mean_over_seeds"] == pytest.approx((5 + 1 + 4 + 5 + 2 + 7) / 6)

    check_lstm(scores)
    shifted = evaluate(3)
    with pytest.raises(AssertionError):
        check_lstm(shifted)
