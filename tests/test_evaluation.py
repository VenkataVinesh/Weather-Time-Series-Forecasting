import json
import sys
from unittest.mock import Mock

import numpy as np
import torch

import train


def test_test_period_cannot_change_training_or_shift_scores(monkeypatch, tmp_path):
    features, target = train.generate_synthetic_weather()
    tr, va, te = train.chronological_split(len(target))
    hours = np.arange(te.start, te.stop)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--seeds", "1", "--epochs", "1"])
    monkeypatch.setattr(train, "generate_synthetic_weather", lambda: (features, target))

    # Give each SARIMA prediction its hour as a marker so an offset changes the score.
    sarimax = Mock()
    monkeypatch.setattr("statsmodels.tsa.statespace.sarimax.SARIMAX", sarimax)
    fit = sarimax.return_value.fit.return_value
    fit.apply.return_value.get_prediction.return_value.predicted_mean = np.arange(len(target))

    def capture(name):
        original = getattr(train, name)
        results = []

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            results.append(result)
            return result

        monkeypatch.setattr(train, name, record)
        return results

    loaders = capture("make_loaders")
    runs = capture("train_one")

    def run():
        train.main()
        train.plt.close("all")
        training, validation, test = loaders.pop()
        assert training.dataset.idx == list(range(train.SEQ_LEN, tr.stop))
        assert validation.dataset.idx == list(range(va.start, va.stop))
        np.testing.assert_array_equal(test.dataset.idx, hours)
        checkpoint = torch.load("lstm.pt", weights_only=True)
        fx, ty = checkpoint["feature_scaler"], checkpoint["target_scaler"]
        for state, values in ((fx, features[tr]), (ty, target[tr, None])):
            np.testing.assert_allclose(state["mean"], values.mean(axis=0))
            np.testing.assert_allclose(state["std"], values.std(axis=0))

        labels = torch.cat([y for _, y in test]).flatten().numpy()
        np.testing.assert_allclose(labels, (target[hours] - ty["mean"][0]) / ty["std"][0])

        np.testing.assert_array_equal(sarimax.call_args.args[0], target[tr])
        np.testing.assert_array_equal(fit.apply.call_args.args[0], target)
        scores = json.loads((tmp_path / "results.json").read_text())
        assert scores["test_points"] == len(hours)
        preds, _, idx, _ = runs.pop()
        np.testing.assert_array_equal(idx, hours)
        predictions = {
            "lstm_mean_over_seeds": preds * ty["std"][0] + ty["mean"][0],
            "persistence": target[hours - 1],
            "seasonal_naive_24h": target[hours - 24],
            "sarima_100_100_24": hours,
        }
        for name, pred in predictions.items():
            np.testing.assert_allclose(scores["mae_degC"][name], np.mean(np.abs(pred - target[hours])))
        return fx, ty, training.dataset

    fx, ty, original = run()
    features[te] += 100
    target[te] += 100
    changed_fx, changed_ty, changed = run()
    assert (fx, ty) == (changed_fx, changed_ty)
    for k in range(len(original)):
        torch.testing.assert_close(original[k], changed[k], rtol=0, atol=0)
