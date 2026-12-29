import sys

import numpy as np
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

import compare_seeds
from data_loader import chronological_split, generate_synthetic_weather


def test_summary_matches_hand_computed_errors():
    # Differences from 2.0 are -1, 0 and +2: mean 1/3, squared deviations sum to 14/3, variance 7/3.
    s = compare_seeds.summarise([1.0, 2.0, 4.0], 2.0)
    assert s["diff"] == [-1.0, 0.0, 2.0]
    assert s["mean"] == pytest.approx(1 / 3)
    assert s["std"] == pytest.approx((7 / 3) ** 0.5)
    assert s["lstm_better"] == 1  # a tie is not a win


def test_mae_matches_hand_computed_errors():
    assert compare_seeds.mae(np.array([1.0, 5.0, 3.0]), np.array([2.0, 3.0, 3.0])) == 1.0


def test_summary_needs_two_seeds():
    with pytest.raises(ValueError):
        compare_seeds.summarise([1.0], 2.0)


@pytest.mark.parametrize("argv", [["--seeds", "0"], ["--seeds", "1", "1"], ["--epochs", "0"]])
def test_bad_arguments_are_rejected(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["compare_seeds.py", *argv])
    with pytest.raises(SystemExit):
        compare_seeds.main()


def test_sarima_mae_matches_one_step_errors_on_test_hours():
    _, target = generate_synthetic_weather()
    train, _, test = chronological_split(len(target))
    fit = SARIMAX(target[train], order=(1, 0, 0), seasonal_order=(1, 0, 0, 24), trend="c").fit(disp=False)
    # Continue through validation with fixed parameters, then score only test residuals.
    errors = fit.extend(target[train.stop:test.stop]).resid
    expected = np.mean(np.abs(errors[test.start - train.stop:]))

    _, scores, _ = compare_seeds.score_models([], epochs=1)
    assert scores["sarima_100_100_24"] == pytest.approx(expected)


def test_two_seed_run_scores_every_model_on_the_same_hours_in_degrees(monkeypatch, capsys, tmp_path):
    _, target = generate_synthetic_weather()
    tr, _, te = chronological_split(len(target))
    hours = np.arange(te.start, te.stop)
    runs = []
    original = compare_seeds.train_one

    def record(seed, epochs, features_s, target_s, splits):
        # Scaling must come from the training split only.
        np.testing.assert_allclose(features_s[tr].mean(axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(features_s[tr].std(axis=0), 1, atol=1e-6)
        np.testing.assert_allclose(target_s, (target - target[tr].mean()) / target[tr].std(), atol=1e-6)
        run = original(seed, epochs, features_s, target_s, splits)
        runs.append((seed, run[0]))
        return run

    monkeypatch.setattr(compare_seeds, "train_one", record)
    monkeypatch.setattr(sys, "argv", ["compare_seeds.py", "--seeds", "3", "7", "--epochs", "1"])
    monkeypatch.chdir(tmp_path)
    compare_seeds.main()
    out = capsys.readouterr().out

    assert [seed for seed, _ in runs] == [3, 7]
    assert not np.array_equal(runs[0][1], runs[1][1])
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines() if line.strip()}
    persistence_mae = np.mean(np.abs(target[hours - 1] - target[hours]))
    seasonal_mae = np.mean(np.abs(target[hours - 24] - target[hours]))
    assert float(rows["persistence"][0]) == pytest.approx(persistence_mae, abs=6e-4)
    assert float(rows["seasonal_naive_24h"][0]) == pytest.approx(seasonal_mae, abs=6e-4)
    for seed, preds in runs:
        lstm = np.mean(np.abs(preds * target[tr].std() + target[tr].mean() - target[hours]))
        shown = [float(v) for v in rows[str(seed)]]
        assert shown[:3] == pytest.approx([lstm, lstm - persistence_mae, lstm - seasonal_mae], abs=6e-4)

    assert "SYNTHETIC" in out
    assert "does not measure uncertainty about the data" in out
    assert not list(tmp_path.iterdir())  # train.py's saved results are never overwritten
