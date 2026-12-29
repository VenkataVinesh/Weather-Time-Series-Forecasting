import sys

import numpy as np
import pytest

import compare_data_seeds
from data_loader import chronological_split, generate_synthetic_weather


def test_data_seed_controls_the_series():
    first, again, other = (generate_synthetic_weather(seed=s) for s in (3, 3, 7))
    for a, b, c in zip(first, again, other):
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


@pytest.mark.parametrize(
    "argv", [["--data-seeds", "0"], ["--data-seeds", "1", "1"], ["--data-seeds", "-1", "1"], ["--epochs", "0"]]
)
def test_bad_arguments_are_rejected(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["compare_data_seeds.py", *argv])
    with pytest.raises(SystemExit):
        compare_data_seeds.main()


def test_every_model_is_scored_on_the_same_hours_of_each_series(monkeypatch, capsys, tmp_path):
    calls = {name: [] for name in ("train_one", "persistence", "seasonal_naive", "sarima_one_step")}

    def record(name):
        original = getattr(compare_data_seeds, name)

        def wrapper(*args):
            out = original(*args)
            calls[name].append((args, out))
            return out

        monkeypatch.setattr(compare_data_seeds, name, wrapper)

    for name in calls:
        record(name)
    monkeypatch.setattr(sys, "argv", ["compare_data_seeds.py", "--data-seeds", "3", "7", "--train-seed", "5", "--epochs", "1"])
    monkeypatch.chdir(tmp_path)
    compare_data_seeds.main()
    out = capsys.readouterr().out
    compare_data_seeds.main()
    assert capsys.readouterr().out == out

    maes, diffs = out.split("LSTM minus each baseline")
    for i, seed in enumerate((3, 7)):
        _, target = generate_synthetic_weather(seed=seed)
        tr, _, te = chronological_split(len(target))
        hours = np.arange(te.start, te.stop)
        args, run = calls["train_one"][i]
        assert args[0] == 5  # the training seed stays fixed
        np.testing.assert_array_equal(run[2], hours)
        errors = [np.mean(np.abs(run[0] * target[tr].std() + target[tr].mean() - target[hours]))]
        for name in ("persistence", "seasonal_naive", "sarima_one_step"):
            args, preds = calls[name][i]
            np.testing.assert_array_equal(args[0], target)
            np.testing.assert_array_equal(args[-1], hours)
            errors.append(np.mean(np.abs(preds - target[hours])))

        def row(text):
            return next([float(v) for v in line.split()[1:]] for line in text.splitlines() if line.split()[:1] == [str(seed)])

        assert row(maes) == pytest.approx(errors, abs=6e-4)
        assert row(diffs) == pytest.approx([errors[0] - e for e in errors[1:]], abs=6e-4)

    assert "SYNTHETIC" in out
    assert not list(tmp_path.iterdir())


def test_series_where_the_lstm_does_not_win_are_named():
    # Differences are -1, 0 and +1: a tie is not a win.
    scores = [(1.0, {"b": 2.0}, 4), (2.0, {"b": 2.0}, 4), (3.0, {"b": 2.0}, 4)]
    report = compare_data_seeds.format_report([10, 11, 12], 0, 1, scores)
    assert "lower error than b on 1 of 3 series. Data seeds where it did not: 11, 12." in report
