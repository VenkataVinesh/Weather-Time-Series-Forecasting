import sys

import numpy as np
import pytest
import torch

import train
from data_loader import Scaler, chronological_split, make_loaders


class _Prepared(Exception):
    pass


def _encode_features(steps: np.ndarray) -> np.ndarray:
    return np.column_stack([steps, 2.0 * steps + 100.0, 3.0 * steps + 200.0])


def _make_indexed_series(n: int) -> tuple[np.ndarray, np.ndarray]:
    # Synthetic series where every feature value and target value encodes its time step.
    steps = np.arange(n, dtype=float)
    return _encode_features(steps), steps.copy()


def _prepare_via_train(monkeypatch, features: np.ndarray, target: np.ndarray):
    captured = {}

    def capture_loaders(features_s, target_s, seq_len, splits, *args, **kwargs):
        captured["splits"] = splits
        captured["loaders"] = make_loaders(features_s, target_s, seq_len, splits, *args, **kwargs)
        raise _Prepared()

    monkeypatch.setattr(sys, "argv", ["train.py", "--seeds", "1", "--epochs", "1"])
    monkeypatch.setattr(train, "generate_synthetic_weather", lambda: (features.copy(), target.copy()))
    monkeypatch.setattr(train, "make_loaders", capture_loaders)

    with pytest.raises(_Prepared):
        train.main()

    return captured["splits"], captured["loaders"]


def test_windows_end_before_target_and_targets_stay_in_split():
    n, seq_len = 60, 6
    features, target = _make_indexed_series(n)
    splits = chronological_split(n)
    loaders = make_loaders(features, target, seq_len, splits, batch_size=16, seed=0)

    targets_by_split = []
    for split_idx, (split, loader) in enumerate(zip(splits, loaders)):
        expected = list(range(max(split.start, seq_len), split.stop))
        assert expected
        assert loader.dataset.idx == expected

        seen = []
        for x_batch, y_batch in loader:
            for x, y in zip(x_batch, y_batch):
                assert x.shape == (seq_len, features.shape[1])
                assert y.shape == (1,)
                t_val = y.item()
                step = int(round(t_val))
                assert t_val == step
                assert x[:, 0].max().item() < t_val

                window_steps = np.arange(step - seq_len, step, dtype=float)
                np.testing.assert_array_equal(x.numpy(), _encode_features(window_steps))
                seen.append(step)

        assert len(seen) == len(expected)
        if split_idx == 0:
            assert sorted(seen) == expected
        else:
            assert seen == expected

        for k, step in enumerate(loader.dataset.idx):
            _, y_item = loader.dataset[k]
            assert y_item.item() == step

        targets_by_split.append(seen)

    train_targets = set(targets_by_split[0])
    test_targets = set(targets_by_split[-1])
    assert train_targets.isdisjoint(test_targets)
    assert max(train_targets) < min(test_targets)
    for earlier, later in zip(targets_by_split, targets_by_split[1:]):
        assert max(earlier) < min(later)
        assert set(earlier).isdisjoint(later)


@pytest.mark.parametrize("cutoff_kind", ["train_end", "inside_test"])
def test_future_changes_leave_earlier_windows_and_scaled_values_identical(monkeypatch, cutoff_kind):
    n = 80
    features, target = _make_indexed_series(n)
    splits, scaled_loaders = _prepare_via_train(monkeypatch, features, target)
    raw_loaders = make_loaders(features, target, train.SEQ_LEN, splits, batch_size=16, seed=0)

    expected_fx = Scaler().fit(features[splits[0]])
    expected_ty = Scaler().fit(target[splits[0], None])
    for raw_dl, scaled_dl in zip(raw_loaders, scaled_loaders):
        assert raw_dl.dataset.idx == scaled_dl.dataset.idx
        for k in range(len(raw_dl.dataset)):
            raw_x, raw_y = raw_dl.dataset[k]
            scaled_x, scaled_y = scaled_dl.dataset[k]
            np.testing.assert_allclose(scaled_x.numpy(), expected_fx.transform(raw_x.numpy()), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(
                scaled_y.numpy(),
                expected_ty.transform(raw_y.numpy()[:, None])[:, 0],
                rtol=1e-5,
                atol=1e-5,
            )

    if cutoff_kind == "train_end":
        cutoff = splits[0].stop - 1
    else:
        cutoff = splits[-1].start + 3

    mod_features = features.copy()
    mod_target = target.copy()
    mod_features[cutoff + 1 :] = mod_features[cutoff + 1 :] * -5.0 + 1000.0
    mod_target[cutoff + 1 :] = mod_target[cutoff + 1 :] * -5.0 + 1000.0

    mod_splits, mod_scaled_loaders = _prepare_via_train(monkeypatch, mod_features, mod_target)
    assert mod_splits == splits
    mod_raw_loaders = make_loaders(mod_features, mod_target, train.SEQ_LEN, mod_splits, batch_size=16, seed=0)

    checked_earlier_windows = 0
    checked_boundary_target = False
    for raw_dl, mod_raw_dl, scaled_dl, mod_scaled_dl in zip(
        raw_loaders, mod_raw_loaders, scaled_loaders, mod_scaled_loaders
    ):
        assert raw_dl.dataset.idx == mod_raw_dl.dataset.idx == scaled_dl.dataset.idx == mod_scaled_dl.dataset.idx
        for k, step in enumerate(raw_dl.dataset.idx):
            orig_rx, orig_ry = raw_dl.dataset[k]
            mod_rx, mod_ry = mod_raw_dl.dataset[k]
            orig_sx, orig_sy = scaled_dl.dataset[k]
            mod_sx, mod_sy = mod_scaled_dl.dataset[k]

            if step <= cutoff + 1:
                torch.testing.assert_close(mod_rx, orig_rx, rtol=0, atol=0)
                torch.testing.assert_close(mod_sx, orig_sx, rtol=0, atol=0)
                checked_earlier_windows += 1
            if step <= cutoff:
                torch.testing.assert_close(mod_ry, orig_ry, rtol=0, atol=0)
                torch.testing.assert_close(mod_sy, orig_sy, rtol=0, atol=0)
            if step == cutoff + 1:
                assert not torch.equal(mod_ry, orig_ry)
                assert not torch.equal(mod_sy, orig_sy)
                checked_boundary_target = True

    assert checked_earlier_windows == cutoff + 2 - train.SEQ_LEN
    assert checked_boundary_target
