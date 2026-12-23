import numpy as np

from baselines import seasonal_naive
from conformal import conformal_quantile, coverage
from data_loader import chronological_split, generate_synthetic_weather


def test_quantile_is_the_finite_sample_order_statistic():
    residuals = np.array([3.0, -9.0, 1.0, -7.0, 5.0, -2.0, 8.0, -4.0, 6.0])
    zeros = np.zeros(9)
    assert conformal_quantile(residuals, zeros, alpha=0.1) == 9.0  # k = ceil(10 * 0.9) = 9
    assert conformal_quantile(residuals, zeros, alpha=0.2) == 8.0  # k = 8
    assert conformal_quantile(residuals, zeros, alpha=0.25) == 8.0  # k = ceil(7.5) = 8


def test_quantile_is_infinite_with_too_few_calibration_points():
    assert conformal_quantile(np.arange(8.0), np.zeros(8), alpha=0.1) == float("inf")


def test_coverage_is_close_to_nominal_on_generated_noise():
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(500):
        cal, test = rng.normal(size=99), rng.normal(size=108)  # n = 99 makes the expected coverage exactly 90/100
        q = conformal_quantile(cal, np.zeros(99), alpha=0.1)
        covered.append(coverage(test, np.zeros(108), q))
    assert abs(np.mean(covered) - 0.9) < 0.01


def test_coverage_is_close_to_nominal_with_calibration_before_test_on_synthetic_weather():
    _, y = generate_synthetic_weather(100_000, seed=7)
    _, _, ca, te = chronological_split(len(y))
    ca_idx, te_idx = np.arange(ca.start, ca.stop), np.arange(te.start, te.stop)
    q = conformal_quantile(y[ca_idx], seasonal_naive(y, ca_idx), alpha=0.1)
    assert abs(coverage(y[te_idx], seasonal_naive(y, te_idx), q) - 0.9) < 0.02
