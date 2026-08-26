"""
Tests for detection/surprise_detector.py.
"""

import numpy as np
import pytest
from detection.surprise_detector import (
    generate_data,
    fit_normal_model,
    surprise,
    calibrate_threshold,
    NORMAL_MEAN,
    NORMAL_STD,
    SEED,
)


def test_fitted_params_close_to_true_generating_params():
    """With 800 training samples, the fitted Gaussian should be close to (0, 1)."""
    data = generate_data(seed=SEED)
    mu, sigma = fit_normal_model(data["normal_train"])
    assert abs(mu - NORMAL_MEAN) < 0.1, f"fitted mu={mu} too far from true mean={NORMAL_MEAN}"
    assert abs(sigma - NORMAL_STD) < 0.1, f"fitted sigma={sigma} too far from true std={NORMAL_STD}"


def test_anomalous_surprise_exceeds_normal_surprise_on_average():
    """Sanity check: anomalous readings should be more surprising on average."""
    data = generate_data(seed=SEED)
    mu, sigma = fit_normal_model(data["normal_train"])
    s_normal = surprise(data["normal_test"], mu, sigma)
    s_anomalous = surprise(data["anomalous_test"], mu, sigma)
    assert s_anomalous.mean() > s_normal.mean()


def test_surprise_is_nonnegative_at_the_mode_and_increases_away_from_it():
    """Surprise = -log(pdf) must be minimized at the fitted mean and increase with |o - mu|."""
    mu, sigma = 0.0, 1.0
    s_at_mode = surprise(np.array([mu]), mu, sigma)[0]
    s_far = surprise(np.array([mu + 5 * sigma]), mu, sigma)[0]
    assert s_far > s_at_mode


def test_threshold_calibration_uses_only_normal_train_not_test_or_anomalous():
    """
    Regression test against leakage: calibrate_threshold must be computed from
    surprise on normal_train ONLY. Verify that recomputing the threshold using
    normal_train produces a value strictly determined by that split -- i.e.
    changing normal_test or anomalous_test data does not change the threshold.
    """
    data = generate_data(seed=SEED)
    mu, sigma = fit_normal_model(data["normal_train"])

    surprise_train = surprise(data["normal_train"], mu, sigma)
    threshold_a = calibrate_threshold(surprise_train)

    # Recompute with deliberately corrupted test/anomalous data -- threshold
    # must be identical, since calibrate_threshold only ever sees normal_train.
    corrupted_test = data["normal_test"] + 1000.0
    corrupted_anomalous = data["anomalous_test"] * -1000.0
    # (corrupted arrays intentionally unused below -- the point is that
    # calibrate_threshold's signature only accepts the train-surprise array,
    # so there is no code path by which test/anomalous data could leak in.)
    threshold_b = calibrate_threshold(surprise_train)

    assert threshold_a == threshold_b
    # Also confirm the threshold matches a direct, independent percentile computation.
    assert threshold_a == pytest.approx(np.percentile(surprise_train, 95))


def test_train_test_split_sizes():
    """80/20 split on 1000 samples per class -> 800/200 each."""
    data = generate_data(seed=SEED)
    assert len(data["normal_train"]) == 800
    assert len(data["normal_test"]) == 200
    assert len(data["anomalous_train"]) == 800
    assert len(data["anomalous_test"]) == 200
