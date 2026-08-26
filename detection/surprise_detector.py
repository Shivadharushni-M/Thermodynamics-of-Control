"""
Surprise-based anomaly detection: Surprise(o) = -log p(o | fitted normal model).

Data: two simulated sensor-reading classes.
  "normal":    Gaussian(mean=0, std=1),   1000 samples
  "anomalous": Gaussian(mean=3, std=1.5), 1000 samples

Split (confirmed with user before implementing -- symmetric 80/20 on both
classes, per SPEC.md's literal wording; the anomalous TRAIN portion is
generated but deliberately never used for anything, since the detector must
only ever be fit on normal data):
  normal:    800 train (used to fit the Gaussian model) / 200 test
  anomalous: 800 train (unused)                          / 200 test
  Test set = 200 normal test + 200 anomalous test (balanced, 400 total).

Threshold calibration uses the 95th percentile of surprise on the HELD-OUT
NORMAL TRAINING split (not the test set, and never touching anomalous data)
to avoid leakage inflating reported performance.
"""

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

SEED = 42  # fixed for reproducibility, used for both data generation and the train/test split

N_SAMPLES_PER_CLASS = 1000
NORMAL_MEAN, NORMAL_STD = 0.0, 1.0
ANOMALOUS_MEAN, ANOMALOUS_STD = 3.0, 1.5
TEST_FRACTION = 0.2
THRESHOLD_PERCENTILE = 95


def generate_data(seed=SEED):
    """Generate the two simulated sensor-reading classes and split each 80/20."""
    rng = np.random.default_rng(seed)

    normal = rng.normal(NORMAL_MEAN, NORMAL_STD, N_SAMPLES_PER_CLASS)
    anomalous = rng.normal(ANOMALOUS_MEAN, ANOMALOUS_STD, N_SAMPLES_PER_CLASS)

    normal_train, normal_test = train_test_split(
        normal, test_size=TEST_FRACTION, random_state=seed
    )
    # Anomalous train split is generated for symmetry with the spec's stated
    # "1000 samples each, 80/20 split" but is intentionally unused: the
    # detector is fit on normal data only.
    anomalous_train, anomalous_test = train_test_split(
        anomalous, test_size=TEST_FRACTION, random_state=seed
    )

    return {
        "normal": normal,
        "anomalous": anomalous,
        "normal_train": normal_train,
        "normal_test": normal_test,
        "anomalous_train": anomalous_train,  # unused downstream, kept for transparency
        "anomalous_test": anomalous_test,
    }


def fit_normal_model(normal_train):
    """Fit a Gaussian to normal training data only, via scipy.stats.norm.fit."""
    mu, sigma = norm.fit(normal_train)
    return mu, sigma


def surprise(observations, mu, sigma):
    """Surprise(o) = -log p(o | N(mu, sigma)), via scipy.stats.norm.logpdf."""
    return -norm.logpdf(observations, loc=mu, scale=sigma)


def calibrate_threshold(normal_train_surprise, percentile=THRESHOLD_PERCENTILE):
    """95th percentile of surprise on held-out NORMAL TRAINING data (no leakage)."""
    return np.percentile(normal_train_surprise, percentile)


if __name__ == "__main__":
    data = generate_data()

    print("=" * 70)
    print("Step 1: Data generation")
    print("=" * 70)
    print(f"seed = {SEED}")
    for name in ("normal", "anomalous"):
        arr = data[name]
        print(f"{name:10s}: n={len(arr)}  mean={arr.mean():.4f}  std={arr.std(ddof=1):.4f}")

    print()
    print(f"normal_train:    n={len(data['normal_train'])}")
    print(f"normal_test:     n={len(data['normal_test'])}")
    print(f"anomalous_train: n={len(data['anomalous_train'])}  (generated, unused)")
    print(f"anomalous_test:  n={len(data['anomalous_test'])}")

    print()
    print("=" * 70)
    print("Step 2: Model fitting and surprise scoring")
    print("=" * 70)
    mu, sigma = fit_normal_model(data["normal_train"])
    print(f"Fitted Gaussian: mu={mu:.4f}, sigma={sigma:.4f}")
    print(f"True generating parameters: mean={NORMAL_MEAN}, std={NORMAL_STD}")
    print(f"Absolute error: |mu-true_mean|={abs(mu - NORMAL_MEAN):.4f}, "
          f"|sigma-true_std|={abs(sigma - NORMAL_STD):.4f}")

    surprise_normal_test = surprise(data["normal_test"], mu, sigma)
    surprise_anomalous_test = surprise(data["anomalous_test"], mu, sigma)

    print()
    for name, arr in (("normal_test surprise", surprise_normal_test),
                       ("anomalous_test surprise", surprise_anomalous_test)):
        print(f"{name:24s}: mean={arr.mean():.4f}  std={arr.std(ddof=1):.4f}  "
              f"min={arr.min():.4f}  max={arr.max():.4f}")

    sanity_pass = surprise_anomalous_test.mean() > surprise_normal_test.mean()
    print()
    print(f"Sanity check (anomalous mean surprise > normal mean surprise): "
          f"{'PASS' if sanity_pass else 'FAIL'}")

    print()
    print("=" * 70)
    print("Step 3: Threshold calibration and evaluation")
    print("=" * 70)

    # Calibrated on held-out NORMAL TRAINING surprise only -- never touches
    # test data or anomalous data, to avoid leakage inflating performance.
    surprise_normal_train = surprise(data["normal_train"], mu, sigma)
    threshold = calibrate_threshold(surprise_normal_train)
    print(f"Threshold (95th percentile of surprise on normal_train, n={len(data['normal_train'])}): "
          f"{threshold:.4f}")

    y_true = np.concatenate([
        np.zeros(len(surprise_normal_test), dtype=int),      # 0 = normal
        np.ones(len(surprise_anomalous_test), dtype=int),    # 1 = anomalous
    ])
    surprise_test_all = np.concatenate([surprise_normal_test, surprise_anomalous_test])
    y_pred = (surprise_test_all > threshold).astype(int)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"(metrics via sklearn.metrics)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print("Confusion matrix (rows=true [normal,anomalous], cols=pred [normal,anomalous]):")
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
