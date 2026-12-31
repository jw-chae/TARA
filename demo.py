"""Predict the AUROC of products of detectors and compare the product with the sum of z-scores.

    python demo.py

scores/*.npz hold the image scores of five detectors, for the test images and for the clean
training images of each category (reference scores exclude the image's own patches).
"""
from itertools import combinations
from pathlib import Path

import numpy as np

import fusion as F

ROOT = Path(__file__).resolve().parent / "scores"


def evaluate(data, members):
    """Mean over categories: product, predicted product, equal weights, sum, each detector alone."""
    rows = []
    for k in range(len(data["categories"])):
        test = data["test"][members][:, data["test_category"] == k].astype(float)
        ref = data["ref"][members][:, data["ref_category"] == k].astype(float)
        label = data["test_label"][data["test_category"] == k].astype(bool)
        alone = np.array([F.auroc(s, label) for s in test])
        d = F.separation(alone)
        R = (F.rank_correlation(test[:, label]) + F.rank_correlation(test[:, ~label])) / 2
        rows.append([F.auroc(F.product(test), label),
                     F.predicted_auroc(F.implicit_weights(ref), d, R),
                     F.predicted_auroc(np.ones(len(ref)), d, R),
                     F.auroc(F.sum_of_zscores(test, ref), label), *alone])
    return 100 * np.mean(rows, 0)


print("                          error of the formula           AUROC")
print("benchmark  detectors  products  weights c_j  equal   best one  product    sum")
for size in (2, 3):
    for name in ("mvtec", "visa"):
        data = dict(np.load(ROOT / f"{name}.npz"))
        r = np.array([evaluate(data, list(m)) for m in combinations(range(len(data["test"])), size)])
        error, equal = np.abs(r[:, [0]] - r[:, 1:3]).mean(0)
        print(f"{name:9s}  {size:9d}  {len(r):8d}  {error:11.2f}  {equal:5.2f}   "
              f"{r[:, 4:].max(1).mean():8.2f}  {r[:, 0].mean():7.2f}  {r[:, 3].mean():5.2f}")
