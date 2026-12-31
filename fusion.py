"""The implicit weights in a product of anomaly scores (NumPy and SciPy only).

Arrays have one row per detector: `test` is (detectors, test images) and `ref` is
(detectors, clean reference images). All scores are positive, higher is more anomalous.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm, rankdata


def auroc(score, label):
    """AUROC of one score, ties count one half."""
    label = np.asarray(label, bool)
    p, n = label.sum(), (~label).sum()
    return (rankdata(score)[label].sum() - p * (p + 1) / 2) / (p * n)


def rank_correlation(scores):
    """Correlation matrix of the normal scores of the ranks."""
    return np.corrcoef([norm.ppf((rankdata(s) - 0.5) / len(s)) for s in scores])


def implicit_weights(ref):
    """Weight that a product gives to each score: c_j = SD / median on clean references."""
    return ref.std(1) / np.median(ref, 1)


def separation(auc, eps=1e-3):
    """Distance d_j between the two classes that gives this AUROC under Gaussian scores."""
    return np.sqrt(2) * norm.ppf(np.clip(auc, eps, 1 - eps))


def predicted_auroc(c, d, R):
    """AUROC of a product: Phi(c'd / sqrt(2 c'Rc))."""
    return norm.cdf(c @ d / np.sqrt(2 * c @ R @ c))


def product(test):
    """Log of the product of the scores (same ranking as the product)."""
    return np.log(test).sum(0)


def zscores(test, ref):
    return (test - ref.mean(1, keepdims=True)) / ref.std(1, keepdims=True)


def sum_of_zscores(test, ref):
    """Label-free default: every score gets the same weight."""
    return zscores(test, ref).sum(0)


def optimal_weights(defects, ref, ridge=1e-3):
    """Nonnegative weights for the z-scores from a few labelled defects.

    `defects` is (detectors, k). The weights maximise c'd / sqrt(c'Rc) over c >= 0, which is
    a nonnegative least squares problem. Fuse new images with `c @ zscores(test, ref)`.
    """
    k, n = defects.shape[1], ref.shape[1]
    label = np.r_[np.ones(k), np.zeros(n)]
    auc = np.array([auroc(np.r_[s, r], label) for s, r in zip(defects, ref)])
    d = separation(auc, eps=0.5 / (k * min(n, 200)))
    L = np.linalg.cholesky(rank_correlation(ref) + ridge * np.eye(len(ref)))
    c = nnls(L.T, np.linalg.solve(L, d))[0]
    return c if c.sum() > 0 else np.ones(len(ref))
