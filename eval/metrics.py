"""Exact binary and online-alarm evaluation metrics for Glancer.

Implements the paper's exact metric definitions:
- Balanced Accuracy (BA = (Recall + Specificity) / 2) at a decision threshold (default 0.5).
- Tie-aware AUROC (exact-score ties counted as 1/2).
- Parent-video cluster bootstrap 95% confidence intervals (default 10,000 replicates).
- Rollout-level consecutive k-check online alarm recall and false-alarm rate.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def _auc_setup(scores: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ix = np.flatnonzero(mask)
    order = ix[np.argsort(scores[ix], kind="stable")]
    if not len(order):
        return order, np.array([], dtype=int)
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
    return order, starts


def weighted_auroc(
    y: np.ndarray,
    weights: np.ndarray,
    setup: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Weighted positive-negative concordance, with exact-score ties counted 1/2."""
    order, starts = setup
    if not len(order):
        return np.full(weights.shape[0], np.nan)
    w = weights[:, order]
    pw = np.add.reduceat(w * y[order], starts, axis=1)
    nw = np.add.reduceat(w * ~y[order], starts, axis=1)
    neg_before = np.cumsum(nw, axis=1) - nw
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(pw * (neg_before + 0.5 * nw), axis=1) / (pw.sum(1) * nw.sum(1))


def compute_binary_metrics(
    labels: Sequence[bool | int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute point estimates for BA, AUROC, recall, specificity, and FPR."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    hard = s >= threshold
    weights = np.ones((1, len(y)), dtype=np.float64)
    setup = _auc_setup(s, valid)

    with np.errstate(divide="ignore", invalid="ignore"):
        pos = weights[:, y].sum(1)
        neg = weights[:, ~y].sum(1)
        recall = (weights * (y & hard & valid)).sum(1) / pos
        specificity = (weights * (~y & ~hard & valid)).sum(1) / neg
        fpr = (weights * (~y & hard & valid)).sum(1) / neg
        ba = (recall + specificity) / 2.0
        auroc = weighted_auroc(y, weights, setup)

    def _scalar(arr: np.ndarray) -> float | None:
        v = float(arr[0])
        return v if np.isfinite(v) else None

    return {
        "BA": _scalar(ba),
        "AUROC": _scalar(auroc),
        "recall": _scalar(recall),
        "specificity": _scalar(specificity),
        "FPR": _scalar(fpr),
        "n_total": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((~y).sum()),
    }


def cluster_bootstrap_metrics(
    labels: Sequence[bool | int],
    scores: Sequence[float],
    clusters: Sequence[str],
    *,
    threshold: float = 0.5,
    replicates: int = 10000,
    seed: int = 20261114,
    batch_size: int = 1000,
) -> dict[str, Any]:
    """Compute point estimates and 95% cluster-bootstrap CIs grouped by parent video."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    hard = s >= threshold
    setup = _auc_setup(s, valid)

    point = compute_binary_metrics(y, s, threshold=threshold)
    unique_clusters = sorted(set(clusters))
    cluster_to_idx = {c: i for i, c in enumerate(unique_clusters)}
    group_ix = np.array([cluster_to_idx[c] for c in clusters], dtype=np.int64)
    n_groups = len(unique_clusters)

    rng = np.random.default_rng(seed)
    boot: dict[str, list[np.ndarray]] = {k: [] for k in ("BA", "AUROC", "recall", "specificity", "FPR")}

    remaining = replicates
    while remaining > 0:
        b = min(batch_size, remaining)
        remaining -= b
        draws = rng.integers(0, n_groups, size=(b, n_groups))
        counts = np.zeros((b, n_groups), dtype=np.float64)
        np.add.at(counts, (np.arange(b)[:, None], draws), 1.0)
        weights = counts[:, group_ix]

        with np.errstate(divide="ignore", invalid="ignore"):
            pos = weights[:, y].sum(1)
            neg = weights[:, ~y].sum(1)
            recall = (weights * (y & hard & valid)).sum(1) / pos
            specificity = (weights * (~y & ~hard & valid)).sum(1) / neg
            fpr = (weights * (~y & hard & valid)).sum(1) / neg
            ba = (recall + specificity) / 2.0
            auroc = weighted_auroc(y, weights, setup)

        boot["BA"].append(ba)
        boot["AUROC"].append(auroc)
        boot["recall"].append(recall)
        boot["specificity"].append(specificity)
        boot["FPR"].append(fpr)

    out: dict[str, Any] = {
        "n_total": point["n_total"],
        "n_positive": point["n_positive"],
        "n_negative": point["n_negative"],
        "n_clusters": n_groups,
        "threshold": threshold,
        "replicates": replicates,
        "seed": seed,
    }
    for name in ("BA", "AUROC", "recall", "specificity", "FPR"):
        samples = np.concatenate(boot[name])
        finite = samples[np.isfinite(samples)]
        out[name] = {
            "estimate": point[name],
            "ci95": np.quantile(finite, [0.025, 0.975], method="linear").tolist()
            if len(finite)
            else None,
        }
    return out


def evaluate_online_alarms(
    rollout_scores: dict[str, Sequence[float]],
    rollout_has_failure: dict[str, bool],
    *,
    threshold: float = 0.95,
    consecutive_k: int = 2,
) -> dict[str, Any]:
    """Evaluate rollout-level alarm recall and false-alarm rate under a k-in-a-row rule."""
    tp = fn = fp = tn = 0
    for rid, has_fail in rollout_has_failure.items():
        seq = rollout_scores.get(rid, ())
        streak = 0
        alarmed = False
        for p in seq:
            if p >= threshold:
                streak += 1
                if streak >= consecutive_k:
                    alarmed = True
                    break
            else:
                streak = 0
        if has_fail:
            if alarmed:
                tp += 1
            else:
                fn += 1
        else:
            if alarmed:
                fp += 1
            else:
                tn += 1

    return {
        "threshold": threshold,
        "consecutive_k": consecutive_k,
        "failures_caught": tp,
        "failures_total": tp + fn,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "false_alarm_rollouts": fp,
        "failure_free_rollouts": fp + tn,
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else None,
    }
