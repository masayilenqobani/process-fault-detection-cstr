"""Multivariate statistical process monitoring with PCA and dynamic PCA (DPCA).

The monitor learns normal operation from fault-free runs and flags samples whose
Hotelling T^2 (variation inside the PCA model) or SPE / Q statistic (variation the
model cannot explain) exceeds its control limit.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class PCAMonitor:
    def __init__(self, lags: int = 0, var_explained: float = 0.90, alpha: float = 0.01):
        self.lags = lags
        self.var_explained = var_explained
        self.alpha = alpha

    def _lag(self, X: np.ndarray) -> np.ndarray:
        """Stack each sample with its `lags` predecessors: [x_t, x_(t-1), ..., x_(t-l)]."""
        if self.lags == 0:
            return X
        n = X.shape[0]
        return np.hstack([X[self.lags - j: n - j] for j in range(self.lags + 1)])

    def fit(self, runs) -> "PCAMonitor":
        Xl = np.vstack([self._lag(np.asarray(r)) for r in runs])
        self.n_vars_ = np.asarray(runs[0]).shape[1]
        self.mean_ = Xl.mean(axis=0)
        self.std_ = Xl.std(axis=0, ddof=1)
        Z = (Xl - self.mean_) / self.std_
        n = Z.shape[0]
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        eig = s ** 2 / (n - 1)
        k = int(np.searchsorted(np.cumsum(eig) / eig.sum(), self.var_explained) + 1)
        self.n_components_ = k
        self.P_ = vt[:k].T
        self.eig_ = eig[:k]
        self.explained_ = eig[:k].sum() / eig.sum()

        # Theoretical limits: F-distribution for T^2, Jackson-Mudholkar for SPE.
        self.t2_limit_theory_ = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(1 - self.alpha, k, n - k)
        rest = eig[k:]
        th1, th2, th3 = rest.sum(), (rest ** 2).sum(), (rest ** 3).sum()
        h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
        c = stats.norm.ppf(1 - self.alpha)
        self.spe_limit_theory_ = th1 * (c * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1
                                        + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
        self.t2_limit_, self.spe_limit_ = self.t2_limit_theory_, self.spe_limit_theory_
        return self

    def calibrate(self, runs, warmup: int = 60) -> "PCAMonitor":
        """Replace the theoretical limits with empirical (1 - alpha) quantiles from
        held-out normal runs. Process data are autocorrelated, which breaks the
        independence assumption behind the theoretical limits."""
        t2, spe = zip(*(self.statistics(r) for r in runs))
        t2 = np.concatenate([a[warmup:] for a in t2])
        spe = np.concatenate([a[warmup:] for a in spe])
        self.t2_limit_ = np.nanquantile(t2, 1 - self.alpha)
        self.spe_limit_ = np.nanquantile(spe, 1 - self.alpha)
        return self

    def _scores(self, X):
        Z = (self._lag(np.asarray(X)) - self.mean_) / self.std_
        T = Z @ self.P_
        E = Z - T @ self.P_.T
        return T, E

    def _pad(self, a):
        pad_shape = (self.lags,) + a.shape[1:]
        return np.concatenate([np.full(pad_shape, np.nan), a])

    def statistics(self, X):
        """T^2 and SPE for every sample of a run (first `lags` samples are NaN)."""
        T, E = self._scores(X)
        t2 = np.sum(T ** 2 / self.eig_, axis=1)
        spe = np.sum(E ** 2, axis=1)
        return self._pad(t2), self._pad(spe)

    def spe_contributions(self, X):
        """Squared residual of each original variable (summed over its lags)."""
        _, E = self._scores(X)
        contrib = (E ** 2).reshape(E.shape[0], self.lags + 1, self.n_vars_).sum(axis=1)
        return self._pad(contrib)

    def alarms(self, X):
        t2, spe = self.statistics(X)
        a_t2 = np.nan_to_num(t2 > self.t2_limit_)
        a_spe = np.nan_to_num(spe > self.spe_limit_)
        return {"T2": a_t2.astype(bool), "SPE": a_spe.astype(bool), "T2 or SPE": (a_t2 | a_spe).astype(bool)}


def first_detection(alarm: np.ndarray, start: int, persistence: int = 3):
    """Index of the sample that completes the first run of `persistence`
    consecutive alarms at or after `start` (None if never)."""
    hits = np.convolve(alarm[start:].astype(int), np.ones(persistence, dtype=int), "valid") == persistence
    return None if not hits.any() else start + int(np.argmax(hits)) + persistence - 1


def detection_metrics(alarm: np.ndarray, onset: int, warmup: int = 60, persistence: int = 3):
    """False alarm rate before onset, detection rate after onset and detection delay (samples)."""
    far = alarm[warmup:onset].mean() if onset > warmup else np.nan
    fdr = alarm[onset:].mean()
    hit = first_detection(alarm, onset, persistence)
    return far, fdr, (np.nan if hit is None else hit - onset)


def alarm_episodes(alarm: np.ndarray, persistence: int = 3) -> int:
    """Number of separate alarm episodes an operator would see (runs of at least
    `persistence` consecutive alarmed samples)."""
    persistent = np.convolve(alarm.astype(int), np.ones(persistence, dtype=int), "valid") == persistence
    return int(np.sum(np.diff(np.concatenate([[0], persistent.astype(int)])) == 1))
