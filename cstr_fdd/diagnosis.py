"""Fault diagnosis: classify which fault is present from a window of process data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

from .simulate import VARIABLES


def window_features(run: np.ndarray, end: int, monitor, window: int = 60) -> np.ndarray:
    """Features for the window [end - window, end) of one run.

    For each variable: mean and standard deviation of the standardised signal,
    its slope (per hour) and the mean signed PCA residual, which shows how the
    variable breaks the normal correlation structure.
    """
    assert monitor.lags == 0, "use a static PCA monitor for diagnosis features"
    seg = run[end - window:end]
    mu, sd = monitor.mean_[: monitor.n_vars_], monitor.std_[: monitor.n_vars_]
    Z = (seg - mu) / sd
    hours = np.arange(window) / 60.0
    hc = hours - hours.mean()
    slope = (hc @ (Z - Z.mean(axis=0))) / (hc @ hc)
    resid = Z - (Z @ monitor.P_) @ monitor.P_.T
    return np.concatenate([Z.mean(axis=0), Z.std(axis=0), slope, resid.mean(axis=0)])


def feature_names() -> list[str]:
    return [f"{stat}_{v}" for stat in ("mean", "std", "slope", "resid") for v in VARIABLES]


def build_windows(meas, run_table, monitor, onset: int, ages=(30, 60, 120, 240, 480, 900),
                  window: int = 60, detection_delay: dict | None = None):
    """One feature row per run and per window age (minutes after fault onset).

    Diagnosis only runs once the monitor has raised an alarm, so when
    `detection_delay` (run -> samples from onset to detection) is given, windows
    of faulty runs that end before detection are left out. Windows from normal
    runs are always kept: they teach the model to recognise false alarms.
    """
    rows, labels, groups, age_col = [], [], [], []
    for _, r in run_table.iterrows():
        delay = None if detection_delay is None else detection_delay.get(int(r.run))
        for age in ages:
            if r.fault != "normal" and delay is not None and (np.isnan(delay) or age < delay):
                continue
            end = onset + age
            rows.append(window_features(meas[int(r.run)], end, monitor, window))
            labels.append(r.fault)
            groups.append(int(r.run))
            age_col.append(age)
    X = pd.DataFrame(rows, columns=feature_names())
    return X, np.array(labels), np.array(groups), np.array(age_col)


def cross_validated_diagnosis(X, y, groups, n_splits: int = 6, seed: int = 0):
    """Grouped cross-validation: all windows from one run stay in the same fold,
    so the model is always tested on runs it has never seen."""
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=2, random_state=seed)
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    clf.fit(X, y)
    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return pred, importances
