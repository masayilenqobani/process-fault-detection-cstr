"""End-to-end study: simulate the plant, train the monitors, evaluate detection,
train and cross-validate the diagnosis model, then write figures and tables to results/."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cstr_fdd import plots
from cstr_fdd.diagnosis import build_windows, cross_validated_diagnosis
from cstr_fdd.model import CSTRParams, jacobian, steady_state
from cstr_fdd.monitoring import PCAMonitor, alarm_episodes, detection_metrics
from cstr_fdd.simulate import FAULTS, FAULT_NAMES, SimConfig, make_dataset, simulate

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
WARMUP = 60
LABELS = {
    "normal": "Normal",
    "catalyst_deactivation": "Catalyst deactivation",
    "jacket_fouling": "Jacket fouling",
    "feed_concentration_step": "Feed concentration step",
    "feed_temperature_step": "Feed temperature step",
    "coolant_temperature_step": "Coolant temperature step",
    "temperature_sensor_bias": "Temperature sensor bias",
    "coolant_valve_degradation": "Coolant valve degradation",
    "analyzer_drift": "Analyzer drift",
}


def main() -> None:
    t_start = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    cfg, params = SimConfig(), CSTRParams()
    onset = int(cfg.fault_onset_min / cfg.sample_min)

    ss = steady_state(params)
    eig = np.linalg.eigvals(jacobian(params))
    print(f"Operating point: CA={ss['CA']:.3f} mol/L, conversion={ss['conversion']:.1%}, "
          f"Tc={ss['Tc']:.1f} K, Fc={ss['Fc']:.1f} L/min; open-loop eigenvalues {np.round(eig, 3)}")

    # 1. Data: fault-free runs to learn normal operation, plus a test set with every fault.
    train, _ = make_dataset(10, faults=[0], seed=1, cfg=cfg)
    calib, _ = make_dataset(5, faults=[0], seed=2, cfg=cfg)
    test, table = make_dataset(12, seed=3, cfg=cfg)
    table.to_csv(RESULTS / "test_runs.csv", index=False)
    print(f"Simulated {len(train) + len(calib) + len(test)} runs of {cfg.duration_min / 60:.0f} h "
          f"in {time.time() - t_start:.0f} s")

    # 2. Monitors trained on normal data only.
    monitors = {
        "PCA": PCAMonitor(lags=0).fit(train[:, WARMUP:]),
        "DPCA (2 lags)": PCAMonitor(lags=2).fit(train[:, WARMUP:]),
    }
    normal_test = [test[r] for r in table.loc[table.fault_id == 0, "run"]]
    limit_rows = []
    for name, mon in monitors.items():
        t2_far_theory = np.mean([np.nanmean(mon.statistics(r)[0][WARMUP:] > mon.t2_limit_theory_) for r in normal_test])
        spe_far_theory = np.mean([np.nanmean(mon.statistics(r)[1][WARMUP:] > mon.spe_limit_theory_) for r in normal_test])
        mon.calibrate(calib)
        t2_far_emp = np.mean([mon.alarms(r)["T2"][WARMUP:].mean() for r in normal_test])
        spe_far_emp = np.mean([mon.alarms(r)["SPE"][WARMUP:].mean() for r in normal_test])
        limit_rows.append({"monitor": name, "components": mon.n_components_,
                           "variance_explained_pct": round(100 * mon.explained_, 1),
                           "T2_FAR_theoretical_limit_pct": round(100 * t2_far_theory, 2),
                           "SPE_FAR_theoretical_limit_pct": round(100 * spe_far_theory, 2),
                           "T2_FAR_empirical_limit_pct": round(100 * t2_far_emp, 2),
                           "SPE_FAR_empirical_limit_pct": round(100 * spe_far_emp, 2)})
    limits = pd.DataFrame(limit_rows)
    limits.to_csv(RESULTS / "control_limits.csv", index=False)
    print(limits.to_string(index=False))

    # 3. Detection performance on every test run.
    rows = []
    for name, mon in monitors.items():
        for r in table.itertuples():
            for stat, alarm in mon.alarms(test[r.run]).items():
                far, fdr, delay = detection_metrics(alarm, onset, WARMUP)
                if r.fault_id == 0:
                    far, fdr, delay = alarm[WARMUP:].mean(), np.nan, np.nan
                rows.append({"monitor": name, "statistic": stat, "run": r.run, "fault": r.fault,
                             "magnitude": r.magnitude, "far": far, "fdr": fdr, "delay_min": delay})
    det = pd.DataFrame(rows)
    det.to_csv(RESULTS / "detection_by_run.csv", index=False)

    faulty = det[det.fault != "normal"]
    summary = (faulty.groupby(["monitor", "statistic", "fault"], sort=False)
               .agg(fdr_pct=("fdr", lambda s: 100 * s.mean()),
                    median_delay_min=("delay_min", "median"),
                    detected_runs=("delay_min", lambda s: int(s.notna().sum())),
                    runs=("delay_min", "size"))
               .reset_index())
    summary["fault_label"] = summary["fault"].map(LABELS)
    summary.round(1).to_csv(RESULTS / "detection_summary.csv", index=False)
    combined = summary[summary.statistic == "T2 or SPE"]
    far_normal = det[(det.fault == "normal")].groupby(["monitor", "statistic"])["far"].mean().mul(100).round(2)
    print(combined[["monitor", "fault", "fdr_pct", "median_delay_min", "detected_runs"]].round(1).to_string(index=False))
    print("False alarm rate on normal test runs (%):\n", far_normal.to_string())
    episodes = {name: float(np.mean([alarm_episodes(mon.alarms(r)["T2 or SPE"][WARMUP:]) * 1440 / (len(r) - WARMUP)
                                     for r in normal_test])) for name, mon in monitors.items()}
    print("Persistent false-alarm episodes per day (3 consecutive samples):", episodes)

    # 4. Diagnosis: which fault is it? Grouped cross-validation over runs.
    #    Diagnosis is triggered by the DPCA alarm, so only windows after detection count.
    dpca = det[(det.monitor == "DPCA (2 lags)") & (det.statistic == "T2 or SPE")]
    delays = dict(zip(dpca.run.astype(int), dpca.delay_min))
    X, y, groups, ages = build_windows(test, table, monitors["PCA"], onset, detection_delay=delays)
    pred, importances = cross_validated_diagnosis(X, y, groups)
    order = [FAULT_NAMES[k] for k in sorted(FAULTS)]
    acc_by_age = pd.Series({a: accuracy_score(y[ages == a], pred[ages == a]) for a in sorted(set(ages))})
    mature = ages >= 120
    cm = confusion_matrix(y, pred, labels=order)
    report = classification_report(y, pred, labels=order, target_names=[LABELS[o] for o in order], digits=3)
    windows_per_age = pd.Series(ages).value_counts().sort_index()
    (RESULTS / "diagnosis_report.txt").write_text(
        "Random forest fault diagnosis, grouped 6-fold cross-validation over runs\n"
        "Windows of 60 min ending 30 to 900 min after the fault started, kept only once the\n"
        "DPCA monitor had detected the fault (normal runs: all windows)\n\n" + report
        + "\nAccuracy by window age (minutes after onset):\n" + acc_by_age.round(3).to_string()
        + "\n\nWindows per age:\n" + windows_per_age.to_string() + "\n")
    importances.head(15).round(4).to_csv(RESULTS / "diagnosis_feature_importance.csv", header=["importance"])
    print(report)
    print("Accuracy by age:\n", acc_by_age.round(3).to_string())

    # 5. Figures.
    plots.process_diagram(FIGURES / "process_diagram.png")
    plots.run_trends(normal_test[0], FIGURES / "normal_operation.png", "24 h of normal operation (closed loop, with disturbances and sensor noise)")
    bias_meas, bias_truth = simulate([6], [2.0], seeds=[11], cfg=cfg)
    plots.run_trends(bias_meas[0], FIGURES / "silent_fault_sensor_bias.png",
                     "A silent fault: +2 K bias on the temperature sensor (starts at 8 h)", onset=onset,
                     truth={"T": bias_truth[0, :, 1], "CA": bias_truth[0, :, 0]})
    pick = {f: int(table[(table.fault == f)].run.iloc[0]) for f in
            ["jacket_fouling", "temperature_sensor_bias", "analyzer_drift"]}
    plots.monitoring_charts(monitors["DPCA (2 lags)"], [test[r] for r in pick.values()],
                            [LABELS[f] for f in pick], onset, FIGURES / "monitoring_charts.png")
    plots.detection_summary(combined, FIGURES / "detection_summary.png")
    contribs = {}
    pca = monitors["PCA"]
    for f in ["temperature_sensor_bias", "coolant_valve_degradation", "analyzer_drift", "coolant_temperature_step"]:
        runs = table[table.fault == f].run
        c = np.mean([np.nanmean(pca.spe_contributions(test[r])[onset + 120: onset + 480], axis=0) for r in runs], axis=0)
        contribs[LABELS[f]] = c
    plots.contribution_plots(contribs, FIGURES / "contribution_plots.png")
    plots.confusion(cm, [LABELS[o] for o in order], FIGURES / "diagnosis_confusion_matrix.png")

    summary_json = {
        "operating_point": {k: round(float(v), 4) for k, v in ss.items()},
        "open_loop_eigenvalues": [str(np.round(e, 4)) for e in eig],
        "runs": {"train_normal": len(train), "calibration_normal": len(calib), "test": len(test)},
        "control_limits": limit_rows,
        "false_alarm_rate_pct": {f"{m} | {s}": float(v) for (m, s), v in far_normal.items()},
        "false_alarm_episodes_per_day": {k: round(v, 2) for k, v in episodes.items()},
        "diagnosis": {"windows": int(len(y)),
                      "accuracy_all_windows": round(float(accuracy_score(y, pred)), 4),
                      "macro_f1_all_windows": round(float(f1_score(y, pred, average="macro")), 4),
                      "accuracy_120_to_900_min": round(float(accuracy_score(y[mature], pred[mature])), 4),
                      "windows_per_age": {int(k): int(v) for k, v in windows_per_age.items()},
                      "accuracy_by_age": {int(k): round(float(v), 4) for k, v in acc_by_age.items()}},
        "runtime_s": round(time.time() - t_start, 1),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary_json, indent=2))
    print(f"Done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
