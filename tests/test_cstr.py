import numpy as np

from cstr_fdd.model import CSTRParams, derivatives, jacobian, steady_state
from cstr_fdd.monitoring import PCAMonitor, alarm_episodes, detection_metrics, first_detection
from cstr_fdd.simulate import SimConfig, make_dataset, simulate

SHORT = SimConfig(duration_min=600, fault_onset_min=300)


def test_steady_state_closes_mass_and_energy_balances():
    p = CSTRParams()
    ss = steady_state(p)
    x = np.array([ss["CA"], ss["T"], ss["Tc"]])
    residual = derivatives(x, ss["Fc"], p.F, p.CA0, p.T0, p.Tc_in, 1.0, 1.0, p)
    assert np.allclose(residual, 0.0, atol=1e-9)
    assert 0.74 < ss["conversion"] < 0.76


def test_open_loop_operating_point_is_stable():
    assert np.all(np.linalg.eigvals(jacobian()).real < 0)


def test_simulation_is_reproducible():
    a, _ = simulate([0, 6], seeds=[1, 2], cfg=SHORT)
    b, _ = simulate([0, 6], seeds=[1, 2], cfg=SHORT)
    assert np.array_equal(a, b)


def test_controller_holds_temperature_set_point():
    _, truth = simulate([0], seeds=[5], cfg=SHORT)
    error = truth[0, 60:, 1] - CSTRParams().T_sp
    assert abs(error.mean()) < 0.3
    assert np.abs(error).max() < 3.0


def test_sensor_bias_is_hidden_by_the_controller():
    meas, truth = simulate([6], [2.0], seeds=[3], cfg=SHORT)
    after = slice(SHORT.fault_onset_min + 120, None)
    assert abs(meas[0, after, 3].mean() - 340.0) < 0.5   # the measured temperature looks normal
    assert truth[0, after, 1].mean() < 338.7             # the real temperature has dropped by about 2 K


def test_monitor_has_few_false_alarms_and_catches_a_valve_fault():
    train, _ = make_dataset(4, faults=[0], seed=10, cfg=SHORT)
    calib, _ = make_dataset(2, faults=[0], seed=11, cfg=SHORT)
    monitor = PCAMonitor(lags=2).fit(train[:, 60:]).calibrate(calib)
    normal, _ = make_dataset(2, faults=[0], seed=12, cfg=SHORT)
    far = np.mean([monitor.alarms(r)["T2 or SPE"][60:].mean() for r in normal])
    assert far < 0.06
    valve, _ = make_dataset(1, faults=[7], seed=13, cfg=SHORT)
    _, fdr, delay = detection_metrics(monitor.alarms(valve[0])["T2 or SPE"], SHORT.fault_onset_min)
    assert delay <= 30
    assert fdr > 0.5


def test_lagged_matrix_shape_and_order():
    X = np.arange(20, dtype=float).reshape(10, 2)
    lagged = PCAMonitor(lags=2)._lag(X)
    assert lagged.shape == (8, 6)
    assert np.array_equal(lagged[0], [4, 5, 2, 3, 0, 1])


def test_detection_needs_consecutive_alarms():
    alarm = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert first_detection(alarm, 0, persistence=3) == 8
    assert alarm_episodes(alarm, persistence=3) == 1
