# Fault detection and diagnosis for a jacketed CSTR

A first-principles dynamic model of an exothermic continuous stirred-tank reactor (CSTR) under PI temperature control, used to build and test a complete process-monitoring system:

1. **Detect** abnormal operation with PCA and dynamic PCA (Hotelling T² and SPE control charts).
2. **Locate** the affected measurement with contribution plots.
3. **Diagnose** which of eight faults is present with a random-forest classifier, tested on runs it has never seen.

The eight faults cover the three families a plant engineer worries about: process faults (catalyst deactivation, jacket fouling), disturbances (feed and coolant steps), and instrument or actuator faults (sensor bias, valve degradation, analyzer drift).

**Full write-up:** [technical report (PDF)](docs/CSTR_Fault_Detection_Report.pdf), also as a [Word document](docs/CSTR_Fault_Detection_Report.docx).

**Highlights**

- All **96 faulty test runs were detected** (8 faults × 12 runs, random fault sizes) with 99% control limits, at a false alarm rate of about 2% of samples on normal runs.
- **Dynamic PCA catches gradual faults much earlier** than static PCA. Analyzer drift is caught in a median of 139 min instead of 325 min, and jacket fouling in 125 min instead of 203 min. The cost is more false-alarm episodes: 3.5 a day instead of 1.8.
- **A "silent" fault is caught in 2 minutes.** With a +2 K bias on the temperature sensor, the controller keeps the *measured* temperature on set point while the *real* temperature falls by 2 K and conversion drops. The control screen looks normal, but the monitor flags it at once and the contribution plot points to the temperature sensor.
- **Diagnosis is correct for 90% of alarm windows** on unseen runs (grouped cross-validation). The only real confusion is between catalyst deactivation and analyzer drift, which is physically meaningful: both first appear as a rising concentration reading.

## The process

![Process diagram](results/figures/process_diagram.png)

A first-order irreversible reaction A → B runs in a 1,000 L reactor with a cooling jacket. The model has three states, outlet concentration $C_A$, reactor temperature $T$ and jacket temperature $T_c$, with Arrhenius kinetics:

$$\frac{dC_A}{dt} = \frac{F}{V}\,(C_{A0}-C_A) - k_0 e^{-E/RT} C_A$$

$$\frac{dT}{dt} = \frac{F}{V}\,(T_0-T) + \frac{(-\Delta H)}{\rho c_p}\,k_0 e^{-E/RT} C_A - \frac{UA}{V\rho c_p}\,(T-T_c)$$

$$\frac{dT_c}{dt} = \frac{F_c}{V_c}\,(T_{c,in}-T_c) + \frac{UA}{V_c\,\rho_c c_{p,c}}\,(T-T_c)$$

| Operating point | Value |
|---|---|
| Residence time | 10 min (F = 100 L/min, V = 1,000 L) |
| Conversion of A | 75% (C_A = 0.50 mol/L from C_A0 = 2.0 mol/L) |
| Reactor / jacket temperature | 340 K / 320 K |
| Coolant flow | 59.7 L/min (valve 30% open) |
| Heat released / removed by jacket | 150 kW / 83 kW (the rest heats the feed) |
| Open-loop eigenvalues | −0.117 ± 0.126i and −1.245 min⁻¹ (stable, underdamped) |

The reactor temperature is held at 340 K by a **PI controller** (velocity form, so there is no integral wind-up) that moves the coolant valve. It runs every minute with Kc = 3 %/K and τI = 10 min. To make the data look like a real historian, slow random disturbances (AR(1)) act on feed flow, feed temperature, feed concentration and coolant temperature, and every sensor has noise. The model is integrated with a fourth-order Runge–Kutta method (0.1 min steps), vectorised so that 123 runs of 24 h simulate in about 15 s.

Eight variables are logged every minute: feed flow, feed temperature, coolant inlet temperature, reactor temperature, jacket outlet temperature, coolant flow, valve opening and outlet concentration (online analyzer).

![Normal operation](results/figures/normal_operation.png)

## Faults

Each fault starts 8 h into a 24 h run, with a size drawn at random from the range below.

| # | Fault | Family | What changes | Size |
|---|---|---|---|---|
| 1 | Catalyst deactivation | process, gradual | k0 falls linearly | 0.015–0.03 % per min |
| 2 | Jacket fouling | process, gradual | UA falls linearly | 0.02–0.04 % per min |
| 3 | Feed concentration step | disturbance (unmeasured) | C_A0 rises | +8 to +15% |
| 4 | Feed temperature step | disturbance | T0 rises | +3 to +6 K |
| 5 | Coolant temperature step | disturbance | Tc,in rises | +3 to +6 K |
| 6 | Temperature sensor bias | instrument | reading offset | +1.0 to +2.5 K |
| 7 | Coolant valve degradation | actuator | valve passes less flow | −10 to −25% capacity |
| 8 | Analyzer drift | instrument | C_A reading drifts up | 0.04–0.08 mol/L per 16 h |

## Method

- **Data.** Ten normal runs train the monitors and five more set the control limits. The test set is 108 runs: 12 per fault and 12 normal, with fresh random seeds and fault sizes.
- **Monitoring.** Each monitor is fitted on standardised normal data. Static PCA keeps 4 components (91% of variance). Dynamic PCA (DPCA) stacks each sample with its two previous samples, so it also learns how the process moves over time, and keeps 5 components. A sample alarms when T² or SPE is above its 99% limit. A fault counts as detected at the third consecutive alarm.
- **Metrics.** False alarm rate is the share of normal samples that alarm. Detection rate is the share of samples after onset that alarm. Detection delay is the minutes from onset to detection.
- **Diagnosis.** A 60-min window of data is turned into 32 features: the mean, standard deviation and slope of each variable, plus its mean PCA residual, which shows how it breaks the normal correlations. A random forest (400 trees) names the fault. Diagnosis only runs after the DPCA alarm, so only windows after detection are used. It is tested with grouped 6-fold cross-validation: all windows from one run sit in the same fold, so the model is always scored on runs it has never seen.

## Results

### Detection

| Fault | PCA: detection rate | PCA: median delay | DPCA: detection rate | DPCA: median delay |
|---|---|---|---|---|
| Catalyst deactivation | 64.9% | 195 min | 73.0% | 165 min |
| Jacket fouling | 65.1% | 203 min | 68.3% | 125 min |
| Feed concentration step | 99.3% | 4 min | 99.7% | 4 min |
| Feed temperature step | 87.2% | 2 min | 92.2% | 2 min |
| Coolant temperature step | 90.6% | 2 min | 92.0% | 2 min |
| Temperature sensor bias | 70.9% | 2 min | 87.7% | 2 min |
| Coolant valve degradation | 79.1% | 4.5 min | 92.5% | 3 min |
| Analyzer drift | 35.9% | 325 min | 53.5% | 139 min |

Every faulty run was detected by both monitors. On the 12 normal test runs, 2.1% (PCA) and 2.2% (DPCA) of samples alarmed with T² or SPE. That works out to 1.8 and 3.5 false-alarm episodes per day.

| Control limits | PCA | DPCA |
|---|---|---|
| False alarms with theoretical limits (T² / SPE) | 1.07% / 0.77% | 1.12% / 0.49% |
| False alarms with empirical limits (T² / SPE) | 0.85% / 1.20% | 1.28% / 0.95% |

Both kinds of limit land close to the 1% design target here. Empirical limits are kept as the default because real process data are autocorrelated, which can break the independence assumption behind the theoretical ones.

![Detection summary](results/figures/detection_summary.png)

![Monitoring charts](results/figures/monitoring_charts.png)

### The silent fault

![Sensor bias](results/figures/silent_fault_sensor_bias.png)

When the temperature sensor reads 2 K high, the controller "corrects" a problem that does not exist. It cools the reactor 2 K below set point, the reaction slows, and outlet concentration rises by about 10%. The measured temperature stays perfectly on target, so a single-variable alarm on reactor temperature would never fire. PCA sees that temperature, coolant demand and concentration no longer agree.

![Contribution plots](results/figures/contribution_plots.png)

Contribution plots point to the right sensor for the sensor bias, valve and analyzer faults. For the coolant temperature step, the largest contribution is the jacket outlet temperature, the measurement directly downstream of the fault. This is the well-known "smearing" effect: contribution plots show where a fault appears, not always its root cause, which is why a trained classifier is added on top.

### Diagnosis

![Confusion matrix](results/figures/diagnosis_confusion_matrix.png)

The classifier is right for 90.4% of 554 alarm windows (macro F1 0.87). The four step faults and the valve fault are named correctly 97–99% of the time, and jacket fouling 84%. Catalyst deactivation and analyzer drift are often confused: both begin as a slowly rising concentration reading. The only difference is that real deactivation also lowers the heat released, so the controller slowly closes the coolant valve. That difference grows with time and is small in a 60-min window.

## Engineering takeaways

- **Control loops hide faults.** A controller compensates for a biased sensor or a weak valve, so single-variable alarms stay quiet. Multivariate monitoring catches them because the relationships between variables change.
- **Gradual faults are the hard ones.** Step changes are caught within minutes. Catalyst deactivation and fouling at these rates take 2 to 3.5 hours, because early on they are smaller than normal day-to-day variation.
- **DPCA trades alarms for speed.** Modelling the process dynamics cuts the delay for gradual faults by 15–57% but doubles the false-alarm episodes. The right choice depends on what a missed fault costs compared with an operator's attention.
- **Diagnosis needs physics-aware features.** Separating deactivation from analyzer drift calls for evidence from the energy balance, such as heat duty, or longer windows, not just more data.

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py   # about 1 minute on a laptop; writes results/ and results/figures/
pytest -q                # 8 tests: mass and energy balances, stability, control, monitoring
```

## Repository structure

```
cstr_fdd/
  model.py        first-principles CSTR model, steady state, Jacobian, RK4 integrator
  simulate.py     closed-loop simulation, PI controller, disturbances, sensor noise, fault library
  monitoring.py   PCA / dynamic PCA monitor, T² and SPE limits, contributions, detection metrics
  diagnosis.py    window features and grouped cross-validated random forest
  plots.py        figures
run_pipeline.py   end-to-end study
results/          tables (CSV, JSON, text report) and figures
docs/             technical report (PDF and Word)
tests/            pytest suite
```

## Limitations and next steps

- This is a simulated plant: perfect mixing, constant volume, no analyzer delay. It is realistic in structure, but a real unit has more variables, delays and missing data.
- Next steps: benchmark the same pipeline on the Tennessee Eastman process; add EWMA or CUSUM charts on the PCA residuals for earlier detection of gradual faults; try nonlinear monitors (kernel PCA, autoencoders); run the monitor as a streaming service on live historian data.

## References

- Ku, W., Storer, R. H. and Georgakis, C. (1995). Disturbance detection and isolation by dynamic principal component analysis. *Chemometrics and Intelligent Laboratory Systems*, 30, 179–196.
- Jackson, J. E. and Mudholkar, G. S. (1979). Control procedures for residuals associated with principal component analysis. *Technometrics*, 21, 341–349.
- Chiang, L. H., Russell, E. L. and Braatz, R. D. (2001). *Fault Detection and Diagnosis in Industrial Systems*. Springer.
- Qin, S. J. (2003). Statistical process monitoring: basics and beyond. *Journal of Chemometrics*, 17, 480–502.
- Seborg, D. E., Edgar, T. F., Mellichamp, D. A. and Doyle, F. J. (2016). *Process Dynamics and Control*, 4th ed. Wiley.

---

Nqobani Masayile · B.Eng. (Honors) Chemical Engineering · M.S. Information Systems Technology candidate, The George Washington University · [LinkedIn](https://www.linkedin.com/in/nqobani-masayile-264085345)
