# Phase 3: Feature Dictionary & Physical Significance

## 1. Kaggle Aging & Degradation Features

| Feature | Unit | Physical Significance |
|---|---|---|
| `initial_cap_Ah` | Ah | Baseline usable discharge capacity measured at initial check-up (CU 0). |
| `cap_aged_est_Ah` | Ah | Latest check-up 1/3 C discharge capacity. |
| `soh_init_pct` | % | Capacity-based State of Health = `(cap_aged_est_Ah / initial_cap_Ah) * 100`. |
| `capacity_fade_Ah` / `capacity_fade_pct` | Ah / % | Cumulative loss of active lithium inventory / electrode capacity relative to CU 0. |
| `soh_fade_rate_per_100efc` | % / 100 EFC | Average degradation rate normalized by Equivalent Full Cycles (strictly causal up to `t`). |
| `soh_fade_rate_per_day` | % / day | Calendar-normalized degradation rate up to `t`. |
| `rolling3_soh_mean` / `rolling3_soh_std` | % | Short-term smoothed SoH trajectory and check-up measurement volatility. |
| `z_ref_now_mOhm` / `z_growth_pct` | mOhm / % | Reference EIS impedance magnitude (SoC 50%, room temp) and growth vs initial baseline (SEI & charge-transfer resistance growth). |
| `z_1khz_mOhm` / `z_1hz_mOhm` | mOhm | High-frequency ohmic/SEI impedance (~1 kHz) vs mid/low-frequency charge-transfer impedance (~1 Hz). |
| `r_ref_10ms_mOhm` / `r_ref_1s_mOhm` | mOhm | Pulse DC internal resistance at 10 ms (ohmic) and 1 s (ohmic + polarization). |
| `op_temp_mean_degC` / `op_temp_max_degC` | degC | Preceding operational cycling temperature exposure driving Arrhenius SEI growth and lithium plating risk. |
| `efc` / `elapsed_days` | EFC / days | Cumulative charge throughput normalized to 3.0 Ah nominal capacity, and calendar age. |
| `horizon_days` / `horizon_efc` | days / EFC | Planned forecasting horizon from current check-up `t` to target check-up `t + k`. |

## 2. NASA Operational Power & Energy Features

| Feature | Unit | Physical Significance |
|---|---|---|
| `power_discharge_W` | W | Instantaneous electrical power output `V_measured * (-Current_measured)`. |
| `cum_energy_Wh` | Wh | Numerical trapezoidal integral of discharge power over elapsed time (`integral P dt / 3600`). |
| `soc_cycle_pct` | % | Within-cycle Coulomb-counted State of Charge relative to cycle discharge capacity. |
| `power_lag1_W`..`power_lag5_W` | W | Causal autoregressive power history within the discharge profile. |
| `power_roll5_mean_W` / `power_roll5_std_W` | W | Short-term load stability and variance over the last 5 samples. |
| `dV_dt_V_per_s` / `dT_dt_degC_per_s` | V/s, degC/s | Voltage knee steepness (accelerates near empty SoC) and self-heating rate. |
| `cycle_soh_pct` / `last_Re_Ohm` | % / Ohm | Cell health context and prior electrolyte ohmic resistance governing I^2*R losses. |
