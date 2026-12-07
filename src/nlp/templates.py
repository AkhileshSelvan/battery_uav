"""Deterministic Jinja2 Templates for NASA Battery Intelligence Explanations."""

from __future__ import annotations

from jinja2 import Environment, StrictUndefined


JINJA_ENV = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)


TEMPLATES = {
    "battery_health": JINJA_ENV.from_string(
        "{% if current_soh is none or predicted_soh is none %}"
        "Battery health prediction cannot be determined reliably because required capacity measurements or model outputs are unavailable."
        "{% else %}"
        "The cell is currently operating at {{ '%.1f'|format(current_soh) }}% State of Health (initial-capacity baseline). "
        "Over the next {{ prediction_horizon }} {{ horizon_unit }}, its health is estimated to "
        "{% if predicted_soh < current_soh %}decline to approximately {{ '%.1f'|format(predicted_soh) }}%"
        "{% elif predicted_soh > current_soh %}remain near {{ '%.1f'|format(predicted_soh) }}%"
        "{% else %}remain steady at {{ '%.1f'|format(predicted_soh) }}%{% endif %}. "
        "{% if main_factor_label %}{{ main_factor_label|capitalize }} is the primary contributing factor in the model estimate. {% endif %}"
        "{% if lower_bound is not none and upper_bound is not none %}"
        "The calibrated {{ confidence_pct }}% prediction interval is {{ '%.1f'|format(lower_bound) }}% to {{ '%.1f'|format(upper_bound) }}%."
        "{% else %}"
        "Prediction uncertainty has not yet been calibrated."
        "{% endif %}"
        "{% endif %}"
    ),
    "capacity_degradation": JINJA_ENV.from_string(
        "{% if current_capacity_ah is none or predicted_capacity_ah is none %}"
        "Future capacity degradation cannot be estimated reliably because usable capacity measurements or model predictions are unavailable."
        "{% else %}"
        "Current usable capacity is {{ '%.3f'|format(current_capacity_ah) }} Ah (relative to {{ '%.3f'|format(initial_capacity_ah) }} Ah initial baseline, "
        "representing {{ '%.1f'|format(capacity_fade_pct) }}% cumulative fade). "
        "After {{ prediction_horizon }} {{ horizon_unit }}, capacity is estimated at {{ '%.3f'|format(predicted_capacity_ah) }} Ah"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.3f'|format(lower_bound) }} to {{ '%.3f'|format(upper_bound) }} Ah){% endif %}. "
        "{% if main_factor_label %}Key model driver: {{ main_factor_label }}.{% endif %}"
        "{% endif %}"
    ),
    "rul": JINJA_ENV.from_string(
        "{% if rul_unavailable_reason %}"
        "Remaining Useful Life cannot be precisely determined: {{ rul_unavailable_reason }}"
        "{% elif predicted_rul_cycles is none %}"
        "Remaining Useful Life prediction is currently unavailable."
        "{% else %}"
        "Based on the observed degradation trajectory, the model estimates approximately {{ '%.0f'|format(predicted_rul_cycles) }} cycles "
        "before reaching the configured {{ eol_threshold_pct|int }}% initial-capacity end-of-life threshold"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.0f'|format(lower_bound) }} to {{ '%.0f'|format(upper_bound) }} cycles){% endif %}. "
        "{% if is_censored %}Note: This cell did not cross the {{ eol_threshold_pct|int }}% threshold during recorded NASA testing, so its true end-of-life remains right-censored. {% endif %}"
        "This threshold is a configurable modeling assumption rather than a universal safety limit."
        "{% endif %}"
    ),
    "voltage_forecast": JINJA_ENV.from_string(
        "{% if predicted_voltage_v is none %}"
        "Future voltage forecasting is unavailable because continuous discharge waveform records are missing."
        "{% else %}"
        "Measured terminal voltage is {{ '%.3f'|format(current_voltage_v) }} V. "
        "Over the upcoming {{ horizon_seconds|int }}-second horizon, voltage is forecast at {{ '%.3f'|format(predicted_voltage_v) }} V"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.3f'|format(lower_bound) }} to {{ '%.3f'|format(upper_bound) }} V){% endif %}. "
        "{% if main_factor_label %}Primary model driver: {{ main_factor_label }}.{% endif %}"
        "{% endif %}"
    ),
    "current_forecast": JINJA_ENV.from_string(
        "{% if predicted_current_a is none %}"
        "Future current forecasting is unavailable because continuous discharge current records are missing."
        "{% else %}"
        "Measured terminal current is {{ '%.3f'|format(current_current_a) }} A (negative indicates discharge). "
        "Over the upcoming {{ horizon_seconds|int }}-second horizon, current is forecast at {{ '%.3f'|format(predicted_current_a) }} A"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.3f'|format(lower_bound) }} to {{ '%.3f'|format(upper_bound) }} A){% endif %}. "
        "{% if main_factor_label %}Primary model driver: {{ main_factor_label }}.{% endif %}"
        "{% endif %}"
    ),
    "power_consumption": JINJA_ENV.from_string(
        "{% if predicted_power_w is none %}"
        "Future operational power forecasting is unavailable because continuous voltage-current logs are missing."
        "{% else %}"
        "Measured instantaneous discharge power is {{ '%.2f'|format(current_power_w) }} W. "
        "Based on recent operating behaviour, discharge power over the next {{ horizon_seconds|int }}-second window is forecast at {{ '%.2f'|format(predicted_power_w) }} W"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.2f'|format(lower_bound) }} to {{ '%.2f'|format(upper_bound) }} W){% endif %}. "
        "{% if main_factor_label %}Primary operational driver in the model: {{ main_factor_label }}.{% endif %}"
        "{% endif %}"
    ),
    "energy_consumption": JINJA_ENV.from_string(
        "{% if remaining_energy_wh is none %}"
        "Remaining operational energy cannot be estimated because continuous discharge telemetry is unavailable."
        "{% else %}"
        "Cumulative energy delivered in the current discharge cycle is {{ '%.2f'|format(cumulative_energy_wh) }} Wh. "
        "Estimated remaining deliverable energy in this cycle is {{ '%.2f'|format(remaining_energy_wh) }} Wh"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.2f'|format(lower_bound) }} to {{ '%.2f'|format(upper_bound) }} Wh){% endif %}."
        "{% endif %}"
    ),
    "temperature_forecast": JINJA_ENV.from_string(
        "{% if predicted_temp_c is none %}"
        "Temperature forecasting is unavailable because cell surface temperature telemetry is missing."
        "{% else %}"
        "Measured cell temperature is {{ '%.2f'|format(current_temp_c) }} degC. "
        "Over the upcoming {{ horizon_seconds|int }}-second window, cell temperature is forecast at {{ '%.2f'|format(predicted_temp_c) }} degC"
        "{% if lower_bound is not none and upper_bound is not none %} (prediction interval {{ '%.2f'|format(lower_bound) }} to {{ '%.2f'|format(upper_bound) }} degC){% endif %}. "
        "Continue monitoring the battery under the configured operating conditions."
        "{% endif %}"
    ),
    "anomaly": JINJA_ENV.from_string(
        "{% if not is_anomalous %}"
        "No abnormal degradation, thermal, impedance, or data-quality anomalies were flagged in the latest validated cycle."
        "{% else %}"
        "Diagnostic check classified the current observation as {{ overall_category }}. "
        "{% for f in findings %}{{ f.detail }} {% endfor %}"
        "Note: Statistical anomalies indicate deviation from training baselines and require engineering verification before assigning a root cause."
        "{% endif %}"
    ),
    "maintenance_recommendation": JINJA_ENV.from_string(
        "Maintenance status: {{ status }}. {{ reason }} Recommended action: {{ action }} "
        "(Note: Predictive maintenance advisories support inspection planning and are separate from hardware safety cutoffs.)"
    ),
    "mission_readiness": JINJA_ENV.from_string(
        "Readiness status: {{ readiness_status }}. {{ summary }}"
    ),
}
