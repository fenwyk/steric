//! Automated parameter sweeps (adiabatic `E_diss(f_clk)` and thermal jitter / BER) with CSV export.

use std::fmt::Write;

use serde::{Deserialize, Serialize};

use crate::model::{CircuitSpec, Regime};
use crate::solver::{SimError, SimWorld};

/// Single point on an adiabatic dissipation-vs-frequency curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdiabaticPoint {
    /// Clock period in reduced time units (`T0`).
    pub period_reduced: f64,
    /// Clock frequency in SI hertz.
    pub freq_hz: f64,
    /// Energy dissipated per full clock cycle in SI joules.
    pub dissipation_j: f64,
    /// Energy dissipated per full clock cycle in multiples of `k_B T` at `300 K`.
    pub dissipation_kt_300k: f64,
    /// Peak steric contact force observed during the measured cycle in SI newtons.
    pub peak_steric_force_n: f64,
    /// First-Law energy balance residual at end of measured cycle (reduced units).
    pub first_law_residual: f64,
}

/// Single point on a thermal jitter / bit-error-rate sweep across bath temperatures.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalPoint {
    /// Bath temperature in kelvin.
    pub temp_k: f64,
    /// RMS displacement deviation from the noiseless reference trajectory (stroke units).
    pub rms_jitter_stroke: f64,
    /// Peak displacement deviation from the noiseless reference trajectory (stroke units).
    pub max_jitter_stroke: f64,
    /// Fraction of sampled logic rods whose decoded logic level differed from noiseless (`0.0..=1.0`).
    pub error_rate: f64,
}

/// Runs an adiabatic dissipation sweep on `base_spec` over `periods_reduced`.
///
/// Uses deterministic zero-temperature viscous drag (`temp_k = 0.0` for nanoscale regimes, or
/// the circuit's existing macro regime) so dissipation per cycle is smooth and free of thermal
/// variance, while reporting `dissipation_kt_300k` against the `300 K` thermal reference.
///
/// # Errors
/// Returns [`SimError`] if `base_spec` fails validation.
pub fn run_adiabatic_sweep(
    base_spec: &CircuitSpec,
    periods_reduced: &[f64],
) -> Result<Vec<AdiabaticPoint>, SimError> {
    let mut results = Vec::with_capacity(periods_reduced.len());

    for &period in periods_reduced {
        let mut spec = base_spec.clone();
        spec.clock.period_reduced = period.max(1.0);
        // Zero thermal noise for clean deterministic dissipation measurement.
        if let Regime::Nanoscale { drag_kgps, .. } = spec.regime {
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0,
                drag_kgps,
            };
        }
        // Keep sweep runtime brisk while preserving stability (dt <= 0.005).
        spec.dt_reduced = spec.dt_reduced.clamp(0.003, 0.005);

        let mut world = SimWorld::new(spec, 7)?;
        world.set_trace_recording(0, 1);

        let steps_per_cycle = (period / world.dt_reduced()).round().max(1.0) as u64;
        // 1 warm-up cycle to settle startup transients, then 1 clean measured cycle.
        world.step_n(steps_per_cycle);
        world.reset_energy_counters();

        let mut peak_steric_red = 0.0_f64;
        let sample_every = (steps_per_cycle / 120).max(1);
        for step in 0..steps_per_cycle {
            world.step_one();
            if step.is_multiple_of(sample_every) {
                for c in world.active_contacts() {
                    peak_steric_red = peak_steric_red.max(c.force_magnitude);
                }
            }
        }

        let scale = world.scale();
        let e = world.energy();
        let q_red = e.cumulative_dissipation;
        results.push(AdiabaticPoint {
            period_reduced: period,
            freq_hz: scale.freq_to_si(1.0 / period),
            dissipation_j: scale.energy_to_si(q_red),
            dissipation_kt_300k: scale.energy_in_kt(q_red, 300.0),
            peak_steric_force_n: scale.force_to_si(peak_steric_red),
            first_law_residual: e.first_law_residual(),
        });
    }

    Ok(results)
}

/// Runs a thermal-jitter & bit-error-rate sweep across `temps_k` against a noiseless reference run.
///
/// # Errors
/// Returns [`SimError`] if `base_spec` fails validation.
pub fn run_thermal_sweep(
    base_spec: &CircuitSpec,
    temps_k: &[f64],
    seed: u64,
) -> Result<Vec<ThermalPoint>, SimError> {
    let drag_kgps = match base_spec.regime {
        Regime::Nanoscale { drag_kgps, .. } => drag_kgps.max(base_spec.scale.damping_kgps() * 0.01),
        Regime::MemsFlexure {
            squeeze_drag_kgps, ..
        } => squeeze_drag_kgps.max(base_spec.scale.damping_kgps() * 1.0e-4),
        Regime::Macro { .. } => base_spec.scale.damping_kgps() * 0.05,
    };

    // 1. Run noiseless reference for 1 full cycle and record end-of-hold rod states.
    let mut ref_spec = base_spec.clone();
    ref_spec.regime = Regime::Nanoscale {
        temp_k: 0.0,
        drag_kgps,
    };
    ref_spec.dt_reduced = ref_spec.dt_reduced.clamp(0.003, 0.005);

    let mut ref_world = SimWorld::new(ref_spec.clone(), seed)?;
    ref_world.set_trace_recording(0, 1);

    let period = ref_world.clock().period_reduced;
    // Sample at 40% into the cycle (hold window for both retractile and 4-phase circuits).
    let sample_steps = (0.40 * period / ref_world.dt_reduced()).round().max(1.0) as u64;
    ref_world.step_n(sample_steps);

    let rod_count = ref_world.spec().rods.len();
    let mut ref_q = Vec::with_capacity(rod_count);
    let mut ref_bits = Vec::with_capacity(rod_count);
    for i in 0..rod_count {
        if let Some(snap) = ref_world.rod_snapshot(i) {
            ref_q.push(snap.q);
            ref_bits.push(snap.logic_level);
        }
    }

    // 2. Sweep bath temperatures and compare against the noiseless reference.
    let mut out = Vec::with_capacity(temps_k.len());
    for (idx, &temp_k) in temps_k.iter().enumerate() {
        let mut spec = ref_spec.clone();
        spec.regime = Regime::Nanoscale { temp_k, drag_kgps };
        let mut world = SimWorld::new(spec, seed.wrapping_add((idx as u64 + 1) * 7919))?;
        world.set_trace_recording(0, 1);
        world.step_n(sample_steps);

        let mut sq_sum = 0.0;
        let mut max_dev = 0.0_f64;
        let mut checked_bits = 0usize;
        let mut err_bits = 0usize;

        for i in 0..rod_count {
            if let Some(snap) = world.rod_snapshot(i) {
                let dev = (snap.q - ref_q[i]).abs();
                sq_sum += dev * dev;
                max_dev = max_dev.max(dev);
                if let Some(expected_bit) = ref_bits[i] {
                    checked_bits += 1;
                    if snap.logic_level != Some(expected_bit) {
                        err_bits += 1;
                    }
                }
            }
        }

        let rms = if rod_count > 0 {
            (sq_sum / (rod_count as f64)).sqrt()
        } else {
            0.0
        };
        let error_rate = if checked_bits > 0 {
            (err_bits as f64) / (checked_bits as f64)
        } else {
            0.0
        };

        out.push(ThermalPoint {
            temp_k,
            rms_jitter_stroke: rms,
            max_jitter_stroke: max_dev,
            error_rate,
        });
    }

    Ok(out)
}

/// Formats an adiabatic sweep into standard CSV with SI and `kT` columns.
#[must_use]
pub fn adiabatic_sweep_to_csv(points: &[AdiabaticPoint]) -> String {
    let mut out = String::from(
        "period_reduced,freq_hz,dissipation_j,dissipation_kt_300k,peak_steric_force_n,first_law_residual\n",
    );
    for p in points {
        let _ = writeln!(
            out,
            "{:.4},{:.6e},{:.6e},{:.6},{:.6e},{:.6e}",
            p.period_reduced,
            p.freq_hz,
            p.dissipation_j,
            p.dissipation_kt_300k,
            p.peak_steric_force_n,
            p.first_law_residual
        );
    }
    out
}

/// Formats a thermal sweep into standard CSV.
#[must_use]
pub fn thermal_sweep_to_csv(points: &[ThermalPoint]) -> String {
    let mut out = String::from("temp_k,rms_jitter_stroke,max_jitter_stroke,error_rate\n");
    for p in points {
        let _ = writeln!(
            out,
            "{:.2},{:.6},{:.6},{:.6}",
            p.temp_k, p.rms_jitter_stroke, p.max_jitter_stroke, p.error_rate
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdk0::{MaterialPreset, build_adiabatic_inverter};

    #[test]
    fn adiabatic_sweep_monotonically_decreases_and_formats_csv() {
        let spec = build_adiabatic_inverter(MaterialPreset::DiamondNm, false, 60.0);
        let pts = run_adiabatic_sweep(&spec, &[30.0, 90.0, 270.0]).unwrap();
        assert_eq!(pts.len(), 3);
        assert!(pts[1].dissipation_kt_300k < pts[0].dissipation_kt_300k * 0.5);
        assert!(pts[2].dissipation_kt_300k < pts[1].dissipation_kt_300k * 0.5);
        let csv = adiabatic_sweep_to_csv(&pts);
        assert_eq!(csv.lines().count(), 4);
    }

    #[test]
    fn thermal_sweep_jitter_increases_with_temperature() {
        let spec = build_adiabatic_inverter(MaterialPreset::DiamondNm, false, 60.0);
        let pts = run_thermal_sweep(&spec, &[50.0, 300.0, 3000.0], 42).unwrap();
        assert_eq!(pts.len(), 3);
        assert!(pts[2].rms_jitter_stroke > pts[0].rms_jitter_stroke);
        let csv = thermal_sweep_to_csv(&pts);
        assert_eq!(csv.lines().count(), 4);
    }
}
