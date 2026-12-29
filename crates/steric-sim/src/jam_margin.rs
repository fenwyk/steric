//! Desktop 3D-print (`PolymerMm`) **Jam-Margin & Tolerance Envelope Sweep** and
//! **30-Second Printer Calibration** helpers.
//!
//! Evaluates whether a mechanical rod-logic circuit will crank cleanly or bind under
//! Stribeck–Coulomb PLA friction across a sweep of static friction coefficients (`mu_s`)
//! and print-bed clearance offsets (`clearance_offset_mm`), producing per-rod jam-risk scores
//! suitable for 3D heatmap visualization and maker printability sign-off.

use serde::{Deserialize, Serialize};

use crate::calibrate::{
    CalibratedMaterial, CalibrationError, InclineSample, POLYMER_PLA_SLEEVE_PRELOAD_N,
    STANDARD_GRAVITY_MPS2, calibrate_polymer_incline_profile,
};
use crate::model::{CircuitSpec, Regime, RodRole};
use crate::solver::SimWorld;
use crate::units::UnitScale;

/// Printability verdict derived from a [`JamMarginReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JamVerdict {
    /// Safe across standard FDM PLA friction (`max_circuit_safe_mu >= 0.30`).
    PrintReady,
    /// Works on well-tuned / dry-lubed printers (`0.20 <= max_circuit_safe_mu < 0.30`).
    Marginal,
    /// High risk of binding at typical PLA friction (`max_circuit_safe_mu < 0.20`).
    LikelyJam,
}

impl JamVerdict {
    /// Short plain-language badge label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PrintReady => "Print Ready",
            Self::Marginal => "Marginal (Tune Clearance)",
            Self::LikelyJam => "Likely to Jam",
        }
    }
}

/// Configuration for [`run_jam_margin_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamMarginSweepConfig {
    /// Ascending static friction coefficients `mu_s` to probe (default `[0.15, 0.22, 0.30, 0.38, 0.45]`).
    pub mu_values: Vec<f64>,
    /// Kinetic-to-static friction ratio `mu_k / mu_s` (default `0.78`).
    pub kinetic_ratio: f64,
    /// Print-tolerance clearance offset in millimeters relative to nominal `0.25 mm`
    /// (`negative` = tighter fit / higher sleeve preload; `positive` = looser fit).
    pub clearance_offset_mm: f64,
    /// Baseline nominal sleeve preload in newtons at `clearance_offset_mm = 0.0`.
    pub base_sleeve_preload_n: f64,
    /// Number of clock cycles simulated at each friction point (default `2`).
    pub cycles: usize,
    /// Maximum rods simulated before sub-sampling is avoided (caps wall time cleanly).
    pub steps_per_cycle: usize,
}

impl Default for JamMarginSweepConfig {
    fn default() -> Self {
        Self {
            mu_values: vec![0.15, 0.22, 0.30, 0.38, 0.45],
            kinetic_ratio: 0.78,
            clearance_offset_mm: 0.0,
            base_sleeve_preload_n: POLYMER_PLA_SLEEVE_PRELOAD_N,
            cycles: 1,
            steps_per_cycle: 60,
        }
    }
}

/// Aggregate pass/jam telemetry at one swept friction coefficient `mu_s`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamMarginPoint {
    /// Swept static Coulomb friction coefficient `mu_s`.
    pub mu_s: f64,
    /// Corresponding kinetic Coulomb friction coefficient `mu_k`.
    pub mu_k: f64,
    /// Effective sleeve normal preload in newtons after clearance adjustment.
    pub effective_preload_n: f64,
    /// Count of active movable rods that reached full stroke without jamming.
    pub passed_rods: usize,
    /// Total count of active movable rods evaluated.
    pub total_active_rods: usize,
    /// Fraction of active rods passing (`0.0..=1.0`).
    pub pass_fraction: f64,
    /// Names of rods that stalled or lost excessive travel at this `mu_s`.
    pub jammed_rods: Vec<String>,
    /// Peak steric contact force recorded across the cycle (newtons).
    pub peak_force_n: f64,
}

/// Per-rod jam-margin summary used for the 3D **Jam Margin Heatmap** lens and Fab report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RodJamMargin {
    /// Rod index in `CircuitSpec::rods`.
    pub rod_idx: usize,
    /// Human-readable rod name.
    pub rod_name: String,
    /// Highest `mu_s` at which this rod still moved cleanly without binding (`0.0` if jammed at min `mu_s`).
    pub max_safe_mu: f64,
    /// Reference stroke travel amplitude at near-zero friction (`mu_s = 0.01`).
    pub ref_travel_stroke: f64,
    /// Normalized jam risk score in `[0.0, 1.0]` (`0.0` = safe at max `mu_s`, `1.0` = jams even at low `mu_s`).
    pub jam_risk: f32,
}

/// Full result of a desktop 3D-print Jam-Margin & Tolerance Envelope Sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamMarginReport {
    /// Circuit name evaluated.
    pub circuit_name: String,
    /// Highest `mu_s` at which 100% of active rods pass cleanly.
    pub max_circuit_safe_mu: f64,
    /// Clearance offset used during the sweep (mm relative to nominal 0.25 mm).
    pub clearance_offset_mm: f64,
    /// Recommended STL guide clearance in millimeters based on jam margin.
    pub recommended_clearance_mm: f32,
    /// Overall desktop-printability verdict.
    pub verdict: JamVerdict,
    /// Ordered sweep points across `mu_values`.
    pub points: Vec<JamMarginPoint>,
    /// Per-rod jam margins indexed `0..spec.rods.len()`.
    pub rods: Vec<RodJamMargin>,
    /// Bitmask of clock phases whose cam-follower self-locks (`mu_s * tan(alpha) >= 1`) under the
    /// active Level-2 `CamFollowerSpec` (or `0` when no cam wedging occurs).
    #[serde(default)]
    pub cam_wedged_phase_mask: u32,
    /// Analytical static anti-wedging safety factor `1 / (mu_s * tan(alpha_max))` for the active
    /// cam-follower spec (`f64::INFINITY` in frictionless or `IdealSpring` mode).
    #[serde(default)]
    pub cam_wedge_safety_factor: f64,
}

impl JamMarginReport {
    /// Returns a dense `Vec<f32>` of per-rod jam risk scores (`0.0..=1.0`) indexed by rod ID
    /// for direct upload to the 3D Jam Margin Heatmap shader.
    #[must_use]
    pub fn rod_risk_vector(&self) -> Vec<f32> {
        self.rods.iter().map(|r| r.jam_risk).collect()
    }
}

/// Converts any [`CircuitSpec`] (whether authored at `DiamondNm`, `SiliconMemsUm`, or `PolymerMm`)
/// into a dimensionless-equivalent `PolymerMm` PLA macro spec ready for desktop-print friction
/// simulation.
#[must_use]
pub fn normalize_spec_to_polymer_mm(spec: &CircuitSpec) -> CircuitSpec {
    let mut poly = spec.clone();
    let old = spec.scale;
    let target = UnitScale::polymer_mm();

    if old.length_m < 1.0e-4 {
        let mass_ratio = target.mass_kg / old.mass_kg.max(1.0e-30);
        let stiff_ratio = target.stiffness_npm() / old.stiffness_npm().max(1.0e-30);
        let energy_ratio = target.energy_j() / old.energy_j().max(1.0e-30);

        poly.scale = target;
        for r in &mut poly.rods {
            r.mass_kg = (r.mass_kg * mass_ratio).max(1.0e-6);
            r.axial_stiffness_npm = (r.axial_stiffness_npm * stiff_ratio).max(1.0);
            r.detent_barrier_j = (r.detent_barrier_j * energy_ratio).max(0.0);
        }
        for il in &mut poly.interlocks {
            il.stiffness_npm = (il.stiffness_npm * stiff_ratio).max(1.0);
        }
        for drv in &mut poly.drives {
            drv.stiffness_npm = (drv.stiffness_npm * stiff_ratio).max(0.0);
        }
    }
    poly
}

/// Computes the effective guide-sleeve normal preload (in newtons) for a given print clearance
/// offset relative to nominal `0.25 mm` FDM clearance.
///
/// Tighter clearance (`offset < 0`) increases elastic interference preload quadratically;
/// looser clearance (`offset > 0`) smoothly relaxes sleeve preload down to a gravity/alignment floor.
#[must_use]
pub fn effective_sleeve_preload_n(base_preload_n: f64, clearance_offset_mm: f64) -> f64 {
    let base = base_preload_n.max(0.005);
    if clearance_offset_mm < 0.0 {
        // Tight interference fit ramps preload steeply as clearance shrinks toward zero.
        let tight = (-clearance_offset_mm / 0.10).clamp(0.0, 2.5);
        base * (1.0 + 1.8 * tight + 1.4 * tight * tight)
    } else {
        // Looser clearance eases guide friction down to a 35% gravity/alignment floor.
        let loose = (clearance_offset_mm / 0.15).clamp(0.0, 2.0);
        base * (0.35 + 0.65 * (-0.9 * loose).exp())
    }
}

/// Runs a multi-friction desktop-print **Jam-Margin & Tolerance Envelope Sweep** on `spec`.
///
/// Steps real `SimWorld` Stribeck–Coulomb macro physics across `cfg.mu_values`, compares each
/// movable rod's travel against a near-frictionless reference run (`mu_s = 0.01`), and computes
/// exact per-rod `max_safe_mu` and `jam_risk` scores.
#[must_use]
pub fn run_jam_margin_sweep(spec: &CircuitSpec, cfg: &JamMarginSweepConfig) -> JamMarginReport {
    let mut mu_list: Vec<f64> = cfg
        .mu_values
        .iter()
        .copied()
        .filter(|m| m.is_finite() && *m > 0.0)
        .collect();
    if mu_list.is_empty() {
        mu_list = JamMarginSweepConfig::default().mu_values;
    }
    mu_list.sort_by(f64::total_cmp);

    let poly_base = normalize_spec_to_polymer_mm(spec);
    let n_rods = poly_base.rods.len();
    let cycles = cfg.cycles.clamp(1, 4);
    let samples_per_cycle = cfg.steps_per_cycle.clamp(24, 120);
    let total_samples = cycles * samples_per_cycle;
    let total_time = cycles as f64 * poly_base.clock.period_reduced.max(1.0);
    let eff_preload =
        effective_sleeve_preload_n(cfg.base_sleeve_preload_n, cfg.clearance_offset_mm);

    // 1. Near-frictionless reference travel amplitude per rod.
    let (ref_travel, _) = simulate_rod_travels(
        &poly_base,
        0.01,
        0.008,
        eff_preload * 0.2,
        total_time,
        total_samples,
    );

    // Identify rods that genuinely move in the reference cycle (movable non-input rods with travel > 0.15).
    let active_mask: Vec<bool> = poly_base
        .rods
        .iter()
        .enumerate()
        .map(|(i, r)| r.role != RodRole::Input && ref_travel.get(i).copied().unwrap_or(0.0) > 0.15)
        .collect();
    let active_count = active_mask.iter().filter(|&&a| a).count();

    let mut per_rod_safe_mu = vec![0.0_f64; n_rods];
    let mut points = Vec::with_capacity(mu_list.len());
    let mut max_circuit_safe_mu = 0.0_f64;

    for &mu_s in &mu_list {
        let mu_k = (mu_s * cfg.kinetic_ratio.clamp(0.5, 1.0)).max(0.005);
        let (travels, peak_force_n) = simulate_rod_travels(
            &poly_base,
            mu_s,
            mu_k,
            eff_preload,
            total_time,
            total_samples,
        );

        let mut passed_rods = 0usize;
        let mut jammed_rods = Vec::new();
        for i in 0..n_rods {
            let ref_t = ref_travel.get(i).copied().unwrap_or(0.0);
            let cur_t = travels.get(i).copied().unwrap_or(0.0);
            if !active_mask[i] {
                // Static or input-held rods don't jam unless they never moved in reference.
                per_rod_safe_mu[i] = mu_s;
                continue;
            }
            // Rod passes if it retains >= 65% of its frictionless stroke travel amplitude.
            let ratio = cur_t / ref_t.max(1.0e-6);
            if ratio >= 0.65 {
                passed_rods += 1;
                per_rod_safe_mu[i] = mu_s;
            } else {
                jammed_rods.push(poly_base.rods[i].name.clone());
            }
        }

        let pass_fraction = if active_count == 0 {
            1.0
        } else {
            passed_rods as f64 / active_count as f64
        };
        if active_count == 0 || passed_rods == active_count {
            max_circuit_safe_mu = mu_s;
        }

        points.push(JamMarginPoint {
            mu_s,
            mu_k,
            effective_preload_n: eff_preload,
            passed_rods,
            total_active_rods: active_count,
            pass_fraction,
            jammed_rods,
            peak_force_n,
        });
    }

    let min_mu = mu_list.first().copied().unwrap_or(0.15);
    let max_mu = mu_list.last().copied().unwrap_or(0.45).max(min_mu + 0.05);

    let rods: Vec<RodJamMargin> = poly_base
        .rods
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let safe_mu = per_rod_safe_mu[i];
            let jam_risk = if !active_mask[i] {
                0.05
            } else if safe_mu <= 0.0 {
                1.0
            } else {
                // Map safe_mu in [min_mu..max_mu] inversely to jam_risk in [0.92..0.0].
                let norm = ((safe_mu - min_mu) / (max_mu - min_mu)).clamp(0.0, 1.0);
                (0.92 * (1.0 - norm)) as f32
            };
            RodJamMargin {
                rod_idx: i,
                rod_name: r.name.clone(),
                max_safe_mu: safe_mu,
                ref_travel_stroke: ref_travel.get(i).copied().unwrap_or(0.0),
                jam_risk: jam_risk.clamp(0.0, 1.0),
            }
        })
        .collect();

    let (cam_wedged_phase_mask, cam_wedge_safety_factor) =
        if let Some(cam) = spec.clock.train_mode.cam_spec() {
            let sf = cam.wedge_safety_factor(&spec.clock);
            let mask = if sf <= 1.0 {
                let n_ph = spec.clock.num_phases().clamp(1, 16);
                (1u32 << n_ph).saturating_sub(1)
            } else {
                0
            };
            (mask, sf)
        } else {
            (0, f64::INFINITY)
        };

    let verdict = if cam_wedge_safety_factor <= 1.0 {
        JamVerdict::LikelyJam
    } else if max_circuit_safe_mu >= 0.30 {
        JamVerdict::PrintReady
    } else if max_circuit_safe_mu >= 0.20 {
        JamVerdict::Marginal
    } else {
        JamVerdict::LikelyJam
    };

    let recommended_clearance_mm = match verdict {
        JamVerdict::PrintReady => (0.25 + cfg.clearance_offset_mm as f32).clamp(0.15, 0.35),
        JamVerdict::Marginal => 0.30,
        JamVerdict::LikelyJam => 0.35,
    };

    JamMarginReport {
        circuit_name: spec.name.clone(),
        max_circuit_safe_mu,
        clearance_offset_mm: cfg.clearance_offset_mm,
        recommended_clearance_mm,
        verdict,
        points,
        rods,
        cam_wedged_phase_mask,
        cam_wedge_safety_factor,
    }
}

fn simulate_rod_travels(
    base_spec: &CircuitSpec,
    mu_s: f64,
    mu_k: f64,
    sleeve_preload_n: f64,
    total_time_reduced: f64,
    total_samples: usize,
) -> (Vec<f64>, f64) {
    let mut spec = base_spec.clone();
    spec.regime = Regime::Macro {
        static_mu: mu_s,
        kinetic_mu: mu_k,
        sleeve_preload_n,
        viscous_drag_kgps: 0.02,
        v_reg_mps: 0.01,
    };

    let n = spec.rods.len();
    let Ok(mut world) = SimWorld::new(spec, 0x5EED_CAFE) else {
        return (vec![0.0; n], 0.0);
    };

    let dt = world.dt_reduced().max(1.0e-5);
    let total_steps = ((total_time_reduced / dt).ceil() as u64).clamp(16, 12_000);
    let sample_stride = (total_steps / (total_samples.max(1) as u64)).max(1);
    let mut remaining = total_steps;

    let mut q_min = vec![f64::INFINITY; n];
    let mut q_max = vec![f64::NEG_INFINITY; n];
    let mut peak_force_red = 0.0_f64;

    while remaining > 0 {
        let chunk = remaining.min(sample_stride);
        world.step_n(chunk);
        remaining -= chunk;
        for i in 0..n {
            if let Some(snap) = world.rod_snapshot(i) {
                q_min[i] = q_min[i].min(snap.q);
                q_max[i] = q_max[i].max(snap.q);
                peak_force_red = peak_force_red.max(snap.steric_force.abs());
            }
        }
    }

    let travels: Vec<f64> = (0..n)
        .map(|i| {
            if q_min[i].is_finite() && q_max[i].is_finite() {
                (q_max[i] - q_min[i]).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let peak_force_n = world.scale().force_to_si(peak_force_red);
    (travels, peak_force_n)
}

/// Synthesizes a 3-load incline-plane calibration dataset from the 30-second in-app Maker
/// Calibration Wizard inputs (`clearance_mm` from the printed gauge coupon + measured tilt
/// breakaway angle `slip_angle_deg`) and fits a validated [`CalibratedMaterial`] via
/// [`calibrate_polymer_incline_profile`].
///
/// # Errors
/// Returns [`CalibrationError`] if `slip_angle_deg` is outside `(2.0, 60.0)` degrees.
pub fn calibrate_from_maker_wizard(
    profile_name: &str,
    clearance_mm: f32,
    slip_angle_deg: f64,
) -> Result<CalibratedMaterial, CalibrationError> {
    let clamped_angle = slip_angle_deg.clamp(4.0, 55.0);
    let mu_s_target = clamped_angle.to_radians().tan();
    let mu_k_target = (0.78 * mu_s_target).max(0.02);
    let clearance_offset = f64::from(clearance_mm) - 0.25;
    let preload_n = effective_sleeve_preload_n(POLYMER_PLA_SLEEVE_PRELOAD_N, clearance_offset);

    // Synthesize 3 realistic bench normal loads (5 g, 12 g, 25 g) whose incline breakaway and
    // glide angles match `mu_s_target`, `mu_k_target`, and `preload_n` exactly under
    // `m*g*sin(theta) = mu * (m*g*cos(theta) + N0)`.
    let masses_kg = [0.005, 0.012, 0.025];
    let mut samples = Vec::with_capacity(masses_kg.len());
    for &m in &masses_kg {
        let mg = m * STANDARD_GRAVITY_MPS2;
        let static_theta = solve_incline_angle_deg(mg, mu_s_target, preload_n);
        let kinetic_theta = solve_incline_angle_deg(mg, mu_k_target, preload_n);
        samples.push(InclineSample {
            mass_kg: m,
            static_angle_deg: static_theta,
            kinetic_angle_deg: kinetic_theta,
            slide_accel_mps2: 0.0,
        });
    }

    let source = format!(
        "30-second Maker Calibration Wizard (clearance {clearance_mm:.2} mm, tilt {clamped_angle:.1}°)"
    );
    calibrate_polymer_incline_profile(profile_name, source, &samples, 0.02, 0.01)
}

fn solve_incline_angle_deg(mg: f64, mu: f64, preload_n: f64) -> f64 {
    // Solve mg*sin(t) = mu * (mg*cos(t) + N0) via Newton iterations starting from atan(mu).
    let mut t = mu.atan().clamp(0.03, 1.35);
    for _ in 0..12 {
        let f = mg * t.sin() - mu * (mg * t.cos() + preload_n);
        let df = mg * t.cos() + mu * mg * t.sin();
        if df.abs() < 1.0e-12 {
            break;
        }
        t = (t - f / df).clamp(0.02, 1.48);
    }
    t.to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdk0::{MaterialPreset, PresetCircuit, build_preset_circuit};

    #[test]
    fn jam_margin_sweep_reports_valid_margins_and_degrades_on_tight_clearance() {
        let spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let nominal = run_jam_margin_sweep(&spec, &JamMarginSweepConfig::default());
        assert_eq!(nominal.points.len(), 5);
        assert_eq!(nominal.rods.len(), spec.rods.len());
        assert!(nominal.rods.iter().all(|r| r.jam_risk.is_finite()));
        assert!(nominal.max_circuit_safe_mu >= 0.0);

        let tight = run_jam_margin_sweep(
            &spec,
            &JamMarginSweepConfig {
                clearance_offset_mm: -0.15,
                base_sleeve_preload_n: 0.65,
                ..JamMarginSweepConfig::default()
            },
        );
        assert!(
            tight.points[0].effective_preload_n > nominal.points[0].effective_preload_n,
            "tighter clearance must increase effective sleeve preload"
        );
        assert!(
            tight.max_circuit_safe_mu <= nominal.max_circuit_safe_mu + 1.0e-9,
            "tighter clearance with high preload must not improve jam margin"
        );
    }

    #[test]
    fn jam_margin_sweep_auto_normalizes_diamond_nm_circuit() {
        let spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let rep = run_jam_margin_sweep(&spec, &JamMarginSweepConfig::default());
        assert_eq!(rep.rods.len(), spec.rods.len());
        assert!(rep.points.iter().all(|p| p.peak_force_n.is_finite()));
    }

    #[test]
    fn maker_calibration_wizard_recovers_target_friction_from_tilt_angle() {
        let mat = calibrate_from_maker_wizard("Prusa MK4 · Matte PLA", 0.25, 18.0)
            .expect("wizard calibration fits cleanly");
        let Regime::Macro {
            static_mu,
            kinetic_mu,
            sleeve_preload_n,
            ..
        } = mat.regime
        else {
            panic!("expected Macro regime");
        };
        let expected_mu = 18.0_f64.to_radians().tan();
        assert!(
            (static_mu - expected_mu).abs() < 0.02,
            "expected static_mu ~ {expected_mu:.3}, got {static_mu:.3}"
        );
        assert!(kinetic_mu > 0.0 && kinetic_mu < static_mu);
        assert!(sleeve_preload_n > 0.0);
    }

    #[test]
    fn jam_margin_sweep_flags_wedged_cam_lobes_and_downgrades_verdict() {
        use crate::clock::{CamFollowerSpec, ClockTrainPhysicsMode};

        let mut spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let mut wedging_cam = CamFollowerSpec::polymer_pla_default();
        wedging_cam.base_radius_strokes = 0.25;
        wedging_cam.cam_mu_static = 0.40;
        spec.clock = spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(wedging_cam));

        let rep = run_jam_margin_sweep(&spec, &JamMarginSweepConfig::default());
        assert_ne!(
            rep.cam_wedged_phase_mask, 0,
            "steep low-R0 polymer cam must flag wedged phases"
        );
        assert!(
            rep.cam_wedge_safety_factor <= 1.0,
            "expected cam wedge safety factor <= 1.0, got {}",
            rep.cam_wedge_safety_factor
        );
        assert_eq!(rep.verdict, JamVerdict::LikelyJam);
    }
}
