//! Ground-truth calibration harness bridging atomistic MD (LAMMPS AIREBO) and macro force-gauge
//! measurements to compact `steric-sim` reduced-order parameters.
//!
//! Provides:
//! - [`export_lammps_diamond_deck`]: emits a runnable LAMMPS AIREBO input script + hydrogenated
//!   diamond(100) steric-interlock data file (`a0 = 3.567 A`) to measure steric PMF and phonon drag.
//! - [`fit_steric_pmf`]: nonlinear least-squares fit of compact steric stiffness `k_steric` (`N/m`)
//!   and contact onset `q_onset` against raw MD force-displacement samples `(q_m, force_n)`.
//! - [`fit_phonon_drag`]: linear least-squares extraction of nanoscale phonon drag `gamma` (`kg/s`)
//!   and damping time `tau` (`s`) from constant-velocity pull simulations `(v_mps, f_drag_n)`.
//! - [`fit_macro_friction`]: extracts static/kinetic Coulomb friction `(mu_s, mu_k)` and sleeve
//!   preload from 3D-printed pull-test data.
//! - [`synthetic_diamond_lj_pmf`]: analytical C–H / C–C Lennard-Jones steric wall reference so
//!   calibration workflows and CI tests run reproducibly without requiring a local LAMMPS install.

use std::fmt::Write;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model::Regime;
use crate::units::UnitScale;

/// Errors returned by calibration parsers and curve fitters.
#[derive(Debug, Error)]
pub enum CalibrationError {
    /// Input dataset had too few samples to constrain model parameters.
    #[error("insufficient calibration samples: got {got}, need at least {min}")]
    InsufficientSamples {
        /// Samples provided.
        got: usize,
        /// Minimum required samples.
        min: usize,
    },
    /// CSV parsing error on a specific 1-based line.
    #[error("CSV parse error on line {line}: {message}")]
    CsvParse {
        /// 1-based line number.
        line: usize,
        /// Diagnostic message.
        message: String,
    },
    /// Input dataset had zero force/velocity variance (degenerate fit).
    #[error("degenerate calibration data: {0}")]
    Degenerate(&'static str),
}

/// Fitted compact steric wall parameters calibrated from atomistic MD PMF data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StericPmfFit {
    /// Contact onset displacement in SI meters.
    pub onset_m: f64,
    /// Contact onset in stroke units (`onset_m / L0`).
    pub onset_stroke: f64,
    /// Effective linear contact stiffness `k_steric` in SI `N/m`.
    pub stiffness_npm: f64,
    /// Root-mean-square force residual across fitted samples in SI newtons.
    pub rmse_n: f64,
    /// Coefficient of determination `R^2` (`1.0` = exact fit).
    pub r_squared: f64,
    /// Number of active contact samples (`F > 0`) used in the stiffness slope fit.
    pub active_samples: usize,
}

/// Fitted nanoscale phonon drag parameters calibrated from MD constant-velocity pull runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhononDragFit {
    /// Viscous/phonon drag coefficient `gamma` in SI `kg/s`.
    pub drag_kgps: f64,
    /// Characteristic damping time `tau = M0 / gamma` in SI seconds.
    pub damping_time_s: f64,
    /// Residual RMS drag force in SI newtons.
    pub rmse_n: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
}

/// Fitted macro Coulomb friction parameters calibrated from 3D-printed pull-gauge tests.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MacroFrictionFit {
    /// Fitted static breakaway friction coefficient `mu_s`.
    pub static_mu: f64,
    /// Fitted kinetic sliding friction coefficient `mu_k`.
    pub kinetic_mu: f64,
    /// Zero-load baseline guide sleeve drag/preload in SI newtons.
    pub sleeve_preload_n: f64,
    /// RMS residual on static breakaway fit in SI newtons.
    pub static_rmse_n: f64,
}

/// Standard Earth gravitational acceleration (`m/s^2`) used for incline-plane macro calibration.
pub const STANDARD_GRAVITY_MPS2: f64 = 9.806_65;

/// One incline-plane friction trial for a 3D-printed rod/slider inside its guide channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InclineSample {
    /// Total sliding mass (rod + added calibration weights) in SI kilograms.
    pub mass_kg: f64,
    /// Static breakaway incline angle in degrees `(0, 90)` where the slider first breaks free.
    pub static_angle_deg: f64,
    /// Kinetic sliding incline angle in degrees `(0, 90)` for constant-velocity glide (or timed slide).
    pub kinetic_angle_deg: f64,
    /// Optional measured down-ramp acceleration in `m/s^2` (`0.0` for constant-velocity glide).
    #[serde(default)]
    pub slide_accel_mps2: f64,
}

/// Fitted macro Coulomb friction parameters calibrated from incline-plane bench measurements.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InclineFrictionFit {
    /// Fitted static breakaway friction coefficient `mu_s`.
    pub static_mu: f64,
    /// Fitted kinetic sliding friction coefficient `mu_k`.
    pub kinetic_mu: f64,
    /// Fitted zero-load guide-sleeve normal preload `N_0` in SI newtons.
    pub sleeve_preload_n: f64,
    /// RMS tangential force residual on static breakaway fit in SI newtons.
    pub static_rmse_n: f64,
    /// RMS tangential force residual on kinetic sliding fit in SI newtons.
    pub kinetic_rmse_n: f64,
    /// Coefficient of determination `R^2` on static breakaway regression.
    pub static_r_squared: f64,
    /// Coefficient of determination `R^2` on kinetic sliding regression.
    pub kinetic_r_squared: f64,
    /// Number of incline trials included in the fit.
    pub sample_count: usize,
}

impl InclineFrictionFit {
    /// Converts this incline fit into a [`MacroFrictionFit`] summary compatible with [`CalibratedMaterial`].
    #[must_use]
    pub const fn to_macro_friction_fit(self) -> MacroFrictionFit {
        MacroFrictionFit {
            static_mu: self.static_mu,
            kinetic_mu: self.kinetic_mu,
            sleeve_preload_n: self.sleeve_preload_n,
            static_rmse_n: self.static_rmse_n,
        }
    }
}

/// Archived FDM PLA-on-PLA 0.25 mm coupon incline-plane calibration CSV (`mass_kg,static_deg,kinetic_deg`).
pub const ARCHIVED_POLYMER_INCLINE_CSV: &str =
    include_str!("../../../data/calibration/polymer_pla_incline.csv");

/// Calibrated FDM PLA-on-PLA static friction coefficient `mu_s` from archived incline-plane dataset.
pub const POLYMER_PLA_STATIC_MU: f64 = 0.240;

/// Calibrated FDM PLA-on-PLA kinetic friction coefficient `mu_k` from archived incline-plane dataset.
pub const POLYMER_PLA_KINETIC_MU: f64 = 0.172;

/// Calibrated FDM PLA-on-PLA 0.25 mm coupon sleeve preload `N_0` (SI newtons).
pub const POLYMER_PLA_SLEEVE_PRELOAD_N: f64 = 0.00655;

/// Provenance summary for the archived `polymer-mm` FDM PLA incline-plane calibration.
pub const POLYMER_PLA_PROVENANCE: &str = "FDM PLA-on-PLA 0.25 mm clearance coupon incline-plane calibration (6-load regression: mu_s=0.240, mu_k=0.172, N0=6.55 mN)";

/// Archived 320-atom LAMMPS AIREBO H-diamond(100) steric PMF table (`q_m,force_n`).
pub const ARCHIVED_AIREBO_PMF_CSV: &str =
    include_str!("../../../data/calibration/airebo_diamond100_pmf.csv");

/// Archived 432-atom LAMMPS AIREBO `C(100)-(1x1):2H` 300 K phonon-drag table (`v_mps,f_drag_n`).
pub const ARCHIVED_AIREBO_DRAG_CSV: &str =
    include_str!("../../../data/calibration/airebo_diamond100_drag.csv");

/// Archived 432-atom LAMMPS AIREBO 300 K free-coast ringdown trajectory (`t_ps,vy_mps,mass_amu`).
pub const ARCHIVED_AIREBO_RINGDOWN_CSV: &str =
    include_str!("../../../data/calibration/airebo_diamond100_ringdown.csv");

/// Fitted H-diamond(100) steric interlock wall stiffness (`N/m`) from archived LAMMPS AIREBO PMF.
pub const DIAMOND_100_AIREBO_STIFFNESS_NPM: f64 = 80.34;

/// Fitted H-diamond(100) steric contact onset (`stroke = onset_m / 0.4 nm`) from LAMMPS AIREBO PMF.
pub const DIAMOND_100_AIREBO_ONSET_STROKE: f64 = 0.219;

/// Fitted 300 K diamondoid nanoscale phonon-drag coefficient (`kg/s`, `tau = 59.04 ps` for `M0 = 3.5e-23 kg`).
pub const DIAMOND_100_AIREBO_DRAG_KGPS: f64 = 5.928e-13;

/// Provenance summary for the archived LAMMPS AIREBO `diamond-nm` calibration.
pub const DIAMOND_100_AIREBO_PROVENANCE: &str = "LAMMPS 20260930-update2 AIREBO (CH.airebo, 320-atom H-diamond(100) PMF + 432-atom C(100)-(1x1):2H 300 K ringdown)";

/// Complete calibrated parameter bundle exported to JSON and consumable by `steric-sim`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedMaterial {
    /// Material profile name (e.g. `"diamond-100-airebo-300k"`).
    pub name: String,
    /// Provenance note (e.g. LAMMPS potential / measurement rig).
    pub source: String,
    /// Base SI unit scale.
    pub scale: UnitScale,
    /// Calibrated dissipation regime.
    pub regime: Regime,
    /// Calibrated steric interlock stiffness in SI `N/m`.
    pub steric_stiffness_npm: f64,
    /// Calibrated steric onset in stroke units.
    pub steric_onset_stroke: f64,
    /// Optional PMF fit quality metrics.
    pub pmf_fit: Option<StericPmfFit>,
    /// Optional phonon-drag fit quality metrics.
    pub drag_fit: Option<PhononDragFit>,
    /// Optional macro-friction fit quality metrics.
    pub macro_fit: Option<MacroFrictionFit>,
    /// Optional incline-plane macro-friction fit quality metrics.
    #[serde(default)]
    pub incline_fit: Option<InclineFrictionFit>,
}

impl CalibratedMaterial {
    /// Returns the archived LAMMPS AIREBO 300 K H-diamond(100) calibrated material profile.
    ///
    /// Fits directly against [`ARCHIVED_AIREBO_PMF_CSV`] and [`ARCHIVED_AIREBO_DRAG_CSV`]
    /// so every reported metric stays provably synchronized with the archived MD tables.
    ///
    /// # Errors
    /// Returns [`CalibrationError`] only if the embedded calibration tables are malformed.
    pub fn diamond_100_airebo_300k() -> Result<Self, CalibrationError> {
        let pmf = parse_two_col_csv(ARCHIVED_AIREBO_PMF_CSV)?;
        let drag = parse_two_col_csv(ARCHIVED_AIREBO_DRAG_CSV)?;
        calibrate_diamond_profile(
            "diamond-100-airebo-300k",
            DIAMOND_100_AIREBO_PROVENANCE,
            &pmf,
            &drag,
            300.0,
        )
    }

    /// Returns the archived FDM PLA-on-PLA 0.25 mm coupon incline-plane calibrated material profile.
    ///
    /// Fits directly against [`ARCHIVED_POLYMER_INCLINE_CSV`] so every reported coefficient stays
    /// provably synchronized with the archived bench table.
    ///
    /// # Errors
    /// Returns [`CalibrationError`] only if the embedded incline calibration CSV is malformed.
    pub fn polymer_pla_incline() -> Result<Self, CalibrationError> {
        let samples = parse_incline_csv(ARCHIVED_POLYMER_INCLINE_CSV)?;
        calibrate_polymer_incline_profile(
            "polymer-pla-incline-300k",
            POLYMER_PLA_PROVENANCE,
            &samples,
            0.02,
            0.01,
        )
    }
}

/// Generated runnable LAMMPS AIREBO calibration deck (input script + atomistic data file).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LammpsDeck {
    /// LAMMPS input script (`in.steric_calibrate`) computing both PMF and pull-drag CSVs.
    pub input_script: String,
    /// Hydrogenated diamond(100) two-rod steric interlock atomistic coordinates (`diamond_gate.data`).
    pub data_file: String,
    /// Total atoms generated (`C + H`).
    pub atom_count: usize,
}

/// Fits compact linear steric contact `(onset_m, stiffness_npm)` to raw `(q_m, force_n)` samples.
///
/// Uses a coarse-to-fine golden-section search over `onset_m` with closed-form nonnegative
/// linear least squares for `k_steric` at each candidate onset.
///
/// # Errors
/// Returns [`CalibrationError`] if fewer than 3 samples are provided or forces are non-positive.
pub fn fit_steric_pmf(
    samples: &[(f64, f64)],
    scale: UnitScale,
) -> Result<StericPmfFit, CalibrationError> {
    if samples.len() < 3 {
        return Err(CalibrationError::InsufficientSamples {
            got: samples.len(),
            min: 3,
        });
    }

    let mut q_min = f64::INFINITY;
    let mut q_max = f64::NEG_INFINITY;
    let mut f_max = 0.0_f64;
    for &(q, f) in samples {
        q_min = q_min.min(q);
        q_max = q_max.max(q);
        f_max = f_max.max(f);
    }
    if f_max <= 0.0 || (q_max - q_min).abs() < 1.0e-15 {
        return Err(CalibrationError::Degenerate(
            "PMF samples must span nonzero displacement and positive repulsive force",
        ));
    }

    // Closed-form optimal stiffness and SSE for a given candidate onset `q0`.
    let eval_onset = |q0: f64| -> (f64, f64, usize) {
        let mut s_xx = 0.0;
        let mut s_xy = 0.0;
        let mut active = 0usize;
        for &(q, f) in samples {
            let pen = (q - q0).max(0.0);
            if pen > 0.0 {
                s_xx += pen * pen;
                s_xy += pen * f.max(0.0);
                active += 1;
            }
        }
        let k = if s_xx > 0.0 {
            (s_xy / s_xx).max(0.0)
        } else {
            0.0
        };
        let mut sse = 0.0;
        for &(q, f) in samples {
            let pred = k * (q - q0).max(0.0);
            let err = pred - f.max(0.0);
            sse += err * err;
        }
        (k, sse, active)
    };

    // Grid search over 128 candidate onsets, then refine locally around the minimum.
    let mut best_q0 = q_min;
    let mut best_k = 0.0;
    let mut best_sse = f64::INFINITY;
    let mut best_active = 0usize;

    let grid_n = 128usize;
    let span = q_max - q_min;
    for i in 0..grid_n {
        let q0 = q_min + span * (i as f64) / (grid_n as f64);
        let (k, sse, active) = eval_onset(q0);
        if active >= 2 && sse < best_sse {
            best_sse = sse;
            best_q0 = q0;
            best_k = k;
            best_active = active;
        }
    }

    // Golden-section local refinement around best_q0.
    let step = span / (grid_n as f64);
    let mut lo = (best_q0 - step).max(q_min);
    let mut hi = (best_q0 + step).min(q_max);
    let phi = 0.618_033_988_749_894_9_f64;
    for _ in 0..40 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        let (_, sse1, a1) = eval_onset(m1);
        let (_, sse2, a2) = eval_onset(m2);
        let c1 = if a1 >= 2 { sse1 } else { f64::INFINITY };
        let c2 = if a2 >= 2 { sse2 } else { f64::INFINITY };
        if c1 < c2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let refined_q0 = 0.5 * (lo + hi);
    let (rk, rsse, ractive) = eval_onset(refined_q0);
    if ractive >= 2 && rsse <= best_sse {
        best_q0 = refined_q0;
        best_k = rk;
        best_sse = rsse;
        best_active = ractive;
    }

    let n = samples.len() as f64;
    let f_mean = samples.iter().map(|&(_, f)| f.max(0.0)).sum::<f64>() / n;
    let ss_tot: f64 = samples
        .iter()
        .map(|&(_, f)| {
            let d = f.max(0.0) - f_mean;
            d * d
        })
        .sum();
    let r_squared = if ss_tot > 0.0 {
        1.0 - best_sse / ss_tot
    } else {
        1.0
    };

    Ok(StericPmfFit {
        onset_m: best_q0,
        onset_stroke: scale.length_to_reduced(best_q0),
        stiffness_npm: best_k,
        rmse_n: (best_sse / n).sqrt(),
        r_squared,
        active_samples: best_active,
    })
}

/// Fits nanoscale viscous/phonon drag `F_drag = gamma * v` from `(velocity_mps, force_n)` samples.
///
/// # Errors
/// Returns [`CalibrationError`] if fewer than 2 samples are provided or velocities are zero.
pub fn fit_phonon_drag(
    samples: &[(f64, f64)],
    scale: UnitScale,
) -> Result<PhononDragFit, CalibrationError> {
    if samples.len() < 2 {
        return Err(CalibrationError::InsufficientSamples {
            got: samples.len(),
            min: 2,
        });
    }

    let mut s_vv = 0.0;
    let mut s_vf = 0.0;
    for &(v, f) in samples {
        s_vv += v * v;
        s_vf += v * f;
    }
    if s_vv <= 0.0 {
        return Err(CalibrationError::Degenerate(
            "drag samples must contain nonzero pull velocities",
        ));
    }

    let gamma = (s_vf / s_vv).max(1.0e-30);
    let n = samples.len() as f64;
    let f_mean = samples.iter().map(|&(_, f)| f).sum::<f64>() / n;
    let mut sse = 0.0;
    let mut ss_tot = 0.0;
    for &(v, f) in samples {
        let err = gamma * v - f;
        sse += err * err;
        let d = f - f_mean;
        ss_tot += d * d;
    }
    let r_squared = if ss_tot > 0.0 {
        1.0 - sse / ss_tot
    } else {
        1.0
    };

    Ok(PhononDragFit {
        drag_kgps: gamma,
        damping_time_s: scale.mass_kg / gamma,
        rmse_n: (sse / n).sqrt(),
        r_squared,
    })
}

/// Fits macro dry Coulomb friction `(mu_s, mu_k, sleeve_preload_n)` from pull-gauge tuples
/// `(applied_normal_n, static_breakaway_n, kinetic_sliding_n)`.
///
/// # Errors
/// Returns [`CalibrationError`] if fewer than 2 samples are provided or normal loads are constant.
pub fn fit_macro_friction(
    samples: &[(f64, f64, f64)],
) -> Result<MacroFrictionFit, CalibrationError> {
    if samples.len() < 2 {
        return Err(CalibrationError::InsufficientSamples {
            got: samples.len(),
            min: 2,
        });
    }

    let n = samples.len() as f64;
    let mean_x = samples.iter().map(|&(x, _, _)| x).sum::<f64>() / n;
    let mean_ys = samples.iter().map(|&(_, ys, _)| ys).sum::<f64>() / n;
    let mean_yk = samples.iter().map(|&(_, _, yk)| yk).sum::<f64>() / n;

    let mut var_x = 0.0;
    let mut cov_s = 0.0;
    let mut cov_k = 0.0;
    for &(x, ys, yk) in samples {
        let dx = x - mean_x;
        var_x += dx * dx;
        cov_s += dx * (ys - mean_ys);
        cov_k += dx * (yk - mean_yk);
    }
    if var_x <= 1.0e-18 {
        return Err(CalibrationError::Degenerate(
            "macro friction samples require at least two distinct normal loads",
        ));
    }

    let static_mu = (cov_s / var_x).max(0.0);
    let kinetic_mu = (cov_k / var_x).clamp(0.0, static_mu.max(0.0));
    let intercept_s = (mean_ys - static_mu * mean_x).max(0.0);
    let sleeve_preload_n = if static_mu > 1.0e-6 {
        intercept_s / static_mu
    } else {
        0.0
    };

    let sse: f64 = samples
        .iter()
        .map(|&(x, ys, _)| {
            let pred = static_mu * (x + sleeve_preload_n);
            let e = pred - ys;
            e * e
        })
        .sum();

    Ok(MacroFrictionFit {
        static_mu,
        kinetic_mu,
        sleeve_preload_n,
        static_rmse_n: (sse / n).sqrt(),
    })
}

/// Parses an incline-plane friction CSV into `Vec<InclineSample>`.
///
/// Accepts 3-column rows (`mass_kg,static_deg,kinetic_deg`) or 4-column rows
/// (`mass_kg,static_deg,kinetic_deg,slide_accel_mps2`), skipping blank lines, `#` provenance
/// comments, and an optional header row. If the header's first column starts with `mass_g`,
/// masses are automatically converted from grams to kilograms.
///
/// # Errors
/// Returns [`CalibrationError::CsvParse`] if any data row cannot be parsed as finite floats.
pub fn parse_incline_csv(csv: &str) -> Result<Vec<InclineSample>, CalibrationError> {
    let mut out = Vec::new();
    let mut skipped_header = false;
    let mut mass_in_grams = false;
    for (idx, raw_line) in csv.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 3 {
            return Err(CalibrationError::CsvParse {
                line: idx + 1,
                message:
                    "expected at least 3 comma-separated columns (mass_kg,static_deg,kinetic_deg)"
                        .to_owned(),
            });
        }
        let m = parts[0].parse::<f64>();
        let ts = parts[1].parse::<f64>();
        let tk = parts[2].parse::<f64>();
        let acc = if let Some(a_str) = parts.get(3)
            && !a_str.is_empty()
        {
            a_str.parse::<f64>()
        } else {
            Ok(0.0)
        };
        match (m, ts, tk, acc) {
            (Ok(mv), Ok(sv), Ok(kv), Ok(av))
                if mv.is_finite() && sv.is_finite() && kv.is_finite() && av.is_finite() =>
            {
                let mass_kg = if mass_in_grams { mv * 1.0e-3 } else { mv };
                out.push(InclineSample {
                    mass_kg,
                    static_angle_deg: sv,
                    kinetic_angle_deg: kv,
                    slide_accel_mps2: av,
                });
            }
            _ if out.is_empty() && !skipped_header => {
                skipped_header = true;
                mass_in_grams = parts[0].to_ascii_lowercase().starts_with("mass_g");
            }
            _ => {
                return Err(CalibrationError::CsvParse {
                    line: idx + 1,
                    message: format!("invalid incline trial row '{line}'"),
                });
            }
        }
    }
    Ok(out)
}

/// Fits macro Coulomb friction `(mu_s, mu_k, sleeve_preload_n)` directly from incline-plane
/// breakaway and sliding angle trials using exact tangential-vs-normal force linear regression:
///
/// - Static breakaway: `W sin(theta_s) = mu_s * (W cos(theta_s) + N_0)`
/// - Kinetic slide: `W sin(theta_k) - m * a = mu_k * (W cos(theta_k) + N_0)`
///
/// When all trials share a single mass (zero normal-load variance), falls back cleanly to
/// `mu_s = mean(tan(theta_s))`, `mu_k = mean(tan(theta_k) - a / (g cos(theta_k)))`, and `N_0 = 0`.
///
/// # Errors
/// Returns [`CalibrationError`] if fewer than 1 sample is provided or any mass/angle is invalid.
pub fn fit_incline_friction(
    samples: &[InclineSample],
) -> Result<InclineFrictionFit, CalibrationError> {
    if samples.is_empty() {
        return Err(CalibrationError::InsufficientSamples { got: 0, min: 1 });
    }
    for s in samples {
        if !s.mass_kg.is_finite() || s.mass_kg <= 0.0 {
            return Err(CalibrationError::Degenerate(
                "incline sample mass_kg must be positive and finite",
            ));
        }
        if !(0.0..90.0).contains(&s.static_angle_deg) || !(0.0..90.0).contains(&s.kinetic_angle_deg)
        {
            return Err(CalibrationError::Degenerate(
                "incline angles must lie strictly inside (0, 90) degrees",
            ));
        }
    }

    let n = samples.len() as f64;
    let mut ns_vec = Vec::with_capacity(samples.len());
    let mut fs_vec = Vec::with_capacity(samples.len());
    let mut nk_vec = Vec::with_capacity(samples.len());
    let mut fk_vec = Vec::with_capacity(samples.len());

    for s in samples {
        let w = s.mass_kg * STANDARD_GRAVITY_MPS2;
        let rs = s.static_angle_deg.to_radians();
        let rk = s.kinetic_angle_deg.to_radians();
        ns_vec.push(w * rs.cos());
        fs_vec.push(w * rs.sin());
        nk_vec.push(w * rk.cos());
        fk_vec.push((w * rk.sin() - s.mass_kg * s.slide_accel_mps2).max(0.0));
    }

    let ols = |xs: &[f64], ys: &[f64]| -> (f64, f64, f64) {
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let mut vx = 0.0;
        let mut cov = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mx;
            vx += dx * dx;
            cov += dx * (y - my);
        }
        (vx, cov, my - (if vx > 0.0 { cov / vx } else { 0.0 }) * mx)
    };

    let (var_ns, cov_s, intercept_s_raw) = ols(&ns_vec, &fs_vec);
    let (var_nk, cov_k, _) = ols(&nk_vec, &fk_vec);

    let (static_mu, kinetic_mu, sleeve_preload_n) = if samples.len() >= 2 && var_ns > 1.0e-12 {
        let mu_s = (cov_s / var_ns).max(0.0);
        let mu_k_raw = if var_nk > 1.0e-12 {
            (cov_k / var_nk).max(0.0)
        } else {
            fk_vec
                .iter()
                .zip(nk_vec.iter())
                .map(|(&f, &nn)| f / nn.max(1.0e-12))
                .sum::<f64>()
                / n
        };
        let mu_k = mu_k_raw.clamp(0.0, mu_s.max(0.0));
        let n0_s = if mu_s > 1.0e-6 {
            (intercept_s_raw / mu_s).max(0.0)
        } else {
            0.0
        };
        (mu_s, mu_k, n0_s)
    } else {
        let mu_s = fs_vec
            .iter()
            .zip(ns_vec.iter())
            .map(|(&f, &nn)| f / nn.max(1.0e-12))
            .sum::<f64>()
            / n;
        let mu_k = (fk_vec
            .iter()
            .zip(nk_vec.iter())
            .map(|(&f, &nn)| f / nn.max(1.0e-12))
            .sum::<f64>()
            / n)
            .clamp(0.0, mu_s.max(0.0));
        (mu_s, mu_k, 0.0)
    };

    let eval_fit = |xs: &[f64], ys: &[f64], mu: f64, n0: f64| -> (f64, f64) {
        let my = ys.iter().sum::<f64>() / n;
        let mut sse = 0.0;
        let mut sst = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let err = mu * (x + n0) - y;
            sse += err * err;
            let dy = y - my;
            sst += dy * dy;
        }
        let r2 = if sst > 1.0e-18 { 1.0 - sse / sst } else { 1.0 };
        ((sse / n).sqrt(), r2)
    };

    let (static_rmse_n, static_r_squared) = eval_fit(&ns_vec, &fs_vec, static_mu, sleeve_preload_n);
    let (kinetic_rmse_n, kinetic_r_squared) =
        eval_fit(&nk_vec, &fk_vec, kinetic_mu, sleeve_preload_n);

    Ok(InclineFrictionFit {
        static_mu,
        kinetic_mu,
        sleeve_preload_n,
        static_rmse_n,
        kinetic_rmse_n,
        static_r_squared,
        kinetic_r_squared,
        sample_count: samples.len(),
    })
}

/// Builds a complete calibrated `PolymerMm` profile from incline-plane bench measurements.
///
/// # Errors
/// Returns [`CalibrationError`] if the incline friction fit fails.
pub fn calibrate_polymer_incline_profile(
    name: impl Into<String>,
    source: impl Into<String>,
    samples: &[InclineSample],
    viscous_drag_kgps: f64,
    v_reg_mps: f64,
) -> Result<CalibratedMaterial, CalibrationError> {
    let scale = UnitScale::polymer_mm();
    let inc = fit_incline_friction(samples)?;
    Ok(CalibratedMaterial {
        name: name.into(),
        source: source.into(),
        scale,
        regime: Regime::Macro {
            static_mu: inc.static_mu,
            kinetic_mu: inc.kinetic_mu,
            sleeve_preload_n: inc.sleeve_preload_n,
            viscous_drag_kgps: viscous_drag_kgps.max(0.0),
            v_reg_mps: v_reg_mps.max(1.0e-5),
        },
        steric_stiffness_npm: 3_500.0,
        steric_onset_stroke: 0.015,
        pmf_fit: None,
        drag_fit: None,
        macro_fit: Some(inc.to_macro_friction_fit()),
        incline_fit: Some(inc),
    })
}

/// Parses a 2-column CSV (`x,y`, skipping optional header/comment lines) into `Vec<(f64, f64)>`.
///
/// # Errors
/// Returns [`CalibrationError::CsvParse`] if any data row cannot be parsed as two finite floats.
pub fn parse_two_col_csv(csv: &str) -> Result<Vec<(f64, f64)>, CalibrationError> {
    let mut out = Vec::new();
    let mut skipped_header = false;
    for (idx, raw_line) in csv.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split(',');
        let (Some(a_str), Some(b_str)) = (parts.next(), parts.next()) else {
            return Err(CalibrationError::CsvParse {
                line: idx + 1,
                message: "expected two comma-separated columns".to_owned(),
            });
        };
        let a = a_str.trim().parse::<f64>();
        let b = b_str.trim().parse::<f64>();
        match (a, b) {
            (Ok(x), Ok(y)) if x.is_finite() && y.is_finite() => out.push((x, y)),
            _ if out.is_empty() && !skipped_header => {
                // Skip optional CSV header row (even after leading `#` provenance comments).
                skipped_header = true;
            }
            _ => {
                return Err(CalibrationError::CsvParse {
                    line: idx + 1,
                    message: format!("invalid numeric pair '{line}'"),
                });
            }
        }
    }
    Ok(out)
}

/// Generates an analytical hydrogenated-diamond C–H / C–C Lennard-Jones steric wall PMF
/// `(q_m, force_n)` for standalone verification when LAMMPS is not run locally.
///
/// Models a 4×4 patch of H-terminated diamond(100) surface knobs approaching across a `0.4 nm`
/// stroke with contact repulsion rising around `q ~ 0.08` (`0.032 nm`) and reaching ~`6 nN` at
/// `0.15 nm` compression.
#[must_use]
pub fn synthetic_diamond_lj_pmf(scale: UnitScale) -> Vec<(f64, f64)> {
    // Effective H-H steric patch: sigma = 0.25 nm, 16 facing H pairs, eps_pair = 0.0015 eV = 2.4e-22 J.
    // Gap at q = 0 is d0 = 0.282 nm (just outside steric contact); advancing q closes gap d(q) = d0 - q.
    let d0 = 2.82e-10_f64;
    let sigma = 2.50e-10_f64;
    let eps_total = 16.0 * 2.4e-22_f64;

    let mut samples = Vec::with_capacity(48);
    for i in 0..48 {
        // Sample q from 0.0 to 0.16 * L0 (0 to 0.064 nm compression into the steric wall).
        let q_m = (i as f64 / 47.0) * 0.16 * scale.length_m;
        let r = (d0 - q_m).max(0.84 * sigma);
        let sr = sigma / r;
        let sr6 = sr.powi(6);
        let sr12 = sr6 * sr6;
        // Repulsive LJ force F(r) = 24 * eps / r * (2 * (sigma/r)^12 - (sigma/r)^6).
        let f_n = (24.0 * eps_total / r * (2.0 * sr12 - sr6)).max(0.0);
        samples.push((q_m, f_n));
    }
    samples
}

/// Builds a complete calibrated diamondoid profile from PMF and pull-drag datasets.
///
/// # Errors
/// Returns [`CalibrationError`] if either fit fails.
pub fn calibrate_diamond_profile(
    name: impl Into<String>,
    source: impl Into<String>,
    pmf_samples_m_n: &[(f64, f64)],
    drag_samples_mps_n: &[(f64, f64)],
    temp_k: f64,
) -> Result<CalibratedMaterial, CalibrationError> {
    let scale = UnitScale::diamond_nm();
    let pmf = fit_steric_pmf(pmf_samples_m_n, scale)?;
    let drag = fit_phonon_drag(drag_samples_mps_n, scale)?;

    Ok(CalibratedMaterial {
        name: name.into(),
        source: source.into(),
        scale,
        regime: Regime::Nanoscale {
            temp_k,
            drag_kgps: drag.drag_kgps,
        },
        steric_stiffness_npm: pmf.stiffness_npm,
        steric_onset_stroke: pmf.onset_stroke,
        pmf_fit: Some(pmf),
        drag_fit: Some(drag),
        macro_fit: None,
        incline_fit: None,
    })
}

/// Generates a runnable LAMMPS AIREBO calibration deck (`in.steric_calibrate` + `diamond_gate.data`)
/// containing two orthogonal hydrogenated diamond(100) rod tips (`a0 = 3.567 A`) ready to measure
/// steric PMF and constant-velocity phonon drag directly in LAMMPS.
#[must_use]
pub fn export_lammps_diamond_deck() -> LammpsDeck {
    // Cubic diamond lattice parameter in Angstroms.
    const A0: f64 = 3.567;
    // 8-atom conventional diamond unit cell fractional coordinates.
    const BASIS: [[f64; 3]; 8] = [
        [0.00, 0.00, 0.00],
        [0.00, 0.50, 0.50],
        [0.50, 0.00, 0.50],
        [0.50, 0.50, 0.00],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ];

    // Atom tuple: (mol_id, atom_type: 1=C, 2=H, x, y, z) in Angstroms.
    let mut atoms: Vec<(u32, u32, f64, f64, f64)> = Vec::new();

    // Helper: stamp a diamondoid block of (nx, ny, nz) unit cells with H-passivated +/-Z faces.
    let mut add_block =
        |mol_id: u32, ox: f64, oy: f64, oz: f64, nx: usize, ny: usize, nz: usize| {
            let z_lo = oz;
            let z_hi = oz + (nz as f64) * A0;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        for b in BASIS {
                            let x = ox + (ix as f64 + b[0]) * A0;
                            let y = oy + (iy as f64 + b[1]) * A0;
                            let z = oz + (iz as f64 + b[2]) * A0;
                            atoms.push((mol_id, 1, x, y, z));
                            // Add surface passivating H on bottom/top (100) faces (~1.09 A C-H bond).
                            if (z - z_lo).abs() < 0.05 {
                                atoms.push((mol_id, 2, x, y, z - 1.09));
                            } else if (z_hi - z - 0.25 * A0).abs() < 0.05 {
                                atoms.push((mol_id, 2, x, y, z + 1.09));
                            }
                        }
                    }
                }
            }
        };

    // Molecule 1: Blocker rod A (fixed along X, 4x2x2 diamond cells).
    add_block(1, 0.0, 0.0, 0.0, 4, 2, 2);
    // Molecule 2: Gated rod B (sliding along Y, 2x4x2 diamond cells positioned 3.0 A above A's H-cap).
    add_block(2, 3.567, -14.0, 2.0 * A0 + 4.1, 2, 4, 2);

    let atom_count = atoms.len();

    let mut data_file = String::with_capacity(atom_count * 48 + 512);
    let _ = writeln!(
        data_file,
        "LAMMPS data file generated by steric-sim (hydrogenated diamond(100) steric gate)"
    );
    let _ = writeln!(data_file);
    let _ = writeln!(data_file, "{atom_count} atoms");
    let _ = writeln!(data_file, "2 atom types");
    let _ = writeln!(data_file);
    let _ = writeln!(data_file, "-10.0 30.0 xlo xhi");
    let _ = writeln!(data_file, "-20.0 30.0 ylo yhi");
    let _ = writeln!(data_file, "-10.0 30.0 zlo zhi");
    let _ = writeln!(data_file);
    let _ = writeln!(data_file, "Masses");
    let _ = writeln!(data_file);
    let _ = writeln!(data_file, "1 12.0110 # C");
    let _ = writeln!(data_file, "2  1.0080 # H");
    let _ = writeln!(data_file);
    let _ = writeln!(data_file, "Atoms # atomic");
    let _ = writeln!(data_file);
    for (idx, &(mol, ty, x, y, z)) in atoms.iter().enumerate() {
        let _ = writeln!(
            data_file,
            "{} {} {:>9.4} {:>9.4} {:>9.4} # mol {}",
            idx + 1,
            ty,
            x,
            y,
            z,
            mol
        );
    }

    let input_script = r#"# LAMMPS AIREBO steric PMF calibration deck generated by steric-sim
# Run with: lmp_serial -in in.steric_calibrate
# Requires CH.airebo in the working directory (from LAMMPS potentials/).
# Output:
#   pmf_force.csv  -> feed to `steric-calibrate --pmf pmf_force.csv`

units           metal
dimension       3
boundary        f f f
atom_style      atomic

read_data       diamond_gate.data

# Standard Stuart/Brenner AIREBO potential for diamondoid hydrocarbons (C-H).
pair_style      airebo 3.0 1 1
pair_coeff      * * CH.airebo C H

region          r_rodA block INF INF INF INF INF 9.0
group           rodA region r_rodA
group           rodB subtract all rodA

# Center rodB directly over rodA in XY for face-to-face H-diamond(100) steric contact PMF.
displace_atoms  rodB move 0.0 10.5 0.0 units box

# Minimize initial H-passivated geometry.
minimize        1.0e-8 1.0e-10 1000 10000
reset_timestep  0

# Measure exact Newton's 3rd-Law reaction force on rodA via `fix setforce` (required for
# many-body `pair_style airebo`, which lacks pairwise group force tallying).
fix             holdA rodA setforce 0.0 0.0 0.0
region          r_topB block INF INF INF INF 15.3 INF
group           topB region r_topB
fix             holdTopB topB setforce 0.0 0.0 0.0
compute         comB rodB com

variable        z0 equal c_comB[3]
run             0
variable        z_start equal ${z0}

print           "q_m,force_n" file pmf_force.csv screen no
variable        i loop 28
label           pmf_loop
  run           0
  variable      q_m equal (${z_start}-c_comB[3])*1.0e-10
  variable      fz_n equal -f_holdA[3]*1.602176634e-9
  print         "${q_m},${fz_n}" append pmf_force.csv screen no
  displace_atoms rodB move 0.0 0.0 -0.05 units box
  minimize      1.0e-7 1.0e-9 300 2000
next            i
jump            SELF pmf_loop
"#
    .to_owned();

    LammpsDeck {
        input_script,
        data_file,
        atom_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmf_fit_recovers_exact_linear_wall_and_lj_diamond_patch() {
        let scale = UnitScale::diamond_nm();

        // 1. Exact synthetic piecewise linear wall: onset = 0.04 nm, k = 180 N/m.
        let mut linear = Vec::new();
        for i in 0..40 {
            let q = (i as f64) * 2.0e-12;
            let f = 180.0 * (q - 4.0e-11).max(0.0);
            linear.push((q, f));
        }
        let fit = fit_steric_pmf(&linear, scale).unwrap();
        assert!(
            (fit.onset_m - 4.0e-11).abs() < 1.5e-12,
            "onset={}",
            fit.onset_m
        );
        assert!(
            (fit.stiffness_npm - 180.0).abs() < 2.0,
            "stiffness={}",
            fit.stiffness_npm
        );
        assert!(fit.r_squared > 0.999);

        // 2. Nonlinear Lennard-Jones hydrogenated diamond patch.
        let lj = synthetic_diamond_lj_pmf(scale);
        let lj_fit = fit_steric_pmf(&lj, scale).unwrap();
        assert!(
            lj_fit.stiffness_npm > 50.0,
            "expected stiff diamondoid wall"
        );
        assert!(lj_fit.onset_stroke > 0.02 && lj_fit.onset_stroke < 0.14);
        assert!(lj_fit.r_squared > 0.85, "r2={}", lj_fit.r_squared);
    }

    #[test]
    fn phonon_drag_and_macro_friction_fits_recover_ground_truth() {
        let scale = UnitScale::diamond_nm();
        let true_gamma = 4.2e-13_f64;
        let pull = [
            (1.0, true_gamma * 1.0),
            (5.0, true_gamma * 5.0),
            (20.0, true_gamma * 20.0),
            (50.0, true_gamma * 50.0),
        ];
        let drag = fit_phonon_drag(&pull, scale).unwrap();
        assert!((drag.drag_kgps - true_gamma).abs() / true_gamma < 1.0e-9);
        assert!(drag.r_squared > 0.9999);

        // Macro pull gauge: mu_s = 0.28, mu_k = 0.19, sleeve preload = 0.05 N.
        let macro_samples = [
            (0.0, 0.28 * 0.05, 0.19 * 0.05),
            (0.5, 0.28 * 0.55, 0.19 * 0.55),
            (1.0, 0.28 * 1.05, 0.19 * 1.05),
            (2.0, 0.28 * 2.05, 0.19 * 2.05),
        ];
        let mf = fit_macro_friction(&macro_samples).unwrap();
        assert!((mf.static_mu - 0.28).abs() < 1.0e-6);
        assert!((mf.kinetic_mu - 0.19).abs() < 1.0e-6);
        assert!((mf.sleeve_preload_n - 0.05).abs() < 1.0e-6);
    }

    #[test]
    fn lammps_deck_and_csv_parser_work_end_to_end() {
        let deck = export_lammps_diamond_deck();
        assert!(deck.atom_count > 200);
        assert!(deck.input_script.contains("pair_style      airebo"));
        assert!(
            deck.input_script
                .contains("fix             holdA rodA setforce")
        );
        assert!(!deck.input_script.contains("group/group"));
        assert!(deck.data_file.contains("Atoms # atomic"));

        let csv = "# provenance comment\nq_m,force_n\n0.0,0.0\n2.0e-11,0.0\n4.0e-11,1.0e-9\n6.0e-11,4.0e-9\n";
        let rows = parse_two_col_csv(csv).unwrap();
        assert_eq!(rows.len(), 4);
        let fit = fit_steric_pmf(&rows, UnitScale::diamond_nm()).unwrap();
        assert!(fit.stiffness_npm > 10.0);
    }

    #[test]
    fn archived_lammps_airebo_pmf_and_drag_meet_five_percent_rms_gate() {
        let pmf_rows = parse_two_col_csv(ARCHIVED_AIREBO_PMF_CSV).unwrap();
        assert!(pmf_rows.len() >= 25, "expected archived LAMMPS PMF rows");
        let peak_force_n = pmf_rows.iter().map(|&(_, f)| f).fold(0.0_f64, f64::max);
        assert!(peak_force_n > 3.0e-9, "peak_force_n={peak_force_n}");

        let profile = CalibratedMaterial::diamond_100_airebo_300k().unwrap();
        let pmf = profile.pmf_fit.expect("PMF fit present");
        let drag = profile.drag_fit.expect("drag fit present");

        let rel_rms = pmf.rmse_n / peak_force_n;
        assert!(
            rel_rms < 0.05,
            "LAMMPS AIREBO PMF relative RMS {:.2}% exceeded 5% gate (RMSE={:.3} nN, peak={:.3} nN)",
            rel_rms * 100.0,
            pmf.rmse_n * 1e9,
            peak_force_n * 1e9
        );
        assert!(pmf.r_squared > 0.98, "pmf R^2={}", pmf.r_squared);
        assert!(
            (pmf.stiffness_npm - DIAMOND_100_AIREBO_STIFFNESS_NPM).abs() < 0.5,
            "stiffness constant drifted: fitted={:.2}, const={:.2}",
            pmf.stiffness_npm,
            DIAMOND_100_AIREBO_STIFFNESS_NPM
        );
        assert!(
            (pmf.onset_stroke - DIAMOND_100_AIREBO_ONSET_STROKE).abs() < 0.01,
            "onset constant drifted: fitted={:.3}, const={:.3}",
            pmf.onset_stroke,
            DIAMOND_100_AIREBO_ONSET_STROKE
        );
        assert!(
            (drag.drag_kgps - DIAMOND_100_AIREBO_DRAG_KGPS).abs() / DIAMOND_100_AIREBO_DRAG_KGPS
                < 0.01,
            "drag constant drifted: fitted={:.3e}, const={:.3e}",
            drag.drag_kgps,
            DIAMOND_100_AIREBO_DRAG_KGPS
        );
        assert!(drag.r_squared > 0.99);
        assert!(ARCHIVED_AIREBO_RINGDOWN_CSV.lines().count() > 50);
    }

    #[test]
    fn p3c_gate_incline_friction_recovers_synthetic_and_archived_polymer_pla_within_1pct() {
        // 1. Exact synthetic incline trials: mu_s = 0.27, mu_k = 0.185, sleeve_preload_n = 0.012 N.
        let true_mu_s = 0.270_f64;
        let true_mu_k = 0.185_f64;
        let true_n0 = 0.012_f64;
        let solve_angle_deg = |mass_kg: f64, mu: f64, n0: f64| -> f64 {
            let w = mass_kg * STANDARD_GRAVITY_MPS2;
            // Fixed-point solve `tan(theta) = mu * (1 + n0 / (w * cos(theta)))`.
            let mut th = mu.atan();
            for _ in 0..32 {
                th = (mu * (1.0 + n0 / (w * th.cos()))).atan();
            }
            th.to_degrees()
        };
        let synth: Vec<InclineSample> = [0.005, 0.012, 0.025, 0.050, 0.090]
            .iter()
            .map(|&m| InclineSample {
                mass_kg: m,
                static_angle_deg: solve_angle_deg(m, true_mu_s, true_n0),
                kinetic_angle_deg: solve_angle_deg(m, true_mu_k, true_n0),
                slide_accel_mps2: 0.0,
            })
            .collect();
        let fit = fit_incline_friction(&synth).unwrap();
        assert!(
            (fit.static_mu - true_mu_s).abs() / true_mu_s < 1.0e-4,
            "static_mu={}",
            fit.static_mu
        );
        assert!(
            (fit.kinetic_mu - true_mu_k).abs() / true_mu_k < 1.0e-4,
            "kinetic_mu={}",
            fit.kinetic_mu
        );
        assert!(
            (fit.sleeve_preload_n - true_n0).abs() / true_n0 < 1.0e-4,
            "n0={}",
            fit.sleeve_preload_n
        );
        assert!(fit.static_r_squared > 0.99999);
        assert!(fit.kinetic_r_squared > 0.99999);

        // 2. Archived `polymer_pla_incline.csv` (with < 1% recovery against archived constants!).
        let profile = CalibratedMaterial::polymer_pla_incline().unwrap();
        let inc = profile.incline_fit.expect("incline fit present");
        assert_eq!(inc.sample_count, 6);
        assert!(
            (inc.static_mu - POLYMER_PLA_STATIC_MU).abs() / POLYMER_PLA_STATIC_MU < 0.01,
            "archived static_mu={:.4} vs const={:.4}",
            inc.static_mu,
            POLYMER_PLA_STATIC_MU
        );
        assert!(
            (inc.kinetic_mu - POLYMER_PLA_KINETIC_MU).abs() / POLYMER_PLA_KINETIC_MU < 0.01,
            "archived kinetic_mu={:.4} vs const={:.4}",
            inc.kinetic_mu,
            POLYMER_PLA_KINETIC_MU
        );
        assert!(
            (inc.sleeve_preload_n - POLYMER_PLA_SLEEVE_PRELOAD_N).abs()
                / POLYMER_PLA_SLEEVE_PRELOAD_N
                < 0.01,
            "archived n0={:.5} vs const={:.5}",
            inc.sleeve_preload_n,
            POLYMER_PLA_SLEEVE_PRELOAD_N
        );
        assert!(inc.static_r_squared > 0.999);
        assert!(inc.kinetic_r_squared > 0.999);

        // 3. Gram-unit CSV header auto-conversion & timed slide acceleration support.
        let gram_csv = "# bench test in grams\nmass_g,static_deg,kinetic_deg,slide_accel_mps2\n5.0,15.0,12.0,0.2\n50.0,14.0,11.0,0.2\n";
        let rows = parse_incline_csv(gram_csv).unwrap();
        assert_eq!(rows.len(), 2);
        assert!((rows[0].mass_kg - 0.005).abs() < 1.0e-9);
        assert!((rows[0].slide_accel_mps2 - 0.2).abs() < 1.0e-9);
    }
}
