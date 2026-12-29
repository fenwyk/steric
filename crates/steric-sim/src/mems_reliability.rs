//! First-principles **Silicon MEMS Reliability & Tribology Analyzer** (`PDK-2`).
//!
//! Evaluates three physical failure modes that govern real-world silicon MEMS rod logic:
//! 1. **Flexure Bending Strain & Fatigue Margin** — clamped-clamped folded-beam bending strain
//!    $\epsilon_{\max} = \frac{3 w q_{\max}}{2 L_b^2}$ vs. $\langle 110 \rangle$ Si fracture limit
//!    ($\sigma_f \approx 2.0\text{ GPa}$, $E = 169\text{ GPa}$).
//! 2. **In-Use Sidewall Stiction Safety Factor** — flexure restoring force
//!    $F_{\text{restore}} = k_{\text{flex}} L_0$ vs. capillary/van der Waals sidewall adhesion
//!    $F_{\text{adh}}$ across surface coatings, explicitly flagging under-sprung flexures.
//! 3. **Archard Contact Wear Endurance & Wall-Clock Lifetime** — cycles and operating lifetime
//!    before sidewall wear erodes logic clearance ($0.15 L_0$) across five selectable coatings
//!    (`Bare Silicon`, `FDTS SAM`, `ALD Al₂O₃`, `UNCD / DLC`, and `Non-Contact Capacitive`).

use serde::{Deserialize, Serialize};

use crate::clock::CamFollowerSpec;
use crate::model::{CircuitSpec, Regime};

/// Young's modulus of single-crystal `<110>` silicon (Pa).
pub const SILICON_110_YOUNGS_MODULUS_PA: f64 = 169.0e9;
/// Conservative cyclic fatigue / fracture strength limit for DRIE-etched `<110>` silicon (Pa).
pub const SILICON_DRIE_FRACTURE_STRESS_PA: f64 = 2.0e9;

/// Sidewall tribological treatment or non-contact interlock architecture evaluated by the analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemsCoating {
    /// Uncoated native-oxide polysilicon/SOI sidewalls (severe stiction & rapid adhesive wear).
    BareSilicon,
    /// Vapor-deposited FDTS fluorosilane self-assembled monolayer (anti-stiction standard).
    #[default]
    FdtsSam,
    /// Conformal atomic-layer-deposited amorphous alumina (`Al2O3`, hard wear barrier).
    AldAlumina,
    /// Ultrananocrystalline diamond / diamond-like carbon (`UNCD / DLC`, ultra-low wear).
    UncdDlc,
    /// Zero-touch electrostatic / capacitive interlocks (no mechanical sidewall sliding).
    NonContactCapacitive,
}

impl MemsCoating {
    /// All selectable coatings in ascending endurance order.
    pub const ALL: [Self; 5] = [
        Self::BareSilicon,
        Self::FdtsSam,
        Self::AldAlumina,
        Self::UncdDlc,
        Self::NonContactCapacitive,
    ];

    /// Plain-language display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::BareSilicon => "Bare Si (Native Oxide)",
            Self::FdtsSam => "FDTS SAM (Fluorosilane)",
            Self::AldAlumina => "ALD Alumina (Al₂O₃)",
            Self::UncdDlc => "UNCD / DLC Diamond",
            Self::NonContactCapacitive => "Non-Contact Capacitive",
        }
    }

    /// Short compact pill label.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::BareSilicon => "Bare Si",
            Self::FdtsSam => "FDTS SAM",
            Self::AldAlumina => "ALD Al₂O₃",
            Self::UncdDlc => "UNCD/DLC",
            Self::NonContactCapacitive => "Non-Contact",
        }
    }

    /// Effective sidewall work of adhesion (`J/m^2`) from MEMS tribology literature.
    #[must_use]
    pub const fn adhesion_energy_jpm2(self) -> f64 {
        match self {
            Self::BareSilicon => 0.045,  // 45 mJ/m^2 (native SiO2 dry/humid sidewall)
            Self::FdtsSam => 0.000_05,   // 0.05 mJ/m^2 (fluorocarbon SAM)
            Self::AldAlumina => 0.001_2, // 1.2 mJ/m^2
            Self::UncdDlc => 0.000_25,   // 0.25 mJ/m^2
            Self::NonContactCapacitive => 0.0, // Zero mechanical contact
        }
    }

    /// Dimensional Archard wear coefficient $K / H$ in `m^3 / (N·m)` (volume removed per N·m).
    #[must_use]
    pub const fn archard_wear_rate_m3_per_nm(self) -> f64 {
        match self {
            Self::BareSilicon => 2.0e-13, // 2e-4 mm^3/N·m (severe adhesive wear)
            Self::FdtsSam => 4.0e-15,     // 4e-6 mm^3/N·m (SAM wears through under heavy load)
            Self::AldAlumina => 5.0e-16,  // 5e-7 mm^3/N·m
            Self::UncdDlc => 2.0e-17,     // 2e-8 mm^3/N·m (Sandia/Argonne UNCD benchmark)
            Self::NonContactCapacitive => 0.0,
        }
    }

    /// Sidewall dry sliding friction coefficient $\mu$.
    #[must_use]
    pub const fn friction_mu(self) -> f64 {
        match self {
            Self::BareSilicon => 0.65,
            Self::FdtsSam => 0.12,
            Self::AldAlumina => 0.18,
            Self::UncdDlc => 0.06,
            Self::NonContactCapacitive => 0.0,
        }
    }
}

/// Overall physical feasibility verdict for the evaluated `PDK-2` silicon MEMS design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemsVerdict {
    /// Passes bending fatigue, stiction margin (>= 2.0×), and high-cycle wear endurance (>= 1e8 cycles).
    Fabricable,
    /// Mechanically viable only with anti-stiction/hard coating or stiffer flexure tuning.
    CoatingOrTuningNeeded,
    /// Fails stiction (< 1.0×), fracture strain, or severe rapid wear (< 1e5 cycles).
    RedesignRequired,
}

impl MemsVerdict {
    /// Short plain-language badge label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fabricable => "MEMS Viable",
            Self::CoatingOrTuningNeeded => "Coating / Stiffness Needed",
            Self::RedesignRequired => "Stiction / Wear Risk",
        }
    }
}

/// First-principles Archard PV sliding wear & Hertzian contact stress budget for a `PDK-2`
/// silicon MEMS cam-to-follower clock transmission (Level-2 M3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CamWearReport {
    /// Active cam pitch-circle base radius in micrometers (`R0 * L0`).
    pub cam_base_radius_um: f64,
    /// Peak geometric cam pressure angle `alpha_max` in degrees.
    pub max_pressure_angle_deg: f64,
    /// Static anti-wedging safety factor `1 / (mu_coating * tan(alpha_max))`.
    pub wedge_safety_factor: f64,
    /// Mean cam-surface sliding velocity `v_slip = 2 * pi * f_clk * R_eff` in `m/s`.
    pub sliding_velocity_mps: f64,
    /// Peak normal cam-to-follower contact load per cam lobe in micro-newtons (`µN`).
    pub peak_contact_load_un: f64,
    /// Peak 2D cylindrical Hertzian line-contact pressure `p_0` in MPa.
    pub hertz_pressure_mpa: f64,
    /// Contact pressure × sliding velocity (`PV`) product in `MPa·m/s`.
    pub pv_mpa_mps: f64,
    /// Estimated cam revolutions before flank wear erodes `10%` of stroke clearance (`0.10 L0`).
    pub cam_endurance_cycles: f64,
    /// Estimated wall-clock cam lifetime at `clock_freq_hz` in seconds (`f64::INFINITY` for non-contact).
    pub cam_lifetime_seconds: f64,
}

/// Complete physical reliability & tribology engineering audit for a `PDK-2` MEMS circuit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemsReliabilityReport {
    /// Active sidewall coating or non-contact mode analyzed.
    pub coating: MemsCoating,
    /// Drawn folded-beam flexure stiffness `k_flex` in `N/m`.
    pub flexure_stiffness_npm: f64,
    /// Drawn folded-beam width in micrometers.
    pub beam_width_um: f64,
    /// Drawn folded-beam length in micrometers.
    pub beam_length_um: f64,
    /// Stroke displacement `L0` in micrometers.
    pub stroke_um: f64,
    /// Operating clock frequency in Hz.
    pub clock_freq_hz: f64,
    /// Peak clamped-clamped bending strain in percent (`%`).
    pub peak_bending_strain_pct: f64,
    /// Peak bending stress in MPa (`E_Si * strain`).
    pub peak_stress_mpa: f64,
    /// Fatigue / fracture safety factor (`sigma_fracture / sigma_peak`).
    pub fatigue_safety_factor: f64,
    /// Flexure restoring force at full stroke (`k_flex * L0`) in micro-newtons (`µN`).
    pub restore_force_un: f64,
    /// Estimated sidewall contact adhesion force in micro-newtons (`µN`).
    pub adhesion_force_un: f64,
    /// Stiction safety factor (`F_restore / F_adhesion`; `>= 2.0` recommended; `f64::INFINITY` for non-contact).
    pub stiction_safety_factor: f64,
    /// Minimum flexure stiffness (`N/m`) recommended to achieve `>= 3.0×` stiction margin.
    pub recommended_min_k_flex_npm: f64,
    /// Estimated sliding contact cycles before wear erodes `15%` of logic stroke tolerance.
    pub endurance_cycles: f64,
    /// Estimated wall-clock lifetime at `clock_freq_hz` in seconds (`f64::INFINITY` for non-contact).
    pub lifetime_seconds: f64,
    /// Level-2 M3 cam-to-follower Hertzian PV & Archard wear budget for the clock drive train.
    pub cam_wear: CamWearReport,
    /// Overall engineering feasibility verdict.
    pub verdict: MemsVerdict,
    /// Concise actionable engineering notes highlighting dominant bottlenecks.
    pub notes: Vec<String>,
}

/// Evaluates honest silicon MEMS flexure fatigue, sidewall stiction, and Archard wear endurance
/// for `spec` under `coating`.
///
/// If `spec` is currently at `DiamondNm` or `PolymerMm` scale, defaults to canonical `PDK-2`
/// `<110>` SOI flexure geometry (`L0 = 2.0 µm`, `w = 0.25 µm`, `L_b = 28.0 µm`, `k_flex = 0.12 N/m`)
/// so engineers can inspect MEMS feasibility from any scale before switching.
#[must_use]
pub fn analyze_mems_reliability(spec: &CircuitSpec, coating: MemsCoating) -> MemsReliabilityReport {
    let (k_flex_npm, beam_w_um, beam_l_um, stroke_um, clock_freq_hz) = match spec.regime {
        Regime::MemsFlexure {
            flexure_stiffness_npm,
            flexure_beam_width_um,
            flexure_beam_length_um,
            ..
        } => {
            let s_um = (spec.scale.length_m * 1.0e6).clamp(0.2, 50.0);
            let freq = spec
                .scale
                .freq_to_si(1.0 / spec.clock.period_reduced.max(1.0));
            (
                flexure_stiffness_npm.max(1.0e-4),
                flexure_beam_width_um.max(0.05),
                flexure_beam_length_um.max(2.0),
                s_um,
                freq.max(1.0),
            )
        }
        _ => (0.12, 0.25, 28.0, 2.0, 5_000.0),
    };

    // 1. Clamped-clamped folded-beam peak bending strain: eps = 3 * w * q / (2 * L_b^2)
    // (folded-beam splits stroke across two series beam segments -> q_seg = 0.5 * stroke).
    let q_seg_um = 0.5 * stroke_um;
    let peak_strain = (3.0 * beam_w_um * q_seg_um) / (2.0 * beam_l_um * beam_l_um);
    let peak_bending_strain_pct = peak_strain * 100.0;
    let peak_stress_pa = SILICON_110_YOUNGS_MODULUS_PA * peak_strain;
    let peak_stress_mpa = peak_stress_pa * 1.0e-6;
    let fatigue_safety_factor = if peak_stress_pa > 1.0 {
        SILICON_DRIE_FRACTURE_STRESS_PA / peak_stress_pa
    } else {
        999.0
    };

    // 2. Stiction safety factor: F_restore = k_flex * stroke vs sidewall adhesion F_adh.
    // Sidewall apparent contact patch on 2 um thick knob face ~ (0.6 um * 2.0 um) with real
    // multi-asperity contact pull-off scaling via DMT/JKR effective radius ~ 0.18 um per asperity
    // across ~6 active sidewall asperities: F_adh ≈ 6 * 2 * pi * R_asp * gamma_adh.
    let stroke_m = stroke_um * 1.0e-6;
    let restore_force_n = k_flex_npm * stroke_m;
    let restore_force_un = restore_force_n * 1.0e6;

    let gamma = coating.adhesion_energy_jpm2();
    let adhesion_force_n = if gamma <= 0.0 {
        0.0
    } else {
        let asperity_count = 6.0;
        let r_asp_m = 0.35e-6; // 350 nm DRIE scallop effective radius
        // Surface-energy pull-off + residual capillary meniscus floor for hydrophilic native SiO2.
        let dmt_pulloff = asperity_count * 2.0 * std::f64::consts::PI * r_asp_m * gamma;
        let base_floor = if coating == MemsCoating::BareSilicon {
            1.4e-6 // ~1.4 uN typical bare-Si DRIE sidewall stiction
        } else {
            0.0
        };
        dmt_pulloff.max(base_floor)
    };
    let adhesion_force_un = adhesion_force_n * 1.0e6;
    let stiction_safety_factor = if adhesion_force_n <= 0.0 {
        f64::INFINITY
    } else {
        restore_force_n / adhesion_force_n
    };
    let recommended_min_k_flex_npm = if adhesion_force_n <= 0.0 {
        k_flex_npm
    } else {
        (3.0 * adhesion_force_n / stroke_m).max(k_flex_npm)
    };

    // 3. Archard wear endurance: V_cycle = (K/H) * F_contact * d_slide.
    // Allowable wear volume before 15% stroke erosion across sidewall contact patch A_contact.
    let kw = coating.archard_wear_rate_m3_per_nm();
    let contact_patch_m2 = (0.6e-6) * (1.5e-6); // 0.6 um x 1.5 um knob flank
    let allowable_depth_m = 0.15 * stroke_m;
    let allowable_vol_m3 = contact_patch_m2 * allowable_depth_m;
    // Normal impact/contact load during steric interlock engagement (~2.5x restoring force, floor 0.5 uN).
    let contact_load_n = (2.5 * restore_force_n).max(0.5e-6);
    let slide_per_cycle_m = 0.4 * stroke_m;
    let (endurance_cycles, lifetime_seconds) = if kw <= 0.0 {
        (f64::INFINITY, f64::INFINITY)
    } else {
        let vol_per_cycle = kw * contact_load_n * slide_per_cycle_m;
        let cycles = (allowable_vol_m3 / vol_per_cycle.max(1.0e-40)).min(1.0e18);
        let life_s = cycles / clock_freq_hz.max(1.0);
        (cycles, life_s)
    };

    // 4. Cam-follower Hertzian PV & Archard wear endurance (Level-2 M3).
    let cam_spec = spec
        .clock
        .train_mode
        .cam_spec()
        .unwrap_or_else(CamFollowerSpec::silicon_mems_default);
    let cam_r0_strokes = cam_spec.base_radius_strokes.max(0.05);
    let cam_base_radius_um = cam_r0_strokes * stroke_um;
    let r_eff_m = (cam_r0_strokes + 0.5) * stroke_m;
    let alpha_max_rad = cam_spec.max_pressure_angle_rad(&spec.clock);
    let max_pressure_angle_deg = alpha_max_rad.to_degrees();
    let coating_mu = coating.friction_mu();
    let mu_tan_max = coating_mu * alpha_max_rad.tan();
    let cam_wedge_sf = if mu_tan_max <= 1.0e-12 {
        f64::INFINITY
    } else {
        1.0 / mu_tan_max
    };
    let cam_perim_m = std::f64::consts::TAU * r_eff_m;
    let sliding_velocity_mps = cam_perim_m * clock_freq_hz;
    let n_phases = spec.clock.num_phases().max(1);
    let rods_per_phase = (spec.rods.len() / n_phases).max(1) as f64;
    let cos_alpha = alpha_max_rad.cos().max(0.15);
    let peak_cam_load_n = ((1.5 * restore_force_n * rods_per_phase).max(0.5e-6)) / cos_alpha;
    let peak_contact_load_un = peak_cam_load_n * 1.0e6;
    // 2D cylindrical Hertzian line contact across 2 um SOI device thickness (nu_Si = 0.22).
    let e_star_pa = SILICON_110_YOUNGS_MODULUS_PA / (2.0 * (1.0 - 0.22 * 0.22));
    let soi_thickness_m = 2.0e-6;
    let hertz_pressure_pa =
        ((peak_cam_load_n * e_star_pa) / (std::f64::consts::PI * soi_thickness_m * r_eff_m)).sqrt();
    let hertz_pressure_mpa = hertz_pressure_pa * 1.0e-6;
    let pv_mpa_mps = hertz_pressure_mpa * sliding_velocity_mps;
    let (cam_endurance_cycles, cam_lifetime_seconds) = if kw <= 0.0 {
        (f64::INFINITY, f64::INFINITY)
    } else {
        // Allowable cam flank wear volume before 10% stroke clearance erosion over swept flank area.
        let cam_flank_area_m2 = cam_perim_m * soi_thickness_m;
        let cam_allowable_vol_m3 = cam_flank_area_m2 * (0.10 * stroke_m);
        let mean_cam_load_n = 0.5 * peak_cam_load_n;
        let cam_vol_per_rev = kw * mean_cam_load_n * cam_perim_m;
        let cyc = (cam_allowable_vol_m3 / cam_vol_per_rev.max(1.0e-40)).min(1.0e18);
        (cyc, cyc / clock_freq_hz.max(1.0))
    };
    let cam_wear = CamWearReport {
        cam_base_radius_um,
        max_pressure_angle_deg,
        wedge_safety_factor: cam_wedge_sf,
        sliding_velocity_mps,
        peak_contact_load_un,
        hertz_pressure_mpa,
        pv_mpa_mps,
        cam_endurance_cycles,
        cam_lifetime_seconds,
    };

    let mut notes = Vec::new();
    if fatigue_safety_factor < 3.0 {
        notes.push(format!(
            "High flexure bending stress ({peak_stress_mpa:.0} MPa, SF {fatigue_safety_factor:.1}×) — lengthen beams or narrow beam width."
        ));
    } else {
        notes.push(format!(
            "Flexure bending fatigue safe: {peak_bending_strain_pct:.3}% strain ({peak_stress_mpa:.1} MPa, {fatigue_safety_factor:.0}× below Si fracture)."
        ));
    }

    if stiction_safety_factor.is_finite() && stiction_safety_factor < 1.5 {
        notes.push(format!(
            "Under-sprung against stiction: F_restore = {restore_force_un:.2} µN vs F_adh = {adhesion_force_un:.2} µN ({stiction_safety_factor:.2}×). Raise k_flex ≥ {recommended_min_k_flex_npm:.2} N/m or apply FDTS/UNCD."
        ));
    } else if stiction_safety_factor.is_infinite() {
        notes.push(
            "Zero-touch capacitive interlocks eliminate sidewall stiction and sliding wear completely."
                .to_owned(),
        );
    } else {
        notes.push(format!(
            "Stiction margin healthy ({stiction_safety_factor:.1}×): restoring force {restore_force_un:.2} µN clears {adhesion_force_un:.3} µN adhesion."
        ));
    }

    if endurance_cycles.is_finite() && endurance_cycles < 1.0e7 {
        notes.push(format!(
            "Rapid sidewall wear (~{:.1e} cycles, {}) under {} — upgrade to ALD Al₂O₃, UNCD/DLC, or non-contact capacitive gates.",
            endurance_cycles,
            format_duration_human(lifetime_seconds),
            coating.short_label()
        ));
    }

    if cam_wear.wedge_safety_factor.is_finite() && cam_wear.wedge_safety_factor <= 1.0 {
        notes.push(format!(
            "Cam-follower self-locks under {} (α_max {:.1}°, SF {:.2}×) — enlarge cam base radius R₀ or use UNCD/FDTS coating.",
            coating.short_label(),
            cam_wear.max_pressure_angle_deg,
            cam_wear.wedge_safety_factor
        ));
    } else if cam_wear.cam_endurance_cycles.is_finite() && cam_wear.cam_endurance_cycles < 1.0e7 {
        notes.push(format!(
            "Cam flank wear limits clock drive to {:.1e} rev ({}, PV {:.2} MPa·m/s) under {}.",
            cam_wear.cam_endurance_cycles,
            format_duration_human(cam_wear.cam_lifetime_seconds),
            cam_wear.pv_mpa_mps,
            coating.short_label()
        ));
    }

    let verdict = if fatigue_safety_factor < 2.0
        || (stiction_safety_factor.is_finite() && stiction_safety_factor < 1.0)
        || (endurance_cycles.is_finite() && endurance_cycles < 1.0e5)
        || (cam_wear.cam_endurance_cycles.is_finite() && cam_wear.cam_endurance_cycles < 1.0e5)
    {
        MemsVerdict::RedesignRequired
    } else if (stiction_safety_factor.is_finite() && stiction_safety_factor < 2.0)
        || (endurance_cycles.is_finite() && endurance_cycles < 1.0e8)
        || (cam_wear.cam_endurance_cycles.is_finite() && cam_wear.cam_endurance_cycles < 1.0e8)
        || (cam_wear.wedge_safety_factor.is_finite() && cam_wear.wedge_safety_factor <= 1.2)
    {
        MemsVerdict::CoatingOrTuningNeeded
    } else {
        MemsVerdict::Fabricable
    };

    MemsReliabilityReport {
        coating,
        flexure_stiffness_npm: k_flex_npm,
        beam_width_um: beam_w_um,
        beam_length_um: beam_l_um,
        stroke_um,
        clock_freq_hz,
        peak_bending_strain_pct,
        peak_stress_mpa,
        fatigue_safety_factor,
        restore_force_un,
        adhesion_force_un,
        stiction_safety_factor,
        recommended_min_k_flex_npm,
        endurance_cycles,
        lifetime_seconds,
        cam_wear,
        verdict,
        notes,
    }
}

/// Formats an operating lifetime in seconds into concise plain-language units.
#[must_use]
pub fn format_duration_human(seconds: f64) -> String {
    if !seconds.is_finite() {
        return "Non-contact (∞)".to_owned();
    }
    if seconds < 1.0e-3 {
        format!("{:.1} µs", seconds * 1.0e6)
    } else if seconds < 1.0 {
        format!("{:.1} ms", seconds * 1.0e3)
    } else if seconds < 60.0 {
        format!("{seconds:.1} s")
    } else if seconds < 3600.0 {
        format!("{:.1} min", seconds / 60.0)
    } else if seconds < 86_400.0 {
        format!("{:.1} hr", seconds / 3600.0)
    } else if seconds < 31_557_600.0 {
        format!("{:.1} days", seconds / 86_400.0)
    } else {
        let yrs = seconds / 31_557_600.0;
        if yrs > 100.0 {
            "> 100 yr".to_owned()
        } else {
            format!("{yrs:.1} yr")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdk0::{MaterialPreset, PresetCircuit, build_preset_circuit};

    #[test]
    fn bare_silicon_flags_stiction_risk_while_uncd_and_capacitive_pass() {
        let spec = build_preset_circuit(
            PresetCircuit::ShiftRegister4Bit,
            MaterialPreset::SiliconMemsUm,
        );

        let bare = analyze_mems_reliability(&spec, MemsCoating::BareSilicon);
        assert!(
            bare.stiction_safety_factor < 1.0,
            "0.12 N/m flexure (0.24 uN restore) must flag stiction risk on bare Si, got SF={}",
            bare.stiction_safety_factor
        );
        assert_eq!(bare.verdict, MemsVerdict::RedesignRequired);
        assert!(bare.recommended_min_k_flex_npm > bare.flexure_stiffness_npm);

        let uncd = analyze_mems_reliability(&spec, MemsCoating::UncdDlc);
        assert!(
            uncd.endurance_cycles > bare.endurance_cycles * 1_000.0,
            "UNCD/DLC must deliver >1000x longer wear endurance than bare Si"
        );
        assert!(uncd.fatigue_safety_factor > 10.0);

        let cap = analyze_mems_reliability(&spec, MemsCoating::NonContactCapacitive);
        assert!(cap.stiction_safety_factor.is_infinite());
        assert!(cap.endurance_cycles.is_infinite());
        assert!(cap.cam_wear.cam_endurance_cycles.is_infinite());
        assert!(cap.cam_wear.wedge_safety_factor.is_infinite());
        assert_eq!(cap.verdict, MemsVerdict::Fabricable);

        // Verify Level-2 M3 cam-follower Archard PV wear scaling across coatings & base radius.
        assert!(
            uncd.cam_wear.cam_endurance_cycles > bare.cam_wear.cam_endurance_cycles * 1_000.0,
            "UNCD/DLC must deliver >1000x longer cam wear endurance than bare Si"
        );
        assert!(
            bare.cam_wear.pv_mpa_mps > 0.0 && bare.cam_wear.hertz_pressure_mpa > 0.0,
            "cam wear report must compute positive Hertzian stress and PV load"
        );
        let mut tight_spec = spec.clone();
        let mut tight_cam = CamFollowerSpec::silicon_mems_default();
        tight_cam.base_radius_strokes = 0.25;
        tight_spec.clock = tight_spec.clock.with_train_mode(
            crate::clock::ClockTrainPhysicsMode::PhysicalCamLumped(tight_cam),
        );
        let tight_bare = analyze_mems_reliability(&tight_spec, MemsCoating::BareSilicon);
        assert!(
            tight_bare.cam_wear.wedge_safety_factor < 1.0,
            "tight R0=0.25 cam under bare Si (mu=0.65) must flag cam self-locking, got SF={}",
            tight_bare.cam_wear.wedge_safety_factor
        );
    }
}
