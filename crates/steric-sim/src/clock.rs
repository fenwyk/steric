//! Smooth multi-phase mechanical power-clock schedules.
//!
//! Supports three clocking topologies:
//! - [`ClockTopology::Retractile`]: Bennett/Drexler reversible cascades where phases ramp up in
//!   order `0..N-1`, hold, and retract in reverse order `N-1..0` for sub-`kT` adiabatic operation.
//! - [`ClockTopology::FourPhasePipelined`]: 4-phase overlapping push-comb and reset-comb pulses
//!   with 18-degree guard bands between adjacent phases for continuous streaming pipelines and
//!   shift registers with active mechanical restoration.
//! - [`ClockTopology::ReversiblePipelined`]: Constant 8-phase SCRL / split-level reversible
//!   mechanical clock (`φ0..φ7`) delivering 1 op/cycle throughput at arbitrary depth $D$ with
//!   strict forward→reverse interlock handoff (zero snap-through) and adiabatically gated detents.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use crate::units::UnitScale;

/// Physical parameters of the cam-to-follower contact interface for opt-in Level-2
/// clock-train physics (`ClockTrainPhysicsMode::PhysicalCamLumped`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CamFollowerSpec {
    /// Pitch-circle base radius of each cam lobe in stroke units (governs peak pressure angle).
    pub base_radius_strokes: f64,
    /// Total diametral backlash clearance between cam lobe and desmodromic yoke (stroke units).
    pub backlash_strokes: f64,
    /// Cam-to-follower contact stiffness in reduced `K0` multiples.
    pub contact_stiffness_k0: f64,
    /// Static Coulomb friction coefficient at the follower guideway & cam interface.
    pub cam_mu_static: f64,
    /// Kinetic Coulomb friction coefficient at the follower guideway & cam interface.
    pub cam_mu_kinetic: f64,
    /// Effective mass of each phase's follower yoke + rigid clock-bus bar (in rod-mass `M0` units).
    pub bar_mass_rods: f64,
    /// Desmodromic (captive push + pull yoke) vs. spring-return unilateral follower.
    pub desmodromic: bool,
}

impl Default for CamFollowerSpec {
    fn default() -> Self {
        Self::diamond_default()
    }
}

impl CamFollowerSpec {
    /// Calibrated nanoscale diamondoid cam-follower defaults (low sliding friction, tight clearance).
    #[must_use]
    pub const fn diamond_default() -> Self {
        Self {
            base_radius_strokes: 1.6,
            backlash_strokes: 0.01,
            contact_stiffness_k0: 360.0,
            cam_mu_static: 0.02,
            cam_mu_kinetic: 0.01,
            bar_mass_rods: 4.0,
            desmodromic: true,
        }
    }

    /// Calibrated SOI silicon MEMS cam-follower defaults.
    #[must_use]
    pub const fn silicon_mems_default() -> Self {
        Self {
            base_radius_strokes: 1.8,
            backlash_strokes: 0.025,
            contact_stiffness_k0: 360.0,
            cam_mu_static: 0.08,
            cam_mu_kinetic: 0.05,
            bar_mass_rods: 4.0,
            desmodromic: true,
        }
    }

    /// Calibrated desktop 3D-printed PLA (`PolymerMm`) cam-follower defaults.
    #[must_use]
    pub const fn polymer_pla_default() -> Self {
        Self {
            base_radius_strokes: 2.0,
            backlash_strokes: 0.06,
            contact_stiffness_k0: 300.0,
            cam_mu_static: 0.28,
            cam_mu_kinetic: 0.22,
            bar_mass_rods: 4.0,
            desmodromic: true,
        }
    }

    /// Frictionless, zero-backlash desmodromic cam baseline for conservative / adiabatic checks.
    #[must_use]
    pub const fn frictionless(base_radius_strokes: f64) -> Self {
        Self {
            base_radius_strokes,
            backlash_strokes: 0.0,
            contact_stiffness_k0: 360.0,
            cam_mu_static: 0.0,
            cam_mu_kinetic: 0.0,
            bar_mass_rods: 4.0,
            desmodromic: true,
        }
    }

    /// Maximum active `(phase, channel)` clock bars supported on the GPU compute path (`physics.wgsl`).
    pub const MAX_GPU_CLOCK_BARS: usize = 16;

    /// Reference total comb drive stiffness per phase bar above which bar mass and cam contact
    /// stiffness scale proportionally to the number of driven rods, keeping bar eigenfrequency
    /// and elastic compliance invariant from 4-rod gates to 1M-rod wafer fabrics.
    pub const REF_BAR_LOAD_STIFFNESS: f64 = 120.0;

    /// Returns `(effective_bar_mass, effective_k_cam)` for a clock bar driving rods whose total
    /// reduced drive stiffness sums to `sum_drive_stiffness`.
    #[must_use]
    pub fn effective_bar_mass_and_stiffness(self, sum_drive_stiffness: f64) -> (f64, f64) {
        let scale = (sum_drive_stiffness / Self::REF_BAR_LOAD_STIFFNESS).max(1.0);
        (
            self.bar_mass_rods.max(0.25) * scale,
            self.contact_stiffness_k0.max(0.1) * scale,
        )
    }

    /// Evaluates the peak geometric cam pressure angle `alpha_max` (in radians) across one full
    /// revolution of `clock`.
    #[must_use]
    pub fn max_pressure_angle_rad(self, clock: &ClockSchedule) -> f64 {
        let r0 = self.base_radius_strokes.max(0.05);
        let n = clock.num_phases().clamp(1, 16);
        let inv_tau = 1.0 / TAU;
        let mut max_tan = 0.0_f64;
        let samples = 360usize;
        for s in 0..samples {
            let u = (s as f64) / (samples as f64);
            for p in 0..n {
                for ch in [ClockChannel::Main, ClockChannel::Push, ClockChannel::Reset] {
                    let (val, du) = clock.value_and_deriv_at_cycle_fraction(p, ch, u);
                    let ds_dtheta = (du * inv_tau).abs();
                    let tan_a = ds_dtheta / (r0 + val).max(0.05);
                    if tan_a > max_tan {
                        max_tan = tan_a;
                    }
                }
            }
        }
        max_tan.atan()
    }

    /// Dimensionless static anti-wedging safety factor `1 / (mu_s * tan(alpha_max))`.
    /// Values `> 1.0` run smoothly; values `<= 1.0` self-lock under static Coulomb friction.
    #[must_use]
    pub fn wedge_safety_factor(self, clock: &ClockSchedule) -> f64 {
        let mu_tan = self.cam_mu_static.max(0.0) * self.max_pressure_angle_rad(clock).tan();
        if mu_tan <= 1.0e-12 {
            f64::INFINITY
        } else {
            1.0 / mu_tan
        }
    }
}

/// Opt-in physical fidelity for the mechanical power-clock transmission.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum ClockTrainPhysicsMode {
    /// Default zero-overhead ideal-skew clock: every rod couples to `c_p(theta)` via its
    /// compliant spring with exact reaction torque on the `ResonantFlywheel`.
    #[default]
    IdealSpring,
    /// Explicit massive rigid `ClockBar` per active `(phase, channel)` comb driven by physical
    /// cam-to-follower contact (pressure-angle wedging, backlash clearance, and sliding friction).
    PhysicalCamLumped(CamFollowerSpec),
    /// Multi-segment axially elastic `ClockBar` per active `(phase, channel)` comb capturing
    /// GHz acoustic wave propagation lag (mechanical clock skew across the die), bus elastic
    /// sag, and longitudinal bus resonance (Level-2 M3).
    PhysicalCamElastic {
        /// Cam-to-follower contact specification acting on the cam-driven bus end (`segment 0`).
        cam: CamFollowerSpec,
        /// Number of axial elastic finite elements per clock-bus rail (clamped to `2..=64`).
        bus_segments: usize,
        /// Dimensionless axial wave stiffness scale (`1.0` = active material's nominal rod
        /// longitudinal modulus; lower values model slender compliant bus rails with larger skew).
        axial_stiffness_scale: f64,
    },
}

impl ClockTrainPhysicsMode {
    /// Returns the active [`CamFollowerSpec`] if either physical cam mode is enabled.
    #[must_use]
    pub const fn cam_spec(self) -> Option<CamFollowerSpec> {
        match self {
            Self::IdealSpring => None,
            Self::PhysicalCamLumped(cam) | Self::PhysicalCamElastic { cam, .. } => Some(cam),
        }
    }

    /// Returns `true` when any Level-2 physical cam-follower mode (`Lumped` or `Elastic`) is active.
    #[must_use]
    pub const fn is_physical(self) -> bool {
        !matches!(self, Self::IdealSpring)
    }

    /// Returns `true` when multi-segment axially elastic bus wave propagation (`M3`) is active.
    #[must_use]
    pub const fn is_elastic(self) -> bool {
        matches!(self, Self::PhysicalCamElastic { .. })
    }

    /// Returns the clamped number of finite elements per clock bar (`0` Ideal, `1` Lumped, `2..=64` Elastic).
    #[must_use]
    pub const fn bar_segments(self) -> usize {
        match self {
            Self::IdealSpring => 0,
            Self::PhysicalCamLumped(_) => 1,
            Self::PhysicalCamElastic { bus_segments, .. } => {
                if bus_segments < 2 {
                    2
                } else if bus_segments > 64 {
                    64
                } else {
                    bus_segments
                }
            }
        }
    }
}

/// Structured diagnostic event emitted when a cam follower satisfies the self-locking
/// wedging criterion (`mu_s * tan(alpha) >= 1.0`) under load.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CamWedgeDiagnostic {
    /// Clock phase index that wedged.
    pub phase: usize,
    /// Clock sub-channel (`Main`, `Push`, or `Reset`) that wedged.
    pub channel: ClockChannel,
    /// Camshaft angle in degrees `[0, 360)` where wedging occurred.
    pub angle_deg: f64,
    /// Instantaneous cam pressure angle `alpha` in degrees.
    pub pressure_angle_deg: f64,
    /// Dimensionless wedging ratio `mu_s * tan(alpha)` (`>= 1.0` self-locks).
    pub mu_tan_alpha: f64,
    /// Peak normal cam-to-follower contact force in reduced units.
    pub peak_contact_force: f64,
    /// Peak reaction torque load on the camshaft in reduced units.
    pub peak_torque: f64,
}

/// Live runtime diagnostics for opt-in Level-2 physical clock-train simulation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ClockTrainDiagnostics {
    /// Whether physical cam-follower dynamics (`PhysicalCamLumped` or `PhysicalCamElastic`) are active.
    pub active: bool,
    /// Peak cam pressure angle observed across all active lobes (degrees).
    pub peak_pressure_angle_deg: f64,
    /// Peak dimensionless wedging ratio `mu_s * tan(alpha)` observed.
    pub peak_mu_tan_alpha: f64,
    /// Instantaneous maximum tracking lag `max |b_c - s_c(theta)|` across active bars (strokes).
    pub max_skew_strokes: f64,
    /// Peak tracking lag observed since reset (strokes).
    pub peak_skew_strokes: f64,
    /// Peak cam-to-follower normal contact force observed (reduced units).
    pub peak_contact_force: f64,
    /// Total integration steps on which at least one follower self-locked / wedged.
    pub wedge_steps: u64,
    /// Bitmask of phases (`1 << p`) that experienced self-locking wedging since reset.
    pub wedged_phase_mask: u32,
    /// Most severe cam-wedge event observed since reset.
    pub worst_wedge: Option<CamWedgeDiagnostic>,
    /// Instantaneous maximum end-to-end axial elastic bus skew `max |q_seg - q_cam_end|` (strokes).
    #[serde(default)]
    pub axial_skew_strokes: f64,
    /// Peak end-to-end axial elastic bus skew observed since reset (strokes).
    #[serde(default)]
    pub peak_axial_skew_strokes: f64,
    /// Number of axial elastic finite elements per clock-bus rail (`1` = Lumped, `2..=64` = Elastic).
    #[serde(default)]
    pub bus_segments: usize,
    /// Dimensionless acoustic transit ratio `tau_wave / T_rise` across the widest active bus rail.
    #[serde(default)]
    pub acoustic_transit_ratio: f64,
}

/// Clock actuation model: infinite-inertia kinematic prescription vs. coupled finite-inertia
/// high-$Q$ resonant flywheel rotational DOF $(\theta, \dot\theta)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum ClockDriveMode {
    /// Prescribed infinite-inertia kinematic schedule $\theta(t) = \omega t$ (default).
    #[default]
    Kinematic,
    /// Symplectically coupled finite-inertia resonant flywheel / camshaft DOF $(\theta, \dot\theta)$.
    ///
    /// Reaction torque $\tau_{\text{load}} = -\partial U / \partial \theta$ from every clock-driven
    /// rod and modulated detent feeds back directly into the flywheel, measuring real mechanical
    /// energy recycling, bearing $Q$-losses, and phase ripple.
    ResonantFlywheel {
        /// Moment of inertia in SI `kg * m^2` (converted internally via `M0 * L0^2`).
        inertia_kg_m2: f64,
        /// Intrinsic mechanical quality factor $Q$ (bearing damping $\gamma = I \omega / Q$).
        quality_factor: f64,
        /// Target angular velocity $\omega_{\text{target}}$ in reduced `rad / T0` (`2*pi / period`).
        target_omega: f64,
        /// Maximum replenishment drive torque in reduced `E0 / rad`.
        drive_torque_limit: f64,
    },
}

impl ClockDriveMode {
    /// Constructs a [`Self::ResonantFlywheel`] from a dimensionless reduced inertia `I_red = I / (M0 * L0^2)`.
    #[must_use]
    pub fn resonant_flywheel_reduced(
        scale: UnitScale,
        inertia_reduced: f64,
        quality_factor: f64,
        period_reduced: f64,
        drive_torque_limit: f64,
    ) -> Self {
        let i_unit = scale.mass_kg * scale.length_m * scale.length_m;
        Self::ResonantFlywheel {
            inertia_kg_m2: inertia_reduced.max(1.0) * i_unit,
            quality_factor: quality_factor.max(1.0),
            target_omega: TAU / period_reduced.max(1.0e-6),
            drive_torque_limit: drive_torque_limit.max(0.0),
        }
    }
}

/// High-level multi-phase clocking strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockTopology {
    /// Reversible retractile cascade: phases ramp up `0 -> N-1`, hold, and retract `N-1 -> 0`.
    Retractile {
        /// Number of sequential logic phases (`>= 1`).
        num_phases: usize,
    },
    /// 4-phase streaming pipeline with separate push-comb and reset-comb pulses per phase.
    FourPhasePipelined,
    /// Constant 8-phase SCRL / split-level reversible pipeline (`φ0..φ7`).
    ///
    /// Each phase `p` rises during slot `0` (while `p-1` holds `1.0`), holds `1.0` across slots
    /// `1..=2` (allowing `p+1` to rise in slot `1` and engage its reverse mirror lock before
    /// `p-1` retracts in slot `2`), falls during slot `3` (while `p+1` holds `1.0`), and rests
    /// at `0.0` during slots `4..=7`.
    ReversiblePipelined,
}

/// Which clock sub-channel drives a rod segment or modulated detent barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockChannel {
    /// Bidirectional / main phase waveform `c_p(t) in [0, 1]`.
    Main,
    /// One-sided forward evaluate/push comb `push_p(t) in [0, 1]` (pipelined mode).
    Push,
    /// One-sided backward reset comb `reset_p(t) in [0, 1]` (pipelined mode).
    Reset,
    /// Adiabatic detent barrier gating envelope `g_p(t) in [0, 1]`: `0` during logic transitions
    /// (zero snap-through) and smoothly ramped to `1` only while the rod sits settled in a well.
    DetentGate,
}

/// Complete multi-phase clock configuration in reduced time units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClockSchedule {
    /// Clocking topology.
    pub topology: ClockTopology,
    /// Full clock cycle period in reduced time units (`T0`).
    pub period_reduced: f64,
    /// Clock actuation mode (`Kinematic` default or `ResonantFlywheel` coupled rotational DOF).
    #[serde(default)]
    pub drive_mode: ClockDriveMode,
    /// Opt-in clock-train mechanical fidelity (`IdealSpring` default or `PhysicalCamLumped`).
    #[serde(default)]
    pub train_mode: ClockTrainPhysicsMode,
}

impl ClockSchedule {
    /// Creates a new kinematic clock schedule.
    #[must_use]
    pub fn new(topology: ClockTopology, period_reduced: f64) -> Self {
        Self {
            topology,
            period_reduced: period_reduced.max(1.0e-6),
            drive_mode: ClockDriveMode::Kinematic,
            train_mode: ClockTrainPhysicsMode::IdealSpring,
        }
    }

    /// Attaches a [`ClockDriveMode`] (e.g. [`ClockDriveMode::ResonantFlywheel`]) to this schedule.
    #[must_use]
    pub const fn with_drive_mode(mut self, drive_mode: ClockDriveMode) -> Self {
        self.drive_mode = drive_mode;
        self
    }

    /// Attaches an opt-in [`ClockTrainPhysicsMode`] (e.g. [`ClockTrainPhysicsMode::PhysicalCamLumped`]).
    #[must_use]
    pub const fn with_train_mode(mut self, train_mode: ClockTrainPhysicsMode) -> Self {
        self.train_mode = train_mode;
        self
    }

    /// Number of distinct phases in this schedule.
    #[must_use]
    pub const fn num_phases(&self) -> usize {
        match self.topology {
            ClockTopology::Retractile { num_phases } => num_phases,
            ClockTopology::FourPhasePipelined => 4,
            ClockTopology::ReversiblePipelined => 8,
        }
    }

    /// Normalized cycle progress `u in [0.0, 1.0)` at reduced time `t`.
    #[must_use]
    pub fn cycle_fraction(&self, t: f64) -> f64 {
        let f = (t / self.period_reduced).rem_euclid(1.0);
        if f >= 1.0 { 0.0 } else { f }
    }

    /// Clock phase angle in degrees `[0.0, 360.0)` at reduced time `t`.
    #[must_use]
    pub fn phase_degrees(&self, t: f64) -> f64 {
        self.cycle_fraction(t) * 360.0
    }

    /// Evaluates the normalized waveform `c(t) in [0.0, 1.0]` for `(phase, channel)`.
    #[must_use]
    pub fn value(&self, phase: usize, channel: ClockChannel, t: f64) -> f64 {
        self.value_and_deriv_at_cycle_fraction(phase, channel, self.cycle_fraction(t))
            .0
    }

    /// Evaluates `(c(u), dc/du)` at normalized cycle fraction `u in [0.0, 1.0)` with exact
    /// analytic derivatives for coupled flywheel reaction torque (`dc/dtheta = (dc/du) / (2*pi)`).
    #[must_use]
    pub fn value_and_deriv_at_cycle_fraction(
        &self,
        phase: usize,
        channel: ClockChannel,
        u_raw: f64,
    ) -> (f64, f64) {
        let f = u_raw.rem_euclid(1.0);
        let u = if f >= 1.0 { 0.0 } else { f };
        match self.topology {
            ClockTopology::Retractile { num_phases } => {
                let n = num_phases.max(1);
                let p = phase.min(n - 1);
                // Divide [0, 1) into 2*n + 2 equal slots:
                // - slots 0..n: phase p rises in slot p
                // - slot n: all phases hold high
                // - slots n+1..2n+1: phase p falls in slot (2*n - p)
                // - slot 2n+1: all phases rest low
                let total_slots = (2 * n + 2) as f64;
                let s = u * total_slots;
                let rise_start = p as f64;
                let rise_end = rise_start + 1.0;
                let fall_start = (2 * n - p) as f64;
                let fall_end = fall_start + 1.0;
                let (val, ds) = match channel {
                    ClockChannel::Main | ClockChannel::Push => {
                        raised_cosine_trapezoid_deriv(s, rise_start, rise_end, fall_start, fall_end)
                    }
                    ClockChannel::Reset => {
                        if s >= fall_start && s <= fall_end {
                            let inv_w = 1.0 / (fall_end - fall_start);
                            let (v, dp) = raised_cosine_pulse_deriv((s - fall_start) * inv_w);
                            (v, dp * inv_w)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    ClockChannel::DetentGate => {
                        // Ramp barrier up only after phase p finishes rising, and back to 0 before falling.
                        raised_cosine_trapezoid_deriv(
                            s,
                            rise_end + 0.08,
                            rise_end + 0.28,
                            fall_start - 0.28,
                            fall_start - 0.08,
                        )
                    }
                };
                (val, ds * total_slots)
            }
            ClockTopology::FourPhasePipelined => {
                let p = phase % 4;
                let u_local = (u - 0.25 * (p as f64)).rem_euclid(1.0);
                match channel {
                    // Push comb evaluates during [0.00, 0.24]: rises 0->1 over [0.00, 0.12],
                    // retracts 1->0 over [0.12, 0.24]. Predecessor (p-1) sits in its undisturbed
                    // detent window [0.25, 0.49] the entire time.
                    ClockChannel::Push => {
                        if (0.0..0.24).contains(&u_local) {
                            let inv_w = 1.0 / 0.24;
                            let (v, dp) = raised_cosine_pulse_deriv(u_local * inv_w);
                            (v, dp * inv_w)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    // Reset comb retracts rod 1->0 during [0.52, 0.76]: successor (p+1) finished
                    // evaluating at local 0.49, leaving a clean guard band before reset starts.
                    ClockChannel::Reset => {
                        if (0.52..0.76).contains(&u_local) {
                            let inv_w = 1.0 / 0.24;
                            let (v, dp) = raised_cosine_pulse_deriv((u_local - 0.52) * inv_w);
                            (v, dp * inv_w)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    // Main envelope (for visual phase indicator or bidirectional clock combs):
                    // rises [0.00, 0.18], holds [0.18, 0.50], falls [0.50, 0.68].
                    ClockChannel::Main => {
                        raised_cosine_trapezoid_deriv(u_local, 0.0, 0.18, 0.50, 0.68)
                    }
                    // Modulated holding barrier active during undisturbed hold window [0.25, 0.50].
                    ClockChannel::DetentGate => {
                        raised_cosine_trapezoid_deriv(u_local, 0.24, 0.28, 0.46, 0.50)
                    }
                }
            }
            ClockTopology::ReversiblePipelined => {
                // 8 equal phase slots (each 0.125 of a cycle = 45°).
                // For phase p:
                // - slot 0 [0.000, 0.125]: rise 0 -> 1 (predecessor p-1 holds 1.0)
                // - slot 1 [0.125, 0.250]: hold 1.0 (successor p+1 rises 0 -> 1)
                // - slot 2 [0.250, 0.375]: hold 1.0 (handoff: p+1 holds 1.0 while p-1 falls 1 -> 0)
                // - slot 3 [0.375, 0.500]: fall 1 -> 0 (successor p+1 holds 1.0)
                // - slots 4..7 [0.500, 1.000]: rest 0.0
                let p = phase % 8;
                let u_local = (u - 0.125 * (p as f64)).rem_euclid(1.0);
                match channel {
                    ClockChannel::Main | ClockChannel::Push => {
                        raised_cosine_trapezoid_deriv(u_local, 0.0, 0.125, 0.375, 0.500)
                    }
                    ClockChannel::Reset => {
                        if (0.375..=0.500).contains(&u_local) {
                            let inv_w = 1.0 / 0.125;
                            let (v, dp) = raised_cosine_pulse_deriv((u_local - 0.375) * inv_w);
                            (v, dp * inv_w)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    // Adiabatic holding well: strictly 0 during rise [0, 0.125] and fall [0.375, 0.5],
                    // smoothly ramped to 1 inside the settled hold window [0.14, 0.36].
                    ClockChannel::DetentGate => {
                        raised_cosine_trapezoid_deriv(u_local, 0.140, 0.180, 0.320, 0.360)
                    }
                }
            }
        }
    }
}

/// Smooth $C^1$ raised-cosine trapezoid and exact derivative `(val, dval/dx)` in `[0, 1]`.
#[must_use]
fn raised_cosine_trapezoid_deriv(
    x: f64,
    rise_start: f64,
    rise_end: f64,
    fall_start: f64,
    fall_end: f64,
) -> (f64, f64) {
    if x <= rise_start || x >= fall_end || rise_end > fall_start {
        (0.0, 0.0)
    } else if x < rise_end {
        let w = rise_end - rise_start;
        let s = (x - rise_start) / w;
        (0.5 * (1.0 - (PI * s).cos()), 0.5 * PI * (PI * s).sin() / w)
    } else if x <= fall_start {
        (1.0, 0.0)
    } else {
        let w = fall_end - fall_start;
        let s = (x - fall_start) / w;
        (0.5 * (1.0 + (PI * s).cos()), -0.5 * PI * (PI * s).sin() / w)
    }
}

/// Smooth $C^1$ raised-cosine pulse and exact derivative `(val, dval/ds)` on `s in [0, 1]`.
#[must_use]
fn raised_cosine_pulse_deriv(s: f64) -> (f64, f64) {
    if !(0.0..=1.0).contains(&s) {
        (0.0, 0.0)
    } else {
        (0.5 * (1.0 - (TAU * s).cos()), PI * (TAU * s).sin())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retractile_order_holds_and_retracts_in_reverse() {
        let clk = ClockSchedule::new(ClockTopology::Retractile { num_phases: 2 }, 10.0);
        assert!(clk.value(0, ClockChannel::Main, 0.0) < 1e-12);
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 1.5 / 6.0) - 1.0).abs() < 1e-12);
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 2.5 / 6.0) - 1.0).abs() < 1e-12);
        assert!((clk.value(1, ClockChannel::Main, 10.0 * 2.5 / 6.0) - 1.0).abs() < 1e-12);
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 4.0 / 6.0) - 1.0).abs() < 1e-12);
        assert!(clk.value(1, ClockChannel::Main, 10.0 * 4.0 / 6.0) < 1e-12);
    }

    #[test]
    fn four_phase_push_and_reset_have_clean_guard_bands() {
        let clk = ClockSchedule::new(ClockTopology::FourPhasePipelined, 1.0);
        for i in 0..1000 {
            let t = i as f64 / 1000.0;
            for p in 0..4 {
                let next_p = (p + 1) % 4;
                if clk.value(next_p, ClockChannel::Push, t) > 0.0 {
                    assert_eq!(
                        clk.value(p, ClockChannel::Push, t),
                        0.0,
                        "phase {p} push overlaps phase {next_p} push at t={t}"
                    );
                    assert_eq!(
                        clk.value(p, ClockChannel::Reset, t),
                        0.0,
                        "phase {p} reset overlaps phase {next_p} push at t={t}"
                    );
                }
            }
        }
    }

    #[test]
    fn reversible_pipelined_guarantees_unbroken_forward_reverse_handoff_and_clean_detent_gate() {
        let clk = ClockSchedule::new(ClockTopology::ReversiblePipelined, 1.0);
        assert_eq!(clk.num_phases(), 8);

        for i in 0..1600 {
            let t = i as f64 / 1600.0;
            for p in 0..8 {
                let prev = (p + 7) % 8;
                let next = (p + 1) % 8;
                let c_p = clk.value(p, ClockChannel::Main, t);
                let c_prev = clk.value(prev, ClockChannel::Main, t);
                let c_next = clk.value(next, ClockChannel::Main, t);
                let g_p = clk.value(p, ClockChannel::DetentGate, t);

                // Invariant 1: Whenever phase p is energized (c_p > 0), at least one neighbor
                // (predecessor p-1 during compute, or successor p+1 during uncompute) is held
                // strictly at 1.0, preventing any snap-through on blocked dual-rail rods.
                if c_p > 1e-12 {
                    assert!(
                        (c_prev - 1.0).abs() < 1e-12 || (c_next - 1.0).abs() < 1e-12,
                        "unprotected clock phase {p} at t={t}: c_p={c_p}, c_prev={c_prev}, c_next={c_next}"
                    );
                }

                // Invariant 2: DetentGate is strictly zero whenever phase p is rising or falling
                // (c_p < 1.0), eliminating detent snap-through dissipation completely.
                if g_p > 0.0 {
                    assert!(
                        (c_p - 1.0).abs() < 1e-12,
                        "detent gate active while phase {p} is transitioning at t={t}: c_p={c_p}, g_p={g_p}"
                    );
                }
            }
        }
    }

    #[test]
    fn analytic_clock_derivatives_match_finite_difference_across_all_topologies() {
        let schedules = [
            ClockSchedule::new(ClockTopology::Retractile { num_phases: 4 }, 100.0),
            ClockSchedule::new(ClockTopology::FourPhasePipelined, 100.0),
            ClockSchedule::new(ClockTopology::ReversiblePipelined, 100.0),
        ];
        let eps = 1.0e-6;
        for sched in schedules {
            for p in 0..sched.num_phases() {
                for ch in [
                    ClockChannel::Main,
                    ClockChannel::Push,
                    ClockChannel::Reset,
                    ClockChannel::DetentGate,
                ] {
                    for i in 1..200 {
                        let u = (i as f64) / 200.0 + 0.00137;
                        let (_, du) = sched.value_and_deriv_at_cycle_fraction(p, ch, u);
                        let vp = sched.value_and_deriv_at_cycle_fraction(p, ch, u + eps).0;
                        let vm = sched.value_and_deriv_at_cycle_fraction(p, ch, u - eps).0;
                        let fd = (vp - vm) / (2.0 * eps);
                        assert!(
                            (du - fd).abs() < 1.0e-3,
                            "clock deriv mismatch ({:?} p={p} {ch:?} u={u:.4}): analytic={du:.6} fd={fd:.6}",
                            sched.topology
                        );
                    }
                }
            }
        }
    }
}
