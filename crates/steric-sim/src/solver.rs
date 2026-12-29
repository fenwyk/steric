//! BAOAB Langevin / Velocity-Verlet solver, First-Law energy auditor, and trace ring buffer.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Fast, deterministic Xoshiro256++ PRNG (seeded via SplitMix64) paired with an exact
/// 128-level Marsaglia-Tsang Ziggurat Gaussian sampler (98.9% branch-fast, zero `ln`/`sqrt`).
#[derive(Debug, Clone)]
struct FastRng {
    s: [u64; 4],
    kn: [u64; 128],
    wn: [f64; 128],
    fn_: [f64; 128],
}

impl FastRng {
    fn seed_from_u64(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let s = [next(), next(), next(), next()];

        // Build exact 128-level Marsaglia-Tsang Ziggurat tables for N(0, 1).
        const R: f64 = 3.442_619_855_899;
        const V: f64 = 9.912_563_035_262_17e-3;
        const M1: f64 = (1_u64 << 53) as f64;

        let mut kn = [0_u64; 128];
        let mut wn = [0.0_f64; 128];
        let mut fn_ = [0.0_f64; 128];

        let mut dn = R;
        let mut tn = R;
        let q = V / (-0.5 * dn * dn).exp();

        kn[0] = ((dn / q) * M1) as u64;
        kn[1] = 0;
        wn[0] = q / M1;
        wn[127] = dn / M1;
        fn_[0] = 1.0;
        fn_[127] = (-0.5 * dn * dn).exp();

        for i in (1..=126).rev() {
            dn = (-2.0 * (V / dn + (-0.5 * dn * dn).exp()).ln()).sqrt();
            kn[i + 1] = ((dn / tn) * M1) as u64;
            tn = dn;
            fn_[i] = (-0.5 * dn * dn).exp();
            wn[i] = dn / M1;
        }

        Self { s, kn, wn, fn_ }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `(0.0, 1.0)`.
    #[inline]
    fn next_unit_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Exact Ziggurat standard normal sample `N(0, 1)`.
    #[inline]
    fn sample_normal(&mut self) -> f64 {
        const R: f64 = 3.442_619_855_899;
        const INV_R: f64 = 1.0 / R;
        loop {
            let u = self.next_u64();
            let i = (u & 127) as usize;
            let sign = if (u & 128) != 0 { 1.0 } else { -1.0 };
            let mag = u >> 11; // 53-bit unsigned integer
            if mag < self.kn[i] {
                return sign * (mag as f64) * self.wn[i];
            }
            if i == 0 {
                // Exact Marsaglia exponential tail for |x| >= R.
                loop {
                    let x = -self.next_unit_f64().ln() * INV_R;
                    let y = -self.next_unit_f64().ln();
                    if 2.0 * y >= x * x {
                        return sign * (R + x);
                    }
                }
            }
            let x = (mag as f64) * self.wn[i];
            if self.fn_[i] + self.next_unit_f64() * (self.fn_[i - 1] - self.fn_[i])
                < (-0.5 * x * x).exp()
            {
                return sign * x;
            }
        }
    }
}

use crate::checkpoint::{
    ScrubGroup, ScrubReport, evaluate_scrub_plan, kt_to_reduced, syndrome_landauer_kt,
};
use crate::clock::{
    CamFollowerSpec, CamWedgeDiagnostic, ClockChannel, ClockDriveMode, ClockSchedule,
    ClockTrainDiagnostics, ClockTrainPhysicsMode,
};
use crate::hexapod::{HexapodRuntime, HexapodSnapshot, HexapodSpec};
use crate::mechanisms::{MechanismRuntime, MechanismSnapshot};
use crate::model::{CircuitSpec, DriveKind, Regime, RodRole};
use crate::steric::{StericContact, eval_steric_box_with_cubic};
use crate::units::UnitScale;

/// Validation or runtime errors returned by [`SimWorld`].
#[derive(Debug, Error)]
pub enum SimError {
    /// A rod had zero axial segments.
    #[error("rod '{name}' has 0 segments (must be >= 1)")]
    ZeroSegments {
        /// Rod name.
        name: String,
    },
    /// A rod had non-positive mass.
    #[error("rod '{name}' has non-positive mass {mass_kg} kg")]
    InvalidMass {
        /// Rod name.
        name: String,
        /// Invalid mass value.
        mass_kg: f64,
    },
    /// A clock drive or interlock referenced an out-of-range rod or segment index.
    #[error("{kind} references invalid rod/segment ({rod}, {segment})")]
    InvalidReference {
        /// Reference source description.
        kind: &'static str,
        /// Rod index.
        rod: usize,
        /// Segment index.
        segment: usize,
    },
    /// The timestep or scale parameters were invalid.
    #[error("invalid simulation parameter: {0}")]
    InvalidParameter(&'static str),
}

/// Snapshot of a single rod's state for UI inspection, telemetry, and GPU rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RodSnapshot {
    /// Mean displacement across the rod's segments in stroke units.
    pub q: f64,
    /// Mean velocity across the rod's segments in reduced `L0 / T0`.
    pub v: f64,
    /// Peak axial stretch across segments (0.0 for single-segment rods).
    pub axial_strain: f64,
    /// Peak steric contact force magnitude on this rod in reduced units.
    pub steric_force: f64,
    /// Instantaneous dissipation rate on this rod in reduced `E0 / T0`.
    pub dissipation_rate: f64,
    /// Decoded logic level: `Some(false)` for `q < 0.25`, `Some(true)` for `q > 0.75`, `None` for indeterminate.
    pub logic_level: Option<bool>,
}

/// Active steric contact point for 3D diagnostic rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActiveContact {
    /// Index into [`CircuitSpec::interlocks`].
    pub interlock_idx: usize,
    /// World-space intersection anchor.
    pub world_anchor: [f32; 3],
    /// Contact penetration in stroke units.
    pub penetration: f64,
    /// Total contact force magnitude in reduced units.
    pub force_magnitude: f64,
}

/// Complete energy and First-Law audit telemetry in reduced units (convert via [`UnitScale`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyTelemetry {
    /// Total kinetic energy `K`.
    pub kinetic: f64,
    /// Axial elastic potential energy.
    pub u_axial: f64,
    /// Bistable detent potential energy.
    pub u_detent: f64,
    /// Hard-stop wall potential energy.
    pub u_stop: f64,
    /// Compliant clock/input drive spring potential energy.
    pub u_clock: f64,
    /// 2-body steric repulsion potential energy.
    pub u_steric: f64,
    /// Cumulative work injected by clocks since `t = 0` (or last reset).
    pub cumulative_clock_work: f64,
    /// Cumulative heat dissipated to the bath/friction since `t = 0` (or last reset).
    pub cumulative_dissipation: f64,
    /// Initial mechanical energy at `t = 0` (or last reset).
    pub initial_mechanical: f64,
    /// Resonant flywheel rotational kinetic energy `0.5 * I * omega^2` (`0.0` in Kinematic mode).
    #[serde(default)]
    pub flywheel_kinetic: f64,
    /// Cumulative heat dissipated in the flywheel's intrinsic $Q$-factor bearing drag.
    #[serde(default)]
    pub flywheel_bearing_loss: f64,
    /// Cumulative work injected by the low-bandwidth flywheel replenishment drive torque.
    #[serde(default)]
    pub external_drive_work: f64,
    /// Cumulative elastic/kinetic energy delivered FROM the flywheel into the clock springs.
    #[serde(default)]
    pub flywheel_energy_injected: f64,
    /// Cumulative elastic/kinetic energy recycled back INTO the flywheel from retracting rods.
    #[serde(default)]
    pub flywheel_energy_returned: f64,
    /// Cumulative cooling/Landauer heat dumped into the bath by periodic entropy-scrub checkpoints.
    #[serde(default)]
    pub entropy_scrub_dissipation: f64,
    /// Coupled hexapod actuator tip kinetic energy `0.5 * m_tip * |v_tip|^2`.
    #[serde(default)]
    pub actuator_kinetic: f64,
    /// Coupled hexapod actuator compliant strut spring potential energy.
    #[serde(default)]
    pub u_actuator: f64,
    /// Physical lumped clock-bar kinetic energy (`0.0` in `IdealSpring` mode).
    #[serde(default)]
    pub clock_bar_kinetic: f64,
    /// Cam-to-follower contact & return-spring potential energy (`0.0` in `IdealSpring` mode).
    #[serde(default)]
    pub u_cam: f64,
    /// Cumulative heat dissipated in cam-follower sliding & guideway friction (`0.0` in `IdealSpring` mode).
    #[serde(default)]
    pub clock_train_dissipation: f64,
    /// Instantaneous maximum physical bar tracking lag `max |b_c - s_c(theta)|` in stroke units.
    #[serde(default)]
    pub max_clock_skew_strokes: f64,
}

impl EnergyTelemetry {
    /// Total potential energy `U`.
    #[must_use]
    pub fn potential(self) -> f64 {
        self.u_axial
            + self.u_detent
            + self.u_stop
            + self.u_clock
            + self.u_steric
            + self.u_actuator
            + self.u_cam
    }

    /// Total mechanical energy `E = K_rods + K_flywheel + K_actuator + K_clock_bars + U`.
    #[must_use]
    pub fn mechanical(self) -> f64 {
        self.kinetic
            + self.flywheel_kinetic
            + self.actuator_kinetic
            + self.clock_bar_kinetic
            + self.potential()
    }

    /// Fraction of peak flywheel-injected spring energy recycled back into the flywheel (`[0, 1]`).
    #[must_use]
    pub fn net_energy_recycled_fraction(self) -> f64 {
        if self.flywheel_energy_injected > 1.0e-30 {
            (self.flywheel_energy_returned / self.flywheel_energy_injected).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// First-Law residual `(E_mech - E_init) - (W_ext - Q_total)`.
    /// Should stay near `0.0` (bounded by `O(dt^2)` Velocity-Verlet shadow oscillation).
    #[must_use]
    pub fn first_law_residual(self) -> f64 {
        (self.mechanical() - self.initial_mechanical)
            - (self.cumulative_clock_work + self.external_drive_work
                - self.cumulative_dissipation
                - self.flywheel_bearing_loss
                - self.clock_train_dissipation)
    }
}

/// Compact trace frame stored in the replay ring buffer for scrubbing and oscilloscope plots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceFrame {
    /// Reduced simulation time `t`.
    pub time_reduced: f64,
    /// Clock phase angle in degrees `[0, 360)`.
    pub phase_deg: f64,
    /// Per-rod mean displacement `q` in stroke units.
    pub rod_q: Vec<f32>,
    /// Per-rod mean velocity `v` in reduced `L0 / T0`.
    pub rod_v: Vec<f32>,
    /// Per-rod peak steric contact force in reduced units.
    pub rod_steric_force: Vec<f32>,
    /// Per-rod peak axial strain in stroke units.
    pub rod_axial_strain: Vec<f32>,
    /// Per-rod instantaneous dissipation rate in reduced `E0 / T0`.
    pub rod_diss_rate: Vec<f32>,
    /// Active steric contacts at this instant (replayed in 3D when scrubbing).
    pub contacts: Vec<ActiveContact>,
    /// Energy snapshot at this frame.
    pub energy: EnergyTelemetry,
    /// Instantaneous flywheel angular velocity `omega` in reduced `rad / T0` (`None` in Kinematic mode).
    #[serde(default)]
    pub flywheel_omega: Option<f32>,
    /// Coupled overhead XY gantry + 6-DOF Stewart hexapod state at this instant (when active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexapod: Option<HexapodSnapshot>,
    /// Coupled external nanomechanical assembly snapshots at this instant.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mechanisms: Vec<MechanismSnapshot>,
}

/// Internal compiled rod metadata.
#[derive(Debug, Clone)]
struct CompiledRod {
    seg_start: usize,
    seg_count: usize,
    axial_k_seg: f64,
    detent_barrier_seg: f64,
    detent_gate_phase: Option<usize>,
    travel_min: f64,
    travel_max: f64,
    stop_k: f64,
}

/// Internal compiled clock drive.
#[derive(Debug, Clone, Copy)]
struct CompiledDrive {
    seg_idx: usize,
    phase: usize,
    channel: crate::clock::ClockChannel,
    kind: DriveKind,
    constant_target: f64,
    stiffness: f64,
    /// Index into `SimWorld::clock_bars` when Level-2 physical cam mode is active.
    bar_idx: Option<usize>,
    /// Axial finite-element segment index (`0` in Lumped, `0..M` in `PhysicalCamElastic`).
    bar_seg: usize,
}

/// Snapshot of a compiled clock bar's initial state for GPU compute initialization.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClockBarInitState {
    pub phase: usize,
    pub channel: ClockChannel,
    pub q: f64,
    pub v: f64,
    pub f_cons: f64,
    pub mass: f64,
    pub inv_mass: f64,
    pub k_cam: f64,
    pub f_cam_normal: f64,
    pub tan_alpha: f64,
    pub cam_r_eff: f64,
    pub ds_dtheta: f64,
}

/// Physical lumped (`M = 1`) or axially elastic (`M = 2..=64`) `ClockBar` DOF chain driven by
/// cam-to-follower contact at segment `0` (Level-2 M1 & M3).
#[derive(Debug, Clone)]
struct ClockBarRuntime {
    phase: usize,
    channel: ClockChannel,
    /// Axial element displacements (`seg_q[0]` = cam-driven follower end, `seg_q[M-1]` = far die end).
    seg_q: Vec<f64>,
    /// Axial element velocities.
    seg_v: Vec<f64>,
    /// Conservative forces on each axial element.
    seg_f: Vec<f64>,
    /// Mass of a single axial element (`total_mass / M`).
    seg_mass: f64,
    /// Inverse mass of a single axial element (`M / total_mass`).
    seg_inv_mass: f64,
    /// Effective cam-to-follower contact stiffness on segment `0`.
    k_cam: f64,
    /// Inter-segment axial spring stiffness `K_bus * (M - 1)` (`0.0` when `M == 1`).
    k_link: f64,
    f_cam_normal: f64,
    tan_alpha: f64,
    cam_r_eff: f64,
    ds_dtheta: f64,
    stuck: bool,
    wedged: bool,
}

impl ClockBarRuntime {
    #[inline]
    fn mean_q(&self) -> f64 {
        if self.seg_q.is_empty() {
            0.0
        } else {
            self.seg_q.iter().sum::<f64>() / (self.seg_q.len() as f64)
        }
    }
}

/// Internal compiled steric interlock.
#[derive(Debug, Clone, Copy)]
struct CompiledInterlock {
    interlock_idx: usize,
    seg_a: usize,
    seg_b: usize,
    a_range: [f64; 2],
    b_range: [f64; 2],
    bevel_radius: f64,
    stiffness: f64,
    cubic_stiffness: f64,
    tan_pressure: f64,
    world_anchor: [f32; 3],
}

/// Static CSR (Compressed Sparse Row) interlock adjacency entry per segment.
///
/// Allows contiguous, zero-scatter-contention steric force gathering for both single-threaded
/// L1-friendly loops and multi-core `rayon` parallel integration on 10,000+ rod circuits.
#[derive(Debug, Clone, Copy)]
struct CsrInterlockEntry {
    other_seg: usize,
    is_rod_a: bool,
    a_range: [f64; 2],
    b_range: [f64; 2],
    bevel_radius: f64,
    stiffness: f64,
    cubic_stiffness: f64,
}

/// Active tactile virtual-spring handle pulling a grabbed rod toward a user cursor target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PokeHandle {
    /// Grabbed rod index inside `CircuitSpec::rods`.
    pub rod: usize,
    /// Desired target displacement along the rod's axis in reduced stroke units.
    pub target_q: f64,
    /// Virtual mouse spring stiffness in reduced units.
    pub stiffness_reduced: f64,
}

/// Live physical force & blocking telemetry for an active [`PokeHandle`] drag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PokeReadout {
    /// Grabbed rod index.
    pub rod: usize,
    /// Requested target displacement in stroke units.
    pub target_q: f64,
    /// Actual physical displacement of the rod in stroke units.
    pub actual_q: f64,
    /// Applied virtual-spring pull force in SI newtons (signed along rod axis).
    pub poke_force_si: f64,
    /// Magnitude of opposing steric interlock contact force in SI newtons.
    pub steric_force_si: f64,
    /// `true` when the rod is physically held back from `target_q` by a steric interlock wall.
    pub blocked: bool,
}

/// Live reduced-order physical simulation world.
#[derive(Debug, Clone)]
pub struct SimWorld {
    spec: CircuitSpec,
    scale: UnitScale,
    regime: Regime,
    clock: ClockSchedule,
    dt: f64,
    time: f64,
    /// Manual hand-crank phase offset added to `time` in kinematic clock evaluation (reduced units).
    clock_phase_offset: f64,
    step_count: u64,
    rng: FastRng,

    rods: Vec<CompiledRod>,
    drives: Vec<CompiledDrive>,
    interlocks: Vec<CompiledInterlock>,
    /// Static CSR row offsets (`len == total_segs + 1`) indexing into `csr_interlocks`.
    csr_offsets: Vec<usize>,
    /// Contiguous CSR adjacency entries per segment (`len == 2 * interlocks.len()`).
    csr_interlocks: Vec<CsrInterlockEntry>,

    // Flat SoA segment arrays (reduced units).
    q: Vec<f64>,
    v: Vec<f64>,
    f_cons: Vec<f64>,
    seg_mass: Vec<f64>,
    seg_inv_mass: Vec<f64>,
    seg_ou_c: Vec<f64>,
    seg_ou_sigma: Vec<f64>,
    seg_rod: Vec<usize>,
    seg_steric_force: Vec<f64>,
    seg_side_load: Vec<f64>,
    seg_diss_step: Vec<f64>,

    active_contacts: Vec<ActiveContact>,
    energy: EnergyTelemetry,

    // Resonant flywheel coupled rotational DOF state (unused in Kinematic mode).
    fw_theta: f64,
    fw_omega: f64,
    fw_tau_cons: f64,
    fw_inertia_red: f64,
    fw_omega_min: f64,
    fw_omega_max: f64,

    // Optional coupled 6-DOF diamondoid Stewart Platform hexapod input actuator.
    hexapod: Option<HexapodRuntime>,
    saved_input_drives: Vec<(usize, f64)>,
    saved_input_detents: Vec<(usize, f64)>,
    // Coupled external mechanisms (sorting rotors, valves, articulated arms, custom visual rigs).
    mechanisms: Vec<MechanismRuntime>,

    // Optional tactile virtual-spring mouse handle ("Poke" tool).
    poke_handle: Option<PokeHandle>,

    // Optional Level-2 physical cam-follower lumped clock bars (`IdealSpring` => empty).
    clock_bars: Vec<ClockBarRuntime>,
    clock_train_substeps: u32,
    clock_train_diag: ClockTrainDiagnostics,

    trace: VecDeque<TraceFrame>,
    trace_capacity: usize,
    trace_stride: u64,
}

impl SimWorld {
    /// Compiles a [`CircuitSpec`] into a ready-to-step [`SimWorld`].
    ///
    /// # Errors
    /// Returns [`SimError`] if any rod has zero segments, non-positive mass, invalid references,
    /// or non-positive unit scales / timestep.
    pub fn new(spec: CircuitSpec, seed: u64) -> Result<Self, SimError> {
        if spec.scale.length_m <= 0.0 || spec.scale.mass_kg <= 0.0 || spec.scale.time_s <= 0.0 {
            return Err(SimError::InvalidParameter("unit scales must be positive"));
        }
        if spec.dt_reduced <= 0.0 || !spec.dt_reduced.is_finite() {
            return Err(SimError::InvalidParameter(
                "dt_reduced must be positive and finite",
            ));
        }

        let scale = spec.scale;
        let mut rods = Vec::with_capacity(spec.rods.len());
        let mut q = Vec::new();
        let mut v = Vec::new();
        let mut seg_mass = Vec::new();
        let mut seg_rod = Vec::new();

        for (rod_idx, rod) in spec.rods.iter().enumerate() {
            if rod.segments == 0 {
                return Err(SimError::ZeroSegments {
                    name: rod.name.clone(),
                });
            }
            if rod.mass_kg <= 0.0 || !rod.mass_kg.is_finite() {
                return Err(SimError::InvalidMass {
                    name: rod.name.clone(),
                    mass_kg: rod.mass_kg,
                });
            }

            let seg_start = q.len();
            let n = rod.segments;
            let total_mass_red = scale.mass_to_reduced(rod.mass_kg);
            let m_seg = total_mass_red / (n as f64);

            // For N segments in series, each spring between segments has stiffness k_total * (N - 1).
            let k_axial_red = scale.stiffness_to_reduced(rod.axial_stiffness_npm);
            let axial_k_seg = if n > 1 {
                k_axial_red * ((n - 1) as f64)
            } else {
                0.0
            };

            let detent_barrier_seg = scale.energy_to_reduced(rod.detent_barrier_j) / (n as f64);
            let stop_k = scale.stiffness_to_reduced(rod.stop_stiffness_npm);

            for _ in 0..n {
                q.push(rod.initial_q);
                v.push(0.0);
                seg_mass.push(m_seg);
                seg_rod.push(rod_idx);
            }

            rods.push(CompiledRod {
                seg_start,
                seg_count: n,
                axial_k_seg,
                detent_barrier_seg,
                detent_gate_phase: rod.detent_gate_phase,
                travel_min: rod.travel_limits[0],
                travel_max: rod.travel_limits[1],
                stop_k,
            });
        }

        let mut drives = Vec::with_capacity(spec.drives.len());
        for d in &spec.drives {
            let rod = rods.get(d.rod).ok_or(SimError::InvalidReference {
                kind: "clock drive",
                rod: d.rod,
                segment: d.segment,
            })?;
            if d.segment >= rod.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "clock drive",
                    rod: d.rod,
                    segment: d.segment,
                });
            }
            drives.push(CompiledDrive {
                seg_idx: rod.seg_start + d.segment,
                phase: d.phase,
                channel: d.channel,
                kind: d.kind,
                constant_target: d.constant_target,
                stiffness: scale.stiffness_to_reduced(d.stiffness_npm),
                bar_idx: None,
                bar_seg: 0,
            });
        }

        let mut interlocks = Vec::with_capacity(spec.interlocks.len());
        for (idx, il) in spec.interlocks.iter().enumerate() {
            let ra = rods.get(il.rod_a).ok_or(SimError::InvalidReference {
                kind: "interlock rod_a",
                rod: il.rod_a,
                segment: il.seg_a,
            })?;
            let rb = rods.get(il.rod_b).ok_or(SimError::InvalidReference {
                kind: "interlock rod_b",
                rod: il.rod_b,
                segment: il.seg_b,
            })?;
            if il.seg_a >= ra.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "interlock seg_a",
                    rod: il.rod_a,
                    segment: il.seg_a,
                });
            }
            if il.seg_b >= rb.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "interlock seg_b",
                    rod: il.rod_b,
                    segment: il.seg_b,
                });
            }
            let k_red = scale.stiffness_to_reduced(il.stiffness_npm);
            let k3_red = k_red * spec.steric_wall_law.cubic_ratio();
            interlocks.push(CompiledInterlock {
                interlock_idx: idx,
                seg_a: ra.seg_start + il.seg_a,
                seg_b: rb.seg_start + il.seg_b,
                a_range: il.a_range,
                b_range: il.b_range,
                bevel_radius: il.bevel_radius,
                stiffness: k_red,
                cubic_stiffness: k3_red,
                tan_pressure: il.pressure_angle_rad.tan().abs(),
                world_anchor: il.world_anchor,
            });
        }

        let total_segs = q.len();

        // Build static CSR interlock adjacency list per segment (contiguous, zero scatter contention).
        let mut csr_counts = vec![0usize; total_segs];
        for il in &interlocks {
            csr_counts[il.seg_a] += 1;
            csr_counts[il.seg_b] += 1;
        }
        let mut csr_offsets = vec![0usize; total_segs + 1];
        for i in 0..total_segs {
            csr_offsets[i + 1] = csr_offsets[i] + csr_counts[i];
        }
        let mut csr_interlocks = vec![
            CsrInterlockEntry {
                other_seg: 0,
                is_rod_a: true,
                a_range: [0.0; 2],
                b_range: [0.0; 2],
                bevel_radius: 0.0,
                stiffness: 0.0,
                cubic_stiffness: 0.0,
            };
            csr_offsets[total_segs]
        ];
        let mut csr_cursor = csr_offsets[..total_segs].to_vec();
        for il in &interlocks {
            let pos_a = csr_cursor[il.seg_a];
            csr_interlocks[pos_a] = CsrInterlockEntry {
                other_seg: il.seg_b,
                is_rod_a: true,
                a_range: il.a_range,
                b_range: il.b_range,
                bevel_radius: il.bevel_radius,
                stiffness: il.stiffness,
                cubic_stiffness: il.cubic_stiffness,
            };
            csr_cursor[il.seg_a] += 1;

            let pos_b = csr_cursor[il.seg_b];
            csr_interlocks[pos_b] = CsrInterlockEntry {
                other_seg: il.seg_a,
                is_rod_a: false,
                a_range: il.a_range,
                b_range: il.b_range,
                bevel_radius: il.bevel_radius,
                stiffness: il.stiffness,
                cubic_stiffness: il.cubic_stiffness,
            };
            csr_cursor[il.seg_b] += 1;
        }

        let regime = spec.regime;
        let clock = spec.clock;
        let dt = spec.dt_reduced;

        let seg_inv_mass: Vec<f64> = seg_mass.iter().map(|&m| 1.0 / m).collect();
        let (fw_inertia_red, fw_omega) = match clock.drive_mode {
            ClockDriveMode::Kinematic => (0.0, 0.0),
            ClockDriveMode::ResonantFlywheel {
                inertia_kg_m2,
                target_omega,
                ..
            } => {
                let i_unit = scale.mass_kg * scale.length_m * scale.length_m;
                let i_red = (inertia_kg_m2 / i_unit).max(1.0e-6);
                (i_red, target_omega)
            }
        };

        let mut world = Self {
            spec,
            scale,
            regime,
            clock,
            dt,
            time: 0.0,
            clock_phase_offset: 0.0,
            step_count: 0,
            rng: FastRng::seed_from_u64(seed),
            rods,
            drives,
            interlocks,
            csr_offsets,
            csr_interlocks,
            q,
            v,
            f_cons: vec![0.0; total_segs],
            seg_mass,
            seg_inv_mass,
            seg_ou_c: vec![1.0; total_segs],
            seg_ou_sigma: vec![0.0; total_segs],
            seg_rod,
            seg_steric_force: vec![0.0; total_segs],
            seg_side_load: vec![0.0; total_segs],
            seg_diss_step: vec![0.0; total_segs],
            active_contacts: Vec::new(),
            energy: EnergyTelemetry::default(),
            fw_theta: 0.0,
            fw_omega,
            fw_tau_cons: 0.0,
            fw_inertia_red,
            fw_omega_min: fw_omega,
            fw_omega_max: fw_omega,
            hexapod: None,
            saved_input_drives: Vec::new(),
            saved_input_detents: Vec::new(),
            mechanisms: Vec::new(),
            poke_handle: None,
            clock_bars: Vec::new(),
            clock_train_substeps: 1,
            clock_train_diag: ClockTrainDiagnostics::default(),
            trace: VecDeque::with_capacity(512),
            trace_capacity: 512,
            trace_stride: 10,
        };

        world.rebuild_thermostat_cache();
        if let Some(hex_spec) = world.spec.hexapod_actuator.clone() {
            world.enable_hexapod_actuator(hex_spec);
        }
        let (mech_temp_k, mech_conservative) = world.regime_temp_and_conservative();
        let mech_specs = world.spec.mechanisms.clone();
        world.mechanisms = mech_specs
            .into_iter()
            .map(|ms| {
                MechanismRuntime::from_spec(
                    ms,
                    &world.spec,
                    world.scale,
                    world.dt,
                    mech_temp_k,
                    mech_conservative,
                )
            })
            .collect();
        world.rebuild_clock_bars_at_current_phase();
        world.evaluate_forces_and_potentials(0.0);
        world.energy.kinetic = world.compute_kinetic();
        world.energy.flywheel_kinetic =
            0.5 * world.fw_inertia_red * world.fw_omega * world.fw_omega;
        world.energy.actuator_kinetic = world.compute_actuator_kinetic();
        world.energy.clock_bar_kinetic = world.compute_clock_bar_kinetic();
        world.energy.initial_mechanical = world.energy.mechanical();
        world.energy.cumulative_clock_work = 0.0;
        world.energy.external_drive_work = 0.0;
        world.record_trace_frame();
        Ok(world)
    }

    fn compute_clock_bar_kinetic(&self) -> f64 {
        let mut k = 0.0;
        for bar in &self.clock_bars {
            for &v in &bar.seg_v {
                k += 0.5 * bar.seg_mass * v * v;
            }
        }
        k
    }

    fn rebuild_clock_bars_at_current_phase(&mut self) {
        self.clock_bars.clear();
        for d in &mut self.drives {
            d.bar_idx = None;
            d.bar_seg = 0;
        }
        self.clock_train_substeps = 1;
        self.clock_train_diag = ClockTrainDiagnostics::default();

        let (cam, n_segs, axial_scale) = match self.clock.train_mode {
            ClockTrainPhysicsMode::IdealSpring => {
                self.rebuild_thermostat_cache();
                return;
            }
            ClockTrainPhysicsMode::PhysicalCamLumped(cam) => (cam, 1usize, 1.0_f64),
            ClockTrainPhysicsMode::PhysicalCamElastic {
                cam,
                bus_segments,
                axial_stiffness_scale,
            } => (
                cam,
                bus_segments.clamp(2, 64),
                axial_stiffness_scale.clamp(0.05, 25.0),
            ),
        };

        let u_now = self.current_cycle_fraction(self.time);
        let mut bar_sum_k: Vec<f64> = Vec::new();
        let mut bar_sum_rod_ax_k: Vec<f64> = Vec::new();
        let mut bar_rod_counts: Vec<usize> = Vec::new();
        // Track spatial span of driven rods per bar from the camshaft side (`X` + `Y` distance).
        let mut bar_coord_min: Vec<f64> = Vec::new();
        let mut bar_coord_max: Vec<f64> = Vec::new();
        let mut drive_coords: Vec<f64> = vec![0.0; self.drives.len()];

        for (d_i, d) in self.drives.iter_mut().enumerate() {
            if matches!(d.kind, DriveKind::ConstantTarget)
                || matches!(d.channel, ClockChannel::DetentGate)
            {
                continue;
            }
            let rod_idx = self.seg_rod[d.seg_idx];
            let rod_spec = &self.spec.rods[rod_idx];
            // Camshaft runs along Y at the `-X` edge of the die: acoustic waves propagate across
            // the die from `-X / -Y` toward `+X / +Y`.
            let spatial_coord = f64::from(rod_spec.origin[0]) + 0.5 * f64::from(rod_spec.origin[1]);
            drive_coords[d_i] = spatial_coord;

            let existing = self
                .clock_bars
                .iter()
                .position(|b| b.phase == d.phase && b.channel == d.channel);
            let idx = if let Some(i) = existing {
                i
            } else {
                let (s0, _) = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(d.phase, d.channel, u_now);
                self.clock_bars.push(ClockBarRuntime {
                    phase: d.phase,
                    channel: d.channel,
                    seg_q: vec![s0; n_segs],
                    seg_v: vec![0.0; n_segs],
                    seg_f: vec![0.0; n_segs],
                    seg_mass: 1.0,
                    seg_inv_mass: 1.0,
                    k_cam: 1.0,
                    k_link: 0.0,
                    f_cam_normal: 0.0,
                    tan_alpha: 0.0,
                    cam_r_eff: (cam.base_radius_strokes.max(0.05) + s0).max(0.05),
                    ds_dtheta: 0.0,
                    stuck: false,
                    wedged: false,
                });
                bar_sum_k.push(0.0);
                bar_sum_rod_ax_k.push(0.0);
                bar_rod_counts.push(0);
                bar_coord_min.push(spatial_coord);
                bar_coord_max.push(spatial_coord);
                self.clock_bars.len() - 1
            };
            bar_sum_k[idx] += d.stiffness.max(0.0);
            bar_sum_rod_ax_k[idx] += self
                .scale
                .stiffness_to_reduced(rod_spec.axial_stiffness_npm)
                .clamp(20.0, 2_000.0);
            bar_rod_counts[idx] += 1;
            bar_coord_min[idx] = bar_coord_min[idx].min(spatial_coord);
            bar_coord_max[idx] = bar_coord_max[idx].max(spatial_coord);
            d.bar_idx = Some(idx);
        }

        // Assign each driven rod to its spatial axial bus finite element `0..n_segs`.
        if n_segs > 1 {
            for (d_i, d) in self.drives.iter_mut().enumerate() {
                if let Some(bi) = d.bar_idx {
                    let span = bar_coord_max[bi] - bar_coord_min[bi];
                    let u_dist = if span > 1.0e-3 {
                        ((drive_coords[d_i] - bar_coord_min[bi]) / span).clamp(0.0, 1.0)
                    } else {
                        // Single-rod or co-located comb sits at the far end of the elastic rail so
                        // end-to-end acoustic wave propagation is directly exercised.
                        1.0
                    };
                    d.bar_seg = ((u_dist * (n_segs as f64)).floor() as usize).min(n_segs - 1);
                }
            }
        }

        let t_rise = match self.clock.topology {
            crate::clock::ClockTopology::Retractile { num_phases } => {
                self.clock.period_reduced / ((2 * num_phases.max(1) + 2) as f64)
            }
            crate::clock::ClockTopology::FourPhasePipelined => 0.18 * self.clock.period_reduced,
            crate::clock::ClockTopology::ReversiblePipelined => 0.125 * self.clock.period_reduced,
        }
        .max(1.0e-6);

        let mut max_omega = 0.0_f64;
        let mut max_transit_ratio = 0.0_f64;
        for (bi, bar) in self.clock_bars.iter_mut().enumerate() {
            let sum_k = bar_sum_k[bi];
            let (total_mass, k_cam) = cam.effective_bar_mass_and_stiffness(sum_k);
            let seg_mass = (total_mass / (n_segs as f64)).max(1.0e-4);
            bar.seg_mass = seg_mass;
            bar.seg_inv_mass = 1.0 / seg_mass;
            bar.k_cam = k_cam;

            if n_segs > 1 {
                let load_scale = (sum_k / CamFollowerSpec::REF_BAR_LOAD_STIFFNESS).max(1.0);
                let mean_rod_ax_k = (bar_sum_rod_ax_k[bi] / (bar_rod_counts[bi].max(1) as f64))
                    .clamp(20.0, 2_000.0);
                let l_bus = (bar_coord_max[bi] - bar_coord_min[bi]).max(8.0);
                // Continuum EA / L_bus scaled by cross-sectional comb area (`load_scale`) & user scale.
                let k_bus = (mean_rod_ax_k * (8.0 / l_bus) * load_scale * axial_scale).max(0.5);
                bar.k_link = k_bus * ((n_segs - 1) as f64);
                let omega_bus = 2.0 * (bar.k_link / seg_mass).sqrt();
                max_omega = max_omega.max(omega_bus);
                let tau_wave = (total_mass / k_bus).sqrt();
                max_transit_ratio = max_transit_ratio.max(tau_wave / t_rise);
            } else {
                bar.k_link = 0.0;
            }
            max_omega = max_omega.max((k_cam / seg_mass).sqrt());
        }
        if max_omega * self.dt > 0.10 {
            self.clock_train_substeps =
                ((max_omega * self.dt) / 0.08).ceil().clamp(1.0, 64.0) as u32;
        }

        self.clock_train_diag.active = true;
        self.clock_train_diag.bus_segments = n_segs;
        self.clock_train_diag.acoustic_transit_ratio = max_transit_ratio;
        self.rebuild_thermostat_cache();
    }

    fn rebuild_thermostat_cache(&mut self) {
        let n = self.seg_mass.len();
        self.seg_ou_c.resize(n, 1.0);
        self.seg_ou_sigma.resize(n, 0.0);
        let ou_params = match self.regime {
            Regime::Nanoscale { temp_k, drag_kgps } => Some((temp_k, drag_kgps)),
            Regime::MemsFlexure {
                temp_k,
                squeeze_drag_kgps,
                ..
            } => Some((temp_k, squeeze_drag_kgps)),
            Regime::Macro { .. } => None,
        };
        let dt_eff = self.dt / f64::from(self.clock_train_substeps.max(1));
        if let Some((temp_k, drag_kgps)) = ou_params {
            let drag_red = self.scale.damping_to_reduced(drag_kgps).max(0.0);
            let kt_red = if temp_k > 0.0 {
                self.scale.kt_reduced(temp_k)
            } else {
                0.0
            };
            for i in 0..n {
                let m = self.seg_mass[i];
                let seg_count = self.rods[self.seg_rod[i]].seg_count as f64;
                let gamma_seg = drag_red / seg_count;
                let c = if drag_red > 0.0 {
                    (-gamma_seg * dt_eff / m).exp()
                } else {
                    1.0
                };
                let sigma = if drag_red > 0.0 && kt_red > 0.0 {
                    ((1.0 - c * c).max(0.0) * kt_red / m).sqrt()
                } else {
                    0.0
                };
                self.seg_ou_c[i] = c;
                self.seg_ou_sigma[i] = sigma;
            }
        }
        let (temp_k, conservative) = self.regime_temp_and_conservative();
        if let Some(hex) = &mut self.hexapod {
            hex.rebuild_thermostat(self.scale, dt_eff, temp_k, conservative);
        }
        for mech in &mut self.mechanisms {
            mech.rebuild_thermostat(self.scale, dt_eff, temp_k, conservative);
        }
    }

    const fn regime_temp_and_conservative(&self) -> (f64, bool) {
        match self.regime {
            Regime::Nanoscale { temp_k, drag_kgps } => (temp_k, drag_kgps <= 0.0 && temp_k <= 0.0),
            Regime::MemsFlexure {
                temp_k,
                squeeze_drag_kgps,
                ..
            } => (temp_k, squeeze_drag_kgps <= 0.0 && temp_k <= 0.0),
            Regime::Macro { .. } => (0.0, false),
        }
    }

    fn compute_actuator_kinetic(&self) -> f64 {
        let hex_k = self
            .hexapod
            .as_ref()
            .map_or(0.0, HexapodRuntime::kinetic_energy);
        let mech_k: f64 = self
            .mechanisms
            .iter()
            .map(MechanismRuntime::kinetic_energy)
            .sum();
        hex_k + mech_k
    }

    /// Returns `true` if any coupled external mechanisms (`SortingRotor`, `LinearValve`,
    /// `ArticulatedArm`, `CustomVisualRig`) are attached to this simulation.
    #[must_use]
    pub fn has_mechanisms(&self) -> bool {
        !self.mechanisms.is_empty()
    }

    /// Returns `true` when either the 6-DOF hexapod actuator or any coupled external mechanism
    /// is active (requiring CPU coupled BAOAB integration).
    #[must_use]
    pub fn has_coupled_actuators(&self) -> bool {
        self.hexapod.is_some() || !self.mechanisms.is_empty()
    }

    /// Returns `true` when any CPU-only physics subsystem (hexapod actuator, external
    /// mechanisms, multi-segment `PhysicalCamElastic` bus wave solver, or a lumped clock train
    /// exceeding [`CamFollowerSpec::MAX_GPU_CLOCK_BARS`]) is active.
    #[must_use]
    pub fn requires_cpu_solver(&self) -> bool {
        self.has_coupled_actuators()
            || self.clock.train_mode.is_elastic()
            || self.clock_bars.len() > CamFollowerSpec::MAX_GPU_CLOCK_BARS
    }

    /// Returns live solved snapshots of all coupled external nanomechanical assemblies.
    #[must_use]
    pub fn mechanism_snapshots(&self) -> Vec<MechanismSnapshot> {
        if self.mechanisms.is_empty() {
            return Vec::new();
        }
        let hex_snap = self.hexapod_snapshot();
        let rod_q = |rod_idx: usize| {
            self.rods
                .get(rod_idx)
                .and_then(|r| self.q.get(r.seg_start).copied())
                .unwrap_or(0.0)
        };
        self.mechanisms
            .iter()
            .map(|m| m.snapshot(&self.spec, &rod_q, &self.mechanisms, hex_snap.as_ref()))
            .collect()
    }

    /// Enables the coupled overhead XY gantry + 6-DOF diamondoid Stewart Platform hexapod
    /// actuator, converting `RodRole::Input` rods from invisible `ConstantTarget` springs into
    /// physical bistable holding detents toggled exclusively via steric contact.
    pub fn enable_hexapod_actuator(&mut self, hex_spec: HexapodSpec) {
        if self.hexapod.is_some() {
            self.disable_hexapod_actuator();
        }

        let u_before = self.energy.potential();
        let temp_k = self.regime.temperature_k();
        let conservative = matches!(
            self.regime,
            Regime::Nanoscale {
                temp_k,
                drag_kgps
            } if temp_k <= 0.0 && drag_kgps <= 0.0
        ) || matches!(
            self.regime,
            Regime::MemsFlexure {
                temp_k,
                squeeze_drag_kgps,
                ..
            } if temp_k <= 0.0 && squeeze_drag_kgps <= 0.0
        );

        let latch_barrier_red = self
            .scale
            .energy_to_reduced(hex_spec.effective_latch_detent_j(self.scale, temp_k));

        self.saved_input_drives.clear();
        self.saved_input_detents.clear();

        for (rod_idx, rod_spec) in self.spec.rods.iter().enumerate() {
            if rod_spec.role != RodRole::Input {
                continue;
            }
            let Some(compiled) = self.rods.get_mut(rod_idx) else {
                continue;
            };
            let lo = compiled.seg_start;
            let hi = lo + compiled.seg_count;
            let target_seg_barrier = latch_barrier_red / (compiled.seg_count.max(1) as f64);
            if compiled.detent_barrier_seg < target_seg_barrier {
                self.saved_input_detents
                    .push((rod_idx, compiled.detent_barrier_seg));
                compiled.detent_barrier_seg = target_seg_barrier;
            }
            for (d_idx, drv) in self.drives.iter_mut().enumerate() {
                if drv.kind == DriveKind::ConstantTarget
                    && drv.seg_idx >= lo
                    && drv.seg_idx < hi
                    && drv.stiffness > 0.0
                {
                    self.saved_input_drives.push((d_idx, drv.stiffness));
                    drv.stiffness = 0.0;
                }
            }
        }

        let runtime = HexapodRuntime::new(
            hex_spec,
            &self.spec,
            self.scale,
            self.dt,
            temp_k,
            conservative,
        );
        self.hexapod = Some(runtime);
        self.evaluate_forces_and_potentials(self.time);
        self.energy.actuator_kinetic = self
            .hexapod
            .as_ref()
            .map_or(0.0, HexapodRuntime::kinetic_energy);
        let u_after = self.energy.potential();
        self.energy.external_drive_work += u_after - u_before;
    }

    /// Enables the coupled 6-DOF hexapod actuator with geometry auto-fitted to the active circuit.
    pub fn enable_auto_hexapod(&mut self) {
        let hex = HexapodSpec::auto_fit_for_circuit(&self.spec);
        self.enable_hexapod_actuator(hex);
    }

    /// Disables the coupled hexapod actuator and restores direct `ConstantTarget` springs snapped
    /// to each input rod's currently latched state.
    pub fn disable_hexapod_actuator(&mut self) {
        if self.hexapod.is_none() {
            return;
        }
        let u_before = self.energy.potential();
        let k_act_before = self.energy.actuator_kinetic;
        self.hexapod = None;

        for (rod_idx, orig_detent) in self.saved_input_detents.drain(..) {
            if let Some(compiled) = self.rods.get_mut(rod_idx) {
                compiled.detent_barrier_seg = orig_detent;
            }
        }
        for (d_idx, orig_stiff) in self.saved_input_drives.drain(..) {
            if let Some(drv) = self.drives.get_mut(d_idx) {
                let latched = if self.q.get(drv.seg_idx).copied().unwrap_or(0.0) >= 0.5 {
                    1.0
                } else {
                    0.0
                };
                drv.constant_target = latched;
                drv.stiffness = orig_stiff;
            }
        }

        self.energy.actuator_kinetic = 0.0;
        self.energy.u_actuator = 0.0;
        self.evaluate_forces_and_potentials(self.time);
        let u_after = self.energy.potential();
        self.energy.external_drive_work += (u_after - u_before) - k_act_before;
    }

    /// Returns `true` when the coupled 6-DOF Stewart hexapod actuator is enabled.
    #[must_use]
    pub const fn has_hexapod_actuator(&self) -> bool {
        self.hexapod.is_some()
    }

    /// Returns `true` when the hexapod is actively moving or has queued rod toggle commands.
    #[must_use]
    pub fn hexapod_is_busy(&self) -> bool {
        self.hexapod.as_ref().is_some_and(HexapodRuntime::is_busy)
    }

    /// Returns a live solved 6-DOF Stewart IK and force snapshot of the coupled hexapod actuator.
    #[must_use]
    pub fn hexapod_snapshot(&self) -> Option<HexapodSnapshot> {
        self.hexapod.as_ref().map(|h| h.snapshot(self.scale))
    }

    /// Queues a physical steric rod-toggle move on the coupled hexapod actuator.
    ///
    /// If the hexapod actuator is not enabled, falls back to [`Self::set_constant_input`].
    pub fn queue_hexapod_rod_toggle(&mut self, rod: usize, target_q: f64) {
        if let Some(hex) = &mut self.hexapod {
            hex.queue_toggle(rod, target_q);
        } else {
            self.set_constant_input(rod, target_q);
        }
    }

    /// Clears pending queued rod toggles on the hexapod actuator (any in-progress stroke retracts cleanly).
    pub fn clear_hexapod_queue(&mut self) {
        if let Some(hex) = &mut self.hexapod {
            hex.clear_queue();
        }
    }

    /// Configures trace recording ring-buffer capacity and step stride.
    pub fn set_trace_recording(&mut self, capacity: usize, stride: u64) {
        self.trace_capacity = capacity;
        self.trace_stride = stride.max(1);
        while self.trace.len() > self.trace_capacity {
            self.trace.pop_front();
        }
    }

    /// Returns the underlying circuit specification.
    #[must_use]
    pub fn spec(&self) -> &CircuitSpec {
        &self.spec
    }

    /// Returns the active [`UnitScale`].
    #[must_use]
    pub const fn scale(&self) -> UnitScale {
        self.scale
    }

    /// Returns the active dissipation [`Regime`].
    #[must_use]
    pub const fn regime(&self) -> Regime {
        self.regime
    }

    /// Updates the dissipation regime live (e.g. toggling temperature or friction).
    pub fn set_regime(&mut self, regime: Regime) {
        self.regime = regime;
        self.rebuild_thermostat_cache();
    }

    /// Returns the active [`ClockSchedule`].
    #[must_use]
    pub const fn clock(&self) -> ClockSchedule {
        self.clock
    }

    /// Updates the clock period in reduced time units live.
    pub fn set_clock_period_reduced(&mut self, period_reduced: f64) {
        self.clock.period_reduced = period_reduced.max(1.0e-6);
    }

    /// Returns `true` when Level-2 physical cam-follower clock-train dynamics (`Lumped` or `Elastic`) are active.
    #[must_use]
    pub fn is_physical_clock_train(&self) -> bool {
        self.clock.train_mode.is_physical() && !self.clock_bars.is_empty()
    }

    /// Switches the opt-in Level-2 clock-train physics mode live (e.g. toggling between
    /// [`ClockTrainPhysicsMode::IdealSpring`] and [`ClockTrainPhysicsMode::PhysicalCamLumped`]),
    /// seating physical clock bars at the current cam lift and re-closing First-Law accounting.
    pub fn set_clock_train_mode(&mut self, mode: ClockTrainPhysicsMode) {
        self.clock.train_mode = mode;
        self.spec.clock.train_mode = mode;
        self.rebuild_clock_bars_at_current_phase();
        self.evaluate_forces_and_potentials(self.time);
        self.energy.clock_bar_kinetic = self.compute_clock_bar_kinetic();
        let res = self.energy.first_law_residual();
        self.energy.initial_mechanical += res;
    }

    /// Live runtime diagnostics for opt-in Level-2 physical clock-train simulation.
    #[must_use]
    pub const fn clock_train_diagnostics(&self) -> ClockTrainDiagnostics {
        self.clock_train_diag
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn clock_train_substeps(&self) -> u32 {
        self.clock_train_substeps
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn clock_bar_init_states(&self) -> Vec<ClockBarInitState> {
        self.clock_bars
            .iter()
            .map(|b| ClockBarInitState {
                phase: b.phase,
                channel: b.channel,
                q: b.seg_q.first().copied().unwrap_or(0.0),
                v: b.seg_v.first().copied().unwrap_or(0.0),
                f_cons: b.seg_f.first().copied().unwrap_or(0.0),
                mass: b.seg_mass,
                inv_mass: b.seg_inv_mass,
                k_cam: b.k_cam,
                f_cam_normal: b.f_cam_normal,
                tan_alpha: b.tan_alpha,
                cam_r_eff: b.cam_r_eff,
                ds_dtheta: b.ds_dtheta,
            })
            .collect()
    }

    /// Returns live simulated physical clock-bus rail displacements `0..8` (in stroke units) when
    /// Level-2 physical cam-follower mode is active, or `None` in `IdealSpring` mode.
    #[must_use]
    pub fn clock_bar_displacements(&self) -> Option<[f32; 8]> {
        if !self.is_physical_clock_train() {
            return None;
        }
        let u_now = self.current_cycle_fraction(self.time);
        let n = self.clock.num_phases().clamp(1, 8);
        let mut out = [0.0_f32; 8];
        for (p, slot) in out.iter_mut().enumerate().take(n) {
            if let Some(main_bar) = self
                .clock_bars
                .iter()
                .find(|b| b.phase == p && b.channel == ClockChannel::Main)
            {
                *slot = main_bar.mean_q() as f32;
            } else {
                // FourPhasePipelined uses distinct Push & Reset comb bars: map their physical lag
                // directly onto the phase's Main rail displacement so wedging/backlash is visible.
                let c_main = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::Main, u_now)
                    .0;
                let mut eff = c_main;
                if let Some(push_bar) = self
                    .clock_bars
                    .iter()
                    .find(|b| b.phase == p && b.channel == ClockChannel::Push)
                {
                    let s_push = self
                        .clock
                        .value_and_deriv_at_cycle_fraction(p, ClockChannel::Push, u_now)
                        .0;
                    eff -= (s_push - push_bar.mean_q()).max(0.0);
                }
                if let Some(reset_bar) = self
                    .clock_bars
                    .iter()
                    .find(|b| b.phase == p && b.channel == ClockChannel::Reset)
                {
                    let s_reset = self
                        .clock
                        .value_and_deriv_at_cycle_fraction(p, ClockChannel::Reset, u_now)
                        .0;
                    eff += (s_reset - reset_bar.mean_q()).max(0.0);
                }
                *slot = eff.clamp(-0.1, 1.1) as f32;
            }
        }
        Some(out)
    }

    /// Updates the target displacement of any [`DriveKind::ConstantTarget`] drive on `rod`,
    /// crediting the exact step-change spring work to `cumulative_clock_work` so First-Law
    /// energy accounting remains exact across live interactive input toggles.
    pub fn set_constant_input(&mut self, rod: usize, target: f64) {
        let Some(compiled) = self.rods.get(rod) else {
            return;
        };
        let lo = compiled.seg_start;
        let hi = lo + compiled.seg_count;
        let u_before = self.evaluate_clock_energy_only(self.time);
        for d in &mut self.drives {
            if d.kind == DriveKind::ConstantTarget && d.seg_idx >= lo && d.seg_idx < hi {
                d.constant_target = target;
            }
        }
        let u_after = self.evaluate_clock_energy_only(self.time);
        self.energy.cumulative_clock_work += u_after - u_before;
        self.evaluate_forces_and_potentials(self.time);
    }

    /// Resets cumulative clock work, dissipation, and flywheel recycling counters to start a fresh
    /// measurement window.
    pub fn reset_energy_counters(&mut self) {
        self.energy.kinetic = self.compute_kinetic();
        self.energy.flywheel_kinetic = 0.5 * self.fw_inertia_red * self.fw_omega * self.fw_omega;
        self.energy.actuator_kinetic = self.compute_actuator_kinetic();
        self.energy.clock_bar_kinetic = self.compute_clock_bar_kinetic();
        self.energy.initial_mechanical = self.energy.mechanical();
        self.energy.cumulative_clock_work = 0.0;
        self.energy.cumulative_dissipation = 0.0;
        self.energy.flywheel_bearing_loss = 0.0;
        self.energy.clock_train_dissipation = 0.0;
        self.energy.external_drive_work = 0.0;
        self.energy.flywheel_energy_injected = 0.0;
        self.energy.flywheel_energy_returned = 0.0;
        self.fw_omega_min = self.fw_omega;
        self.fw_omega_max = self.fw_omega;
        let active = self.clock_train_diag.active;
        self.clock_train_diag = ClockTrainDiagnostics {
            active,
            ..ClockTrainDiagnostics::default()
        };
    }

    /// Returns the coupled resonant flywheel state `(theta_rad, omega_red)`, or `None` in
    /// [`ClockDriveMode::Kinematic`] mode.
    #[must_use]
    pub const fn flywheel_state(&self) -> Option<(f64, f64)> {
        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => None,
            ClockDriveMode::ResonantFlywheel { .. } => Some((self.fw_theta, self.fw_omega)),
        }
    }

    /// Returns peak-to-peak fractional angular velocity ripple `|(max - min) / target_omega|`
    /// since initialization or the last [`Self::reset_energy_counters`] call.
    #[must_use]
    pub fn flywheel_omega_ripple(&self) -> Option<f64> {
        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => None,
            ClockDriveMode::ResonantFlywheel { target_omega, .. } => {
                Some((self.fw_omega_max - self.fw_omega_min).abs() / target_omega.abs().max(1e-12))
            }
        }
    }

    /// Current conservative reaction torque `tau_load = -dU/dtheta` on the resonant flywheel (`0.0` in Kinematic mode).
    #[must_use]
    pub const fn flywheel_torque_reduced(&self) -> f64 {
        self.fw_tau_cons
    }

    /// Current active clock phase angle in degrees `[0, 360)` (uses flywheel angle when active).
    #[must_use]
    pub fn current_phase_degrees(&self) -> f64 {
        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => self
                .clock
                .phase_degrees(self.time + self.clock_phase_offset),
            ClockDriveMode::ResonantFlywheel { .. } => {
                (self.fw_theta / TAU).rem_euclid(1.0) * 360.0
            }
        }
    }

    /// Engages or updates a compliant tactile virtual-spring handle pulling `rod` toward `target_q`.
    ///
    /// Unlike teleporting displacement, the handle exerts a physical spring force
    /// $F = k_{\text{poke}}(q_{\text{target}} - q)$ so steric interlocks genuinely block, deflect,
    /// and transmit Newton's 3rd-law reaction loads to neighboring rods while keeping First-Law
    /// energy accounting closed.
    pub fn set_poke_handle(&mut self, rod: usize, target_q: f64, stiffness_npm: f64) {
        if rod >= self.rods.len() || !target_q.is_finite() || !stiffness_npm.is_finite() {
            return;
        }
        let clamped_q = target_q.clamp(-0.12, 1.12);
        let k_red = self.scale.stiffness_to_reduced(stiffness_npm.max(0.0));
        let u_before = self.poke_potential_energy();
        self.poke_handle = Some(PokeHandle {
            rod,
            target_q: clamped_q,
            stiffness_reduced: k_red,
        });
        let u_after = self.poke_potential_energy();
        self.energy.external_drive_work += u_after - u_before;
        self.evaluate_forces_and_potentials(self.time);
    }

    /// Releases any active tactile [`PokeHandle`], updating external work cleanly.
    pub fn clear_poke_handle(&mut self) {
        if self.poke_handle.is_none() {
            return;
        }
        let u_before = self.poke_potential_energy();
        self.poke_handle = None;
        self.energy.external_drive_work -= u_before;
        self.evaluate_forces_and_potentials(self.time);
    }

    /// Returns the active tactile [`PokeHandle`], if any.
    #[must_use]
    pub const fn poke_handle(&self) -> Option<PokeHandle> {
        self.poke_handle
    }

    /// Returns live tactile force & blocking telemetry for the currently grabbed rod.
    #[must_use]
    pub fn poke_readout(&self) -> Option<PokeReadout> {
        let poke = self.poke_handle?;
        let snap = self.rod_snapshot(poke.rod)?;
        let diff = poke.target_q - snap.q;
        let poke_force_red = poke.stiffness_reduced * diff;
        let steric_force_red = snap.steric_force;
        Some(PokeReadout {
            rod: poke.rod,
            target_q: poke.target_q,
            actual_q: snap.q,
            poke_force_si: self.scale.force_to_si(poke_force_red),
            steric_force_si: self.scale.force_to_si(steric_force_red),
            blocked: diff.abs() > 0.08 && steric_force_red > 0.15,
        })
    }

    /// Manually cranks the clock camshaft forward (`delta_turns > 0`) or backward
    /// (`delta_turns < 0`) by `delta_turns` full clock cycles while integrating real forward-time
    /// dissipative physics so interlocks engage, slide, and wedge honestly in both directions.
    pub fn step_crank_turns(&mut self, delta_turns: f64) {
        if !delta_turns.is_finite() || delta_turns.abs() < 1.0e-7 {
            return;
        }
        let clamped_turns = delta_turns.clamp(-0.5, 0.5);
        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => {
                let period = self.clock.period_reduced.max(1.0);
                let delta_phase_t = clamped_turns * period;
                let substeps = ((delta_phase_t.abs() / self.dt).ceil() as u64).clamp(2, 180);
                let per_step_phase = delta_phase_t / (substeps as f64);
                let track_trace = self.trace_capacity > 0;
                for s in 0..substeps {
                    let is_last = s + 1 == substeps;
                    let need_trace =
                        track_trace && (self.step_count + 1).is_multiple_of(self.trace_stride);
                    self.step_kinematic_with_phase_delta(per_step_phase, is_last || need_trace);
                }
            }
            ClockDriveMode::ResonantFlywheel { .. } => {
                let substeps = ((clamped_turns.abs() * 240.0).ceil() as u64).clamp(4, 120);
                let dtheta = clamped_turns * TAU / (substeps as f64);
                let track_trace = self.trace_capacity > 0;
                for s in 0..substeps {
                    let u_prev = self.evaluate_clock_energy_only(self.time);
                    self.fw_theta += dtheta;
                    let u_next = self.evaluate_clock_energy_only(self.time);
                    self.energy.external_drive_work += u_next - u_prev;
                    let is_last = s + 1 == substeps;
                    let need_trace =
                        track_trace && (self.step_count + 1).is_multiple_of(self.trace_stride);
                    self.step_inner(is_last || need_trace);
                }
            }
        }
    }

    fn poke_potential_energy(&self) -> f64 {
        let Some(poke) = self.poke_handle else {
            return 0.0;
        };
        let Some(r) = self.rods.get(poke.rod) else {
            return 0.0;
        };
        let k_seg = poke.stiffness_reduced / (r.seg_count.max(1) as f64);
        let mut u = 0.0;
        for &qi in self.q.iter().skip(r.seg_start).take(r.seg_count) {
            let diff = qi - poke.target_q;
            u += 0.5 * k_seg * diff * diff;
        }
        u
    }

    fn step_kinematic_with_phase_delta(&mut self, delta_phase_t: f64, record_telemetry: bool) {
        let dt = self.dt;
        let half_dt = 0.5 * dt;
        let n = self.q.len();

        for i in 0..n {
            self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
            self.q[i] += half_dt * self.v[i];
        }
        if let Some(hex) = &mut self.hexapod {
            for a in 0..3 {
                hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
                hex.tip_pos[a] += half_dt * hex.tip_vel[a];
            }
        }
        for mech in &mut self.mechanisms {
            mech.step_b_a1(half_dt);
        }
        self.step_clock_bars_b_a1(half_dt);

        let dq_step = self.apply_o_step(dt, record_telemetry);
        self.energy.cumulative_dissipation += dq_step;
        let angle_deg = self
            .clock
            .cycle_fraction(self.time + self.clock_phase_offset)
            * 360.0;
        let dq_cam = self.apply_clock_bar_o_step(dt, angle_deg);
        self.energy.clock_train_dissipation += dq_cam;

        let t_eff_prev = self.time + self.clock_phase_offset;
        let t_eff_next = t_eff_prev + delta_phase_t;
        let clk_prev = self.sample_clock_table_at_u(self.clock.cycle_fraction(t_eff_prev));
        let clk_next = self.sample_clock_table_at_u(self.clock.cycle_fraction(t_eff_next));
        self.energy.cumulative_clock_work += self.clock_work_delta(&clk_prev, &clk_next);
        self.advance_hexapod_command_midpoint(dt);
        self.step_mechanisms_midpoint(dt);
        self.time += dt;
        self.clock_phase_offset += delta_phase_t - dt;

        for i in 0..n {
            self.q[i] += half_dt * self.v[i];
        }
        if let Some(hex) = &mut self.hexapod {
            for a in 0..3 {
                hex.tip_pos[a] += half_dt * hex.tip_vel[a];
            }
        }
        for mech in &mut self.mechanisms {
            mech.step_a2(half_dt);
        }
        self.step_clock_bars_a2(half_dt);

        self.evaluate_forces_with_clock(&clk_next, record_telemetry, false);
        for i in 0..n {
            self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
        }
        if let Some(hex) = &mut self.hexapod {
            for a in 0..3 {
                hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
            }
        }
        for mech in &mut self.mechanisms {
            mech.step_b2(half_dt);
        }
        self.step_clock_bars_b2(half_dt);
        self.energy.actuator_kinetic = self.compute_actuator_kinetic();
        self.energy.clock_bar_kinetic = self.compute_clock_bar_kinetic();
        self.step_count += 1;
        if record_telemetry {
            self.energy.kinetic = self.compute_kinetic();
            if self.trace_capacity > 0 && self.step_count.is_multiple_of(self.trace_stride) {
                self.record_trace_frame();
            }
        }
    }

    /// Sets initial velocity for a rod (primarily for deterministic physics benchmarks).
    pub fn set_rod_velocity(&mut self, rod: usize, velocity_reduced: f64) {
        if let Some(r) = self.rods.get(rod) {
            for s in r.seg_start..(r.seg_start + r.seg_count) {
                if let Some(vs) = self.v.get_mut(s) {
                    *vs = velocity_reduced;
                }
            }
            self.energy.kinetic = self.compute_kinetic();
            self.energy.initial_mechanical = self.energy.mechanical();
        }
    }

    /// Fault-injection harness primitive: instantaneously flips `rod`'s displacement `q -> 1.0 - q`
    /// to simulate a rare catastrophic thermal escape / bit flip mid-computation.
    ///
    /// Intentionally does **not** alter `cumulative_clock_work`, so any resulting steric collision
    /// or First-Law energy residual spike is observable by fault-detection and recovery tests.
    pub fn inject_thermal_bit_flip(&mut self, rod: usize) {
        if let Some(r) = self.rods.get(rod) {
            for s in r.seg_start..(r.seg_start + r.seg_count) {
                if let Some(qs) = self.q.get_mut(s) {
                    *qs = (1.0 - *qs).clamp(r.travel_min, r.travel_max);
                }
            }
            self.evaluate_forces_and_potentials(self.time);
        }
    }

    /// Executes a periodic Entropy-Scrub / Cooling Checkpoint across `groups` at bath temperature
    /// `temp_k` (`REVERSIBLE_COMPUTING_PLAN.md §5`, Phase 2 P2).
    ///
    /// Detects broken dual-rail complements or TMR replica disagreements, restores corrupted rods
    /// back to their majority/parity target with damped velocity, clears steric jam contacts,
    /// accounts for the Landauer syndrome-erasure cooling floor (`kT ln 2` per syndrome bit) plus
    /// absorbed fault strain energy in [`EnergyTelemetry::entropy_scrub_dissipation`], and
    /// re-closes First-Law energy accounting cleanly for subsequent cycles.
    pub fn scrub_entropy_checkpoint(&mut self, groups: &[ScrubGroup], temp_k: f64) -> ScrubReport {
        let (restorations, checked_bits, faults_detected, bits_healed, unrecoverable_faults) =
            evaluate_scrub_plan(self, groups);

        let e_mech_before = self.energy.mechanical();
        let mut rods_restored = 0usize;

        for &(rod_idx, target_q) in &restorations {
            if let Some(r) = self.rods.get(rod_idx) {
                let clamped = target_q.clamp(r.travel_min, r.travel_max);
                for s in r.seg_start..(r.seg_start + r.seg_count) {
                    if let Some(qs) = self.q.get_mut(s) {
                        *qs = clamped;
                    }
                    if let Some(vs) = self.v.get_mut(s) {
                        *vs = 0.0;
                    }
                }
                rods_restored += 1;
            }
        }

        let mut strain_dumped_red = 0.0;
        if rods_restored > 0 {
            self.energy.kinetic = self.compute_kinetic();
            self.evaluate_forces_and_potentials(self.time);
            let e_mech_after = self.energy.mechanical();
            strain_dumped_red = (e_mech_before - e_mech_after).max(0.0);
            // Re-close First-Law accounting around the dissipative cooling clamp & prior fault jump
            // so subsequent reversible cycles remain audited against `< 1e-4` energy residual.
            let res = self.energy.first_law_residual();
            self.energy.initial_mechanical += res;
        }

        let landauer_syndrome_kt = syndrome_landauer_kt(groups.len(), bits_healed);
        let landauer_red = kt_to_reduced(self, landauer_syndrome_kt, temp_k);
        let strain_dumped_kt = self.scale.energy_in_kt(strain_dumped_red, temp_k.max(1.0));
        self.energy.entropy_scrub_dissipation += landauer_red + strain_dumped_red;

        ScrubReport {
            checked_bits,
            faults_detected,
            bits_healed,
            rods_restored,
            unrecoverable_faults,
            landauer_syndrome_kt,
            strain_dumped_kt,
            total_scrub_kt: landauer_syndrome_kt + strain_dumped_kt,
        }
    }

    /// Current reduced simulation time `t`.
    #[must_use]
    pub const fn time_reduced(&self) -> f64 {
        self.time
    }

    /// Current SI simulation time in seconds.
    #[must_use]
    pub fn time_si(&self) -> f64 {
        self.scale.time_to_si(self.time)
    }

    /// Total integration steps executed.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Current integrator timestep in reduced units.
    #[must_use]
    pub const fn dt_reduced(&self) -> f64 {
        self.dt
    }

    /// Current energy telemetry snapshot in reduced units.
    #[must_use]
    pub const fn energy(&self) -> EnergyTelemetry {
        self.energy
    }

    /// Currently active steric contacts (for 3D diagnostic glyphs & jam detection).
    #[must_use]
    pub fn active_contacts(&self) -> &[ActiveContact] {
        &self.active_contacts
    }

    /// Recorded trace frames (oldest to newest).
    #[must_use]
    pub fn trace(&self) -> &VecDeque<TraceFrame> {
        &self.trace
    }

    /// Returns the number of static CSR interlock adjacency entries (`2 * interlocks.len()`).
    #[must_use]
    pub fn csr_adjacency_len(&self) -> usize {
        self.csr_interlocks.len()
    }

    /// Raw segment displacements in stroke units (for GPU upload).
    #[must_use]
    pub fn segment_displacements(&self) -> &[f64] {
        &self.q
    }

    /// Raw segment velocities in reduced `L0 / T0` (for GPU initialization & oracle checks).
    #[must_use]
    pub fn segment_velocities(&self) -> &[f64] {
        &self.v
    }

    /// Raw conservative segment forces in reduced units (for exact step-0 GPU initialization).
    #[must_use]
    pub fn segment_forces(&self) -> &[f64] {
        &self.f_cons
    }

    /// Returns a snapshot of `rod`'s state.
    #[must_use]
    pub fn rod_snapshot(&self, rod: usize) -> Option<RodSnapshot> {
        let r = self.rods.get(rod)?;
        let n = r.seg_count as f64;
        let mut q_sum = 0.0;
        let mut v_sum = 0.0;
        let mut max_steric = 0.0_f64;
        let mut diss_sum = 0.0;
        let mut max_strain = 0.0_f64;

        for idx in 0..r.seg_count {
            let s = r.seg_start + idx;
            let qs = self.q.get(s).copied().unwrap_or(0.0);
            let vs = self.v.get(s).copied().unwrap_or(0.0);
            q_sum += qs;
            v_sum += vs;
            max_steric = max_steric.max(self.seg_steric_force.get(s).copied().unwrap_or(0.0));
            diss_sum += self.seg_diss_step.get(s).copied().unwrap_or(0.0);
            if idx + 1 < r.seg_count {
                let q_next = self.q.get(s + 1).copied().unwrap_or(qs);
                max_strain = max_strain.max((q_next - qs).abs());
            }
        }

        let q_mean = q_sum / n;
        let logic_level = if q_mean < 0.25 {
            Some(false)
        } else if q_mean > 0.75 {
            Some(true)
        } else {
            None
        };

        Some(RodSnapshot {
            q: q_mean,
            v: v_sum / n,
            axial_strain: max_strain,
            steric_force: max_steric,
            dissipation_rate: diss_sum / self.dt,
            logic_level,
        })
    }

    /// Advances the simulation by `steps` BAOAB integration steps.
    pub fn step_n(&mut self, steps: u64) {
        if steps == 0 {
            return;
        }
        let track_trace = self.trace_capacity > 0;
        for s in 0..steps {
            let is_last = s + 1 == steps;
            let need_trace = track_trace && (self.step_count + 1).is_multiple_of(self.trace_stride);
            self.step_inner(is_last || need_trace);
        }
    }

    /// Advances the simulation by one BAOAB step of length `self.dt`.
    pub fn step_one(&mut self) {
        self.step_inner(true);
    }

    fn step_inner(&mut self, record_telemetry: bool) {
        let sub = self.clock_train_substeps.max(1);
        if sub == 1 {
            self.step_inner_dt(self.dt, record_telemetry);
        } else {
            let sub_dt = self.dt / f64::from(sub);
            for k in 0..sub {
                self.step_inner_dt(sub_dt, record_telemetry && (k + 1 == sub));
            }
        }
        self.step_count += 1;
        if record_telemetry {
            self.energy.kinetic = self.compute_kinetic();
            self.energy.clock_bar_kinetic = self.compute_clock_bar_kinetic();
            if self.trace_capacity > 0 && self.step_count.is_multiple_of(self.trace_stride) {
                self.record_trace_frame();
            }
        }
    }

    fn step_inner_dt(&mut self, dt: f64, record_telemetry: bool) {
        let half_dt = 0.5 * dt;
        let n = self.q.len();

        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => {
                // 1. B (half kick with conservative forces at t) + A1 (half drift).
                for i in 0..n {
                    self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
                    self.q[i] += half_dt * self.v[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
                        hex.tip_pos[a] += half_dt * hex.tip_vel[a];
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_b_a1(half_dt);
                }
                self.step_clock_bars_b_a1(half_dt);

                // 2. O (exact Ornstein-Uhlenbeck thermostat, macro Coulomb friction, & cam guideway friction).
                let dq_step = self.apply_o_step(dt, record_telemetry);
                self.energy.cumulative_dissipation += dq_step;
                let angle_deg = self
                    .clock
                    .cycle_fraction(self.time + self.clock_phase_offset)
                    * 360.0;
                let dq_cam = self.apply_clock_bar_o_step(dt, angle_deg);
                self.energy.clock_train_dissipation += dq_cam;

                // 3. Exact clock, hexapod, and external mechanism midpoint advance at frozen q_1:
                //    dW = U(q_1, t + dt) - U(q_1, t) guarantees exact First-Law energy balance.
                let t_next = self.time + dt;
                let clk_prev = self.sample_clock_table_at_u(
                    self.clock
                        .cycle_fraction(self.time + self.clock_phase_offset),
                );
                let clk_next = self.sample_clock_table_at_u(
                    self.clock.cycle_fraction(t_next + self.clock_phase_offset),
                );
                self.energy.cumulative_clock_work += self.clock_work_delta(&clk_prev, &clk_next);
                self.advance_hexapod_command_midpoint(dt);
                self.step_mechanisms_midpoint(dt);
                self.time = t_next;

                // 4. A2 (second half drift).
                for i in 0..n {
                    self.q[i] += half_dt * self.v[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_pos[a] += half_dt * hex.tip_vel[a];
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_a2(half_dt);
                }
                self.step_clock_bars_a2(half_dt);

                // 5. Recompute conservative forces at (q_{n+1}, t_{n+1}) and apply second half kick B.
                self.evaluate_forces_with_clock(&clk_next, record_telemetry, false);
                for i in 0..n {
                    self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_b2(half_dt);
                }
                self.step_clock_bars_b2(half_dt);
                self.energy.actuator_kinetic = self.compute_actuator_kinetic();
            }
            ClockDriveMode::ResonantFlywheel {
                quality_factor,
                target_omega,
                drive_torque_limit,
                ..
            } => {
                let i_red = self.fw_inertia_red;
                let inv_i = 1.0 / i_red;

                // 1. Coupled B + A1 for all rods, flywheel rotational DOF, physical clock bars, and hexapod tip.
                for i in 0..n {
                    self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
                    self.q[i] += half_dt * self.v[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
                        hex.tip_pos[a] += half_dt * hex.tip_vel[a];
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_b_a1(half_dt);
                }
                self.step_clock_bars_b_a1(half_dt);
                self.fw_omega += half_dt * self.fw_tau_cons * inv_i;
                self.fw_theta += half_dt * self.fw_omega;

                // 2. Midpoint O-step: rod + hexapod thermostat + clock-bar friction + flywheel Q-factor drag + cam sliding drag + replenishment drive.
                let dq_step = self.apply_o_step(dt, record_telemetry);
                self.energy.cumulative_dissipation += dq_step;
                let angle_deg = (self.fw_theta / TAU).rem_euclid(1.0) * 360.0;
                let dq_cam_bar = self.apply_clock_bar_o_step(dt, angle_deg);

                let w_before = self.fw_omega;
                let q_eff = quality_factor.max(1.0);
                let gamma_fw = i_red * target_omega.abs() / q_eff;
                let c_fw = (-gamma_fw * dt * inv_i).exp();
                let w_damped = w_before * c_fw;
                let dq_bearing = 0.5 * i_red * (w_before * w_before - w_damped * w_damped);

                // Cam-surface Coulomb sliding friction torque opposing flywheel rotation.
                let mut w_after_slide = w_damped;
                let mut dq_cam_slide = 0.0;
                if let Some(cam) = self.clock.train_mode.cam_spec()
                    && cam.cam_mu_kinetic > 0.0
                    && !self.clock_bars.is_empty()
                {
                    let mut tau_slide = 0.0;
                    for bar in &self.clock_bars {
                        tau_slide += cam.cam_mu_kinetic * bar.f_cam_normal.abs() * bar.cam_r_eff;
                    }
                    let dw_slide = (tau_slide * dt * inv_i).min(w_damped.abs());
                    w_after_slide = w_damped - w_damped.signum() * dw_slide;
                    dq_cam_slide =
                        0.5 * i_red * (w_damped * w_damped - w_after_slide * w_after_slide);
                }

                // Low-bandwidth replenishment proportional controller keeps mean speed near target_omega
                // while leaving intra-cycle load ripple physically faithful.
                let kp = 0.02 * i_red * target_omega.abs();
                let tau_drv = (kp * (target_omega - w_after_slide))
                    .clamp(-drive_torque_limit, drive_torque_limit);
                let w_new = w_after_slide + dt * tau_drv * inv_i;
                let dw_ext = 0.5 * i_red * (w_new * w_new - w_after_slide * w_after_slide);

                self.fw_omega = w_new;
                self.energy.flywheel_bearing_loss += dq_bearing;
                self.energy.clock_train_dissipation += dq_cam_bar + dq_cam_slide;
                self.energy.external_drive_work += dw_ext;
                self.advance_hexapod_command_midpoint(dt);
                self.step_mechanisms_midpoint(dt);

                // 3. Coupled A2 (second half drift).
                for i in 0..n {
                    self.q[i] += half_dt * self.v[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_pos[a] += half_dt * hex.tip_vel[a];
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_a2(half_dt);
                }
                self.step_clock_bars_a2(half_dt);
                self.fw_theta += half_dt * self.fw_omega;
                self.time += dt;

                // 4. Recompute conservative rod forces, cam-follower forces & reaction torque at (q_{n+1}, b_{n+1}, theta_{n+1}).
                let tau_prev = self.fw_tau_cons;
                let u_next = (self.fw_theta / TAU).rem_euclid(1.0);
                let clk_next = self.sample_clock_table_at_u(u_next);
                self.evaluate_forces_with_clock(&clk_next, record_telemetry, true);

                // Track elastic/kinetic energy exchanged between flywheel and clock train.
                let de_exchange = -0.5 * (tau_prev + self.fw_tau_cons) * self.fw_omega * dt;
                if de_exchange > 0.0 {
                    self.energy.flywheel_energy_injected += de_exchange;
                } else {
                    self.energy.flywheel_energy_returned += -de_exchange;
                }

                // 5. Coupled second half kick B.
                for i in 0..n {
                    self.v[i] += half_dt * self.f_cons[i] * self.seg_inv_mass[i];
                }
                if let Some(hex) = &mut self.hexapod {
                    for a in 0..3 {
                        hex.tip_vel[a] += half_dt * hex.tip_force[a] * hex.tip_inv_mass;
                    }
                }
                for mech in &mut self.mechanisms {
                    mech.step_b2(half_dt);
                }
                self.step_clock_bars_b2(half_dt);
                self.energy.actuator_kinetic = self.compute_actuator_kinetic();
                self.fw_omega += half_dt * self.fw_tau_cons * inv_i;
                self.fw_omega_min = self.fw_omega_min.min(self.fw_omega);
                self.fw_omega_max = self.fw_omega_max.max(self.fw_omega);
                self.energy.flywheel_kinetic = 0.5 * i_red * self.fw_omega * self.fw_omega;
            }
        }
    }

    fn step_clock_bars_b_a1(&mut self, half_dt: f64) {
        let Some(cam) = self.clock.train_mode.cam_spec() else {
            return;
        };
        for bar in &mut self.clock_bars {
            let f_static = cam.cam_mu_static.max(0.0) * bar.f_cam_normal.abs() * bar.tan_alpha;
            if (bar.stuck || bar.seg_v[0] == 0.0)
                && f_static > 0.0
                && bar.seg_f[0].abs() <= f_static
            {
                bar.stuck = true;
                bar.seg_v[0] = 0.0;
            } else {
                bar.stuck = false;
                bar.seg_v[0] += half_dt * bar.seg_f[0] * bar.seg_inv_mass;
                bar.seg_q[0] += half_dt * bar.seg_v[0];
            }
            for m in 1..bar.seg_q.len() {
                bar.seg_v[m] += half_dt * bar.seg_f[m] * bar.seg_inv_mass;
                bar.seg_q[m] += half_dt * bar.seg_v[m];
            }
        }
    }

    fn step_clock_bars_a2(&mut self, half_dt: f64) {
        for bar in &mut self.clock_bars {
            if !bar.stuck {
                bar.seg_q[0] += half_dt * bar.seg_v[0];
            }
            for m in 1..bar.seg_q.len() {
                bar.seg_q[m] += half_dt * bar.seg_v[m];
            }
        }
    }

    fn step_clock_bars_b2(&mut self, half_dt: f64) {
        let Some(cam) = self.clock.train_mode.cam_spec() else {
            return;
        };
        for bar in &mut self.clock_bars {
            if bar.stuck {
                let f_static = cam.cam_mu_static.max(0.0) * bar.f_cam_normal.abs() * bar.tan_alpha;
                if bar.seg_f[0].abs() <= f_static {
                    bar.seg_v[0] = 0.0;
                } else {
                    bar.stuck = false;
                    bar.seg_v[0] += half_dt * bar.seg_f[0] * bar.seg_inv_mass;
                }
            } else {
                bar.seg_v[0] += half_dt * bar.seg_f[0] * bar.seg_inv_mass;
            }
            for m in 1..bar.seg_q.len() {
                bar.seg_v[m] += half_dt * bar.seg_f[m] * bar.seg_inv_mass;
            }
        }
    }

    fn apply_clock_bar_o_step(&mut self, dt: f64, angle_deg: f64) -> f64 {
        let Some(cam) = self.clock.train_mode.cam_spec() else {
            return 0.0;
        };
        if self.clock_bars.is_empty() {
            return 0.0;
        }

        let (_, is_conservative) = self.regime_temp_and_conservative();
        let has_friction = cam.cam_mu_static > 0.0 || cam.cam_mu_kinetic > 0.0;
        let v_reg = 0.02_f64;
        let c_visc = if !is_conservative {
            (-0.05 * dt).exp()
        } else {
            1.0
        };
        let mut total_dq = 0.0;
        let mut any_wedged = false;

        for bar in &mut self.clock_bars {
            let m = bar.seg_mass;
            let f_n = bar.f_cam_normal.abs();
            let tan_a = bar.tan_alpha;
            let alpha_deg = tan_a.atan().to_degrees();
            let mu_tan_a = cam.cam_mu_static.max(0.0) * tan_a;

            self.clock_train_diag.peak_pressure_angle_deg =
                self.clock_train_diag.peak_pressure_angle_deg.max(alpha_deg);
            self.clock_train_diag.peak_mu_tan_alpha =
                self.clock_train_diag.peak_mu_tan_alpha.max(mu_tan_a);
            self.clock_train_diag.peak_contact_force =
                self.clock_train_diag.peak_contact_force.max(f_n);

            // Self-locking wedge condition on segment 0 (cam follower end): pushing against a cam
            // ramp whose guideway static friction `mu_s * |F_N| * tan(alpha)` meets or exceeds `|F_N|`.
            let is_pushing_ramp = bar.f_cam_normal * bar.ds_dtheta > 0.0 && f_n > 1.0e-6;
            let wedged = is_pushing_ramp && mu_tan_a >= 1.0;
            bar.wedged = wedged;
            if wedged {
                any_wedged = true;
                if bar.phase < 32 {
                    self.clock_train_diag.wedged_phase_mask |= 1u32 << bar.phase;
                }
                let torque = (bar.f_cam_normal * bar.ds_dtheta).abs();
                let replace = self.clock_train_diag.worst_wedge.is_none_or(|prev| {
                    mu_tan_a > prev.mu_tan_alpha + 1.0e-6 || f_n > prev.peak_contact_force
                });
                if replace {
                    self.clock_train_diag.worst_wedge = Some(CamWedgeDiagnostic {
                        phase: bar.phase,
                        channel: bar.channel,
                        angle_deg,
                        pressure_angle_deg: alpha_deg,
                        mu_tan_alpha: mu_tan_a,
                        peak_contact_force: f_n,
                        peak_torque: torque,
                    });
                }
            }

            let v_old = bar.seg_v[0];
            if !has_friction {
                bar.stuck = false;
                continue;
            }

            let v_visc = v_old * c_visc;
            let f_perp = f_n * tan_a;
            let f_static = cam.cam_mu_static.max(0.0) * f_perp;
            let speed = v_visc.abs();
            let mu_eff = cam.cam_mu_kinetic.max(0.0)
                + (cam.cam_mu_static.max(0.0) - cam.cam_mu_kinetic.max(0.0))
                    * (-speed / v_reg).exp();
            let f_fric_max = (mu_eff * f_perp).max(0.0);
            let dv_max = f_fric_max * dt / m;

            let v_new = if wedged || (speed <= dv_max && bar.seg_f[0].abs() <= f_static) {
                bar.stuck = bar.seg_f[0].abs() <= f_static || wedged;
                0.0
            } else if speed > 0.0 {
                bar.stuck = false;
                let dv = dv_max * (speed / v_reg).tanh();
                v_visc.signum() * (speed - dv).max(0.0)
            } else {
                bar.stuck = false;
                0.0
            };

            total_dq += 0.5 * m * (v_old * v_old - v_new * v_new);
            bar.seg_v[0] = v_new;

            // Gentle structural Rayleigh damping on interior elastic bus segments (`1..M`).
            if c_visc < 1.0 {
                for seg_v in bar.seg_v.iter_mut().skip(1) {
                    let vo = *seg_v;
                    let vn = vo * c_visc;
                    total_dq += 0.5 * m * (vo * vo - vn * vn);
                    *seg_v = vn;
                }
            }
        }

        if any_wedged {
            self.clock_train_diag.wedge_steps += 1;
        }
        total_dq
    }

    fn advance_hexapod_command_midpoint(&mut self, dt: f64) {
        let Some(mut hex) = self.hexapod.take() else {
            return;
        };
        let u_before = hex.spring_energy();
        let period = self.clock.period_reduced;
        hex.advance_command(dt, period, &self.spec, |rod_idx| {
            self.rods
                .get(rod_idx)
                .and_then(|r| self.q.get(r.seg_start).copied())
                .unwrap_or(0.0)
        });
        let u_after = hex.spring_energy();
        self.energy.external_drive_work += u_after - u_before;
        self.hexapod = Some(hex);
    }

    fn step_mechanisms_midpoint(&mut self, dt: f64) {
        if self.mechanisms.is_empty() {
            return;
        }
        let (_, conservative) = self.regime_temp_and_conservative();
        let period = self.clock.period_reduced;
        let mut dq_total = 0.0;
        let mut dw_total = 0.0;
        let rods = &self.rods;
        let q = &self.q;
        let rng = &mut self.rng;
        for mech in &mut self.mechanisms {
            let (dq, dw) = mech.step_midpoint(
                dt,
                period,
                conservative,
                &|rod_idx| {
                    rods.get(rod_idx)
                        .and_then(|r| q.get(r.seg_start).copied())
                        .unwrap_or(0.0)
                },
                &mut || rng.sample_normal(),
            );
            dq_total += dq;
            dw_total += dw;
        }
        self.energy.cumulative_dissipation += dq_total;
        self.energy.external_drive_work += dw_total;
    }

    /// Applies the midpoint O-step (nanoscale Langevin OU or macro Coulomb+viscous friction)
    /// and returns total heat dissipated to the environment during this step.
    fn apply_o_step(&mut self, dt: f64, record_telemetry: bool) -> f64 {
        let n = self.v.len();
        let mut total_dq = 0.0;

        match self.regime {
            Regime::Nanoscale { temp_k, drag_kgps }
            | Regime::MemsFlexure {
                temp_k,
                squeeze_drag_kgps: drag_kgps,
                ..
            } => {
                if drag_kgps <= 0.0 {
                    if record_telemetry {
                        self.seg_diss_step.fill(0.0);
                    }
                } else if temp_k > 0.0 {
                    for i in 0..n {
                        let m = self.seg_mass[i];
                        let c = self.seg_ou_c[i];
                        let sigma = self.seg_ou_sigma[i];
                        let v_old = self.v[i];
                        let xi = self.rng.sample_normal();
                        let v_new = c * v_old + sigma * xi;
                        let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                        self.v[i] = v_new;
                        if record_telemetry {
                            self.seg_diss_step[i] = dq;
                        }
                        total_dq += dq;
                    }
                } else {
                    for i in 0..n {
                        let m = self.seg_mass[i];
                        let c = self.seg_ou_c[i];
                        let v_old = self.v[i];
                        let v_new = c * v_old;
                        let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                        self.v[i] = v_new;
                        if record_telemetry {
                            self.seg_diss_step[i] = dq;
                        }
                        total_dq += dq;
                    }
                }
            }
            Regime::Macro {
                static_mu,
                kinetic_mu,
                sleeve_preload_n,
                viscous_drag_kgps,
                v_reg_mps,
            } => {
                let preload_red = (sleeve_preload_n / self.scale.force_n()).max(0.0);
                let drag_red = self.scale.damping_to_reduced(viscous_drag_kgps).max(0.0);
                let v_reg_red = (v_reg_mps / self.scale.velocity_mps()).max(1.0e-6);

                for i in 0..n {
                    let m = self.seg_mass[i];
                    let rod_idx = self.seg_rod[i];
                    let seg_count = self.rods[rod_idx].seg_count as f64;
                    let gamma_seg = drag_red / seg_count;
                    let v_old = self.v[i];

                    // Viscous component first.
                    let v_visc = if gamma_seg > 0.0 {
                        v_old * (-gamma_seg * dt / m).exp()
                    } else {
                        v_old
                    };

                    // Stribeck-interpolated Coulomb normal friction from sleeve preload + side load.
                    let normal_force = preload_red / seg_count + self.seg_side_load[i];
                    let speed = v_visc.abs();
                    let mu_eff = kinetic_mu + (static_mu - kinetic_mu) * (-speed / v_reg_red).exp();
                    let f_fric_max = (mu_eff * normal_force).max(0.0);
                    let dv_max = f_fric_max * dt / m;

                    let v_new = if speed <= dv_max && self.f_cons[i].abs() <= f_fric_max {
                        // Stick condition: dry static friction holds the rod stationary.
                        0.0
                    } else if speed > 0.0 {
                        let dv = dv_max * (speed / v_reg_red).tanh();
                        v_visc.signum() * (speed - dv).max(0.0)
                    } else {
                        0.0
                    };

                    let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                    self.v[i] = v_new;
                    self.seg_diss_step[i] = dq;
                    total_dq += dq;
                }
            }
        }

        // Tactile virtual-hand critical damping on the grabbed rod so high-Q nanoscale/MEMS
        // rods track the cursor smoothly without ringing while conserving First-Law energy.
        if let Some(poke) = self.poke_handle
            && let Some(r) = self.rods.get(poke.rod)
            && poke.stiffness_reduced > 0.0
        {
            let k_seg = poke.stiffness_reduced / (r.seg_count.max(1) as f64);
            for i in r.seg_start..(r.seg_start + r.seg_count) {
                let m = self.seg_mass[i];
                let gamma_hand = 1.8 * (k_seg * m).sqrt();
                let c_hand = (-gamma_hand * dt / m).exp();
                let v_old = self.v[i];
                let v_new = v_old * c_hand;
                let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                self.v[i] = v_new;
                if record_telemetry {
                    self.seg_diss_step[i] += dq;
                }
                total_dq += dq;
            }
        }

        if let Some(hex) = &mut self.hexapod {
            let c = hex.ou_c;
            let sigma = hex.ou_sigma;
            if c < 1.0 || sigma > 0.0 {
                let m = hex.tip_mass_red;
                for v_slot in &mut hex.tip_vel {
                    let v_old = *v_slot;
                    let v_new = if sigma > 0.0 {
                        c * v_old + sigma * self.rng.sample_normal()
                    } else {
                        c * v_old
                    };
                    total_dq += 0.5 * m * (v_old * v_old - v_new * v_new);
                    *v_slot = v_new;
                }
            }
        }

        total_dq
    }

    /// Pre-evaluates all `(phase, channel)` clock waveforms and `dc/dtheta` derivatives at
    /// normalized cycle fraction `u in [0, 1)` into a small stack table.
    fn sample_clock_table_at_u(&self, u: f64) -> (f64, [[f64; 4]; 64], [[f64; 4]; 64]) {
        let mut vals = [[0.0_f64; 4]; 64];
        let mut derivs = [[0.0_f64; 4]; 64];
        let np = self.clock.num_phases().min(64);
        let inv_tau = 1.0 / TAU;
        for p in 0..np {
            let (v0, d0) = self
                .clock
                .value_and_deriv_at_cycle_fraction(p, ClockChannel::Main, u);
            let (v1, d1) = self
                .clock
                .value_and_deriv_at_cycle_fraction(p, ClockChannel::Push, u);
            let (v2, d2) = self
                .clock
                .value_and_deriv_at_cycle_fraction(p, ClockChannel::Reset, u);
            let (v3, d3) =
                self.clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::DetentGate, u);
            vals[p] = [v0, v1, v2, v3];
            derivs[p] = [d0 * inv_tau, d1 * inv_tau, d2 * inv_tau, d3 * inv_tau];
        }
        (u, vals, derivs)
    }

    #[inline]
    fn clock_from_table(
        &self,
        sample: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
        phase: usize,
        channel: ClockChannel,
    ) -> f64 {
        let ch = match channel {
            ClockChannel::Main => 0,
            ClockChannel::Push => 1,
            ClockChannel::Reset => 2,
            ClockChannel::DetentGate => 3,
        };
        if phase < 64 {
            sample.1[phase][ch]
        } else {
            self.clock
                .value_and_deriv_at_cycle_fraction(phase, channel, sample.0)
                .0
        }
    }

    #[inline]
    fn clock_deriv_from_table(
        &self,
        sample: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
        phase: usize,
        channel: ClockChannel,
    ) -> f64 {
        let ch = match channel {
            ClockChannel::Main => 0,
            ClockChannel::Push => 1,
            ClockChannel::Reset => 2,
            ClockChannel::DetentGate => 3,
        };
        if phase < 64 {
            sample.2[phase][ch]
        } else {
            self.clock
                .value_and_deriv_at_cycle_fraction(phase, channel, sample.0)
                .1
                / TAU
        }
    }

    fn current_cycle_fraction(&self, t: f64) -> f64 {
        match self.clock.drive_mode {
            ClockDriveMode::Kinematic => self.clock.cycle_fraction(t + self.clock_phase_offset),
            ClockDriveMode::ResonantFlywheel { .. } => (self.fw_theta / TAU).rem_euclid(1.0),
        }
    }

    /// Evaluates exact cam-to-follower contact `(u_contact, f_cam_to_bar)` for a given cam lift `s`
    /// and physical bar coordinate `b`.
    #[inline]
    fn eval_cam_contact(cam: CamFollowerSpec, k_cam: f64, s: f64, b: f64) -> (f64, f64) {
        let k_eff = k_cam.max(0.1);
        let half_gap = 0.5 * cam.backlash_strokes.max(0.0);
        let delta = s - b;
        if delta > half_gap {
            let pen = delta - half_gap;
            (0.5 * k_eff * pen * pen, k_eff * pen)
        } else if delta < -half_gap && cam.desmodromic {
            let pen = delta + half_gap;
            (0.5 * k_eff * pen * pen, k_eff * pen)
        } else {
            (0.0, 0.0)
        }
    }

    /// Evaluates only the clock/input spring (plus cam contact & elastic bus axial strain)
    /// potential energy at time `t` (used on live input toggles and hand-crank work accounting).
    fn evaluate_clock_energy_only(&self, t: f64) -> f64 {
        let clk = self.sample_clock_table_at_u(self.current_cycle_fraction(t));
        let mut u_clk = 0.0;
        if let Some(cam) = self.clock.train_mode.cam_spec()
            && !self.clock_bars.is_empty()
        {
            for bar in &self.clock_bars {
                let s = self.clock_from_table(&clk, bar.phase, bar.channel);
                let (u_c, _) = Self::eval_cam_contact(cam, bar.k_cam, s, bar.seg_q[0]);
                u_clk += u_c;
                if !cam.desmodromic {
                    let k_ret = 0.08 * bar.k_cam.max(0.1);
                    u_clk += 0.5 * k_ret * bar.seg_q[0] * bar.seg_q[0];
                }
                if bar.k_link > 0.0 {
                    for m in 0..bar.seg_q.len().saturating_sub(1) {
                        let dq = bar.seg_q[m + 1] - bar.seg_q[m];
                        u_clk += 0.5 * bar.k_link * dq * dq;
                    }
                }
            }
        }
        for d in &self.drives {
            let qi = self.q[d.seg_idx];
            match d.kind {
                DriveKind::Bidirectional => {
                    let c = d.bar_idx.map_or_else(
                        || self.clock_from_table(&clk, d.phase, d.channel),
                        |bi| self.clock_bars[bi].seg_q[d.bar_seg],
                    );
                    let diff = qi - c;
                    u_clk += 0.5 * d.stiffness * diff * diff;
                }
                DriveKind::PushForward => {
                    let c = d.bar_idx.map_or_else(
                        || self.clock_from_table(&clk, d.phase, d.channel),
                        |bi| self.clock_bars[bi].seg_q[d.bar_seg],
                    );
                    let s = (c - qi).max(0.0);
                    u_clk += 0.5 * d.stiffness * s * s;
                }
                DriveKind::ResetBackward => {
                    let c = d.bar_idx.map_or_else(
                        || self.clock_from_table(&clk, d.phase, d.channel),
                        |bi| self.clock_bars[bi].seg_q[d.bar_seg],
                    );
                    let s = (qi - (1.0 - c)).max(0.0);
                    u_clk += 0.5 * d.stiffness * s * s;
                }
                DriveKind::ConstantTarget => {
                    let diff = qi - d.constant_target;
                    u_clk += 0.5 * d.stiffness * diff * diff;
                }
            }
        }
        u_clk
    }

    /// Evaluates exact clock work delta `U_clk(q, t_next) - U_clk(q, t_prev)` (or cam-contact work
    /// `U_cam(b, t_next) - U_cam(b, t_prev)` in Level-2 physical cam modes) plus modulated detent
    /// barrier work `U_det(q, t_next) - U_det(q, t_prev)` at frozen midpoint coordinates.
    fn clock_work_delta(
        &self,
        prev: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
        next: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
    ) -> f64 {
        let mut dw = 0.0;
        if let Some(cam) = self.clock.train_mode.cam_spec()
            && !self.clock_bars.is_empty()
        {
            for bar in &self.clock_bars {
                let s0 = self.clock_from_table(prev, bar.phase, bar.channel);
                let s1 = self.clock_from_table(next, bar.phase, bar.channel);
                if s0 == s1 {
                    continue;
                }
                let (u0, _) = Self::eval_cam_contact(cam, bar.k_cam, s0, bar.seg_q[0]);
                let (u1, _) = Self::eval_cam_contact(cam, bar.k_cam, s1, bar.seg_q[0]);
                dw += u1 - u0;
            }
        } else {
            for d in &self.drives {
                if matches!(d.kind, DriveKind::ConstantTarget) {
                    continue;
                }
                let c0 = self.clock_from_table(prev, d.phase, d.channel);
                let c1 = self.clock_from_table(next, d.phase, d.channel);
                if c0 == c1 {
                    continue;
                }
                let qi = self.q[d.seg_idx];
                match d.kind {
                    DriveKind::ConstantTarget => {}
                    DriveKind::Bidirectional => {
                        let d0 = qi - c0;
                        let d1 = qi - c1;
                        dw += 0.5 * d.stiffness * (d1 * d1 - d0 * d0);
                    }
                    DriveKind::PushForward => {
                        let s0 = (c0 - qi).max(0.0);
                        let s1 = (c1 - qi).max(0.0);
                        dw += 0.5 * d.stiffness * (s1 * s1 - s0 * s0);
                    }
                    DriveKind::ResetBackward => {
                        let s0 = (qi - (1.0 - c0)).max(0.0);
                        let s1 = (qi - (1.0 - c1)).max(0.0);
                        dw += 0.5 * d.stiffness * (s1 * s1 - s0 * s0);
                    }
                }
            }
        }
        // Symplectic work from time-modulated detent barriers `U_det(q, t) = g(t) * 16 * E_b * q^2 (1-q)^2`.
        for r in &self.rods {
            if r.detent_barrier_seg <= 0.0 {
                continue;
            }
            let Some(gate_phase) = r.detent_gate_phase else {
                continue;
            };
            let g0 = self.clock_from_table(prev, gate_phase, ClockChannel::DetentGate);
            let g1 = self.clock_from_table(next, gate_phase, ClockChannel::DetentGate);
            let dg = g1 - g0;
            if dg == 0.0 {
                continue;
            }
            for &qi in &self.q[r.seg_start..(r.seg_start + r.seg_count)] {
                let q_clamped = qi.clamp(-0.15, 1.15);
                let one_minus = 1.0 - q_clamped;
                dw += dg
                    * 16.0
                    * r.detent_barrier_seg
                    * q_clamped
                    * q_clamped
                    * one_minus
                    * one_minus;
            }
        }
        dw
    }

    /// Evaluates all conservative forces and updates potential energy & active contact telemetry.
    fn evaluate_forces_and_potentials(&mut self, t: f64) {
        let clk = self.sample_clock_table_at_u(self.current_cycle_fraction(t));
        let compute_torque = matches!(
            self.clock.drive_mode,
            ClockDriveMode::ResonantFlywheel { .. }
        );
        self.evaluate_forces_with_clock(&clk, true, compute_torque);
    }

    fn evaluate_forces_with_clock(
        &mut self,
        clk: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
        record_telemetry: bool,
        compute_flywheel_torque: bool,
    ) {
        let track_side_load = matches!(self.regime, Regime::Macro { .. });
        self.f_cons.fill(0.0);
        if record_telemetry {
            self.seg_steric_force.fill(0.0);
            self.active_contacts.clear();
        }
        if track_side_load {
            self.seg_side_load.fill(0.0);
        }

        let mut u_axial = 0.0;
        let mut u_detent = 0.0;
        let mut u_stop = 0.0;
        let mut u_clock = 0.0;
        let mut u_steric = 0.0;
        let mut tau_load = 0.0;

        let (flexure_k_red, flexure_rest_q) = match self.regime {
            Regime::MemsFlexure {
                flexure_stiffness_npm,
                flexure_rest_stroke,
                ..
            } => (
                self.scale
                    .stiffness_to_reduced(flexure_stiffness_npm)
                    .max(0.0),
                flexure_rest_stroke,
            ),
            _ => (0.0, 0.5),
        };

        // 1. Per-rod axial springs, monolithic MEMS flexure springs, bistable/modulated detents, and travel stops.
        for r in &self.rods {
            let start = r.seg_start;
            let count = r.seg_count;
            let k_flex_seg = if flexure_k_red > 0.0 {
                flexure_k_red / (count as f64)
            } else {
                0.0
            };
            let (eff_detent, det_dtheta) = if r.detent_barrier_seg > 0.0 {
                match r.detent_gate_phase {
                    Some(gate_phase) => {
                        let g = self.clock_from_table(clk, gate_phase, ClockChannel::DetentGate);
                        let dg = if compute_flywheel_torque {
                            self.clock_deriv_from_table(clk, gate_phase, ClockChannel::DetentGate)
                        } else {
                            0.0
                        };
                        (r.detent_barrier_seg * g, r.detent_barrier_seg * dg)
                    }
                    None => (r.detent_barrier_seg, 0.0),
                }
            } else {
                (0.0, 0.0)
            };

            for i in 0..count {
                let idx = start + i;
                let qi = self.q[idx];

                // Detent potential U = 16 * E_eff * q^2 * (1 - q)^2, clamped smoothly outside [-0.15, 1.15].
                if eff_detent > 0.0 || det_dtheta != 0.0 {
                    let q_clamped = qi.clamp(-0.15, 1.15);
                    let one_minus = 1.0 - q_clamped;
                    let base = 16.0 * q_clamped * q_clamped * one_minus * one_minus;
                    u_detent += eff_detent * base;
                    if compute_flywheel_torque && det_dtheta != 0.0 {
                        tau_load -= det_dtheta * base;
                    }
                    if eff_detent > 0.0 && (-0.15..=1.15).contains(&qi) {
                        // -dU/dq = -32 * E_eff * q * (1 - q) * (1 - 2q)
                        let f_det = -32.0 * eff_detent * qi * one_minus * (1.0 - 2.0 * qi);
                        self.f_cons[idx] += f_det;
                    }
                }

                // Monolithic silicon MEMS folded-beam compliant flexure suspension spring.
                if k_flex_seg > 0.0 {
                    let df = qi - flexure_rest_q;
                    u_axial += 0.5 * k_flex_seg * df * df;
                    self.f_cons[idx] -= k_flex_seg * df;
                }

                // Travel hard stops.
                if qi < r.travel_min {
                    let pen = r.travel_min - qi;
                    u_stop += 0.5 * r.stop_k * pen * pen;
                    self.f_cons[idx] += r.stop_k * pen;
                } else if qi > r.travel_max {
                    let pen = qi - r.travel_max;
                    u_stop += 0.5 * r.stop_k * pen * pen;
                    self.f_cons[idx] -= r.stop_k * pen;
                }

                // Axial spring to next segment.
                if i + 1 < count {
                    let next = idx + 1;
                    let dq = self.q[next] - qi;
                    u_axial += 0.5 * r.axial_k_seg * dq * dq;
                    let f = r.axial_k_seg * dq;
                    self.f_cons[idx] += f;
                    self.f_cons[next] -= f;
                }
            }
        }

        // 2. Clock and input spring drives (plus analytic reaction torque -dU_clk/dtheta,
        //    or physical cam-to-follower contact & Newton's-3rd-law lumped/elastic bar coupling).
        let mut u_cam = 0.0;
        let mut max_skew = 0.0_f64;
        let mut max_axial_skew = 0.0_f64;
        if let Some(cam) = self.clock.train_mode.cam_spec()
            && !self.clock_bars.is_empty()
        {
            let r0 = cam.base_radius_strokes.max(0.05);
            for bar_idx in 0..self.clock_bars.len() {
                let phase = self.clock_bars[bar_idx].phase;
                let channel = self.clock_bars[bar_idx].channel;
                let b_q0 = self.clock_bars[bar_idx].seg_q[0];
                let k_cam = self.clock_bars[bar_idx].k_cam;
                let k_link = self.clock_bars[bar_idx].k_link;
                let k_ret = if cam.desmodromic {
                    0.0
                } else {
                    0.08 * k_cam.max(0.1)
                };
                let s = self.clock_from_table(clk, phase, channel);
                let ds = self.clock_deriv_from_table(clk, phase, channel);
                let (u_c, f_cam) = Self::eval_cam_contact(cam, k_cam, s, b_q0);
                u_cam += u_c;
                let mut f_bar0 = f_cam;
                if k_ret > 0.0 {
                    u_cam += 0.5 * k_ret * b_q0 * b_q0;
                    f_bar0 -= k_ret * b_q0;
                }
                if compute_flywheel_torque && f_cam != 0.0 {
                    tau_load -= f_cam * ds;
                }
                let r_eff = (r0 + s).max(0.05);
                let tan_a = ds.abs() / r_eff;
                let bar = &mut self.clock_bars[bar_idx];
                bar.seg_f.fill(0.0);
                bar.seg_f[0] = f_bar0;

                // Axial elastic springs between adjacent bus finite elements (`M >= 2`).
                if k_link > 0.0 {
                    for m in 0..bar.seg_q.len().saturating_sub(1) {
                        let dq = bar.seg_q[m + 1] - bar.seg_q[m];
                        let f_link = k_link * dq;
                        u_cam += 0.5 * f_link * dq;
                        bar.seg_f[m] += f_link;
                        bar.seg_f[m + 1] -= f_link;
                    }
                }
                for (m, &qm) in bar.seg_q.iter().enumerate() {
                    max_skew = max_skew.max((qm - s).abs());
                    if m > 0 {
                        max_axial_skew = max_axial_skew.max((qm - b_q0).abs());
                    }
                }
                bar.f_cam_normal = f_cam;
                bar.tan_alpha = tan_a;
                bar.cam_r_eff = r_eff;
                bar.ds_dtheta = ds;
            }
            self.clock_train_diag.max_skew_strokes = max_skew;
            self.clock_train_diag.peak_skew_strokes =
                self.clock_train_diag.peak_skew_strokes.max(max_skew);
            self.clock_train_diag.axial_skew_strokes = max_axial_skew;
            self.clock_train_diag.peak_axial_skew_strokes = self
                .clock_train_diag
                .peak_axial_skew_strokes
                .max(max_axial_skew);

            for d in &self.drives {
                let qi = self.q[d.seg_idx];
                match d.kind {
                    DriveKind::Bidirectional => {
                        if let Some(bi) = d.bar_idx {
                            let b = self.clock_bars[bi].seg_q[d.bar_seg];
                            let diff = qi - b;
                            let f = d.stiffness * diff;
                            u_clock += 0.5 * f * diff;
                            self.f_cons[d.seg_idx] -= f;
                            self.clock_bars[bi].seg_f[d.bar_seg] += f;
                        }
                    }
                    DriveKind::PushForward => {
                        if let Some(bi) = d.bar_idx {
                            let b = self.clock_bars[bi].seg_q[d.bar_seg];
                            let s = (b - qi).max(0.0);
                            if s > 0.0 {
                                let f = d.stiffness * s;
                                u_clock += 0.5 * f * s;
                                self.f_cons[d.seg_idx] += f;
                                self.clock_bars[bi].seg_f[d.bar_seg] -= f;
                            }
                        }
                    }
                    DriveKind::ResetBackward => {
                        if let Some(bi) = d.bar_idx {
                            let b = self.clock_bars[bi].seg_q[d.bar_seg];
                            let s = (qi - (1.0 - b)).max(0.0);
                            if s > 0.0 {
                                let f = d.stiffness * s;
                                u_clock += 0.5 * f * s;
                                self.f_cons[d.seg_idx] -= f;
                                self.clock_bars[bi].seg_f[d.bar_seg] -= f;
                            }
                        }
                    }
                    DriveKind::ConstantTarget => {
                        let diff = qi - d.constant_target;
                        u_clock += 0.5 * d.stiffness * diff * diff;
                        self.f_cons[d.seg_idx] -= d.stiffness * diff;
                    }
                }
            }
        } else {
            for d in &self.drives {
                let qi = self.q[d.seg_idx];
                match d.kind {
                    DriveKind::Bidirectional => {
                        let c = self.clock_from_table(clk, d.phase, d.channel);
                        let diff = qi - c;
                        u_clock += 0.5 * d.stiffness * diff * diff;
                        self.f_cons[d.seg_idx] -= d.stiffness * diff;
                        if compute_flywheel_torque {
                            let dc = self.clock_deriv_from_table(clk, d.phase, d.channel);
                            tau_load += d.stiffness * diff * dc;
                        }
                    }
                    DriveKind::PushForward => {
                        let c = self.clock_from_table(clk, d.phase, d.channel);
                        let s = (c - qi).max(0.0);
                        if s > 0.0 {
                            u_clock += 0.5 * d.stiffness * s * s;
                            self.f_cons[d.seg_idx] += d.stiffness * s;
                            if compute_flywheel_torque {
                                let dc = self.clock_deriv_from_table(clk, d.phase, d.channel);
                                tau_load -= d.stiffness * s * dc;
                            }
                        }
                    }
                    DriveKind::ResetBackward => {
                        let c = self.clock_from_table(clk, d.phase, d.channel);
                        let target = 1.0 - c;
                        let s = (qi - target).max(0.0);
                        if s > 0.0 {
                            u_clock += 0.5 * d.stiffness * s * s;
                            self.f_cons[d.seg_idx] -= d.stiffness * s;
                            if compute_flywheel_torque {
                                let dc = self.clock_deriv_from_table(clk, d.phase, d.channel);
                                tau_load -= d.stiffness * s * dc;
                            }
                        }
                    }
                    DriveKind::ConstantTarget => {
                        let diff = qi - d.constant_target;
                        u_clock += 0.5 * d.stiffness * diff * diff;
                        self.f_cons[d.seg_idx] -= d.stiffness * diff;
                    }
                }
            }
        }

        // 2b. Optional compliant tactile virtual-spring handle ("Poke" tool).
        if let Some(poke) = self.poke_handle
            && let Some(r) = self.rods.get(poke.rod)
        {
            let k_seg = poke.stiffness_reduced / (r.seg_count.max(1) as f64);
            for idx in r.seg_start..(r.seg_start + r.seg_count) {
                let diff = self.q[idx] - poke.target_q;
                u_clock += 0.5 * k_seg * diff * diff;
                self.f_cons[idx] -= k_seg * diff;
            }
        }

        // 3. 2-body steric interlocks:
        //    - Fast path (`!record_telemetry && !track_side_load`): contiguous zero-scatter CSR
        //      per-segment gather (parallelized via `rayon` on >2,000-DOF circuits when `parallel`
        //      feature is enabled).
        //    - Telemetry/macro path: pair loop populating `active_contacts` and side-load buffers.
        if !record_telemetry && !track_side_load {
            let q = &self.q;
            let offsets = &self.csr_offsets;
            let entries = &self.csr_interlocks;

            #[cfg(feature = "parallel")]
            if q.len() >= 2048 {
                use rayon::prelude::*;
                let u_half: f64 = self
                    .f_cons
                    .par_iter_mut()
                    .enumerate()
                    .map(|(seg_i, f_out)| {
                        let qi = q[seg_i];
                        let mut f_acc = 0.0;
                        let mut u_acc = 0.0;
                        for entry in &entries[offsets[seg_i]..offsets[seg_i + 1]] {
                            let (qa, qb) = if entry.is_rod_a {
                                (qi, q[entry.other_seg])
                            } else {
                                (q[entry.other_seg], qi)
                            };
                            if qa <= entry.a_range[0]
                                || qa >= entry.a_range[1]
                                || qb <= entry.b_range[0]
                                || qb >= entry.b_range[1]
                            {
                                continue;
                            }
                            let c = eval_steric_box_with_cubic(
                                qa,
                                qb,
                                entry.a_range,
                                entry.b_range,
                                entry.bevel_radius,
                                entry.stiffness,
                                entry.cubic_stiffness,
                            );
                            if c.penetration > 0.0 {
                                u_acc += 0.5 * c.energy;
                                f_acc += if entry.is_rod_a { c.force_a } else { c.force_b };
                            }
                        }
                        *f_out += f_acc;
                        u_acc
                    })
                    .sum();
                u_steric += u_half;
            } else {
                for (seg_i, f_out) in self.f_cons.iter_mut().enumerate() {
                    let qi = q[seg_i];
                    let mut f_acc = 0.0;
                    for entry in &entries[offsets[seg_i]..offsets[seg_i + 1]] {
                        let (qa, qb) = if entry.is_rod_a {
                            (qi, q[entry.other_seg])
                        } else {
                            (q[entry.other_seg], qi)
                        };
                        if qa <= entry.a_range[0]
                            || qa >= entry.a_range[1]
                            || qb <= entry.b_range[0]
                            || qb >= entry.b_range[1]
                        {
                            continue;
                        }
                        let c = eval_steric_box_with_cubic(
                            qa,
                            qb,
                            entry.a_range,
                            entry.b_range,
                            entry.bevel_radius,
                            entry.stiffness,
                            entry.cubic_stiffness,
                        );
                        if c.penetration > 0.0 {
                            u_steric += 0.5 * c.energy;
                            f_acc += if entry.is_rod_a { c.force_a } else { c.force_b };
                        }
                    }
                    *f_out += f_acc;
                }
            }

            #[cfg(not(feature = "parallel"))]
            for (seg_i, f_out) in self.f_cons.iter_mut().enumerate() {
                let qi = q[seg_i];
                let mut f_acc = 0.0;
                for entry in &entries[offsets[seg_i]..offsets[seg_i + 1]] {
                    let (qa, qb) = if entry.is_rod_a {
                        (qi, q[entry.other_seg])
                    } else {
                        (q[entry.other_seg], qi)
                    };
                    if qa <= entry.a_range[0]
                        || qa >= entry.a_range[1]
                        || qb <= entry.b_range[0]
                        || qb >= entry.b_range[1]
                    {
                        continue;
                    }
                    let c = eval_steric_box_with_cubic(
                        qa,
                        qb,
                        entry.a_range,
                        entry.b_range,
                        entry.bevel_radius,
                        entry.stiffness,
                        entry.cubic_stiffness,
                    );
                    if c.penetration > 0.0 {
                        u_steric += 0.5 * c.energy;
                        f_acc += if entry.is_rod_a { c.force_a } else { c.force_b };
                    }
                }
                *f_out += f_acc;
            }
        } else {
            for il in &self.interlocks {
                let qa = self.q[il.seg_a];
                if qa <= il.a_range[0] || qa >= il.a_range[1] {
                    continue;
                }
                let qb = self.q[il.seg_b];
                if qb <= il.b_range[0] || qb >= il.b_range[1] {
                    continue;
                }
                let contact: StericContact = eval_steric_box_with_cubic(
                    qa,
                    qb,
                    il.a_range,
                    il.b_range,
                    il.bevel_radius,
                    il.stiffness,
                    il.cubic_stiffness,
                );
                if contact.penetration > 0.0 {
                    u_steric += contact.energy;
                    self.f_cons[il.seg_a] += contact.force_a;
                    self.f_cons[il.seg_b] += contact.force_b;

                    let fa_abs = contact.force_a.abs();
                    let fb_abs = contact.force_b.abs();
                    if track_side_load {
                        self.seg_side_load[il.seg_a] += fb_abs + fa_abs * il.tan_pressure;
                        self.seg_side_load[il.seg_b] += fa_abs + fb_abs * il.tan_pressure;
                    }
                    if record_telemetry {
                        let f_mag = fa_abs.hypot(fb_abs);
                        self.seg_steric_force[il.seg_a] =
                            self.seg_steric_force[il.seg_a].max(f_mag);
                        self.seg_steric_force[il.seg_b] =
                            self.seg_steric_force[il.seg_b].max(f_mag);
                        self.active_contacts.push(ActiveContact {
                            interlock_idx: il.interlock_idx,
                            world_anchor: il.world_anchor,
                            penetration: contact.penetration,
                            force_magnitude: f_mag,
                        });
                    }
                }
            }
        }

        // 4. Coupled 6-DOF diamondoid Stewart Platform hexapod spring + tip-to-lug steric contact.
        let mut u_actuator = 0.0;
        if let Some(mut hex) = self.hexapod.take() {
            let eval = hex.evaluate_forces(
                &self.spec,
                |r| self.rods.get(r).map_or(0, |cr| cr.seg_start),
                |r| self.rods.get(r).map_or(0, |cr| cr.seg_count),
                &self.q,
                &mut self.f_cons,
                &mut self.seg_steric_force,
                record_telemetry,
            );
            u_actuator = eval.u_spring;
            u_steric += eval.u_contact;
            if let Some((anchor, pen, f_mag)) = eval.peak_contact {
                self.active_contacts.push(ActiveContact {
                    interlock_idx: usize::MAX,
                    world_anchor: anchor,
                    penetration: pen,
                    force_magnitude: f_mag,
                });
            }
            self.hexapod = Some(hex);
        }

        // 5. Coupled external nanomechanical assemblies (sorting rotors, valves, articulated arms).
        if !self.mechanisms.is_empty() {
            let rods = &self.rods;
            for mech in &mut self.mechanisms {
                u_actuator += mech.evaluate_forces(
                    &|r| rods.get(r).map_or(0, |cr| cr.seg_start),
                    &self.q,
                    &mut self.f_cons,
                );
            }
        }

        self.energy.u_axial = u_axial;
        self.energy.u_detent = u_detent;
        self.energy.u_stop = u_stop;
        self.energy.u_clock = u_clock;
        self.energy.u_steric = u_steric;
        self.energy.u_actuator = u_actuator;
        self.energy.u_cam = u_cam;
        self.energy.max_clock_skew_strokes = max_skew;
        if compute_flywheel_torque {
            self.fw_tau_cons = tau_load;
        }
    }

    fn compute_kinetic(&self) -> f64 {
        let mut k = 0.0;
        for i in 0..self.v.len() {
            k += 0.5 * self.seg_mass[i] * self.v[i] * self.v[i];
        }
        k
    }

    fn record_trace_frame(&mut self) {
        if self.trace_capacity == 0 {
            return;
        }
        let rod_count = self.rods.len();
        let mut rod_q = Vec::with_capacity(rod_count);
        let mut rod_v = Vec::with_capacity(rod_count);
        let mut rod_steric_force = Vec::with_capacity(rod_count);
        let mut rod_axial_strain = Vec::with_capacity(rod_count);
        let mut rod_diss_rate = Vec::with_capacity(rod_count);

        for r in 0..rod_count {
            if let Some(snap) = self.rod_snapshot(r) {
                rod_q.push(snap.q as f32);
                rod_v.push(snap.v as f32);
                rod_steric_force.push(snap.steric_force as f32);
                rod_axial_strain.push(snap.axial_strain as f32);
                rod_diss_rate.push(snap.dissipation_rate as f32);
            }
        }

        if self.trace.len() >= self.trace_capacity {
            self.trace.pop_front();
        }
        self.trace.push_back(TraceFrame {
            time_reduced: self.time,
            phase_deg: self.current_phase_degrees(),
            rod_q,
            rod_v,
            rod_steric_force,
            rod_axial_strain,
            rod_diss_rate,
            contacts: self.active_contacts.clone(),
            energy: self.energy,
            flywheel_omega: match self.clock.drive_mode {
                ClockDriveMode::Kinematic => None,
                ClockDriveMode::ResonantFlywheel { .. } => Some(self.fw_omega as f32),
            },
            hexapod: self.hexapod_snapshot(),
            mechanisms: self.mechanism_snapshots(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{ClockChannel, ClockTopology};
    use crate::model::{Axis, ClockDriveSpec, InterlockSpec, RodRole, RodSpec};

    /// Benchmark 1: Conservative First-Law invariance over 100,000 steps for a multi-segment
    /// axial chain bouncing against a steric lock under a sinusoidal clock drive.
    #[test]
    fn conservative_first_law_energy_invariance() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();

        let mut blocker = RodSpec::default_for_scale(
            "blocker",
            RodRole::Input,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            4.0,
            scale,
        );
        blocker.initial_q = 1.0;

        let mut driven = RodSpec::default_for_scale(
            "driven",
            RodRole::Logic,
            Axis::Y,
            0,
            [1.0, 0.0, 0.5],
            6.0,
            scale,
        );
        driven.segments = 4; // Multi-segment elastic rod!
        driven.initial_q = 0.0;

        let spec = CircuitSpec {
            name: "conservative_test".to_owned(),
            description: "First-law conservation test".to_owned(),
            scale,
            regime: Regime::conservative(),
            clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, 40.0),
            dt_reduced: 0.002,
            rods: vec![blocker, driven],
            knobs: Vec::new(),
            drives: vec![
                ClockDriveSpec {
                    rod: 0,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 1.0,
                    stiffness_npm: 80.0 * k0,
                },
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::Bidirectional,
                    constant_target: 0.0,
                    stiffness_npm: 12.0 * k0,
                },
            ],
            interlocks: vec![InterlockSpec {
                rod_a: 0,
                seg_a: 0,
                rod_b: 1,
                seg_b: 2,
                a_range: [0.45, 1.3],
                b_range: [0.22, 1.3],
                bevel_radius: 0.05,
                stiffness_npm: 100.0 * k0,
                world_anchor: [1.0, 1.0, 0.25],
                pressure_angle_rad: 0.0,
            }],
            guides: Vec::new(),
            steric_wall_law: crate::steric::StericWallLaw::Linear,
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 42).unwrap();
        world.set_trace_recording(0, 1);

        let mut peak_e = 1.0e-9_f64;
        let mut max_residual = 0.0_f64;

        for _ in 0..100_000 {
            world.step_one();
            let e = world.energy();
            peak_e = peak_e
                .max(e.mechanical().abs())
                .max(e.cumulative_clock_work.abs());
            max_residual = max_residual.max(e.first_law_residual().abs());
        }

        let rel_err = max_residual / peak_e;
        assert!(
            rel_err < 1.0e-4,
            "First-Law energy drift too large: rel_err={rel_err:.3e} (max_res={max_residual:.3e}, peak_e={peak_e:.3e})"
        );
    }

    /// Benchmark 2: Langevin BAOAB thermostat equilibrates a damped nanoscale rod at 300 K
    /// to `<0.5 m v^2> = 0.5 k_B T` within statistical tolerance.
    #[test]
    fn boltzmann_equilibration_at_300k() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();
        let temp_k = 300.0;

        let rod = RodSpec::default_for_scale(
            "thermostat_probe",
            RodRole::Logic,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.0,
            scale,
        );

        let spec = CircuitSpec {
            name: "boltzmann_probe".to_owned(),
            description: "Equipartition verification".to_owned(),
            scale,
            regime: Regime::Nanoscale {
                temp_k,
                // Fast equilibration: gamma = 0.5 * M0 / T0 -> tau = 2 ps.
                drag_kgps: 0.5 * scale.damping_kgps(),
            },
            clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, 100.0),
            dt_reduced: 0.01,
            rods: vec![rod],
            knobs: Vec::new(),
            drives: vec![ClockDriveSpec {
                rod: 0,
                segment: 0,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: 0.5,
                stiffness_npm: 10.0 * k0,
            }],
            interlocks: Vec::new(),
            guides: Vec::new(),
            steric_wall_law: crate::steric::StericWallLaw::Linear,
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 1337).unwrap();
        world.set_trace_recording(0, 1);

        // Burn-in 5,000 steps (50 ps = 25 damping times).
        world.step_n(5_000);

        // Average kinetic energy over 200,000 steps (2 ns = 1000 damping times).
        let samples = 200_000_u64;
        let mut ke_sum = 0.0;
        for _ in 0..samples {
            world.step_one();
            ke_sum += world.energy().kinetic;
        }
        let mean_ke = ke_sum / (samples as f64);
        let target_ke = 0.5 * scale.kt_reduced(temp_k);
        let rel_err = (mean_ke - target_ke).abs() / target_ke;

        assert!(
            rel_err < 0.05,
            "Equipartition failed: mean_ke={mean_ke:.6e}, target={target_ke:.6e}, rel_err={rel_err:.4}"
        );
    }

    #[test]
    fn poke_handle_moves_free_rod_and_blocks_on_steric_interlock() {
        // 1. Input A = 0 -> Output Y is unblocked and slides cleanly toward target_q = 0.85.
        let spec_free = crate::pdk0::build_adiabatic_inverter(
            crate::pdk0::MaterialPreset::DiamondNm,
            false,
            200.0,
        );
        let k_poke = 45.0 * spec_free.scale.stiffness_npm();
        let mut world_free = SimWorld::new(spec_free, 7).unwrap();
        world_free.set_poke_handle(1, 0.85, k_poke);
        world_free.step_n(2_500);
        let r_free = world_free.poke_readout().expect("active poke readout");
        assert!(
            r_free.actual_q > 0.65 && !r_free.blocked,
            "unblocked rod should slide freely under poke spring: {r_free:?}"
        );
        world_free.clear_poke_handle();
        assert!(world_free.poke_handle().is_none());

        // 2. Input A = 1 -> Output Y hits the steric interlock wall and reports blocked == true.
        let spec_blocked = crate::pdk0::build_adiabatic_inverter(
            crate::pdk0::MaterialPreset::DiamondNm,
            true,
            200.0,
        );
        let mut world_blocked = SimWorld::new(spec_blocked, 7).unwrap();
        world_blocked.set_poke_handle(1, 0.90, k_poke);
        world_blocked.step_n(2_500);
        let r_blocked = world_blocked.poke_readout().expect("active poke readout");
        assert!(
            r_blocked.actual_q < 0.35 && r_blocked.blocked && r_blocked.steric_force_si > 0.0,
            "steric interlock must physically block poke spring: {r_blocked:?}"
        );
    }

    #[test]
    fn crank_turns_advance_and_reverse_phase_with_dissipative_physics() {
        let spec = crate::pdk0::build_adiabatic_inverter(
            crate::pdk0::MaterialPreset::PolymerMm,
            false,
            120.0,
        );
        let mut world = SimWorld::new(spec, 11).unwrap();
        let p0 = world.current_phase_degrees();
        world.step_crank_turns(0.25);
        let p1 = world.current_phase_degrees();
        let d_fwd = (p1 - p0).rem_euclid(360.0);
        assert!(
            (d_fwd - 90.0).abs() < 2.0,
            "expected +90 deg crank advance, got {d_fwd:.2}"
        );
        let diss_mid = world.energy().cumulative_dissipation;
        world.step_crank_turns(-0.25);
        let p2 = world.current_phase_degrees();
        let d_back = (p2 - p0).rem_euclid(360.0).min((p0 - p2).rem_euclid(360.0));
        assert!(
            d_back < 2.0,
            "expected reverse crank to return near start phase, got delta={d_back:.2}"
        );
        assert!(
            world.energy().cumulative_dissipation >= diss_mid,
            "reverse hand-cranking must remain physically dissipative"
        );
    }

    #[test]
    fn blank_zero_rod_world_steps_cleanly() {
        let scale = UnitScale::diamond_nm();
        let spec = CircuitSpec {
            name: "Blank Grid".to_owned(),
            description: "Empty mechanical grid".to_owned(),
            scale,
            regime: Regime::diamond_300k(),
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 120.0),
            dt_reduced: 0.004,
            rods: Vec::new(),
            knobs: Vec::new(),
            drives: Vec::new(),
            interlocks: Vec::new(),
            guides: Vec::new(),
            steric_wall_law: crate::steric::StericWallLaw::Linear,
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };
        let mut world = SimWorld::new(spec, 42).unwrap();
        world.step_n(20);
        assert!(world.energy().first_law_residual().is_finite());
        assert_eq!(world.spec().rods.len(), 0);
    }

    #[test]
    fn physical_cam_lumped_preserves_first_law_in_kinematic_and_resonant_flywheel_modes() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};
        // 1. Conservative zero-damping Kinematic mode with frictionless desmodromic cam.
        let mut kin_spec =
            build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::DiamondNm);
        kin_spec.regime = Regime::conservative();
        kin_spec.clock = kin_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(
                CamFollowerSpec::frictionless(1.8),
            ));
        let mut kin_world = SimWorld::new(kin_spec, 11).unwrap();
        kin_world.step_n(3_000);
        let kin_e = kin_world.energy();
        assert!(
            kin_e.first_law_residual().abs() < 1.0e-4,
            "Kinematic PhysicalCamLumped First-Law residual too large: {:.3e}",
            kin_e.first_law_residual()
        );
        assert!(
            kin_e.clock_train_dissipation.abs() < 1.0e-12,
            "frictionless cam must have zero cam-train dissipation, got {}",
            kin_e.clock_train_dissipation
        );

        // 2. Coupled ResonantFlywheel + dissipative PolymerMm PLA cam.
        let mut fw_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let period = fw_spec.clock.period_reduced;
        fw_spec.clock = fw_spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                fw_spec.scale,
                2.0e6,
                1.0e5,
                period,
                500.0,
            ))
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(
                CamFollowerSpec::polymer_pla_default(),
            ));
        let mut fw_world = SimWorld::new(fw_spec, 22).unwrap();
        fw_world.step_n(2_500);
        let fw_e = fw_world.energy();
        assert!(
            fw_e.first_law_residual().abs() < 1.0e-2,
            "ResonantFlywheel PhysicalCamLumped First-Law residual too large: {:.3e}",
            fw_e.first_law_residual()
        );
        assert!(
            fw_e.clock_train_dissipation > 0.0,
            "dissipative PLA cam must report positive clock_train_dissipation"
        );
        assert!(fw_world.clock_bar_displacements().is_some());
    }

    #[test]
    fn physical_cam_low_base_radius_wedges_while_properly_sized_cam_runs_cleanly() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};
        let base_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let steps_per_cycle =
            (base_spec.clock.period_reduced / base_spec.dt_reduced).round() as u64;

        // Steep low-R0 cam: max pressure angle yields mu_s * tan(alpha) > 1 -> self-locking wedge!
        let mut steep_spec = base_spec.clone();
        let steep_cam = CamFollowerSpec {
            base_radius_strokes: 0.25,
            backlash_strokes: 0.02,
            contact_stiffness_k0: 300.0,
            cam_mu_static: 0.38,
            cam_mu_kinetic: 0.30,
            bar_mass_rods: 4.0,
            desmodromic: true,
        };
        assert!(
            steep_cam.wedge_safety_factor(&steep_spec.clock) < 1.0,
            "steep cam should analytically violate anti-wedging safety factor"
        );
        steep_spec.clock = steep_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(steep_cam));
        let mut steep_world = SimWorld::new(steep_spec, 33).unwrap();
        steep_world.step_n(steps_per_cycle);
        let steep_diag = steep_world.clock_train_diagnostics();
        assert!(
            steep_diag.wedge_steps > 0,
            "steep low-R0 cam must trigger self-locking wedge steps"
        );
        assert!(
            steep_diag.wedged_phase_mask != 0 && steep_diag.worst_wedge.is_some(),
            "steep cam must emit structured CamWedgeDiagnostic"
        );
        assert!(
            steep_diag.peak_skew_strokes > 0.30,
            "wedged follower must stall and accumulate large tracking skew, got {:.3}",
            steep_diag.peak_skew_strokes
        );
        let steep_e = steep_world.energy();
        let steep_scale = steep_e
            .cumulative_clock_work
            .abs()
            .max(steep_e.initial_mechanical.abs())
            .max(1.0);
        let steep_rel = steep_e.first_law_residual().abs() / steep_scale;
        assert!(
            steep_rel < 2.0e-3,
            "First-Law relative error must stay tight even during hard cam wedging: res={:.3e}, work={:.3}, rel={:.3e}",
            steep_e.first_law_residual(),
            steep_e.cumulative_clock_work,
            steep_rel
        );

        // Properly sized cam (R0 = 3.5 strokes): mu_s * tan(alpha) < 1 -> smooth, zero wedging!
        let mut safe_spec = base_spec;
        let safe_cam = CamFollowerSpec {
            base_radius_strokes: 3.5,
            ..steep_cam
        };
        assert!(
            safe_cam.wedge_safety_factor(&safe_spec.clock) > 1.0,
            "properly sized cam should analytically pass anti-wedging safety factor"
        );
        safe_spec.clock = safe_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(safe_cam));
        let mut safe_world = SimWorld::new(safe_spec, 33).unwrap();
        safe_world.step_n(steps_per_cycle);
        let safe_diag = safe_world.clock_train_diagnostics();
        assert_eq!(
            safe_diag.wedge_steps, 0,
            "properly sized cam must run with zero wedging (peak mu*tan(alpha)={:.3})",
            safe_diag.peak_mu_tan_alpha
        );
        assert!(
            safe_diag.peak_skew_strokes < steep_diag.peak_skew_strokes * 0.40,
            "properly sized cam skew ({:.3}) should be much lower than wedged cam ({:.3})",
            safe_diag.peak_skew_strokes,
            steep_diag.peak_skew_strokes
        );
    }

    #[test]
    fn physical_cam_excessive_backlash_increases_clock_skew_and_lag() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};
        let base_spec =
            build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::PolymerMm);
        let steps_per_cycle =
            (base_spec.clock.period_reduced / base_spec.dt_reduced).round() as u64;

        let mut tight_spec = base_spec.clone();
        tight_spec.clock =
            tight_spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(CamFollowerSpec {
                    base_radius_strokes: 2.5,
                    backlash_strokes: 0.0,
                    ..CamFollowerSpec::polymer_pla_default()
                }));
        let mut tight_world = SimWorld::new(tight_spec, 44).unwrap();
        tight_world.step_n(steps_per_cycle);
        let tight_skew = tight_world.clock_train_diagnostics().peak_skew_strokes;

        let mut sloppy_spec = base_spec;
        sloppy_spec.clock =
            sloppy_spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(CamFollowerSpec {
                    base_radius_strokes: 2.5,
                    backlash_strokes: 0.45,
                    ..CamFollowerSpec::polymer_pla_default()
                }));
        let mut sloppy_world = SimWorld::new(sloppy_spec, 44).unwrap();
        sloppy_world.step_n(steps_per_cycle);
        let sloppy_skew = sloppy_world.clock_train_diagnostics().peak_skew_strokes;

        assert!(
            sloppy_skew > tight_skew + 0.15,
            "excessive print backlash must produce measurable tracking lag: tight={tight_skew:.3}, sloppy={sloppy_skew:.3}"
        );
    }

    #[test]
    fn frictionless_desmodromic_cam_retains_sub_kt_adiabatic_scaling() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};
        // Use deterministic noiseless phonon drag (evaluated in 300 K k_B T units) across 4x
        // increasing clock periods to verify true 1/T adiabatic sub-Landauer scaling through
        // the physical frictionless cam-follower train.
        let mut diss_kt = Vec::new();
        for period in [40.0, 160.0, 640.0] {
            let mut spec =
                build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::DiamondNm);
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0,
                drag_kgps: 3.5e-13,
            };
            spec.dt_reduced = 0.005;
            spec.clock.period_reduced = period;
            spec.clock = spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(
                    CamFollowerSpec::frictionless(2.0),
                ));
            let steps_per_cycle = (period / spec.dt_reduced).round() as u64;
            let mut world = SimWorld::new(spec, 55).unwrap();
            world.set_trace_recording(0, 1);
            world.step_n(steps_per_cycle);
            world.reset_energy_counters();
            world.step_n(steps_per_cycle);
            let e = world.energy();
            assert_eq!(e.clock_train_dissipation, 0.0);
            assert!(
                e.first_law_residual().abs() < 1.0e-3,
                "adiabatic frictionless cam First-Law residual at T={period}: {:.3e}",
                e.first_law_residual()
            );
            diss_kt.push(world.scale().energy_in_kt(e.cumulative_dissipation, 300.0));
        }
        assert!(
            diss_kt[1] < diss_kt[0] * 0.45 && diss_kt[2] < diss_kt[1] * 0.45,
            "expected ~1/T adiabatic scaling through frictionless cam: {diss_kt:?}"
        );
        assert!(
            diss_kt[2] < crate::LANDAUER_LIMIT_KT,
            "frictionless desmodromic cam must reach sub-Landauer (< 0.693 kT) at T=640, got {:.4} kT",
            diss_kt[2]
        );
    }

    #[test]
    fn physical_cam_elastic_preserves_first_law_in_kinematic_and_resonant_flywheel_modes() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};

        for use_flywheel in [false, true] {
            let mut spec =
                build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0,
                drag_kgps: 0.0,
            };
            spec.clock.period_reduced = 80.0;
            if use_flywheel {
                spec.clock = spec
                    .clock
                    .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                        spec.scale, 1.0e5, 1.0e9, 80.0, 200.0,
                    ));
            }
            spec.clock = spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamElastic {
                    cam: CamFollowerSpec::frictionless(1.8),
                    bus_segments: 8,
                    axial_stiffness_scale: 0.5,
                });

            let mut world = SimWorld::new(spec, 61).unwrap();
            world.set_trace_recording(0, 1);
            assert!(world.is_physical_clock_train());
            assert!(world.requires_cpu_solver());
            assert_eq!(world.clock_train_diagnostics().bus_segments, 8);
            assert!(world.clock_train_diagnostics().acoustic_transit_ratio > 0.0);

            let steps = (80.0 / world.dt_reduced()).round() as u64;
            world.step_n(steps);

            let e = world.energy();
            let diag = world.clock_train_diagnostics();
            let e_scale = e
                .mechanical()
                .abs()
                .max(e.initial_mechanical.abs())
                .max(e.cumulative_clock_work.abs())
                .max(1.0);
            let rel_res = e.first_law_residual().abs() / e_scale;
            assert!(
                e.first_law_residual().abs() < 1.0e-2 && rel_res < 5.0e-4,
                "PhysicalCamElastic (flywheel={use_flywheel}) First-Law residual too large: {:.3e} (rel={rel_res:.3e})",
                e.first_law_residual()
            );
            assert!(
                diag.peak_axial_skew_strokes > 1.0e-4,
                "expected measurable axial elastic wave skew along 8-segment bus, got {:.3e}",
                diag.peak_axial_skew_strokes
            );
            assert!(world.clock_bar_displacements().is_some());
        }
    }

    #[test]
    fn physical_cam_elastic_compliant_rail_shows_higher_axial_wave_skew_than_stiff_rail() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};

        let make_run = |axial_scale: f64| {
            let mut spec =
                build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0,
                drag_kgps: 3.5e-13,
            };
            spec.clock.period_reduced = 40.0;
            spec.clock = spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamElastic {
                    cam: CamFollowerSpec::diamond_default(),
                    bus_segments: 12,
                    axial_stiffness_scale: axial_scale,
                });
            let mut w = SimWorld::new(spec, 62).unwrap();
            w.set_trace_recording(0, 1);
            let steps = (40.0 / w.dt_reduced()).round() as u64;
            w.step_n(steps);
            w.clock_train_diagnostics()
        };

        let compliant = make_run(0.15);
        let stiff = make_run(6.0);
        assert!(
            compliant.acoustic_transit_ratio > stiff.acoustic_transit_ratio * 4.0,
            "compliant bus must have larger acoustic transit ratio: compliant={:.4}, stiff={:.4}",
            compliant.acoustic_transit_ratio,
            stiff.acoustic_transit_ratio
        );
        assert!(
            compliant.peak_axial_skew_strokes > stiff.peak_axial_skew_strokes * 3.0,
            "compliant elastic bus must exhibit >3x larger axial wave skew than stiff bus: compliant={:.4}, stiff={:.4}",
            compliant.peak_axial_skew_strokes,
            stiff.peak_axial_skew_strokes
        );
    }

    #[test]
    fn physical_cam_elastic_wedges_on_steep_cam_and_runs_cleanly_on_safe_cam() {
        use crate::{MaterialPreset, PresetCircuit, build_preset_circuit};

        let mut steep_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let mut steep_cam = CamFollowerSpec::polymer_pla_default();
        steep_cam.base_radius_strokes = 0.22;
        steep_spec.clock =
            steep_spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamElastic {
                    cam: steep_cam,
                    bus_segments: 6,
                    axial_stiffness_scale: 1.0,
                });
        let mut steep_w = SimWorld::new(steep_spec, 63).unwrap();
        let steps = (steep_w.clock().period_reduced / steep_w.dt_reduced()).round() as u64;
        steep_w.step_n(steps);
        let steep_diag = steep_w.clock_train_diagnostics();
        assert!(
            steep_diag.wedge_steps > 0 && steep_diag.worst_wedge.is_some(),
            "steep R0=0.22 elastic cam must detect self-locking wedging on segment 0"
        );

        let mut safe_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let mut safe_cam = CamFollowerSpec::polymer_pla_default();
        safe_cam.base_radius_strokes = 2.50;
        safe_spec.clock =
            safe_spec
                .clock
                .with_train_mode(ClockTrainPhysicsMode::PhysicalCamElastic {
                    cam: safe_cam,
                    bus_segments: 6,
                    axial_stiffness_scale: 1.0,
                });
        let mut safe_w = SimWorld::new(safe_spec, 63).unwrap();
        safe_w.step_n(steps);
        assert_eq!(safe_w.clock_train_diagnostics().wedge_steps, 0);
    }
}
