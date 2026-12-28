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
use crate::clock::{ClockChannel, ClockDriveMode, ClockSchedule};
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
}

impl EnergyTelemetry {
    /// Total potential energy `U`.
    #[must_use]
    pub fn potential(self) -> f64 {
        self.u_axial + self.u_detent + self.u_stop + self.u_clock + self.u_steric + self.u_actuator
    }

    /// Total mechanical energy `E = K_rods + K_flywheel + K_actuator + U`.
    #[must_use]
    pub fn mechanical(self) -> f64 {
        self.kinetic + self.flywheel_kinetic + self.actuator_kinetic + self.potential()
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
                - self.flywheel_bearing_loss)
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
        world.evaluate_forces_and_potentials(0.0);
        world.energy.kinetic = world.compute_kinetic();
        world.energy.flywheel_kinetic =
            0.5 * world.fw_inertia_red * world.fw_omega * world.fw_omega;
        world.energy.actuator_kinetic = world.compute_actuator_kinetic();
        world.energy.initial_mechanical = world.energy.mechanical();
        world.energy.cumulative_clock_work = 0.0;
        world.energy.external_drive_work = 0.0;
        world.record_trace_frame();
        Ok(world)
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
                    (-gamma_seg * self.dt / m).exp()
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
            hex.rebuild_thermostat(self.scale, self.dt, temp_k, conservative);
        }
        for mech in &mut self.mechanisms {
            mech.rebuild_thermostat(self.scale, self.dt, temp_k, conservative);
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
        self.energy.initial_mechanical = self.energy.mechanical();
        self.energy.cumulative_clock_work = 0.0;
        self.energy.cumulative_dissipation = 0.0;
        self.energy.flywheel_bearing_loss = 0.0;
        self.energy.external_drive_work = 0.0;
        self.energy.flywheel_energy_injected = 0.0;
        self.energy.flywheel_energy_returned = 0.0;
        self.fw_omega_min = self.fw_omega;
        self.fw_omega_max = self.fw_omega;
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

        let dq_step = self.apply_o_step(dt, record_telemetry);
        self.energy.cumulative_dissipation += dq_step;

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
        self.energy.actuator_kinetic = self.compute_actuator_kinetic();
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
        let dt = self.dt;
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

                // 2. O (exact Ornstein-Uhlenbeck thermostat or regularized macro Coulomb friction).
                let dq_step = self.apply_o_step(dt, record_telemetry);
                self.energy.cumulative_dissipation += dq_step;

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

                // 1. Coupled B + A1 for all rods, flywheel rotational DOF, and hexapod tip.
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
                self.fw_omega += half_dt * self.fw_tau_cons * inv_i;
                self.fw_theta += half_dt * self.fw_omega;

                // 2. Midpoint O-step: rod + hexapod thermostat + flywheel Q-factor bearing drag + replenishment drive.
                let dq_step = self.apply_o_step(dt, record_telemetry);
                self.energy.cumulative_dissipation += dq_step;

                let w_before = self.fw_omega;
                let q_eff = quality_factor.max(1.0);
                let gamma_fw = i_red * target_omega.abs() / q_eff;
                let c_fw = (-gamma_fw * dt * inv_i).exp();
                let w_damped = w_before * c_fw;
                let dq_bearing = 0.5 * i_red * (w_before * w_before - w_damped * w_damped);

                // Low-bandwidth replenishment proportional controller keeps mean speed near target_omega
                // while leaving intra-cycle load ripple physically faithful.
                let kp = 0.02 * i_red * target_omega.abs();
                let tau_drv =
                    (kp * (target_omega - w_damped)).clamp(-drive_torque_limit, drive_torque_limit);
                let w_new = w_damped + dt * tau_drv * inv_i;
                let dw_ext = 0.5 * i_red * (w_new * w_new - w_damped * w_damped);

                self.fw_omega = w_new;
                self.energy.flywheel_bearing_loss += dq_bearing;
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
                self.fw_theta += half_dt * self.fw_omega;
                self.time += dt;

                // 4. Recompute conservative rod forces + reaction torque tau_load at (q_{n+1}, theta_{n+1}).
                let tau_prev = self.fw_tau_cons;
                let u_next = (self.fw_theta / TAU).rem_euclid(1.0);
                let clk_next = self.sample_clock_table_at_u(u_next);
                self.evaluate_forces_with_clock(&clk_next, record_telemetry, true);

                // Track elastic/kinetic energy exchanged between flywheel and clock springs.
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
                self.energy.actuator_kinetic = self.compute_actuator_kinetic();
                self.fw_omega += half_dt * self.fw_tau_cons * inv_i;
                self.fw_omega_min = self.fw_omega_min.min(self.fw_omega);
                self.fw_omega_max = self.fw_omega_max.max(self.fw_omega);
                self.energy.flywheel_kinetic = 0.5 * i_red * self.fw_omega * self.fw_omega;
            }
        }

        self.step_count += 1;
        if record_telemetry {
            self.energy.kinetic = self.compute_kinetic();
            if self.trace_capacity > 0 && self.step_count.is_multiple_of(self.trace_stride) {
                self.record_trace_frame();
            }
        }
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

    /// Evaluates only the clock/input spring potential energy at time `t` (used on live input toggles).
    fn evaluate_clock_energy_only(&self, t: f64) -> f64 {
        let clk = self.sample_clock_table_at_u(self.current_cycle_fraction(t));
        let mut u_clk = 0.0;
        for d in &self.drives {
            let qi = self.q[d.seg_idx];
            match d.kind {
                DriveKind::Bidirectional => {
                    let diff = qi - self.clock_from_table(&clk, d.phase, d.channel);
                    u_clk += 0.5 * d.stiffness * diff * diff;
                }
                DriveKind::PushForward => {
                    let s = (self.clock_from_table(&clk, d.phase, d.channel) - qi).max(0.0);
                    u_clk += 0.5 * d.stiffness * s * s;
                }
                DriveKind::ResetBackward => {
                    let s = (qi - (1.0 - self.clock_from_table(&clk, d.phase, d.channel))).max(0.0);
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

    /// Evaluates exact clock work delta `U_clk(q, t_next) - U_clk(q, t_prev)` plus modulated
    /// detent barrier work `U_det(q, t_next) - U_det(q, t_prev)` at frozen midpoint `q`.
    fn clock_work_delta(
        &self,
        prev: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
        next: &(f64, [[f64; 4]; 64], [[f64; 4]; 64]),
    ) -> f64 {
        let mut dw = 0.0;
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

        // 2. Clock and input spring drives (plus analytic reaction torque -dU_clk/dtheta).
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
}
