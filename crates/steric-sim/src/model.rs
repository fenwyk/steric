//! Core geometric, mechanical, and regime specification types for `steric-sim`.

use serde::{Deserialize, Serialize};

use crate::clock::{ClockChannel, ClockSchedule};
use crate::hexapod::HexapodSpec;
use crate::mechanisms::ExternalMechanismSpec;
use crate::steric::StericWallLaw;
use crate::units::UnitScale;

/// Primary sliding axis of a rectilinear rod in 3D stroke-grid coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Axis {
    /// Positive world X axis `[1, 0, 0]`.
    X,
    /// Positive world Y axis `[0, 1, 0]`.
    Y,
    /// Positive world Z axis `[0, 0, 1]`.
    Z,
}

impl Axis {
    /// Unit direction vector `[dx, dy, dz]`.
    #[must_use]
    pub const fn unit_vec(self) -> [f32; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }
}

/// Kinematic motion mode for a mechanical element (`PDK-0` sliding rods vs. `PDK-1` rotary links).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MotionKind {
    /// Rectilinear translation along `axis` by `q * L0` (`PDK-0`).
    Linear(Axis),
    /// Rigid-body rotation around `pivot` about `axis` by `angle_start_rad + q * angle_sweep_rad` (`PDK-1`).
    Rotary {
        /// World-space rotary pivot pin `[x, y, z]` in stroke-grid units.
        pivot: [f32; 3],
        /// Rotation axis (typically [`Axis::Z`] for planar rotary linkages).
        axis: Axis,
        /// Angle in radians when `q = 0`.
        angle_start_rad: f32,
        /// Angular sweep in radians as `q` moves from `0` to `1`.
        angle_sweep_rad: f32,
    },
    /// Parallel 4-bar rotary coupler (`PDK-1` multi-fanout link): rigid bar suspended on two
    /// equal-length rotary cranks anchored at `pivots[0]` and `pivots[1]`, eliminating sliding
    /// sleeves while giving every interlock lobe an identical circular-arc stroke.
    ParallelCrank {
        /// Fixed base pivot positions `[pivot_a, pivot_b]` in stroke-grid units.
        pivots: [[f32; 3]; 2],
        /// Crank arm radius `R` in stroke-grid units.
        crank_radius: f32,
        /// Crank angle in radians when `q = 0`.
        angle_start_rad: f32,
        /// Angular sweep in radians as `q` moves from `0` to `1`.
        angle_sweep_rad: f32,
    },
}

impl MotionKind {
    /// Returns the world-space position of a point `base_pos` (at `q = 0`) for displacement `q`.
    #[must_use]
    pub fn transform_point(self, base_pos: [f32; 3], q: f32) -> [f32; 3] {
        match self {
            Self::Linear(axis) => {
                let d = axis.unit_vec();
                [
                    base_pos[0] + d[0] * q,
                    base_pos[1] + d[1] * q,
                    base_pos[2] + d[2] * q,
                ]
            }
            Self::Rotary {
                pivot,
                angle_start_rad,
                angle_sweep_rad,
                ..
            } => {
                let theta = angle_start_rad + q * angle_sweep_rad;
                let (s, c) = theta.sin_cos();
                let rx = base_pos[0] - pivot[0];
                let ry = base_pos[1] - pivot[1];
                [
                    pivot[0] + c * rx - s * ry,
                    pivot[1] + s * rx + c * ry,
                    base_pos[2],
                ]
            }
            Self::ParallelCrank {
                crank_radius,
                angle_start_rad,
                angle_sweep_rad,
                ..
            } => {
                let (s0, c0) = angle_start_rad.sin_cos();
                let (s1, c1) = (angle_start_rad + q * angle_sweep_rad).sin_cos();
                [
                    base_pos[0] + crank_radius * (c1 - c0),
                    base_pos[1] + crank_radius * (s1 - s0),
                    base_pos[2],
                ]
            }
        }
    }
}

impl Default for MotionKind {
    fn default() -> Self {
        Self::Linear(Axis::X)
    }
}

/// Physical dissipation & environmental regime.
///
/// Conservative mechanics (inertia, axial stiffness, detents, steric contact, clock drive) are
/// shared across all regimes; environmental damping, thermal noise, and friction differ sharply
/// between nanometer diamondoid mechanisms and millimeter 3D-printed mechanisms.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Regime {
    /// Nanometer-scale diamondoid regime: velocity-proportional phonon drag + Langevin `kT` bath.
    Nanoscale {
        /// Bath temperature in kelvin (e.g. `300.0`). Set to `0.0` for noiseless deterministic runs.
        temp_k: f64,
        /// Viscous/phonon drag coefficient per unit rod mass in SI `kg/s`.
        drag_kgps: f64,
    },
    /// Millimeter-scale 3D-printed / macro regime: regularized Coulomb friction + viscous damping.
    Macro {
        /// Static friction coefficient `mu_s` (e.g. `0.25` for PLA-on-PLA).
        static_mu: f64,
        /// Kinetic friction coefficient `mu_k` (e.g. `0.18` for PLA-on-PLA).
        kinetic_mu: f64,
        /// Baseline guide-sleeve normal preload force in SI newtons.
        sleeve_preload_n: f64,
        /// Viscous air/material damping in SI `kg/s`.
        viscous_drag_kgps: f64,
        /// Characteristic velocity scale for smooth tanh friction regularization (`m/s`).
        v_reg_mps: f64,
    },
    /// Monolithic SOI silicon MEMS flexure regime (`~1-2 um` stroke, MHz comb-drive resonant clocks):
    /// compliant folded-beam elastic flexure suspension + hermetic vacuum/air squeeze-film damping
    /// + Langevin thermal bath, with strictly zero sliding-contact Coulomb friction.
    MemsFlexure {
        /// Package temperature in kelvin (e.g. `300.0`). Set to `0.0` for noiseless deterministic runs.
        temp_k: f64,
        /// Viscous squeeze-film damping per shuttle in SI `kg/s` (e.g. `2.0e-9 kg/s` at ~10 Pa, `Q ~ 500`).
        squeeze_drag_kgps: f64,
        /// Conservative folded-beam silicon flexure spring stiffness per shuttle in SI `N/m`.
        flexure_stiffness_npm: f64,
        /// Neutral undeflected flexure rest position in stroke units (`0.5` = symmetric midpoint).
        flexure_rest_stroke: f64,
        /// Nominal lithography flexure beam width in micrometers (`PDK-2` DRC reference).
        flexure_beam_width_um: f64,
        /// Nominal flexure beam segment length in micrometers (`PDK-2` DRC reference).
        flexure_beam_length_um: f64,
    },
}

impl Regime {
    /// Default 300 K diamondoid nanoscale regime calibrated to archived LAMMPS AIREBO
    /// `C(100)-(1x1):2H` ringdown (`tau_drag = 59.04 ps`, `gamma = 5.928e-13 kg/s` for `M0 = 3.5e-23 kg`).
    #[must_use]
    pub const fn diamond_300k() -> Self {
        Self::Nanoscale {
            temp_k: 300.0,
            drag_kgps: crate::calibrate::DIAMOND_100_AIREBO_DRAG_KGPS,
        }
    }

    /// Conservative zero-damping, zero-temperature regime for First-Law invariant checks.
    #[must_use]
    pub const fn conservative() -> Self {
        Self::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 0.0,
        }
    }

    /// Default macro PLA 3D-printed regime calibrated from the archived 0.25 mm coupon incline table.
    #[must_use]
    pub const fn polymer_pla() -> Self {
        Self::Macro {
            static_mu: crate::calibrate::POLYMER_PLA_STATIC_MU,
            kinetic_mu: crate::calibrate::POLYMER_PLA_KINETIC_MU,
            sleeve_preload_n: crate::calibrate::POLYMER_PLA_SLEEVE_PRELOAD_N,
            viscous_drag_kgps: 0.02,
            v_reg_mps: 0.01,
        }
    }

    /// Default `PDK-2` monolithic `<110>` SOI silicon MEMS flexure regime (`300 K`, ~10 Pa vacuum
    /// squeeze-film `Q ~ 500`, `1.0 um` thick folded-beam flexure `w = 0.25 um`, `L_b = 28.0 um`,
    /// `k_flex = 0.12 N/m`, zero sliding-contact friction).
    #[must_use]
    pub const fn silicon_mems() -> Self {
        Self::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 2.0e-9,
            flexure_stiffness_npm: 0.12,
            flexure_rest_stroke: 0.5,
            flexure_beam_width_um: 0.25,
            flexure_beam_length_um: 28.0,
        }
    }

    /// Reference temperature in kelvin (`300.0` for macro display if needed, exact for nanoscale/MEMS).
    #[must_use]
    pub const fn temperature_k(self) -> f64 {
        match self {
            Self::Nanoscale { temp_k, .. } | Self::MemsFlexure { temp_k, .. } => temp_k,
            Self::Macro { .. } => 300.0,
        }
    }
}

/// Functional role of a rod in the circuit (used for visualization, net tracing, and telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RodRole {
    /// External logic input rod (driven directly or held at logic 0/1).
    Input,
    /// Clocked combinational/sequential logic rod.
    Logic,
    /// Primary circuit output rod.
    Output,
    /// Mechanical clock-driver bar.
    ClockBar,
}

/// Specification of a single rectilinear rod in reduced stroke-grid coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RodSpec {
    /// Human-readable rod/signal name (e.g. `"stage0_q"`).
    pub name: String,
    /// Functional role.
    pub role: RodRole,
    /// Sliding axis (for linear rods) or local reference axis (for rotary links).
    pub axis: Axis,
    /// Kinematic motion law (`Linear` for `PDK-0` sliding rods; `Rotary` for `PDK-1` pivoted links).
    #[serde(default)]
    pub motion: MotionKind,
    /// Clock phase index (`0..num_phases`).
    pub phase: usize,
    /// Base origin `[x, y, z]` in stroke-grid units when `q = 0`.
    pub origin: [f32; 3],
    /// Rod length in stroke-grid units.
    pub length: f32,
    /// Cross-section `[width, height]` perpendicular to `axis` in stroke-grid units.
    pub cross_section: [f32; 2],
    /// Number of axial lumped segments (`>= 1`). Use `> 1` for long rods to model acoustic waves.
    pub segments: usize,
    /// Total rod mass in SI kilograms.
    pub mass_kg: f64,
    /// Axial stiffness `E * A / L_total` in SI `N/m` (used when `segments > 1`).
    pub axial_stiffness_npm: f64,
    /// Bistable detent barrier height `E_b` in SI joules (`0.0` = no detent, free adiabatic rod).
    pub detent_barrier_j: f64,
    /// Optional clock phase that adiabatically modulates this rod's detent barrier via
    /// [`ClockChannel::DetentGate`](crate::clock::ClockChannel::DetentGate).
    ///
    /// When `None` (default), `detent_barrier_j` is a static bistable well.
    /// When `Some(phase)`, the barrier scales smoothly by `g_phase(t) in [0, 1]` (zero during
    /// transitions, full height only while settled), preventing thermal escape without snap-through.
    #[serde(default)]
    pub detent_gate_phase: Option<usize>,
    /// Travel limit `[q_min, q_max]` in stroke units (default `[-0.08, 1.08]`).
    pub travel_limits: [f64; 2],
    /// Hard-stop wall stiffness in SI `N/m`.
    pub stop_stiffness_npm: f64,
    /// Initial displacement `q0` in stroke units (`0.0` or `1.0`).
    pub initial_q: f64,
}

impl RodSpec {
    /// Returns a sensible default rod spec scaled for a given [`UnitScale`].
    #[must_use]
    pub fn default_for_scale(
        name: impl Into<String>,
        role: RodRole,
        axis: Axis,
        phase: usize,
        origin: [f32; 3],
        length: f32,
        scale: UnitScale,
    ) -> Self {
        // Stiffness ~ 25 * K0 -> resonant period ~ 1.25 * T0 (fast compared to clock period >= 20 T0).
        let k0 = scale.stiffness_npm();
        Self {
            name: name.into(),
            role,
            axis,
            motion: MotionKind::Linear(axis),
            phase,
            origin,
            length,
            cross_section: [0.32, 0.32],
            segments: 1,
            mass_kg: scale.mass_kg,
            axial_stiffness_npm: 200.0 * k0,
            detent_barrier_j: 0.0,
            detent_gate_phase: None,
            travel_limits: [-0.08, 1.08],
            stop_stiffness_npm: 120.0 * k0,
            initial_q: 0.0,
        }
    }
}

/// Visual/mechanical knob attached to a rod segment (rides along with `q[rod_id]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnobSpec {
    /// Owning rod index in [`CircuitSpec::rods`].
    pub rod: usize,
    /// Local offset `[dx, dy, dz]` from rod origin when `q = 0`, in stroke-grid units.
    pub local_offset: [f32; 3],
    /// Full box extents `[sx, sy, sz]` in stroke-grid units.
    pub size: [f32; 3],
}

/// Coupling type between a power-clock channel and a rod segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriveKind {
    /// Bidirectional elastic spring `U = 0.5 * k * (q - c)^2` (adiabatic retractile / clock bars).
    Bidirectional,
    /// One-sided forward pusher `U = 0.5 * k * max(0, c - q)^2` (pipelined evaluate comb).
    PushForward,
    /// One-sided backward resetter `U = 0.5 * k * max(0, q - (1 - c))^2` (pipelined reset comb).
    ResetBackward,
    /// Fixed input hold spring `U = 0.5 * k * (q - target)^2` (constant input pin).
    ConstantTarget,
}

/// Elastic coupling between a clock channel (or constant input) and a rod segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClockDriveSpec {
    /// Target rod index in [`CircuitSpec::rods`].
    pub rod: usize,
    /// Segment index within the rod (`0` for single-segment rods).
    pub segment: usize,
    /// Clock phase index.
    pub phase: usize,
    /// Clock sub-channel.
    pub channel: ClockChannel,
    /// Spring coupling behavior.
    pub kind: DriveKind,
    /// Constant target displacement in stroke units (used only for [`DriveKind::ConstantTarget`]).
    pub constant_target: f64,
    /// Coupling spring stiffness in SI `N/m`.
    pub stiffness_npm: f64,
}

/// 2-body steric hindrance interlock between two crossing rods `a` and `b`.
///
/// Defines a rounded forbidden rectangle `[a_range.0, a_range.1] x [b_range.0, b_range.1]`
/// in `(q_a, q_b)` configuration space. When `(q_a, q_b)` penetrates this region, a smooth
/// $C^1$ repulsive force pushes both rods out along the minimum-penetration normal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterlockSpec {
    /// First rod index (typically the blocker/input rod).
    pub rod_a: usize,
    /// Segment index on `rod_a`.
    pub seg_a: usize,
    /// Second rod index (typically the gated/output rod).
    pub rod_b: usize,
    /// Segment index on `rod_b`.
    pub seg_b: usize,
    /// Forbidden displacement interval `[a_lo, a_hi]` on `rod_a` in stroke units.
    pub a_range: [f64; 2],
    /// Forbidden displacement interval `[b_lo, b_hi]` on `rod_b` in stroke units.
    pub b_range: [f64; 2],
    /// Corner bevel radius in stroke units (models atomic/chamfer clearance).
    pub bevel_radius: f64,
    /// Repulsive contact stiffness in SI `N/m`.
    pub stiffness_npm: f64,
    /// World-space position `[x, y, z]` of the interlock intersection for contact-glyph rendering.
    pub world_anchor: [f32; 3],
    /// Effective cam/knob pressure angle in radians (`0.0` = orthogonal flat stop; `> 0` models
    /// angled bevels where static friction can wedge at `tan(angle) <= mu_s`).
    pub pressure_angle_rad: f64,
}

/// Static housing / guide rail / sleeve geometry for 3D visualization (toggleable X-ray).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideSpec {
    /// Center `[x, y, z]` in stroke-grid units.
    pub center: [f32; 3],
    /// Full extents `[sx, sy, sz]` in stroke-grid units.
    pub size: [f32; 3],
}

/// Optional human-readable metadata for a logical input or output bus in [`CircuitSpec`].
///
/// Allows domain circuits (medical nanorobot controllers, ALUs, sensor buses) to attach
/// plain-language port titles, tooltips, and named discrete states (`0..2^W`) so `steric-app`
/// renders self-explanatory controls and readouts with zero hardcoded preset wiring.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PortMetadata {
    /// Logical bus or scalar pin name matching `steric-app`'s discovered port name
    /// (e.g. `"o2_env"`, `"cmd"`, `"mode"`, `"fault_in"`).
    pub port: String,
    /// Human-readable display label shown in the workbench (e.g. `"Ambient Blood O₂"`).
    pub label: String,
    /// Optional short engineering description shown in tooltips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional human-readable labels for each discrete integer value `0, 1, 2, …`
    /// (e.g. `["Normal", "Boost", "Purge", "Safe"]` for a 2-bit bus, or `["Off", "On"]` for 1-bit).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub value_labels: Vec<String>,
}

impl PortMetadata {
    /// Creates a [`PortMetadata`] entry for `port` with a human-readable `label`.
    #[must_use]
    pub fn new(port: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            port: port.into(),
            label: label.into(),
            description: None,
            value_labels: Vec::new(),
        }
    }

    /// Attaches a tooltip description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Attaches human-readable discrete value labels (`0, 1, 2, …`).
    #[must_use]
    pub fn with_value_labels<I, S>(mut self, labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.value_labels = labels.into_iter().map(Into::into).collect();
        self
    }
}

/// Complete self-contained mechanical circuit specification ready for simulation and rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitSpec {
    /// Human-readable circuit title.
    pub name: String,
    /// Short engineering description.
    pub description: String,
    /// Characteristic SI-to-reduced unit scale.
    pub scale: UnitScale,
    /// Physical dissipation / thermal regime.
    pub regime: Regime,
    /// Multi-phase clock schedule.
    pub clock: ClockSchedule,
    /// Recommended integrator timestep in reduced time units (`T0`).
    pub dt_reduced: f64,
    /// All moving rods in the circuit.
    pub rods: Vec<RodSpec>,
    /// Visual/mechanical knobs attached to rods.
    pub knobs: Vec<KnobSpec>,
    /// Clock and input spring couplings.
    pub drives: Vec<ClockDriveSpec>,
    /// 2-body steric interlock constraints.
    pub interlocks: Vec<InterlockSpec>,
    /// Static housing / guide rails for visual context.
    pub guides: Vec<GuideSpec>,
    /// Repulsive steric contact wall law (`Linear` default, or `AnharmonicCubic` from MD/MLIP PMF).
    #[serde(default)]
    pub steric_wall_law: StericWallLaw,
    /// Optional human-readable port labels, tooltips, and discrete state names for UI rendering.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub io_metadata: Vec<PortMetadata>,
    /// Optional coupled overhead XY gantry + 6-DOF diamondoid Stewart Platform hexapod actuator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexapod_actuator: Option<HexapodSpec>,
    /// Optional coupled external nanomechanical assemblies (sorting rotors, linear valves,
    /// articulated robotic arms, and data-driven custom visual rigs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mechanisms: Vec<ExternalMechanismSpec>,
}

impl CircuitSpec {
    /// Attaches human-readable [`PortMetadata`] entries to this circuit specification.
    #[must_use]
    pub fn with_io_metadata(mut self, io_metadata: Vec<PortMetadata>) -> Self {
        self.io_metadata = io_metadata;
        self
    }

    /// Attaches a coupled 6-DOF diamondoid Stewart Platform hexapod actuator specification.
    #[must_use]
    pub fn with_hexapod_actuator(mut self, hexapod: HexapodSpec) -> Self {
        self.hexapod_actuator = Some(hexapod);
        self
    }

    /// Attaches coupled external nanomechanical assemblies to this circuit specification.
    #[must_use]
    pub fn with_mechanisms(mut self, mechanisms: Vec<ExternalMechanismSpec>) -> Self {
        self.mechanisms = mechanisms;
        self
    }

    /// Looks up optional [`PortMetadata`] for a logical bus or scalar port name.
    #[must_use]
    pub fn port_metadata(&self, port: &str) -> Option<&PortMetadata> {
        self.io_metadata.iter().find(|m| m.port == port)
    }

    /// Serializes this circuit specification to pretty-printed JSON.
    ///
    /// # Errors
    /// Returns a `serde_json::Error` if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserializes a circuit specification from JSON.
    ///
    /// # Errors
    /// Returns a `serde_json::Error` if the JSON is malformed or missing required fields.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}
