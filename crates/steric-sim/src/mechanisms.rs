//! Generalized closed-loop external nanomechanical assemblies coupled two-way to `steric-sim`.
//!
//! Provides a closed static Rust enum ([`ExternalMechanismSpec`]) for data-driven external
//! mechanisms declared directly on [`CircuitSpec::mechanisms`](crate::CircuitSpec::mechanisms):
//!
//! - [`SortingRotorSpec`]: Diamondoid molecular sorting rotor / turbine clutched directly to a
//!   circuit output rod (`theta`, `omega`, inertia, bearing drag, cumulative quanta pumped).
//! - [`LinearValveSpec`]: Reciprocating diamondoid ballast / pressure valve piston coupled via a
//!   conservative two-way elastic linkage to an output rod.
//! - [`ArticulatedArmSpec`]: Side-mounted Drexlerian 3-DOF turret + 2-link articulated diamondoid
//!   boom with analytical inverse kinematics, triggered live by a circuit output rod.
//! - [`CustomVisualRigSpec`]: Data-driven rigid-body visual primitives attached statically, to a
//!   named rod, or to any named coupled mechanism's moving frame—allowing downstream crates (such
//!   as `nanofoundry` or exported `eutactic` link kits) to author domain-specific 3D hardware
//!   purely in JSON with zero renderer code changes.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::hexapod::{HexapodSnapshot, rod_actuator_lug_pos_and_tangent};
use crate::model::{Axis, CircuitSpec, MotionKind};
use crate::units::{BOLTZMANN_J_PER_K, UnitScale};

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> (f64, f64) {
    let span = (edge1 - edge0).max(1.0e-9);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    let val = t * t * (3.0 - 2.0 * t);
    let deriv = if x > edge0 && x < edge1 {
        6.0 * t * (1.0 - t) / span
    } else {
        0.0
    };
    (val, deriv)
}

#[inline]
fn quintic(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Resolves a logical rod or signal name against a [`CircuitSpec`], supporting exact names,
/// dual-rail positive rails (`<name>_p`), and fan-out clones (`<name>_p_fo0` / `<name>_fo0`).
#[must_use]
pub fn resolve_rod_by_name(circuit: &CircuitSpec, name: &str) -> Option<usize> {
    if let Some(idx) = circuit.rods.iter().position(|r| r.name == name) {
        return Some(idx);
    }
    let pos_name = format!("{name}_p");
    if let Some(idx) = circuit.rods.iter().position(|r| r.name == pos_name) {
        return Some(idx);
    }
    let pos_fo0 = format!("{name}_p_fo0");
    if let Some(idx) = circuit.rods.iter().position(|r| r.name == pos_fo0) {
        return Some(idx);
    }
    let fo0 = format!("{name}_fo0");
    circuit.rods.iter().position(|r| r.name == fo0)
}

/// Specification for a diamondoid molecular sorting rotor / turbine clutched to an output rod.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortingRotorSpec {
    /// Unique machine-readable mechanism identifier (used by [`RigAttachment::Mechanism`]).
    pub id: String,
    /// Plain-language display title shown in the workbench UI (e.g. `"O₂ Intake Rotor Bank"`).
    pub label: String,
    /// Name of the driving clutch rod (e.g. `"o2_load"` or `"o2_load_p"`).
    pub clutch_rod_name: String,
    /// When `true`, engages the clutch when the rod is at logic `0` instead of `1`.
    #[serde(default)]
    pub invert_clutch: bool,
    /// World-space hub mount center `[x, y, z]` in stroke units.
    pub mount_pos: [f32; 3],
    /// Spin axis of the rotor hub (`Axis::Z` for vertical carousel, `X`/`Y` for drum rotor).
    #[serde(default = "default_z_axis")]
    pub axis: Axis,
    /// Outer rotor wheel radius in stroke units.
    pub radius_stroke: f64,
    /// Rotor drum height/thickness along `axis` in stroke units.
    pub thickness_stroke: f64,
    /// Number of molecular binding-site pockets around the perimeter (`4..=24`).
    pub pocket_count: u8,
    /// Effective rotational inertia in SI `kg·m²` (`<= 0.0` = auto-scale `0.5 * M * R²`).
    #[serde(default)]
    pub inertia_kg_m2: f64,
    /// Target angular velocity when clutched in (reduced `rad / T0`).
    pub target_omega_rad_per_t0: f64,
    /// Applied shaft drive torque when clutched in (reduced torque units).
    pub drive_torque_reduced: f64,
    /// Viscous bearing/fluid drag coefficient (reduced `I / T0`).
    pub drag_reduced: f64,
    /// Compliant clutch yoke engagement stiffness in SI `N/m` (feeds reaction load onto clutch rod).
    pub clutch_stiffness_npm: f64,
    /// Display RGB tint `[r, g, b]` in `0.0..=1.0` for the rotor rim and binding-site indicators.
    pub color_rgb: [f32; 3],
    /// Plain-language unit label for pumped quanta (e.g. `"O₂"`, `"CO₂"`, `"quanta"`).
    #[serde(default = "default_quanta_unit")]
    pub quanta_unit: String,
}

const fn default_z_axis() -> Axis {
    Axis::Z
}

fn default_quanta_unit() -> String {
    "quanta".to_owned()
}

/// Specification for a reciprocating diamondoid valve / ballast piston coupled to an output rod.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearValveSpec {
    /// Unique machine-readable mechanism identifier.
    pub id: String,
    /// Plain-language display title (e.g. `"Water Ballast Valve"`).
    pub label: String,
    /// Name of the driving output rod (e.g. `"ballast"` or `"ballast_p"`).
    pub drive_rod_name: String,
    /// World-space closed-position mount center `[x, y, z]` in stroke units.
    pub mount_pos: [f32; 3],
    /// Translation axis of the reciprocating diamondoid piston.
    pub axis: Axis,
    /// Full physical travel stroke in stroke units when the driving rod moves `0 -> 1`.
    pub stroke_length: f64,
    /// Outer valve manifold housing dimensions `[sx, sy, sz]` in stroke units.
    pub housing_size: [f32; 3],
    /// Effective piston mass in SI kilograms (`<= 0.0` = auto-scale `2.0 * scale.mass_kg`).
    #[serde(default)]
    pub mass_kg: f64,
    /// Conservative two-way pilot-spool coupling stiffness referred to the driving output rod in SI `N/m`.
    pub coupling_stiffness_npm: f64,
    /// Return-seat bias spring stiffness referred to the driving output rod in SI `N/m`
    /// (holds piston seated when rod is `0`, independent of visual `stroke_length`).
    pub return_stiffness_npm: f64,
    /// Display RGB accent color `[r, g, b]` in `0.0..=1.0`.
    pub color_rgb: [f32; 3],
}

/// Specification for a side-mounted Drexlerian 3-DOF articulated diamondoid robotic arm
/// (turret yaw + shoulder/elbow boom + wrist gripper), triggered live by an output rod.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArticulatedArmSpec {
    /// Unique machine-readable mechanism identifier.
    pub id: String,
    /// Plain-language display title (e.g. `"Glucose Fuel-Cell Feeder Arm"`).
    pub label: String,
    /// Optional trigger rod name (`q > 0.6` runs active pick-and-place strokes; `None` = idle).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_rod_name: Option<String>,
    /// World-space pedestal base mount `[x, y, z]` in stroke units.
    pub base_pos: [f32; 3],
    /// Height of the vertical turret pedestal column from `base_pos.z` to shoulder joint.
    pub pedestal_height: f64,
    /// Upper boom segment length in stroke units.
    pub upper_len: f64,
    /// Forearm boom segment length in stroke units.
    pub forearm_len: f64,
    /// Downward wrist + gripper length in stroke units.
    pub wrist_len: f64,
    /// Parked end-effector world position `[x, y, z]` when inactive.
    pub home_tip: [f32; 3],
    /// Active target work position `[x, y, z]` reached on each triggered stroke.
    pub work_tip: [f32; 3],
    /// Effective dynamical end-effector mass in SI kilograms (`<= 0.0` = auto `3.0 * M0`).
    #[serde(default)]
    pub tip_mass_kg: f64,
    /// Effective Cartesian servo compliance stiffness in SI `N/m`.
    pub stiffness_npm: f64,
    /// Display RGB accent color `[r, g, b]` in `0.0..=1.0`.
    pub color_rgb: [f32; 3],
}

/// Primitive geometry shape supported by [`RigidVisualPrimitive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualShape {
    /// Chamfered CAD box (`[-0.5, 0.5]^3`).
    Box,
    /// Z-aligned beveled cylinder (`z ∈ [-0.5, 0.5]`, `r = 0.5`).
    CylinderZ,
    /// Y-aligned beveled cylinder (`y ∈ [-0.5, 0.5]`, `r = 0.5`).
    CylinderY,
    /// Hollow machined ring around the Y axis (rotate `pi/2` around X for horizontal XY ring).
    RingY,
    /// Faceted diamondoid octahedron (`[-0.5, 0.5]^3`).
    Octahedron,
}

/// One data-driven 3D rigid primitive inside a [`CustomVisualRigSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigidVisualPrimitive {
    /// Geometry primitive type.
    pub shape: VisualShape,
    /// Local center `[x, y, z]` relative to the parent attachment frame.
    pub local_center: [f32; 3],
    /// Local full extents `[sx, sy, sz]` in stroke units.
    pub size: [f32; 3],
    /// Optional local XYZ Euler rotation `[rx, ry, rz]` in radians.
    #[serde(default)]
    pub local_euler_rad: [f32; 3],
    /// Albedo RGB color `[r, g, b]` in `0.0..=1.0`.
    pub color_rgb: [f32; 3],
    /// Optional emissive/specular glow intensity in `0.0..=1.0`.
    #[serde(default)]
    pub glow: f32,
}

/// Attachment anchor for a [`CustomVisualRigSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RigAttachment {
    /// Fixed in world stroke-grid coordinates.
    WorldStatic {
        /// World translation `[x, y, z]`.
        position: [f32; 3],
        /// World XYZ Euler rotation `[rx, ry, rz]` in radians.
        #[serde(default)]
        euler_rad: [f32; 3],
    },
    /// Dynamically rides on a named circuit rod's physical displacement (`Linear`/`Rotary`/`ParallelCrank`).
    Rod {
        /// Name of the rod to track.
        rod_name: String,
    },
    /// Dynamically rides on a coupled mechanism's transform frame (`slot = 0` static base/housing,
    /// `slot = 1` moving rotor/piston/end-effector). Use `mechanism_id = "hexapod"` to attach to
    /// the coupled 6-DOF Stewart hexapod (`slot = 0` XY carriage, `slot = 1` moving platform).
    Mechanism {
        /// Target mechanism `id` (or `"hexapod"`).
        mechanism_id: String,
        /// Transform slot (`0` = base/housing, `1` = primary moving link).
        #[serde(default = "default_moving_slot")]
        slot: u8,
    },
}

const fn default_moving_slot() -> u8 {
    1
}

/// Data-driven custom 3D rigid-body visual rig declared directly in `CircuitSpec` JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomVisualRigSpec {
    /// Unique machine-readable rig identifier.
    pub id: String,
    /// Plain-language display title.
    pub label: String,
    /// World, rod, or coupled-mechanism parent frame.
    pub attach_to: RigAttachment,
    /// Ordered rigid primitives rendered in the attached frame.
    pub primitives: Vec<RigidVisualPrimitive>,
}

/// Closed static enum of external nanomechanical assemblies coupled to [`SimWorld`](crate::SimWorld).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExternalMechanismSpec {
    /// Diamondoid molecular sorting rotor clutched to an output rod.
    SortingRotor(SortingRotorSpec),
    /// Reciprocating diamondoid valve/ballast piston coupled to an output rod.
    LinearValve(LinearValveSpec),
    /// Drexlerian 3-DOF articulated robotic arm triggered by an output rod.
    ArticulatedArm(ArticulatedArmSpec),
    /// Data-driven custom 3D rigid visual rig attached statically, to a rod, or to a mechanism.
    CustomVisualRig(CustomVisualRigSpec),
}

impl ExternalMechanismSpec {
    /// Returns the mechanism's unique identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::SortingRotor(s) => &s.id,
            Self::LinearValve(s) => &s.id,
            Self::ArticulatedArm(s) => &s.id,
            Self::CustomVisualRig(s) => &s.id,
        }
    }

    /// Returns the mechanism's plain-language display title.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::SortingRotor(s) => &s.label,
            Self::LinearValve(s) => &s.label,
            Self::ArticulatedArm(s) => &s.label,
            Self::CustomVisualRig(s) => &s.label,
        }
    }
}

/// Live or trace-recorded snapshot of one coupled external mechanism for 3D rendering & UI HUD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MechanismSnapshot {
    /// Live state of a coupled diamondoid molecular sorting rotor.
    SortingRotor {
        /// Unique mechanism identifier.
        id: String,
        /// Plain-language display title.
        label: String,
        /// World-space mount center `[x, y, z]`.
        mount_pos: [f32; 3],
        /// Spin axis.
        axis: Axis,
        /// Rotor wheel radius in stroke units.
        radius_stroke: f32,
        /// Rotor drum thickness in stroke units.
        thickness_stroke: f32,
        /// Number of perimeter binding-site pockets.
        pocket_count: u8,
        /// Current cumulative rotation angle in radians.
        theta_rad: f32,
        /// Current angular velocity in reduced `rad / T0`.
        omega_rad_per_t0: f32,
        /// Smooth clutch engagement fraction in `[0.0, 1.0]`.
        clutch_engaged: f32,
        /// Cumulative molecular quanta pumped since `t = 0`.
        quanta_pumped: u64,
        /// Unit label for pumped quanta.
        quanta_unit: String,
        /// Display RGB color.
        color_rgb: [f32; 3],
        /// Live world-space position of the coupled driving output rod lug (for mechanical linkage rendering).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drive_rod_pos: Option<[f32; 3]>,
    },
    /// Live state of a coupled reciprocating diamondoid valve piston.
    LinearValve {
        /// Unique mechanism identifier.
        id: String,
        /// Plain-language display title.
        label: String,
        /// World-space closed-position mount center `[x, y, z]`.
        mount_pos: [f32; 3],
        /// Translation axis.
        axis: Axis,
        /// Full physical travel stroke in stroke units.
        stroke_length: f32,
        /// Valve manifold housing dimensions `[sx, sy, sz]`.
        housing_size: [f32; 3],
        /// Live physical piston displacement in stroke units.
        position_stroke: f32,
        /// Normalized open fraction in `[0.0, 1.0]`.
        open_fraction: f32,
        /// Display RGB color.
        color_rgb: [f32; 3],
        /// Live world-space position of the coupled driving output rod lug (for mechanical linkage rendering).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drive_rod_pos: Option<[f32; 3]>,
    },
    /// Live solved 3-DOF IK state of a Drexlerian articulated diamondoid robotic arm.
    ArticulatedArm {
        /// Unique mechanism identifier.
        id: String,
        /// Plain-language display title.
        label: String,
        /// Whether the trigger output rod is currently activating the arm.
        active: bool,
        /// Solved world-space pedestal base `[x, y, z]`.
        base_pos: [f32; 3],
        /// Solved world-space shoulder pivot `[x, y, z]`.
        shoulder_pos: [f32; 3],
        /// Solved world-space elbow pivot `[x, y, z]`.
        elbow_pos: [f32; 3],
        /// Solved world-space wrist pivot `[x, y, z]`.
        wrist_pos: [f32; 3],
        /// Live dynamical world-space end-effector tip `[x, y, z]`.
        tip_pos: [f32; 3],
        /// Turret base yaw angle in radians.
        turret_yaw_rad: f32,
        /// Cumulative completed pick/feed cycles.
        cycles_completed: u64,
        /// Display RGB color.
        color_rgb: [f32; 3],
        /// Live world-space position of the coupled trigger output rod lug (for mechanical linkage rendering).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drive_rod_pos: Option<[f32; 3]>,
    },
    /// Live resolved world transform + primitives for a data-driven custom visual rig.
    CustomVisualRig {
        /// Unique rig identifier.
        id: String,
        /// Plain-language display title.
        label: String,
        /// Resolved parent world translation `[x, y, z]`.
        anchor_pos: [f32; 3],
        /// Resolved parent world XYZ Euler rotation `[rx, ry, rz]` in radians.
        anchor_euler_rad: [f32; 3],
        /// Custom visual primitives in the anchor's local frame.
        primitives: Vec<RigidVisualPrimitive>,
    },
}

impl MechanismSnapshot {
    /// Returns the mechanism's unique identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::SortingRotor { id, .. }
            | Self::LinearValve { id, .. }
            | Self::ArticulatedArm { id, .. }
            | Self::CustomVisualRig { id, .. } => id,
        }
    }

    /// Returns the mechanism's plain-language display title.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::SortingRotor { label, .. }
            | Self::LinearValve { label, .. }
            | Self::ArticulatedArm { label, .. }
            | Self::CustomVisualRig { label, .. } => label,
        }
    }

    /// Returns a representative 3D world focus point & framing radius for camera inspection.
    #[must_use]
    pub fn focus_bounds(&self) -> ([f32; 3], f32) {
        match self {
            Self::SortingRotor {
                mount_pos,
                radius_stroke,
                ..
            } => (*mount_pos, radius_stroke.max(3.0) * 3.0),
            Self::LinearValve {
                mount_pos,
                housing_size,
                stroke_length,
                ..
            } => {
                let r = housing_size[0]
                    .max(housing_size[1])
                    .max(*stroke_length)
                    .max(3.0);
                (*mount_pos, r * 3.0)
            }
            Self::ArticulatedArm {
                base_pos, tip_pos, ..
            } => {
                let mid = [
                    0.5 * (base_pos[0] + tip_pos[0]),
                    0.5 * (base_pos[1] + tip_pos[1]),
                    0.5 * (base_pos[2] + tip_pos[2]),
                ];
                let dx = tip_pos[0] - base_pos[0];
                let dy = tip_pos[1] - base_pos[1];
                let dz = tip_pos[2] - base_pos[2];
                let span = (dx * dx + dy * dy + dz * dz).sqrt().max(6.0);
                (mid, span * 2.2)
            }
            Self::CustomVisualRig { anchor_pos, .. } => (*anchor_pos, 18.0),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SortingRotorRuntime {
    spec: SortingRotorSpec,
    clutch_rod: Option<usize>,
    inertia_red: f64,
    inv_inertia: f64,
    clutch_k_red: f64,
    theta: f64,
    omega: f64,
    last_engage: f64,
    total_abs_angle: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct LinearValveRuntime {
    spec: LinearValveSpec,
    drive_rod: Option<usize>,
    mass_red: f64,
    inv_mass: f64,
    k_couple: f64,
    k_return: f64,
    ou_c: f64,
    ou_sigma: f64,
    x: f64,
    v: f64,
    f_cons: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct ArticulatedArmRuntime {
    spec: ArticulatedArmSpec,
    trigger_rod: Option<usize>,
    mass_red: f64,
    inv_mass: f64,
    k_eff: f64,
    ou_c: f64,
    ou_sigma: f64,
    tip_pos: [f64; 3],
    tip_vel: [f64; 3],
    tip_force: [f64; 3],
    cmd_pos: [f64; 3],
    active: bool,
    retrigger_armed: bool,
    cycle_phase: f64,
    going_forward: bool,
    cycles_completed: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct CustomVisualRigRuntime {
    spec: CustomVisualRigSpec,
    resolved_rod: Option<usize>,
}

/// Internal runtime variant for one coupled external mechanism inside [`SimWorld`](crate::SimWorld).
#[derive(Debug, Clone)]
pub(crate) enum MechanismRuntime {
    SortingRotor(SortingRotorRuntime),
    LinearValve(LinearValveRuntime),
    ArticulatedArm(ArticulatedArmRuntime),
    CustomVisualRig(CustomVisualRigRuntime),
}

impl MechanismRuntime {
    #[must_use]
    pub(crate) fn from_spec(
        spec: ExternalMechanismSpec,
        circuit: &CircuitSpec,
        scale: UnitScale,
        dt: f64,
        temp_k: f64,
        conservative: bool,
    ) -> Self {
        match spec {
            ExternalMechanismSpec::SortingRotor(s) => {
                let clutch_rod = resolve_rod_by_name(circuit, &s.clutch_rod_name);
                let i_si = if s.inertia_kg_m2 > 0.0 {
                    s.inertia_kg_m2
                } else {
                    let r_m = s.radius_stroke.max(1.0) * scale.length_m;
                    0.5 * (6.0 * scale.mass_kg) * r_m * r_m
                };
                let i_unit = scale.mass_kg * scale.length_m * scale.length_m;
                let inertia_red = (i_si / i_unit).max(0.25);
                let clutch_k_red = scale.stiffness_to_reduced(s.clutch_stiffness_npm).max(0.0);
                Self::SortingRotor(SortingRotorRuntime {
                    spec: s,
                    clutch_rod,
                    inertia_red,
                    inv_inertia: 1.0 / inertia_red,
                    clutch_k_red,
                    theta: 0.0,
                    omega: 0.0,
                    last_engage: 0.0,
                    total_abs_angle: 0.0,
                })
            }
            ExternalMechanismSpec::LinearValve(s) => {
                let drive_rod = resolve_rod_by_name(circuit, &s.drive_rod_name);
                let m_si = if s.mass_kg > 0.0 {
                    s.mass_kg
                } else {
                    2.0 * scale.mass_kg
                };
                let mass_red = scale.mass_to_reduced(m_si).max(0.2);
                let k_couple = scale
                    .stiffness_to_reduced(s.coupling_stiffness_npm)
                    .max(1.0e-4);
                let k_return = scale.stiffness_to_reduced(s.return_stiffness_npm).max(0.0);
                let mut rt = LinearValveRuntime {
                    spec: s,
                    drive_rod,
                    mass_red,
                    inv_mass: 1.0 / mass_red,
                    k_couple,
                    k_return,
                    ou_c: 1.0,
                    ou_sigma: 0.0,
                    x: 0.0,
                    v: 0.0,
                    f_cons: 0.0,
                };
                rt.rebuild_thermostat(scale, dt, temp_k, conservative);
                Self::LinearValve(rt)
            }
            ExternalMechanismSpec::ArticulatedArm(s) => {
                let trigger_rod = s
                    .trigger_rod_name
                    .as_deref()
                    .and_then(|name| resolve_rod_by_name(circuit, name));
                let m_si = if s.tip_mass_kg > 0.0 {
                    s.tip_mass_kg
                } else {
                    3.0 * scale.mass_kg
                };
                let mass_red = scale.mass_to_reduced(m_si).max(0.2);
                let k_eff = scale.stiffness_to_reduced(s.stiffness_npm).max(0.5);
                let home = [
                    f64::from(s.home_tip[0]),
                    f64::from(s.home_tip[1]),
                    f64::from(s.home_tip[2]),
                ];
                let mut rt = ArticulatedArmRuntime {
                    spec: s,
                    trigger_rod,
                    mass_red,
                    inv_mass: 1.0 / mass_red,
                    k_eff,
                    ou_c: 1.0,
                    ou_sigma: 0.0,
                    tip_pos: home,
                    tip_vel: [0.0; 3],
                    tip_force: [0.0; 3],
                    cmd_pos: home,
                    active: false,
                    retrigger_armed: false,
                    cycle_phase: 0.0,
                    going_forward: true,
                    cycles_completed: 0,
                };
                rt.rebuild_thermostat(scale, dt, temp_k, conservative);
                Self::ArticulatedArm(rt)
            }
            ExternalMechanismSpec::CustomVisualRig(s) => {
                let resolved_rod = match &s.attach_to {
                    RigAttachment::Rod { rod_name } => resolve_rod_by_name(circuit, rod_name),
                    _ => None,
                };
                Self::CustomVisualRig(CustomVisualRigRuntime {
                    spec: s,
                    resolved_rod,
                })
            }
        }
    }

    pub(crate) fn rebuild_thermostat(
        &mut self,
        scale: UnitScale,
        dt: f64,
        temp_k: f64,
        conservative: bool,
    ) {
        match self {
            Self::LinearValve(v) => v.rebuild_thermostat(scale, dt, temp_k, conservative),
            Self::ArticulatedArm(a) => a.rebuild_thermostat(scale, dt, temp_k, conservative),
            Self::SortingRotor(_) | Self::CustomVisualRig(_) => {}
        }
    }

    /// B + A1 half-kick and half-drift step.
    pub(crate) fn step_b_a1(&mut self, half_dt: f64) {
        match self {
            Self::SortingRotor(r) => {
                let dtheta = half_dt * r.omega;
                r.theta += dtheta;
                r.total_abs_angle += dtheta.abs();
            }
            Self::LinearValve(v) => {
                v.v += half_dt * v.f_cons * v.inv_mass;
                v.x += half_dt * v.v;
            }
            Self::ArticulatedArm(a) => {
                for i in 0..3 {
                    a.tip_vel[i] += half_dt * a.tip_force[i] * a.inv_mass;
                    a.tip_pos[i] += half_dt * a.tip_vel[i];
                }
            }
            Self::CustomVisualRig(_) => {}
        }
    }

    /// Midpoint O-step (damping, thermal bath, and external shaft/command work), returning
    /// `(dq_dissipation, dw_external_work)`.
    pub(crate) fn step_midpoint(
        &mut self,
        dt: f64,
        period_reduced: f64,
        conservative: bool,
        rod_q: &impl Fn(usize) -> f64,
        sample_normal: &mut impl FnMut() -> f64,
    ) -> (f64, f64) {
        match self {
            Self::SortingRotor(r) => {
                if conservative {
                    return (0.0, 0.0);
                }
                let q_eff = r.clutch_rod.map_or(0.0, |idx| {
                    let q = rod_q(idx);
                    if r.spec.invert_clutch { 1.0 - q } else { q }
                });
                let (engage, _) = smoothstep(0.30, 0.70, q_eff);
                r.last_engage = engage;

                let w_before = r.omega;
                let base_drag = r.spec.drag_reduced.max(0.0);
                let brake_drag = r.inertia_red / (0.30 * period_reduced.max(20.0));
                let gamma_eff = base_drag + (1.0 - engage) * brake_drag;
                let c = (-gamma_eff * dt * r.inv_inertia).exp();
                let w_damped = w_before * c;
                let dq = 0.5 * r.inertia_red * (w_before * w_before - w_damped * w_damped);

                let target = r.spec.target_omega_rad_per_t0;
                let err_frac = ((target - w_damped) / target.abs().max(1.0e-6)).clamp(-1.0, 1.0);
                let tau_drv = engage * r.spec.drive_torque_reduced * err_frac;
                let w_new = w_damped + dt * tau_drv * r.inv_inertia;
                let dw = 0.5 * r.inertia_red * (w_new * w_new - w_damped * w_damped);
                r.omega = w_new;
                (dq, dw)
            }
            Self::LinearValve(v) => {
                if v.ou_c >= 1.0 && v.ou_sigma <= 0.0 {
                    return (0.0, 0.0);
                }
                let v_old = v.v;
                let v_new = if v.ou_sigma > 0.0 {
                    v.ou_c * v_old + v.ou_sigma * sample_normal()
                } else {
                    v.ou_c * v_old
                };
                v.v = v_new;
                let dq = 0.5 * v.mass_red * (v_old * v_old - v_new * v_new);
                (dq, 0.0)
            }
            Self::ArticulatedArm(a) => {
                let mut dq = 0.0;
                if a.ou_c < 1.0 || a.ou_sigma > 0.0 {
                    for slot in &mut a.tip_vel {
                        let v_old = *slot;
                        let v_new = if a.ou_sigma > 0.0 {
                            a.ou_c * v_old + a.ou_sigma * sample_normal()
                        } else {
                            a.ou_c * v_old
                        };
                        dq += 0.5 * a.mass_red * (v_old * v_old - v_new * v_new);
                        *slot = v_new;
                    }
                }
                let u_before = a.spring_energy();
                let trig = a.trigger_rod.is_some_and(|idx| rod_q(idx) > 0.60);
                if trig {
                    a.retrigger_armed = true;
                }
                if !a.active && a.retrigger_armed {
                    a.active = true;
                    a.going_forward = true;
                    a.retrigger_armed = false;
                }
                let period = period_reduced.max(20.0);
                let home = [
                    f64::from(a.spec.home_tip[0]),
                    f64::from(a.spec.home_tip[1]),
                    f64::from(a.spec.home_tip[2]),
                ];
                let work = [
                    f64::from(a.spec.work_tip[0]),
                    f64::from(a.spec.work_tip[1]),
                    f64::from(a.spec.work_tip[2]),
                ];
                if a.active {
                    let step = dt / (0.60 * period);
                    if a.going_forward {
                        a.cycle_phase += step;
                        if a.cycle_phase >= 1.0 {
                            a.cycle_phase = 1.0;
                            a.going_forward = false;
                        }
                    } else {
                        a.cycle_phase -= step;
                        if a.cycle_phase <= 0.0 {
                            a.cycle_phase = 0.0;
                            a.going_forward = true;
                            a.cycles_completed = a.cycles_completed.saturating_add(1);
                            if a.retrigger_armed {
                                a.retrigger_armed = false;
                            } else {
                                a.active = false;
                            }
                        }
                    }
                }
                a.cmd_pos = v3_lerp(home, work, quintic(a.cycle_phase));
                let u_after = a.spring_energy();
                (dq, u_after - u_before)
            }
            Self::CustomVisualRig(_) => (0.0, 0.0),
        }
    }

    /// Second half-drift A2.
    pub(crate) fn step_a2(&mut self, half_dt: f64) {
        match self {
            Self::SortingRotor(r) => {
                let dtheta = half_dt * r.omega;
                r.theta += dtheta;
                r.total_abs_angle += dtheta.abs();
            }
            Self::LinearValve(v) => {
                v.x += half_dt * v.v;
            }
            Self::ArticulatedArm(a) => {
                for i in 0..3 {
                    a.tip_pos[i] += half_dt * a.tip_vel[i];
                }
            }
            Self::CustomVisualRig(_) => {}
        }
    }

    /// Evaluates conservative potential energy and two-way generalized forces on both the
    /// mechanism and any coupled circuit rod, returning potential energy `U_mech`.
    pub(crate) fn evaluate_forces(
        &mut self,
        rod_seg_start: &impl Fn(usize) -> usize,
        q: &[f64],
        f_cons: &mut [f64],
    ) -> f64 {
        match self {
            Self::SortingRotor(r) => {
                let Some(rod_idx) = r.clutch_rod else {
                    return 0.0;
                };
                let seg = rod_seg_start(rod_idx);
                if seg >= q.len() {
                    return 0.0;
                }
                let q_raw = q[seg];
                let (q_eff, sign) = if r.spec.invert_clutch {
                    (1.0 - q_raw, -1.0)
                } else {
                    (q_raw, 1.0)
                };
                let (engage, d_engage) = smoothstep(0.30, 0.70, q_eff);
                r.last_engage = engage;
                let u_clutch = 0.5 * r.clutch_k_red * engage * engage;
                let f_rod = -r.clutch_k_red * engage * d_engage * sign;
                f_cons[seg] += f_rod;
                u_clutch
            }
            Self::LinearValve(v) => {
                // Rod-referred 1:1 pilot spool coordinate `v.x ∈ [0, 1]` coupled conservatively
                // to the output rod so visual `stroke_length` scaling never reflects `s²` stiffness
                // back onto a nanoscale logic rod.
                let mut u = 0.5 * v.k_return * v.x * v.x;
                let mut f_piston = -v.k_return * v.x;
                if let Some(rod_idx) = v.drive_rod {
                    let seg = rod_seg_start(rod_idx);
                    if seg < q.len() {
                        let diff = v.x - q[seg];
                        u += 0.5 * v.k_couple * diff * diff;
                        f_piston -= v.k_couple * diff;
                        f_cons[seg] += v.k_couple * diff;
                    }
                }
                v.f_cons = f_piston;
                u
            }
            Self::ArticulatedArm(a) => {
                let mut u = 0.0;
                for i in 0..3 {
                    let d = a.tip_pos[i] - a.cmd_pos[i];
                    u += 0.5 * a.k_eff * d * d;
                    a.tip_force[i] = -a.k_eff * d;
                }
                u
            }
            Self::CustomVisualRig(_) => 0.0,
        }
    }

    /// Second half-kick B.
    pub(crate) fn step_b2(&mut self, half_dt: f64) {
        match self {
            Self::LinearValve(v) => {
                v.v += half_dt * v.f_cons * v.inv_mass;
            }
            Self::ArticulatedArm(a) => {
                for i in 0..3 {
                    a.tip_vel[i] += half_dt * a.tip_force[i] * a.inv_mass;
                }
            }
            Self::SortingRotor(_) | Self::CustomVisualRig(_) => {}
        }
    }

    /// Total instantaneous kinetic energy in reduced units.
    #[must_use]
    pub(crate) fn kinetic_energy(&self) -> f64 {
        match self {
            Self::SortingRotor(r) => 0.5 * r.inertia_red * r.omega * r.omega,
            Self::LinearValve(v) => 0.5 * v.mass_red * v.v * v.v,
            Self::ArticulatedArm(a) => 0.5 * a.mass_red * v3_dot(a.tip_vel, a.tip_vel),
            Self::CustomVisualRig(_) => 0.0,
        }
    }

    /// Returns `(position, euler_xyz_rad)` for attachment slot `0` (housing/base) or `1` (moving link).
    #[must_use]
    pub(crate) fn attachment_frame(&self, slot: u8) -> Option<([f32; 3], [f32; 3])> {
        match self {
            Self::SortingRotor(r) => {
                if slot == 0 {
                    Some((r.spec.mount_pos, [0.0, 0.0, 0.0]))
                } else {
                    let th = r.theta as f32;
                    let euler = match r.spec.axis {
                        Axis::X => [th, 0.0, 0.0],
                        Axis::Y => [0.0, th, 0.0],
                        Axis::Z => [0.0, 0.0, th],
                    };
                    Some((r.spec.mount_pos, euler))
                }
            }
            Self::LinearValve(v) => {
                if slot == 0 {
                    Some((v.spec.mount_pos, [0.0, 0.0, 0.0]))
                } else {
                    let d = v.spec.axis.unit_vec();
                    let x = (v.x * v.spec.stroke_length) as f32;
                    Some((
                        [
                            v.spec.mount_pos[0] + d[0] * x,
                            v.spec.mount_pos[1] + d[1] * x,
                            v.spec.mount_pos[2] + d[2] * x,
                        ],
                        [0.0, 0.0, 0.0],
                    ))
                }
            }
            Self::ArticulatedArm(a) => {
                if slot == 0 {
                    Some((a.spec.base_pos, [0.0, 0.0, 0.0]))
                } else {
                    let dx = a.tip_pos[0] - f64::from(a.spec.base_pos[0]);
                    let dy = a.tip_pos[1] - f64::from(a.spec.base_pos[1]);
                    let yaw = dy.atan2(dx) as f32;
                    Some((
                        [
                            a.tip_pos[0] as f32,
                            a.tip_pos[1] as f32,
                            a.tip_pos[2] as f32,
                        ],
                        [0.0, 0.0, yaw],
                    ))
                }
            }
            Self::CustomVisualRig(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn id(&self) -> &str {
        match self {
            Self::SortingRotor(r) => &r.spec.id,
            Self::LinearValve(v) => &v.spec.id,
            Self::ArticulatedArm(a) => &a.spec.id,
            Self::CustomVisualRig(c) => &c.spec.id,
        }
    }

    /// Builds a snapshot for rendering and live HUD telemetry.
    #[must_use]
    pub(crate) fn snapshot(
        &self,
        circuit: &CircuitSpec,
        rod_q: &impl Fn(usize) -> f64,
        all_mechs: &[MechanismRuntime],
        hexapod_snap: Option<&HexapodSnapshot>,
    ) -> MechanismSnapshot {
        let rod_lug = |rod_opt: Option<usize>| -> Option<[f32; 3]> {
            let rod_idx = rod_opt?;
            let rod = circuit.rods.get(rod_idx)?;
            let (p, _) = rod_actuator_lug_pos_and_tangent(rod, rod_q(rod_idx));
            Some([p[0] as f32, p[1] as f32, p[2] as f32])
        };
        match self {
            Self::SortingRotor(r) => {
                let quanta = ((r.total_abs_angle / TAU) * f64::from(r.spec.pocket_count.max(1)))
                    .floor() as u64;
                MechanismSnapshot::SortingRotor {
                    id: r.spec.id.clone(),
                    label: r.spec.label.clone(),
                    mount_pos: r.spec.mount_pos,
                    axis: r.spec.axis,
                    radius_stroke: r.spec.radius_stroke as f32,
                    thickness_stroke: r.spec.thickness_stroke as f32,
                    pocket_count: r.spec.pocket_count.clamp(4, 24),
                    theta_rad: r.theta as f32,
                    omega_rad_per_t0: r.omega as f32,
                    clutch_engaged: r.last_engage as f32,
                    quanta_pumped: quanta,
                    quanta_unit: r.spec.quanta_unit.clone(),
                    color_rgb: r.spec.color_rgb,
                    drive_rod_pos: rod_lug(r.clutch_rod),
                }
            }
            Self::LinearValve(v) => {
                let open = v.x.clamp(0.0, 1.0);
                let pos_stroke = v.x * v.spec.stroke_length;
                MechanismSnapshot::LinearValve {
                    id: v.spec.id.clone(),
                    label: v.spec.label.clone(),
                    mount_pos: v.spec.mount_pos,
                    axis: v.spec.axis,
                    stroke_length: v.spec.stroke_length as f32,
                    housing_size: v.spec.housing_size,
                    position_stroke: pos_stroke as f32,
                    open_fraction: open as f32,
                    color_rgb: v.spec.color_rgb,
                    drive_rod_pos: rod_lug(v.drive_rod),
                }
            }
            Self::ArticulatedArm(a) => {
                let (shoulder, elbow, wrist, yaw) = solve_articulated_arm_ik(&a.spec, a.tip_pos);
                MechanismSnapshot::ArticulatedArm {
                    id: a.spec.id.clone(),
                    label: a.spec.label.clone(),
                    active: a.active,
                    base_pos: a.spec.base_pos,
                    shoulder_pos: [shoulder[0] as f32, shoulder[1] as f32, shoulder[2] as f32],
                    elbow_pos: [elbow[0] as f32, elbow[1] as f32, elbow[2] as f32],
                    wrist_pos: [wrist[0] as f32, wrist[1] as f32, wrist[2] as f32],
                    tip_pos: [
                        a.tip_pos[0] as f32,
                        a.tip_pos[1] as f32,
                        a.tip_pos[2] as f32,
                    ],
                    turret_yaw_rad: yaw as f32,
                    cycles_completed: a.cycles_completed,
                    color_rgb: a.spec.color_rgb,
                    drive_rod_pos: rod_lug(a.trigger_rod),
                }
            }
            Self::CustomVisualRig(c) => {
                let (anchor_pos, anchor_euler_rad) = match &c.spec.attach_to {
                    RigAttachment::WorldStatic {
                        position,
                        euler_rad,
                    } => (*position, *euler_rad),
                    RigAttachment::Rod { .. } => {
                        if let Some(rod_idx) = c.resolved_rod
                            && let Some(rod) = circuit.rods.get(rod_idx)
                        {
                            let qr = rod_q(rod_idx);
                            let (pos, _) = rod_actuator_lug_pos_and_tangent(rod, qr);
                            let rot_z = match rod.motion {
                                MotionKind::Rotary {
                                    angle_start_rad,
                                    angle_sweep_rad,
                                    ..
                                } => angle_start_rad + (qr as f32) * angle_sweep_rad,
                                _ => 0.0,
                            };
                            (
                                [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                                [0.0, 0.0, rot_z],
                            )
                        } else {
                            ([0.0; 3], [0.0; 3])
                        }
                    }
                    RigAttachment::Mechanism { mechanism_id, slot } => {
                        if mechanism_id == "hexapod" {
                            if let Some(hs) = hexapod_snap {
                                if *slot == 0 {
                                    ([hs.gantry_xy[0], hs.gantry_xy[1], hs.base_z], [0.0; 3])
                                } else {
                                    (
                                        hs.platform_center,
                                        [hs.platform_tilt_rad[0], hs.platform_tilt_rad[1], 0.0],
                                    )
                                }
                            } else {
                                ([0.0; 3], [0.0; 3])
                            }
                        } else {
                            all_mechs
                                .iter()
                                .find(|m| m.id() == mechanism_id)
                                .and_then(|m| m.attachment_frame(*slot))
                                .unwrap_or(([0.0; 3], [0.0; 3]))
                        }
                    }
                };
                MechanismSnapshot::CustomVisualRig {
                    id: c.spec.id.clone(),
                    label: c.spec.label.clone(),
                    anchor_pos,
                    anchor_euler_rad,
                    primitives: c.spec.primitives.clone(),
                }
            }
        }
    }
}

impl LinearValveRuntime {
    fn rebuild_thermostat(&mut self, scale: UnitScale, dt: f64, temp_k: f64, conservative: bool) {
        if conservative {
            self.ou_c = 1.0;
            self.ou_sigma = 0.0;
            return;
        }
        let k_tot = (self.k_couple + self.k_return).max(0.1);
        let omega0 = (k_tot * self.inv_mass).sqrt();
        let gamma_over_m = 2.0 * 0.72 * omega0;
        let c = (-gamma_over_m * dt).exp();
        let kbt_red = if temp_k > 0.0 {
            scale.energy_to_reduced(BOLTZMANN_J_PER_K * temp_k)
        } else {
            0.0
        };
        self.ou_c = c;
        self.ou_sigma = (kbt_red * self.inv_mass * (1.0 - c * c).max(0.0)).sqrt();
    }
}

impl ArticulatedArmRuntime {
    fn rebuild_thermostat(&mut self, scale: UnitScale, dt: f64, temp_k: f64, conservative: bool) {
        if conservative {
            self.ou_c = 1.0;
            self.ou_sigma = 0.0;
            return;
        }
        let omega0 = (self.k_eff * self.inv_mass).sqrt();
        let gamma_over_m = 2.0 * 0.70 * omega0;
        let c = (-gamma_over_m * dt).exp();
        let kbt_red = if temp_k > 0.0 {
            scale.energy_to_reduced(BOLTZMANN_J_PER_K * temp_k)
        } else {
            0.0
        };
        self.ou_c = c;
        self.ou_sigma = (kbt_red * self.inv_mass * (1.0 - c * c).max(0.0)).sqrt();
    }

    fn spring_energy(&self) -> f64 {
        let d = v3_sub(self.tip_pos, self.cmd_pos);
        0.5 * self.k_eff * v3_dot(d, d)
    }
}

/// Exact analytical 3-DOF turret + 2-link planar inverse kinematics (elbow-up configuration).
fn solve_articulated_arm_ik(
    spec: &ArticulatedArmSpec,
    tip: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3], f64) {
    let base = [
        f64::from(spec.base_pos[0]),
        f64::from(spec.base_pos[1]),
        f64::from(spec.base_pos[2]),
    ];
    let shoulder = [base[0], base[1], base[2] + spec.pedestal_height];
    let wrist = [tip[0], tip[1], tip[2] + spec.wrist_len];

    let dx = wrist[0] - shoulder[0];
    let dy = wrist[1] - shoulder[1];
    let dz = wrist[2] - shoulder[2];
    let r_horiz = dx.hypot(dy);
    let yaw = dy.atan2(dx);
    let (sy, cy) = yaw.sin_cos();

    let l1 = spec.upper_len.max(0.5);
    let l2 = spec.forearm_len.max(0.5);
    let min_reach = (l1 - l2).abs() + 0.05;
    let max_reach = (l1 + l2) - 0.05;
    let d_raw = r_horiz.hypot(dz);
    let d = d_raw.clamp(min_reach, max_reach);

    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();
    let beta = dz.atan2(r_horiz);
    // Elbow-up branch gives clean overhead clearance above the logic die.
    let theta1 = beta + alpha;
    let (s1, c1) = theta1.sin_cos();

    let elbow = [
        shoulder[0] + l1 * c1 * cy,
        shoulder[1] + l1 * c1 * sy,
        shoulder[2] + l1 * s1,
    ];
    (shoulder, elbow, wrist, yaw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
    use crate::model::{ClockDriveSpec, DriveKind, Regime, RodRole, RodSpec};
    use crate::solver::SimWorld;

    #[test]
    fn sorting_rotor_clutches_in_from_output_rod_and_conserves_first_law() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();
        let mut out_rod = RodSpec::default_for_scale(
            "o2_load_p",
            RodRole::Output,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.0,
            scale,
        );
        out_rod.initial_q = 1.0;

        let spec = CircuitSpec {
            name: "rotor_clutch_test".to_owned(),
            description: "Output-clutched diamondoid sorting rotor".to_owned(),
            scale,
            regime: Regime::diamond_300k(),
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 120.0),
            dt_reduced: 0.03,
            rods: vec![out_rod],
            knobs: Vec::new(),
            drives: vec![ClockDriveSpec {
                rod: 0,
                segment: 0,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: 1.0,
                stiffness_npm: 40.0 * k0,
            }],
            interlocks: Vec::new(),
            guides: Vec::new(),
            steric_wall_law: Default::default(),
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: vec![ExternalMechanismSpec::SortingRotor(SortingRotorSpec {
                id: "o2_intake".to_owned(),
                label: "O₂ Intake Rotor".to_owned(),
                clutch_rod_name: "o2_load".to_owned(),
                invert_clutch: false,
                mount_pos: [12.0, 0.0, 0.0],
                axis: Axis::Z,
                radius_stroke: 5.0,
                thickness_stroke: 1.6,
                pocket_count: 12,
                inertia_kg_m2: 0.0,
                target_omega_rad_per_t0: 0.08,
                drive_torque_reduced: 1.8,
                drag_reduced: 0.12,
                clutch_stiffness_npm: 0.25 * k0,
                color_rgb: [0.18, 0.78, 0.96],
                quanta_unit: "O₂".to_owned(),
            })],
        };

        let mut world = SimWorld::new(spec, 11).expect("world");
        world.reset_energy_counters();
        world.step_n(4000);

        let snaps = world.mechanism_snapshots();
        assert_eq!(snaps.len(), 1);
        match &snaps[0] {
            MechanismSnapshot::SortingRotor {
                omega_rad_per_t0,
                clutch_engaged,
                quanta_pumped,
                ..
            } => {
                assert!(*clutch_engaged > 0.95, "clutch should be fully engaged");
                assert!(
                    *omega_rad_per_t0 > 0.04,
                    "rotor should spin up under clutch drive, got omega={omega_rad_per_t0}"
                );
                assert!(*quanta_pumped > 5, "rotor should pump >5 O2 quanta");
            }
            other => panic!("expected SortingRotor snapshot, got {other:?}"),
        }

        // First-Law residual must stay small across active drive + bearing drag.
        let resid = world.energy().first_law_residual().abs();
        let e_scale = world.energy().external_drive_work.abs().max(1.0);
        assert!(
            resid / e_scale < 1.0e-2,
            "First-Law relative residual too large for sorting rotor: {resid:.3e} / {e_scale:.3e}"
        );

        // Declutch output rod -> rotor must brake smoothly toward rest.
        world.set_constant_input(0, 0.0);
        world.step_n(6000);
        let snaps2 = world.mechanism_snapshots();
        if let MechanismSnapshot::SortingRotor {
            omega_rad_per_t0,
            clutch_engaged,
            ..
        } = &snaps2[0]
        {
            assert!(*clutch_engaged < 0.05, "clutch should disengage");
            assert!(
                *omega_rad_per_t0 < 0.01,
                "rotor should brake to rest when declutched, got {omega_rad_per_t0}"
            );
        }
    }

    #[test]
    fn linear_valve_and_articulated_arm_track_output_rods_conservatively() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();
        let mut valve_rod = RodSpec::default_for_scale(
            "ballast_p",
            RodRole::Output,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.0,
            scale,
        );
        valve_rod.initial_q = 0.92;
        let mut arm_rod = RodSpec::default_for_scale(
            "gluc_en_p",
            RodRole::Output,
            Axis::X,
            0,
            [0.0, 5.0, 0.0],
            3.0,
            scale,
        );
        arm_rod.initial_q = 0.92;

        let spec = CircuitSpec {
            name: "valve_arm_test".to_owned(),
            description: "Coupled valve piston + triggered articulated arm + custom visual rig"
                .to_owned(),
            scale,
            regime: Regime::conservative(),
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 100.0),
            dt_reduced: 0.01,
            rods: vec![valve_rod, arm_rod],
            knobs: Vec::new(),
            drives: vec![
                ClockDriveSpec {
                    rod: 0,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 1.0,
                    stiffness_npm: 40.0 * k0,
                },
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 1.0,
                    stiffness_npm: 40.0 * k0,
                },
            ],
            interlocks: Vec::new(),
            guides: Vec::new(),
            steric_wall_law: Default::default(),
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: vec![
                ExternalMechanismSpec::LinearValve(LinearValveSpec {
                    id: "ballast_valve".to_owned(),
                    label: "Ballast Valve".to_owned(),
                    drive_rod_name: "ballast".to_owned(),
                    mount_pos: [10.0, 0.0, 0.0],
                    axis: Axis::Y,
                    stroke_length: 4.0,
                    housing_size: [3.0, 6.0, 2.5],
                    mass_kg: 0.0,
                    coupling_stiffness_npm: 1.2 * k0,
                    return_stiffness_npm: 0.08 * k0,
                    color_rgb: [0.30, 0.72, 0.96],
                }),
                ExternalMechanismSpec::ArticulatedArm(ArticulatedArmSpec {
                    id: "fuel_arm".to_owned(),
                    label: "Fuel Feeder Arm".to_owned(),
                    trigger_rod_name: Some("gluc_en".to_owned()),
                    base_pos: [14.0, 10.0, 0.0],
                    pedestal_height: 4.0,
                    upper_len: 8.0,
                    forearm_len: 8.0,
                    wrist_len: 2.0,
                    home_tip: [8.0, 10.0, 4.0],
                    work_tip: [6.0, 6.0, 1.5],
                    tip_mass_kg: 0.0,
                    stiffness_npm: 18.0 * k0,
                    color_rgb: [0.95, 0.72, 0.24],
                }),
                ExternalMechanismSpec::CustomVisualRig(CustomVisualRigSpec {
                    id: "valve_collar".to_owned(),
                    label: "Valve Collar".to_owned(),
                    attach_to: RigAttachment::Mechanism {
                        mechanism_id: "ballast_valve".to_owned(),
                        slot: 1,
                    },
                    primitives: vec![RigidVisualPrimitive {
                        shape: VisualShape::Octahedron,
                        local_center: [0.0, 0.0, 1.5],
                        size: [0.8, 0.8, 0.8],
                        local_euler_rad: [0.0; 3],
                        color_rgb: [0.9, 0.9, 1.0],
                        glow: 0.3,
                    }],
                }),
            ],
        };

        let mut world = SimWorld::new(spec, 9).expect("world");
        world.reset_energy_counters();
        world.step_n(6000);

        let snaps = world.mechanism_snapshots();
        assert_eq!(snaps.len(), 3);
        // Conservative First-Law invariance holds tightly (< 0.1% relative) across valve + arm + rod coupling.
        let resid = world.energy().first_law_residual().abs();
        let e_scale = world.energy().initial_mechanical.abs().max(1.0);
        assert!(
            resid / e_scale < 1.0e-3,
            "conservative First-Law relative residual too large for coupled valve/arm: resid={resid:.4e}, scale={e_scale:.4e}, energy={:#?}",
            world.energy()
        );
        match &snaps[0] {
            MechanismSnapshot::LinearValve { open_fraction, .. } => {
                assert!(
                    *open_fraction > 0.5,
                    "valve should open, got {open_fraction}"
                );
            }
            other => panic!("expected LinearValve, got {other:?}"),
        }
        match &snaps[1] {
            MechanismSnapshot::ArticulatedArm { active, .. } => {
                assert!(*active, "arm should be active when trigger rod is high");
            }
            other => panic!("expected ArticulatedArm, got {other:?}"),
        }
        match &snaps[2] {
            MechanismSnapshot::CustomVisualRig { anchor_pos, .. } => {
                assert!(
                    anchor_pos[1] > 1.5,
                    "custom visual rig should track moving valve piston Y, got {anchor_pos:?}"
                );
            }
            other => panic!("expected CustomVisualRig, got {other:?}"),
        }
    }
}
