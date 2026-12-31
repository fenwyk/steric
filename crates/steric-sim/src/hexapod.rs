//! Coupled 6-DOF diamondoid Stewart Platform hexapod & overhead XY gantry actuator.
//!
//! Models an `eutactic`-calibrated 6-6 triangulated carbon-nanotube (CNT) Stewart Platform
//! mounted inverted beneath an overhead XY bridge gantry. When enabled on a [`SimWorld`](crate::SimWorld),
//! input rods switch from invisible [`DriveKind::ConstantTarget`](crate::DriveKind::ConstantTarget)
//! springs to physical bistable holding detents, and the hexapod stylus physically slews, lowers,
//! engages each input rod's actuator lug via a smooth conservative $C^1$ steric contact potential,
//! pushes the rod across its detent barrier with exact Newton's third-law reaction forces, and
//! retracts — preserving exact First-Law energy accounting throughout.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::model::{CircuitSpec, MotionKind, RodRole, RodSpec};
use crate::units::{BOLTZMANN_J_PER_K, UnitScale};

/// Minimum-jerk quintic smoothstep `s(u) = 10 u^3 - 15 u^4 + 6 u^5` on `u ∈ [0, 1]`.
#[inline]
fn quintic_smooth(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline]
fn v3_lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Rotates a local vector by small roll `rx` (about X) followed by pitch `ry` (about Y).
#[inline]
fn rotate_xy(v: [f64; 3], rx: f64, ry: f64) -> [f64; 3] {
    let (sx, cx) = rx.sin_cos();
    let y1 = cx * v[1] - sx * v[2];
    let z1 = sx * v[1] + cx * v[2];
    let (sy, cy) = ry.sin_cos();
    [cy * v[0] + sy * z1, y1, -sy * v[0] + cy * z1]
}

/// Returns the base (`q = 0`) world-space center of a rod's top-mounted mechanical actuator lug
/// in stroke-grid units.
///
/// Places the engagement lug near the input end of long rods (`min(0.5 * length, 1.5)`) and at the
/// exact midpoint of compact rods, protruding slightly above the upper rod face so an overhead
/// diamondoid stylus can engage it cleanly without clipping neighboring rods.
#[must_use]
pub fn rod_actuator_lug_base(rod: &RodSpec) -> [f64; 3] {
    let d = rod.axis.unit_vec();
    let axial_off = (0.5 * f64::from(rod.length)).min(1.5);
    let lug_z = f64::from(rod.origin[2]) + 0.5 * f64::from(rod.cross_section[1]) + 0.34;
    [
        f64::from(rod.origin[0]) + f64::from(d[0]) * axial_off,
        f64::from(rod.origin[1]) + f64::from(d[1]) * axial_off,
        lug_z,
    ]
}

/// Evaluates the exact world-space position `p_lug(q)` and analytical Jacobian derivative
/// `dp_lug / dq` of a rod's actuator lug for any [`MotionKind`] (`Linear`, `Rotary`, `ParallelCrank`).
///
/// The chain-rule generalized force `Q = dot(F_lug, dp_lug/dq)` guarantees exact First-Law energy
/// conservation for every kinematic linkage type.
#[must_use]
pub fn rod_actuator_lug_pos_and_tangent(rod: &RodSpec, q: f64) -> ([f64; 3], [f64; 3]) {
    let base = rod_actuator_lug_base(rod);
    match rod.motion {
        MotionKind::Linear(axis) => {
            let d = axis.unit_vec();
            let t = [f64::from(d[0]), f64::from(d[1]), f64::from(d[2])];
            (v3_add(base, v3_scale(t, q)), t)
        }
        MotionKind::Rotary {
            pivot,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let px = f64::from(pivot[0]);
            let py = f64::from(pivot[1]);
            let da = f64::from(angle_sweep_rad);
            let theta = f64::from(angle_start_rad) + q * da;
            let (s, c) = theta.sin_cos();
            let rx = base[0] - px;
            let ry = base[1] - py;
            let pos = [px + c * rx - s * ry, py + s * rx + c * ry, base[2]];
            let tan = [da * (-s * rx - c * ry), da * (c * rx - s * ry), 0.0];
            (pos, tan)
        }
        MotionKind::ParallelCrank {
            crank_radius,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let r = f64::from(crank_radius);
            let a0 = f64::from(angle_start_rad);
            let da = f64::from(angle_sweep_rad);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = (a0 + q * da).sin_cos();
            let pos = [base[0] + r * (c1 - c0), base[1] + r * (s1 - s0), base[2]];
            let tan = [-r * da * s1, r * da * c1, 0.0];
            (pos, tan)
        }
    }
}

/// Configuration for the coupled overhead XY gantry + 6-DOF diamondoid Stewart Platform hexapod.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HexapodSpec {
    /// Upper base ring pitch radius (attached to the overhead XY carriage) in stroke units.
    pub base_radius_stroke: f64,
    /// Lower moving end-effector platform pitch radius in stroke units.
    pub platform_radius_stroke: f64,
    /// Neutral vertical separation between base ring and moving platform in stroke units.
    pub nominal_height_stroke: f64,
    /// Diamondoid pusher stylus length hanging downward from platform center to tip in stroke units.
    pub stylus_length_stroke: f64,
    /// Half-angle separating each triangulated pair of hexapod joints (degrees; `18.0°` matches
    /// `eutactic`'s 6-6 diamondoid Stewart Platform).
    pub pair_half_sep_deg: f64,
    /// Effective dynamical end-effector mass in SI kilograms.
    pub tip_mass_kg: f64,
    /// Calibrated lateral (`X`/`Y`) Cartesian strut stiffness `K_eff_xy` in SI `N/m`.
    pub xy_stiffness_npm: f64,
    /// Calibrated vertical (`Z`) Cartesian strut stiffness `K_eff_z` in SI `N/m`.
    pub z_stiffness_npm: f64,
    /// Repulsive steric contact stiffness between diamondoid stylus tip and rod lug in SI `N/m`.
    pub contact_stiffness_npm: f64,
    /// Smooth $C^1$ spherical contact radius between stylus tip and rod lug in stroke units.
    pub contact_radius_stroke: f64,
    /// Bistable holding detent barrier installed on input rods in SI joules (`<= 0.0` = auto-scale
    /// to `max(60 k_B T, 0.035 E0)` for reliable thermal latching).
    pub input_latch_detent_j: f64,
    /// Safe hover clearance above the highest circuit rod top in stroke units.
    pub hover_clearance_stroke: f64,
}

impl HexapodSpec {
    /// Auto-fits a physically proportioned overhead XY gantry + 6-DOF `eutactic`-calibrated
    /// diamondoid Stewart Platform hexapod to any [`CircuitSpec`].
    ///
    /// On a Freitas-scale `150 nm` die (`L0 = 0.4 nm`), this lands cleanly at exact 1:1
    /// `eutactic` `20 nm` Stewart Platform scale (`base_radius = 10.2 nm`, `height = 14.8 nm`,
    /// `K_eff_xy = 700 N/m`); on compact single-gate test circuits it scales proportionally.
    #[must_use]
    pub fn auto_fit_for_circuit(spec: &CircuitSpec) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for r in &spec.rods {
            let x0 = f64::from(r.origin[0]);
            let y0 = f64::from(r.origin[1]);
            let d = r.axis.unit_vec();
            let x1 = x0 + f64::from(d[0]) * f64::from(r.length);
            let y1 = y0 + f64::from(d[1]) * f64::from(r.length);
            min_x = min_x.min(x0.min(x1));
            max_x = max_x.max(x0.max(x1));
            min_y = min_y.min(y0.min(y1));
            max_y = max_y.max(y0.max(y1));
        }
        let span = if min_x.is_finite() && min_y.is_finite() {
            (max_x - min_x).max(max_y - min_y).max(8.0)
        } else {
            24.0
        };

        // Match eutactic's exact 20 nm Stewart Platform proportions (102 : 72 : 148 Å = 25.5 : 18.0 : 37.0 L0).
        let base_radius = (span * 0.068).clamp(2.8, 25.5);
        let platform_radius = base_radius * (72.0 / 102.0);
        let nominal_height = base_radius * (148.0 / 102.0);
        let stylus_length = (base_radius * 0.42).clamp(1.6, 11.5);
        let hover_clearance = (base_radius * 0.14).clamp(1.25, 3.2);

        let k0 = spec.scale.stiffness_npm();
        Self {
            base_radius_stroke: base_radius,
            platform_radius_stroke: platform_radius,
            nominal_height_stroke: nominal_height,
            stylus_length_stroke: stylus_length,
            pair_half_sep_deg: 18.0,
            tip_mass_kg: 4.0 * spec.scale.mass_kg,
            xy_stiffness_npm: 45.0 * k0,
            z_stiffness_npm: 60.0 * k0,
            contact_stiffness_npm: 90.0 * k0,
            contact_radius_stroke: 0.36,
            input_latch_detent_j: 0.0,
            hover_clearance_stroke: hover_clearance,
        }
    }

    /// Computes the effective bistable input latch detent barrier in SI joules.
    #[must_use]
    pub fn effective_latch_detent_j(&self, scale: UnitScale, temp_k: f64) -> f64 {
        if self.input_latch_detent_j > 0.0 {
            self.input_latch_detent_j
        } else {
            let thermal_floor = 120.0 * BOLTZMANN_J_PER_K * temp_k.max(0.0);
            let scale_floor = 0.32 * scale.energy_j();
            thermal_floor.max(scale_floor)
        }
    }
}

/// Active kinematic phase of the coupled hexapod input actuator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HexapodPhase {
    /// Parked cleanly above the die at hover height with zero active move.
    Idle,
    /// Rapid XY overhead gantry transit toward the target input rod's approach point.
    Slewing,
    /// Vertical 6-DOF Stewart hexapod descent into engagement behind the input lug.
    Lowering,
    /// Physical steric push along the rod's exact stroke trajectory across its detent barrier.
    Pushing,
    /// Brief settle release allowing the rod to seat in its target bistable detent well.
    Holding,
    /// Vertical 6-DOF Stewart hexapod retraction back to safe hover height.
    Retracting,
}

impl HexapodPhase {
    /// Plain-language status title for UI display.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Hovering",
            Self::Slewing => "Slewing gantry",
            Self::Lowering => "Lowering stylus",
            Self::Pushing => "Pushing input lug",
            Self::Holding => "Settling latch",
            Self::Retracting => "Retracting stylus",
        }
    }
}

/// Exact solved 6-DOF inverse kinematics endpoints for one telescoping CNT Stewart strut.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HexapodStrutPose {
    /// Upper base ring joint anchor in world stroke coordinates.
    pub base_anchor: [f32; 3],
    /// Lower moving platform joint anchor in world stroke coordinates.
    pub platform_anchor: [f32; 3],
    /// Current center-to-center strut length in stroke units.
    pub length_stroke: f32,
    /// Axial stroke delta relative to neutral height in stroke units.
    pub stroke_delta: f32,
}

/// Complete live or recorded snapshot of the coupled XY gantry + 6-DOF Stewart hexapod.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HexapodSnapshot {
    /// Active motion phase.
    pub phase: HexapodPhase,
    /// Currently targeted input rod index (if active).
    pub target_rod: Option<usize>,
    /// Target logical displacement (`0.0` or `1.0`) of the active move.
    pub target_q: f32,
    /// Remaining queued rod toggle operations waiting behind the current move.
    pub queued_count: usize,
    /// Overhead XY gantry carriage center `(x, y)` in stroke units.
    pub gantry_xy: [f32; 2],
    /// World Z height of the inverted hexapod's upper base ring.
    pub base_z: f32,
    /// World center of the lower moving end-effector platform (includes live compliance deflection).
    pub platform_center: [f32; 3],
    /// Compliance-induced reaction tilt `[rx_rad, ry_rad]` of the lower platform.
    pub platform_tilt_rad: [f32; 2],
    /// Live dynamical world position of the diamondoid pusher stylus tip.
    pub tip_pos: [f32; 3],
    /// Commanded setpoint position of the stylus tip.
    pub cmd_pos: [f32; 3],
    /// Instantaneous steric contact force magnitude on the stylus tip in reduced units.
    pub contact_force_reduced: f32,
    /// Instantaneous steric contact force magnitude in SI newtons.
    pub contact_force_si_n: f64,
    /// Elastic compliance deflection `|tip_pos - cmd_pos|` in stroke units.
    pub tip_deflection_stroke: f32,
    /// True when tip deflection indicates the target rod is sterically blocked or stalled.
    pub stalled: bool,
    /// Solved 6-6 triangulated telescoping CNT strut endpoints.
    pub struts: [HexapodStrutPose; 6],
    /// Upper base ring pitch radius in stroke units.
    pub base_radius: f32,
    /// Lower platform ring pitch radius in stroke units.
    pub platform_radius: f32,
    /// Stylus shaft length from platform center to tip in stroke units.
    pub stylus_length: f32,
    /// Overhead gantry rail envelope `[x_min, x_max, y_min, y_max]` in stroke units.
    pub rail_bounds_xy: [f32; 4],
}

/// Queued physical rod toggle command.
#[derive(Debug, Clone, Copy)]
struct ToggleCommand {
    rod_idx: usize,
    target_q: f64,
}

/// Result of evaluating conservative hexapod spring + tip-to-lug steric forces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HexapodForceEval {
    pub(crate) u_spring: f64,
    pub(crate) u_contact: f64,
    pub(crate) peak_contact: Option<([f32; 3], f64, f64)>,
}

/// Active trajectory state for a single rod-toggle sequence.
#[derive(Debug, Clone)]
struct ActiveMove {
    rod_idx: usize,
    q_start: f64,
    target_q: f64,
    phase: HexapodPhase,
    phase_elapsed: f64,
    phase_duration: f64,
    gantry_start_xy: [f64; 2],
    gantry_goal_xy: [f64; 2],
    cmd_start: [f64; 3],
    cmd_goal: [f64; 3],
}

/// Internal coupled dynamical runtime owned by [`SimWorld`](crate::SimWorld).
#[derive(Debug, Clone)]
pub(crate) struct HexapodRuntime {
    pub(crate) spec: HexapodSpec,
    // Reduced-unit dynamical parameters.
    pub(crate) tip_mass_red: f64,
    pub(crate) tip_inv_mass: f64,
    pub(crate) k_eff: [f64; 3],
    pub(crate) k_contact: f64,
    pub(crate) contact_radius: f64,
    pub(crate) ou_c: f64,
    pub(crate) ou_sigma: f64,
    // Live dynamical 3-DOF tip state (integrated in BAOAB).
    pub(crate) tip_pos: [f64; 3],
    pub(crate) tip_vel: [f64; 3],
    pub(crate) tip_force: [f64; 3],
    pub(crate) contact_force_vec: [f64; 3],
    pub(crate) contact_force_mag: f64,
    // Commanded setpoint + overhead XY gantry state.
    pub(crate) cmd_pos: [f64; 3],
    pub(crate) gantry_xy: [f64; 2],
    pub(crate) base_z: f64,
    pub(crate) hover_z: f64,
    pub(crate) rail_bounds_xy: [f64; 4],
    // Precomputed 6-6 Stewart Platform local anchor layouts & neutral strut length.
    base_anchors_local: [[f64; 3]; 6],
    platform_anchors_local: [[f64; 3]; 6],
    neutral_strut_len: f64,
    // Command queue & active move state machine.
    queue: VecDeque<ToggleCommand>,
    active: Option<ActiveMove>,
    // Indices of input rods (for O(N_inputs) contact checks).
    pub(crate) input_rods: Vec<usize>,
}

impl HexapodRuntime {
    /// Constructs a new coupled hexapod runtime positioned cleanly above the circuit's input zone.
    #[must_use]
    pub(crate) fn new(
        hex_spec: HexapodSpec,
        circuit: &CircuitSpec,
        scale: UnitScale,
        dt: f64,
        temp_k: f64,
        conservative: bool,
    ) -> Self {
        let mut input_rods = Vec::new();
        let mut in_min_x = f64::INFINITY;
        let mut in_max_x = f64::NEG_INFINITY;
        let mut in_min_y = f64::INFINITY;
        let mut in_max_y = f64::NEG_INFINITY;
        let mut max_z = 0.0_f64;

        for (i, r) in circuit.rods.iter().enumerate() {
            let z_top = f64::from(r.origin[2]) + 0.5 * f64::from(r.cross_section[1]);
            max_z = max_z.max(z_top);
            if r.role == RodRole::Input {
                input_rods.push(i);
                let (p0, _) = rod_actuator_lug_pos_and_tangent(r, 0.0);
                let (p1, _) = rod_actuator_lug_pos_and_tangent(r, 1.0);
                in_min_x = in_min_x.min(p0[0].min(p1[0]));
                in_max_x = in_max_x.max(p0[0].max(p1[0]));
                in_min_y = in_min_y.min(p0[1].min(p1[1]));
                in_max_y = in_max_y.max(p0[1].max(p1[1]));
                max_z = max_z.max(p0[2].max(p1[2]));
            }
        }

        // Compute full die Y/X envelope so gantry stanchions sit cleanly outside the die and
        // clear of the -X camshaft/flywheel assembly.
        let mut die_min_x = f64::INFINITY;
        let mut die_max_x = f64::NEG_INFINITY;
        let mut die_min_y = f64::INFINITY;
        let mut die_max_y = f64::NEG_INFINITY;
        for r in &circuit.rods {
            let d = r.axis.unit_vec();
            let x0 = f64::from(r.origin[0]);
            let y0 = f64::from(r.origin[1]);
            let x1 = x0 + f64::from(d[0]) * f64::from(r.length);
            let y1 = y0 + f64::from(d[1]) * f64::from(r.length);
            die_min_x = die_min_x.min(x0.min(x1));
            die_max_x = die_max_x.max(x0.max(x1));
            die_min_y = die_min_y.min(y0.min(y1));
            die_max_y = die_max_y.max(y0.max(y1));
        }
        if !die_min_x.is_finite() {
            die_min_x = -8.0;
            die_max_x = 8.0;
            die_min_y = -8.0;
            die_max_y = 8.0;
        }
        if !in_min_x.is_finite() {
            in_min_x = die_min_x;
            in_max_x = die_max_x;
            in_min_y = die_min_y;
            in_max_y = die_max_y;
        }

        let pad = hex_spec.base_radius_stroke.max(3.5) * 1.18;
        let rail_bounds_xy = [
            in_min_x.min(die_min_x) - pad * 0.35,
            in_max_x.max(in_min_x + pad * 2.0) + pad * 0.65,
            die_min_y.min(in_min_y) - pad * 0.75,
            die_max_y.max(in_max_y) + pad * 0.75,
        ];

        let hover_z = max_z + hex_spec.hover_clearance_stroke;
        let base_z = hover_z + hex_spec.stylus_length_stroke + hex_spec.nominal_height_stroke;

        // Park centered over the first input rod (or input centroid).
        let park_xy = if let Some(&first_in) = input_rods.first()
            && let Some(r) = circuit.rods.get(first_in)
        {
            let (p, _) = rod_actuator_lug_pos_and_tangent(r, r.initial_q);
            [p[0], p[1]]
        } else {
            [0.5 * (in_min_x + in_max_x), 0.5 * (in_min_y + in_max_y)]
        };
        let init_pos = [park_xy[0], park_xy[1], hover_z];

        let (base_anchors_local, platform_anchors_local, neutral_strut_len) =
            build_stewart_anchor_layout(&hex_spec);

        let tip_mass_red = scale.mass_to_reduced(hex_spec.tip_mass_kg).max(1.0e-6);
        let k_xy = scale
            .stiffness_to_reduced(hex_spec.xy_stiffness_npm)
            .max(1.0e-6);
        let k_z = scale
            .stiffness_to_reduced(hex_spec.z_stiffness_npm)
            .max(1.0e-6);
        let k_contact = scale
            .stiffness_to_reduced(hex_spec.contact_stiffness_npm)
            .max(1.0e-6);

        let mut rt = Self {
            spec: hex_spec,
            tip_mass_red,
            tip_inv_mass: 1.0 / tip_mass_red,
            k_eff: [k_xy, k_xy, k_z],
            k_contact,
            contact_radius: 0.36,
            ou_c: 1.0,
            ou_sigma: 0.0,
            tip_pos: init_pos,
            tip_vel: [0.0; 3],
            tip_force: [0.0; 3],
            contact_force_vec: [0.0; 3],
            contact_force_mag: 0.0,
            cmd_pos: init_pos,
            gantry_xy: park_xy,
            base_z,
            hover_z,
            rail_bounds_xy,
            base_anchors_local,
            platform_anchors_local,
            neutral_strut_len,
            queue: VecDeque::new(),
            active: None,
            input_rods,
        };
        rt.contact_radius = rt.spec.contact_radius_stroke.clamp(0.15, 0.85);
        rt.rebuild_thermostat(scale, dt, temp_k, conservative);
        rt
    }

    /// Recomputes Ornstein-Uhlenbeck thermostat damping and thermal noise for the hexapod tip.
    pub(crate) fn rebuild_thermostat(
        &mut self,
        scale: UnitScale,
        dt: f64,
        temp_k: f64,
        conservative: bool,
    ) {
        if conservative {
            self.ou_c = 1.0;
            self.ou_sigma = 0.0;
            return;
        }
        // Damping ratio zeta ~ 0.65 gives crisp settling without ringing while preserving genuine
        // elastic compliance and 310 K equipartition thermal jitter.
        let omega0 = (self.k_eff[0] * self.tip_inv_mass).sqrt();
        let gamma_over_m = 2.0 * 0.65 * omega0;
        let c = (-gamma_over_m * dt).exp();
        let kbt_red = if temp_k > 0.0 {
            scale.energy_to_reduced(BOLTZMANN_J_PER_K * temp_k)
        } else {
            0.0
        };
        let sigma = (kbt_red * self.tip_inv_mass * (1.0 - c * c).max(0.0)).sqrt();
        self.ou_c = c;
        self.ou_sigma = sigma;
    }

    /// Queues a physical rod toggle to `target_q ∈ [0.0, 1.0]`.
    pub(crate) fn queue_toggle(&mut self, rod_idx: usize, target_q: f64) {
        let target_q = target_q.clamp(0.0, 1.0);
        // Update in place if this rod is already queued.
        for item in &mut self.queue {
            if item.rod_idx == rod_idx {
                item.target_q = target_q;
                return;
            }
        }
        // If we are currently moving to this exact rod with the exact same target, skip duplicate.
        if let Some(act) = &self.active
            && act.rod_idx == rod_idx
            && (act.target_q - target_q).abs() < 0.05
        {
            return;
        }
        self.queue.push_back(ToggleCommand { rod_idx, target_q });
    }

    /// Clears all pending queued toggles (current move finishes retracting cleanly).
    pub(crate) fn clear_queue(&mut self) {
        self.queue.clear();
    }

    /// Returns whether the hexapod is actively moving or has queued rod toggles.
    #[must_use]
    pub(crate) fn is_busy(&self) -> bool {
        self.active.is_some() || !self.queue.is_empty()
    }

    /// Elastic spring potential energy of the compliant CNT Stewart struts `0.5 * sum k_i (x_i - cmd_i)^2`.
    #[must_use]
    pub(crate) fn spring_energy(&self) -> f64 {
        let mut u = 0.0;
        for a in 0..3 {
            let d = self.tip_pos[a] - self.cmd_pos[a];
            u += 0.5 * self.k_eff[a] * d * d;
        }
        u
    }

    /// Kinetic energy of the dynamical hexapod end-effector `0.5 * m * |v|^2`.
    #[must_use]
    pub(crate) fn kinetic_energy(&self) -> f64 {
        0.5 * self.tip_mass_red * v3_dot(self.tip_vel, self.tip_vel)
    }

    /// Advances the commanded hexapod setpoint & XY gantry trajectory by `dt` at the frozen
    /// BAOAB midpoint (caller credits `u_after - u_before` to `external_drive_work` for exact
    /// First-Law energy conservation).
    pub(crate) fn advance_command(
        &mut self,
        dt: f64,
        period_reduced: f64,
        circuit: &CircuitSpec,
        rod_q: impl Fn(usize) -> f64,
    ) {
        let period = period_reduced.max(20.0);

        // If idle, pop the nearest queued rod toggle.
        if self.active.is_none() && !self.queue.is_empty() {
            let best_idx = self.pick_nearest_queued(circuit, &rod_q);
            if let Some(cmd) = self.queue.remove(best_idx)
                && let Some(rod) = circuit.rods.get(cmd.rod_idx)
            {
                let q_cur = rod_q(cmd.rod_idx).clamp(0.0, 1.0);
                // Skip if the rod is already settled in the requested latch well.
                if (q_cur - cmd.target_q).abs() < 0.25 {
                    return;
                }
                let q_start = if cmd.target_q > 0.5 {
                    q_cur.min(0.25)
                } else {
                    q_cur.max(0.75)
                };
                let (p_start, tan_start) = rod_actuator_lug_pos_and_tangent(rod, q_start);
                let (p_end, _) = rod_actuator_lug_pos_and_tangent(rod, cmd.target_q);
                let sign = if cmd.target_q >= q_start { 1.0 } else { -1.0 };
                let u_push = normalize_or_default(v3_scale(tan_start, sign), [1.0, 0.0, 0.0]);
                let approach_xy = v3_sub(p_start, v3_scale(u_push, self.contact_radius + 0.30));
                let mid_xy = [0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1])];
                let dist = (mid_xy[0] - self.gantry_xy[0]).hypot(mid_xy[1] - self.gantry_xy[1]);
                let slew_speed = (self.spec.base_radius_stroke * 10.0).max(40.0);
                let slew_dur = ((dist / slew_speed) * period).clamp(0.16 * period, 0.55 * period);

                self.active = Some(ActiveMove {
                    rod_idx: cmd.rod_idx,
                    q_start,
                    target_q: cmd.target_q,
                    phase: HexapodPhase::Slewing,
                    phase_elapsed: 0.0,
                    phase_duration: slew_dur,
                    gantry_start_xy: self.gantry_xy,
                    gantry_goal_xy: mid_xy,
                    cmd_start: self.cmd_pos,
                    cmd_goal: [approach_xy[0], approach_xy[1], self.hover_z],
                });
            }
        }

        let Some(mut act) = self.active.take() else {
            return;
        };
        let Some(rod) = circuit.rods.get(act.rod_idx) else {
            return;
        };

        act.phase_elapsed += dt;
        let u = (act.phase_elapsed / act.phase_duration.max(1.0e-6)).clamp(0.0, 1.0);
        let s = quintic_smooth(u);

        match act.phase {
            HexapodPhase::Slewing => {
                self.gantry_xy = [
                    act.gantry_start_xy[0] + (act.gantry_goal_xy[0] - act.gantry_start_xy[0]) * s,
                    act.gantry_start_xy[1] + (act.gantry_goal_xy[1] - act.gantry_start_xy[1]) * s,
                ];
                self.cmd_pos = v3_lerp(act.cmd_start, act.cmd_goal, s);
                if u >= 1.0 {
                    let (p_start, _) = rod_actuator_lug_pos_and_tangent(rod, act.q_start);
                    act.phase = HexapodPhase::Lowering;
                    act.phase_elapsed = 0.0;
                    act.phase_duration = 0.16 * period;
                    act.cmd_start = self.cmd_pos;
                    act.cmd_goal = [self.cmd_pos[0], self.cmd_pos[1], p_start[2]];
                }
                self.active = Some(act);
            }
            HexapodPhase::Lowering => {
                self.cmd_pos = v3_lerp(act.cmd_start, act.cmd_goal, s);
                if u >= 1.0 {
                    act.phase = HexapodPhase::Pushing;
                    act.phase_elapsed = 0.0;
                    act.phase_duration = 0.28 * period;
                    act.cmd_start = self.cmd_pos;
                }
                self.active = Some(act);
            }
            HexapodPhase::Pushing => {
                let sign = if act.target_q >= act.q_start {
                    1.0
                } else {
                    -1.0
                };
                let (p_start, tan_start) = rod_actuator_lug_pos_and_tangent(rod, act.q_start);
                let u0 = normalize_or_default(v3_scale(tan_start, sign), [1.0, 0.0, 0.0]);
                // First 20% smoothly closes the 0.30 L0 approach clearance; remaining 80% pushes
                // smoothly along the exact linear or circular-arc lug trajectory across the detent.
                // To guarantee the 3D stylus never slips past a temporarily blocked lug center,
                // cap the commanded reference coordinate to a bounded elastic lead (`0.22 L0 < R_contact`)
                // ahead of the rod's live position `q_cur`. If a downstream clocked logic rod
                // temporarily blocks the interlock mid-cycle, hold steady elastic pressure for up
                // to 1.25 clock cycles so the rod snaps across the instant the downstream
                // retraction window opens (or flags stall and times out on a static jam).
                let q_cur = rod_q(act.rod_idx);
                if u < 0.20 {
                    let s_in = quintic_smooth(u / 0.20);
                    let contact_entry = v3_sub(p_start, v3_scale(u0, self.contact_radius));
                    self.cmd_pos = v3_lerp(act.cmd_start, contact_entry, s_in);
                } else {
                    let s_push = quintic_smooth(((u - 0.20) / 0.80).clamp(0.0, 1.0));
                    let q_sched = act.q_start + (act.target_q - act.q_start) * s_push;
                    let q_ref = if sign > 0.0 {
                        q_sched.min(q_cur + 0.22).min(act.target_q)
                    } else {
                        q_sched.max(q_cur - 0.22).max(act.target_q)
                    };
                    let (p_ref, tan_ref) = rod_actuator_lug_pos_and_tangent(rod, q_ref);
                    let u_tan = normalize_or_default(v3_scale(tan_ref, sign), u0);
                    let overdrive = 0.14 * (1.0 - 0.20 * s_push);
                    let target_cmd =
                        v3_sub(p_ref, v3_scale(u_tan, self.contact_radius - overdrive));
                    // Smooth slew limiter keeps cmd_pos C1-continuous when q_cur unblocks suddenly.
                    let max_step = (4.5 / period) * dt * period;
                    let delta = v3_sub(target_cmd, self.cmd_pos);
                    let d_len = v3_norm(delta);
                    if d_len > max_step && d_len > 1.0e-12 {
                        self.cmd_pos = v3_add(self.cmd_pos, v3_scale(delta, max_step / d_len));
                    } else {
                        self.cmd_pos = target_cmd;
                    }
                }
                let latched = (q_cur - act.target_q).abs() < 0.16;
                let max_push_wait = act.phase_duration + 1.25 * period;
                if (u >= 1.0 && latched) || act.phase_elapsed >= max_push_wait {
                    let (p_end, tan_end) = rod_actuator_lug_pos_and_tangent(rod, q_cur);
                    let u_end = normalize_or_default(v3_scale(tan_end, sign), u0);
                    act.phase = HexapodPhase::Holding;
                    act.phase_elapsed = 0.0;
                    act.phase_duration = 0.08 * period;
                    act.cmd_start = self.cmd_pos;
                    // Back off cleanly behind the lug's live position so the rod settles freely.
                    act.cmd_goal = v3_sub(p_end, v3_scale(u_end, self.contact_radius + 0.26));
                }
                self.active = Some(act);
            }
            HexapodPhase::Holding => {
                self.cmd_pos = v3_lerp(act.cmd_start, act.cmd_goal, s);
                if u >= 1.0 {
                    act.phase = HexapodPhase::Retracting;
                    act.phase_elapsed = 0.0;
                    act.phase_duration = 0.14 * period;
                    act.cmd_start = self.cmd_pos;
                    act.cmd_goal = [self.cmd_pos[0], self.cmd_pos[1], self.hover_z];
                }
                self.active = Some(act);
            }
            HexapodPhase::Retracting => {
                self.cmd_pos = v3_lerp(act.cmd_start, act.cmd_goal, s);
                if u < 1.0 {
                    self.active = Some(act);
                }
            }
            HexapodPhase::Idle => {}
        }
    }

    /// Evaluates conservative spring + tip-to-lug steric contact forces for the hexapod and every
    /// engaged input rod.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_forces(
        &mut self,
        circuit: &CircuitSpec,
        rod_seg_start: impl Fn(usize) -> usize,
        rod_seg_count: impl Fn(usize) -> usize,
        q: &[f64],
        f_cons: &mut [f64],
        seg_steric_force: &mut [f64],
        record_telemetry: bool,
    ) -> HexapodForceEval {
        // 1. Compliant CNT Stewart hexapod restoring force F_spring = -K_eff * (tip_pos - cmd_pos).
        let mut u_spring = 0.0;
        let mut f_tip = [0.0; 3];
        for (a, f_out) in f_tip.iter_mut().enumerate() {
            let d = self.tip_pos[a] - self.cmd_pos[a];
            u_spring += 0.5 * self.k_eff[a] * d * d;
            *f_out = -self.k_eff[a] * d;
        }

        // 2. Conservative 3D spherical steric contact against every input rod's actuator lug.
        let mut u_contact = 0.0;
        let mut f_contact_total = [0.0; 3];
        let mut peak_contact: Option<([f32; 3], f64, f64)> = None;
        let r_c = self.contact_radius;

        for &rod_idx in &self.input_rods {
            let Some(rod) = circuit.rods.get(rod_idx) else {
                continue;
            };
            let seg_start = rod_seg_start(rod_idx);
            let seg_count = rod_seg_count(rod_idx);
            if seg_count == 0 || seg_start >= q.len() {
                continue;
            }
            // Lug rides on segment 0 (the input end of the rod).
            let qr = q[seg_start];
            let (p_lug, dp_dq) = rod_actuator_lug_pos_and_tangent(rod, qr);
            let diff = v3_sub(self.tip_pos, p_lug);
            let dist_sq = v3_dot(diff, diff);
            if dist_sq >= r_c * r_c {
                continue;
            }
            let dist = dist_sq.sqrt();
            let pen = r_c - dist;
            let n_hat = if dist > 1.0e-12 {
                v3_scale(diff, 1.0 / dist)
            } else {
                normalize_or_default(dp_dq, [1.0, 0.0, 0.0])
            };

            let f_mag = self.k_contact * pen;
            u_contact += 0.5 * self.k_contact * pen * pen;
            let f_on_tip = v3_scale(n_hat, f_mag);
            let f_on_lug = v3_scale(n_hat, -f_mag);

            // Newton's third law + chain rule generalized force Q_rod = dot(F_lug, dp_lug/dq).
            f_tip = v3_add(f_tip, f_on_tip);
            f_contact_total = v3_add(f_contact_total, f_on_tip);
            let q_force = v3_dot(f_on_lug, dp_dq);
            f_cons[seg_start] += q_force;

            if record_telemetry {
                let q_abs = q_force.abs();
                seg_steric_force[seg_start] = seg_steric_force[seg_start].max(q_abs.max(f_mag));
                let anchor = [
                    (0.5 * (self.tip_pos[0] + p_lug[0])) as f32,
                    (0.5 * (self.tip_pos[1] + p_lug[1])) as f32,
                    (0.5 * (self.tip_pos[2] + p_lug[2])) as f32,
                ];
                let replace = peak_contact.is_none_or(|(_, _, prev_f)| f_mag > prev_f);
                if replace {
                    peak_contact = Some((anchor, pen, f_mag));
                }
            }
        }

        self.tip_force = f_tip;
        self.contact_force_vec = f_contact_total;
        self.contact_force_mag = v3_norm(f_contact_total);
        HexapodForceEval {
            u_spring,
            u_contact,
            peak_contact,
        }
    }

    /// Solves exact 6-6 triangulated Stewart Platform inverse kinematics from the live dynamical
    /// tip pose and builds a complete [`HexapodSnapshot`] for 3D rendering and telemetry.
    #[must_use]
    pub(crate) fn snapshot(&self, scale: UnitScale) -> HexapodSnapshot {
        let base_center = [self.gantry_xy[0], self.gantry_xy[1], self.base_z];
        let platform_center = [
            self.tip_pos[0],
            self.tip_pos[1],
            self.tip_pos[2] + self.spec.stylus_length_stroke,
        ];

        // Subtle compliance reaction tilt on the lower platform from lateral tip contact force.
        let k_rot = (self.k_eff[0] * self.spec.platform_radius_stroke.max(1.0)).max(1.0);
        let max_tilt = 7.0_f64.to_radians();
        let rx = (-self.contact_force_vec[1] * self.spec.stylus_length_stroke / k_rot)
            .clamp(-max_tilt, max_tilt);
        let ry = (self.contact_force_vec[0] * self.spec.stylus_length_stroke / k_rot)
            .clamp(-max_tilt, max_tilt);

        let mut struts = [HexapodStrutPose {
            base_anchor: [0.0; 3],
            platform_anchor: [0.0; 3],
            length_stroke: 0.0,
            stroke_delta: 0.0,
        }; 6];

        for ((strut, &b_local), &p_local) in struts
            .iter_mut()
            .zip(&self.base_anchors_local)
            .zip(&self.platform_anchors_local)
        {
            let b_world = v3_add(base_center, b_local);
            let p_world = v3_add(platform_center, rotate_xy(p_local, rx, ry));
            let len = v3_norm(v3_sub(p_world, b_world));
            *strut = HexapodStrutPose {
                base_anchor: [b_world[0] as f32, b_world[1] as f32, b_world[2] as f32],
                platform_anchor: [p_world[0] as f32, p_world[1] as f32, p_world[2] as f32],
                length_stroke: len as f32,
                stroke_delta: (len - self.neutral_strut_len) as f32,
            };
        }

        let deflection = v3_norm(v3_sub(self.tip_pos, self.cmd_pos));
        let phase = self.active.as_ref().map_or(HexapodPhase::Idle, |a| a.phase);
        let stalled = matches!(phase, HexapodPhase::Pushing) && deflection > 0.14;

        HexapodSnapshot {
            phase,
            target_rod: self.active.as_ref().map(|a| a.rod_idx),
            target_q: self.active.as_ref().map_or(0.0, |a| a.target_q as f32),
            queued_count: self.queue.len(),
            gantry_xy: [self.gantry_xy[0] as f32, self.gantry_xy[1] as f32],
            base_z: self.base_z as f32,
            platform_center: [
                platform_center[0] as f32,
                platform_center[1] as f32,
                platform_center[2] as f32,
            ],
            platform_tilt_rad: [rx as f32, ry as f32],
            tip_pos: [
                self.tip_pos[0] as f32,
                self.tip_pos[1] as f32,
                self.tip_pos[2] as f32,
            ],
            cmd_pos: [
                self.cmd_pos[0] as f32,
                self.cmd_pos[1] as f32,
                self.cmd_pos[2] as f32,
            ],
            contact_force_reduced: self.contact_force_mag as f32,
            contact_force_si_n: scale.force_to_si(self.contact_force_mag),
            tip_deflection_stroke: deflection as f32,
            stalled,
            struts,
            base_radius: self.spec.base_radius_stroke as f32,
            platform_radius: self.spec.platform_radius_stroke as f32,
            stylus_length: self.spec.stylus_length_stroke as f32,
            rail_bounds_xy: [
                self.rail_bounds_xy[0] as f32,
                self.rail_bounds_xy[1] as f32,
                self.rail_bounds_xy[2] as f32,
                self.rail_bounds_xy[3] as f32,
            ],
        }
    }

    fn pick_nearest_queued(&self, circuit: &CircuitSpec, rod_q: &impl Fn(usize) -> f64) -> usize {
        let mut best_i = 0;
        let mut best_d2 = f64::INFINITY;
        for (idx, cmd) in self.queue.iter().enumerate() {
            if let Some(rod) = circuit.rods.get(cmd.rod_idx) {
                let (p, _) = rod_actuator_lug_pos_and_tangent(rod, rod_q(cmd.rod_idx));
                let dx = p[0] - self.gantry_xy[0];
                let dy = p[1] - self.gantry_xy[1];
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = idx;
                }
            }
        }
        best_i
    }
}

fn normalize_or_default(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(v);
    if n > 1.0e-12 {
        v3_scale(v, 1.0 / n)
    } else {
        fallback
    }
}

/// Builds the exact 6-6 triangulated Stewart Platform base and platform local joint layouts
/// matching `eutactic-phys::stewart_ik::StewartGeometry::symmetric_hexapod`.
fn build_stewart_anchor_layout(spec: &HexapodSpec) -> ([[f64; 3]; 6], [[f64; 3]; 6], f64) {
    let sep = spec.pair_half_sep_deg.to_radians();
    let base_angles = [
        -sep,
        sep,
        TAU / 3.0 - sep,
        TAU / 3.0 + sep,
        2.0 * TAU / 3.0 - sep,
        2.0 * TAU / 3.0 + sep,
    ];
    let plat_angles = [
        -TAU / 6.0 + sep,
        TAU / 6.0 - sep,
        TAU / 6.0 + sep,
        TAU / 2.0 - sep,
        TAU / 2.0 + sep,
        5.0 * TAU / 6.0 - sep,
    ];

    let mut base = [[0.0; 3]; 6];
    let mut plat = [[0.0; 3]; 6];
    for k in 0..6 {
        let (sb, cb) = base_angles[k].sin_cos();
        base[k] = [
            spec.base_radius_stroke * cb,
            spec.base_radius_stroke * sb,
            0.0,
        ];
        let (sp, cp) = plat_angles[k].sin_cos();
        plat[k] = [
            spec.platform_radius_stroke * cp,
            spec.platform_radius_stroke * sp,
            0.0,
        ];
    }

    let neutral_diff = [
        plat[0][0] - base[0][0],
        plat[0][1] - base[0][1],
        -spec.nominal_height_stroke,
    ];
    let neutral_len = v3_norm(neutral_diff);
    (base, plat, neutral_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Axis, RodSpec};

    #[test]
    fn actuator_lug_jacobian_matches_central_finite_difference_all_motions() {
        let scale = UnitScale::diamond_nm();
        let motions = [
            MotionKind::Linear(Axis::X),
            MotionKind::Linear(Axis::Y),
            MotionKind::Rotary {
                pivot: [1.5, -2.0, 0.0],
                axis: Axis::Z,
                angle_start_rad: -0.3,
                angle_sweep_rad: 0.42,
            },
            MotionKind::ParallelCrank {
                pivots: [[0.0, -1.5, 0.0], [3.0, -1.5, 0.0]],
                crank_radius: 1.5,
                angle_start_rad: 1.15,
                angle_sweep_rad: -0.68,
            },
        ];

        let eps = 1.0e-6;
        for motion in motions {
            let mut rod = RodSpec::default_for_scale(
                "test_in",
                RodRole::Input,
                Axis::X,
                0,
                [0.5, 1.0, 0.0],
                4.0,
                scale,
            );
            rod.motion = motion;
            for &q in &[0.0, 0.25, 0.5, 0.75, 1.0] {
                let (_, analytic) = rod_actuator_lug_pos_and_tangent(&rod, q);
                let (p_hi, _) = rod_actuator_lug_pos_and_tangent(&rod, q + eps);
                let (p_lo, _) = rod_actuator_lug_pos_and_tangent(&rod, q - eps);
                for a in 0..3 {
                    let fd = (p_hi[a] - p_lo[a]) / (2.0 * eps);
                    assert!(
                        (analytic[a] - fd).abs() < 1.0e-6,
                        "Jacobian mismatch for {motion:?} at q={q} axis={a}: analytic={} fd={fd}",
                        analytic[a]
                    );
                }
            }
        }
    }

    #[test]
    fn hexapod_physically_toggles_pdk1_parallel_crank_latch_and_conserves_first_law() {
        use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
        use crate::model::{ClockDriveSpec, DriveKind, Regime};
        use crate::solver::SimWorld;

        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();
        let mut rod = RodSpec::default_for_scale(
            "in_rotary",
            RodRole::Input,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.2,
            scale,
        );
        rod.motion = MotionKind::ParallelCrank {
            pivots: [[0.0, -2.5, 0.0], [3.2, -2.5, 0.0]],
            crank_radius: 2.5,
            angle_start_rad: 1.37,
            angle_sweep_rad: -0.40,
        };
        rod.initial_q = 0.0;

        let spec = CircuitSpec {
            name: "pdk1_hexapod_latch_test".to_owned(),
            description: "Single PDK-1 rotary input toggled physically by 6-DOF hexapod".to_owned(),
            scale,
            regime: Regime::Nanoscale {
                temp_k: 310.15,
                drag_kgps: crate::calibrate::DIAMOND_100_AIREBO_DRAG_KGPS * 0.30,
            },
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 120.0),
            dt_reduced: 0.03,
            rods: vec![rod],
            knobs: Vec::new(),
            drives: vec![ClockDriveSpec {
                rod: 0,
                segment: 0,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: 0.0,
                stiffness_npm: 25.0 * k0,
            }],
            interlocks: Vec::new(),
            guides: Vec::new(),
            steric_wall_law: Default::default(),
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 42).expect("build world");
        world.enable_auto_hexapod();
        world.reset_energy_counters();

        // Queue physical push 0 -> 1.
        world.queue_hexapod_rod_toggle(0, 1.0);
        let mut saw_contact = false;
        let mut saw_pushing = false;
        for _ in 0..8000 {
            world.step_n(1);
            if let Some(snap) = world.hexapod_snapshot() {
                if snap.phase == HexapodPhase::Pushing {
                    saw_pushing = true;
                }
                if snap.contact_force_reduced > 0.05 {
                    saw_contact = true;
                }
            }
            if !world.hexapod_is_busy() {
                break;
            }
        }
        assert!(saw_pushing, "hexapod should enter Pushing phase");
        assert!(
            saw_contact,
            "hexapod stylus must make physical steric contact with rod lug"
        );
        assert!(
            !world.hexapod_is_busy(),
            "hexapod should complete toggle and retract to Idle"
        );

        // Hold for another full clock cycle at 310.15 K with no teleport spring; rod must stay latched at 1.
        world.step_n(4000);
        let q_hi = world.rod_snapshot(0).expect("rod 0").q;
        assert!(
            q_hi > 0.85,
            "PDK-1 input rod must remain latched at logic 1 after hexapod retracts, got q={q_hi:.3}"
        );

        // Verify First-Law energy balance across the physical toggle.
        let resid = world.energy().first_law_residual().abs();
        let scale_e = world
            .energy()
            .external_drive_work
            .abs()
            .max(world.energy().cumulative_dissipation.abs())
            .max(1.0);
        assert!(
            resid / scale_e < 1.0e-2,
            "First-Law relative residual too large after hexapod toggle: resid={resid:.3e}, scale={scale_e:.3e}"
        );

        // Queue reverse physical push 1 -> 0.
        world.queue_hexapod_rod_toggle(0, 0.0);
        for _ in 0..8000 {
            world.step_n(1);
            if !world.hexapod_is_busy() {
                break;
            }
        }
        world.step_n(4000);
        let q_lo = world.rod_snapshot(0).expect("rod 0").q;
        assert!(
            q_lo < 0.15,
            "PDK-1 input rod must remain latched at logic 0 after reverse hexapod toggle, got q={q_lo:.3}"
        );
    }

    #[test]
    fn hexapod_deflects_and_flags_stall_when_rod_is_sterically_jammed() {
        use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
        use crate::model::{ClockDriveSpec, DriveKind, InterlockSpec, Regime};
        use crate::solver::SimWorld;

        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();

        let in_rod = RodSpec::default_for_scale(
            "in_jammed",
            RodRole::Input,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            4.0,
            scale,
        );
        let mut lock_rod = RodSpec::default_for_scale(
            "hard_lock",
            RodRole::Logic,
            Axis::Y,
            0,
            [2.0, -2.0, 0.0],
            4.0,
            scale,
        );
        lock_rod.initial_q = 1.0;

        let spec = CircuitSpec {
            name: "jammed_hexapod_test".to_owned(),
            description:
                "Verifies Newton's third-law hexapod compliance deflection on a jammed rod"
                    .to_owned(),
            scale,
            regime: Regime::conservative(),
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 100.0),
            dt_reduced: 0.025,
            rods: vec![in_rod, lock_rod],
            knobs: Vec::new(),
            drives: vec![
                ClockDriveSpec {
                    rod: 0,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 0.0,
                    stiffness_npm: 25.0 * k0,
                },
                // Hold the blocking rod firmly at q = 1.0 so rod 0 cannot advance past q ~ 0.15.
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 1.0,
                    stiffness_npm: 200.0 * k0,
                },
            ],
            interlocks: vec![InterlockSpec {
                rod_a: 1,
                seg_a: 0,
                rod_b: 0,
                seg_b: 0,
                a_range: [0.5, 1.5],
                b_range: [0.15, 1.2],
                bevel_radius: 0.02,
                stiffness_npm: 250.0 * k0,
                world_anchor: [2.0, 0.0, 0.0],
                pressure_angle_rad: 0.0,
            }],
            guides: Vec::new(),
            steric_wall_law: Default::default(),
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 7).expect("build jammed world");
        world.enable_auto_hexapod();
        world.reset_energy_counters();
        world.queue_hexapod_rod_toggle(0, 1.0);

        let mut max_deflection = 0.0_f32;
        let mut saw_stall = false;
        let mut max_contact_f = 0.0_f32;
        for _ in 0..6000 {
            world.step_n(1);
            if let Some(snap) = world.hexapod_snapshot() {
                max_deflection = max_deflection.max(snap.tip_deflection_stroke);
                max_contact_f = max_contact_f.max(snap.contact_force_reduced);
                if snap.stalled {
                    saw_stall = true;
                }
            }
            if !world.hexapod_is_busy() {
                break;
            }
        }
        assert!(
            saw_stall && max_deflection > 0.20 && max_contact_f > 1.0,
            "jammed rod should deflect hexapod and flag stall: stall={saw_stall}, defl={max_deflection:.3}, f={max_contact_f:.3}"
        );
        // Rod must not clip past the interlock wall.
        let q_jammed = world.rod_snapshot(0).expect("rod 0").q;
        assert!(
            q_jammed < 0.35,
            "jammed rod must stay blocked by interlock, got q={q_jammed:.3}"
        );
        // Even under conservative zero-damping impact, First-Law residual must stay small.
        let resid = world.energy().first_law_residual().abs();
        assert!(
            resid < 0.15,
            "conservative First-Law residual too large on jam impact: {resid:.4e}"
        );
    }

    #[test]
    fn hexapod_waits_for_downstream_clock_retraction_and_latches_interlocked_input() {
        use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
        use crate::model::{ClockDriveSpec, DriveKind, InterlockSpec, Regime};
        use crate::solver::SimWorld;

        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();

        let in_rod = RodSpec::default_for_scale(
            "in_gated",
            RodRole::Input,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.2,
            scale,
        );
        let mut gate_rod = RodSpec::default_for_scale(
            "downstream_gate",
            RodRole::Logic,
            Axis::Y,
            1,
            [1.6, -2.0, 0.0],
            4.0,
            scale,
        );
        gate_rod.initial_q = 1.0;

        let spec = CircuitSpec {
            name: "clocked_interlock_hexapod_test".to_owned(),
            description: "Verifies phase-synchronous push waits for downstream rod retraction"
                .to_owned(),
            scale,
            regime: Regime::diamond_300k(),
            clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 160.0),
            dt_reduced: 0.03,
            rods: vec![in_rod, gate_rod],
            knobs: Vec::new(),
            drives: vec![
                ClockDriveSpec {
                    rod: 0,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 0.0,
                    stiffness_npm: 100.0 * k0,
                },
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 1,
                    channel: ClockChannel::Push,
                    kind: DriveKind::PushForward,
                    constant_target: 0.0,
                    stiffness_npm: 14.0 * k0,
                },
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 1,
                    channel: ClockChannel::Reset,
                    kind: DriveKind::ResetBackward,
                    constant_target: 0.0,
                    stiffness_npm: 18.0 * k0,
                },
            ],
            interlocks: vec![InterlockSpec {
                rod_a: 0,
                seg_a: 0,
                rod_b: 1,
                seg_b: 0,
                a_range: [0.5, 1.45],
                b_range: [0.06, 1.35],
                bevel_radius: 0.04,
                stiffness_npm: 240.0 * k0,
                world_anchor: [1.6, 0.0, 0.0],
                pressure_angle_rad: 0.0,
            }],
            guides: Vec::new(),
            steric_wall_law: Default::default(),
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 123).expect("build clocked world");
        world.enable_auto_hexapod();
        // Queue toggle while downstream rod starts extended at q = 1.0 (blocking a_range = [0.5, 1.45]).
        world.queue_hexapod_rod_toggle(0, 1.0);
        for _ in 0..16_000 {
            world.step_n(1);
            if !world.hexapod_is_busy() {
                break;
            }
        }
        assert!(
            !world.hexapod_is_busy(),
            "hexapod should finish push once downstream retraction window opens"
        );
        // Step another full clock cycle; rod 0 must stay latched at 1.0 and block rod 1.
        world.step_n(5_400);
        let q_in = world.rod_snapshot(0).expect("rod 0").q;
        assert!(
            q_in > 0.85,
            "interlocked input rod must latch at 1.0 after downstream retraction window, got q={q_in:.3}"
        );
    }
}
