//! Interactive Phase-1 mechanical authoring engine for `steric-app`:
//! - Viewport tools (`Orbit`, `Poke`, `DrawRod`, `PlaceLock`)
//! - 3D ray / Z-plane / rod-axis projection helpers for direct manipulation
//! - Snapped 2.5D rod & steric-interlock creation, live rod property edits, and safe index remapping
//! - Bounded Undo / Redo history (`⌘Z` / `⇧⌘Z`)
//! - Reusable `.steric-cell` library (built-in standard cells + save/load/stamp)

use std::collections::{HashMap, HashSet};

use glam::{Vec3, Vec4};
use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveSpec, ClockSchedule,
    ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset, MotionKind,
    Regime, RodRole, RodSpec, StericWallLaw,
};

use crate::camera::{OrbitCamera, circuit_bounds};

/// Schema version for `.steric-cell` reusable mechanical cell files.
pub const STERIC_CELL_SCHEMA_VERSION: u32 = 1;

/// Default XY grid snap increment in reduced stroke units (`0.5` stroke).
pub const GRID_SNAP_STROKES: f32 = 0.5;

/// Default X-rod plane Z elevation in stroke units (`PDK-0`).
pub const X_PLANE_Z: f32 = 0.0;

/// Default Y-rod plane Z elevation in stroke units (`PDK-0`).
pub const Y_PLANE_Z: f32 = 0.52;

/// Active interactive 3D viewport manipulation tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportTool {
    /// Standard CAD orbit / pan / click-inspect navigation (`1`).
    #[default]
    Orbit,
    /// Tactile virtual-spring drag on any rod + hand-crank phase drag on empty space (`2`).
    Poke,
    /// Click-drag on the snapped X/Y plane to sketch new rods directly in 3D (`3`).
    DrawRod,
    /// Click an X/Y rod crossing to place or cycle a steric interlock (`4`).
    PlaceLock,
}

impl ViewportTool {
    /// Toolbar index (`0..=3`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Orbit => 0,
            Self::Poke => 1,
            Self::DrawRod => 2,
            Self::PlaceLock => 3,
        }
    }

    /// Concise plain-language button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::Poke => "Poke",
            Self::DrawRod => "Draw Rod",
            Self::PlaceLock => "Lock",
        }
    }
}

/// Steric interlock blocking polarity selectable in `PlaceLock` mode and the rod inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LockPolarity {
    /// Standard inverting lock (`NOT` / `NOR`): rod A at logic `1` blocks rod B.
    #[default]
    BlockOnOne,
    /// Non-inverting lock (`BUF`): rod A at logic `0` blocks rod B.
    BlockOnZero,
    /// Reversible time-symmetric lock used in 8-phase SCRL fabrics.
    Symmetric,
}

impl LockPolarity {
    /// Plain-language label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::BlockOnOne => "NOT (Block on 1)",
            Self::BlockOnZero => "BUF (Block on 0)",
            Self::Symmetric => "Symmetric",
        }
    }

    /// Short chip label.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::BlockOnOne => "NOT",
            Self::BlockOnZero => "BUF",
            Self::Symmetric => "Sym",
        }
    }

    /// Next polarity in click-cycle order (`None` means remove lock on 4th click).
    #[must_use]
    pub const fn next_in_cycle(self) -> Option<Self> {
        match self {
            Self::BlockOnOne => Some(Self::BlockOnZero),
            Self::BlockOnZero => Some(Self::Symmetric),
            Self::Symmetric => None,
        }
    }

    /// Forbidden `(a_range, b_range, bevel_radius)` configuration-space box for this polarity.
    #[must_use]
    pub const fn lock_ranges(self) -> ([f64; 2], [f64; 2], f64) {
        match self {
            Self::BlockOnOne => ([0.50, 1.45], [0.16, 1.35], 0.05),
            Self::BlockOnZero => ([-0.45, 0.50], [0.16, 1.35], 0.05),
            Self::Symmetric => ([0.015, 1.45], [0.015, 1.45], 0.12),
        }
    }
}

/// Classifies an existing [`InterlockSpec`] into its nearest [`LockPolarity`].
#[must_use]
pub fn classify_lock_polarity(il: &InterlockSpec) -> LockPolarity {
    if il.a_range[0] < -0.1 {
        LockPolarity::BlockOnZero
    } else if il.a_range[0] < 0.25 && il.b_range[0] < 0.10 {
        LockPolarity::Symmetric
    } else {
        LockPolarity::BlockOnOne
    }
}

/// Active 3D authoring preview overlay state passed into `StericRenderer`.
#[derive(Debug, Clone, Default)]
pub struct AuthorPreview {
    /// Whether the snapped 2.5D authoring grid overlay should be rendered.
    pub show_grid: bool,
    /// Active grid Z elevation (`0.0` for X-rods, `0.52` for Y-rods).
    pub grid_z: f32,
    /// Optional hovered snapped point on the active grid plane.
    pub hover_grid_xy: Option<[f32; 2]>,
    /// Optional live ghost rod currently being click-dragged in `DrawRod` mode.
    pub ghost_rod: Option<GhostRodPreview>,
    /// Optional hovered crossing candidate in `PlaceLock` mode.
    pub hover_crossing: Option<CrossingHit>,
    /// Optional active tactile poke target marker `(rod_idx, target_q, blocked)`.
    pub poke_marker: Option<(usize, f32, bool)>,
}

/// Geometry descriptor for a live semi-transparent ghost rod during `DrawRod` drag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhostRodPreview {
    /// Rod sliding axis (`Axis::X` or `Axis::Y`).
    pub axis: Axis,
    /// World origin `[x, y, z]` in stroke units.
    pub origin: [f32; 3],
    /// Rod length in stroke units.
    pub length: f32,
    /// Rod cross-section `[w, h]`.
    pub cross_section: [f32; 2],
    /// Functional role (controls ghost tint).
    pub role: RodRole,
}

/// Candidate steric crossing between an X-rod and a Y-rod.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingHit {
    /// Index of the X-axis (locking) rod.
    pub rod_a: usize,
    /// Index of the Y-axis (locked) rod.
    pub rod_b: usize,
    /// World XY intersection point `[x, y]` in stroke units.
    pub world_xy: [f32; 2],
    /// Existing interlock index between `(rod_a, rod_b)`, if already locked.
    pub existing_interlock: Option<usize>,
    /// Existing lock polarity, if already locked.
    pub existing_polarity: Option<LockPolarity>,
}

/// Unprojects normalized viewport coordinates `(u, v) in [0, 1]^2` into a world-space ray
/// `(origin, unit_dir)` matching `OrbitCamera::view_proj`.
#[must_use]
pub fn viewport_ray(camera: &OrbitCamera, aspect: f32, u: f32, v: f32) -> (Vec3, Vec3) {
    let vp = camera.view_proj(aspect.max(0.05));
    let inv_vp = vp.inverse();
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;

    let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let near_w = if near_clip.w.abs() > 1.0e-7 {
        near_clip.truncate() / near_clip.w
    } else {
        camera.eye()
    };
    let far_w = if far_clip.w.abs() > 1.0e-7 {
        far_clip.truncate() / far_clip.w
    } else {
        camera.target
    };
    let dir = (far_w - near_w).normalize_or_zero();
    (near_w, dir)
}

/// Intersects a 3D ray with the horizontal plane `z = plane_z`.
#[must_use]
pub fn intersect_z_plane(ray_origin: Vec3, ray_dir: Vec3, plane_z: f32) -> Option<Vec3> {
    if ray_dir.z.abs() < 1.0e-5 {
        return None;
    }
    let t = (plane_z - ray_origin.z) / ray_dir.z;
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    Some(ray_origin + ray_dir * t)
}

/// Snaps a scalar coordinate to the nearest multiple of `step`.
#[must_use]
pub fn snap_to_grid(val: f32, step: f32) -> f32 {
    let s = step.max(0.05);
    (val / s).round() * s
}

/// Projects a cursor ray onto the infinite 3D line of `rod`'s motion axis and returns the
/// signed distance `s` (in stroke units) from `rod.origin` along `rod.axis`.
///
/// Using the exact closest-point-between-two-skew-lines formula ensures 1:1 perspective-accurate
/// tactile rod dragging from any orbit pitch/yaw.
#[must_use]
pub fn project_ray_onto_rod_axis(ray_origin: Vec3, ray_dir: Vec3, rod: &RodSpec) -> Option<f64> {
    let line_p = Vec3::from_array(rod.origin);
    let line_d = Vec3::from_array(rod.axis.unit_vec()).normalize_or_zero();
    let r_d = ray_dir.normalize_or_zero();
    if line_d.length_squared() < 0.5 || r_d.length_squared() < 0.5 {
        return None;
    }
    let w0 = line_p - ray_origin;
    let a = line_d.dot(line_d);
    let b = line_d.dot(r_d);
    let c = r_d.dot(r_d);
    let d = line_d.dot(w0);
    let e = r_d.dot(w0);
    let denom = a * c - b * b;
    if denom.abs() < 1.0e-5 {
        return None;
    }
    let s = (b * e - c * d) / denom;
    if s.is_finite() {
        Some(f64::from(s))
    } else {
        None
    }
}

/// Builds a clean, blank 4-phase mechanical authoring grid at the requested material scale.
#[must_use]
pub fn build_blank_grid_spec(material: MaterialPreset) -> CircuitSpec {
    let scale = material.unit_scale();
    let regime = material.regime();
    CircuitSpec {
        name: "Blank Mechanical Grid".to_owned(),
        description: "Interactive blank 2.5D mechanical rod-logic canvas (Draw Rods, Place Locks, Stamp Cells).".to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, 120.0),
        dt_reduced: 0.004,
        rods: Vec::new(),
        knobs: Vec::new(),
        drives: Vec::new(),
        interlocks: Vec::new(),
        guides: Vec::new(),
        steric_wall_law: StericWallLaw::Linear,
        io_metadata: Vec::new(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

/// Computes a ghost rod preview from drag start/end points on the snapped grid.
#[must_use]
pub fn compute_ghost_rod(
    axis: Axis,
    start_xy: [f32; 2],
    end_xy: [f32; 2],
    role: RodRole,
) -> GhostRodPreview {
    let sx = snap_to_grid(start_xy[0], GRID_SNAP_STROKES);
    let sy = snap_to_grid(start_xy[1], GRID_SNAP_STROKES);
    let ex = snap_to_grid(end_xy[0], GRID_SNAP_STROKES);
    let ey = snap_to_grid(end_xy[1], GRID_SNAP_STROKES);
    match axis {
        Axis::Y => {
            let y0 = sy.min(ey);
            let len = (ey - sy).abs().max(3.0);
            GhostRodPreview {
                axis: Axis::Y,
                origin: [sx, y0, Y_PLANE_Z],
                length: len,
                cross_section: [0.32, 0.32],
                role,
            }
        }
        Axis::X | Axis::Z => {
            let x0 = sx.min(ex);
            let len = (ex - sx).abs().max(3.0);
            GhostRodPreview {
                axis: Axis::X,
                origin: [x0, sy, X_PLANE_Z],
                length: len,
                cross_section: [0.32, 0.32],
                role,
            }
        }
    }
}

/// Generates a unique rod name with `prefix` that does not collide with any rod in `spec`.
#[must_use]
pub fn next_unique_rod_name(spec: &CircuitSpec, prefix: &str) -> String {
    let existing: HashSet<&str> = spec.rods.iter().map(|r| r.name.as_str()).collect();
    for i in 0..100_000 {
        let candidate = format!("{prefix}_{i}");
        if !existing.contains(candidate.as_str()) {
            return candidate;
        }
    }
    format!("{prefix}_{}", spec.rods.len())
}

/// Appends a new snapped linear rod, its clock/input drive, and (outside `SiliconMemsUm`) its
/// matching cutaway guide rail to `spec`.
pub fn add_snapped_rod(
    spec: &mut CircuitSpec,
    axis: Axis,
    start_xy: [f32; 2],
    end_xy: [f32; 2],
    role: RodRole,
    phase: usize,
) -> (usize, String) {
    let ghost = compute_ghost_rod(axis, start_xy, end_xy, role);
    let prefix = match (role, ghost.axis) {
        (RodRole::Input, Axis::X) => "in_x",
        (RodRole::Input, _) => "in_y",
        (RodRole::Output, Axis::X) => "out_x",
        (RodRole::Output, _) => "out_y",
        (RodRole::ClockBar, _) => "clk",
        (RodRole::Logic, Axis::X) => "rod_x",
        (RodRole::Logic, _) => "rod_y",
    };
    let name = next_unique_rod_name(spec, prefix);
    let num_phases = spec.clock.num_phases().max(1);
    let clamped_phase = phase % num_phases;
    let scale = spec.scale;
    let k0 = scale.stiffness_npm();

    let mut rod = RodSpec::default_for_scale(
        name.clone(),
        role,
        ghost.axis,
        clamped_phase,
        ghost.origin,
        ghost.length,
        scale,
    );
    rod.cross_section = ghost.cross_section;
    // Give Logic / Output rods a mild bistable detent unless MEMS/retractile adiabatic.
    if matches!(role, RodRole::Logic | RodRole::Output)
        && matches!(spec.clock.topology, ClockTopology::FourPhasePipelined)
    {
        rod.detent_barrier_j = 0.0;
    }

    let rod_idx = spec.rods.len();
    spec.rods.push(rod);

    let drive = match role {
        RodRole::Input => ClockDriveSpec {
            rod: rod_idx,
            segment: 0,
            phase: clamped_phase,
            channel: ClockChannel::Main,
            kind: DriveKind::ConstantTarget,
            constant_target: 0.0,
            stiffness_npm: 80.0 * k0,
        },
        RodRole::Logic | RodRole::Output | RodRole::ClockBar => ClockDriveSpec {
            rod: rod_idx,
            segment: 0,
            phase: clamped_phase,
            channel: ClockChannel::Main,
            kind: DriveKind::Bidirectional,
            constant_target: 0.0,
            stiffness_npm: 10.0 * k0,
        },
    };
    spec.drives.push(drive);

    if !matches!(spec.regime, Regime::MemsFlexure { .. }) {
        let guide = guide_for_rod(ghost.axis, ghost.origin, ghost.length);
        spec.guides.push(guide);
    }

    (rod_idx, format!("Add rod '{name}'"))
}

fn guide_for_rod(axis: Axis, origin: [f32; 3], length: f32) -> GuideSpec {
    match axis {
        Axis::X => GuideSpec {
            center: [origin[0] + 0.5 * length + 0.4, origin[1], origin[2] - 0.30],
            size: [length + 1.2, 0.68, 0.16],
        },
        Axis::Y => GuideSpec {
            center: [origin[0], origin[1] + 0.5 * length + 0.4, origin[2] + 0.30],
            size: [0.68, length + 1.2, 0.16],
        },
        Axis::Z => GuideSpec {
            center: [origin[0], origin[1], origin[2] + 0.5 * length],
            size: [0.68, 0.68, length + 0.6],
        },
    }
}

/// Finds the nearest valid orthogonal crossing between an X-axis rod and a Y-axis rod within
/// `max_dist` stroke units of `world_xy`.
#[must_use]
pub fn find_nearest_crossing(
    spec: &CircuitSpec,
    world_xy: [f32; 2],
    max_dist: f32,
) -> Option<CrossingHit> {
    let mut best: Option<(f32, CrossingHit)> = None;
    let margin = 0.65_f32;

    for (ia, ra) in spec.rods.iter().enumerate() {
        if ra.axis != Axis::X {
            continue;
        }
        let ax0 = ra.origin[0] - margin;
        let ax1 = ra.origin[0] + ra.length + 1.0 + margin;
        let ay = ra.origin[1];

        for (ib, rb) in spec.rods.iter().enumerate() {
            if rb.axis != Axis::Y {
                continue;
            }
            let bx = rb.origin[0];
            let by0 = rb.origin[1] - margin;
            let by1 = rb.origin[1] + rb.length + 1.0 + margin;

            if bx < ax0 || bx > ax1 || ay < by0 || ay > by1 {
                continue;
            }
            let dist = (bx - world_xy[0]).hypot(ay - world_xy[1]);
            if dist > max_dist {
                continue;
            }
            let existing = spec.interlocks.iter().position(|il| {
                (il.rod_a == ia && il.rod_b == ib) || (il.rod_a == ib && il.rod_b == ia)
            });
            let existing_polarity =
                existing.map(|idx| classify_lock_polarity(&spec.interlocks[idx]));
            let hit = CrossingHit {
                rod_a: ia,
                rod_b: ib,
                world_xy: [bx, ay],
                existing_interlock: existing,
                existing_polarity,
            };
            if best.is_none_or(|(best_d, _)| dist < best_d) {
                best = Some((dist, hit));
            }
        }
    }

    best.map(|(_, hit)| hit)
}

/// Places a new physically aligned steric interlock + matched pair of 3D knobs at `(rod_a, rod_b)`,
/// or updates/cycles an existing interlock between them.
pub fn place_or_cycle_interlock(
    spec: &mut CircuitSpec,
    rod_a: usize,
    rod_b: usize,
    crossing_xy: [f32; 2],
    polarity_override: Option<LockPolarity>,
) -> Option<String> {
    let ra = spec.rods.get(rod_a)?.clone();
    let rb = spec.rods.get(rod_b)?.clone();
    let existing = spec.interlocks.iter().position(|il| {
        (il.rod_a == rod_a && il.rod_b == rod_b) || (il.rod_a == rod_b && il.rod_b == rod_a)
    });

    if let Some(il_idx) = existing {
        let cur_pol = classify_lock_polarity(&spec.interlocks[il_idx]);
        let next_pol = match polarity_override {
            Some(p) => Some(p),
            None => cur_pol.next_in_cycle(),
        };
        if let Some(pol) = next_pol {
            let (a_range, b_range, bevel) = pol.lock_ranges();
            spec.interlocks[il_idx].a_range = a_range;
            spec.interlocks[il_idx].b_range = b_range;
            spec.interlocks[il_idx].bevel_radius = bevel;
            // Reposition the locking knob on rod_a to visually match BlockOnOne vs BlockOnZero.
            let anchor_x = spec.interlocks[il_idx].world_anchor[0];
            let anchor_y = spec.interlocks[il_idx].world_anchor[1];
            let desired_local_x = match pol {
                LockPolarity::BlockOnOne => anchor_x - ra.origin[0] - 1.0,
                LockPolarity::BlockOnZero | LockPolarity::Symmetric => anchor_x - ra.origin[0],
            };
            for knob in &mut spec.knobs {
                if knob.rod == rod_a {
                    let wy = ra.origin[1] + knob.local_offset[1];
                    let wx = ra.origin[0] + knob.local_offset[0];
                    if (wy - anchor_y).abs() < 0.8 && (wx - anchor_x).abs() < 1.8 {
                        knob.local_offset[0] = desired_local_x;
                    }
                }
            }
            return Some(format!(
                "Set lock {} ↔ {} to {}",
                ra.name,
                rb.name,
                pol.short_label()
            ));
        }
        return remove_interlock(spec, il_idx);
    }

    let pol = polarity_override.unwrap_or(LockPolarity::BlockOnOne);
    let (a_range, b_range, bevel_radius) = pol.lock_ranges();
    let k0 = spec.scale.stiffness_npm();
    let mid_z = 0.5 * (ra.origin[2] + rb.origin[2]);
    let dz_a = mid_z - ra.origin[2];
    let dz_b = mid_z - rb.origin[2];
    let knob_h = (rb.origin[2] - ra.origin[2]).abs().clamp(0.32, 0.52);

    let local_a_x = match pol {
        LockPolarity::BlockOnOne => crossing_xy[0] - ra.origin[0] - 1.0,
        LockPolarity::BlockOnZero | LockPolarity::Symmetric => crossing_xy[0] - ra.origin[0],
    };
    let local_b_y = crossing_xy[1] - rb.origin[1] - 0.50;

    spec.knobs.push(KnobSpec {
        rod: rod_a,
        local_offset: [local_a_x, crossing_xy[1] - ra.origin[1], dz_a],
        size: [0.44, 0.44, knob_h],
    });
    spec.knobs.push(KnobSpec {
        rod: rod_b,
        local_offset: [crossing_xy[0] - rb.origin[0], local_b_y, dz_b],
        size: [0.42, 0.44, knob_h],
    });

    spec.interlocks.push(InterlockSpec {
        rod_a,
        seg_a: 0,
        rod_b,
        seg_b: 0,
        a_range,
        b_range,
        bevel_radius,
        stiffness_npm: 140.0 * k0,
        world_anchor: [crossing_xy[0], crossing_xy[1], mid_z],
        pressure_angle_rad: 0.0,
    });

    Some(format!(
        "Place {} lock {} ↔ {}",
        pol.short_label(),
        ra.name,
        rb.name
    ))
}

/// Removes an interlock by index and cleans up any nearby matched 3D knobs belonging to its pair.
pub fn remove_interlock(spec: &mut CircuitSpec, interlock_idx: usize) -> Option<String> {
    if interlock_idx >= spec.interlocks.len() {
        return None;
    }
    let il = spec.interlocks.remove(interlock_idx);
    let name_a = spec
        .rods
        .get(il.rod_a)
        .map_or_else(|| format!("#{}", il.rod_a), |r| r.name.clone());
    let name_b = spec
        .rods
        .get(il.rod_b)
        .map_or_else(|| format!("#{}", il.rod_b), |r| r.name.clone());

    let anchor = il.world_anchor;
    let rods_snapshot = spec.rods.clone();
    spec.knobs.retain(|k| {
        if k.rod != il.rod_a && k.rod != il.rod_b {
            return true;
        }
        let Some(r) = rods_snapshot.get(k.rod) else {
            return false;
        };
        let wx = r.origin[0] + k.local_offset[0];
        let wy = r.origin[1] + k.local_offset[1];
        let near = (wx - anchor[0]).hypot(wy - anchor[1]) < 1.45;
        !near
    });

    Some(format!("Remove lock {name_a} ↔ {name_b}"))
}

/// Live editable rod mutation dispatched from the Right Inspector or keyboard shortcuts.
#[derive(Debug, Clone)]
pub enum RodEdit {
    /// Rename rod (updating `io_metadata` and attached mechanism drive names).
    Rename(String),
    /// Change functional role (`Input`, `Logic`, `Output`, `ClockBar`), updating its drive type.
    SetRole(RodRole),
    /// Change clock phase index (`0..num_phases`), synced to rod drives.
    SetPhase(usize),
    /// Set bistable detent barrier height in units of `k_B T` at 300 K (`0.0` = adiabatic).
    SetDetentKt(f64),
    /// Nudge rod world origin by `[dx, dy, dz]` stroke units.
    NudgeOrigin([f32; 3]),
    /// Adjust rod length by `delta_len` stroke units (clamped `[1.6, 40.0]`).
    AdjustLength(f32),
    /// Cycle or set polarity of a specific interlock index touching this rod.
    CycleInterlock(usize),
    /// Remove a specific interlock index.
    RemoveInterlock(usize),
    /// Duplicate rod onto an adjacent parallel track (`+2.4` strokes).
    Duplicate,
    /// Delete rod and cleanly remap all remaining knob, drive, interlock, and metadata indices.
    Delete,
}

/// Applies a [`RodEdit`] to `spec`, returning `(new_selected_rod, human_action_label)`.
pub fn apply_rod_edit(
    spec: &mut CircuitSpec,
    rod_idx: usize,
    edit: RodEdit,
) -> Option<(Option<usize>, String)> {
    if rod_idx >= spec.rods.len() {
        return None;
    }
    match edit {
        RodEdit::Rename(raw_name) => {
            let trimmed = raw_name.trim();
            if trimmed.is_empty() {
                return None;
            }
            let old_name = spec.rods[rod_idx].name.clone();
            if old_name == trimmed {
                return None;
            }
            spec.rods[rod_idx].name = trimmed.to_owned();
            for io in &mut spec.io_metadata {
                if io.port == old_name {
                    io.port = trimmed.to_owned();
                }
            }
            for mech in &mut spec.mechanisms {
                match mech {
                    steric_sim::ExternalMechanismSpec::SortingRotor(r)
                        if r.clutch_rod_name == old_name =>
                    {
                        r.clutch_rod_name = trimmed.to_owned();
                    }
                    steric_sim::ExternalMechanismSpec::LinearValve(v)
                        if v.drive_rod_name == old_name =>
                    {
                        v.drive_rod_name = trimmed.to_owned();
                    }
                    steric_sim::ExternalMechanismSpec::ArticulatedArm(a)
                        if a.trigger_rod_name.as_deref() == Some(old_name.as_str()) =>
                    {
                        a.trigger_rod_name = Some(trimmed.to_owned());
                    }
                    _ => {}
                }
            }
            Some((Some(rod_idx), format!("Rename '{old_name}' → '{trimmed}'")))
        }
        RodEdit::SetRole(new_role) => {
            let rod = &mut spec.rods[rod_idx];
            if rod.role == new_role {
                return None;
            }
            let rname = rod.name.clone();
            let phase = rod.phase;
            let init_q = rod.initial_q;
            rod.role = new_role;
            let k0 = spec.scale.stiffness_npm();
            let mut found_drive = false;
            for d in &mut spec.drives {
                if d.rod == rod_idx {
                    found_drive = true;
                    match new_role {
                        RodRole::Input => {
                            d.kind = DriveKind::ConstantTarget;
                            d.constant_target = if init_q > 0.5 { 1.0 } else { 0.0 };
                            d.stiffness_npm = 80.0 * k0;
                        }
                        RodRole::Logic | RodRole::Output | RodRole::ClockBar => {
                            d.kind = DriveKind::Bidirectional;
                            d.phase = phase;
                            d.stiffness_npm = 10.0 * k0;
                        }
                    }
                }
            }
            if !found_drive {
                spec.drives.push(ClockDriveSpec {
                    rod: rod_idx,
                    segment: 0,
                    phase,
                    channel: ClockChannel::Main,
                    kind: if new_role == RodRole::Input {
                        DriveKind::ConstantTarget
                    } else {
                        DriveKind::Bidirectional
                    },
                    constant_target: if init_q > 0.5 { 1.0 } else { 0.0 },
                    stiffness_npm: if new_role == RodRole::Input {
                        80.0 * k0
                    } else {
                        10.0 * k0
                    },
                });
            }
            Some((Some(rod_idx), format!("Set '{rname}' role to {new_role:?}")))
        }
        RodEdit::SetPhase(phase) => {
            let num_phases = spec.clock.num_phases().max(1);
            let p = phase % num_phases;
            if spec.rods[rod_idx].phase == p {
                return None;
            }
            let rname = spec.rods[rod_idx].name.clone();
            spec.rods[rod_idx].phase = p;
            for d in &mut spec.drives {
                if d.rod == rod_idx {
                    d.phase = p;
                }
            }
            Some((Some(rod_idx), format!("Set '{rname}' phase to φ{p}")))
        }
        RodEdit::SetDetentKt(kt) => {
            let kt_clamped = kt.clamp(0.0, 200.0);
            let rname = spec.rods[rod_idx].name.clone();
            let j_val = if spec.scale.length_m < 1.0e-7 {
                kt_clamped * BOLTZMANN_J_PER_K * 300.0
            } else {
                // Scale proportionally to reduced energy unit on macro/MEMS presets.
                (kt_clamped / 45.0) * 0.15 * spec.scale.energy_j()
            };
            spec.rods[rod_idx].detent_barrier_j = j_val;
            Some((
                Some(rod_idx),
                if kt_clamped <= 0.01 {
                    format!("Set '{rname}' detent to Adiabatic (0)")
                } else {
                    format!("Set '{rname}' detent to {kt_clamped:.0} kT")
                },
            ))
        }
        RodEdit::NudgeOrigin(delta) => {
            let rname = spec.rods[rod_idx].name.clone();
            for (dst, &d) in spec.rods[rod_idx].origin.iter_mut().zip(&delta) {
                *dst += d;
            }
            // Keep rotary/crank pivots synced if applicable.
            match &mut spec.rods[rod_idx].motion {
                MotionKind::Rotary { pivot, .. } => {
                    for a in 0..3 {
                        pivot[a] += delta[a];
                    }
                }
                MotionKind::ParallelCrank { pivots, .. } => {
                    for pv in pivots {
                        for a in 0..3 {
                            pv[a] += delta[a];
                        }
                    }
                }
                MotionKind::Linear(_) => {}
            }
            for il in &mut spec.interlocks {
                if il.rod_a == rod_idx || il.rod_b == rod_idx {
                    il.world_anchor[0] += 0.5 * delta[0];
                    il.world_anchor[1] += 0.5 * delta[1];
                }
            }
            Some((Some(rod_idx), format!("Move rod '{rname}'")))
        }
        RodEdit::AdjustLength(delta_len) => {
            let rname = spec.rods[rod_idx].name.clone();
            let old_len = spec.rods[rod_idx].length;
            let new_len = (old_len + delta_len).clamp(1.6, 40.0);
            if (new_len - old_len).abs() < 1.0e-4 {
                return None;
            }
            spec.rods[rod_idx].length = new_len;
            Some((
                Some(rod_idx),
                format!("Resize '{rname}' length to {new_len:.1}"),
            ))
        }
        RodEdit::CycleInterlock(il_idx) => {
            let il = spec.interlocks.get(il_idx).cloned()?;
            let msg = place_or_cycle_interlock(
                spec,
                il.rod_a,
                il.rod_b,
                [il.world_anchor[0], il.world_anchor[1]],
                None,
            )?;
            Some((Some(rod_idx), msg))
        }
        RodEdit::RemoveInterlock(il_idx) => {
            let msg = remove_interlock(spec, il_idx)?;
            Some((Some(rod_idx), msg))
        }
        RodEdit::Duplicate => {
            let mut copy = spec.rods[rod_idx].clone();
            let src_name = copy.name.clone();
            let new_name = next_unique_rod_name(spec, &src_name);
            copy.name = new_name.clone();
            let offset = match copy.axis {
                Axis::X => [0.0, 2.4, 0.0],
                Axis::Y => [2.4, 0.0, 0.0],
                Axis::Z => [2.4, 0.0, 0.0],
            };
            for (dst, &d) in copy.origin.iter_mut().zip(&offset) {
                *dst += d;
            }
            match &mut copy.motion {
                MotionKind::Rotary { pivot, .. } => {
                    for a in 0..3 {
                        pivot[a] += offset[a];
                    }
                }
                MotionKind::ParallelCrank { pivots, .. } => {
                    for pv in pivots {
                        for a in 0..3 {
                            pv[a] += offset[a];
                        }
                    }
                }
                MotionKind::Linear(_) => {}
            }
            let new_idx = spec.rods.len();
            let new_axis = copy.axis;
            let new_origin = copy.origin;
            let new_len = copy.length;
            spec.rods.push(copy);

            let src_drives: Vec<ClockDriveSpec> = spec
                .drives
                .iter()
                .filter(|d| d.rod == rod_idx)
                .cloned()
                .map(|mut d| {
                    d.rod = new_idx;
                    d
                })
                .collect();
            spec.drives.extend(src_drives);
            if !matches!(spec.regime, Regime::MemsFlexure { .. }) {
                spec.guides
                    .push(guide_for_rod(new_axis, new_origin, new_len));
            }
            Some((
                Some(new_idx),
                format!("Duplicate '{src_name}' → '{new_name}'"),
            ))
        }
        RodEdit::Delete => {
            let removed = spec.rods.remove(rod_idx);
            let removed_name = removed.name;
            spec.knobs.retain_mut(|k| {
                if k.rod == rod_idx {
                    return false;
                }
                if k.rod > rod_idx {
                    k.rod -= 1;
                }
                true
            });
            spec.drives.retain_mut(|d| {
                if d.rod == rod_idx {
                    return false;
                }
                if d.rod > rod_idx {
                    d.rod -= 1;
                }
                true
            });
            spec.interlocks.retain_mut(|il| {
                if il.rod_a == rod_idx || il.rod_b == rod_idx {
                    return false;
                }
                if il.rod_a > rod_idx {
                    il.rod_a -= 1;
                }
                if il.rod_b > rod_idx {
                    il.rod_b -= 1;
                }
                true
            });
            spec.io_metadata.retain(|io| io.port != removed_name);
            let next_sel = if spec.rods.is_empty() {
                None
            } else {
                Some(rod_idx.min(spec.rods.len() - 1))
            };
            Some((next_sel, format!("Delete rod '{removed_name}'")))
        }
    }
}

/// Bounded snapshot-based Undo / Redo history for direct circuit editing (`⌘Z` / `⇧⌘Z`).
#[derive(Debug, Clone)]
pub struct UndoHistory {
    undo: Vec<(String, CircuitSpec)>,
    redo: Vec<(String, CircuitSpec)>,
    max_depth: usize,
}

impl Default for UndoHistory {
    fn default() -> Self {
        Self::new(64)
    }
}

impl UndoHistory {
    /// Creates an empty undo/redo history capped at `max_depth` snapshots.
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            max_depth: max_depth.max(4),
        }
    }

    /// Records the pre-mutation `before` spec under `label` and clears the redo stack.
    pub fn push(&mut self, label: impl Into<String>, before: CircuitSpec) {
        self.redo.clear();
        if self.undo.len() >= self.max_depth {
            self.undo.remove(0);
        }
        self.undo.push((label.into(), before));
    }

    /// Pops the latest undo snapshot, pushing `current` onto the redo stack.
    pub fn undo(&mut self, current: CircuitSpec) -> Option<(String, CircuitSpec)> {
        let (label, prev) = self.undo.pop()?;
        self.redo.push((label.clone(), current));
        Some((label, prev))
    }

    /// Pops the latest redo snapshot, pushing `current` back onto the undo stack.
    pub fn redo(&mut self, current: CircuitSpec) -> Option<(String, CircuitSpec)> {
        let (label, next) = self.redo.pop()?;
        self.undo.push((label.clone(), current));
        Some((label, next))
    }

    /// Clears all undo and redo entries (called when loading an unrelated preset/file).
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }

    /// Returns `true` when at least one undo step is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Returns `true` when at least one redo step is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Human-readable label of the next undoable action.
    #[must_use]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|(l, _)| l.as_str())
    }

    /// Human-readable label of the next redoable action.
    #[must_use]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|(l, _)| l.as_str())
    }
}

/// Reusable `.steric-cell` mechanical standard-cell template that can be saved, loaded, and
/// stamped onto any circuit grid with automatic index remapping and name deduplication.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StericCell {
    /// File schema version (`1`).
    pub schema_version: u32,
    /// Human-readable cell name (e.g. `"NOT Inverter"`).
    pub name: String,
    /// Short cell description.
    pub description: String,
    /// Cell rods normalized so their XY bounding-box minimum sits near `(0, 0)`.
    pub rods: Vec<RodSpec>,
    /// Cell steric knobs referencing local `0..rods.len()` indices.
    pub knobs: Vec<KnobSpec>,
    /// Cell clock/input drives referencing local `0..rods.len()` indices.
    pub drives: Vec<ClockDriveSpec>,
    /// Cell steric interlocks referencing local `0..rods.len()` indices.
    pub interlocks: Vec<InterlockSpec>,
    /// Cell stationary guide rails normalized to local XY coordinates.
    pub guides: Vec<GuideSpec>,
}

impl StericCell {
    /// Extracts a normalized [`StericCell`] from the entire `spec`.
    #[must_use]
    pub fn from_circuit_spec(spec: &CircuitSpec, name: impl Into<String>) -> Self {
        let all: Vec<usize> = (0..spec.rods.len()).collect();
        Self::from_rod_subset(spec, &all, name, spec.description.clone())
    }

    /// Extracts a normalized [`StericCell`] from a chosen subset of rod indices in `spec`.
    #[must_use]
    pub fn from_rod_subset(
        spec: &CircuitSpec,
        indices: &[usize],
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut rods = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;

        for &old_idx in indices {
            if let Some(r) = spec.rods.get(old_idx)
                && !remap.contains_key(&old_idx)
            {
                let new_idx = rods.len();
                remap.insert(old_idx, new_idx);
                min_x = min_x.min(r.origin[0]);
                min_y = min_y.min(r.origin[1]);
                rods.push(r.clone());
            }
        }
        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
        }
        let shift_x = snap_to_grid(min_x, GRID_SNAP_STROKES);
        let shift_y = snap_to_grid(min_y, GRID_SNAP_STROKES);

        for r in &mut rods {
            r.origin[0] -= shift_x;
            r.origin[1] -= shift_y;
            match &mut r.motion {
                MotionKind::Rotary { pivot, .. } => {
                    pivot[0] -= shift_x;
                    pivot[1] -= shift_y;
                }
                MotionKind::ParallelCrank { pivots, .. } => {
                    for pv in pivots {
                        pv[0] -= shift_x;
                        pv[1] -= shift_y;
                    }
                }
                MotionKind::Linear(_) => {}
            }
        }

        let knobs: Vec<KnobSpec> = spec
            .knobs
            .iter()
            .filter_map(|k| {
                let &new_rod = remap.get(&k.rod)?;
                let mut kc = k.clone();
                kc.rod = new_rod;
                Some(kc)
            })
            .collect();

        let drives: Vec<ClockDriveSpec> = spec
            .drives
            .iter()
            .filter_map(|d| {
                let &new_rod = remap.get(&d.rod)?;
                let mut dc = d.clone();
                dc.rod = new_rod;
                Some(dc)
            })
            .collect();

        let interlocks: Vec<InterlockSpec> = spec
            .interlocks
            .iter()
            .filter_map(|il| {
                let &new_a = remap.get(&il.rod_a)?;
                let &new_b = remap.get(&il.rod_b)?;
                let mut ic = il.clone();
                ic.rod_a = new_a;
                ic.rod_b = new_b;
                ic.world_anchor[0] -= shift_x;
                ic.world_anchor[1] -= shift_y;
                Some(ic)
            })
            .collect();

        let guides: Vec<GuideSpec> = if indices.len() == spec.rods.len() {
            spec.guides
                .iter()
                .map(|g| {
                    let mut gc = g.clone();
                    gc.center[0] -= shift_x;
                    gc.center[1] -= shift_y;
                    gc
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            schema_version: STERIC_CELL_SCHEMA_VERSION,
            name: name.into(),
            description: description.into(),
            rods,
            knobs,
            drives,
            interlocks,
            guides,
        }
    }

    /// Serializes this cell to pretty-printed `.steric-cell` JSON.
    ///
    /// # Errors
    /// Returns a human-readable error if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("failed to serialize cell: {e}"))
    }

    /// Parses a `.steric-cell` JSON document and validates all local rod references.
    ///
    /// # Errors
    /// Returns a human-readable error on malformed JSON or out-of-range indices.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let cell: Self =
            serde_json::from_str(json).map_err(|e| format!("invalid .steric-cell JSON: {e}"))?;
        let n = cell.rods.len();
        if n == 0 {
            return Err("cell contains zero rods".to_owned());
        }
        for k in &cell.knobs {
            if k.rod >= n {
                return Err(format!("cell knob references invalid rod #{}", k.rod));
            }
        }
        for d in &cell.drives {
            if d.rod >= n {
                return Err(format!("cell drive references invalid rod #{}", d.rod));
            }
        }
        for il in &cell.interlocks {
            if il.rod_a >= n || il.rod_b >= n {
                return Err(format!(
                    "cell interlock references invalid rod pair ({}, {})",
                    il.rod_a, il.rod_b
                ));
            }
        }
        Ok(cell)
    }
}

/// Built-in reusable standard cells ready to stamp onto any mechanical authoring grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinCellKind {
    /// 2-rod retractile / clocked `NOT` inverter (`Y = !A`).
    NotInverter,
    /// 3-rod 2-input `NOR` gate (`Y = !(A | B)`).
    Nor2Gate,
    /// 2-stage phase-cascaded mechanical latch (`φ0 → φ1`).
    LatchStage,
    /// Dual-rail cross-coupler pair (`X` locking two parallel `Y` outputs).
    CrossCoupler,
}

impl BuiltinCellKind {
    /// Short palette button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotInverter => "NOT Gate",
            Self::Nor2Gate => "NOR2 Gate",
            Self::LatchStage => "2-Phase Latch",
            Self::CrossCoupler => "Fan-Out Split",
        }
    }
}

/// Builds a physically aligned [`StericCell`] for `kind` calibrated to `material`.
#[must_use]
pub fn build_builtin_cell(kind: BuiltinCellKind, material: MaterialPreset) -> StericCell {
    let mut tmp = build_blank_grid_spec(material);
    match kind {
        BuiltinCellKind::NotInverter => {
            let (a, _) =
                add_snapped_rod(&mut tmp, Axis::X, [0.0, 2.0], [3.5, 2.0], RodRole::Input, 0);
            let (y, _) = add_snapped_rod(
                &mut tmp,
                Axis::Y,
                [2.0, 0.0],
                [2.0, 4.0],
                RodRole::Output,
                0,
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                a,
                y,
                [2.0, 2.0],
                Some(LockPolarity::BlockOnOne),
            );
            StericCell::from_circuit_spec(&tmp, "NOT Gate")
        }
        BuiltinCellKind::Nor2Gate => {
            let (a, _) =
                add_snapped_rod(&mut tmp, Axis::X, [0.0, 2.0], [3.5, 2.0], RodRole::Input, 0);
            let (b, _) =
                add_snapped_rod(&mut tmp, Axis::X, [0.0, 4.5], [3.5, 4.5], RodRole::Input, 0);
            let (y, _) = add_snapped_rod(
                &mut tmp,
                Axis::Y,
                [2.0, 0.0],
                [2.0, 6.5],
                RodRole::Output,
                0,
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                a,
                y,
                [2.0, 2.0],
                Some(LockPolarity::BlockOnOne),
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                b,
                y,
                [2.0, 4.5],
                Some(LockPolarity::BlockOnOne),
            );
            StericCell::from_circuit_spec(&tmp, "NOR2 Gate")
        }
        BuiltinCellKind::LatchStage => {
            let (d_in, _) =
                add_snapped_rod(&mut tmp, Axis::X, [0.0, 2.0], [3.5, 2.0], RodRole::Input, 0);
            let (mid, _) =
                add_snapped_rod(&mut tmp, Axis::Y, [2.0, 0.0], [2.0, 5.5], RodRole::Logic, 1);
            let (q_out, _) = add_snapped_rod(
                &mut tmp,
                Axis::X,
                [1.0, 4.5],
                [4.5, 4.5],
                RodRole::Output,
                2,
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                d_in,
                mid,
                [2.0, 2.0],
                Some(LockPolarity::BlockOnOne),
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                q_out,
                mid,
                [2.0, 4.5],
                Some(LockPolarity::BlockOnOne),
            );
            StericCell::from_circuit_spec(&tmp, "2-Phase Latch")
        }
        BuiltinCellKind::CrossCoupler => {
            let (a, _) =
                add_snapped_rod(&mut tmp, Axis::X, [0.0, 2.0], [6.0, 2.0], RodRole::Input, 0);
            let (y0, _) = add_snapped_rod(
                &mut tmp,
                Axis::Y,
                [2.0, 0.0],
                [2.0, 4.0],
                RodRole::Output,
                0,
            );
            let (y1, _) = add_snapped_rod(
                &mut tmp,
                Axis::Y,
                [4.5, 0.0],
                [4.5, 4.0],
                RodRole::Output,
                0,
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                a,
                y0,
                [2.0, 2.0],
                Some(LockPolarity::BlockOnOne),
            );
            let _ = place_or_cycle_interlock(
                &mut tmp,
                a,
                y1,
                [4.5, 2.0],
                Some(LockPolarity::BlockOnZero),
            );
            StericCell::from_circuit_spec(&tmp, "Fan-Out Split")
        }
    }
}

/// Stamps `cell` onto `spec` at `offset_xy` (or the next open `+X` slot when `offset_xy` is `None`),
/// deduplicating rod names, rescaling SI parameters to match `spec.scale`, and remapping all indices.
pub fn stamp_cell_into_spec(
    spec: &mut CircuitSpec,
    cell: &StericCell,
    offset_xy: Option<[f32; 2]>,
) -> (Vec<usize>, String) {
    let [ox, oy] = offset_xy.unwrap_or_else(|| {
        if spec.rods.is_empty() {
            [0.0, 0.0]
        } else {
            let (bmin, bmax) = circuit_bounds(spec);
            [
                snap_to_grid(bmax.x + 2.5, GRID_SNAP_STROKES),
                snap_to_grid(bmin.y.max(0.0), GRID_SNAP_STROKES),
            ]
        }
    });

    let base_idx = spec.rods.len();
    let mut new_indices = Vec::with_capacity(cell.rods.len());
    let num_phases = spec.clock.num_phases().max(1);
    let k0 = spec.scale.stiffness_npm();
    let m0 = spec.scale.mass_kg;

    for r in &cell.rods {
        let mut rc = r.clone();
        rc.name = next_unique_rod_name(spec, &r.name);
        rc.phase %= num_phases;
        rc.origin[0] += ox;
        rc.origin[1] += oy;
        match &mut rc.motion {
            MotionKind::Rotary { pivot, .. } => {
                pivot[0] += ox;
                pivot[1] += oy;
            }
            MotionKind::ParallelCrank { pivots, .. } => {
                for pv in pivots {
                    pv[0] += ox;
                    pv[1] += oy;
                }
            }
            MotionKind::Linear(_) => {}
        }
        // Rescale mass & stiffness cleanly if stamped onto a different physical regime.
        if (rc.mass_kg / m0).abs() > 1.0e3 || (rc.mass_kg / m0).abs() < 1.0e-3 {
            rc.mass_kg = m0;
            rc.axial_stiffness_npm = 25.0 * k0;
            rc.stop_stiffness_npm = 200.0 * k0;
            if rc.detent_barrier_j > 0.0 {
                rc.detent_barrier_j = 0.0;
            }
        }
        let idx = spec.rods.len();
        spec.rods.push(rc);
        new_indices.push(idx);
    }

    for k in &cell.knobs {
        let mut kc = k.clone();
        kc.rod += base_idx;
        spec.knobs.push(kc);
    }
    for d in &cell.drives {
        let mut dc = d.clone();
        dc.rod += base_idx;
        dc.phase %= num_phases;
        if (dc.stiffness_npm / k0).abs() > 1.0e4 || (dc.stiffness_npm / k0).abs() < 1.0e-4 {
            dc.stiffness_npm = if dc.kind == DriveKind::ConstantTarget {
                80.0 * k0
            } else {
                10.0 * k0
            };
        }
        spec.drives.push(dc);
    }
    for il in &cell.interlocks {
        let mut ic = il.clone();
        ic.rod_a += base_idx;
        ic.rod_b += base_idx;
        ic.world_anchor[0] += ox;
        ic.world_anchor[1] += oy;
        if (ic.stiffness_npm / k0).abs() > 1.0e4 || (ic.stiffness_npm / k0).abs() < 1.0e-4 {
            ic.stiffness_npm = 140.0 * k0;
        }
        spec.interlocks.push(ic);
    }
    if !matches!(spec.regime, Regime::MemsFlexure { .. }) {
        for g in &cell.guides {
            let mut gc = g.clone();
            gc.center[0] += ox;
            gc.center[1] += oy;
            spec.guides.push(gc);
        }
    }

    (new_indices, format!("Stamp cell '{}'", cell.name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_sim::SimWorld;

    #[test]
    fn sketch_not_gate_from_blank_grid_simulates_true_not_logic() {
        let mut spec = build_blank_grid_spec(MaterialPreset::DiamondNm);
        spec.clock = ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, 60.0);

        let (a, _) = add_snapped_rod(
            &mut spec,
            Axis::X,
            [0.0, 2.0],
            [3.5, 2.0],
            RodRole::Input,
            0,
        );
        let (y, _) = add_snapped_rod(
            &mut spec,
            Axis::Y,
            [2.0, 0.0],
            [2.0, 4.0],
            RodRole::Output,
            0,
        );

        let hit = find_nearest_crossing(&spec, [2.05, 1.95], 0.8).expect("crossing found");
        assert_eq!((hit.rod_a, hit.rod_b), (a, y));
        let msg = place_or_cycle_interlock(
            &mut spec,
            hit.rod_a,
            hit.rod_b,
            hit.world_xy,
            Some(LockPolarity::BlockOnOne),
        )
        .expect("interlock placed");
        assert!(msg.contains("NOT"));

        // Case 1: Input A = 0 -> Output Y advances to logic 1 at mid-cycle (u = 0.5).
        let mut world0 = SimWorld::new(spec.clone(), 1).unwrap();
        world0.set_constant_input(a, 0.0);
        world0.step_n(7_500);
        let q_y0 = world0.rod_snapshot(y).unwrap().q;
        assert!(q_y0 > 0.70, "expected Y=1 when A=0, got q_y={q_y0:.3}");

        // Case 2: Input A = 1 -> Output Y is blocked near 0 at mid-cycle.
        let mut world1 = SimWorld::new(spec, 1).unwrap();
        world1.set_constant_input(a, 1.0);
        world1.step_n(7_500);
        let q_y1 = world1.rod_snapshot(y).unwrap().q;
        assert!(q_y1 < 0.30, "expected Y=0 when A=1, got q_y={q_y1:.3}");
    }

    #[test]
    fn rod_edits_and_undo_redo_maintain_valid_indices() {
        let mut spec = build_blank_grid_spec(MaterialPreset::DiamondNm);
        let mut hist = UndoHistory::default();

        let (a, lbl1) = add_snapped_rod(
            &mut spec,
            Axis::X,
            [0.0, 2.0],
            [3.5, 2.0],
            RodRole::Input,
            0,
        );
        hist.push(lbl1, build_blank_grid_spec(MaterialPreset::DiamondNm));

        let before_y = spec.clone();
        let (y, lbl2) = add_snapped_rod(
            &mut spec,
            Axis::Y,
            [2.0, 0.0],
            [2.0, 4.0],
            RodRole::Output,
            0,
        );
        hist.push(lbl2, before_y);

        let _ =
            place_or_cycle_interlock(&mut spec, a, y, [2.0, 2.0], Some(LockPolarity::BlockOnOne));
        assert_eq!(spec.interlocks.len(), 1);
        assert_eq!(spec.knobs.len(), 2);

        // Rename, duplicate, then delete rod 0 and verify SimWorld still compiles cleanly!
        let _ = apply_rod_edit(&mut spec, a, RodEdit::Rename("ctrl_a".to_owned())).unwrap();
        assert_eq!(spec.rods[a].name, "ctrl_a");

        let (dup_sel, _) = apply_rod_edit(&mut spec, y, RodEdit::Duplicate).unwrap();
        assert_eq!(dup_sel, Some(2));
        assert_eq!(spec.rods.len(), 3);

        let before_del = spec.clone();
        let (_, del_lbl) = apply_rod_edit(&mut spec, 0, RodEdit::Delete).unwrap();
        hist.push(del_lbl, before_del);
        assert_eq!(spec.rods.len(), 2);
        assert_eq!(spec.interlocks.len(), 0);
        assert!(SimWorld::new(spec.clone(), 42).is_ok());

        // Undo deletion restores all 3 rods & the interlock cleanly.
        let (_, restored) = hist.undo(spec.clone()).unwrap();
        assert_eq!(restored.rods.len(), 3);
        assert_eq!(restored.interlocks.len(), 1);
        assert!(hist.can_redo());
        let (_, redone) = hist.redo(restored).unwrap();
        assert_eq!(redone.rods.len(), 2);
    }

    #[test]
    fn steric_cell_roundtrip_and_stamp_into_different_scale() {
        let cell = build_builtin_cell(BuiltinCellKind::Nor2Gate, MaterialPreset::DiamondNm);
        let json = cell.to_json_pretty().unwrap();
        let parsed = StericCell::from_json(&json).unwrap();
        assert_eq!(parsed.rods.len(), 3);
        assert_eq!(parsed.interlocks.len(), 2);

        let mut poly_spec = build_blank_grid_spec(MaterialPreset::PolymerMm);
        let (ids1, _) = stamp_cell_into_spec(&mut poly_spec, &parsed, None);
        let (ids2, _) = stamp_cell_into_spec(&mut poly_spec, &parsed, None);
        assert_eq!(ids1.len(), 3);
        assert_eq!(ids2.len(), 3);
        assert_eq!(poly_spec.rods.len(), 6);
        assert_eq!(poly_spec.interlocks.len(), 4);
        assert!(SimWorld::new(poly_spec, 9).is_ok());
    }

    #[test]
    fn ray_plane_and_rod_axis_projection_are_consistent() {
        let spec = build_blank_grid_spec(MaterialPreset::DiamondNm);
        let cam = OrbitCamera::frame_circuit(&spec);
        let (ro, rd) = viewport_ray(&cam, 1.5, 0.5, 0.5);
        let hit = intersect_z_plane(ro, rd, 0.0).expect("center ray hits z=0");
        assert!(hit.x.is_finite() && hit.y.is_finite());

        let rod = RodSpec::default_for_scale(
            "test_x",
            RodRole::Logic,
            Axis::X,
            0,
            [-2.0, 0.0, 0.0],
            4.0,
            spec.scale,
        );
        let s = project_ray_onto_rod_axis(ro, rd, &rod).expect("axis projection");
        assert!(s.is_finite());
    }
}
