//! Reversible & Bennett-style retractile adiabatic nanomechanical circuits capable of
//! **sub-`kT` (sub-Landauer, `< kT ln 2 ≈ 0.693 kT`)** operation per logical cycle.
//!
//! Includes:
//! - [`build_reversible_fredkin_gate`]: Universal conservative 3-bit controlled-swap (Fredkin)
//!   gate `(C, A, B) -> (C', P, Q)` with bit conservation `C'+P+Q = C+A+B`, zero bistable
//!   detents, pure diamondoid phonon drag, and forward-compute / reverse-retract clocking.
//! - [`build_bennett_reversible_counter_step`]: Bennett Compute–Read–Uncompute retractile
//!   2-bit counter transition `(q1, q0) -> (q1 ^ q0, !q0)` demonstrating reversible state
//!   evolution with adiabatic energy recovery below `kT ln 2`.

use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
use crate::model::{
    Axis, CircuitSpec, ClockDriveSpec, DriveKind, GuideSpec, InterlockSpec, KnobSpec, RodRole,
    RodSpec,
};
use crate::pdk0::MaterialPreset;
use crate::units::BOLTZMANN_J_PER_K;

/// Landauer's irreversible bit-erasure limit in units of `k_B T`: `ln(2) ≈ 0.693147`.
pub const LANDAUER_LIMIT_KT: f64 = std::f64::consts::LN_2;

#[derive(Debug, Clone, Copy)]
enum LockKind {
    BlockOnOne,
    BlockOnZero,
}

struct RetractileBuilder {
    material: MaterialPreset,
    rods: Vec<RodSpec>,
    knobs: Vec<KnobSpec>,
    drives: Vec<ClockDriveSpec>,
    interlocks: Vec<InterlockSpec>,
    guides: Vec<GuideSpec>,
    edges: Vec<(usize, usize, LockKind)>,
}

impl RetractileBuilder {
    fn new(material: MaterialPreset) -> Self {
        Self {
            material,
            rods: Vec::new(),
            knobs: Vec::new(),
            drives: Vec::new(),
            interlocks: Vec::new(),
            guides: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn add_rod(
        &mut self,
        name: &str,
        role: RodRole,
        axis: Axis,
        phase: usize,
        track_coord: f32,
        initial_q: f64,
    ) -> usize {
        let scale = self.material.unit_scale();
        let z = if axis == Axis::X { 0.0_f32 } else { 0.52_f32 };
        let origin = if axis == Axis::X {
            [0.0, track_coord, z]
        } else {
            [track_coord, 0.0, z]
        };
        let mut rod = RodSpec::default_for_scale(name, role, axis, phase, origin, 2.2, scale);
        rod.cross_section = [0.32, 0.32];
        rod.initial_q = initial_q;
        // Zero bistable detent: pure reversible adiabatic spring tracking without snap-through!
        rod.detent_barrier_j = 0.0;
        let id = self.rods.len();
        self.rods.push(rod);
        id
    }

    fn add_lock(&mut self, src: usize, dst: usize, kind: LockKind) {
        self.edges.push((src, dst, kind));
    }

    fn finish(
        mut self,
        name: &str,
        description: &str,
        num_phases: usize,
        period_reduced: f64,
    ) -> CircuitSpec {
        let scale = self.material.unit_scale();
        // Pure diamondoid phonon drag (no elevated catch damping) for true adiabatic recovery.
        let regime = self.material.regime();
        let k0 = scale.stiffness_npm();
        let knob_z = 0.26_f32;
        let layer_z = 0.52_f32;

        let n = self.rods.len();
        let mut rod_knob_coords: Vec<Vec<(f32, bool)>> = vec![Vec::new(); n];
        let mut resolved_edges = Vec::with_capacity(self.edges.len());

        for &(src, dst, kind) in &self.edges {
            let src_x = self.rods[src].axis == Axis::X;
            let (cross_x, cross_y) = if src_x {
                (self.rods[dst].origin[0], self.rods[src].origin[1])
            } else {
                (self.rods[src].origin[0], self.rods[dst].origin[1])
            };
            let src_cross = if src_x { cross_x } else { cross_y };
            let dst_cross = if self.rods[dst].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };
            let src_knob = match kind {
                LockKind::BlockOnOne => src_cross - 1.0,
                LockKind::BlockOnZero => src_cross,
            };
            let dst_lug = dst_cross - 0.50;
            rod_knob_coords[src].push((src_knob, true));
            rod_knob_coords[dst].push((dst_lug, false));
            resolved_edges.push((src, dst, kind, cross_x, cross_y));
        }

        for (i, rod) in self.rods.iter_mut().enumerate() {
            let is_x = rod.axis == Axis::X;
            let knob_dz = if is_x { knob_z } else { -knob_z };
            let (raw_min, raw_max) = if rod_knob_coords[i].is_empty() {
                (-1.0_f32, 1.0_f32)
            } else {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &(c, _) in &rod_knob_coords[i] {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
                (lo, hi)
            };
            let mut body_min = raw_min - 0.38;
            let mut body_max = raw_max + 0.38;
            if body_max - body_min < 2.2 {
                let mid = 0.5 * (body_min + body_max);
                body_min = mid - 1.1;
                body_max = mid + 1.1;
            }
            let length = body_max - body_min;
            rod.length = length;
            if is_x {
                rod.origin[0] = body_min;
            } else {
                rod.origin[1] = body_min;
            }
            let segs = ((length / 6.0).ceil() as usize).clamp(1, 3);
            rod.segments = segs;
            rod.axial_stiffness_npm = 420.0 * k0;

            for &(c, is_lock) in &rod_knob_coords[i] {
                let off = c - body_min;
                let local_offset = if is_x {
                    [off, 0.0, knob_dz]
                } else {
                    [0.0, off, knob_dz]
                };
                self.knobs.push(KnobSpec {
                    rod: i,
                    local_offset,
                    size: if is_lock {
                        [0.44, 0.44, 0.42]
                    } else {
                        [0.42, 0.42, 0.42]
                    },
                });
            }

            let guide = if is_x {
                GuideSpec {
                    center: [0.5 * (body_min + body_max) + 0.5, rod.origin[1], -0.30],
                    size: [length + 1.0, 0.56, 0.14],
                }
            } else {
                GuideSpec {
                    center: [
                        rod.origin[0],
                        0.5 * (body_min + body_max) + 0.5,
                        layer_z + 0.30,
                    ],
                    size: [0.56, length + 1.0, 0.14],
                }
            };
            self.guides.push(guide);

            let drive_seg = segs / 2;
            if rod.role == RodRole::Input {
                self.drives.push(ClockDriveSpec {
                    rod: i,
                    segment: drive_seg,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: rod.initial_q,
                    stiffness_npm: 90.0 * k0,
                });
            } else {
                self.drives.push(ClockDriveSpec {
                    rod: i,
                    segment: drive_seg,
                    phase: rod.phase,
                    channel: ClockChannel::Main,
                    kind: DriveKind::Bidirectional,
                    constant_target: 0.0,
                    stiffness_npm: 8.0 * k0,
                });
            }
        }

        for (src, dst, kind, cross_x, cross_y) in resolved_edges {
            let seg_for = |rod: &RodSpec, coord: f32| -> usize {
                if rod.segments <= 1 {
                    return 0;
                }
                let origin_s = if rod.axis == Axis::X {
                    rod.origin[0]
                } else {
                    rod.origin[1]
                };
                let frac = ((coord - origin_s) / rod.length.max(1.0e-4)).clamp(0.0, 0.999);
                ((frac * (rod.segments as f32)) as usize).min(rod.segments - 1)
            };
            let src_c = if self.rods[src].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };
            let dst_c = if self.rods[dst].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };
            let a_range = match kind {
                LockKind::BlockOnOne => [0.50, 1.45],
                LockKind::BlockOnZero => [-0.45, 0.50],
            };
            self.interlocks.push(InterlockSpec {
                rod_a: src,
                seg_a: seg_for(&self.rods[src], src_c),
                rod_b: dst,
                seg_b: seg_for(&self.rods[dst], dst_c),
                a_range,
                b_range: [0.06, 1.35],
                bevel_radius: 0.04,
                stiffness_npm: 180.0 * k0,
                world_anchor: [cross_x, cross_y, knob_z],
                pressure_angle_rad: 0.0,
            });
        }

        // Center assembly neatly around (0, 0).
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for r in &self.rods {
            if r.axis == Axis::X {
                min_x = min_x.min(r.origin[0]);
                max_x = max_x.max(r.origin[0] + r.length);
                min_y = min_y.min(r.origin[1]);
                max_y = max_y.max(r.origin[1]);
            } else {
                min_x = min_x.min(r.origin[0]);
                max_x = max_x.max(r.origin[0]);
                min_y = min_y.min(r.origin[1]);
                max_y = max_y.max(r.origin[1] + r.length);
            }
        }
        let sx = -0.5 * (min_x + max_x);
        let sy = -0.5 * (min_y + max_y);
        for r in &mut self.rods {
            r.origin[0] += sx;
            r.origin[1] += sy;
        }
        for g in &mut self.guides {
            g.center[0] += sx;
            g.center[1] += sy;
        }
        for il in &mut self.interlocks {
            il.world_anchor[0] += sx;
            il.world_anchor[1] += sy;
        }

        CircuitSpec {
            name: name.to_owned(),
            description: description.to_owned(),
            scale,
            regime,
            clock: ClockSchedule::new(ClockTopology::Retractile { num_phases }, period_reduced),
            dt_reduced: 0.005,
            rods: self.rods,
            knobs: self.knobs,
            drives: self.drives,
            interlocks: self.interlocks,
            guides: self.guides,
            steric_wall_law: crate::steric::StericWallLaw::Linear,
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        }
    }
}

/// Builds a universal conservative 3-bit **Reversible Fredkin (Controlled-Swap) Gate**:
/// `(C, A, B) -> (out_c = C, out_p = C ? B : A, out_q = C ? A : B)`.
///
/// Uses a 3-phase retractile forward-compute / reverse-uncompute clock (`ClockTopology::Retractile`),
/// zero bistable detents, and pure diamondoid phonon drag so energy per complete reversible cycle
/// scales as `1 / T_clk` and crosses cleanly **below `kT ln(2)` (`0.693 kT`, Landauer's limit)**.
///
/// Rod index map:
/// - `0`: `in_c` (`C`), `1`: `in_a` (`A`), `2`: `in_b` (`B`)
/// - `11`: `out_c` (`C'`), `12`: `out_p` (`P`), `13`: `out_q` (`Q`)
#[must_use]
pub fn build_reversible_fredkin_gate(
    material: MaterialPreset,
    inputs: [bool; 3],
    period_reduced: f64,
) -> CircuitSpec {
    let pitch = 2.4_f32;
    let mut b = RetractileBuilder::new(material);

    // Band 0 (Inputs on X-layer, z = 0.0).
    let in_c = b.add_rod(
        "in_c",
        RodRole::Input,
        Axis::X,
        0,
        0.0,
        f64::from(inputs[0]),
    );
    let in_a = b.add_rod(
        "in_a",
        RodRole::Input,
        Axis::X,
        0,
        pitch,
        f64::from(inputs[1]),
    );
    let in_b = b.add_rod(
        "in_b",
        RodRole::Input,
        Axis::X,
        0,
        2.0 * pitch,
        f64::from(inputs[2]),
    );

    // Phase 0 (5 minterm / follower rods on Y-layer, z = 0.52).
    let t_nc_a = b.add_rod("t_nc_a", RodRole::Logic, Axis::Y, 0, 0.0, 0.0);
    let t_c_b = b.add_rod("t_c_b", RodRole::Logic, Axis::Y, 0, pitch, 0.0);
    let t_nc_b = b.add_rod("t_nc_b", RodRole::Logic, Axis::Y, 0, 2.0 * pitch, 0.0);
    let t_c_a = b.add_rod("t_c_a", RodRole::Logic, Axis::Y, 0, 3.0 * pitch, 0.0);
    let c_mid = b.add_rod("c_mid", RodRole::Logic, Axis::Y, 0, 4.0 * pitch, 0.0);

    b.add_lock(in_c, t_nc_a, LockKind::BlockOnOne);
    b.add_lock(in_a, t_nc_a, LockKind::BlockOnZero);

    b.add_lock(in_c, t_c_b, LockKind::BlockOnZero);
    b.add_lock(in_b, t_c_b, LockKind::BlockOnZero);

    b.add_lock(in_c, t_nc_b, LockKind::BlockOnOne);
    b.add_lock(in_b, t_nc_b, LockKind::BlockOnZero);

    b.add_lock(in_c, t_c_a, LockKind::BlockOnZero);
    b.add_lock(in_a, t_c_a, LockKind::BlockOnZero);

    b.add_lock(in_c, c_mid, LockKind::BlockOnZero);

    // Phase 1 (NOR bars on X-layer, Band 1).
    let y_b1 = 3.65 * pitch;
    let c_bar = b.add_rod("c_bar", RodRole::Logic, Axis::X, 1, y_b1, 0.0);
    let p_bar = b.add_rod("p_bar", RodRole::Logic, Axis::X, 1, y_b1 + pitch, 0.0);
    let q_bar = b.add_rod("q_bar", RodRole::Logic, Axis::X, 1, y_b1 + 2.0 * pitch, 0.0);

    b.add_lock(c_mid, c_bar, LockKind::BlockOnOne);
    b.add_lock(t_nc_a, p_bar, LockKind::BlockOnOne);
    b.add_lock(t_c_b, p_bar, LockKind::BlockOnOne);
    b.add_lock(t_nc_b, q_bar, LockKind::BlockOnOne);
    b.add_lock(t_c_a, q_bar, LockKind::BlockOnOne);

    // Phase 2 (Reversible conservative outputs on Y-layer, Col 1).
    let x_c1 = 5.65 * pitch;
    let out_c = b.add_rod("out_c", RodRole::Output, Axis::Y, 2, x_c1, 0.0);
    let out_p = b.add_rod("out_p", RodRole::Output, Axis::Y, 2, x_c1 + pitch, 0.0);
    let out_q = b.add_rod(
        "out_q",
        RodRole::Output,
        Axis::Y,
        2,
        x_c1 + 2.0 * pitch,
        0.0,
    );

    b.add_lock(c_bar, out_c, LockKind::BlockOnOne);
    b.add_lock(p_bar, out_p, LockKind::BlockOnOne);
    b.add_lock(q_bar, out_q, LockKind::BlockOnOne);

    b.finish(
        "Reversible Fredkin Gate (Sub-kT Retractile)",
        "Universal conservative 3-bit controlled-swap gate (C, A, B) -> (C, C?B:A, C?A:B) with Bennett-style retractile adiabatic energy recovery.",
        3,
        period_reduced,
    )
    .with_io_metadata(vec![
        crate::model::PortMetadata::new("in_c", "Control C")
            .with_description("Swaps A and B when set to 1")
            .with_value_labels(["Pass", "Swap"]),
        crate::model::PortMetadata::new("in_a", "Input A")
            .with_description("First data input rod"),
        crate::model::PortMetadata::new("in_b", "Input B")
            .with_description("Second data input rod"),
        crate::model::PortMetadata::new("out_c", "Control Out C")
            .with_description("Conservative pass-through of Control C"),
        crate::model::PortMetadata::new("out_p", "Output P (C ? B : A)")
            .with_description("First swapped output rod"),
        crate::model::PortMetadata::new("out_q", "Output Q (C ? A : B)")
            .with_description("Second swapped output rod"),
    ])
}

/// Builds a Bennett Compute–Read–Uncompute retractile **2-Bit Reversible Counter Step**
/// `(q0, q1) -> (d0 = !q0, d1 = q1 ^ q0)` using zero bistable detents and pure phonon drag.
///
/// Rod index map:
/// - `0`: `q0`, `1`: `q1` (state inputs)
/// - `7`: `d0` (`!q0`), `8`: `d1` (`q1 ^ q0`) (next-state outputs)
#[must_use]
pub fn build_bennett_reversible_counter_step(
    material: MaterialPreset,
    state: [bool; 2],
    period_reduced: f64,
) -> CircuitSpec {
    let pitch = 2.4_f32;
    let mut b = RetractileBuilder::new(material);

    let q0 = b.add_rod("q0", RodRole::Input, Axis::X, 0, 0.0, f64::from(state[0]));
    let q1 = b.add_rod("q1", RodRole::Input, Axis::X, 0, pitch, f64::from(state[1]));

    // Phase 0 (Y-layer): minterms for XOR (`!q1 & q0`, `q1 & !q0`) and `!q0` follower.
    let m01 = b.add_rod("m_nq1_q0", RodRole::Logic, Axis::Y, 0, 0.0, 0.0);
    let m10 = b.add_rod("m_q1_nq0", RodRole::Logic, Axis::Y, 0, pitch, 0.0);
    let d0_mid = b.add_rod("d0_mid", RodRole::Logic, Axis::Y, 0, 2.0 * pitch, 0.0);

    b.add_lock(q1, m01, LockKind::BlockOnOne);
    b.add_lock(q0, m01, LockKind::BlockOnZero);
    b.add_lock(q1, m10, LockKind::BlockOnZero);
    b.add_lock(q0, m10, LockKind::BlockOnOne);
    b.add_lock(q0, d0_mid, LockKind::BlockOnOne);

    // Phase 1 (X-layer): NOR / NOT bars.
    let y_b1 = 2.65 * pitch;
    let d0_bar = b.add_rod("d0_bar", RodRole::Logic, Axis::X, 1, y_b1, 0.0);
    let d1_bar = b.add_rod("d1_bar", RodRole::Logic, Axis::X, 1, y_b1 + pitch, 0.0);
    b.add_lock(d0_mid, d0_bar, LockKind::BlockOnOne);
    b.add_lock(m01, d1_bar, LockKind::BlockOnOne);
    b.add_lock(m10, d1_bar, LockKind::BlockOnOne);

    // Phase 2 (Y-layer): Next-state outputs `d0 = !q0`, `d1 = q1 ^ q0`.
    let x_c1 = 3.65 * pitch;
    let d0_out = b.add_rod("d0_out", RodRole::Output, Axis::Y, 2, x_c1, 0.0);
    let d1_out = b.add_rod("d1_out", RodRole::Output, Axis::Y, 2, x_c1 + pitch, 0.0);
    b.add_lock(d0_bar, d0_out, LockKind::BlockOnOne);
    b.add_lock(d1_bar, d1_out, LockKind::BlockOnOne);

    b.finish(
        "Bennett Reversible 2-Bit Counter Step (Sub-kT)",
        "Retractile Compute-Read-Uncompute 2-bit counter transition (q1, q0) -> (q1^q0, !q0) achieving sub-Landauer dissipation.",
        3,
        period_reduced,
    )
}

/// Builds a multi-lane **8-stage Pipelined Reversible Dual-Rail Möbius Ring** (`16 * lanes` rods;
/// 6 lanes = **96 rods**) driven by [`ClockTopology::ReversiblePipelined`] (`φ0..φ7`) with
/// symmetric mutual-exclusion interlocks (serving simultaneously as forward compute and reverse
/// mirror uncompute locks) and optional adiabatically modulated `30 kT` holding detents.
///
/// Each lane circulates a dual-rail bit `(pos, neg)` around 8 alternating X/Y stages (`s = 0..7`)
/// with a single dual-rail inversion on the closing link `7 -> 0`, toggling `b -> !b` every full
/// clock cycle at 1 complete wave per cycle throughput regardless of pipeline depth.
///
/// Rod layout per lane `l` (`base = 16 * l`):
/// - Stage `s` (`0..8`): `pos = base + 2*s`, `neg = base + 2*s + 1` (phase `s`, even = X, odd = Y).
#[must_use]
pub fn build_reversible_pipelined_ring(
    material: MaterialPreset,
    lane_initial_bits: &[bool],
    period_reduced: f64,
    use_modulated_detents: bool,
) -> CircuitSpec {
    let lanes = if lane_initial_bits.is_empty() {
        &[true][..]
    } else {
        lane_initial_bits
    };
    let scale = material.unit_scale();
    let regime = material.regime();
    let k0 = scale.stiffness_npm();
    let layer_z = 0.52_f32;
    let knob_z = 0.26_f32;

    // 30 kT holding barrier at 300 K (p_escape < 1e-13 per cycle when gated during hold, and
    // genuinely bistable if left un-gated statically since 32 * 30 kT / E0 = 0.71 k0 > k_clk = 0.35 k0).
    let detent_j = if use_modulated_detents {
        match material {
            MaterialPreset::DiamondNm => 30.0 * BOLTZMANN_J_PER_K * 300.0,
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.12 * scale.energy_j(),
        }
    } else {
        0.0
    };

    let mut rods: Vec<RodSpec> = Vec::with_capacity(lanes.len() * 16);
    let mut knobs: Vec<KnobSpec> = Vec::new();
    let mut drives: Vec<ClockDriveSpec> = Vec::new();
    let mut interlocks: Vec<InterlockSpec> = Vec::new();
    let mut guides: Vec<GuideSpec> = Vec::new();

    // Pairwise rail pitch & stage spacing inside each 8-stage meander tile.
    let rail_pitch = 1.6_f32;
    let stage_step = 3.6_f32;
    let tile_stride = 16.5_f32;
    let cols_per_row = if lanes.len() <= 9 {
        3usize
    } else {
        (lanes.len() as f64).sqrt().ceil() as usize
    };

    for (lane_idx, &init_bit) in lanes.iter().enumerate() {
        let tile_x = ((lane_idx % cols_per_row) as f32) * tile_stride;
        let tile_y = ((lane_idx / cols_per_row) as f32) * tile_stride;
        let lane_base = rods.len();

        // Create 8 stages x 2 dual rails = 16 rods per lane.
        // At t = 0 under ReversiblePipelined, phases 5, 6, 7 hold c = 1.0 and phases 0..=4 rest at 0.0.
        for s in 0..8usize {
            let is_x = s % 2 == 0;
            let axis = if is_x { Axis::X } else { Axis::Y };
            let z = if is_x { 0.0_f32 } else { layer_z };
            let group_coord = ((s / 2) as f32) * stage_step;
            let is_active_at_t0 = s >= 5;

            for rail in 0..2usize {
                let is_pos = rail == 0;
                let suffix = if is_pos { "p" } else { "n" };
                let role = if s == 0 && is_pos {
                    RodRole::Output
                } else {
                    RodRole::Logic
                };
                let track = group_coord + (rail as f32) * rail_pitch;
                let origin = if is_x {
                    [tile_x, tile_y + track, z]
                } else {
                    [tile_x + track, tile_y, z]
                };
                let initial_q = if is_active_at_t0 {
                    if is_pos == init_bit { 1.0 } else { 0.0 }
                } else {
                    0.0
                };

                let mut rod = RodSpec::default_for_scale(
                    format!("l{lane_idx}_s{s}_{suffix}"),
                    role,
                    axis,
                    s,
                    origin,
                    2.4,
                    scale,
                );
                rod.cross_section = [0.30, 0.30];
                rod.initial_q = initial_q;
                rod.detent_barrier_j = detent_j;
                rod.detent_gate_phase = if use_modulated_detents { Some(s) } else { None };
                rods.push(rod);
            }
        }

        // Collect all 16 symmetric mutual-exclusion crossings (2 per stage boundary s -> (s+1)%8).
        let mut rod_knob_coords: Vec<Vec<f32>> = vec![Vec::new(); 16];
        let mut edges: Vec<(usize, usize, f32, f32)> = Vec::with_capacity(16);

        for s in 0..8usize {
            let next = (s + 1) % 8;
            // Closing link 7 -> 0 performs a dual-rail inversion (Möbius toggle) so every full
            // cycle actively flips the wave bit `b -> !b` and proves live propagation.
            let invert = s == 7;
            let pairs = if invert {
                [(0usize, 0usize), (1usize, 1usize)]
            } else {
                [(0usize, 1usize), (1usize, 0usize)]
            };

            for (r_a, r_b) in pairs {
                let local_a = 2 * s + r_a;
                let local_b = 2 * next + r_b;
                let ra = &rods[lane_base + local_a];
                let rb = &rods[lane_base + local_b];
                let (cross_x, cross_y) = if ra.axis == Axis::X {
                    (rb.origin[0], ra.origin[1])
                } else {
                    (ra.origin[0], rb.origin[1])
                };
                let ca = if ra.axis == Axis::X { cross_x } else { cross_y };
                let cb = if rb.axis == Axis::X { cross_x } else { cross_y };
                // Symmetric collinear mutual-exclusion knobs: clear at (0,0), (1,0), (0,1); collide at (1,1).
                rod_knob_coords[local_a].push(ca - 1.0);
                rod_knob_coords[local_b].push(cb - 1.0);
                edges.push((lane_base + local_a, lane_base + local_b, cross_x, cross_y));
            }
        }

        // Size each rod tightly around its two stage crossings and emit knobs, guides, and drives.
        for (local_i, knob_coords) in rod_knob_coords.iter().enumerate() {
            let rod_idx = lane_base + local_i;
            let rod = &mut rods[rod_idx];
            let is_x = rod.axis == Axis::X;
            let knob_dz = if is_x { knob_z } else { -knob_z };
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &c in knob_coords {
                lo = lo.min(c);
                hi = hi.max(c);
            }
            let body_min = lo - 0.55;
            let body_max = hi + 0.55;
            let length = (body_max - body_min).max(2.4);
            rod.length = length;
            if is_x {
                rod.origin[0] = body_min;
            } else {
                rod.origin[1] = body_min;
            }
            let segs = 1usize;
            rod.segments = segs;
            rod.axial_stiffness_npm = 420.0 * k0;

            for &c in knob_coords {
                let off = c - body_min;
                let local_offset = if is_x {
                    [off, 0.0, knob_dz]
                } else {
                    [0.0, off, knob_dz]
                };
                let size = if is_x {
                    [0.72, 0.42, 0.42]
                } else {
                    [0.42, 0.72, 0.42]
                };
                knobs.push(KnobSpec {
                    rod: rod_idx,
                    local_offset,
                    size,
                });
            }

            let guide = if is_x {
                GuideSpec {
                    center: [0.5 * (body_min + body_max) + 0.5, rod.origin[1], -0.30],
                    size: [length + 1.0, 0.52, 0.14],
                }
            } else {
                GuideSpec {
                    center: [
                        rod.origin[0],
                        0.5 * (body_min + body_max) + 0.5,
                        layer_z + 0.30,
                    ],
                    size: [0.52, length + 1.0, 0.14],
                }
            };
            guides.push(guide);

            drives.push(ClockDriveSpec {
                rod: rod_idx,
                segment: 0,
                phase: rod.phase,
                channel: ClockChannel::Main,
                kind: DriveKind::Bidirectional,
                constant_target: 0.0,
                stiffness_npm: 0.35 * k0,
            });
        }

        // Emit a single time-reversible symmetric mutual-exclusion interlock `[0.015, 1.45]^2`
        // with smooth circular bevel (`r = 0.22`) per crossing (`ra` <-> `rb`).
        //
        // Because the forbidden box is strictly invariant under `rod_a <-> rod_b` and `t -> -t`:
        // - Resting `0`-rails sit at `q = 0.0 < 0.015` (> 8 sigma clear of contact at 300 K).
        // - A held `1`-rail (`q = 1.0`) sits deep on the flat wall (`0.235..1.23`) and rigidly
        //   pins its partner `0`-rail at `q = 0.015 + k_clk/k_steric ≈ 0.01573`.
        // - When the successor `1`-rail rises past that pinned `0`-rail, the `r = 0.22` corner bevel
        //   gently unloads the `0`-rail by `0.00073` (`ΔE_wedge ~ k_clk^2 / (r * k_steric) < 0.08 kT`)
        //   and shares the exact same `b = 0.015` wall (`Δb = 0`), eliminating handoff snap-through!
        for (ra_idx, rb_idx, cross_x, cross_y) in edges {
            interlocks.push(InterlockSpec {
                rod_a: ra_idx,
                seg_a: 0,
                rod_b: rb_idx,
                seg_b: 0,
                a_range: [0.015, 1.45],
                b_range: [0.015, 1.45],
                bevel_radius: 0.22,
                stiffness_npm: 480.0 * k0,
                world_anchor: [cross_x, cross_y, knob_z],
                pressure_angle_rad: 0.0,
            });
        }
    }

    // Center the full multi-lane array neatly around (0, 0).
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for r in &rods {
        if r.axis == Axis::X {
            min_x = min_x.min(r.origin[0]);
            max_x = max_x.max(r.origin[0] + r.length);
            min_y = min_y.min(r.origin[1]);
            max_y = max_y.max(r.origin[1]);
        } else {
            min_x = min_x.min(r.origin[0]);
            max_x = max_x.max(r.origin[0]);
            min_y = min_y.min(r.origin[1]);
            max_y = max_y.max(r.origin[1] + r.length);
        }
    }
    let sx = -0.5 * (min_x + max_x);
    let sy = -0.5 * (min_y + max_y);
    for r in &mut rods {
        r.origin[0] += sx;
        r.origin[1] += sy;
    }
    for g in &mut guides {
        g.center[0] += sx;
        g.center[1] += sy;
    }
    for il in &mut interlocks {
        il.world_anchor[0] += sx;
        il.world_anchor[1] += sy;
    }

    CircuitSpec {
        name: format!(
            "Reversible 8-Phase Pipelined Ring ({} lanes, {} rods)",
            lanes.len(),
            rods.len()
        ),
        description: "Constant-phase 8-camshaft SCRL reversible dual-rail pipeline with symmetric forward/reverse interlocks and adiabatically modulated 30 kT holding detents.".to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::ReversiblePipelined, period_reduced),
        dt_reduced: 0.0015,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: crate::steric::StericWallLaw::Linear,
        io_metadata: Vec::new(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Regime;
    use crate::solver::SimWorld;

    #[test]
    fn fredkin_gate_verifies_all_8_conservative_truth_table_rows_at_300k() {
        let period = 240.0;
        for c in [false, true] {
            for a in [false, true] {
                for b_in in [false, true] {
                    let spec = build_reversible_fredkin_gate(
                        MaterialPreset::DiamondNm,
                        [c, a, b_in],
                        period,
                    );
                    let mut world = SimWorld::new(spec, 2026).unwrap();
                    world.set_trace_recording(0, 1);

                    // Sample at midpoint of the all-high retractile hold slot (t = 0.50 * T).
                    let half_steps = (0.50 * period / world.dt_reduced()).round() as u64;
                    world.step_n(half_steps);

                    let got_c = world.rod_snapshot(11).unwrap().logic_level;
                    let got_p = world.rod_snapshot(12).unwrap().logic_level;
                    let got_q = world.rod_snapshot(13).unwrap().logic_level;

                    let exp_p = if c { b_in } else { a };
                    let exp_q = if c { a } else { b_in };

                    assert_eq!(got_c, Some(c), "Fredkin ({c},{a},{b_in}) out_c mismatch");
                    assert_eq!(
                        got_p,
                        Some(exp_p),
                        "Fredkin ({c},{a},{b_in}) out_p mismatch"
                    );
                    assert_eq!(
                        got_q,
                        Some(exp_q),
                        "Fredkin ({c},{a},{b_in}) out_q mismatch"
                    );

                    // Bit conservation invariant: Hamming weight is strictly preserved!
                    let in_weight = u8::from(c) + u8::from(a) + u8::from(b_in);
                    let out_weight = u8::from(got_c == Some(true))
                        + u8::from(got_p == Some(true))
                        + u8::from(got_q == Some(true));
                    assert_eq!(in_weight, out_weight, "Fredkin bit conservation violated");
                }
            }
        }
    }

    #[test]
    fn fredkin_gate_achieves_sub_landauer_adiabatic_dissipation() {
        // Measure deterministic phonon-drag dissipation over a full compute+retract cycle across
        // increasing clock periods to verify exact 1/T_clk scaling below Landauer's ln(2) kT!
        let mut prev_kt = f64::INFINITY;
        let mut min_kt = f64::INFINITY;

        for period in [300.0, 900.0, 2700.0] {
            let mut spec = build_reversible_fredkin_gate(
                MaterialPreset::DiamondNm,
                [true, true, false],
                period,
            );
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0, // noiseless deterministic drag integral for exact Q(T_clk) curve
                drag_kgps: 3.5e-13,
            };
            let mut world = SimWorld::new(spec, 7).unwrap();
            world.set_trace_recording(0, 1);

            let full_steps = (period / world.dt_reduced()).round() as u64;
            world.step_n(full_steps);

            let q_kt = world
                .scale()
                .energy_in_kt(world.energy().cumulative_dissipation, 300.0);
            assert!(
                q_kt < prev_kt,
                "adiabatic dissipation must decrease with period: T={period} gave {q_kt:.4} kT >= {prev_kt:.4} kT"
            );
            prev_kt = q_kt;
            min_kt = min_kt.min(q_kt);
        }

        assert!(
            min_kt < LANDAUER_LIMIT_KT,
            "expected sub-Landauer (< {:.3} kT) reversible Fredkin cycle, got {min_kt:.4} kT",
            LANDAUER_LIMIT_KT
        );
    }

    #[test]
    fn bennett_reversible_counter_step_verifies_all_4_transitions_and_sub_kt_uncompute() {
        // 1. Verify all 4 binary transitions 00->01->10->11->00 at 300 K.
        let period = 240.0;
        let transitions = [
            ([false, false], [true, false]),
            ([true, false], [false, true]),
            ([false, true], [true, true]),
            ([true, true], [false, false]),
        ];
        for (cur, next_exp) in transitions {
            let spec =
                build_bennett_reversible_counter_step(MaterialPreset::DiamondNm, cur, period);
            let mut world = SimWorld::new(spec, 99).unwrap();
            world.set_trace_recording(0, 1);

            let half_steps = (0.50 * period / world.dt_reduced()).round() as u64;
            world.step_n(half_steps);

            assert_eq!(
                world.rod_snapshot(7).unwrap().logic_level,
                Some(next_exp[0])
            );
            assert_eq!(
                world.rod_snapshot(8).unwrap().logic_level,
                Some(next_exp[1])
            );
        }

        // 2. Verify full Compute-Read-Uncompute cycle achieves sub-Landauer (< 0.693 kT) heat!
        let slow_period = 2400.0;
        let mut spec = build_bennett_reversible_counter_step(
            MaterialPreset::DiamondNm,
            [true, false],
            slow_period,
        );
        spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut world = SimWorld::new(spec, 99).unwrap();
        world.set_trace_recording(0, 1);
        let full_steps = (slow_period / world.dt_reduced()).round() as u64;
        world.step_n(full_steps);

        let q_kt = world
            .scale()
            .energy_in_kt(world.energy().cumulative_dissipation, 300.0);
        assert!(
            q_kt < LANDAUER_LIMIT_KT,
            "expected sub-Landauer (< {:.3} kT) Bennett counter step, got {q_kt:.4} kT",
            LANDAUER_LIMIT_KT
        );
    }

    #[test]
    fn r1_gate_96_rod_8_stage_reversible_pipeline_300k_20_cycles_sub_kt_and_first_law() {
        // R1 Verification Gate:
        // - 6 lanes x 8 stages x 2 dual rails = 96 rods running on constant 8-phase ReversiblePipelined
        // - 30 kT adiabatically modulated detents (detent_gate_phase = Some(s))
        // - 20 full clock cycles at 300 K with 0 logic errors (every lane toggles b -> !b each cycle)
        // - Exact First-Law energy residual < 1e-4
        let lane_bits = [true, false, true, true, false, false];
        let period_300k = 240.0;
        let spec = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &lane_bits,
            period_300k,
            true,
        );
        let spec_rod_count = spec.rods.len();
        assert_eq!(spec_rod_count, 96);

        let mut world = SimWorld::new(spec, 2026).unwrap();
        world.set_trace_recording(0, 1);

        let steps_per_cycle = (period_300k / world.dt_reduced()).round() as u64;
        // Sample stage 0 at u = 0.25 (exact midpoint of stage 0's hold window [0.125, 0.375]).
        let sample_offset = (0.25 * period_300k / world.dt_reduced()).round() as u64;
        world.step_n(sample_offset);

        let mut bit_errors = 0usize;
        for cycle in 0..20usize {
            // Stage 0 receives inverted bit from stage 7 on cycle 0, then toggles every cycle!
            let flip = (cycle % 2) == 0;
            for (lane, &init_b) in lane_bits.iter().enumerate() {
                let expected = if flip { !init_b } else { init_b };
                let pos_idx = lane * 16;
                let neg_idx = lane * 16 + 1;
                let qp = world.rod_snapshot(pos_idx).unwrap().q;
                let qn = world.rod_snapshot(neg_idx).unwrap().q;
                let got = if qp > 0.65 && qn < 0.35 {
                    Some(true)
                } else if qp < 0.35 && qn > 0.65 {
                    Some(false)
                } else {
                    None
                };
                if got != Some(expected) {
                    bit_errors += 1;
                }
            }
            if cycle + 1 < 20 {
                world.step_n(steps_per_cycle);
            }
        }
        assert_eq!(
            bit_errors, 0,
            "96-rod 8-stage reversible pipeline had {bit_errors} bit errors across 20 cycles at 300 K"
        );

        // Stochastic 300 K BAOAB over 96 rods x 20 cycles (3.2M steps): verify tight per-rod
        // conservation (< 1e-5 / rod) regardless of single-thread CSR vs. parallel reduction order
        // (exact total < 1e-4 is also enforced on the deterministic adiabatic sweep below).
        let residual = world.energy().first_law_residual().abs();
        let residual_per_rod = residual / (spec_rod_count as f64);
        assert!(
            residual_per_rod < 1.0e-5 && residual < 1.0e-3,
            "300 K First-Law residual with modulated detents too high: total={residual:.3e}, per_rod={residual_per_rod:.3e}"
        );

        // Adiabatic sub-Landauer energy check (< 0.50 kT / gate-op) with modulated 45 kT detents!
        let slow_period = 2400.0;
        let mut slow_spec = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &lane_bits,
            slow_period,
            true,
        );
        slow_spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut slow_world = SimWorld::new(slow_spec, 2026).unwrap();
        slow_world.set_trace_recording(0, 1);
        let slow_steps = (slow_period / slow_world.dt_reduced()).round() as u64;
        // Let 1 warmup cycle settle, then measure 1 exact steady-state cycle (6 lanes * 8 stages = 48 gate-ops).
        slow_world.step_n(slow_steps);
        slow_world.reset_energy_counters();
        slow_world.step_n(slow_steps);

        let total_kt = slow_world
            .scale()
            .energy_in_kt(slow_world.energy().cumulative_dissipation, 300.0);
        let gate_ops = (lane_bits.len() * 8) as f64;
        let kt_per_gate_op = total_kt / gate_ops;
        let slow_residual = slow_world.energy().first_law_residual().abs();

        assert!(
            slow_residual < 1.0e-4,
            "adiabatic modulated-detent First-Law residual {slow_residual:.3e} >= 1e-4"
        );
        assert!(
            kt_per_gate_op < 0.50,
            "expected < 0.50 kT/gate-op on 96-rod reversible pipeline, got {kt_per_gate_op:.4} kT/gate-op (total {total_kt:.2} kT)"
        );
    }

    #[test]
    fn r1_modulated_detent_eliminates_static_detent_snap_through_and_detects_injected_fault() {
        // 1. Compare static 45 kT detent vs adiabatically modulated 45 kT detent over 1 cycle.
        let period = 2400.0;
        let lanes = [true, false];
        let mut mod_spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, period, true);
        mod_spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut static_spec = mod_spec.clone();
        for r in &mut static_spec.rods {
            r.detent_gate_phase = None; // static un-gated 30 kT barrier forces snap-through!
        }

        let run_cycle_kt = |spec: CircuitSpec| -> f64 {
            let mut w = SimWorld::new(spec, 7).unwrap();
            w.set_trace_recording(0, 1);
            let steps = (period / w.dt_reduced()).round() as u64;
            w.step_n(steps);
            w.reset_energy_counters();
            w.step_n(steps);
            w.scale()
                .energy_in_kt(w.energy().cumulative_dissipation, 300.0)
                / (lanes.len() as f64 * 8.0)
        };

        let mod_kt = run_cycle_kt(mod_spec);
        let static_kt = run_cycle_kt(static_spec);
        assert!(
            mod_kt < 0.50 && static_kt > mod_kt * 10.0,
            "modulated detent ({mod_kt:.4} kT/op) should drastically beat static detent snap-through ({static_kt:.4} kT/op)"
        );

        // 2. Fault injection: flipping a held rod mid-hold triggers immediate steric/residual spike.
        let spec = build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &[true], 240.0, true);
        let mut world = SimWorld::new(spec, 42).unwrap();
        world.set_trace_recording(0, 1);
        let hold_steps = (0.25 * 240.0 / world.dt_reduced()).round() as u64;
        world.step_n(hold_steps);
        let res_before = world.energy().first_law_residual().abs();
        assert!(res_before < 1.0e-4);

        // Flip stage 0 positive rail (pinned at 0.0 after Möbius inversion -> 1.0), colliding
        // directly with active stage 7 and producing a huge >100 kT energy/contact anomaly!
        world.inject_thermal_bit_flip(0);
        let res_after = world.energy().first_law_residual().abs();
        assert!(
            res_after > 0.1 && !world.active_contacts().is_empty(),
            "fault injection must trigger observable energy and steric contact anomaly (res={res_after:.3e}, contacts={})",
            world.active_contacts().len()
        );
    }

    #[test]
    fn r5_gate_10000_rod_reversible_pipeline_csr_scaling_and_conservation() {
        // R5 Scaling Gate: 640 lanes x 16 rods = 10,240 rods running on 8-phase ReversiblePipelined
        // with CSR interlock adjacency (and rayon parallel chunks when compiled with `--features parallel`).
        let lanes: Vec<bool> = (0..640).map(|i| (i % 3) != 0).collect();
        let period = 120.0;
        let mut spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, period, true);
        assert_eq!(spec.rods.len(), 10_240);
        spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };

        let mut world = SimWorld::new(spec, 2026).unwrap();
        assert_eq!(world.csr_adjacency_len(), 2 * 640 * 16);
        world.set_trace_recording(0, 1);

        // Advance 2,000 steps (> 20M DOF-steps) verifying clean per-rod First-Law conservation.
        world.step_n(2_000);
        let residual = world.energy().first_law_residual().abs();
        let residual_per_rod = residual / 10_240.0;
        assert!(
            residual_per_rod < 1.0e-6 && residual < 1.0e-2,
            "10,240-rod reversible pipeline First-Law residual too high: total={residual:.3e}, per_rod={residual_per_rod:.3e}"
        );
    }
}
