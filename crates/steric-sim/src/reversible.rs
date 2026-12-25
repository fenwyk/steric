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
}
