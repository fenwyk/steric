//! 2-Tier 3D Mirror Place & Route (`F` on Tier 0 `z = 0.0 / 0.52`, mirror `F^-1` stacked directly
//! above on Tier 1 `z = 1.60 / 2.12`, coupled via short vertical Z-coupler pins at `z = 1.06`).
//!
//! Supports both `PDK-0` linear sliding rods and `PDK-1` Merkle rotary parallel-crank linkages,
//! with left-edge interval track packing, barycenter track ordering, automatic axial segmentation
//! (zero slenderness warnings), and optional adiabatically modulated 30 kT holding detents.

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveSpec, ClockSchedule,
    ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset, MotionKind,
    Regime, RodRole, RodSpec, SimWorld,
};

use crate::pdk::Pdk0Rules;
use crate::reversible_synth::{MirrorTier, RevNodeKind, RevStericGraph, WireRole};
use crate::sequential::SequentialPdk;

/// Z-offset separating Tier 1 (`F^-1`) directly above Tier 0 (`F`) in stroke units.
pub const TIER1_Z_OFFSET: f32 = 1.60;

/// Clocking mode for a 2-tier 3D mirror reversible layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirrorClockMode {
    /// Bennett retractile forward-compute / reverse-uncompute clock (returns every rod to `0`).
    Retractile,
    /// Constant 8-phase SCRL pipelined reversible clock (`ClockTopology::ReversiblePipelined`).
    ReversiblePipelined,
}

/// Configuration options for [`place_and_route_mirror`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MirrorPnrOptions {
    /// Mechanical PDK (`PDK-0` linear sliding rods or `PDK-1` Merkle rotary 4-bar linkages).
    pub pdk: SequentialPdk,
    /// Full clock period in reduced time units (`T0`).
    pub period_reduced: f64,
    /// Clock topology selection.
    pub clock_mode: MirrorClockMode,
    /// Enable 30 kT adiabatically modulated holding detents (`detent_gate_phase = Some(phase)`).
    pub use_modulated_detents: bool,
}

impl MirrorPnrOptions {
    /// Default sub-`kT` retractile `PDK-0` mirror options for the given reduced clock period.
    #[must_use]
    pub const fn retractile_pdk0(period_reduced: f64) -> Self {
        Self {
            pdk: SequentialPdk::Pdk0Linear,
            period_reduced,
            clock_mode: MirrorClockMode::Retractile,
            use_modulated_detents: true,
        }
    }

    /// Default sub-`kT` retractile `PDK-1` Merkle rotary mirror options.
    #[must_use]
    pub const fn retractile_pdk1(period_reduced: f64) -> Self {
        Self {
            pdk: SequentialPdk::Pdk1Rotary,
            period_reduced,
            clock_mode: MirrorClockMode::Retractile,
            use_modulated_detents: true,
        }
    }
}

/// Static reversible audit metadata attached to a [`MirrorLayout`] for [`crate::drc::run_reversible_drc`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevCircuitAudit {
    /// Whether the source `RevNetlist` passed algebraic ancilla-uncompute verification.
    pub ancillas_verified_clean: bool,
    /// Ancilla `(wire_name, pos_rod, neg_rod)` final output rail tuples.
    pub ancilla_rails: Vec<(String, usize, usize)>,
    /// Dual-rail `(pos_rod, neg_rod)` pairs for load-symmetry auditing across clock phases.
    pub dual_rail_pairs: Vec<(usize, usize)>,
    /// Number of rods placed on Tier 0 (`z = 0.0 / 0.52`).
    pub tier0_rod_count: usize,
    /// Number of rods placed on the vertical Z-coupler bridge (`z = 0.52 -> 1.60`).
    pub z_coupler_count: usize,
    /// Number of rods placed on Tier 1 (`z = 1.60 / 2.12`).
    pub tier1_rod_count: usize,
}

/// Complete 2-Tier 3D Mirror reversible physical layout ready for DRC and `SimWorld` simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorLayout {
    /// Ready-to-simulate 3D [`CircuitSpec`].
    pub spec: CircuitSpec,
    /// Primary input `(wire_name, pos_rod, neg_rod)` rail tuples.
    pub input_rails: Vec<(String, usize, usize)>,
    /// Primary output `(wire_name, pos_rod, neg_rod)` rail tuples.
    pub output_rails: Vec<(String, usize, usize)>,
    /// Ancilla `(wire_name, pos_rod, neg_rod)` final rail tuples (must uncompute to `pos < 0.05`).
    pub ancilla_rails: Vec<(String, usize, usize)>,
    /// Number of source bijective gates (`RevGate` count) for per-gate-op energy normalization.
    pub gate_count: usize,
    /// Normalized cycle fraction where all outputs & uncomputed ancillas sit settled for readout.
    pub sample_cycle_fraction: f64,
    /// Static reversible DRC audit metadata.
    pub audit: RevCircuitAudit,
}

impl MirrorLayout {
    /// Sets a named primary input dual-rail pair in [`Self::spec`] before constructing `SimWorld`.
    pub fn set_input_in_spec(&mut self, name: &str, value: bool) -> bool {
        let q_pos = if value { 1.0 } else { 0.0 };
        let q_neg = 1.0 - q_pos;
        let mut found = false;
        for &(ref n, pos, neg) in &self.input_rails {
            if n != name {
                continue;
            }
            found = true;
            if let Some(r) = self.spec.rods.get_mut(pos) {
                r.initial_q = q_pos;
            }
            if let Some(r) = self.spec.rods.get_mut(neg) {
                r.initial_q = q_neg;
            }
            for d in &mut self.spec.drives {
                if d.rod == pos {
                    d.constant_target = q_pos;
                } else if d.rod == neg {
                    d.constant_target = q_neg;
                }
            }
        }
        found
    }

    /// Reads the decoded dual-rail Boolean value of a named output port from a running [`SimWorld`].
    #[must_use]
    pub fn read_output(&self, world: &SimWorld, name: &str) -> Option<bool> {
        let (_, pos, neg) = self.output_rails.iter().find(|(n, _, _)| n == name)?;
        let qp = world.rod_snapshot(*pos)?.q;
        let qn = world.rod_snapshot(*neg)?.q;
        if qp > 0.65 && qn < 0.35 {
            Some(true)
        } else if qp < 0.35 && qn > 0.65 {
            Some(false)
        } else {
            None
        }
    }

    /// Returns the maximum positive-rail displacement `q` across all ancilla output rods.
    #[must_use]
    pub fn max_ancilla_pos_q(&self, world: &SimWorld) -> f64 {
        self.ancilla_rails
            .iter()
            .filter_map(|&(_, pos, _)| world.rod_snapshot(pos).map(|s| s.q.abs()))
            .fold(0.0_f64, f64::max)
    }

    /// Returns the maximum displacement `|q|` across all non-input rods (verifying end-of-cycle reset).
    #[must_use]
    pub fn max_non_input_q(&self, world: &SimWorld) -> f64 {
        self.spec
            .rods
            .iter()
            .enumerate()
            .filter(|(_, r)| !matches!(r.role, RodRole::Input | RodRole::ClockBar))
            .filter_map(|(i, _)| world.rod_snapshot(i).map(|s| s.q.abs()))
            .fold(0.0_f64, f64::max)
    }
}

/// Places and routes a lowered [`RevStericGraph`] onto a 2-Tier 3D Mirror fabric (`z = 0.0 / 0.52`
/// Forward Tier 0, vertical Z-coupler pins at `z = 1.06`, `z = 1.60 / 2.12` Mirror Tier 1).
#[must_use]
pub fn place_and_route_mirror(
    graph: &RevStericGraph,
    rules: Pdk0Rules,
    options: MirrorPnrOptions,
) -> MirrorLayout {
    let scale = rules.scale();
    let k0 = scale.stiffness_npm();
    let pdk = options.pdk;

    // Pure diamondoid phonon drag or SOI MEMS vacuum squeeze-film damping for adiabatic recovery.
    let regime = match (pdk, rules.material) {
        (_, MaterialPreset::DiamondNm | MaterialPreset::SiliconMemsUm) => rules.material.regime(),
        (SequentialPdk::Pdk0Linear, MaterialPreset::PolymerMm) => rules.material.regime(),
        (SequentialPdk::Pdk1Rotary, MaterialPreset::PolymerMm) => Regime::Macro {
            static_mu: 0.12,
            kinetic_mu: 0.08,
            sleeve_preload_n: 0.002,
            viscous_drag_kgps: 0.02,
            v_reg_mps: 0.01,
        },
    };

    let detent_j = if options.use_modulated_detents {
        match rules.material {
            MaterialPreset::DiamondNm => 30.0 * BOLTZMANN_J_PER_K * 300.0,
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.10 * scale.energy_j(),
        }
    } else {
        0.0
    };

    let pitch = match pdk {
        SequentialPdk::Pdk0Linear => rules.track_pitch,
        SequentialPdk::Pdk1Rotary => rules.track_pitch.max(2.50),
    };
    let layer_z = rules.layer_z;
    let knob_z = 0.5 * layer_z;
    let crank_radius = 1.55_f32;
    let angle_sweep_rad = 2.0 * (0.5_f32 / crank_radius).asin();
    let half_sweep = 0.5 * angle_sweep_rad;
    let perp_offset = crank_radius * half_sweep.cos();

    let n = graph.nodes.len();
    let is_x_rod: Vec<bool> = graph
        .nodes
        .iter()
        .map(|nd| nd.kind != RevNodeKind::MintermY)
        .collect();

    // Build reverse adjacency (consumers of each node) so we know every X-rod's exact X-span.
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for nd in &graph.nodes {
        for &src in &nd.blockers {
            consumers[src].push(nd.id);
        }
    }

    // 1. Assign X-coordinates to all Y-rods:
    //    - Tier 0 MintermY: Left -> Right (`0, pitch, 2*pitch, ...`)
    //    - ZBridge MintermY: Right-hand vertical turnaround corridor (`t0_right + 1.5*pitch + ...`)
    //    - Tier 1 MintermY: Folded Right -> Left directly above Tier 0 (`t0_right - idx*pitch`)!
    let mut t0_y: Vec<usize> = Vec::new();
    let mut bridge_y: Vec<usize> = Vec::new();
    let mut t1_y: Vec<usize> = Vec::new();
    for nd in &graph.nodes {
        if nd.kind != RevNodeKind::MintermY {
            continue;
        }
        match nd.tier {
            MirrorTier::ForwardTier0 => t0_y.push(nd.id),
            MirrorTier::ZBridge => bridge_y.push(nd.id),
            MirrorTier::MirrorTier1 => t1_y.push(nd.id),
        }
    }
    t0_y.sort_by_key(|&id| (graph.nodes[id].gate_col, id));
    bridge_y.sort_unstable();
    t1_y.sort_by_key(|&id| (graph.nodes[id].gate_col, id));

    let mut y_rod_x = vec![0.0_f32; n];
    for (idx, &id) in t0_y.iter().enumerate() {
        y_rod_x[id] = (idx as f32) * pitch;
    }
    let t0_right = if t0_y.is_empty() {
        0.0_f32
    } else {
        ((t0_y.len() - 1) as f32) * pitch
    };
    let bridge_start_x = t0_right + 1.6 * pitch;
    for (idx, &id) in bridge_y.iter().enumerate() {
        y_rod_x[id] = bridge_start_x + (idx as f32) * pitch;
    }
    // Fold Tier 1 Right -> Left directly over Tier 0 for a compact 2-tier 3D mirror stack!
    for (idx, &id) in t1_y.iter().enumerate() {
        y_rod_x[id] = t0_right - (idx as f32) * pitch;
    }

    // 2. Compute exact X-intervals `[body_min_x, body_max_x]` for every X-rod from its incident
    //    Y-rods, then pack X-rods onto Y-tracks per tier using Left-Edge Interval Packing!
    let min_rod_len = match pdk {
        SequentialPdk::Pdk0Linear => 2.2_f32,
        SequentialPdk::Pdk1Rotary => 2.6_f32,
    };
    let mut x_body_min = vec![0.0_f32; n];
    let mut x_body_max = vec![0.0_f32; n];
    let mut t0_x_rods: Vec<usize> = Vec::new();
    let mut t1_x_rods: Vec<usize> = Vec::new();

    for nd in &graph.nodes {
        if !is_x_rod[nd.id] {
            continue;
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &src in &nd.blockers {
            let cx = y_rod_x[src] - 0.50;
            lo = lo.min(cx);
            hi = hi.max(cx);
        }
        for &dst in &consumers[nd.id] {
            let cx = y_rod_x[dst] - 1.00;
            lo = lo.min(cx);
            hi = hi.max(cx);
        }
        if !lo.is_finite() {
            let fallback = match nd.tier {
                MirrorTier::MirrorTier1 => t0_right,
                MirrorTier::ForwardTier0 | MirrorTier::ZBridge => 0.0,
            };
            lo = fallback - 0.5;
            hi = fallback + 0.5;
        }
        let mut bmin = lo - 0.38;
        let mut bmax = hi + 0.38;
        if bmax - bmin < min_rod_len {
            let mid = 0.5 * (bmin + bmax);
            bmin = mid - 0.5 * min_rod_len;
            bmax = mid + 0.5 * min_rod_len;
        }
        x_body_min[nd.id] = bmin;
        x_body_max[nd.id] = bmax;
        if nd.tier == MirrorTier::MirrorTier1 {
            t1_x_rods.push(nd.id);
        } else {
            t0_x_rods.push(nd.id);
        }
    }

    // Left-edge packing gap guarantees swept bodies + knobs + PDK-1 cranks have > 1.0 clearance.
    let x_pack_gap = match pdk {
        SequentialPdk::Pdk0Linear => 2.2_f32,
        SequentialPdk::Pdk1Rotary => 2.8_f32,
    };

    let pack_x_tier = |ids: &mut Vec<usize>, y_out: &mut [f32]| {
        ids.sort_by(|&a, &b| {
            x_body_min[a]
                .total_cmp(&x_body_min[b])
                .then_with(|| graph.nodes[a].wire_idx.cmp(&graph.nodes[b].wire_idx))
                .then_with(|| a.cmp(&b))
        });
        let mut tracks: Vec<(f32, Vec<usize>)> = Vec::new();
        for &id in ids.iter() {
            let bmin = x_body_min[id];
            let bmax = x_body_max[id];
            let mut placed = false;
            for (end_x, members) in &mut tracks {
                if *end_x + x_pack_gap <= bmin {
                    *end_x = bmax;
                    members.push(id);
                    placed = true;
                    break;
                }
            }
            if !placed {
                tracks.push((bmax, vec![id]));
            }
        }
        // Order tracks by average wire index (barycenter proxy) to keep Y-minterm spans compact.
        tracks.sort_by(|a, b| {
            let avg = |m: &[usize]| -> f32 {
                let sum: usize = m
                    .iter()
                    .map(|&id| graph.nodes[id].wire_idx.unwrap_or(0))
                    .sum();
                (sum as f32) / (m.len().max(1) as f32)
            };
            avg(&a.1).total_cmp(&avg(&b.1))
        });
        for (t_idx, (_, members)) in tracks.into_iter().enumerate() {
            let y = (t_idx as f32) * pitch;
            for id in members {
                y_out[id] = y;
            }
        }
    };

    let mut x_rod_y = vec![0.0_f32; n];
    pack_x_tier(&mut t0_x_rods, &mut x_rod_y);
    pack_x_tier(&mut t1_x_rods, &mut x_rod_y);

    // 3. Collect all orthogonal interlock crossings and knob positions.
    //    Track whether each crossing is a same-tier lock or a vertical Z-coupler pin lock!
    #[derive(Clone, Copy)]
    enum CrossingZ {
        Tier0,
        ZCoupler,
        Tier1,
    }
    let mut rod_knobs: Vec<Vec<(f32, f32, [f32; 3])>> = vec![Vec::new(); n];
    let mut edges: Vec<(usize, usize, f32, f32, f32)> = Vec::new();

    for dst in &graph.nodes {
        for &src_id in &dst.blockers {
            let src = &graph.nodes[src_id];
            let src_x = is_x_rod[src_id];
            let (cross_x, cross_y) = if src_x {
                (y_rod_x[dst.id], x_rod_y[src_id])
            } else {
                (y_rod_x[src_id], x_rod_y[dst.id])
            };
            let src_c = if src_x { cross_x } else { cross_y };
            let dst_c = if is_x_rod[dst.id] { cross_x } else { cross_y };

            let cz = if src.tier == MirrorTier::ZBridge && dst.tier == MirrorTier::MirrorTier1 {
                CrossingZ::ZCoupler
            } else if dst.tier == MirrorTier::MirrorTier1 || src.tier == MirrorTier::MirrorTier1 {
                CrossingZ::Tier1
            } else {
                CrossingZ::Tier0
            };

            let (src_dz, dst_dz, knob_size, anchor_z) = match cz {
                CrossingZ::Tier0 => {
                    let sdz = if src_x { knob_z } else { -knob_z };
                    (sdz, -sdz, [0.42, 0.42, 0.40], knob_z)
                }
                CrossingZ::Tier1 => {
                    let sdz = if src_x { knob_z } else { -knob_z };
                    (sdz, -sdz, [0.42, 0.42, 0.40], TIER1_Z_OFFSET + knob_z)
                }
                CrossingZ::ZCoupler => {
                    // Upward pin from ZBridge Y-rod (z=0.52 -> 1.06) meets downward pin from
                    // Tier 1 X-rod (z=1.60 -> 1.06) cleanly at the mid-tier plane z=1.06!
                    (0.34_f32, -0.34_f32, [0.34, 0.34, 0.40], 1.06_f32)
                }
            };

            rod_knobs[src_id].push((src_c - 1.0, src_dz, knob_size));
            rod_knobs[dst.id].push((dst_c - 0.50, dst_dz, knob_size));
            edges.push((src_id, dst.id, cross_x, cross_y, anchor_z));
        }
    }

    // 4. Emit RodSpec, KnobSpec, GuideSpec, and ClockDriveSpec across both 3D tiers.
    let mut output_rod_names: std::collections::HashMap<usize, String> =
        std::collections::HashMap::new();
    for (wname, p_id, n_id) in &graph.output_rails {
        output_rod_names.insert(*p_id, format!("{wname}_p"));
        output_rod_names.insert(*n_id, format!("{wname}_n"));
    }

    let mut rods: Vec<RodSpec> = Vec::with_capacity(n);
    let mut body_mins = vec![0.0_f32; n];
    let mut knobs: Vec<KnobSpec> = Vec::new();
    let mut guides: Vec<GuideSpec> = Vec::new();
    let mut drives: Vec<ClockDriveSpec> = Vec::new();

    let mut tier0_rod_count = 0usize;
    let mut z_coupler_count = 0usize;
    let mut tier1_rod_count = 0usize;

    let topology = match options.clock_mode {
        MirrorClockMode::Retractile => ClockTopology::Retractile {
            num_phases: graph.max_phase.max(1),
        },
        MirrorClockMode::ReversiblePipelined => ClockTopology::ReversiblePipelined,
    };

    for nd in &graph.nodes {
        let i = nd.id;
        let is_x = is_x_rod[i];
        let tier_base_z = match nd.tier {
            MirrorTier::ForwardTier0 => {
                tier0_rod_count += 1;
                0.0_f32
            }
            MirrorTier::ZBridge => {
                z_coupler_count += 1;
                0.0_f32
            }
            MirrorTier::MirrorTier1 => {
                tier1_rod_count += 1;
                TIER1_Z_OFFSET
            }
        };
        let z = if is_x {
            tier_base_z
        } else {
            tier_base_z + layer_z
        };

        let (body_min, body_max) = if is_x {
            (x_body_min[i], x_body_max[i])
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &(c, _, _) in &rod_knobs[i] {
                lo = lo.min(c);
                hi = hi.max(c);
            }
            if !lo.is_finite() {
                lo = -0.5;
                hi = 0.5;
            }
            let mut bmin = lo - 0.38;
            let mut bmax = hi + 0.38;
            if bmax - bmin < min_rod_len {
                let mid = 0.5 * (bmin + bmax);
                bmin = mid - 0.5 * min_rod_len;
                bmax = mid + 0.5 * min_rod_len;
            }
            (bmin, bmax)
        };
        body_mins[i] = body_min;
        let length = body_max - body_min;

        let (origin, perp) = if is_x {
            ([body_min, x_rod_y[i], z], x_rod_y[i])
        } else {
            ([y_rod_x[i], body_min, z], y_rod_x[i])
        };
        let axis = if is_x { Axis::X } else { Axis::Y };
        let is_ancilla_bias = nd.kind == RevNodeKind::InputRail
            && nd
                .wire_idx
                .and_then(|w| graph.wires.get(w))
                .is_some_and(|w| matches!(w.role, WireRole::Ancilla | WireRole::Output));
        let role = if nd.kind == RevNodeKind::InputRail {
            if is_ancilla_bias {
                RodRole::ClockBar
            } else {
                RodRole::Input
            }
        } else if output_rod_names.contains_key(&i) {
            RodRole::Output
        } else {
            RodRole::Logic
        };
        let rod_name = output_rod_names
            .get(&i)
            .cloned()
            .unwrap_or_else(|| nd.name.clone());

        // Retractile active phases start at 0 for `nd.phase == 1`, so `clk_phase = phase - 1`.
        let clk_phase = match options.clock_mode {
            MirrorClockMode::Retractile => nd.phase.saturating_sub(1),
            MirrorClockMode::ReversiblePipelined => nd.phase.saturating_sub(1) % 8,
        };

        let mut rod =
            RodSpec::default_for_scale(rod_name, role, axis, clk_phase, origin, length, scale);
        rod.cross_section = rules.rod_cross_section;
        rod.initial_q = nd.initial_q;

        // Discretize long rods automatically into 2-3 segments so Euler slenderness never triggers
        // a DRC warning while keeping the highest acoustic mode `ω_max * dt < 0.1` for < 1e-4 First-Law accuracy.
        let min_w = rod.cross_section[0].min(rod.cross_section[1]).max(1.0e-4);
        let max_single_len = (rules.max_slenderness_single_seg * min_w - 0.5).max(3.5);
        let segs = if length > max_single_len {
            ((length / 8.0).ceil() as usize).clamp(2, 3)
        } else {
            1usize
        };
        rod.segments = segs;
        rod.axial_stiffness_npm = 180.0 * k0;

        if nd.kind != RevNodeKind::InputRail {
            rod.detent_barrier_j = detent_j;
            rod.detent_gate_phase = if options.use_modulated_detents {
                Some(clk_phase)
            } else {
                None
            };
        }

        if pdk == SequentialPdk::Pdk1Rotary {
            let s0 = body_min + 0.35;
            let s1 = body_max - 0.35;
            // Tier 0 cranks: -0.38 (X) / +0.90 (Y). Tier 1 cranks: +1.22 (X) / +2.50 (Y).
            // All vertical clearances >= 0.14 > min_body_clearance (0.12)!
            let crank_z = if is_x {
                tier_base_z - 0.38
            } else {
                tier_base_z + layer_z + 0.38
            };
            let (pivots, angle_start_rad) = if is_x {
                (
                    [
                        [s0 + 0.5, perp + perp_offset, crank_z],
                        [s1 + 0.5, perp + perp_offset, crank_z],
                    ],
                    -std::f32::consts::FRAC_PI_2 - half_sweep,
                )
            } else {
                (
                    [
                        [perp - perp_offset, s0 + 0.5, crank_z],
                        [perp - perp_offset, s1 + 0.5, crank_z],
                    ],
                    -half_sweep,
                )
            };
            rod.motion = MotionKind::ParallelCrank {
                pivots,
                crank_radius,
                angle_start_rad,
                angle_sweep_rad,
            };
        }

        for &(c, dz, size) in &rod_knobs[i] {
            let off = c - body_min;
            let local_offset = if is_x { [off, 0.0, dz] } else { [0.0, off, dz] };
            knobs.push(KnobSpec {
                rod: i,
                local_offset,
                size,
            });
        }

        if rules.material != MaterialPreset::SiliconMemsUm {
            match (pdk, rod.motion) {
                (SequentialPdk::Pdk1Rotary, MotionKind::ParallelCrank { pivots, .. }) => {
                    let pad_z = if is_x {
                        tier_base_z - 0.54
                    } else {
                        tier_base_z + layer_z + 0.54
                    };
                    for pv in pivots {
                        guides.push(GuideSpec {
                            center: [pv[0], pv[1], pad_z],
                            size: [0.60, 0.60, 0.10],
                        });
                    }
                }
                _ => {
                    let guide = if is_x {
                        GuideSpec {
                            center: [
                                0.5 * (body_min + body_max) + 0.5,
                                x_rod_y[i],
                                tier_base_z - 0.28,
                            ],
                            size: [length + 1.0, 0.52, 0.12],
                        }
                    } else {
                        GuideSpec {
                            center: [
                                y_rod_x[i],
                                0.5 * (body_min + body_max) + 0.5,
                                tier_base_z + layer_z + 0.28,
                            ],
                            size: [0.52, length + 1.0, 0.12],
                        }
                    };
                    guides.push(guide);
                }
            }
        }

        let drive_seg = segs / 2;
        if nd.kind == RevNodeKind::InputRail {
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: nd.initial_q,
                stiffness_npm: 90.0 * k0,
            });
        } else {
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase: clk_phase,
                channel: ClockChannel::Main,
                kind: DriveKind::Bidirectional,
                constant_target: 0.0,
                stiffness_npm: 6.0 * k0,
            });
        }

        rods.push(rod);
    }

    // 5. Emit pure `BlockOnOne` steric interlocks (`b_range = [0.015, 1.35]` so blocked 0-rails
    //    and uncomputed ancillas sit cleanly at `q ≈ 0.032 < 0.05` even at peak hold!).
    let mut interlocks: Vec<InterlockSpec> = Vec::with_capacity(edges.len());
    for (src_id, dst_id, cross_x, cross_y, anchor_z) in edges {
        let src_c = if is_x_rod[src_id] { cross_x } else { cross_y };
        let dst_c = if is_x_rod[dst_id] { cross_x } else { cross_y };
        let seg_a = segment_for_coord(&rods[src_id], body_mins[src_id], src_c);
        let seg_b = segment_for_coord(&rods[dst_id], body_mins[dst_id], dst_c);

        interlocks.push(InterlockSpec {
            rod_a: src_id,
            seg_a,
            rod_b: dst_id,
            seg_b,
            a_range: [0.50, 1.45],
            b_range: [0.015, 1.35],
            bevel_radius: 0.05,
            stiffness_npm: 240.0 * k0,
            world_anchor: [cross_x, cross_y, anchor_z],
            pressure_angle_rad: 0.0,
        });
    }

    // Center the 3D assembly neatly around X = 0, Y = 0 (keeping Z intact: Tier 0 = 0/0.52, Tier 1 = 1.60/2.12).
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
    if min_x.is_finite() && min_y.is_finite() {
        let sx = -0.5 * (min_x + max_x);
        let sy = -0.5 * (min_y + max_y);
        for r in &mut rods {
            r.origin[0] += sx;
            r.origin[1] += sy;
            if let MotionKind::ParallelCrank { ref mut pivots, .. } = r.motion {
                for pv in pivots {
                    pv[0] += sx;
                    pv[1] += sy;
                }
            }
        }
        for g in &mut guides {
            g.center[0] += sx;
            g.center[1] += sy;
        }
        for il in &mut interlocks {
            il.world_anchor[0] += sx;
            il.world_anchor[1] += sy;
        }
    }

    // Build dual-rail pair list for DRC load-symmetry audit.
    let mut dual_rail_pairs: Vec<(usize, usize)> = Vec::new();
    let mut wire_phase_pos: std::collections::HashMap<(usize, usize, MirrorTier), usize> =
        std::collections::HashMap::new();
    let mut wire_phase_neg: std::collections::HashMap<(usize, usize, MirrorTier), usize> =
        std::collections::HashMap::new();
    for nd in &graph.nodes {
        if let Some(w) = nd.wire_idx {
            let key = (w, nd.phase, nd.tier);
            if nd.is_positive_rail {
                wire_phase_pos.insert(key, nd.id);
            } else {
                wire_phase_neg.insert(key, nd.id);
            }
        }
    }
    for (key, p_id) in wire_phase_pos {
        if let Some(&n_id) = wire_phase_neg.get(&key) {
            dual_rail_pairs.push((p_id, n_id));
        }
    }

    let sample_cycle_fraction = match topology {
        ClockTopology::Retractile { .. } => 0.50,
        ClockTopology::ReversiblePipelined => 0.25,
        ClockTopology::FourPhasePipelined => 0.37,
    };

    let pdk_label = match pdk {
        SequentialPdk::Pdk0Linear => "PDK-0",
        SequentialPdk::Pdk1Rotary => "PDK-1 Rotary",
    };

    let spec = CircuitSpec {
        name: format!("{} (2-Tier 3D Mirror {})", graph.name, pdk_label),
        description: format!(
            "2-Tier 3D Mirror reversible circuit ({} Tier-0 rods, {} Z-couplers, {} Tier-1 mirror rods, {} bijective gates).",
            tier0_rod_count, z_coupler_count, tier1_rod_count, graph.gate_count
        ),
        scale,
        regime,
        clock: ClockSchedule::new(topology, options.period_reduced),
        dt_reduced: 0.004,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: steric_sim::StericWallLaw::Linear,
        io_metadata: Vec::new(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    };

    MirrorLayout {
        spec,
        input_rails: graph.input_rails.clone(),
        output_rails: graph.output_rails.clone(),
        ancilla_rails: graph.ancilla_rails.clone(),
        gate_count: graph.gate_count,
        sample_cycle_fraction,
        audit: RevCircuitAudit {
            ancillas_verified_clean: graph.ancillas_verified_clean,
            ancilla_rails: graph.ancilla_rails.clone(),
            dual_rail_pairs,
            tier0_rod_count,
            z_coupler_count,
            tier1_rod_count,
        },
    }
}

fn segment_for_coord(rod: &RodSpec, body_min: f32, coord: f32) -> usize {
    if rod.segments <= 1 {
        return 0;
    }
    let frac = ((coord - body_min) / rod.length.max(1.0e-4)).clamp(0.0, 0.999);
    ((frac * (rod.segments as f32)) as usize).min(rod.segments - 1)
}
