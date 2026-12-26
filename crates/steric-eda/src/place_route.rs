//! 3D orthogonal staircase-crossbar Place & Route compiling a [`BalancedGraph`] into a [`CircuitSpec`].
//!
//! Even topological levels (`0, 2, 4, ...`) are placed as parallel X-axis rods on layer `z = 0.0`
//! in disjoint Y bands; odd levels (`1, 3, 5, ...`) are placed as parallel Y-axis rods on layer
//! `z = layer_z` in disjoint X bands. Every adjacent-level signal edge intersects cleanly at
//! `(x_odd, y_even, z = 0.5 * layer_z)` with zero unplanned body or knob collisions.

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, CircuitSpec, ClockChannel, ClockDriveSpec, ClockSchedule, ClockTopology, DriveKind,
    GuideSpec, InterlockSpec, KnobSpec, RodRole, RodSpec,
};

use crate::netlist::{BalancedGraph, LockPolarity, StericCellKind};
use crate::pdk::Pdk0Rules;

/// Compiled physical layout along with port-to-rod index mappings for testbenches and UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesizedLayout {
    /// Complete physics-ready mechanical circuit specification.
    pub spec: CircuitSpec,
    /// Mapping from primary input port name to rod index in `spec.rods`.
    pub input_rods: Vec<(String, usize)>,
    /// Mapping from primary output port name to rod index in `spec.rods`.
    pub output_rods: Vec<(String, usize)>,
    /// Recommended normalized cycle fraction `u in (0, 1)` where all outputs hold steady.
    pub sample_cycle_fraction: f64,
}

/// Places and routes a phase-balanced [`BalancedGraph`] onto a collision-free 3D `PDK-0` fabric.
#[must_use]
pub fn place_and_route(
    graph: &BalancedGraph,
    rules: Pdk0Rules,
    period_reduced: f64,
) -> SynthesizedLayout {
    let scale = rules.scale();
    let regime = rules.material.regime();
    let k0 = scale.stiffness_npm();
    let pitch = rules.track_pitch;
    let layer_z = rules.layer_z;
    let knob_z = 0.5 * layer_z;

    let n = graph.nodes.len();
    let mut track_coord = vec![0.0_f32; n];
    let mut is_x_rod = vec![true; n];

    // 1. Assign disjoint orthogonal track bands per level.
    let mut next_y = 0.0_f32;
    let mut next_x = 0.0_f32;

    for lvl in 0..=graph.max_level {
        let mut count_in_lvl = 0usize;
        for node in &graph.nodes {
            if node.level != lvl {
                continue;
            }
            if lvl % 2 == 0 {
                is_x_rod[node.id] = true;
                track_coord[node.id] = next_y;
                next_y += pitch;
            } else {
                is_x_rod[node.id] = false;
                track_coord[node.id] = next_x;
                next_x += pitch;
            }
            count_in_lvl += 1;
        }
        if count_in_lvl > 0 {
            if lvl % 2 == 0 {
                next_y += 0.65 * pitch;
            } else {
                next_x += 0.65 * pitch;
            }
        }
    }

    // Center the X and Y track ranges neatly around world origin (0, 0).
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0..n {
        if is_x_rod[i] {
            min_y = min_y.min(track_coord[i]);
            max_y = max_y.max(track_coord[i]);
        } else {
            min_x = min_x.min(track_coord[i]);
            max_x = max_x.max(track_coord[i]);
        }
    }
    let shift_x = if min_x.is_finite() {
        -0.5 * (min_x + max_x)
    } else {
        0.0
    };
    let shift_y = if min_y.is_finite() {
        -0.5 * (min_y + max_y)
    } else {
        0.0
    };
    for i in 0..n {
        if is_x_rod[i] {
            track_coord[i] += shift_y;
        } else {
            track_coord[i] += shift_x;
        }
    }

    // 2. Collect every knob/lug coordinate along each rod's sliding axis (at q = 0).
    // Each entry: `(axial_coord_at_q0, is_lock_knob)`.
    let mut rod_knob_coords: Vec<Vec<(f32, bool)>> = vec![Vec::new(); n];

    // Directed edges: `(src_id, dst_id, polarity, cross_x, cross_y)`.
    let mut edges: Vec<(usize, usize, LockPolarity, f32, f32)> = Vec::new();
    for dst in &graph.nodes {
        let polarities = dst.kind.input_polarities();
        for (port_idx, &src_id) in dst.inputs.iter().enumerate() {
            let pol = polarities
                .get(port_idx)
                .copied()
                .unwrap_or(LockPolarity::BlockOnOne);

            let (cross_x, cross_y) = if is_x_rod[src_id] {
                (track_coord[dst.id], track_coord[src_id])
            } else {
                (track_coord[src_id], track_coord[dst.id])
            };

            // Source rod's lock knob coordinate at q_src = 0:
            let src_cross = if is_x_rod[src_id] { cross_x } else { cross_y };
            let lock_coord = match pol {
                LockPolarity::BlockOnOne => src_cross - 1.0,
                LockPolarity::BlockOnZero => src_cross,
            };
            rod_knob_coords[src_id].push((lock_coord, true));

            // Destination rod's stop lug coordinate at q_dst = 0:
            let dst_cross = if is_x_rod[dst.id] { cross_x } else { cross_y };
            let lug_coord = dst_cross - 0.50;
            rod_knob_coords[dst.id].push((lug_coord, false));

            edges.push((src_id, dst.id, pol, cross_x, cross_y));
        }
    }

    // 3. Construct minimal-length RodSpecs, Knobs, Guides, and ClockDrives.
    let mut rods = Vec::with_capacity(n);
    let mut body_mins = vec![0.0_f32; n];
    let mut knobs = Vec::new();
    let mut drives = Vec::new();
    let mut guides = Vec::new();

    for node in &graph.nodes {
        let i = node.id;
        let is_x = is_x_rod[i];
        let perp = track_coord[i];
        let z = if is_x { 0.0_f32 } else { layer_z };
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

        let mut body_min = raw_min - 0.40;
        let mut body_max = raw_max + 0.40;
        if body_max - body_min < 2.2 {
            let mid = 0.5 * (body_min + body_max);
            body_min = mid - 1.1;
            body_max = mid + 1.1;
        }
        let length = body_max - body_min;
        body_mins[i] = body_min;

        let origin = if is_x {
            [body_min, perp, z]
        } else {
            [perp, body_min, z]
        };
        let axis = if is_x { Axis::X } else { Axis::Y };
        let role = if node.kind == StericCellKind::Input {
            RodRole::Input
        } else if node.is_output {
            RodRole::Output
        } else {
            RodRole::Logic
        };
        let phase = node.level.saturating_sub(1);

        let mut rod =
            RodSpec::default_for_scale(node.name.clone(), role, axis, phase, origin, length, scale);
        rod.cross_section = rules.rod_cross_section;
        // Mass scales linearly with rod length relative to a 3.0-unit reference rod.
        rod.mass_kg = scale.mass_kg * ((length / 3.0).clamp(0.6, 8.0) as f64);

        // Auto-discretize longer bus rods so elastic axial strain & acoustic lag are modeled.
        let segs = ((length / rules.max_single_segment_len).ceil() as usize).max(1);
        rod.segments = segs;
        if segs > 1 {
            rod.axial_stiffness_npm = 260.0 * k0;
        }

        // Attach visual/mechanical knobs along the rod body.
        for &(c, is_lock) in &rod_knob_coords[i] {
            let off = c - body_min;
            let local_offset = if is_x {
                [off, 0.0, knob_dz]
            } else {
                [0.0, off, knob_dz]
            };
            let size = if is_lock {
                [0.44, 0.44, 0.42]
            } else {
                [0.42, 0.42, 0.42]
            };
            knobs.push(KnobSpec {
                rod: i,
                local_offset,
                size,
            });
        }

        // Static cutaway guide rail under X-rods or above Y-rods (omitted for PDK-2 MEMS flexures).
        if rules.material != steric_sim::MaterialPreset::SiliconMemsUm {
            let guide = if is_x {
                GuideSpec {
                    center: [0.5 * (body_min + body_max) + 0.5, perp, -0.30],
                    size: [length + 1.0, 0.56, 0.14],
                }
            } else {
                GuideSpec {
                    center: [perp, 0.5 * (body_min + body_max) + 0.5, layer_z + 0.30],
                    size: [0.56, length + 1.0, 0.14],
                }
            };
            guides.push(guide);
        }

        // Clock or constant-input drive on center segment.
        let drive_seg = segs / 2;
        if node.kind == StericCellKind::Input {
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: 0.0,
                stiffness_npm: 110.0 * k0,
            });
        } else {
            match graph.topology {
                ClockTopology::Retractile { .. } => {
                    drives.push(ClockDriveSpec {
                        rod: i,
                        segment: drive_seg,
                        phase,
                        channel: ClockChannel::Main,
                        kind: DriveKind::Bidirectional,
                        constant_target: 0.0,
                        stiffness_npm: 10.0 * k0,
                    });
                }
                ClockTopology::FourPhasePipelined => {
                    drives.push(ClockDriveSpec {
                        rod: i,
                        segment: drive_seg,
                        phase: phase % 4,
                        channel: ClockChannel::Push,
                        kind: DriveKind::PushForward,
                        constant_target: 0.0,
                        stiffness_npm: 14.0 * k0,
                    });
                    drives.push(ClockDriveSpec {
                        rod: i,
                        segment: drive_seg,
                        phase: phase % 4,
                        channel: ClockChannel::Reset,
                        kind: DriveKind::ResetBackward,
                        constant_target: 0.0,
                        stiffness_npm: 18.0 * k0,
                    });
                }
                ClockTopology::ReversiblePipelined => {
                    drives.push(ClockDriveSpec {
                        rod: i,
                        segment: drive_seg,
                        phase: phase % 8,
                        channel: ClockChannel::Main,
                        kind: DriveKind::Bidirectional,
                        constant_target: 0.0,
                        stiffness_npm: 0.35 * k0,
                    });
                }
            }
        }

        rods.push(rod);
    }

    // 4. Emit steric interlock constraints mapped to exact axial segments.
    let mut interlocks = Vec::with_capacity(edges.len());
    for (src_id, dst_id, pol, cross_x, cross_y) in edges {
        let src_coord = if is_x_rod[src_id] { cross_x } else { cross_y };
        let dst_coord = if is_x_rod[dst_id] { cross_x } else { cross_y };

        let seg_a = segment_for_coord(&rods[src_id], body_mins[src_id], src_coord);
        let seg_b = segment_for_coord(&rods[dst_id], body_mins[dst_id], dst_coord);

        let a_range = match pol {
            LockPolarity::BlockOnOne => [0.50, 1.45],
            LockPolarity::BlockOnZero => [-0.45, 0.50],
        };

        interlocks.push(InterlockSpec {
            rod_a: src_id,
            seg_a,
            rod_b: dst_id,
            seg_b,
            a_range,
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 240.0 * k0,
            world_anchor: [cross_x, cross_y, knob_z],
            pressure_angle_rad: 0.0,
        });
    }

    let sample_cycle_fraction = match graph.topology {
        ClockTopology::Retractile { num_phases } => {
            let np = num_phases.max(1) as f64;
            (np + 0.5) / (2.0 * np + 2.0)
        }
        ClockTopology::FourPhasePipelined => 0.37,
        ClockTopology::ReversiblePipelined => 0.25,
    };

    let spec = CircuitSpec {
        name: graph.name.clone(),
        description: format!(
            "Synthesized {}-phase PDK-0 mechanical circuit ({} rods, {} steric locks).",
            graph.max_level,
            rods.len(),
            interlocks.len()
        ),
        scale,
        regime,
        clock: ClockSchedule::new(graph.topology, period_reduced),
        dt_reduced: 0.003,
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

    SynthesizedLayout {
        spec,
        input_rods: graph.inputs.clone(),
        output_rods: graph.outputs.clone(),
        sample_cycle_fraction,
    }
}

fn segment_for_coord(rod: &RodSpec, body_min: f32, coord: f32) -> usize {
    if rod.segments <= 1 {
        return 0;
    }
    let frac = ((coord - body_min) / rod.length.max(1.0e-4)).clamp(0.0, 0.999);
    ((frac * (rod.segments as f32)) as usize).min(rod.segments - 1)
}
