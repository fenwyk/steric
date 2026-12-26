//! `PDK-1`: Merkle, Freitas, Hogg, Moore, Moses & Ryley (2018) rotary link-and-balance computing.
//!
//! Eliminates sliding sleeves in favor of rigid links rotating on single covalent C–C / alkyne
//! rotary joints (nanoscale) or compliant pivot pins (macroscale), organized into alternating
//! **Locks** and **Balances** that interlock via 2-body steric exclusion.

use std::f32::consts::TAU;

use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
use crate::model::{
    Axis, CircuitSpec, ClockDriveSpec, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MotionKind,
    Regime, RodRole, RodSpec,
};
use crate::pdk0::MaterialPreset;
use crate::units::BOLTZMANN_J_PER_K;

/// Builds a 4-phase, 8-link octagonal Merkle Rotary Lock-and-Balance Shift Register circulating
/// 2 independent bits `[b0, b1]` with zero sliding sleeves (only rigid links and rotary pivots).
///
/// Even links (`0, 2, 4, 6`) live on layer `z = 0.0` ("Locks"); odd links (`1, 3, 5, 7`) live
/// on layer `z = 0.52` ("Balances"). Adjacent links swing by `30°` around their central rotary
/// pivot pins so their brass interlock lobes meet cleanly on the `z = 0.26` steric plane.
#[must_use]
pub fn build_merkle_rotary_shift_register(
    material: MaterialPreset,
    initial_bits: [bool; 2],
    period_reduced: f64,
) -> CircuitSpec {
    let scale = material.unit_scale();
    // Single-bond rotary joints eliminate sliding-sleeve friction; keep modest pivot damping
    // (zeta ~ 0.25) so bistable rotary detents latch without underdamped rebound.
    let regime = match material {
        MaterialPreset::DiamondNm => Regime::Nanoscale {
            temp_k: 300.0,
            drag_kgps: 0.30 * scale.damping_kgps(),
        },
        MaterialPreset::SiliconMemsUm => Regime::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 0.25 * scale.damping_kgps(),
            flexure_stiffness_npm: 0.12,
            flexure_rest_stroke: 0.5,
            flexure_beam_width_um: 0.25,
            flexure_beam_length_um: 28.0,
        },
        MaterialPreset::PolymerMm => Regime::Macro {
            static_mu: 0.12,
            kinetic_mu: 0.08,
            sleeve_preload_n: 0.002,
            viscous_drag_kgps: 0.02,
            v_reg_mps: 0.01,
        },
    };
    let k0 = scale.stiffness_npm();

    let detent_barrier_j = match material {
        MaterialPreset::DiamondNm => 45.0 * BOLTZMANN_J_PER_K * 300.0,
        MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.15 * scale.energy_j(),
    };

    const N: usize = 8;
    const RADIUS: f32 = 4.6;
    const LAYER_Z: f32 = 0.52;
    const KNOB_Z: f32 = 0.26;
    const SWEEP_RAD: f32 = 0.54; // ~31 degrees swing

    // Chord length between adjacent octagon vertices: 2 * R * sin(pi / 8) ~ 3.52.
    let half_chord = RADIUS * (std::f32::consts::PI / (N as f32)).sin();
    let link_len = 2.0 * half_chord + 0.42;

    let mut pivots = [[0.0_f32; 2]; N];
    for (k, slot) in pivots.iter_mut().enumerate() {
        let alpha = (k as f32) * TAU / (N as f32);
        *slot = [RADIUS * alpha.cos(), RADIUS * alpha.sin()];
    }

    let mut rods = Vec::with_capacity(N);
    let mut knobs = Vec::with_capacity(N * 2);
    let mut drives = Vec::with_capacity(N * 2);
    let mut interlocks = Vec::with_capacity(N);
    let mut guides = Vec::with_capacity(N);

    for (k, &[px, py]) in pivots.iter().enumerate() {
        let is_lock = k % 2 == 0;
        let z = if is_lock { 0.0_f32 } else { LAYER_Z };
        let knob_dz = if is_lock { KNOB_Z } else { -KNOB_Z };
        let phase = k % 4;
        let cell = k / 4;

        // Tangent angle along the octagon perimeter at vertex k.
        let alpha = (k as f32) * TAU / (N as f32);
        let tangent = alpha + std::f32::consts::FRAC_PI_2;
        let angle_start = tangent - 0.5 * SWEEP_RAD;

        let kind_tag = if is_lock { "lock" } else { "bal" };
        let mut link = RodSpec::default_for_scale(
            format!("c{cell}_{kind_tag}_p{phase}"),
            if phase == 0 {
                RodRole::Output
            } else {
                RodRole::Logic
            },
            Axis::X,
            phase,
            [px - 0.5 * link_len, py, z],
            link_len,
            scale,
        );
        link.cross_section = [0.36, 0.28];
        link.motion = MotionKind::Rotary {
            pivot: [px, py, z],
            axis: Axis::Z,
            angle_start_rad: angle_start,
            angle_sweep_rad: SWEEP_RAD,
        };
        link.detent_barrier_j = detent_barrier_j;

        // Initialize phase-3 link feeding cell `(cell + 1) % 2` to `!initial_bits[next_cell]`.
        link.initial_q = if phase == 3 {
            let target_cell = (cell + 1) % 2;
            if !initial_bits[target_cell] { 1.0 } else { 0.0 }
        } else {
            0.0
        };

        rods.push(link);

        // Two brass interlock lobes near the -half_chord (input lug) and +half_chord (output lock) ends.
        knobs.push(KnobSpec {
            rod: k,
            local_offset: [0.5 * link_len - half_chord + 0.05, 0.0, knob_dz],
            size: [0.42, 0.42, 0.40],
        });
        knobs.push(KnobSpec {
            rod: k,
            local_offset: [0.5 * link_len + half_chord - 0.05, 0.0, knob_dz],
            size: [0.44, 0.44, 0.40],
        });

        // Subtle octagonal support ring segment under each pivot for visual framing.
        guides.push(GuideSpec {
            center: [px, py, -0.34],
            size: [1.1, 1.1, 0.14],
        });

        // 4-phase rotary push & reset drives.
        drives.push(ClockDriveSpec {
            rod: k,
            segment: 0,
            phase,
            channel: ClockChannel::Push,
            kind: DriveKind::PushForward,
            constant_target: 0.0,
            stiffness_npm: 14.0 * k0,
        });
        drives.push(ClockDriveSpec {
            rod: k,
            segment: 0,
            phase,
            channel: ClockChannel::Reset,
            kind: DriveKind::ResetBackward,
            constant_target: 0.0,
            stiffness_npm: 18.0 * k0,
        });
    }

    // Wire all 8 cyclic steric lock-and-balance interlocks at the octagon edge midpoints.
    for k in 0..N {
        let next = (k + 1) % N;
        let mx = 0.5 * (pivots[k][0] + pivots[next][0]);
        let my = 0.5 * (pivots[k][1] + pivots[next][1]);
        interlocks.push(InterlockSpec {
            rod_a: k,
            seg_a: 0,
            rod_b: next,
            seg_b: 0,
            a_range: [0.50, 1.45],
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 220.0 * k0,
            world_anchor: [mx, my, KNOB_Z],
            pressure_angle_rad: 0.0,
        });
    }

    CircuitSpec {
        name: "Merkle Rotary Lock-and-Balance Ring (PDK-1)".to_owned(),
        description: "8-link, 4-phase rotary shift register using only rigid links and rotary joints (Merkle et al. 2018)."
            .to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, period_reduced),
        dt_reduced: 0.004,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: crate::steric::StericWallLaw::Linear,
        io_metadata: vec![
            crate::model::PortMetadata::new("c0_bal_p0", "Cell 0 Balance Link")
                .with_description("Phase-0 rotary balance link storing circulating bit 0"),
            crate::model::PortMetadata::new("c1_bal_p0", "Cell 1 Balance Link")
                .with_description("Phase-0 rotary balance link storing circulating bit 1"),
        ],
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::SimWorld;

    #[test]
    fn merkle_rotary_shift_register_circulates_two_bits_in_both_regimes() {
        let init = [true, false];
        for preset in [MaterialPreset::DiamondNm, MaterialPreset::PolymerMm] {
            let period = 200.0;
            let spec = build_merkle_rotary_shift_register(preset, init, period);
            let mut world = SimWorld::new(spec, 2026).unwrap();
            world.set_trace_recording(0, 1);

            let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
            let offset = (0.37 * period / world.dt_reduced()).round() as u64;
            world.step_n(offset);

            for cycle in 0..3 {
                for cell in 0..2 {
                    let rod_idx = cell * 4;
                    let expected = init[(cell + 2 - (cycle % 2)) % 2];
                    let snap = world.rod_snapshot(rod_idx).unwrap();
                    assert_eq!(
                        snap.logic_level,
                        Some(expected),
                        "PDK-1 {preset:?} cycle={cycle} cell={cell}: expected {expected}, got q={:.3}",
                        snap.q
                    );
                }
                if cycle < 2 {
                    world.step_n(steps_per_cycle);
                }
            }
        }
    }
}
