//! `steric-eda`: Yosys JSON ingestion, phase-balanced steric synthesis, 3D Place & Route,
//! swept-AABB mechanical DRC, and watertight STL export.

pub mod drc;
pub mod export;
pub mod netlist;
pub mod pdk;
pub mod place_route;
pub mod sequential;

pub use drc::{DrcIssue, DrcSeverity, LayoutStats, compute_layout_stats, run_full_drc};
pub use export::export_ascii_stl;
pub use netlist::{
    BalancedGraph, FlipFlop, LockPolarity, LogicGate, LogicGateKind, Netlist, NetlistBuilder,
    NetlistError, StericCellKind, StericNode, build_full_adder_netlist, lower_and_balance,
    parse_yosys_json,
};
pub use pdk::Pdk0Rules;
pub use place_route::{SynthesizedLayout, place_and_route};
pub use sequential::{
    SequentialGraph, SequentialLayout, SequentialPdk, build_accumulator_4bit_netlist,
    build_counter_2bit_netlist, lower_and_balance_sequential, place_and_route_sequential,
    place_and_route_sequential_pdk1, place_and_route_sequential_with_pdk,
};

use steric_sim::{CircuitSpec, MaterialPreset};

/// Convenience entry point keeping M1 callers working while running the full `PDK-0` DRC suite.
#[must_use]
pub fn run_basic_drc(spec: &CircuitSpec) -> Vec<DrcIssue> {
    let preset = if spec.scale.length_m < 1.0e-6 {
        MaterialPreset::DiamondNm
    } else {
        MaterialPreset::PolymerMm
    };
    run_full_drc(spec, Pdk0Rules::for_material(preset))
}

/// Synthesizes the canonical 1-Bit Full Adder all the way from Boolean netlist to a DRC-clean
/// 3D `PDK-0` [`SynthesizedLayout`].
///
/// # Errors
/// Returns [`NetlistError`] only if internal graph lowering fails (unreachable for the built-in adder).
pub fn synthesize_full_adder(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SynthesizedLayout, NetlistError> {
    let nl = build_full_adder_netlist();
    let balanced = lower_and_balance(&nl, true)?;
    Ok(place_and_route(
        &balanced,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

/// Synthesizes a 2-Bit Ripple-Carry Adder (`A[1:0] + B[1:0] -> S[1:0], Cout`) onto a 3D `PDK-0` fabric.
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_2bit_adder(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SynthesizedLayout, NetlistError> {
    let mut b = NetlistBuilder::new("ripple_adder_2bit");
    let a0 = b.add_input("a0");
    let a1 = b.add_input("a1");
    let b0 = b.add_input("b0");
    let b1 = b.add_input("b1");

    // Bit 0 half-adder
    let s0 = b.add_binary("s0", LogicGateKind::Xor2, a0, b0);
    let c0 = b.add_binary("c0", LogicGateKind::And2, a0, b0);

    // Bit 1 full-adder
    let axb1 = b.add_binary("axb1", LogicGateKind::Xor2, a1, b1);
    let s1 = b.add_binary("s1", LogicGateKind::Xor2, axb1, c0);
    let g1 = b.add_binary("g1", LogicGateKind::And2, a1, b1);
    let g2 = b.add_binary("g2", LogicGateKind::And2, c0, axb1);
    let cout = b.add_binary("cout", LogicGateKind::Or2, g1, g2);

    b.add_output("s0", s0);
    b.add_output("s1", s1);
    b.add_output("cout", cout);

    let balanced = lower_and_balance(&b.build(), true)?;
    Ok(place_and_route(
        &balanced,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

/// Synthesizes the canonical 2-Bit Binary Counter onto `PDK-1` Merkle rotary parallel-crank
/// linkages (zero sliding sleeves, 4-phase dual-rail feedback).
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_counter_2bit_pdk1(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_counter_2bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential_pdk1(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

/// Synthesizes the 4-Bit Mechanical Accumulator (`ACC <= ACC + 1`) onto `PDK-1` Merkle rotary
/// parallel-crank linkages (zero sliding sleeves, 4-phase dual-rail feedback).
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_accumulator_4bit_pdk1(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_accumulator_4bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential_pdk1(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

/// Synthesizes the canonical 2-Bit Binary Counter (`00 -> 01 -> 10 -> 11 -> 00`) using
/// 4-phase dual-rail sequential feedback.
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_counter_2bit(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_counter_2bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

/// Synthesizes a 4-Bit Mechanical Accumulator (`ACC <= ACC + 1`) using 4-phase dual-rail feedback.
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_accumulator_4bit(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_accumulator_4bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_sim::SimWorld;

    /// Real Yosys `write_json` netlist for a 1-Bit Full Adder (`Sum = A ^ B ^ Cin`,
    /// `Cout = (A & B) | (Cin & (A ^ B))`).
    const YOSYS_FULL_ADDER_JSON: &str = r#"{
        "modules": {
            "full_adder": {
                "attributes": { "top": "00000000000000000000000000000001" },
                "ports": {
                    "a":    { "direction": "input",  "bits": [2] },
                    "b":    { "direction": "input",  "bits": [3] },
                    "cin":  { "direction": "input",  "bits": [4] },
                    "sum":  { "direction": "output", "bits": [5] },
                    "cout": { "direction": "output", "bits": [6] }
                },
                "cells": {
                    "$xor1": { "type": "$_XOR_", "connections": { "A": [2], "B": [3], "Y": [7] } },
                    "$xor2": { "type": "$_XOR_", "connections": { "A": [7], "B": [4], "Y": [5] } },
                    "$and1": { "type": "$_AND_", "connections": { "A": [2], "B": [3], "Y": [8] } },
                    "$and2": { "type": "$_AND_", "connections": { "A": [7], "B": [4], "Y": [9] } },
                    "$or1":  { "type": "$_OR_",  "connections": { "A": [8], "B": [9], "Y": [6] } }
                }
            }
        }
    }"#;

    #[test]
    fn yosys_full_adder_synthesizes_passes_drc_and_simulates_all_8_states_at_300k() {
        let nl = parse_yosys_json(YOSYS_FULL_ADDER_JSON, None).unwrap();
        assert_eq!(nl.name, "full_adder");
        assert_eq!(nl.inputs.len(), 3);
        assert_eq!(nl.outputs.len(), 2);

        let balanced = lower_and_balance(&nl, true).unwrap();

        // 1. Verify ideal Boolean equivalence across all 8 input vectors.
        for a in [false, true] {
            for b in [false, true] {
                for cin in [false, true] {
                    // Ports from BTreeMap order: a, b, cin -> outputs: cout, sum
                    let out = balanced.eval_ideal(&[a, b, cin]);
                    let expected_sum = a ^ b ^ cin;
                    let expected_cout = (a && b) || (cin && (a ^ b));
                    let sum_idx = balanced
                        .outputs
                        .iter()
                        .position(|(name, _)| name == "sum")
                        .unwrap();
                    let cout_idx = balanced
                        .outputs
                        .iter()
                        .position(|(name, _)| name == "cout")
                        .unwrap();
                    assert_eq!(
                        out[sum_idx], expected_sum,
                        "ideal sum mismatch for ({a},{b},{cin})"
                    );
                    assert_eq!(
                        out[cout_idx], expected_cout,
                        "ideal cout mismatch for ({a},{b},{cin})"
                    );
                }
            }
        }

        // 2. Place & route onto 3D PDK-0 fabric and verify ZERO DRC errors!
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 160.0;
        let layout = place_and_route(&balanced, rules, period);
        let drc_issues = run_full_drc(&layout.spec, rules);
        let drc_errors: Vec<_> = drc_issues
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "synthesized full adder failed mechanical DRC: {drc_errors:#?}"
        );

        let stats = compute_layout_stats(&layout.spec);
        assert!(stats.rod_count >= 12);
        assert!(stats.volume_m3 > 0.0);

        // 3. Simulate ALL 8 input vectors physically in SimWorld (diamond-nm @ 300 K)!
        let sum_rod = layout
            .output_rods
            .iter()
            .find(|(n, _)| n == "sum")
            .unwrap()
            .1;
        let cout_rod = layout
            .output_rods
            .iter()
            .find(|(n, _)| n == "cout")
            .unwrap()
            .1;
        let a_rod = layout.input_rods.iter().find(|(n, _)| n == "a").unwrap().1;
        let b_rod = layout.input_rods.iter().find(|(n, _)| n == "b").unwrap().1;
        let cin_rod = layout
            .input_rods
            .iter()
            .find(|(n, _)| n == "cin")
            .unwrap()
            .1;

        for a in [false, true] {
            for b in [false, true] {
                for cin in [false, true] {
                    let mut spec = layout.spec.clone();
                    for &(rod_idx, bit) in &[(a_rod, a), (b_rod, b), (cin_rod, cin)] {
                        let q = if bit { 1.0 } else { 0.0 };
                        spec.rods[rod_idx].initial_q = q;
                        for d in &mut spec.drives {
                            if d.rod == rod_idx {
                                d.constant_target = q;
                            }
                        }
                    }

                    let mut world = SimWorld::new(spec, 2026).unwrap();
                    world.set_trace_recording(0, 1);

                    // Advance to the midpoint of the all-high retractile hold slot.
                    let t_sample = layout.sample_cycle_fraction * period;
                    let steps = (t_sample / world.dt_reduced()).round() as u64;
                    world.step_n(steps);

                    let expected_sum = a ^ b ^ cin;
                    let expected_cout = (a && b) || (cin && (a ^ b));
                    let sum_snap = world.rod_snapshot(sum_rod).unwrap();
                    let cout_snap = world.rod_snapshot(cout_rod).unwrap();

                    assert_eq!(
                        sum_snap.logic_level,
                        Some(expected_sum),
                        "PHYSICAL SIM sum mismatch for ({a},{b},{cin}): q={:.3}",
                        sum_snap.q
                    );
                    assert_eq!(
                        cout_snap.logic_level,
                        Some(expected_cout),
                        "PHYSICAL SIM cout mismatch for ({a},{b},{cin}): q={:.3}",
                        cout_snap.q
                    );
                }
            }
        }
    }

    #[test]
    fn stl_export_produces_valid_triangulated_mesh() {
        let layout = synthesize_full_adder(MaterialPreset::PolymerMm, 160.0).unwrap();
        let stl = export_ascii_stl(&layout.spec, None, 3.0, true);
        assert!(stl.starts_with("solid full_adder_1bit"));
        assert!(stl.trim_end().ends_with("endsolid full_adder_1bit"));
        let expected_boxes =
            layout.spec.rods.len() + layout.spec.knobs.len() + layout.spec.guides.len();
        let facet_count = stl.matches("facet normal").count();
        assert_eq!(facet_count, expected_boxes * 12);
    }

    #[test]
    fn drc_flags_non_inverting_lock_in_pipelined_mode() {
        let nl = build_full_adder_netlist();
        let mut balanced = lower_and_balance(&nl, true).unwrap();
        balanced.topology = steric_sim::ClockTopology::FourPhasePipelined;
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let layout = place_and_route(&balanced, rules, 160.0);
        let issues = run_full_drc(&layout.spec, rules);
        assert!(
            issues.iter().any(|i| i.rule == "pipelined-reset-collision"),
            "expected pipelined-reset-collision DRC error"
        );
    }

    /// Real Yosys `write_json` netlist for a 2-Bit Synchronous Counter using `$_DFF_P_` registers!
    const YOSYS_COUNTER_2BIT_JSON: &str = r#"{
        "modules": {
            "counter2": {
                "attributes": { "top": "00000000000000000000000000000001" },
                "ports": {
                    "clk": { "direction": "input",  "bits": [2] },
                    "q":   { "direction": "output", "bits": [3, 4] }
                },
                "cells": {
                    "$ff0":  { "type": "$_DFF_P_", "connections": { "C": [2], "D": [5], "Q": [3] } },
                    "$ff1":  { "type": "$_DFF_P_", "connections": { "C": [2], "D": [6], "Q": [4] } },
                    "$not0": { "type": "$_NOT_",   "connections": { "A": [3], "Y": [5] } },
                    "$xor1": { "type": "$_XOR_",   "connections": { "A": [4], "B": [3], "Y": [6] } }
                }
            }
        }
    }"#;

    #[test]
    fn yosys_sequential_counter_2bit_passes_drc_and_counts_0_1_2_3_0_physically() {
        let nl = parse_yosys_json(YOSYS_COUNTER_2BIT_JSON, None).unwrap();
        assert!(nl.is_sequential());
        assert_eq!(nl.flip_flops.len(), 2);

        let graph = lower_and_balance_sequential(&nl).unwrap();
        assert_eq!(graph.cycles_per_state_step, 1);

        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;
        let layout = place_and_route_sequential(&graph, rules, period);

        // Must have ZERO DRC errors (including zero swept-body, zero knob, zero reset hazards!).
        let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
            .into_iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "2-bit sequential counter failed mechanical DRC: {drc_errors:#?}"
        );

        let q0_rod = layout.state_rods[0].1;
        let q1_rod = layout.state_rods[1].1;

        let mut world = SimWorld::new(layout.spec, 2026).unwrap();
        world.set_trace_recording(0, 1);

        let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
        let offset = (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
        world.step_n(offset);

        // Verify 5 consecutive clock cycles: 0 -> 1 -> 2 -> 3 -> 0!
        for expected in 0..5u8 {
            let b0 = world.rod_snapshot(q0_rod).unwrap().logic_level;
            let b1 = world.rod_snapshot(q1_rod).unwrap().logic_level;
            let exp0 = (expected & 1) != 0;
            let exp1 = (expected & 2) != 0;
            assert_eq!(
                (b0, b1),
                (Some(exp0), Some(exp1)),
                "cycle {expected}: expected ({exp0},{exp1}), got q=({:.3},{:.3})",
                world.rod_snapshot(q0_rod).unwrap().q,
                world.rod_snapshot(q1_rod).unwrap().q
            );
            if expected < 4 {
                world.step_n(steps_per_cycle * (layout.cycles_per_state_step as u64));
            }
        }
    }

    #[test]
    fn sequential_4bit_accumulator_passes_drc_and_increments_physically_at_300k() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;
        let layout = synthesize_accumulator_4bit(MaterialPreset::DiamondNm, period).unwrap();

        let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
            .into_iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "4-bit accumulator failed mechanical DRC: {drc_errors:#?}"
        );

        let mut world = SimWorld::new(layout.spec, 42).unwrap();
        world.set_trace_recording(0, 1);

        let steps_per_step =
            (period * (layout.cycles_per_state_step as f64) / world.dt_reduced()).round() as u64;
        let offset = (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
        world.step_n(offset);

        // Verify 5 consecutive arithmetic increments: 0 -> 1 -> 2 -> 3 -> 4!
        for expected in 0..5u8 {
            let mut got = 0u8;
            for (bit, &(_, r, _)) in layout.state_rods.iter().enumerate().take(4) {
                let snap = world.rod_snapshot(r).unwrap();
                assert!(
                    snap.logic_level.is_some(),
                    "step {expected} bit {bit} indeterminate q={:.3}",
                    snap.q
                );
                if snap.logic_level == Some(true) {
                    got |= 1 << bit;
                }
            }
            assert_eq!(
                got, expected,
                "4-bit accumulator mismatch at step {expected}"
            );
            if expected < 4 {
                world.step_n(steps_per_step);
            }
        }
    }

    #[test]
    fn pdk1_rotary_counter_2bit_passes_drc_and_counts_in_both_regimes() {
        let period = 200.0;
        for material in [MaterialPreset::DiamondNm, MaterialPreset::PolymerMm] {
            let rules = Pdk0Rules::for_material(material);
            let layout = synthesize_counter_2bit_pdk1(material, period).unwrap();

            assert!(
                layout
                    .spec
                    .rods
                    .iter()
                    .all(|r| matches!(r.motion, steric_sim::MotionKind::ParallelCrank { .. })),
                "all PDK-1 counter links must use ParallelCrank rotary motion"
            );

            let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
                .into_iter()
                .filter(|i| i.severity == DrcSeverity::Error)
                .collect();
            assert!(
                drc_errors.is_empty(),
                "PDK-1 2-bit counter ({material:?}) failed DRC: {drc_errors:#?}"
            );

            let mut world = SimWorld::new(layout.spec, 2026).unwrap();
            world.set_trace_recording(0, 1);

            let q0_rod = layout.state_rods[0].1;
            let q1_rod = layout.state_rods[1].1;
            let steps_per_step = (period * (layout.cycles_per_state_step as f64)
                / world.dt_reduced())
            .round() as u64;
            let offset =
                (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
            world.step_n(offset);

            for (step, &expected) in [0u8, 1, 2, 3, 0].iter().enumerate() {
                let b0 = world.rod_snapshot(q0_rod).unwrap().logic_level;
                let b1 = world.rod_snapshot(q1_rod).unwrap().logic_level;
                let got = (u8::from(b1 == Some(true)) << 1) | u8::from(b0 == Some(true));
                assert_eq!(
                    (b0.is_some(), b1.is_some(), got),
                    (true, true, expected),
                    "PDK-1 2-bit counter ({material:?}) step {step}: expected {expected}, got b1={b1:?} b0={b0:?}"
                );
                if step < 4 {
                    world.step_n(steps_per_step);
                }
            }
        }
    }

    #[test]
    fn pdk1_rotary_4bit_accumulator_passes_drc_and_increments_at_300k() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;
        let layout = synthesize_accumulator_4bit_pdk1(MaterialPreset::DiamondNm, period).unwrap();

        let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
            .into_iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "PDK-1 4-bit accumulator failed mechanical DRC: {drc_errors:#?}"
        );

        let mut world = SimWorld::new(layout.spec, 77).unwrap();
        world.set_trace_recording(0, 1);

        let steps_per_step =
            (period * (layout.cycles_per_state_step as f64) / world.dt_reduced()).round() as u64;
        let offset = (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
        world.step_n(offset);

        // Verify 5 consecutive arithmetic increments: 0 -> 1 -> 2 -> 3 -> 4 on PDK-1 rotary bars!
        for expected in 0..5u8 {
            let mut got = 0u8;
            for (bit, &(_, r, _)) in layout.state_rods.iter().enumerate().take(4) {
                let snap = world.rod_snapshot(r).unwrap();
                assert!(
                    snap.logic_level.is_some(),
                    "PDK-1 step {expected} bit {bit} indeterminate q={:.3}",
                    snap.q
                );
                if snap.logic_level == Some(true) {
                    got |= 1 << bit;
                }
            }
            assert_eq!(
                got, expected,
                "PDK-1 4-bit accumulator mismatch at step {expected}"
            );
            if expected < 4 {
                world.step_n(steps_per_step);
            }
        }
    }

    #[test]
    fn ripple_adder_2bit_passes_drc_and_verifies_all_16_sums_physically() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;
        let layout = synthesize_2bit_adder(MaterialPreset::DiamondNm, period).unwrap();

        let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
            .into_iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "2-bit adder failed DRC: {drc_errors:#?}"
        );

        let rod_by_name = |pairs: &[(String, usize)], name: &str| {
            pairs.iter().find(|(n, _)| n == name).unwrap().1
        };
        let a0_r = rod_by_name(&layout.input_rods, "a0");
        let a1_r = rod_by_name(&layout.input_rods, "a1");
        let b0_r = rod_by_name(&layout.input_rods, "b0");
        let b1_r = rod_by_name(&layout.input_rods, "b1");
        let s0_r = rod_by_name(&layout.output_rods, "s0");
        let s1_r = rod_by_name(&layout.output_rods, "s1");
        let co_r = rod_by_name(&layout.output_rods, "cout");

        for av in 0..4u8 {
            for bv in 0..4u8 {
                let mut spec = layout.spec.clone();
                let bits = [
                    (a0_r, (av & 1) != 0),
                    (a1_r, (av & 2) != 0),
                    (b0_r, (bv & 1) != 0),
                    (b1_r, (bv & 2) != 0),
                ];
                for &(r, bit) in &bits {
                    let q = if bit { 1.0 } else { 0.0 };
                    spec.rods[r].initial_q = q;
                    for d in &mut spec.drives {
                        if d.rod == r {
                            d.constant_target = q;
                        }
                    }
                }

                let mut world = SimWorld::new(spec, 9001).unwrap();
                world.set_trace_recording(0, 1);
                let steps =
                    (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
                world.step_n(steps);

                let expected = av + bv;
                let got_s0 = world.rod_snapshot(s0_r).unwrap().logic_level;
                let got_s1 = world.rod_snapshot(s1_r).unwrap().logic_level;
                let got_co = world.rod_snapshot(co_r).unwrap().logic_level;

                assert_eq!(got_s0, Some((expected & 1) != 0), "{av}+{bv} s0 mismatch");
                assert_eq!(got_s1, Some((expected & 2) != 0), "{av}+{bv} s1 mismatch");
                assert_eq!(got_co, Some((expected & 4) != 0), "{av}+{bv} cout mismatch");
            }
        }
    }
}
