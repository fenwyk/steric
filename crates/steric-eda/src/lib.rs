//! `steric-eda`: Yosys JSON ingestion, phase-balanced steric synthesis, 3D Place & Route,
//! swept-AABB mechanical DRC, and watertight STL export.

pub mod drc;
pub mod export;
pub mod netlist;
pub mod pdk;
pub mod place_route;

pub use drc::{DrcIssue, DrcSeverity, LayoutStats, compute_layout_stats, run_full_drc};
pub use export::export_ascii_stl;
pub use netlist::{
    BalancedGraph, LockPolarity, LogicGate, LogicGateKind, Netlist, NetlistBuilder, NetlistError,
    StericCellKind, StericNode, build_full_adder_netlist, lower_and_balance, parse_yosys_json,
};
pub use pdk::Pdk0Rules;
pub use place_route::{SynthesizedLayout, place_and_route};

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
