//! `steric-eda`: Yosys JSON ingestion, phase-balanced steric synthesis, 3D Place & Route,
//! swept-AABB mechanical DRC, and watertight STL export.

pub mod autonomous_computer;
pub mod drc;
pub mod export;
pub mod gdsii;
pub mod janus;
pub mod memory;
pub mod mirror_pnr;
pub mod netlist;
pub mod pdk;
pub mod pendulum_asm;
pub mod place_route;
pub mod project;
pub mod report;
pub mod reversible_cpu;
pub mod reversible_synth;
pub mod sequential;
pub mod streaming_computer;
pub mod streaming_cpu;
pub mod verilog;

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub use autonomous_computer::run_autonomous_computer_forward_and_reverse_gpu;
pub use autonomous_computer::{
    AutonomousComputerLayout, AutonomousComputerOptions, AutonomousRunReport,
    run_autonomous_computer_forward_and_reverse, synthesize_autonomous_computer,
};
pub use drc::{
    DrcIssue, DrcSeverity, DualRailBalanceReport, LayoutStats, audit_dual_rail_balance,
    compute_layout_stats, run_full_drc, run_pdk2_mems_drc, run_pdk2_mems_drc_for_stack,
    run_reversible_drc,
};
pub use export::{
    AssemblyGuideStep, SplitPlateSummary, StlExportOptions, StlMeshAudit, audit_ascii_stl_mesh,
    build_assembly_guide, compute_split_plate_bom, export_ascii_stl, export_clearance_coupon_stl,
    export_printable_assembly_stl, export_split_plates_stl, format_assembly_guide_md,
};
pub use gdsii::{
    DATATYPE_DEFAULT, GDSII_DB_UNIT_M, GDSII_USER_UNIT_IN_DB, GDSII_VERSION_6, GdsiiAudit,
    GdsiiError, GdsiiExportOptions, GdsiiLayerStats, LAYER_BOND_PADS, LAYER_COMB_DRIVES,
    LAYER_DEVICE_SI, LAYER_FLEXURES, LAYER_METAL_BUS, LAYER_POLY2, LAYER_POLYMUMPS_ANCHOR1,
    LAYER_POLYMUMPS_DIMPLE, LAYER_POLYMUMPS_METAL, LAYER_POLYMUMPS_POLY0, LAYER_POLYMUMPS_POLY1,
    LAYER_POLYMUMPS_POLY2, LAYER_POLYMUMPS_VIA, LAYER_RELEASE_VIAS, PDK2_ALL_LAYERS,
    PDK2_MULTIPOLY_LAYERS, POLYMUMPS_ALL_LAYERS, POLYMUMPS_REQUIRED_LAYERS, Pdk2LayerMap,
    Pdk2OverlapAudit, Pdk2ProcessStack, audit_pdk2_2d_overlaps, decode_gds_real8, encode_gds_real8,
    export_klayout_drc, export_klayout_lyp, export_pdk2_gdsii, export_pdk2_svg_masks,
    parse_and_validate_gdsii,
};
pub use janus::{CompiledJanus, JANUS_TEMPLATES, JanusError, JanusTemplate, compile_janus};
pub use memory::{
    RevAlu16Op, RevSramLayout, RevSramOptions, RevSramPortLayout, build_rev_alu16_rev,
    build_rev_risc16_rev, eval_rev_risc16_step, synthesize_rev_risc16,
    synthesize_rev_risc16_with_sram, synthesize_rev_sram, synthesize_rev_sram_with_port,
};
pub use mirror_pnr::{
    MirrorClockMode, MirrorLayout, MirrorPnrOptions, RevCircuitAudit, TIER1_Z_OFFSET,
    place_and_route_mirror,
};
pub use netlist::{
    BalancedGraph, FlipFlop, LockPolarity, LogicGate, LogicGateKind, Netlist, NetlistBuilder,
    NetlistError, StericCellKind, StericNode, build_full_adder_netlist, lower_and_balance,
    parse_yosys_json,
};
pub use pdk::{Pdk0Rules, Pdk2MemsRules};
pub use pendulum_asm::{
    MAX_PENDULUM_PROGRAM_LEN, PENDULUM_TEMPLATES, PendulumAsmError, PendulumCoreControl,
    PendulumProgram, PendulumTemplate, assemble_pendulum, build_pendulum_program_core_rev,
    build_pendulum_programmable_core_rev, disassemble_pendulum_instr,
    run_pendulum_program_physical_step, synthesize_pendulum_program_core,
    synthesize_pendulum_programmable_core,
};
pub use place_route::{SynthesizedLayout, place_and_route};
pub use project::{
    PROJECT_SCHEMA_VERSION, ProjectCameraBookmark, ProjectError, ProjectSource, ProjectSourceKind,
    ProjectStorySlide, ProjectSweepCache, ProjectViewState, StericProjectBundle,
};
pub use report::{
    EngineeringPackageOptions, EngineeringReport, PresetAuditEntry, PresetAuditSummary,
    ReviewRenderSnapshots, audit_all_builtin_presets, encode_rgba8_png,
    format_engineering_report_md, generate_engineering_report, write_engineering_package,
};
pub use reversible_cpu::{
    PendulumInstr, PendulumState, RevAluOp, build_cuccaro_mod16_rev, build_pendulum_risc4_rev,
    build_rev_alu4_rev, run_rev_risc4_physical_step, synthesize_rev_alu4, synthesize_rev_risc4,
};
pub use reversible_synth::{
    MirrorTier, PebbleSchedule, RevGate, RevNetlist, RevNodeKind, RevStericGraph, RevStericNode,
    RevSynthError, WireRole, WireSpec, bennett_compile_netlist, build_cuccaro_adder_rev,
    build_fredkin_rev, lower_rev_netlist, parse_real_revlib,
};
pub use sequential::{
    SequentialGraph, SequentialLayout, SequentialPdk, build_accumulator_4bit_netlist,
    build_alu_cpu_4bit_netlist, build_counter_2bit_netlist, build_mini_risc_4bit_netlist,
    lower_and_balance_sequential, place_and_route_sequential, place_and_route_sequential_pdk1,
    place_and_route_sequential_with_pdk,
};
pub use streaming_computer::{
    StreamingComputerLayout, StreamingComputerOptions, StreamingControl, StreamingControlRods,
    StreamingProgramReport, run_streaming_computer_forward_and_reverse,
    synthesize_streaming_computer, synthesize_streaming_rev_risc16,
};
pub use streaming_cpu::{
    STREAMING_CPU_GATE_OPS_PER_CYCLE, STREAMING_CPU_STAGE_OPS_PER_CYCLE, STREAMING_CPU_STAGES,
    StreamingCpuLayout, StreamingCpuOptions, fibonacci_step_mod16, synthesize_streaming_rev_risc4,
};
pub use verilog::{
    CompiledVerilog, VERILOG_TEMPLATES, VerilogCompileError, VerilogCompileOptions,
    VerilogTemplate, compile_verilog_to_circuit, compile_verilog_to_netlist,
    extract_verilog_net_source_lines,
};

use steric_sim::{CircuitSpec, MaterialPreset};

/// Convenience entry point keeping M1 callers working while running the full `PDK-0` / `PDK-2` DRC suite.
#[must_use]
pub fn run_basic_drc(spec: &CircuitSpec) -> Vec<DrcIssue> {
    if spec.scale.length_m >= 1.0e-7 && spec.scale.length_m < 1.0e-4 {
        return run_pdk2_mems_drc(spec, Pdk2MemsRules::soi_2um());
    }
    let preset = if spec.scale.length_m < 1.0e-7 {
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

/// Synthesizes the 4-Bit 2-Register Mechanical Mini-RISC CPU (`R0`, `R1`, 4-bit CLA adder/subtractor)
/// targeting either `PDK-0` linear rods or `PDK-1` Merkle rotary 4-bar linkages.
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_mini_risc_4bit(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_mini_risc_4bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential_with_pdk(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
        pdk,
    ))
}

/// Synthesizes the 4-Bit Programmable Mechanical ALU + Accumulator CPU (`ADD`, `SUB`, `NOR`, `XOR`)
/// targeting either `PDK-0` linear rods or `PDK-1` Merkle rotary 4-bar linkages.
///
/// # Errors
/// Returns [`NetlistError`] if lowering fails.
pub fn synthesize_alu_cpu_4bit(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<SequentialLayout, NetlistError> {
    let nl = build_alu_cpu_4bit_netlist();
    let graph = lower_and_balance_sequential(&nl)?;
    Ok(place_and_route_sequential_with_pdk(
        &graph,
        Pdk0Rules::for_material(material),
        period_reduced,
        pdk,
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

/// Synthesizes the native bijective **4-Bit Cuccaro Reversible Adder** (`1` ancilla bit, `0`
/// garbage bits) onto a 2-Tier 3D Mirror fabric (`z = 0.0 / 0.52` Forward `MAJ` Tier 0,
/// vertical Z-coupler pins at `z = 1.06`, `z = 1.60 / 2.12` Mirror `UMA` Tier 1).
///
/// # Errors
/// Returns [`RevSynthError`] only if internal graph lowering fails.
pub fn synthesize_cuccaro_adder_4bit(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_cuccaro_adder_rev(4);
    let graph = lower_rev_netlist(&rev)?;
    let options = match pdk {
        SequentialPdk::Pdk0Linear => MirrorPnrOptions::retractile_pdk0(period_reduced),
        SequentialPdk::Pdk1Rotary => MirrorPnrOptions::retractile_pdk1(period_reduced),
    };
    Ok(place_and_route_mirror(
        &graph,
        Pdk0Rules::for_material(material),
        options,
    ))
}

/// Synthesizes any combinational [`Netlist`] (e.g. from Yosys JSON) into a zero-garbage 2-Tier 3D
/// Mirror reversible circuit via Automated Bennett Compute–Copy–Uncompute.
///
/// # Errors
/// Returns [`RevSynthError`] if the netlist is sequential, cyclic, or undriven.
pub fn synthesize_bennett_reversible(
    netlist: &Netlist,
    schedule: PebbleSchedule,
    material: MaterialPreset,
    options: MirrorPnrOptions,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = bennett_compile_netlist(netlist, schedule)?;
    let graph = lower_rev_netlist(&rev)?;
    Ok(place_and_route_mirror(
        &graph,
        Pdk0Rules::for_material(material),
        options,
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
        let bare = export_ascii_stl(&layout.spec, None, 3.0, false);
        assert!(bare.starts_with("solid full_adder_1bit"));
        assert!(bare.trim_end().ends_with("endsolid full_adder_1bit"));
        let expected_bare = (layout.spec.rods.len() + layout.spec.knobs.len()) * 12;
        assert_eq!(bare.matches("facet normal").count(), expected_bare);

        let full_pdk0 = export_ascii_stl(&layout.spec, None, 3.0, true);
        assert!(!full_pdk0.contains("NaN"));
        assert!(full_pdk0.matches("facet normal").count() > expected_bare + 500);

        // Verify PDK-1 rotary printable assembly export includes cylindrical pins,
        // oriented crank arms, perimeter carrier frame, and 4-phase side camshaft.
        let pdk1 = synthesize_counter_2bit_pdk1(MaterialPreset::PolymerMm, 200.0).unwrap();
        let stl_pdk1 = export_printable_assembly_stl(
            &pdk1.spec,
            None,
            StlExportOptions {
                mm_per_stroke: 3.0,
                include_guides: true,
                include_carrier_frame: true,
                include_camshaft_clock: true,
                clearance_mm: 0.25,
                cylinder_sides: 16,
                ..StlExportOptions::default()
            },
        );
        assert!(stl_pdk1.starts_with("solid counter_2bit_pdk1"));
        assert!(stl_pdk1.trim_end().ends_with("endsolid counter_2bit_pdk1"));
        assert!(!stl_pdk1.contains("NaN"));
        let pdk1_facets = stl_pdk1.matches("facet normal").count();
        assert!(
            pdk1_facets > 5000,
            "expected rich printable PDK-1 assembly (>5000 tris), got {pdk1_facets}"
        );

        // Verify --split-plates flat-on-z=0 bed exporter produces all 5 distinct Desktop Fab plates.
        let plates = export_split_plates_stl(&pdk1.spec, StlExportOptions::default());
        assert_eq!(plates.len(), 5);
        for name in [
            "plate_frame.stl",
            "plate_rods.stl",
            "plate_cranks_pins.stl",
            "plate_camshaft.stl",
            "plate_clearance_coupon.stl",
        ] {
            let stl = plates.get(name).expect("missing split plate");
            assert!(stl.starts_with("solid "), "{name} missing solid header");
            assert!(!stl.contains("NaN"), "{name} contains NaN");
            let audit = audit_ascii_stl_mesh(stl);
            assert!(
                audit.is_watertight_manifold(),
                "PDK-1 split plate {name} failed watertight manifold audit: {audit:#?}"
            );
            assert!(audit.triangle_count >= 48, "{name} too few facets");
        }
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
    fn alu_cpu_4bit_executes_add_sub_xor_nor_program_on_pdk0_and_pdk1_at_300k() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;

        // Multi-instruction program: (op1, op0, imm, expected_acc_after)
        // Start ACC = 0
        // 1) ADD 5  ->  5 (0101)
        // 2) ADD 6  -> 11 (1011)
        // 3) SUB 4  ->  7 (0111)
        // 4) XOR 10 -> 13 (1101)
        // 5) NOR 1  ->  2 (0010)
        let program: [(u8, u8, u8); 5] = [
            (0b00, 5, 5),
            (0b00, 6, 11),
            (0b01, 4, 7),
            (0b11, 10, 13),
            (0b10, 1, 2),
        ];

        let set_instr_spec = |layout: &mut SequentialLayout, op: u8, imm: u8| {
            layout.set_input_in_spec("op0", (op & 1) != 0);
            layout.set_input_in_spec("op1", (op & 2) != 0);
            layout.set_input_in_spec("imm0", (imm & 1) != 0);
            layout.set_input_in_spec("imm1", (imm & 2) != 0);
            layout.set_input_in_spec("imm2", (imm & 4) != 0);
            layout.set_input_in_spec("imm3", (imm & 8) != 0);
        };
        let set_instr_live = |layout: &SequentialLayout, world: &mut SimWorld, op: u8, imm: u8| {
            layout.set_input_live(world, "op0", (op & 1) != 0);
            layout.set_input_live(world, "op1", (op & 2) != 0);
            layout.set_input_live(world, "imm0", (imm & 1) != 0);
            layout.set_input_live(world, "imm1", (imm & 2) != 0);
            layout.set_input_live(world, "imm2", (imm & 4) != 0);
            layout.set_input_live(world, "imm3", (imm & 8) != 0);
        };
        let read_acc = |layout: &SequentialLayout, world: &SimWorld| -> u8 {
            let mut val = 0u8;
            for (bit, &(_, r, _)) in layout.state_rods.iter().enumerate().take(4) {
                let snap = world.rod_snapshot(r).unwrap();
                assert!(
                    snap.logic_level.is_some(),
                    "ALU bit {bit} indeterminate q={:.3}",
                    snap.q
                );
                if snap.logic_level == Some(true) {
                    val |= 1 << bit;
                }
            }
            val
        };

        for pdk in [SequentialPdk::Pdk0Linear, SequentialPdk::Pdk1Rotary] {
            let mut layout =
                synthesize_alu_cpu_4bit(MaterialPreset::DiamondNm, period, pdk).unwrap();

            let drc_errors: Vec<_> = run_full_drc(&layout.spec, rules)
                .into_iter()
                .filter(|i| i.severity == DrcSeverity::Error)
                .collect();
            assert!(
                drc_errors.is_empty(),
                "4-bit ALU CPU ({pdk:?}) failed mechanical DRC: {drc_errors:#?}"
            );

            // Load Instruction 0 (ADD 5) before launching SimWorld.
            set_instr_spec(&mut layout, program[0].0, program[0].1);

            let mut world = SimWorld::new(layout.spec.clone(), 2026).unwrap();
            world.set_trace_recording(0, 1);

            let dt = world.dt_reduced();
            let k_cycles = layout.cycles_per_state_step as f64;
            let step_to_cycle = |world: &mut SimWorld, target_cycles: f64| {
                let target_t = target_cycles * period;
                let rem = (target_t - world.time_reduced()).max(0.0);
                let n = (rem / dt).round() as u64;
                world.step_n(n);
            };

            // Verify initial ACC = 0 at cycle 0.37.
            step_to_cycle(&mut world, layout.sample_cycle_fraction);
            assert_eq!(read_acc(&layout, &world), 0, "({pdk:?}) initial ACC != 0");

            // Execute all 5 instructions sequentially in physical 300 K simulation!
            for (idx, &(_, _, expected_acc)) in program.iter().enumerate() {
                let finish_cycle = ((idx + 1) as f64) * k_cycles;
                // Switch Level-0 opcode/immediate for the NEXT instruction right before Phase 0
                // latches `expected_acc` (at `finish_cycle - 0.10`, when Phase 1 is at rest = 0).
                if let Some(&(next_op, next_imm, _)) = program.get(idx + 1) {
                    step_to_cycle(&mut world, finish_cycle - 0.10);
                    set_instr_live(&layout, &mut world, next_op, next_imm);
                }
                step_to_cycle(&mut world, finish_cycle + layout.sample_cycle_fraction);
                let got = read_acc(&layout, &world);
                assert_eq!(
                    got, expected_acc,
                    "4-bit ALU CPU ({pdk:?}) instruction #{idx} failed: expected ACC={expected_acc}, got {got}"
                );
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

    #[test]
    fn reversible_fredkin_and_bennett_counter_pass_full_drc() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let fredkin = steric_sim::build_reversible_fredkin_gate(
            MaterialPreset::DiamondNm,
            [true, true, false],
            240.0,
        );
        let f_drc = run_full_drc(&fredkin, rules);
        assert!(
            f_drc.is_empty(),
            "Reversible Fredkin gate failed DRC: {f_drc:#?}"
        );

        let bennett = steric_sim::build_bennett_reversible_counter_step(
            MaterialPreset::DiamondNm,
            [true, false],
            240.0,
        );
        let b_drc = run_full_drc(&bennett, rules);
        assert!(
            b_drc.is_empty(),
            "Bennett reversible counter step failed DRC: {b_drc:#?}"
        );
    }

    #[test]
    fn mini_risc_4bit_computes_fibonacci_sequence_on_pdk1_at_300k() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 200.0;
        let mut layout =
            synthesize_mini_risc_4bit(MaterialPreset::DiamondNm, period, SequentialPdk::Pdk1Rotary)
                .unwrap();

        let drc = run_full_drc(&layout.spec, rules);
        assert!(
            drc.is_empty(),
            "Mini-RISC 4-bit CPU failed mechanical DRC: {drc:#?}"
        );

        // Program: alternate `dst = 0, 1, 0, 1, 0, 1` with `op0 = 0 (ADD), use_imm = 0`
        // to compute Fibonacci: (0,1) -> (1,1) -> (1,2) -> (3,2) -> (3,5) -> (8,5) -> (8,13)!
        let fib_steps: [(bool, u8, u8); 6] = [
            (false, 1, 1),
            (true, 1, 2),
            (false, 3, 2),
            (true, 3, 5),
            (false, 8, 5),
            (true, 8, 13),
        ];

        layout.set_input_in_spec("dst", fib_steps[0].0);
        layout.set_input_in_spec("op0", false);
        layout.set_input_in_spec("use_imm", false);

        let mut world = SimWorld::new(layout.spec.clone(), 2026).unwrap();
        world.set_trace_recording(0, 1);

        let dt = world.dt_reduced();
        let k_cycles = layout.cycles_per_state_step as f64;
        let step_to_cycle = |world: &mut SimWorld, target_cycles: f64| {
            let target_t = target_cycles * period;
            let rem = (target_t - world.time_reduced()).max(0.0);
            let n = (rem / dt).round() as u64;
            world.step_n(n);
        };

        let read_regs = |layout: &SequentialLayout, world: &SimWorld| -> (u8, u8) {
            let mut r0_val = 0u8;
            let mut r1_val = 0u8;
            for (name, rod, _) in &layout.state_rods {
                let snap = world.rod_snapshot(*rod).unwrap();
                assert!(
                    snap.logic_level.is_some(),
                    "Mini-RISC reg '{name}' indeterminate q={:.3}",
                    snap.q
                );
                if snap.logic_level == Some(true) {
                    if let Some(bit_s) = name.strip_prefix("r0_")
                        && let Ok(bit) = bit_s.parse::<u8>()
                    {
                        r0_val |= 1 << bit;
                    } else if let Some(bit_s) = name.strip_prefix("r1_")
                        && let Ok(bit) = bit_s.parse::<u8>()
                    {
                        r1_val |= 1 << bit;
                    }
                }
            }
            (r0_val, r1_val)
        };

        // Check reset state (R0=0, R1=1).
        step_to_cycle(&mut world, layout.sample_cycle_fraction);
        assert_eq!(read_regs(&layout, &world), (0, 1));

        for (idx, &(_, exp_r0, exp_r1)) in fib_steps.iter().enumerate() {
            let finish_cycle = ((idx + 1) as f64) * k_cycles;
            if let Some(&(next_dst, _, _)) = fib_steps.get(idx + 1) {
                step_to_cycle(&mut world, finish_cycle - 0.10);
                layout.set_input_live(&mut world, "dst", next_dst);
            }
            step_to_cycle(&mut world, finish_cycle + layout.sample_cycle_fraction);
            let got = read_regs(&layout, &world);
            assert_eq!(
                got,
                (exp_r0, exp_r1),
                "Mini-RISC Fibonacci step #{idx} mismatch: expected ({exp_r0}, {exp_r1}), got {got:?}"
            );
        }
    }

    /// Real 4-bit combinational Yosys JSON block (`y0 = a0^b0`, `y1 = a1^b1`, `y2 = a2&b2`, `y3 = (a3|b3)^a0`).
    const YOSYS_4BIT_COMB_JSON: &str = r#"{
        "modules": {
            "comb4": {
                "attributes": { "top": "00000000000000000000000000000001" },
                "ports": {
                    "a0": { "direction": "input", "bits": [2] },
                    "a1": { "direction": "input", "bits": [3] },
                    "a2": { "direction": "input", "bits": [4] },
                    "a3": { "direction": "input", "bits": [5] },
                    "b0": { "direction": "input", "bits": [6] },
                    "b1": { "direction": "input", "bits": [7] },
                    "b2": { "direction": "input", "bits": [8] },
                    "b3": { "direction": "input", "bits": [9] },
                    "y0": { "direction": "output", "bits": [10] },
                    "y1": { "direction": "output", "bits": [11] },
                    "y2": { "direction": "output", "bits": [12] },
                    "y3": { "direction": "output", "bits": [13] }
                },
                "cells": {
                    "$g0": { "type": "$_XOR_", "connections": { "A": [2], "B": [6], "Y": [10] } },
                    "$g1": { "type": "$_XOR_", "connections": { "A": [3], "B": [7], "Y": [11] } },
                    "$g2": { "type": "$_AND_", "connections": { "A": [4], "B": [8], "Y": [12] } },
                    "$g3": { "type": "$_OR_",  "connections": { "A": [5], "B": [9], "Y": [14] } },
                    "$g4": { "type": "$_XOR_", "connections": { "A": [14], "B": [2], "Y": [13] } }
                }
            }
        }
    }"#;

    #[test]
    fn r3_gate_cuccaro_4bit_reversible_adder_3d_mirror_drc_clean_and_sub_kt() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);

        // 1. Verify ZERO DRC errors AND ZERO DRC warnings on BOTH PDK-0 and PDK-1 2-tier 3D mirror!
        for pdk in [SequentialPdk::Pdk0Linear, SequentialPdk::Pdk1Rotary] {
            let layout =
                synthesize_cuccaro_adder_4bit(MaterialPreset::DiamondNm, 2400.0, pdk).unwrap();
            assert!(layout.audit.tier0_rod_count > 0);
            assert!(layout.audit.z_coupler_count > 0);
            assert!(layout.audit.tier1_rod_count > 0);
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "Cuccaro 4-bit ({pdk:?}) failed R3 reversible DRC (expected 0 errors & 0 warnings): {issues:#?}"
            );
        }

        // 2. Simulate representative 4-bit additions (including full carry chain 15+1=16 & 9+7=16) at 300 K!
        let cases = [(5u8, 3u8), (9u8, 7u8), (15u8, 1u8), (11u8, 6u8)];
        let period_300k = 2400.0;
        for (a, b) in cases {
            let mut layout = synthesize_cuccaro_adder_4bit(
                MaterialPreset::DiamondNm,
                period_300k,
                SequentialPdk::Pdk0Linear,
            )
            .unwrap();
            for bit in 0..4 {
                assert!(layout.set_input_in_spec(&format!("a{bit}"), ((a >> bit) & 1) == 1));
                assert!(layout.set_input_in_spec(&format!("b{bit}"), ((b >> bit) & 1) == 1));
            }
            let mut world = SimWorld::new(layout.spec.clone(), 2026).unwrap();
            world.set_trace_recording(0, 1);

            let half_steps = (0.50 * period_300k / world.dt_reduced()).round() as u64;
            world.step_n(half_steps);

            // Check 5-bit exact sum (b[3:0] + cout) AND logical ancilla uncomputation at peak hold!
            let mut got_sum = 0u8;
            for bit in 0..4 {
                let v = layout
                    .read_output(&world, &format!("b{bit}"))
                    .expect("decoded sum bit");
                if v {
                    got_sum |= 1 << bit;
                }
            }
            if layout.read_output(&world, "cout").expect("decoded cout") {
                got_sum |= 1 << 4;
            }
            assert_eq!(got_sum, a + b, "Cuccaro 300 K sum mismatch for {a} + {b}");
            let mid_anc = layout.max_ancilla_pos_q(&world);
            assert!(
                mid_anc < 0.05,
                "Cuccaro ancilla positive rail did not uncompute (< 0.05) at hold: {mid_anc:.4}"
            );

            // Complete second half-cycle retraction: every non-input rod returns to q < 0.05!
            world.step_n(half_steps);
            let end_q = layout.max_non_input_q(&world);
            assert!(
                end_q < 0.05,
                "Cuccaro non-input rods did not retract (< 0.05) at end-of-cycle: {end_q:.4}"
            );
        }

        // 3. Measure adiabatic dissipation per gate-op (< 0.50 kT / gate-op) with 30 kT modulated detents!
        //    (46 retractile phases -> 94 slots -> T_rise ≈ 213 ps at 50 MHz diamondoid clock.)
        let slow_period = 20_000.0;
        let mut slow_layout = synthesize_cuccaro_adder_4bit(
            MaterialPreset::DiamondNm,
            slow_period,
            SequentialPdk::Pdk0Linear,
        )
        .unwrap();
        for bit in 0..4 {
            slow_layout.set_input_in_spec(&format!("a{bit}"), ((11u8 >> bit) & 1) == 1);
            slow_layout.set_input_in_spec(&format!("b{bit}"), ((6u8 >> bit) & 1) == 1);
        }
        slow_layout.spec.regime = steric_sim::Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut slow_world = SimWorld::new(slow_layout.spec.clone(), 7).unwrap();
        slow_world.set_trace_recording(0, 1);
        let full_steps = (slow_period / slow_world.dt_reduced()).round() as u64;
        slow_world.step_n(full_steps);

        let total_kt = slow_world
            .scale()
            .energy_in_kt(slow_world.energy().cumulative_dissipation, 300.0);
        let kt_per_gate = total_kt / (slow_layout.gate_count as f64);
        let residual = slow_world.energy().first_law_residual().abs();
        assert!(
            residual < 1.0e-4,
            "Cuccaro 4-bit First-Law residual {residual:.3e} >= 1e-4"
        );
        assert!(
            kt_per_gate < 0.50,
            "Cuccaro 4-bit dissipation {kt_per_gate:.4} kT/gate-op >= 0.50 (total {total_kt:.2} kT across {} gates)",
            slow_layout.gate_count
        );
    }

    #[test]
    fn r3_gate_yosys_4bit_combinational_bennett_linear_and_logspace_drc_clean_and_sub_kt() {
        let nl = parse_yosys_json(YOSYS_4BIT_COMB_JSON, None).unwrap();
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);

        for sched in [
            PebbleSchedule::Linear,
            PebbleSchedule::LogSpace { checkpoints: 2 },
        ] {
            let period_300k = 1600.0;
            let mut layout = synthesize_bennett_reversible(
                &nl,
                sched,
                MaterialPreset::DiamondNm,
                MirrorPnrOptions::retractile_pdk0(period_300k),
            )
            .unwrap();

            // 1. 0 DRC errors AND 0 DRC warnings!
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "Bennett Yosys 4-bit ({sched:?}) failed R3 DRC: {issues:#?}"
            );

            // 2. Simulate at 300 K: a = 0b1101 (13), b = 0b0111 (7)
            //    y0 = 1^1 = 0, y1 = 0^1 = 1, y2 = 1&1 = 1, y3 = (1|0)^1 = 0
            let a = [true, false, true, true];
            let b = [true, true, true, false];
            for i in 0..4 {
                assert!(layout.set_input_in_spec(&format!("a{i}"), a[i]));
                assert!(layout.set_input_in_spec(&format!("b{i}"), b[i]));
            }
            let mut world = SimWorld::new(layout.spec.clone(), 42).unwrap();
            world.set_trace_recording(0, 1);

            let half_steps = (0.50 * period_300k / world.dt_reduced()).round() as u64;
            world.step_n(half_steps);

            assert_eq!(layout.read_output(&world, "y0"), Some(a[0] ^ b[0]));
            assert_eq!(layout.read_output(&world, "y1"), Some(a[1] ^ b[1]));
            assert_eq!(layout.read_output(&world, "y2"), Some(a[2] && b[2]));
            assert_eq!(
                layout.read_output(&world, "y3"),
                Some((a[3] || b[3]) ^ a[0])
            );

            // Every ancilla uncomputed (< 0.05) at mid-cycle hold AND end-of-cycle!
            let mid_anc = layout.max_ancilla_pos_q(&world);
            assert!(
                mid_anc < 0.05,
                "Bennett ({sched:?}) ancilla not uncomputed at hold: {mid_anc:.4}"
            );
            world.step_n(half_steps);
            let end_q = layout.max_non_input_q(&world);
            assert!(
                end_q < 0.08,
                "Bennett ({sched:?}) rods did not retract at end-of-cycle: {end_q:.4}"
            );
        }

        // 3. Adiabatic sub-Landauer check (< 0.50 kT/gate-op) on Yosys 4-bit Bennett block.
        let slow_period = 10_000.0;
        let mut slow_layout = synthesize_bennett_reversible(
            &nl,
            PebbleSchedule::Linear,
            MaterialPreset::DiamondNm,
            MirrorPnrOptions::retractile_pdk0(slow_period),
        )
        .unwrap();
        slow_layout.set_input_in_spec("a0", true);
        slow_layout.set_input_in_spec("b1", true);
        slow_layout.set_input_in_spec("a2", true);
        slow_layout.set_input_in_spec("b2", true);
        slow_layout.spec.regime = steric_sim::Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut slow_world = SimWorld::new(slow_layout.spec.clone(), 7).unwrap();
        slow_world.set_trace_recording(0, 1);
        let full_steps = (slow_period / slow_world.dt_reduced()).round() as u64;
        slow_world.step_n(full_steps);

        let total_kt = slow_world
            .scale()
            .energy_in_kt(slow_world.energy().cumulative_dissipation, 300.0);
        let kt_per_gate = total_kt / (slow_layout.gate_count as f64);
        assert!(
            kt_per_gate < 0.50,
            "Bennett Yosys 4-bit dissipation {kt_per_gate:.4} kT/gate-op >= 0.50"
        );

        // 4. Negative DRC test: verify static uncompute check catches an orphaned ancilla!
        let broken = RevNetlist {
            name: "broken_ancilla".to_owned(),
            wires: vec![
                WireSpec {
                    name: "x".to_owned(),
                    role: WireRole::Input,
                    initial_value: false,
                },
                WireSpec {
                    name: "anc".to_owned(),
                    role: WireRole::Ancilla,
                    initial_value: false,
                },
            ],
            gates: vec![RevGate::Cnot {
                control: 0,
                target: 1,
            }],
            split_index: 1,
        };
        let broken_graph = lower_rev_netlist(&broken).unwrap();
        let broken_layout = place_and_route_mirror(
            &broken_graph,
            rules,
            MirrorPnrOptions::retractile_pdk0(400.0),
        );
        let broken_issues = run_reversible_drc(&broken_layout.spec, rules, &broken_layout.audit);
        assert!(
            broken_issues
                .iter()
                .any(|i| i.severity == DrcSeverity::Error && i.rule == "unbalanced-ancilla"),
            "expected static 'unbalanced-ancilla' DRC error on orphaned ancilla"
        );
    }

    /// Phase 3 P3-D Gate: `PDK-2` monolithic SOI silicon MEMS flexure (`~2 um` stroke, MHz comb-drive
    /// resonant clock) reversible adder & shift register pass `Pdk2MemsRules` DRC cleanly (`0` errors,
    /// `0` warnings) and simulate with exact First-Law energy closure (`< 1e-3`), while negative
    /// tests verify sliding-guide, rotary-pin, and flexure-geometry violations are rejected.
    #[test]
    fn p3d_gate_pdk2_silicon_mems_adder_and_shift_register_pass_drc_and_mhz_resonant_first_law() {
        use steric_sim::pdk0::build_shift_register_4bit;
        use steric_sim::{Axis, ClockDriveMode, GuideSpec, MotionKind, Regime};

        let mems_rules = Pdk2MemsRules::soi_2um();

        // 1. PDK-2 Silicon MEMS 4-bit shift register: 0 DRC errors/warnings + bit circulation + First-Law.
        let sr_init = [true, false, true, true];
        let sr_period = 200.0; // 200 us cycle (5 kHz shift / MHz carrier ticks)
        let sr_spec =
            build_shift_register_4bit(MaterialPreset::SiliconMemsUm, sr_init, sr_period, 0.0);
        let sr_drc = run_pdk2_mems_drc(&sr_spec, mems_rules);
        assert!(
            sr_drc.is_empty(),
            "PDK-2 MEMS shift register failed DRC: {sr_drc:#?}"
        );
        let mut sr_world = SimWorld::new(sr_spec, 2026).unwrap();
        sr_world.set_trace_recording(0, 1);
        let sr_steps = (sr_period / sr_world.dt_reduced()).round() as u64;
        let sr_off = (0.37 * sr_period / sr_world.dt_reduced()).round() as u64;
        sr_world.step_n(sr_off + sr_steps);
        for cell in 0..4 {
            let expected = sr_init[(cell + 3) % 4];
            let snap = sr_world.rod_snapshot(cell * 4).unwrap();
            assert_eq!(
                snap.logic_level,
                Some(expected),
                "PDK-2 MEMS shift register cell {cell} mismatch: q={:.3}",
                snap.q
            );
        }
        let sr_e = sr_world.energy();
        let sr_rel = sr_e.first_law_residual().abs() / sr_e.initial_mechanical.abs().max(1.0);
        assert!(
            sr_rel < 1.0e-3,
            "PDK-2 MEMS shift register First-Law residual {sr_rel:.3e}"
        );

        // 2. PDK-2 Silicon MEMS 1-bit Cuccaro Reversible Adder under coupled MHz-band resonant comb drive!
        let cuccaro_rev = build_cuccaro_adder_rev(1);
        let cuccaro_graph = lower_rev_netlist(&cuccaro_rev).unwrap();
        let adder_period = 1_200.0;
        let mut adder = place_and_route_mirror(
            &cuccaro_graph,
            mems_rules.base,
            MirrorPnrOptions::retractile_pdk0(adder_period),
        );
        let scale = adder.spec.scale;
        adder.spec.clock =
            adder
                .spec
                .clock
                .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                    scale,
                    1.0e8,
                    500.0,
                    adder_period,
                    200.0,
                ));

        let adder_mems_drc = run_pdk2_mems_drc(&adder.spec, mems_rules);
        let adder_rev_drc = run_reversible_drc(&adder.spec, mems_rules.base, &adder.audit);
        assert!(
            adder_mems_drc.is_empty(),
            "PDK-2 MEMS Cuccaro adder failed PDK-2 DRC: {adder_mems_drc:#?}"
        );
        assert!(
            adder_rev_drc.is_empty(),
            "PDK-2 MEMS Cuccaro adder failed reversible DRC: {adder_rev_drc:#?}"
        );

        // Drive A=1, B=1 -> Sum=0 (b0), Cout=1 (cout) with clean ancilla uncompute & First-Law closure!
        assert!(adder.set_input_in_spec("a0", true));
        assert!(adder.set_input_in_spec("b0", true));
        let mut adder_world = SimWorld::new(adder.spec.clone(), 42).unwrap();
        adder_world.set_trace_recording(0, 1);
        let half_steps = (0.50 * adder_period / adder_world.dt_reduced()).round() as u64;
        adder_world.step_n(half_steps);

        assert_eq!(adder.read_output(&adder_world, "b0"), Some(false));
        assert_eq!(adder.read_output(&adder_world, "cout"), Some(true));
        let mid_anc = adder.max_ancilla_pos_q(&adder_world);
        assert!(
            mid_anc < 0.05,
            "PDK-2 MEMS Cuccaro ancilla did not uncompute (< 0.05): {mid_anc:.4}"
        );

        // Complete the full resonant cycle and verify First-Law energy closure + flexure potential!
        adder_world.step_n(half_steps);
        let end_q = adder.max_non_input_q(&adder_world);
        assert!(
            end_q < 0.05,
            "PDK-2 MEMS Cuccaro rods did not retract (< 0.05): {end_q:.4}"
        );
        let ae = adder_world.energy();
        assert!(
            ae.u_axial > 0.0,
            "expected elastic flexure energy in u_axial"
        );
        let a_rel = ae.first_law_residual().abs() / ae.initial_mechanical.abs().max(1.0);
        assert!(
            a_rel < 1.0e-3,
            "PDK-2 MEMS Cuccaro First-Law residual {a_rel:.3e}"
        );

        // 3. Negative PDK-2 DRC checks: sliding guide, rotary pin, and undersized/stubby flexure.
        let mut bad_spec = adder.spec;
        bad_spec.guides.push(GuideSpec {
            center: [0.0, 0.0, -0.3],
            size: [2.0, 0.5, 0.1],
        });
        bad_spec.rods[0].motion = MotionKind::Rotary {
            pivot: [0.0, 0.0, 0.0],
            axis: Axis::Z,
            angle_start_rad: 0.0,
            angle_sweep_rad: 0.5,
        };
        bad_spec.regime = Regime::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 2.0e-9,
            flexure_stiffness_npm: 0.12,
            flexure_rest_stroke: 0.5,
            flexure_beam_width_um: 0.10,
            flexure_beam_length_um: 1.0,
        };
        let bad_drc = run_pdk2_mems_drc(&bad_spec, mems_rules);
        for expected_rule in [
            "mems-sliding-guide-forbidden",
            "mems-rotary-pin-forbidden",
            "mems-flexure-width",
            "mems-flexure-aspect-ratio",
        ] {
            assert!(
                bad_drc
                    .iter()
                    .any(|i| i.severity == DrcSeverity::Error && i.rule == expected_rule),
                "expected PDK-2 DRC rule '{expected_rule}' in {bad_drc:#?}"
            );
        }
    }
}
