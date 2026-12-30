//! Integration tests verifying `steric-eda` against real external EDA conventions:
//! Yosys fine-cell & constant/init JSON semantics, live `yosys` RTL synthesis (when installed),
//! MEMSCAP PolyMUMPs foundry GDSII + KLayout `.lyp`/`.drc` output, and flat-bed STL printability.

use std::process::Command;

use steric_eda::{
    GdsiiExportOptions, MirrorPnrOptions, POLYMUMPS_ALL_LAYERS, Pdk0Rules, Pdk2MemsRules,
    Pdk2ProcessStack, PebbleSchedule, StlExportOptions, VerilogCompileOptions,
    audit_ascii_stl_mesh, audit_pdk2_2d_overlaps, bennett_compile_netlist,
    build_full_adder_netlist, compile_verilog_to_circuit, export_klayout_drc, export_klayout_lyp,
    export_pdk2_gdsii, export_split_plates_stl, lower_and_balance, lower_and_balance_sequential,
    lower_rev_netlist, parse_and_validate_gdsii, parse_yosys_json, place_and_route,
    place_and_route_mirror, place_and_route_sequential, run_full_drc,
};
use steric_sim::{MaterialPreset, SimWorld};

#[test]
fn parse_yosys_json_supports_sdff_dffe_mux_ornot_constants_and_netname_init() {
    let json = r#"{
      "modules": {
        "hardened_rtl": {
          "attributes": { "top": "00000000000000000000000000000001" },
          "ports": {
            "clk": { "direction": "input", "bits": [2] },
            "rst": { "direction": "input", "bits": [3] },
            "en":  { "direction": "input", "bits": [4] },
            "sel": { "direction": "input", "bits": [5] },
            "q":   { "direction": "output", "bits": [6, 7, "1", "0"] }
          },
          "cells": {
            "c_ornot": { "type": "$_ORNOT_", "connections": { "A": [6], "B": [7], "Y": [8] } },
            "c_mux":   { "type": "$_MUX_", "connections": { "A": [8], "B": ["1"], "S": [5], "Y": [9] } },
            "c_sdff":  { "type": "$_SDFF_PP0_", "connections": { "C": [2], "D": [9], "R": [3], "Q": [6] } },
            "c_dffe":  { "type": "$_DFFE_PP_", "connections": { "C": [2], "D": [6], "E": [4], "Q": [7] } }
          },
          "netnames": {
            "q_reg": { "bits": [6, 7], "attributes": { "init": "10" } }
          }
        }
      }
    }"#;

    let nl = parse_yosys_json(json, None).expect("parse hardened Yosys JSON");
    assert_eq!(nl.name, "hardened_rtl");
    assert_eq!(nl.flip_flops.len(), 2);
    // `bits: [6, 7]` with MSB-first `init: "10"` => bit 6 = false, bit 7 = true.
    let ff6 = nl.flip_flops.iter().find(|f| f.name == "c_sdff").unwrap();
    let ff7 = nl.flip_flops.iter().find(|f| f.name == "c_dffe").unwrap();
    assert!(!ff6.initial_value, "LSB bit 6 must decode init='0'");
    assert!(ff7.initial_value, "MSB bit 7 must decode init='1'");
    assert_eq!(
        nl.outputs.len(),
        4,
        "constant output bits must be preserved"
    );

    let seq = lower_and_balance_sequential(&nl).expect("lower sequential hardened netlist");
    let layout = place_and_route_sequential(
        &seq,
        Pdk0Rules::for_material(MaterialPreset::DiamondNm),
        160.0,
    );
    let drc = run_full_drc(
        &layout.spec,
        Pdk0Rules::for_material(MaterialPreset::DiamondNm),
    );
    assert!(drc.is_empty(), "expected 0 DRC errors, got: {drc:#?}");
}

#[test]
fn live_yosys_synthesizes_examples_and_passes_physics_truth_table() {
    let has_yosys = Command::new("yosys")
        .arg("-V")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_yosys {
        return;
    }

    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    // 1. Verify all 3 shipped Verilog examples through live Yosys 0.7x.
    for file in ["full_adder.v", "counter_2bit.v", "alu_cpu_4bit.v"] {
        let v_path = repo_root.join("examples/verilog").join(file);
        let json_path =
            std::env::temp_dir().join(format!("steric_live_it_{}_{file}.json", std::process::id()));
        let script = format!(
            "read_verilog {}; synth -flatten -auto-top; dfflegalize -cell $_DFF_P_ 01; abc -g NOR,AND,OR,XOR,NAND,XNOR,ANDNOT; opt_clean -purge; write_json {}",
            v_path.display(),
            json_path.display()
        );
        let out = Command::new("yosys")
            .args(["-q", "-p", &script])
            .output()
            .expect("spawn yosys");
        assert!(
            out.status.success(),
            "yosys failed on {file}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let raw = std::fs::read_to_string(&json_path).expect("read yosys json");
        let _ = std::fs::remove_file(&json_path);

        let nl = parse_yosys_json(&raw, None).expect("parse live yosys json");
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        if nl.is_sequential() {
            let seq = lower_and_balance_sequential(&nl).expect("lower sequential");
            let layout = place_and_route_sequential(&seq, rules, 160.0);
            let drc = run_full_drc(&layout.spec, rules);
            assert!(drc.is_empty(), "{file} sequential DRC failed: {drc:#?}");
        } else {
            let period = 160.0;
            let bg = lower_and_balance(&nl, true).expect("lower comb");
            let layout = place_and_route(&bg, rules, period);
            let drc = run_full_drc(&layout.spec, rules);
            assert!(drc.is_empty(), "{file} comb DRC failed: {drc:#?}");

            // Exhaustive 8/8 BAOAB physics truth-table verification on live Yosys full_adder.v.
            if file == "full_adder.v" {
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

                for bits in 0u8..8 {
                    let a = (bits & 1) != 0;
                    let b = (bits & 2) != 0;
                    let cin = (bits & 4) != 0;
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
                    let mut world = SimWorld::new(spec, 2026).expect("init SimWorld");
                    world.set_trace_recording(0, 1);
                    let steps =
                        (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
                    world.step_n(steps);

                    let sum_q = world.rod_snapshot(sum_rod).unwrap().q;
                    let cout_q = world.rod_snapshot(cout_rod).unwrap().q;
                    let exp_sum = a ^ b ^ cin;
                    let exp_cout = (a && b) || (cin && (a ^ b));
                    assert_eq!(
                        sum_q > 0.5,
                        exp_sum,
                        "live Yosys full_adder sum mismatch for ({a},{b},{cin}): q={sum_q:.3}"
                    );
                    assert_eq!(
                        cout_q > 0.5,
                        exp_cout,
                        "live Yosys full_adder cout mismatch for ({a},{b},{cin}): q={cout_q:.3}"
                    );
                }

                // Also verify live Yosys -> Bennett reversible 2-Tier 3D Mirror compilation.
                let rev =
                    bennett_compile_netlist(&nl, PebbleSchedule::Linear).expect("bennett compile");
                let rgraph = lower_rev_netlist(&rev).expect("lower rev");
                let mlayout = place_and_route_mirror(
                    &rgraph,
                    rules,
                    MirrorPnrOptions::retractile_pdk0(1200.0),
                );
                let mdrc = run_full_drc(&mlayout.spec, rules);
                assert!(mdrc.is_empty(), "live Yosys Bennett DRC failed: {mdrc:#?}");
            }
        }
    }

    // 2. Verify `compile_verilog_to_circuit` live-Yosys fallback on a Verilog `case` + sync-reset
    // state machine (constructs outside the built-in subset, requiring external Yosys + dfflegalize).
    let case_fsm_v = r#"
module fsm_sync_rst (
    input  wire       clk,
    input  wire       rst,
    input  wire [1:0] op,
    output reg  [3:0] q
);
    always @(posedge clk) begin
        if (rst) begin
            q <= 4'b0001;
        end else begin
            case (op)
                2'b00: q <= q + 4'd1;
                2'b01: q <= {q[2:0], q[3] ^ q[2]};
                2'b10: q <= ~q;
                default: q <= q;
            endcase
        end
    end
endmodule
"#;
    let compiled = compile_verilog_to_circuit(case_fsm_v, VerilogCompileOptions::default())
        .expect("compile_verilog_to_circuit via live yosys fallback");
    assert!(
        compiled.backend.to_ascii_lowercase().contains("yosys"),
        "expected external Yosys backend, got: {}",
        compiled.backend
    );
    let drc = run_full_drc(
        &compiled.spec,
        Pdk0Rules::for_material(MaterialPreset::DiamondNm),
    );
    assert!(drc.is_empty(), "live Yosys case-FSM DRC failed: {drc:#?}");
}

#[test]
fn polymumps_gdsii_and_grounded_split_plates_pass_external_foundry_invariants() {
    let nl = build_full_adder_netlist();
    let bg = lower_and_balance(&nl, true).expect("lower full_adder");
    let rules = Pdk2MemsRules::polymumps_2um();
    let layout = place_and_route(&bg, rules.base, 160.0);

    let opts = GdsiiExportOptions::for_stack(&layout.spec, Pdk2ProcessStack::PolyMumps);
    let gds = export_pdk2_gdsii(&layout.spec, opts.clone());
    let audit = parse_and_validate_gdsii(&gds, rules).expect("valid PolyMUMPs GDSII");
    assert!(audit.passes_pdk2_rules_for_stack(rules, Pdk2ProcessStack::PolyMumps));
    for layer in POLYMUMPS_ALL_LAYERS {
        assert!(
            audit
                .layers
                .get(&layer)
                .is_some_and(|s| s.polygon_count > 0),
            "missing PolyMUMPs layer {layer}/0"
        );
    }
    let ov = audit_pdk2_2d_overlaps(&layout.spec, &opts);
    assert_eq!(ov.planar_xy_crossovers, 0);
    assert!(export_klayout_lyp(Pdk2ProcessStack::PolyMumps).contains("45/0@1"));
    assert!(export_klayout_drc(Pdk2ProcessStack::PolyMumps, rules).contains("POLY1.W.1"));

    // Verify grounded split-plate STLs for full_adder in PolymerMm regime.
    let poly_layout = place_and_route(
        &bg,
        Pdk0Rules::for_material(MaterialPreset::PolymerMm),
        160.0,
    );
    let plates = export_split_plates_stl(&poly_layout.spec, StlExportOptions::default());
    for (name, stl) in &plates {
        let m = audit_ascii_stl_mesh(stl);
        assert!(m.is_watertight_manifold(), "{name} not watertight: {m:#?}");
        assert!(m.min_mm[2] >= -1.0e-3, "{name} below z=0: {}", m.min_mm[2]);
        let ext = m.extents_mm();
        assert!(
            ext[0] <= 220.0 && ext[1] <= 220.0,
            "{name} exceeds 220 mm bed: {ext:?}"
        );
    }
}
