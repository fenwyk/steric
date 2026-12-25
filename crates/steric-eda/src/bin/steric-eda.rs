//! `steric-eda` CLI: compile Yosys JSON or built-in netlists into 3D PDK-0 mechanical layouts,
//! run swept-AABB DRC, report physical volume/mass stats, and export `.json` / `.stl`.

use std::env;
use std::fs;
use std::path::PathBuf;

use steric_eda::{
    DrcSeverity, Pdk0Rules, SequentialPdk, StlExportOptions, build_accumulator_4bit_netlist,
    build_alu_cpu_4bit_netlist, build_counter_2bit_netlist, build_full_adder_netlist,
    build_mini_risc_4bit_netlist, compute_layout_stats, export_printable_assembly_stl,
    export_split_plates_stl, lower_and_balance, lower_and_balance_sequential, parse_yosys_json,
    place_and_route, place_and_route_sequential_with_pdk, run_full_drc,
};
use steric_sim::MaterialPreset;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut yosys_path: Option<PathBuf> = None;
    let mut builtin_name = String::from("full-adder");
    let mut top_module: Option<String> = None;
    let mut material = MaterialPreset::DiamondNm;
    let mut pdk = SequentialPdk::Pdk0Linear;
    let mut period_reduced = 160.0_f64;
    let mut period_explicit = false;
    let mut out_stl: Option<PathBuf> = None;
    let mut out_plates_dir: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut stl_scale_mm: Option<f32> = None;
    let mut stl_clearance_mm = 0.25_f32;
    let mut include_frame = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--yosys" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    yosys_path = Some(PathBuf::from(p));
                }
            }
            "--builtin" => {
                i += 1;
                if let Some(b) = args.get(i) {
                    builtin_name = b.clone();
                }
            }
            "--top" => {
                i += 1;
                if let Some(m) = args.get(i) {
                    top_module = Some(m.clone());
                }
            }
            "--material" => {
                i += 1;
                if let Some(m) = args.get(i) {
                    material = match m.as_str() {
                        "polymer" | "polymer-mm" => MaterialPreset::PolymerMm,
                        _ => MaterialPreset::DiamondNm,
                    };
                }
            }
            "--pdk" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    pdk = match p.as_str() {
                        "pdk1" | "p1" | "rotary" => SequentialPdk::Pdk1Rotary,
                        _ => SequentialPdk::Pdk0Linear,
                    };
                }
            }
            "--period" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f64>()
                {
                    period_reduced = v;
                    period_explicit = true;
                }
            }
            "--stl" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_stl = Some(PathBuf::from(p));
                }
            }
            "--split-plates" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_plates_dir = Some(PathBuf::from(p));
                }
            }
            "--stl-mm-per-stroke" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f32>()
                {
                    stl_scale_mm = Some(v);
                }
            }
            "--stl-clearance" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f32>()
                {
                    stl_clearance_mm = v;
                }
            }
            "--no-frame" => {
                include_frame = false;
            }
            "--circuit" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_json = Some(PathBuf::from(p));
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: steric-eda [--yosys FILE | --builtin full-adder|counter2|acc4|alu4|risc4] [--top MODULE]\n\
                     \x20                 [--pdk pdk0|pdk1] [--material diamond|polymer] [--period REDUCED_T]\n\
                     \x20                 [--circuit OUT.json] [--stl OUT.stl] [--split-plates DIR]\n\
                     \x20                 [--stl-mm-per-stroke MM] [--stl-clearance MM] [--no-frame]\n\
                     Automatically dispatches sequential Yosys JSON ($_DFF_P_) to 4-phase feedback P&R."
                );
                return;
            }
            _ => {}
        }
        i += 1;
    }

    let netlist = if let Some(path) = yosys_path {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("Failed to read {}: {err}", path.display());
                std::process::exit(1);
            }
        };
        match parse_yosys_json(&raw, top_module.as_deref()) {
            Ok(nl) => nl,
            Err(err) => {
                eprintln!("Yosys parse error: {err}");
                std::process::exit(1);
            }
        }
    } else {
        match builtin_name.as_str() {
            "counter2" | "counter-2bit" => build_counter_2bit_netlist(),
            "acc4" | "accumulator4" | "acc-4bit" => build_accumulator_4bit_netlist(),
            "alu4" | "alu-4bit" | "cpu4" => build_alu_cpu_4bit_netlist(),
            "risc4" | "mini-risc" | "fib4" => build_mini_risc_4bit_netlist(),
            _ => build_full_adder_netlist(),
        }
    };

    let rules = Pdk0Rules::for_material(material);
    let (spec, seq_summary) = if netlist.is_sequential() {
        if !period_explicit {
            period_reduced = 200.0;
        }
        let balanced = match lower_and_balance_sequential(&netlist) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Sequential synthesis error: {err}");
                std::process::exit(1);
            }
        };
        let layout = place_and_route_sequential_with_pdk(&balanced, rules, period_reduced, pdk);
        let pdk_label = match pdk {
            SequentialPdk::Pdk0Linear => "PDK-0 linear",
            SequentialPdk::Pdk1Rotary => "PDK-1 Merkle rotary 4-bar (zero sliding sleeves)",
        };
        let summary = format!(
            "Sequential: {} state bit(s), {} clock cycle(s) / state update ({} feedback levels, {pdk_label})",
            layout.state_rods.len(),
            layout.cycles_per_state_step,
            balanced.feedback_level + 1
        );
        (layout.spec, Some(summary))
    } else {
        let balanced = match lower_and_balance(&netlist, true) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Synthesis error: {err}");
                std::process::exit(1);
            }
        };
        let layout = place_and_route(&balanced, rules, period_reduced);
        (layout.spec, None)
    };

    let drc = run_full_drc(&spec, rules);
    let stats = compute_layout_stats(&spec);

    let errors = drc
        .iter()
        .filter(|d| d.severity == DrcSeverity::Error)
        .count();
    let warnings = drc
        .iter()
        .filter(|d| d.severity == DrcSeverity::Warning)
        .count();

    println!("=== steric-eda synthesis report ===");
    println!("Circuit:    {} ({})", spec.name, material.label());
    if let Some(summary) = seq_summary {
        println!("{summary}");
    }
    println!(
        "Topology:   {} phases | {} rods | {} knobs | {} steric locks | {} axial DOFs",
        stats.num_phases,
        stats.rod_count,
        stats.knob_count,
        stats.interlock_count,
        stats.total_segments
    );
    println!(
        "Max length: {:.2} strokes | Max fan-out: {}",
        stats.max_rod_length_stroke, stats.max_fanout
    );
    match material {
        MaterialPreset::DiamondNm => {
            println!(
                "Footprint:  {:.2} x {:.2} x {:.2} nm ({:.1} nm^3) | Mass: {:.2} ag",
                stats.bbox_stroke[0] as f64 * spec.scale.length_m * 1e9,
                stats.bbox_stroke[1] as f64 * spec.scale.length_m * 1e9,
                stats.bbox_stroke[2] as f64 * spec.scale.length_m * 1e9,
                stats.volume_m3 * 1e27,
                stats.total_mass_kg * 1e21
            );
        }
        MaterialPreset::PolymerMm => {
            println!(
                "Footprint:  {:.1} x {:.1} x {:.1} mm ({:.2} cm^3) | Mass: {:.2} g",
                stats.bbox_stroke[0] as f64 * spec.scale.length_m * 1e3,
                stats.bbox_stroke[1] as f64 * spec.scale.length_m * 1e3,
                stats.bbox_stroke[2] as f64 * spec.scale.length_m * 1e3,
                stats.volume_m3 * 1e6,
                stats.total_mass_kg * 1e3
            );
        }
    }
    println!("DRC:        {errors} error(s), {warnings} warning(s)");
    for issue in &drc {
        println!("  [{:?}] {}: {}", issue.severity, issue.rule, issue.message);
    }

    if let Some(path) = out_json {
        match spec.to_json_pretty() {
            Ok(json) => {
                if let Err(err) = fs::write(&path, json) {
                    eprintln!("Failed to write {}: {err}", path.display());
                    std::process::exit(1);
                }
                println!("Wrote circuit JSON: {}", path.display());
            }
            Err(err) => {
                eprintln!("Failed to serialize circuit JSON: {err}");
                std::process::exit(1);
            }
        }
    }

    if let Some(path) = out_stl {
        let mm = stl_scale_mm.unwrap_or(match material {
            MaterialPreset::PolymerMm => (spec.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm => 4.0,
        });
        let stl = export_printable_assembly_stl(
            &spec,
            None,
            StlExportOptions {
                mm_per_stroke: mm,
                include_guides: true,
                include_carrier_frame: include_frame,
                include_camshaft_clock: include_frame,
                clearance_mm: stl_clearance_mm,
                ..StlExportOptions::default()
            },
        );
        if let Err(err) = fs::write(&path, stl) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        println!(
            "Wrote printable ASCII STL ({:.1} mm/stroke, {:.2} mm clearance, frame={include_frame}): {}",
            mm,
            stl_clearance_mm,
            path.display()
        );
    }

    if let Some(dir) = out_plates_dir {
        let mm = stl_scale_mm.unwrap_or(match material {
            MaterialPreset::PolymerMm => (spec.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm => 4.0,
        });
        if let Err(err) = fs::create_dir_all(&dir) {
            eprintln!("Failed to create {}: {err}", dir.display());
            std::process::exit(1);
        }
        let plates = export_split_plates_stl(
            &spec,
            StlExportOptions {
                mm_per_stroke: mm,
                include_guides: true,
                include_carrier_frame: include_frame,
                include_camshaft_clock: include_frame,
                clearance_mm: stl_clearance_mm,
                ..StlExportOptions::default()
            },
        );
        for (fname, content) in &plates {
            let p = dir.join(fname);
            if let Err(err) = fs::write(&p, content) {
                eprintln!("Failed to write {}: {err}", p.display());
                std::process::exit(1);
            }
        }
        println!(
            "Wrote {} ready-to-slice STL build plate(s) to {} ({:.1} mm/stroke)",
            plates.len(),
            dir.display(),
            mm
        );
    }

    if errors > 0 {
        std::process::exit(2);
    }
}
