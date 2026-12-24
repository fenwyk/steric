//! `steric-eda` CLI: compile Yosys JSON or built-in netlists into 3D PDK-0 mechanical layouts,
//! run swept-AABB DRC, report physical volume/mass stats, and export `.json` / `.stl`.

use std::env;
use std::fs;
use std::path::PathBuf;

use steric_eda::{
    DrcSeverity, Pdk0Rules, build_full_adder_netlist, compute_layout_stats, export_ascii_stl,
    lower_and_balance, parse_yosys_json, place_and_route, run_full_drc,
};
use steric_sim::MaterialPreset;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut yosys_path: Option<PathBuf> = None;
    let mut top_module: Option<String> = None;
    let mut material = MaterialPreset::DiamondNm;
    let mut period_reduced = 160.0_f64;
    let mut out_stl: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut stl_scale_mm: Option<f32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--yosys" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    yosys_path = Some(PathBuf::from(p));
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
            "--period" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f64>()
                {
                    period_reduced = v;
                }
            }
            "--stl" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_stl = Some(PathBuf::from(p));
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
            "--circuit" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_json = Some(PathBuf::from(p));
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: steric-eda [--yosys FILE] [--top MODULE] [--material diamond|polymer]\n\
                     \x20                 [--period REDUCED_T] [--circuit OUT.json] [--stl OUT.stl]\n\
                     \x20                 [--stl-mm-per-stroke MM]\n\
                     Defaults to compiling the built-in 1-Bit Full Adder."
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
        build_full_adder_netlist()
    };

    let balanced = match lower_and_balance(&netlist, true) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("Synthesis error: {err}");
            std::process::exit(1);
        }
    };

    let rules = Pdk0Rules::for_material(material);
    let layout = place_and_route(&balanced, rules, period_reduced);
    let drc = run_full_drc(&layout.spec, rules);
    let stats = compute_layout_stats(&layout.spec);

    let errors = drc
        .iter()
        .filter(|d| d.severity == DrcSeverity::Error)
        .count();
    let warnings = drc
        .iter()
        .filter(|d| d.severity == DrcSeverity::Warning)
        .count();

    println!("=== steric-eda synthesis report ===");
    println!("Circuit:    {} ({})", layout.spec.name, material.label());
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
                stats.bbox_stroke[0] as f64 * layout.spec.scale.length_m * 1e9,
                stats.bbox_stroke[1] as f64 * layout.spec.scale.length_m * 1e9,
                stats.bbox_stroke[2] as f64 * layout.spec.scale.length_m * 1e9,
                stats.volume_m3 * 1e27,
                stats.total_mass_kg * 1e21
            );
        }
        MaterialPreset::PolymerMm => {
            println!(
                "Footprint:  {:.1} x {:.1} x {:.1} mm ({:.2} cm^3) | Mass: {:.2} g",
                stats.bbox_stroke[0] as f64 * layout.spec.scale.length_m * 1e3,
                stats.bbox_stroke[1] as f64 * layout.spec.scale.length_m * 1e3,
                stats.bbox_stroke[2] as f64 * layout.spec.scale.length_m * 1e3,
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
        match layout.spec.to_json_pretty() {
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
            MaterialPreset::PolymerMm => (layout.spec.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm => 4.0,
        });
        let stl = export_ascii_stl(&layout.spec, None, mm, true);
        if let Err(err) = fs::write(&path, stl) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        println!("Wrote ASCII STL ({:.1} mm/stroke): {}", mm, path.display());
    }

    if errors > 0 {
        std::process::exit(2);
    }
}
