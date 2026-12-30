//! `steric-eda` CLI: compile Yosys JSON or built-in netlists into 3D PDK-0 mechanical layouts,
//! run swept-AABB DRC, report physical volume/mass stats, and export `.json` / `.stl`.

use std::env;
use std::fs;
use std::path::PathBuf;

use steric_eda::{
    AutonomousComputerOptions, DrcSeverity, EngineeringPackageOptions, GdsiiExportOptions,
    JANUS_TEMPLATES, MirrorPnrOptions, PENDULUM_TEMPLATES, Pdk0Rules, Pdk2MemsRules,
    Pdk2ProcessStack, PebbleSchedule, RevSramOptions, SequentialPdk, StericProjectBundle,
    StlExportOptions, StreamingComputerOptions, StreamingCpuOptions, assemble_pendulum,
    audit_all_builtin_presets, audit_ascii_stl_mesh, bennett_compile_netlist,
    build_accumulator_4bit_netlist, build_alu_cpu_4bit_netlist, build_counter_2bit_netlist,
    build_cuccaro_adder_rev, build_fredkin_rev, build_full_adder_netlist,
    build_mini_risc_4bit_netlist, build_pendulum_risc4_rev, build_rev_alu4_rev,
    build_rev_alu16_rev, build_rev_risc16_rev, compile_janus, compute_layout_stats,
    export_klayout_drc, export_klayout_lyp, export_pdk2_gdsii, export_pdk2_svg_masks,
    export_printable_assembly_stl, export_split_plates_stl, generate_engineering_report,
    lower_and_balance, lower_and_balance_sequential, lower_rev_netlist, parse_and_validate_gdsii,
    parse_real_revlib, parse_yosys_json, place_and_route, place_and_route_mirror,
    place_and_route_sequential_with_pdk, run_full_drc, run_pdk2_mems_drc, run_reversible_drc,
    synthesize_autonomous_computer, synthesize_rev_risc16_with_sram, synthesize_rev_sram,
    synthesize_rev_sram_with_port, synthesize_streaming_computer, synthesize_streaming_rev_risc4,
    synthesize_streaming_rev_risc16, write_engineering_package,
};
use steric_sim::{
    CalibratedMaterial, CamFollowerSpec, ClockTrainPhysicsMode, MaterialPreset, SimWorld,
    StericWallLaw,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut yosys_path: Option<PathBuf> = None;
    let mut real_path: Option<PathBuf> = None;
    let mut janus_path: Option<PathBuf> = None;
    let mut bennett_mode = false;
    let mut builtin_name = String::from("full-adder");
    let mut top_module: Option<String> = None;
    let mut material = MaterialPreset::DiamondNm;
    let mut material_json_path: Option<PathBuf> = None;
    let mut pdk = SequentialPdk::Pdk0Linear;
    let mut period_reduced = 160.0_f64;
    let mut period_explicit = false;
    let mut out_stl: Option<PathBuf> = None;
    let mut out_plates_dir: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut out_gds: Option<PathBuf> = None;
    let mut out_svg: Option<PathBuf> = None;
    let mut out_lyp: Option<PathBuf> = None;
    let mut out_drc: Option<PathBuf> = None;
    let mut pdk2_stack = Pdk2ProcessStack::MultiPolySurface;
    let mut out_report_dir: Option<PathBuf> = None;
    let mut out_project: Option<PathBuf> = None;
    let mut in_project: Option<PathBuf> = None;
    let mut audit_presets = false;
    let mut stl_scale_mm: Option<f32> = None;
    let mut stl_clearance_mm = 0.25_f32;
    let mut stl_chamfer_mm = 0.30_f32;
    let mut include_frame = true;
    let mut include_coupon = true;
    let mut clock_train_cli: u8 = 0; // 0 = ideal, 1 = cam (lumped), 2 = elastic
    let mut cam_base_radius_override: Option<f64> = None;
    let mut cam_backlash_override: Option<f64> = None;
    let mut cam_bus_segments: usize = 8;
    let mut cam_axial_scale: f64 = 1.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--yosys" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    yosys_path = Some(PathBuf::from(p));
                }
            }
            "--real" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    real_path = Some(PathBuf::from(p));
                }
            }
            "--janus" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    janus_path = Some(PathBuf::from(p));
                }
            }
            "--bennett" => {
                bennett_mode = true;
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
                        "mems" | "mems-um" | "silicon-mems" | "pdk2" => {
                            MaterialPreset::SiliconMemsUm
                        }
                        _ => MaterialPreset::DiamondNm,
                    };
                }
            }
            "--material-json" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    material_json_path = Some(PathBuf::from(p));
                }
            }
            "--pdk" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    match p.as_str() {
                        "pdk1" | "p1" | "rotary" => pdk = SequentialPdk::Pdk1Rotary,
                        "pdk2" | "p2" | "mems" => {
                            pdk = SequentialPdk::Pdk0Linear;
                            material = MaterialPreset::SiliconMemsUm;
                        }
                        _ => pdk = SequentialPdk::Pdk0Linear,
                    }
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
            "--stl-chamfer" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f32>()
                {
                    stl_chamfer_mm = v.max(0.0);
                }
            }
            "--no-frame" => {
                include_frame = false;
            }
            "--no-coupon" => {
                include_coupon = false;
            }
            "--circuit" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_json = Some(PathBuf::from(p));
                }
            }
            "--export-gds" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_gds = Some(PathBuf::from(p));
                }
            }
            "--export-svg" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_svg = Some(PathBuf::from(p));
                }
            }
            "--export-lyp" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_lyp = Some(PathBuf::from(p));
                }
            }
            "--export-drc" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_drc = Some(PathBuf::from(p));
                }
            }
            "--pdk2-stack" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    pdk2_stack = match s.as_str() {
                        "polymumps" | "mumps" | "memscap" => Pdk2ProcessStack::PolyMumps,
                        "soi" | "planar" | "planar-soi" => Pdk2ProcessStack::PlanarSoi,
                        _ => Pdk2ProcessStack::MultiPolySurface,
                    };
                }
            }
            "--report-dir" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_report_dir = Some(PathBuf::from(p));
                }
            }
            "--save-project" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_project = Some(PathBuf::from(p));
                }
            }
            "--project" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    in_project = Some(PathBuf::from(p));
                }
            }
            "--audit-presets" => {
                audit_presets = true;
            }
            "--clock-train" => {
                i += 1;
                if let Some(m) = args.get(i) {
                    clock_train_cli = match m.as_str() {
                        "cam" | "physical" | "lumped" => 1,
                        "elastic" | "skew" | "wave" => 2,
                        _ => 0,
                    };
                }
            }
            "--bus-segments" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<usize>()
                {
                    cam_bus_segments = v.clamp(2, 64);
                }
            }
            "--axial-scale" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f64>()
                {
                    cam_axial_scale = v.clamp(0.05, 25.0);
                }
            }
            "--cam-radius" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f64>()
                {
                    cam_base_radius_override = Some(v.max(0.1));
                }
            }
            "--cam-backlash" => {
                i += 1;
                if let Some(p) = args.get(i)
                    && let Ok(v) = p.parse::<f64>()
                {
                    cam_backlash_override = Some(v.max(0.0));
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: steric-eda [--yosys FILE [--bennett] | --real FILE.real | --janus FILE.janus | --project FILE.steric |\n\
                     \x20                  --builtin full-adder|counter2|acc4|alu4|risc4|cuccaro1|cuccaro4|rev_fredkin|rev_alu4|rev_risc4|rev_alu16|rev_risc16|rev_sram|rev_sram_port|rev_risc16_soc|streaming_rev_risc4|streaming_rev_risc4_tmr|streaming_computer|streaming_computer_tmr|streaming_rev_risc16|autonomous_computer]\n\
                     \x20                 [--top MODULE] [--pdk pdk0|pdk1|pdk2] [--material diamond|mems|polymer] [--material-json FILE.json] [--period REDUCED_T]\n\
                     \x20                 [--clock-train ideal|cam|elastic] [--cam-radius R0] [--cam-backlash DELTA] [--bus-segments N] [--axial-scale K]\n\
                     \x20                 [--circuit OUT.json] [--save-project OUT.steric] [--report-dir DIR] [--audit-presets]\n\
                     \x20                 [--stl OUT.stl] [--split-plates DIR] [--export-gds OUT.gds] [--export-svg OUT.svg]\n\
                     \x20                 [--pdk2-stack multipoly|polymumps|soi] [--export-lyp OUT.lyp] [--export-drc OUT.drc]\n\
                     \x20                 [--stl-mm-per-stroke MM] [--stl-clearance MM] [--stl-chamfer MM] [--no-frame] [--no-coupon]\n\
                     Automatically dispatches sequential Yosys JSON ($_DFF_P_) to 4-phase feedback P&R,\n\
                     and reversible targets (--real, --janus, --bennett, rev_alu*, rev_risc*, rev_sram*, streaming_*, autonomous_computer, cuccaro*) to 2-Tier 3D Mirror P&R."
                );
                return;
            }
            _ => {}
        }
        i += 1;
    }

    if audit_presets {
        let summary = audit_all_builtin_presets();
        println!(
            "steric built-in preset audit: {}/{} PASSED",
            summary.passed, summary.total
        );
        for entry in &summary.entries {
            println!(
                "  {:<22} {:>5} rods | {:>5} interlocks | DRC {}E/{}W | residual {:+.2e} | {}",
                entry.slug,
                entry.rod_count,
                entry.interlock_count,
                entry.drc_errors,
                entry.drc_warnings,
                entry.first_law_residual,
                if entry.passed { "PASS" } else { "FAIL" }
            );
        }
        if summary.passed != summary.total {
            std::process::exit(2);
        }
        return;
    }

    if let Some(proj_path) = in_project {
        let bundle = match StericProjectBundle::load_path(&proj_path) {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "Failed to load .steric project {}: {err}",
                    proj_path.display()
                );
                std::process::exit(1);
            }
        };
        let report = generate_engineering_report(
            &bundle.name,
            &bundle.circuit,
            bundle.calibrated_material.as_ref(),
            None,
            None,
            None,
        );
        println!(
            "Loaded .steric project '{}': {} rods, {} interlocks, DRC {}E/{}W",
            bundle.name,
            report.rod_count,
            report.interlock_count,
            report.drc_errors,
            report.drc_warnings
        );
        if let Some(dir) = out_report_dir {
            let opts = EngineeringPackageOptions {
                include_pdk2_masks: true,
                include_split_plates: out_plates_dir.is_some(),
                source: bundle.source.clone(),
                calibrated_material: bundle.calibrated_material.clone(),
                ..EngineeringPackageOptions::default()
            };
            match write_engineering_package(&dir, &report, &bundle.circuit, &opts) {
                Ok(files) => println!(
                    "Wrote engineering review package to {} ({} files)",
                    dir.display(),
                    files.len()
                ),
                Err(err) => {
                    eprintln!("Failed writing engineering package: {err}");
                    std::process::exit(1);
                }
            }
        }
        if let Some(out_p) = out_project {
            if let Err(err) = bundle.save_path(&out_p) {
                eprintln!("Failed saving project {}: {err}", out_p.display());
                std::process::exit(1);
            }
            println!("Saved .steric project: {}", out_p.display());
        }
        if report.drc_errors > 0 {
            std::process::exit(2);
        }
        return;
    }

    let loaded_material = material_json_path.as_ref().map(|path| {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("Failed to read material JSON {}: {err}", path.display());
                std::process::exit(1);
            }
        };
        match CalibratedMaterial::from_json(&raw) {
            Ok(mat) => mat,
            Err(err) => {
                eprintln!("Invalid CalibratedMaterial JSON {}: {err}", path.display());
                std::process::exit(1);
            }
        }
    });
    if let Some(mat) = &loaded_material {
        material = if mat.scale.length_m < 1.0e-7 {
            MaterialPreset::DiamondNm
        } else if mat.scale.length_m < 1.0e-4 {
            MaterialPreset::SiliconMemsUm
        } else {
            MaterialPreset::PolymerMm
        };
    }

    let rules = Pdk0Rules::for_material(material);

    // Check if target is a reversible 2-Tier 3D Mirror circuit (--real, --bennett, or rev_* / cuccaro*).
    let is_rev_builtin = matches!(
        builtin_name.as_str(),
        "rev_alu4"
            | "rev-alu4"
            | "rev_risc4"
            | "rev-risc4"
            | "rev_alu16"
            | "rev-alu16"
            | "rev_risc16"
            | "rev-risc16"
            | "cuccaro4"
            | "cuccaro1"
            | "rev_fredkin"
    );

    let is_sram_builtin = matches!(
        builtin_name.as_str(),
        "rev_sram"
            | "rev-sram"
            | "rev_sram_port"
            | "rev-sram-port"
            | "rev_risc16_soc"
            | "rev-risc16-soc"
    );

    let is_streaming_computer_builtin = matches!(
        builtin_name.as_str(),
        "streaming_computer"
            | "streaming-computer"
            | "streaming_computer_tmr"
            | "streaming-computer-tmr"
            | "streaming_rev_risc16"
            | "streaming-rev-risc16"
    );

    let is_streaming_builtin = matches!(
        builtin_name.as_str(),
        "streaming_rev_risc4"
            | "streaming-rev-risc4"
            | "streaming_rev_risc4_tmr"
            | "streaming-rev-risc4-tmr"
    );

    let is_autonomous_builtin = matches!(
        builtin_name.as_str(),
        "autonomous_computer" | "autonomous-computer" | "autonomous_janus" | "autonomous-janus"
    );

    let (mut spec, drc, seq_summary) = if janus_path.is_some()
        || (yosys_path.is_none() && real_path.is_none() && is_autonomous_builtin)
    {
        if !period_explicit {
            period_reduced = 240.0;
        }
        let janus_src = if let Some(path) = &janus_path {
            match fs::read_to_string(path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to read Janus source {}: {err}", path.display());
                    std::process::exit(1);
                }
            }
        } else {
            JANUS_TEMPLATES[0].source.to_owned()
        };
        let compiled = match compile_janus(&janus_src) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Janus compile error: {err}");
                std::process::exit(1);
            }
        };
        let layout = match synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::for_material(material, period_reduced),
        ) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("Autonomous computer synthesis error: {err}");
                std::process::exit(1);
            }
        };
        let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
        let summary = format!(
            "Autonomous Stored-Program 8-Phase Computer (Janus '{}', {}-word steric ROM, {} pegs, {}-bit PC/BR, {} cycles/pass): {} Tier-0 rods, {} Z-couplers, {} Tier-1 rods",
            compiled.entry_proc,
            layout.rom_len,
            layout.rom_peg_count,
            layout.pc_bits,
            layout.cpu_cycles_per_pass,
            layout.audit.tier0_rod_count,
            layout.audit.z_coupler_count,
            layout.audit.tier1_rod_count
        );
        (layout.spec, drc, Some(summary))
    } else if yosys_path.is_none() && real_path.is_none() && is_streaming_computer_builtin {
        if !period_explicit {
            period_reduced = 240.0;
        }
        let layout = if builtin_name.contains("16") {
            match synthesize_streaming_rev_risc16(material, period_reduced) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("streaming_rev_risc16 synthesis error: {err}");
                    std::process::exit(1);
                }
            }
        } else {
            let prog = match assemble_pendulum(PENDULUM_TEMPLATES[4].source) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("Pendulum template error: {err}");
                    std::process::exit(1);
                }
            };
            let opts = if builtin_name.contains("tmr") {
                StreamingComputerOptions::tmr_4bit(material, period_reduced)
            } else {
                StreamingComputerOptions::single_core_4bit(material, period_reduced)
            };
            match synthesize_streaming_computer(&prog, opts) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("streaming_computer synthesis error: {err}");
                    std::process::exit(1);
                }
            }
        };
        let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
        let summary = format!(
            "Unified 8-Phase Streaming Computer ({}-bit + {}x{} coupled rev_sram, {} replica(s)): {} Tier-0 rods, {} Z-couplers, {} Tier-1 rods, {} scrub groups",
            layout.word_bits,
            layout.sram_words,
            layout.word_bits,
            layout.replica_regs.len(),
            layout.audit.tier0_rod_count,
            layout.audit.z_coupler_count,
            layout.audit.tier1_rod_count,
            layout.scrub_groups.len()
        );
        (layout.spec, drc, Some(summary))
    } else if yosys_path.is_none() && real_path.is_none() && is_streaming_builtin {
        if !period_explicit {
            period_reduced = 240.0;
        }
        let opts = if builtin_name.contains("tmr") {
            StreamingCpuOptions::tmr_flywheel(material, period_reduced)
        } else {
            StreamingCpuOptions::single_core_flywheel(material, period_reduced)
        };
        let layout = synthesize_streaming_rev_risc4(opts);
        let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
        let summary = format!(
            "Streaming 8-Phase 2-Tier 3D Mirror CPU ({} replica(s)): {} Tier-0 rods, {} Z-couplers, {} Tier-1 rods, {} scrub groups",
            opts.replicas,
            layout.audit.tier0_rod_count,
            layout.audit.z_coupler_count,
            layout.audit.tier1_rod_count,
            layout.scrub_groups.len()
        );
        (layout.spec, drc, Some(summary))
    } else if yosys_path.is_none() && real_path.is_none() && is_sram_builtin {
        if !period_explicit {
            period_reduced = 240.0;
        }
        if builtin_name.contains("port") {
            let opts = RevSramOptions {
                material,
                period_reduced,
                use_modulated_detents: true,
                use_resonant_flywheel: true,
            };
            let layout = match synthesize_rev_sram_with_port(4, 4, &[3, 5, 2, 4], opts) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("rev_sram_port synthesis error: {err}");
                    std::process::exit(1);
                }
            };
            let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
            let summary = format!(
                "Addressable Mechanical SRAM (4x4, Fredkin EXCH/XORL Port): {} Tier-0 rods, {} Z-couplers, {} Tier-1 rods",
                layout.audit.tier0_rod_count,
                layout.audit.z_coupler_count,
                layout.audit.tier1_rod_count
            );
            (layout.spec, drc, Some(summary))
        } else if builtin_name.contains("soc") {
            let (spec, audit, core_rods, sram_rods) =
                match synthesize_rev_risc16_with_sram(4, material, period_reduced) {
                    Ok(v) => v,
                    Err(err) => {
                        eprintln!("rev_risc16_soc synthesis error: {err}");
                        std::process::exit(1);
                    }
                };
            let drc = run_reversible_drc(&spec, rules, &audit);
            let summary = format!(
                "Co-Synthesized 16-Bit Reversible RISC SoC: {core_rods} core rods + {sram_rods} SRAM rods (4x16)"
            );
            (spec, drc, Some(summary))
        } else {
            let opts = RevSramOptions {
                material,
                period_reduced,
                use_modulated_detents: true,
                use_resonant_flywheel: true,
            };
            let layout = match synthesize_rev_sram(8, 16, opts) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("rev_sram synthesis error: {err}");
                    std::process::exit(1);
                }
            };
            let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
            let summary = format!(
                "2-Tier 3D Mirror Mechanical SRAM (8x16): {} Tier-0 rods, {} Z-couplers, {} Tier-1 rods",
                layout.audit.tier0_rod_count,
                layout.audit.z_coupler_count,
                layout.audit.tier1_rod_count
            );
            (layout.spec, drc, Some(summary))
        }
    } else if real_path.is_some()
        || (yosys_path.is_some() && bennett_mode)
        || (yosys_path.is_none() && is_rev_builtin)
    {
        if !period_explicit {
            period_reduced = 2800.0;
        }
        let rev = if let Some(path) = real_path {
            let raw = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to read {}: {err}", path.display());
                    std::process::exit(1);
                }
            };
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("revlib");
            match parse_real_revlib(stem, &raw) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("RevLib .real parse error: {err}");
                    std::process::exit(1);
                }
            }
        } else if let Some(path) = yosys_path {
            let raw = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to read {}: {err}", path.display());
                    std::process::exit(1);
                }
            };
            let nl = match parse_yosys_json(&raw, top_module.as_deref()) {
                Ok(nl) => nl,
                Err(err) => {
                    eprintln!("Yosys parse error: {err}");
                    std::process::exit(1);
                }
            };
            match bennett_compile_netlist(&nl, PebbleSchedule::Linear) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("Bennett reversible synthesis error: {err}");
                    std::process::exit(1);
                }
            }
        } else {
            match builtin_name.as_str() {
                "rev_alu4" | "rev-alu4" => build_rev_alu4_rev(),
                "rev_risc4" | "rev-risc4" => build_pendulum_risc4_rev(),
                "rev_alu16" | "rev-alu16" => build_rev_alu16_rev(),
                "rev_risc16" | "rev-risc16" => build_rev_risc16_rev(),
                "cuccaro1" => build_cuccaro_adder_rev(1),
                "rev_fredkin" => build_fredkin_rev(),
                _ => build_cuccaro_adder_rev(4),
            }
        };

        let graph = match lower_rev_netlist(&rev) {
            Ok(g) => g,
            Err(err) => {
                eprintln!("Reversible lowering error: {err}");
                std::process::exit(1);
            }
        };
        let opts = match pdk {
            SequentialPdk::Pdk0Linear => MirrorPnrOptions::retractile_pdk0(period_reduced),
            SequentialPdk::Pdk1Rotary => MirrorPnrOptions::retractile_pdk1(period_reduced),
        };
        let layout = place_and_route_mirror(&graph, rules, opts);
        let drc = run_reversible_drc(&layout.spec, rules, &layout.audit);
        let summary = format!(
            "Reversible 2-Tier 3D Mirror: {} Tier-0 rods, {} Z-couplers, {} Tier-1 mirror rods, {} bijective gates",
            layout.audit.tier0_rod_count,
            layout.audit.z_coupler_count,
            layout.audit.tier1_rod_count,
            layout.gate_count
        );
        (layout.spec, drc, Some(summary))
    } else {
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
        (spec, drc, seq_summary)
    };

    if let Some(mat) = &loaded_material {
        mat.apply_to_circuit(&mut spec);
    }

    let drc = if material == MaterialPreset::SiliconMemsUm {
        let mut combined = drc;
        let mems_extra = run_pdk2_mems_drc(&spec, Pdk2MemsRules::soi_2um());
        for issue in mems_extra {
            if !combined
                .iter()
                .any(|existing| existing.rule == issue.rule && existing.message == issue.message)
            {
                combined.push(issue);
            }
        }
        combined
    } else {
        drc
    };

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
    if let Some(mat) = &loaded_material {
        let (k1, wall) = mat.effective_wall();
        let wall_str = match wall {
            StericWallLaw::Linear => format!("Linear (k1 = {k1:.2} N/m)"),
            StericWallLaw::AnharmonicCubic {
                cubic_ratio_per_stroke2,
            } => format!(
                "AnharmonicCubic (k1 = {k1:.2} N/m, beta = {cubic_ratio_per_stroke2:.2}/stroke^2)"
            ),
        };
        println!("Material:   {} | Wall: {}", mat.name, wall_str);
        println!("Provenance: {}", mat.source);
    }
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
        MaterialPreset::SiliconMemsUm => {
            println!(
                "Footprint:  {:.1} x {:.1} x {:.1} um ({:.1} um^3) | Mass: {:.2} pg",
                stats.bbox_stroke[0] as f64 * spec.scale.length_m * 1e6,
                stats.bbox_stroke[1] as f64 * spec.scale.length_m * 1e6,
                stats.bbox_stroke[2] as f64 * spec.scale.length_m * 1e6,
                stats.volume_m3 * 1e18,
                stats.total_mass_kg * 1e15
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

    if clock_train_cli > 0 {
        let mut cam = match material {
            MaterialPreset::DiamondNm => CamFollowerSpec::diamond_default(),
            MaterialPreset::SiliconMemsUm => CamFollowerSpec::silicon_mems_default(),
            MaterialPreset::PolymerMm => CamFollowerSpec::polymer_pla_default(),
        };
        if let Some(r0) = cam_base_radius_override {
            cam.base_radius_strokes = r0;
        }
        if let Some(bl) = cam_backlash_override {
            cam.backlash_strokes = bl;
        }
        let train_mode = if clock_train_cli == 2 {
            ClockTrainPhysicsMode::PhysicalCamElastic {
                cam,
                bus_segments: cam_bus_segments,
                axial_stiffness_scale: cam_axial_scale,
            }
        } else {
            ClockTrainPhysicsMode::PhysicalCamLumped(cam)
        };
        spec.clock = spec.clock.with_train_mode(train_mode);
        let alpha_deg = cam.max_pressure_angle_rad(&spec.clock).to_degrees();
        let sf = cam.wedge_safety_factor(&spec.clock);
        if let Ok(mut sim) = SimWorld::new(spec.clone(), 2026) {
            sim.set_trace_recording(0, 1);
            let steps = ((spec.clock.period_reduced / spec.dt_reduced).round() as u64).min(12_000);
            sim.step_n(steps);
            let diag = sim.clock_train_diagnostics();
            let e = sim.energy();
            if clock_train_cli == 2 {
                println!(
                    "ClockTrain: PhysicalCamElastic ({} seg, axial={:.2}x, R0={:.2}, backlash={:.3}, mu_s={:.2}) | alpha_max={:.1} deg (SF={:.2}) | peak_skew={:.3} | axial_skew={:.3} (tau/Tr={:.2}) | wedge_steps={} | cam_diss={:.3e} | residual={:+.2e}",
                    diag.bus_segments,
                    cam_axial_scale,
                    cam.base_radius_strokes,
                    cam.backlash_strokes,
                    cam.cam_mu_static,
                    alpha_deg,
                    sf,
                    diag.peak_skew_strokes,
                    diag.peak_axial_skew_strokes,
                    diag.acoustic_transit_ratio,
                    diag.wedge_steps,
                    e.clock_train_dissipation,
                    e.first_law_residual()
                );
            } else {
                println!(
                    "ClockTrain: PhysicalCamLumped (R0={:.2}, backlash={:.3}, mu_s={:.2}) | alpha_max={:.1} deg (SF={:.2}) | peak_skew={:.3} stroke | wedge_steps={} | cam_diss={:.3e} | residual={:+.2e}",
                    cam.base_radius_strokes,
                    cam.backlash_strokes,
                    cam.cam_mu_static,
                    alpha_deg,
                    sf,
                    diag.peak_skew_strokes,
                    diag.wedge_steps,
                    e.clock_train_dissipation,
                    e.first_law_residual()
                );
            }
        }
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
            MaterialPreset::DiamondNm | MaterialPreset::SiliconMemsUm => 4.0,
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
                elephant_foot_chamfer_mm: stl_chamfer_mm,
                include_clearance_coupon: include_coupon,
                ..StlExportOptions::default()
            },
        );
        let audit = audit_ascii_stl_mesh(&stl);
        if let Err(err) = fs::write(&path, stl) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        let dims = audit.extents_mm();
        println!(
            "Wrote printable ASCII STL ({:.1} mm/stroke, {:.2} mm clearance, {:.2} mm chamfer, frame={include_frame}): {} ({} tris, {:.1} x {:.1} x {:.1} mm, {})",
            mm,
            stl_clearance_mm,
            stl_chamfer_mm,
            path.display(),
            audit.triangle_count,
            dims[0],
            dims[1],
            dims[2],
            if audit.is_watertight_manifold() {
                "watertight manifold"
            } else {
                "non-manifold!"
            }
        );
    }

    if let Some(ref dir) = out_plates_dir {
        let mm = stl_scale_mm.unwrap_or(match material {
            MaterialPreset::PolymerMm => (spec.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm | MaterialPreset::SiliconMemsUm => 4.0,
        });
        if let Err(err) = fs::create_dir_all(dir) {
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
                elephant_foot_chamfer_mm: stl_chamfer_mm,
                include_clearance_coupon: include_coupon,
                ..StlExportOptions::default()
            },
        );
        println!(
            "Wrote {} ready-to-slice STL build plate(s) to {} ({:.1} mm/stroke, {:.2} mm clearance, {:.2} mm chamfer):",
            plates.len(),
            dir.display(),
            mm,
            stl_clearance_mm,
            stl_chamfer_mm
        );
        for (fname, content) in &plates {
            let p = dir.join(fname);
            let audit = audit_ascii_stl_mesh(content);
            if let Err(err) = fs::write(&p, content) {
                eprintln!("Failed to write {}: {err}", p.display());
                std::process::exit(1);
            }
            let dims = audit.extents_mm();
            println!(
                "  {:<28} {:>6} tris | {:>5.1} x {:>5.1} x {:>4.1} mm | z_min={:.2} mm | {}",
                fname,
                audit.triangle_count,
                dims[0],
                dims[1],
                dims[2],
                audit.min_mm[2],
                if audit.is_watertight_manifold() {
                    "watertight manifold"
                } else {
                    "NON-MANIFOLD"
                }
            );
        }
    }

    if let Some(path) = out_gds {
        let gds_opts = GdsiiExportOptions::for_stack(&spec, pdk2_stack);
        let gds_bytes = export_pdk2_gdsii(&spec, gds_opts.clone());
        match parse_and_validate_gdsii(&gds_bytes, gds_opts.rules) {
            Ok(audit) => {
                if let Err(err) = fs::write(&path, &gds_bytes) {
                    eprintln!("Failed to write {}: {err}", path.display());
                    std::process::exit(1);
                }
                println!(
                    "Wrote {} binary GDSII v6.0: {} ({} bytes, {} polygons, {} layers, {:.2} x {:.2} um, min feature {:.3} um, {})",
                    pdk2_stack.label(),
                    path.display(),
                    audit.byte_len,
                    audit.polygon_count,
                    audit.layers.len(),
                    audit.die_width_um(),
                    audit.die_height_um(),
                    audit.min_feature_width_um,
                    if audit.passes_pdk2_rules_for_stack(gds_opts.rules, pdk2_stack) {
                        "PDK-2 PASS"
                    } else {
                        "PDK-2 FAIL"
                    }
                );
            }
            Err(err) => {
                eprintln!("Generated GDSII failed self-validation: {err}");
                std::process::exit(1);
            }
        }
    }

    if let Some(path) = out_svg {
        let gds_opts = GdsiiExportOptions::for_stack(&spec, pdk2_stack);
        let svg = export_pdk2_svg_masks(&spec, gds_opts);
        if let Err(err) = fs::write(&path, &svg) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        println!(
            "Wrote {} multi-layer SVG mask set: {} ({} bytes)",
            pdk2_stack.label(),
            path.display(),
            svg.len()
        );
    }

    if let Some(path) = out_lyp {
        let lyp = export_klayout_lyp(pdk2_stack);
        if let Err(err) = fs::write(&path, &lyp) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        println!(
            "Wrote KLayout Layer Properties (.lyp): {} ({} bytes)",
            path.display(),
            lyp.len()
        );
    }

    if let Some(path) = out_drc {
        let gds_opts = GdsiiExportOptions::for_stack(&spec, pdk2_stack);
        let drc_deck = export_klayout_drc(pdk2_stack, gds_opts.rules);
        if let Err(err) = fs::write(&path, &drc_deck) {
            eprintln!("Failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        println!(
            "Wrote KLayout Batch DRC Deck (.drc): {} ({} bytes)",
            path.display(),
            drc_deck.len()
        );
    }

    if let Some(path) = out_project {
        let mut bundle = StericProjectBundle::new(&spec.name, spec.clone());
        bundle.calibrated_material = loaded_material.clone();
        if let Err(err) = bundle.save_path(&path) {
            eprintln!("Failed writing .steric project {}: {err}", path.display());
            std::process::exit(1);
        }
        println!("Wrote .steric project bundle: {}", path.display());
    }

    if let Some(dir) = out_report_dir {
        let report = generate_engineering_report(
            &spec.name,
            &spec,
            loaded_material.as_ref(),
            None,
            None,
            None,
        );
        let opts = EngineeringPackageOptions {
            include_pdk2_masks: true,
            include_split_plates: out_plates_dir.is_some(),
            calibrated_material: loaded_material.clone(),
            ..EngineeringPackageOptions::default()
        };
        match write_engineering_package(&dir, &report, &spec, &opts) {
            Ok(files) => println!(
                "Wrote engineering review package to {} ({} files)",
                dir.display(),
                files.len()
            ),
            Err(err) => {
                eprintln!("Failed writing engineering package: {err}");
                std::process::exit(1);
            }
        }
    }

    if errors > 0 {
        std::process::exit(2);
    }
}
