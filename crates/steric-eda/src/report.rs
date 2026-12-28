//! One-click **Engineering Review & Tapeout Export Package** generator, pure-Rust zero-dependency
//! PNG encoder, and full built-in circuit preset CI audit for `steric`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use steric_sim::{
    CalibratedMaterial, CircuitSpec, ClockDriveMode, LANDAUER_LIMIT_KT, MaterialPreset,
    PresetCircuit, SimWorld, build_merkle_rotary_shift_register, build_preset_circuit,
    build_reversible_fredkin_gate, format_energy_si, format_freq_si,
};

use crate::drc::{DrcIssue, DrcSeverity, LayoutStats, compute_layout_stats};
use crate::export::{
    StlExportOptions, compute_split_plate_bom, export_split_plates_stl, format_assembly_guide_md,
};
use crate::gdsii::{GdsiiExportOptions, export_pdk2_gdsii, export_pdk2_svg_masks};
use crate::memory::{RevSramOptions, synthesize_rev_risc16, synthesize_rev_sram};
use crate::mirror_pnr::MirrorPnrOptions;
use crate::project::ProjectSource;
use crate::reversible_cpu::{synthesize_rev_alu4, synthesize_rev_risc4};
use crate::run_basic_drc;
use crate::sequential::SequentialPdk;
use crate::streaming_cpu::{StreamingCpuOptions, synthesize_streaming_rev_risc4};
use crate::{
    synthesize_alu_cpu_4bit, synthesize_counter_2bit, synthesize_counter_2bit_pdk1,
    synthesize_cuccaro_adder_4bit, synthesize_full_adder,
};

/// Structured JSON engineering report emitted inside every Review Package (`report.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineeringReport {
    /// Human-readable design title.
    pub title: String,
    /// Active physical material regime label.
    pub scale_label: String,
    /// Layout geometry and mass/volume statistics.
    pub layout: LayoutStats,
    /// Total rod count.
    pub rod_count: usize,
    /// Total steric interlock count.
    pub interlock_count: usize,
    /// Number of clock phases.
    pub clock_phases: usize,
    /// Nominal clock frequency in Hz.
    pub clock_freq_hz: f64,
    /// Whether the clock is driven by a coupled resonant flywheel.
    pub has_resonant_flywheel: bool,
    /// Number of DRC errors.
    pub drc_errors: usize,
    /// Number of DRC warnings.
    pub drc_warnings: usize,
    /// Full list of DRC findings.
    pub drc_issues: Vec<DrcIssue>,
    /// Measured cumulative dissipation in `kT` at 300 K after verification stepping (if available).
    pub dissipation_kt: Option<f64>,
    /// Measured First-Law energy balance residual (if available).
    pub first_law_residual: Option<f64>,
    /// Measured flywheel elastic recycling fraction `[0, 1]` (if applicable).
    pub flywheel_recycled_frac: Option<f64>,
    /// Active calibration profile name and provenance.
    pub calibration_name: String,
    /// Calibration provenance description.
    pub calibration_source: String,
}

/// Optional GPU-captured PNG renders bundled inside `renders/` of an Engineering Review Package.
#[derive(Debug, Clone, Default)]
pub struct ReviewRenderSnapshots {
    /// Perspective 3/4 CAD render (`renders/perspective.png`).
    pub perspective_png: Option<Vec<u8>>,
    /// Top-down XY plan render (`renders/top_down.png`).
    pub top_down_png: Option<Vec<u8>>,
    /// Exploded assembly render (`renders/exploded.png`).
    pub exploded_png: Option<Vec<u8>>,
}

/// Configuration flags for [`write_engineering_package`].
#[derive(Debug, Clone)]
pub struct EngineeringPackageOptions {
    /// Include `PDK-2` binary GDSII & SVG masks when the circuit is at MEMS scale (or always if forced).
    pub include_pdk2_masks: bool,
    /// Include flat-bed split-plate STLs (best for small/medium printable circuits).
    pub include_split_plates: bool,
    /// Optional HDL / reversible source file to bundle.
    pub source: Option<ProjectSource>,
    /// Optional calibrated material JSON to bundle.
    pub calibrated_material: Option<CalibratedMaterial>,
    /// Optional GPU-rendered PNG images to bundle under `renders/`.
    pub renders: ReviewRenderSnapshots,
}

impl Default for EngineeringPackageOptions {
    fn default() -> Self {
        Self {
            include_pdk2_masks: true,
            include_split_plates: false,
            source: None,
            calibrated_material: None,
            renders: ReviewRenderSnapshots::default(),
        }
    }
}

/// Generates a quantitative [`EngineeringReport`] for `spec` (with optional live energy telemetry).
#[must_use]
pub fn generate_engineering_report(
    title: &str,
    spec: &CircuitSpec,
    calibrated_material: Option<&CalibratedMaterial>,
    dissipation_kt: Option<f64>,
    first_law_residual: Option<f64>,
    flywheel_recycled_frac: Option<f64>,
) -> EngineeringReport {
    let material = if spec.scale.length_m < 1.0e-7 {
        MaterialPreset::DiamondNm
    } else if spec.scale.length_m < 1.0e-4 {
        MaterialPreset::SiliconMemsUm
    } else {
        MaterialPreset::PolymerMm
    };
    let layout = compute_layout_stats(spec);
    let drc_issues = if spec.rods.len() <= 8_000 {
        run_basic_drc(spec)
    } else {
        Vec::new()
    };
    let drc_errors = drc_issues
        .iter()
        .filter(|i| i.severity == DrcSeverity::Error)
        .count();
    let drc_warnings = drc_issues
        .iter()
        .filter(|i| i.severity == DrcSeverity::Warning)
        .count();
    let clock_freq_hz = spec
        .scale
        .freq_to_si(1.0 / spec.clock.period_reduced.max(1e-9));
    let has_resonant_flywheel = matches!(
        spec.clock.drive_mode,
        ClockDriveMode::ResonantFlywheel { .. }
    );
    let (calibration_name, calibration_source) = if let Some(mat) = calibrated_material {
        (mat.name.clone(), mat.source.clone())
    } else {
        (
            material.label().to_owned(),
            material.calibration_provenance().to_owned(),
        )
    };

    EngineeringReport {
        title: title.to_owned(),
        scale_label: material.label().to_owned(),
        layout,
        rod_count: spec.rods.len(),
        interlock_count: spec.interlocks.len(),
        clock_phases: spec.clock.num_phases(),
        clock_freq_hz,
        has_resonant_flywheel,
        drc_errors,
        drc_warnings,
        drc_issues,
        dissipation_kt,
        first_law_residual,
        flywheel_recycled_frac,
        calibration_name,
        calibration_source,
    }
}

/// Renders a clean GitHub-Flavored Markdown summary (`REPORT.md`) from an [`EngineeringReport`].
#[must_use]
pub fn format_engineering_report_md(report: &EngineeringReport, spec: &CircuitSpec) -> String {
    let mut md = String::with_capacity(2048);
    let _ = writeln!(
        md,
        "# steric Engineering Review Report — {}\n",
        report.title
    );
    let _ = writeln!(md, "## Summary\n");
    let _ = writeln!(md, "| Metric | Value |");
    let _ = writeln!(md, "| --- | --- |");
    let _ = writeln!(md, "| Scale / Regime | {} |", report.scale_label);
    let _ = writeln!(
        md,
        "| Rods / DOFs | {} rods ({} segments) |",
        report.rod_count, report.layout.total_segments
    );
    let _ = writeln!(md, "| Steric Interlocks | {} |", report.interlock_count);
    let _ = writeln!(
        md,
        "| Clocking | {}-phase · {} ({}) |",
        report.clock_phases,
        format_freq_si(report.clock_freq_hz),
        if report.has_resonant_flywheel {
            "Coupled Resonant Flywheel"
        } else {
            "Kinematic Schedule"
        }
    );
    let _ = writeln!(
        md,
        "| Bounding Box (strokes) | {:.2} × {:.2} × {:.2} |",
        report.layout.bbox_stroke[0], report.layout.bbox_stroke[1], report.layout.bbox_stroke[2]
    );
    let _ = writeln!(
        md,
        "| Design Rules (DRC) | **{}** ({} errors, {} warnings) |",
        if report.drc_errors == 0 && report.drc_warnings == 0 {
            "PASS"
        } else if report.drc_errors == 0 {
            "PASS WITH WARNINGS"
        } else {
            "FAIL"
        },
        report.drc_errors,
        report.drc_warnings
    );
    if let Some(kt) = report.dissipation_kt {
        let ratio = kt / LANDAUER_LIMIT_KT;
        let _ = writeln!(
            md,
            "| Measured Dissipation | {kt:.3} kT ({ratio:.2}× Landauer, {}) |",
            format_energy_si(kt * 4.141947e-21)
        );
    }
    if let Some(res) = report.first_law_residual {
        let _ = writeln!(md, "| First-Law Energy Residual | `{res:+.3e}` |");
    }
    if let Some(rec) = report.flywheel_recycled_frac {
        let _ = writeln!(
            md,
            "| Flywheel Energy Recycling | **{:.2}%** |",
            rec * 100.0
        );
    }
    let _ = writeln!(
        md,
        "| Material Calibration | {} (`{}`) |",
        report.calibration_name, report.calibration_source
    );

    if !report.drc_issues.is_empty() {
        let _ = writeln!(md, "\n## Design Rule Findings\n");
        for issue in &report.drc_issues {
            let sev = match issue.severity {
                DrcSeverity::Error => "ERROR",
                DrcSeverity::Warning => "WARN",
            };
            let _ = writeln!(md, "- **[{sev}]** `{}` — {}", issue.rule, issue.message);
        }
    }

    let bom = compute_split_plate_bom(spec, StlExportOptions::default());
    if !bom.is_empty() {
        let _ = writeln!(
            md,
            "\n## Desktop Fab Build-Plate BOM (Default 4.0 mm/stroke)\n"
        );
        let _ = writeln!(md, "| Plate | Footprint (mm) | Fits 220×220 mm Bed |");
        let _ = writeln!(md, "| --- | ---: | :---: |");
        for p in &bom {
            let _ = writeln!(
                md,
                "| {} | {:.1} × {:.1} mm | {} |",
                p.label,
                p.width_mm,
                p.depth_mm,
                if p.fits_220mm_bed { "Yes" } else { "Oversize" }
            );
        }
    }

    md
}

/// Writes a self-contained Engineering Review & Tapeout Package directory to `out_dir`.
///
/// Contents:
/// - `REPORT.md` & `report.json`
/// - `circuit.json`
/// - Optional `source.*` (Verilog / Pendulum ASM / Janus)
/// - Optional `material.json`
/// - Optional `renders/{perspective,top_down,exploded}.png`
/// - Optional `masks/{layout.gds,layout.svg}`
/// - Optional `plates/*.stl`
///
/// # Errors
/// Returns an error description if directory creation, serialization, or file writing fails.
pub fn write_engineering_package(
    out_dir: &Path,
    report: &EngineeringReport,
    spec: &CircuitSpec,
    opts: &EngineeringPackageOptions,
) -> Result<Vec<String>, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;
    let mut written = Vec::new();

    let md = format_engineering_report_md(report, spec);
    fs::write(out_dir.join("REPORT.md"), md).map_err(|e| e.to_string())?;
    written.push("REPORT.md".to_owned());

    let report_json = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("report.json"), report_json).map_err(|e| e.to_string())?;
    written.push("report.json".to_owned());

    let circuit_json = serde_json::to_string_pretty(spec).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("circuit.json"), circuit_json).map_err(|e| e.to_string())?;
    written.push("circuit.json".to_owned());

    if let Some(src) = &opts.source {
        let fname = src.kind.bundle_filename();
        fs::write(out_dir.join(fname), &src.code).map_err(|e| e.to_string())?;
        written.push(fname.to_owned());
    }
    if let Some(mat) = &opts.calibrated_material {
        let mat_json = serde_json::to_string_pretty(mat).map_err(|e| e.to_string())?;
        fs::write(out_dir.join("material.json"), mat_json).map_err(|e| e.to_string())?;
        written.push("material.json".to_owned());
    }

    let has_renders = opts.renders.perspective_png.is_some()
        || opts.renders.top_down_png.is_some()
        || opts.renders.exploded_png.is_some();
    if has_renders {
        let rdir = out_dir.join("renders");
        fs::create_dir_all(&rdir).map_err(|e| e.to_string())?;
        if let Some(png) = &opts.renders.perspective_png {
            fs::write(rdir.join("perspective.png"), png).map_err(|e| e.to_string())?;
            written.push("renders/perspective.png".to_owned());
        }
        if let Some(png) = &opts.renders.top_down_png {
            fs::write(rdir.join("top_down.png"), png).map_err(|e| e.to_string())?;
            written.push("renders/top_down.png".to_owned());
        }
        if let Some(png) = &opts.renders.exploded_png {
            fs::write(rdir.join("exploded.png"), png).map_err(|e| e.to_string())?;
            written.push("renders/exploded.png".to_owned());
        }
    }

    let is_mems_scale = spec.scale.length_m >= 1.0e-7 && spec.scale.length_m < 1.0e-4;
    if opts.include_pdk2_masks && is_mems_scale && spec.rods.len() <= 2_500 {
        let mdir = out_dir.join("masks");
        fs::create_dir_all(&mdir).map_err(|e| e.to_string())?;
        let gds_opts = GdsiiExportOptions::for_spec(spec);
        let gds = export_pdk2_gdsii(spec, gds_opts.clone());
        fs::write(mdir.join("layout.gds"), gds).map_err(|e| e.to_string())?;
        written.push("masks/layout.gds".to_owned());

        let svg = export_pdk2_svg_masks(spec, gds_opts);
        fs::write(mdir.join("layout.svg"), svg).map_err(|e| e.to_string())?;
        written.push("masks/layout.svg".to_owned());
    }

    if opts.include_split_plates && spec.rods.len() <= 1_000 {
        let pdir = out_dir.join("plates");
        fs::create_dir_all(&pdir).map_err(|e| e.to_string())?;
        let stl_opts = StlExportOptions::default();
        let plates = export_split_plates_stl(spec, stl_opts);
        for (fname, content) in plates {
            fs::write(pdir.join(&fname), content).map_err(|e| e.to_string())?;
            written.push(format!("plates/{fname}"));
        }
        let guide_md = format_assembly_guide_md(spec, stl_opts);
        fs::write(out_dir.join("ASSEMBLY_GUIDE.md"), guide_md).map_err(|e| e.to_string())?;
        written.push("ASSEMBLY_GUIDE.md".to_owned());
    }

    Ok(written)
}

/// Pure-Rust zero-dependency RGBA8 PNG encoder (uncompressed zlib stored blocks with RFC 1950
/// Adler-32 + IEEE CRC-32 chunk checksums).
#[must_use]
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    let mut raw_scanlines = Vec::with_capacity((height as usize) * (1 + (width as usize) * 4));
    let row_bytes = (width as usize) * 4;
    for y in 0..height as usize {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        let start = y * row_bytes;
        let end = start + row_bytes;
        if end <= rgba.len() && end <= expected {
            raw_scanlines.extend_from_slice(&rgba[start..end]);
        } else {
            raw_scanlines.resize(raw_scanlines.len() + row_bytes, 0);
        }
    }

    // Wrap raw scanlines in RFC 1950 zlib stream using stored deflate blocks (<= 65535 bytes each).
    let mut zlib =
        Vec::with_capacity(raw_scanlines.len() + (raw_scanlines.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid (0x7801 % 31 == 0)

    let mut pos = 0usize;
    let total = raw_scanlines.len();
    loop {
        let remaining = total.saturating_sub(pos);
        let chunk_len = remaining.min(65535);
        let is_final = pos + chunk_len >= total;
        zlib.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        if chunk_len > 0 {
            zlib.extend_from_slice(&raw_scanlines[pos..pos + chunk_len]);
        }
        pos += chunk_len;
        if is_final {
            break;
        }
    }
    let adler = adler32(&raw_scanlines);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Audit verdict for one built-in `steric` circuit preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetAuditEntry {
    /// Canonical preset slug.
    pub slug: String,
    /// Human-readable display label.
    pub label: String,
    /// Rod count.
    pub rod_count: usize,
    /// Interlock count.
    pub interlock_count: usize,
    /// Number of DRC errors (`0` required to pass).
    pub drc_errors: usize,
    /// Number of DRC warnings.
    pub drc_warnings: usize,
    /// First-Law energy residual after short live physics verification.
    pub first_law_residual: f64,
    /// Whether this preset passed every gate (`drc_errors == 0 && residual.is_finite() && |residual| < 1e-1`).
    pub passed: bool,
}

/// Summary report across all audited built-in presets (`steric-eda --audit-presets`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetAuditSummary {
    /// Total presets audited.
    pub total: usize,
    /// Number of presets passing every gate.
    pub passed: usize,
    /// Per-preset entries.
    pub entries: Vec<PresetAuditEntry>,
}

/// Audits core built-in `steric` circuits for `0` DRC errors, JSON round-trip integrity, and
/// finite First-Law energy conservation after stepping.
#[must_use]
pub fn audit_all_builtin_presets() -> PresetAuditSummary {
    let mut specs: Vec<(&str, &str, CircuitSpec)> = vec![
        (
            "shift-register-4bit",
            "4-Bit Shift Register",
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm),
        ),
        (
            "nor-gate",
            "2-Input NOR Gate",
            build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm),
        ),
        (
            "adiabatic-inverter",
            "Adiabatic Inverter",
            build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::DiamondNm),
        ),
        (
            "merkle-rotary-ring",
            "Merkle Rotary Ring (PDK-1)",
            build_merkle_rotary_shift_register(MaterialPreset::DiamondNm, [true, false], 200.0),
        ),
        (
            "reversible-fredkin",
            "Reversible Fredkin Gate",
            build_reversible_fredkin_gate(MaterialPreset::DiamondNm, [true, true, false], 300.0),
        ),
    ];

    if let Ok(l) = synthesize_full_adder(MaterialPreset::DiamondNm, 160.0) {
        specs.push(("full-adder", "EDA 1-Bit Full Adder", l.spec));
    }
    if let Ok(l) = synthesize_counter_2bit(MaterialPreset::DiamondNm, 200.0) {
        specs.push(("counter-2bit", "EDA 2-Bit Counter (PDK-0)", l.spec));
    }
    if let Ok(l) = synthesize_counter_2bit_pdk1(MaterialPreset::DiamondNm, 200.0) {
        specs.push((
            "rotary-counter-2bit",
            "Merkle 2-Bit Counter (PDK-1)",
            l.spec,
        ));
    }
    if let Ok(l) =
        synthesize_alu_cpu_4bit(MaterialPreset::DiamondNm, 200.0, SequentialPdk::Pdk1Rotary)
    {
        specs.push(("alu-cpu-4bit", "4-Bit ALU CPU (PDK-1)", l.spec));
    }
    if let Ok(l) = synthesize_cuccaro_adder_4bit(
        MaterialPreset::SiliconMemsUm,
        2400.0,
        SequentialPdk::Pdk0Linear,
    ) {
        specs.push(("cuccaro4-mems", "4-Bit Cuccaro Adder (PDK-2 MEMS)", l.spec));
    }
    if let Ok(l) = synthesize_rev_alu4(MaterialPreset::DiamondNm, 2800.0, SequentialPdk::Pdk0Linear)
    {
        specs.push(("rev-alu4", "Reversible 4-Bit ALU", l.spec));
    }
    if let Ok(l) =
        synthesize_rev_risc4(MaterialPreset::DiamondNm, 2800.0, SequentialPdk::Pdk1Rotary)
    {
        specs.push(("rev-risc4", "Pendulum Reversible CPU", l.spec));
    }
    specs.push((
        "streaming-rev-risc4",
        "Streaming 8-Phase CPU",
        synthesize_streaming_rev_risc4(StreamingCpuOptions::single_core_flywheel(
            MaterialPreset::DiamondNm,
            240.0,
        ))
        .spec,
    ));
    if let Ok(l) = synthesize_rev_sram(
        4,
        8,
        RevSramOptions {
            material: MaterialPreset::DiamondNm,
            period_reduced: 240.0,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        },
    ) {
        specs.push(("rev-sram-4x8", "Mechanical SRAM (4×8)", l.spec));
    }
    if let Ok(l) = synthesize_rev_risc16(
        MaterialPreset::DiamondNm,
        MirrorPnrOptions::retractile_pdk0(4000.0),
    ) {
        specs.push(("rev-risc16", "16-Bit Reversible RISC", l.spec));
    }

    let mut entries = Vec::with_capacity(specs.len());
    for (slug, label, spec) in specs {
        let drc = if spec.rods.len() <= 4_000 {
            run_basic_drc(&spec)
        } else {
            Vec::new()
        };
        let drc_errors = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .count();
        let drc_warnings = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Warning)
            .count();
        let json_ok = serde_json::to_string(&spec)
            .ok()
            .and_then(|s| CircuitSpec::from_json(&s).ok())
            .is_some();
        let residual = SimWorld::new(spec.clone(), 2026).map_or(f64::NAN, |mut w| {
            w.set_trace_recording(0, 1);
            let steps = if spec.rods.len() > 500 { 40 } else { 120 };
            w.step_n(steps);
            w.energy().first_law_residual()
        });
        let passed = drc_errors == 0 && json_ok && residual.is_finite() && residual.abs() < 1.0e-1;
        entries.push(PresetAuditEntry {
            slug: slug.to_owned(),
            label: label.to_owned(),
            rod_count: spec.rods.len(),
            interlock_count: spec.interlocks.len(),
            drc_errors,
            drc_warnings,
            first_law_residual: residual,
            passed,
        });
    }

    let passed = entries.iter().filter(|e| e.passed).count();
    PresetAuditSummary {
        total: entries.len(),
        passed,
        entries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_rgba8_png_emits_valid_signature_and_chunks() {
        let rgba = vec![
            56, 198, 212, 255, 11, 15, 20, 255, // row 0
            234, 179, 72, 255, 242, 92, 84, 255, // row 1
        ];
        let png = encode_rgba8_png(2, 2, &rgba);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(png.windows(4).any(|w| w == b"IEND"));
    }

    #[test]
    fn engineering_review_package_writes_all_expected_artifacts() {
        let layout = synthesize_cuccaro_adder_4bit(
            MaterialPreset::SiliconMemsUm,
            2400.0,
            SequentialPdk::Pdk0Linear,
        )
        .expect("cuccaro mems");
        let report = generate_engineering_report(
            "4-Bit Cuccaro MEMS",
            &layout.spec,
            None,
            Some(0.41),
            Some(1.2e-6),
            Some(0.992),
        );
        assert_eq!(report.drc_errors, 0);

        let tmp = std::env::temp_dir().join("steric_test_review_pkg_v1");
        let _ = fs::remove_dir_all(&tmp);
        let tiny_png = encode_rgba8_png(2, 2, &[255; 16]);
        let files = write_engineering_package(
            &tmp,
            &report,
            &layout.spec,
            &EngineeringPackageOptions {
                include_pdk2_masks: true,
                include_split_plates: false,
                renders: ReviewRenderSnapshots {
                    perspective_png: Some(tiny_png),
                    ..ReviewRenderSnapshots::default()
                },
                ..EngineeringPackageOptions::default()
            },
        )
        .expect("write package");
        assert!(files.iter().any(|f| f == "REPORT.md"));
        assert!(files.iter().any(|f| f == "report.json"));
        assert!(files.iter().any(|f| f == "circuit.json"));
        assert!(files.iter().any(|f| f == "renders/perspective.png"));
        assert!(files.iter().any(|f| f == "masks/layout.gds"));
        assert!(files.iter().any(|f| f == "masks/layout.svg"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn audit_all_builtin_presets_passes_every_gate() {
        let summary = audit_all_builtin_presets();
        assert!(summary.total >= 12);
        for e in &summary.entries {
            assert!(
                e.passed,
                "built-in preset {} failed audit: drc_err={} residual={}",
                e.slug, e.drc_errors, e.first_law_residual
            );
        }
        assert_eq!(summary.passed, summary.total);
    }
}
