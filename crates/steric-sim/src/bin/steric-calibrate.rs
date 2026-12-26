//! `steric-calibrate` CLI: export runnable LAMMPS AIREBO calibration decks and fit compact
//! `steric-sim` parameters from MD PMF / drag CSV files, analytical diamondoid reference, or
//! macro 3D-printed incline-plane friction trials (`--incline`).

use std::env;
use std::fs;
use std::path::PathBuf;

use steric_sim::UnitScale;
use steric_sim::calibrate::{
    calibrate_diamond_profile, calibrate_polymer_incline_profile, export_lammps_diamond_deck,
    parse_incline_csv, parse_two_col_csv, synthetic_diamond_lj_pmf,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut export_dir: Option<PathBuf> = None;
    let mut pmf_csv: Option<PathBuf> = None;
    let mut drag_csv: Option<PathBuf> = None;
    let mut incline_csv: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut temp_k = 300.0_f64;
    let mut viscous_drag_kgps = 0.02_f64;
    let mut v_reg_mps = 0.01_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--export-lammps" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    export_dir = Some(PathBuf::from(p));
                }
            }
            "--pmf" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    pmf_csv = Some(PathBuf::from(p));
                }
            }
            "--drag" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    drag_csv = Some(PathBuf::from(p));
                }
            }
            "--incline" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    incline_csv = Some(PathBuf::from(p));
                }
            }
            "--viscous-drag" => {
                i += 1;
                if let Some(v) = args.get(i)
                    && let Ok(val) = v.parse::<f64>()
                {
                    viscous_drag_kgps = val;
                }
            }
            "--v-reg" => {
                i += 1;
                if let Some(v) = args.get(i)
                    && let Ok(val) = v.parse::<f64>()
                {
                    v_reg_mps = val;
                }
            }
            "--out" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_json = Some(PathBuf::from(p));
                }
            }
            "--temp-k" => {
                i += 1;
                if let Some(t) = args.get(i)
                    && let Ok(v) = t.parse::<f64>()
                {
                    temp_k = v;
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: steric-calibrate [--export-lammps DIR] [--pmf pmf.csv] [--drag drag.csv]\n\
                     \x20                       [--incline incline.csv] [--viscous-drag 0.02] [--v-reg 0.01]\n\
                     \x20                       [--temp-k 300] [--out calibrated.json]\n\
                     With --incline, fits macro PolymerMm Coulomb friction (mu_s, mu_k, sleeve preload N0)\n\
                     from incline-plane bench measurements (mass_kg,static_deg,kinetic_deg[,slide_accel_mps2]).\n\
                     Without --incline/--pmf/--drag, calibrates against the built-in analytical diamondoid LJ reference."
                );
                return;
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(dir) = export_dir {
        let deck = export_lammps_diamond_deck();
        if let Err(err) = fs::create_dir_all(&dir) {
            eprintln!("Failed to create {}: {err}", dir.display());
            std::process::exit(1);
        }
        let in_path = dir.join("in.steric_calibrate");
        let data_path = dir.join("diamond_gate.data");
        if let Err(err) = fs::write(&in_path, &deck.input_script)
            .and_then(|()| fs::write(&data_path, &deck.data_file))
        {
            eprintln!("Failed to write LAMMPS deck: {err}");
            std::process::exit(1);
        }
        println!(
            "Exported LAMMPS AIREBO deck ({} atoms) to:\n  {}\n  {}",
            deck.atom_count,
            in_path.display(),
            data_path.display()
        );
    }

    let profile = if let Some(path) = incline_csv {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("Failed to read {}: {err}", path.display());
                std::process::exit(1);
            }
        };
        let samples = match parse_incline_csv(&raw) {
            Ok(rows) => rows,
            Err(err) => {
                eprintln!("Incline CSV error: {err}");
                std::process::exit(1);
            }
        };
        match calibrate_polymer_incline_profile(
            "polymer-pla-incline-300k",
            format!("Incline-plane CSV ({})", path.display()),
            &samples,
            viscous_drag_kgps,
            v_reg_mps,
        ) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("Incline calibration failed: {err}");
                std::process::exit(1);
            }
        }
    } else {
        let scale = UnitScale::diamond_nm();
        let (pmf_samples, source_pmf) = if let Some(path) = pmf_csv {
            let raw = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to read {}: {err}", path.display());
                    std::process::exit(1);
                }
            };
            match parse_two_col_csv(&raw) {
                Ok(rows) => (rows, format!("LAMMPS CSV ({})", path.display())),
                Err(err) => {
                    eprintln!("PMF CSV error: {err}");
                    std::process::exit(1);
                }
            }
        } else {
            (
                synthetic_diamond_lj_pmf(scale),
                "Analytical H-diamond(100) 12-6 LJ steric wall".to_owned(),
            )
        };

        let drag_samples = if let Some(path) = drag_csv {
            let raw = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to read {}: {err}", path.display());
                    std::process::exit(1);
                }
            };
            match parse_two_col_csv(&raw) {
                Ok(rows) => rows,
                Err(err) => {
                    eprintln!("Drag CSV error: {err}");
                    std::process::exit(1);
                }
            }
        } else {
            // Default Drexler diamondoid phonon-drag calibration points (tau ~ 100 ps).
            vec![
                (2.0, 7.0e-13),
                (10.0, 3.5e-12),
                (25.0, 8.75e-12),
                (50.0, 1.75e-11),
            ]
        };

        match calibrate_diamond_profile(
            "diamond-100-calibrated",
            source_pmf,
            &pmf_samples,
            &drag_samples,
            temp_k,
        ) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("Calibration failed: {err}");
                std::process::exit(1);
            }
        }
    };

    println!("\n=== steric-calibrate profile ===");
    println!("Profile: {}", profile.name);
    println!("Source:  {}", profile.source);
    if let Some(pmf) = profile.pmf_fit {
        println!(
            "Steric PMF (linear):     k1 = {:.2} N/m | onset = {:.3} nm ({:.3} stroke) | RMSE = {:.3} nN | R^2 = {:.4}",
            pmf.stiffness_npm,
            pmf.onset_m * 1e9,
            pmf.onset_stroke,
            pmf.rmse_n * 1e9,
            pmf.r_squared
        );
    }
    if let Some(anh) = profile.anharmonic_pmf_fit {
        println!(
            "Steric PMF (anharmonic): k1 = {:.2} N/m | k3 = {:.2e} N/m^3 (beta = {:.2}/stroke^2) | RMSE = {:.3} nN | R^2 = {:.5}",
            anh.stiffness_npm,
            anh.cubic_stiffness_npm3,
            anh.cubic_ratio_per_stroke2,
            anh.rmse_n * 1e9,
            anh.r_squared
        );
    }
    if let Some(drag) = profile.drag_fit {
        println!(
            "Phonon Drag: gamma = {:.3e} kg/s | tau = {:.2} ps | R^2 = {:.4}",
            drag.drag_kgps,
            drag.damping_time_s * 1e12,
            drag.r_squared
        );
    }
    if let Some(inc) = profile.incline_fit {
        println!(
            "Incline Fit: mu_s = {:.4} | mu_k = {:.4} | N0 = {:.2} mN ({} samples)",
            inc.static_mu,
            inc.kinetic_mu,
            inc.sleeve_preload_n * 1e3,
            inc.sample_count
        );
        println!(
            "Residuals:   static RMSE = {:.3} mN (R^2 = {:.5}) | kinetic RMSE = {:.3} mN (R^2 = {:.5})",
            inc.static_rmse_n * 1e3,
            inc.static_r_squared,
            inc.kinetic_rmse_n * 1e3,
            inc.kinetic_r_squared
        );
    }

    if let Some(path) = out_json {
        match serde_json::to_string_pretty(&profile) {
            Ok(json) => {
                if let Err(err) = fs::write(&path, json) {
                    eprintln!("Failed to write {}: {err}", path.display());
                    std::process::exit(1);
                }
                println!("Wrote calibrated material JSON: {}", path.display());
            }
            Err(err) => {
                eprintln!("JSON serialization error: {err}");
                std::process::exit(1);
            }
        }
    }
}
