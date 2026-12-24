//! Headless benchmark runner for `steric-sim`: prints adiabatic dissipation curves and shift-register audit.

use steric_sim::pdk0::{build_adiabatic_inverter, build_shift_register_4bit};
use steric_sim::{MaterialPreset, Regime, SimWorld, format_energy_si, format_freq_si};

fn main() {
    println!("=== steric-sim M1 Headless Benchmarks ===\n");

    println!("1) Adiabatic Inverter Dissipation Sweep (diamond-nm, 300 K reference kT):");
    println!(
        "  {:>10}  {:>12}  {:>14}  {:>12}",
        "T_clk (ps)", "f_clk", "Q_diss / op", "Q / kT(300K)"
    );
    for period in [20.0_f64, 40.0, 80.0, 160.0, 320.0, 640.0] {
        let mut spec = build_adiabatic_inverter(MaterialPreset::DiamondNm, false, period);
        spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        spec.dt_reduced = 0.005;
        let Ok(mut world) = SimWorld::new(spec, 7) else {
            return;
        };
        world.set_trace_recording(0, 1);
        let steps = (period / world.dt_reduced()).round() as u64;
        world.step_n(steps);
        world.reset_energy_counters();
        world.step_n(steps);

        let q_red = world.energy().cumulative_dissipation;
        let q_j = world.scale().energy_to_si(q_red);
        let q_kt = world.scale().energy_in_kt(q_red, 300.0);
        let freq_hz = world.scale().freq_to_si(1.0 / period);
        println!(
            "  {:>10.1}  {:>12}  {:>14}  {:>10.4} kT",
            period,
            format_freq_si(freq_hz),
            format_energy_si(q_j),
            q_kt
        );
    }

    println!("\n2) 4-Phase 4-Bit Shift Register (diamond-nm @ 300 K, pattern 1011):");
    let spec = build_shift_register_4bit(
        MaterialPreset::DiamondNm,
        [true, false, true, true],
        200.0,
        0.0,
    );
    if let Ok(mut world) = SimWorld::new(spec, 2026) {
        world.set_trace_recording(0, 1);
        let period = world.clock().period_reduced;
        let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
        let offset = (0.37 * period / world.dt_reduced()).round() as u64;
        world.step_n(offset);
        for cycle in 0..4 {
            let mut bits = String::new();
            for cell in 0..4 {
                let b = world
                    .rod_snapshot(cell * 4)
                    .and_then(|s| s.logic_level)
                    .map_or('X', |v| if v { '1' } else { '0' });
                bits.push(b);
            }
            let e = world.energy();
            println!(
                "  cycle {cycle}: bits = {bits} | residual = {:.2e} | Q_total = {:.2} kT",
                e.first_law_residual(),
                world.scale().energy_in_kt(e.cumulative_dissipation, 300.0)
            );
            world.step_n(steps_per_cycle);
        }
    }
}
