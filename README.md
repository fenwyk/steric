# steric

A reduced-order physics simulator ("Mechanical SPICE"), mechanical EDA pipeline, ground-truth MD calibration harness, and interactive 3D CAD workbench for nanomechanical rod logic (`PDK-0`) and Merkle rotary linkages (`PDK-1`).

## Crates

- **`steric-sim`** — Pure-Rust headless physics core: SI-boundary / reduced-unit BAOAB Langevin & Velocity-Verlet solver, smooth 2D steric interlock SDF potentials, compliant multi-phase power-clocks (`Retractile` & `FourPhasePipelined`), exact First-Law energy accounting, `diamond-nm` and `polymer-mm` regimes, `PDK-0` sliding-rod & `PDK-1` Merkle rotary circuits, adiabatic/thermal sweeps, and LAMMPS AIREBO / macro-friction calibration (`steric-calibrate`).
- **`steric-eda`** — Yosys `write_json` ingestion (combinational + sequential `$_DFF_P_`), dual-rail pure-inverting steric lowering & 4-phase loop balancing, zero-overpass 2-layer staircase-crossbar Place & Route, swept-AABB 3D mechanical DRC (linear & rotary), layout footprint/mass stats, and watertight ASCII STL export (`steric-eda`).
- **`steric-app`** — Interactive 3D CAD workbench built on `lumina-ui` + a custom shared-device `wgpu 31` instanced renderer (`foreign_viewport`), with GPU ID picking, 3D slice cutaways, collapsible timeline scrubber, and live adiabatic/thermal sweep charts.

## Quick Start

```bash
# Run all physics, calibration, and EDA verification tests
cargo test

# Run headless adiabatic dissipation & shift-register benchmarks
cargo run --release -p steric-sim --bin steric-bench

# Export a runnable LAMMPS AIREBO diamond(100) calibration deck & fit compact parameters
cargo run --release -p steric-sim --bin steric-calibrate -- --export-lammps ./md_deck --out calibrated.json

# Synthesize a Yosys JSON netlist (or built-in full-adder, counter2, acc4) to JSON + 3D-printable STL
cargo run --release -p steric-eda --bin steric-eda -- --builtin counter2 --stl counter2.stl
cargo run --release -p steric-eda --bin steric-eda -- --builtin acc4 --stl acc4.stl

# Launch the interactive 3D CAD workbench
cargo run --release -p steric-app
```
