# steric

A reduced-order physics simulator ("Mechanical SPICE"), mechanical EDA pipeline, ground-truth MD calibration harness, and interactive 3D CAD workbench for nanomechanical rod logic (`PDK-0`) and Merkle rotary linkages (`PDK-1`).

## Crates

- **`steric-sim`** — Pure-Rust headless physics core: SI-boundary / reduced-unit BAOAB Langevin & Velocity-Verlet solver, smooth 2D steric interlock SDF potentials, compliant multi-phase power-clocks (`Retractile` & `FourPhasePipelined`), exact First-Law energy accounting, `diamond-nm` and `polymer-mm` regimes, `PDK-0` sliding-rod & `PDK-1` Merkle rotary circuits, adiabatic/thermal sweeps, and LAMMPS AIREBO / macro-friction calibration (`steric-calibrate`).
- **`steric-eda`** — Yosys `write_json` ingestion (combinational + sequential `$_DFF_P_`), dual-rail pure-inverting steric lowering & 4-phase loop balancing, zero-overpass 3D Place & Route targeting both `PDK-0` (linear sliding rods) and `PDK-1` (Merkle 4-bar rotary cranks with zero sliding sleeves), swept-AABB 3D mechanical DRC (linear, rotary & crank-arm clearance), layout footprint/mass stats, and printable watertight ASCII STL export with slotted U-channels, cylindrical pivot pins, snap-fit carrier frames, and 4-phase side camshafts (`steric-eda`).
- **`steric-app`** — Interactive 3D CAD workbench built on `lumina-ui` + a custom shared-device `wgpu 31` instanced renderer (`foreign_viewport`), with GPU ID picking, 3D slice cutaways, collapsible timeline scrubber, live adiabatic/thermal sweep charts, programmable 4-bit ALU CPU controls, native JSON circuit loader (`--load FILE.json` / `Open JSON…`), and one-click printable `Export STL…`.

## Quick Start

```bash
# Run all physics, calibration, and EDA verification tests
cargo test

# Run headless adiabatic dissipation & shift-register benchmarks
cargo run --release -p steric-sim --bin steric-bench

# Export a runnable LAMMPS AIREBO diamond(100) calibration deck & fit compact parameters
cargo run --release -p steric-sim --bin steric-calibrate -- --export-lammps ./md_deck --out calibrated.json

# Synthesize a Yosys JSON netlist (or built-in full-adder, counter2, acc4, alu4) onto PDK-0 or PDK-1
cargo run --release -p steric-eda --bin steric-eda -- --builtin counter2 --pdk pdk1 --material polymer --split-plates ./plates_counter2
cargo run --release -p steric-eda --bin steric-eda -- --builtin alu4 --pdk pdk1 --circuit alu4_pdk1.json --stl alu4_pdk1.stl

# Or synthesize Verilog RTL via Yosys (examples/verilog/{full_adder,counter_2bit,alu_cpu_4bit}.v)
./examples/verilog/synth.sh counter_2bit pdk1 polymer

# Launch the interactive 3D CAD workbench (or open any synthesized circuit JSON directly)
cargo run --release -p steric-app
cargo run --release -p steric-app -- --load alu4_pdk1.json
```
