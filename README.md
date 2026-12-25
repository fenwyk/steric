# steric

A reduced-order physics simulator ("Mechanical SPICE"), mechanical EDA pipeline, ground-truth MD calibration harness, and interactive 3D CAD workbench for nanomechanical rod logic (`PDK-0`), Merkle rotary linkages (`PDK-1`), and sub-Landauer reversible computing.

## Crates

- **`steric-sim`** — Pure-Rust headless physics core: SI-boundary / reduced-unit BAOAB Langevin (128-level Ziggurat Gaussian thermal bath + inline steric fast-reject) & Velocity-Verlet solver, smooth $C^1$ 2D steric interlock SDF potentials, compliant multi-phase power-clocks (`Retractile` & `FourPhasePipelined`), exact First-Law energy accounting, `diamond-nm` and `polymer-mm` regimes, `PDK-0` sliding-rod, `PDK-1` Merkle rotary, and sub-`kT` reversible Fredkin/Bennett circuits, adiabatic/thermal sweeps, and LAMMPS AIREBO / macro-friction calibration (`steric-calibrate`).
- **`steric-eda`** — Built-in zero-dependency Verilog RTL subset compiler (`compile_verilog_to_circuit`, with automatic `yosys` fallback), Yosys `write_json` ingestion (combinational + sequential `$_DFF_P_`), dual-rail pure-inverting steric lowering, zero-latency fan-out legalization, barycenter track ordering, 2D folded racetrack & 4-row `S`-serpentine zero-overpass 3D Place & Route targeting `PDK-0` and `PDK-1`, swept-AABB 3D mechanical DRC (linear, rotary & crank-arm clearance), layout footprint/mass stats, and printable watertight ASCII STL export + `--split-plates` bed packer (`steric-eda`).
- **`steric-app`** — Interactive 3D CAD workbench built on `lumina-ui` + a custom shared-device `wgpu 31` instanced renderer (`foreign_viewport`), with an overflow-aware Studio toolbar, live **Verilog RTL** syntax-highlighted editor & one-click synthesis (`File › New / Compile Verilog…` / `V`), auto-generated interactive Input toggles & live Output bus readouts for any loaded `CircuitSpec`, live rod search/filtering, GPU ID picking, collapsible 3D slice cutaways, spring-animated bottom drawer (timeline scrubber, adiabatic & thermal stability sweeps with CSV export, Verilog RTL), native JSON circuit loader (`--load FILE.json` / `File › Open Circuit JSON…`), and printable single-file or flat-bed split-plate STL export.

## Quick Start

```bash
# Run all physics, calibration, reversible sub-kT, and EDA verification tests
cargo test --release --workspace

# Run headless adiabatic sub-kT (Fredkin & Bennett) & shift-register benchmarks
cargo run --release -p steric-sim --bin steric-bench

# Export a runnable LAMMPS AIREBO diamond(100) calibration deck & fit compact parameters
cargo run --release -p steric-sim --bin steric-calibrate -- --export-lammps ./md_deck --out calibrated.json

# Synthesize built-in designs (full-adder, counter2, acc4, alu4, risc4) onto PDK-0 or PDK-1
cargo run --release -p steric-eda --bin steric-eda -- --builtin counter2 --pdk pdk1 --material polymer --split-plates ./plates_counter2
cargo run --release -p steric-eda --bin steric-eda -- --builtin risc4 --pdk pdk1 --circuit risc4_pdk1.json

# Or synthesize Verilog RTL via Yosys (examples/verilog/{full_adder,counter_2bit,alu_cpu_4bit}.v)
./examples/verilog/synth.sh counter_2bit pdk1 polymer

# Launch the interactive 3D CAD workbench (or open any synthesized circuit JSON directly)
cargo run --release -p steric-app
cargo run --release -p steric-app -- --load risc4_pdk1.json
```

## Documentation

- [Physics & Unit Architecture](docs/PHYSICS_AND_UNITS.md) — SI/reduced scaling, BAOAB Langevin integration, First-Law audit, sub-Landauer Fredkin/Bennett scaling, and LAMMPS calibration.
- [Mechanical PDKs & EDA Pipeline](docs/PDK_AND_EDA.md) — `PDK-0` vs. `PDK-1` 4-bar rotary linkages, dual-rail `$_DFF_P_` sequential synthesis, 4-row `S`-serpentine floorplanning, swept-AABB DRC, and `--split-plates` 3D printing.
- [Large-Scale Reversible Computing Plan](docs/REVERSIBLE_COMPUTING_PLAN.md) — Roadmap (R1–R5) for constant-phase SCRL pipelined clocks, 2-tier 3D mirror uncompute P&R, Pendulum bijective RISC CPUs, and coupled high-$Q$ resonant flywheels.
- [M1 Architecture Specification](docs/M1_SPEC.md) — Original design specification and acceptance gates.
- [Verilog RTL Examples](examples/verilog/) — Combinational & sequential Verilog modules + Yosys synthesis script.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
