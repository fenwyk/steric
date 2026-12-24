# steric

A reduced-order physics simulator ("Mechanical SPICE"), mechanical EDA pipeline, and interactive 3D CAD workbench for nanomechanical rod logic and rotary linkage computing.

## Crates

- **`steric-sim`** — Pure-Rust headless physics core: SI-boundary / reduced-unit BAOAB Langevin & Velocity Verlet solver, smooth 2D steric interlock SDF potentials, compliant multi-phase power-clocks, exact First-Law energy accounting, `diamond-nm` and `polymer-mm` regimes, and `PDK-0` standard circuits.
- **`steric-eda`** — Circuit IR, mechanical Design Rule Checking (DRC), and (M2–M3) Yosys netlist ingestion, phase-aware synthesis, 3D Manhattan mechanical Place & Route, and STL/MD export.
- **`steric-app`** — Interactive 3D CAD workbench built on `lumina-ui` + a custom shared-device `wgpu 31` instanced renderer (`foreign_viewport`).

## Quick Start

```bash
# Run physics invariants & benchmark tests
cargo test -p steric-sim

# Run a headless adiabatic dissipation / BER sweep
cargo run --release -p steric-sim --bin steric-bench

# Launch the interactive 3D CAD workbench
cargo run --release -p steric-app
```
