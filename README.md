![steric — Mechanical SPICE, reversible EDA & 3D CAD for sub-Landauer nanomechanical computing](docs/assets/banner.png)

# steric

A reduced-order physics simulator ("Mechanical SPICE"), mechanical EDA pipeline, ground-truth MD & tribology calibration harness, and interactive 3D CAD workbench for nanomechanical diamondoid rod logic (`PDK-0`), Merkle rotary linkages (`PDK-1`), monolithic SOI silicon MEMS flexures (`PDK-2`), and sub-Landauer reversible computing.

![steric Lattice Dark workbench showing the 8-Phase Streaming Reversible CPU with Resonant Flywheel and live Timeline Scrubber](docs/assets/workbench.png)

## Crates

- **`steric-sim`** — Pure-Rust headless physics core: SI-boundary / reduced-unit BAOAB Langevin (128-level Ziggurat Gaussian thermal bath + static CSR interlock adjacency + optional `parallel` Rayon multi-threading + optional `gpu` WGSL `wgpu 31` zero-scatter CSR compute backend with GPU-native coupled `ResonantFlywheel` dynamics and deterministic 2-level parallel energy/contact tree reductions scaling to **`1,000,000+` (`1M`) rods** at **265.8 M rod-steps/s** with zero CPU→GPU render uploads) & Velocity-Verlet solver, smooth $C^1$ 2D steric interlock SDF potentials, compliant multi-phase power-clocks (`Retractile`, `FourPhasePipelined`, and constant 8-phase `ReversiblePipelined` with adiabatically modulated holding detents), optional coupled high-$Q$ `ClockDriveMode::ResonantFlywheel` rotational DOF with elastic energy recycling telemetry, exact First-Law energy accounting, fault-injection harness (`inject_thermal_bit_flip`) and periodic **Entropy-Scrub / Cooling Checkpoints** (`ScrubGroup::TmrDualRail`, `ScrubGroup::DualRailParity`, `SimWorld::scrub_entropy_checkpoint`), LAMMPS AIREBO-calibrated `diamond-nm`, monolithic SOI compliant-flexure `mems-um` (`MaterialPreset::SiliconMemsUm`, `Regime::MemsFlexure`), and incline-plane FDM PLA-calibrated `polymer-mm` (`data/calibration/`) regimes, `PDK-0` sliding-rod, `PDK-1` Merkle rotary, `PDK-2` silicon MEMS flexure, and sub-`kT` reversible Fredkin/Bennett/pipelined circuits, adiabatic/thermal sweeps, and LAMMPS AIREBO / macro incline-plane friction calibration (`steric-calibrate --incline`).
- **`steric-eda`** — Built-in zero-dependency Verilog RTL subset compiler (`compile_verilog_to_circuit`, with automatic native `yosys` fallback), pure-Rust **Janus** structured reversible language compiler (`compile_janus`: `procedure`, `call`/`uncall` exact syntactic inversion, `local`/`delocal`, `if/then/fi`, `from/do/until`, `+=`, `-=`, `^=`, `<=>`, SRAM `m[r]`), Yosys `write_json` ingestion (combinational + sequential `$_DFF_P_`), Automated Bennett Compute–Copy–Uncompute synthesis (`PebbleSchedule::Linear` and `LogSpace`), native bijective gate IR (`RevNetlist` with `Cnot`, `Toffoli`, `Fredkin`, `Peres`, `Swap`, `.real` RevLib parser/exporter, 1-ancilla Cuccaro adder, `rev_alu4`/`rev_alu16`, Pendulum bijective `rev_risc4`/`rev_risc16` CPUs, parameterized 2-Tier 3D Mirror rotary shift-loop mechanical SRAM `synthesize_rev_sram(words, bits)` + addressable Fredkin `EXCH` / Toffoli `XORL` port `synthesize_rev_sram_with_port` + co-synthesized `rev_risc16_soc`, the **Pendulum Assembly** compiler `assemble_pendulum` with `.mem` / `EXCH` / `XORL` memory instructions + program-specialized 4-register 2-Tier 3D Mirror core `synthesize_pendulum_program_core`, the autonomous **8-Phase Streaming Reversible CPU** `synthesize_streaming_rev_risc4`, the **Unified 8-Phase Streaming Programmable Computer + Coupled `rev_sram`** `synthesize_streaming_computer` / `synthesize_streaming_rev_risc16` with optional Triple-Modular Redundancy spanning both CPU registers and SRAM words, and the **Autonomous Stored-Program 8-Phase Reversible Computer** `synthesize_autonomous_computer` with on-fabric `PC`/`BR`/`DIR`, mask-programmed steric Instruction ROM, physical `BNEZ`/`COMEFROM` zero-comparator, and 1-pass Fredkin-routed mechanical SRAM running autonomously off one `Q = 1e6` resonant flywheel with zero host stepping), 2-Tier 3D Mirror Place & Route (`z = 0.0 / 0.52` Forward `F`, vertical Z-coupler pins at `z = 1.06`, `z = 1.60 / 2.12` Mirror `F⁻¹`), dual-rail 4-phase sequential synthesis, 4-row `S`-serpentine floorplanning targeting `PDK-0`, `PDK-1`, and `PDK-2` (monolithic SOI silicon MEMS flexures), swept-AABB 4-layer 3D mechanical, `Pdk2MemsRules` lithographic flexure/etch-release, and static uncompute-balance DRC, layout footprint/mass stats, and printable watertight 2-manifold "Desktop Fab" ASCII STL export + compact `<= 220×220 mm` `--split-plates` bed packer (elephant-foot chamfers, snap-fit housing dowels + top cap, hand-crank camshafts, and `0.15 / 0.25 / 0.35 mm` rod-clearance coupon with `audit_ascii_stl_mesh` verification).
- **`steric-app`** — Interactive 3D CAD workbench built on `lumina-ui` + a custom shared-device `wgpu 31` instanced renderer (`foreign_viewport`) with live animated **3D Resonant Flywheel Rotor & Phase-Offset Eccentric Camshaft** visualization and zero-copy WGSL GPU compute integration (with non-blocking double-buffered async GPU `Heat`, `Contacts`, `Flywheel Scope`, `Landauer Gauge`, and selected-rod Inspector telemetry for `>= 1,024`-rod kinematic and coupled flywheel circuits up to `100k+`-rod wafer fabrics), compiling to both native desktop and a size-optimized zero-install **WebGPU (`wasm32-unknown-unknown`)** browser showcase (`2.86 MiB` gzipped via [`web/`](web/)) with a collapsible floating **Guided Tour** switcher (`?tour=pendulum|streaming|mems|gpu100k`), featuring an overflow-aware **Lattice**-themed toolbar (`Diamond (nm)`, `Silicon MEMS (µm)`, `Polymer (mm)` scales, unified with [`eutactic`](https://github.com/fenwyk/eutactic) across Dark, Light, and WCAG AAA High-Contrast modes), built-in **Pendulum Reversible CPU**, **Autonomous Janus CPU**, **Streaming Computer + SRAM**, **Streaming 8-Phase CPU**, **Mechanical SRAM (8×16)**, **16-Bit Reversible RISC**, **100k-Rod GPU Fabric**, **Reversible 4-Bit ALU**, and **4-Bit Cuccaro Adder** presets, live **Verilog RTL** (`V`) and **Pendulum ASM / Janus** (`P`) syntax-highlighted editors (including `EXCH`, `XORL`, `.mem`, `procedure`/`call`/`uncall`, `from`/`do`/`until`, **Autonomous ROM** synthesis, and live `SRAM=[M0..M3]` readouts) with inline diagnostics, starter programs, and one-click synthesis/assembly, auto-generated interactive Input toggles, live Output bus readouts, and `Forward (+1) | Reverse (-1)` direction control for bijective processors, live rod search/filtering, GPU ID picking (native) & analytical ray-OBB picking (WebGPU), 3D Tier Cutaway presets (`Both`, `Forward (F)`, `Mirror (F⁻¹)`), live **Landauer Gauge** (`Q_diss / (kT ln 2)`), spring-animated bottom drawer (timeline scrubber, adiabatic & thermal stability sweeps with CSV export, Verilog RTL, **Flywheel Scope**, and **Pendulum ASM**), native/browser JSON circuit loader (`--load FILE.json`), and printable single-file or flat-bed split-plate STL export (auto-bundled as `.zip` in the browser).

## Quick Start

```bash
# Run all physics, calibration, reversible sub-kT (R1-R5), and EDA verification tests
cargo test --release --workspace
cargo test --release -p steric-sim --features parallel

# Run headless adiabatic sub-kT (Fredkin & Bennett) & shift-register benchmarks
cargo run --release -p steric-sim --bin steric-bench

# Export a runnable LAMMPS AIREBO diamond(100) calibration deck & fit compact parameters,
# or fit macro PolymerMm Coulomb friction from incline-plane trials
cargo run --release -p steric-sim --bin steric-calibrate -- --export-lammps ./md_deck --out calibrated.json
cargo run --release -p steric-sim --bin steric-calibrate -- --incline data/calibration/polymer_pla_incline.csv --out polymer_pla.json

# Synthesize built-in designs (full-adder, counter2, acc4, alu4, risc4, cuccaro1, cuccaro4, rev_fredkin, rev_alu4, rev_risc4, rev_sram, rev_sram_port, streaming_rev_risc4, streaming_computer, streaming_rev_risc16, autonomous_computer)
cargo run --release -p steric-eda --bin steric-eda -- --builtin autonomous_computer --circuit autonomous_janus.json
cargo run --release -p steric-eda --bin steric-eda -- --janus program.janus --circuit program_auto.json
cargo run --release -p steric-eda --bin steric-eda -- --builtin streaming_computer --circuit streaming_computer.json
cargo run --release -p steric-eda --bin steric-eda -- --builtin rev_risc4 --pdk pdk1 --circuit rev_risc4_pdk1.json
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --pdk pdk2
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --material polymer --split-plates ./plates_cuccaro1

# Or ingest any drop-in CalibratedMaterial JSON from steric-calibrate or eutactic calibrate-steric
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --material-json data/calibration/eutactic_pdk0_delta_300k.json
cargo run --release -p steric-app -- --material-json data/calibration/diamond_100_airebo_300k.json

# Or compile any Yosys JSON combinational block via Automated Bennett Reversible synthesis, or ingest RevLib .real files
cargo run --release -p steric-eda --bin steric-eda -- --yosys design.json --bennett --circuit design_rev.json
cargo run --release -p steric-eda --bin steric-eda -- --real circuit.real --circuit circuit_rev.json

# Launch the interactive 3D CAD workbench (or open any synthesized circuit JSON directly)
cargo run --release -p steric-app
cargo run --release -p steric-app -- --load rev_risc4_pdk1.json

# Verify WebGPU / wasm32 build and build the zero-install browser demo bundle (requires Trunk)
cargo check --target wasm32-unknown-unknown --workspace
(cd web && trunk build --release)
```

## Documentation

- [Physics & Unit Architecture](docs/PHYSICS_AND_UNITS.md) — SI/reduced scaling, BAOAB Langevin integration, First-Law audit, sub-Landauer Fredkin/Bennett scaling, and LAMMPS calibration.
- [Mechanical PDKs & EDA Pipeline](docs/PDK_AND_EDA.md) — `PDK-0` vs. `PDK-1` 4-bar rotary linkages, dual-rail `$_DFF_P_` sequential synthesis, 4-row `S`-serpentine floorplanning, swept-AABB DRC, and `--split-plates` 3D printing.
- [Large-Scale Reversible Computing Plan](docs/REVERSIBLE_COMPUTING_PLAN.md) — Implemented roadmap (R1–R5) for constant-phase SCRL pipelined clocks, 2-tier 3D mirror uncompute P&R, Pendulum bijective RISC CPUs, and coupled high-$Q$ resonant flywheels.
- [Phase 2 Roadmap](docs/PHASE2_ROADMAP.md) — Shipped frontiers (P1–P4): browser WebGPU (`wasm32`) demo + interactive Pendulum assembly runner, autonomous 8-phase streaming reversible CPU + entropy-scrub checkpoints, 3D visual flywheel & LAMMPS AIREBO MD calibration, and WGSL GPU compute scaling (`100k+` rods) + mechanical SRAM & `rev_risc16`.
- [Phase 3 Roadmap](docs/PHASE3_ROADMAP.md) — Shipped frontiers (P3-A–P3-D): GPU-native coupled resonant flywheel + parallel reductions + `1M`-rod scaling, unified 8-phase streaming programmable computer + live `rev_sram` memory bus, printable hand-crank Desktop Fab kit, and `PDK-2` silicon MEMS flexures + WebGPU Guided Tour showcase.
- [Phase 4 Roadmap](docs/PHASE4_ROADMAP.md) — Active frontiers (P4-A–P4-D): closed-loop `eutactic` ↔ `steric` material ingestion + anharmonic cubic steric wall (`P4-A` shipped), autonomous stored-program Janus computer (`P4-B` shipped), GPU-native TMR entropy-scrub multi-core wafer, and `PDK-2` binary GDSII tapeout.
- [M1 Architecture Specification](docs/M1_SPEC.md) — Original design specification and acceptance gates.
- [Verilog RTL Examples](examples/verilog/) — Combinational & sequential Verilog modules + Yosys synthesis script.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.
