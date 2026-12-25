# Changelog

All notable changes to `steric` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Phase 2 P3 (MD Calibration & Shader Hardening) — Real LAMMPS AIREBO Diamond(100) Calibration Archive (`steric-sim`, `data/calibration/`, `steric-app`):**
  - Executed real 320-atom H-diamond(100) steric contact PMF and 432-atom periodic `C(100)-(1×1):2H` 300 K free-coast phonon-drag ringdown simulations in LAMMPS `20260930-update2` (`pair_style airebo 3.0 1 1`, `CH.airebo`), archiving raw CSVs, fitted JSON, and provenance under [`data/calibration/`](data/calibration/).
  - Fixed `export_lammps_diamond_deck()` to measure exact Newton's 3rd-Law reaction force via `fix holdA rodA setforce` (`-f_holdA[3]`) instead of unsupported `compute group/group` under `pair_style airebo`, fixed `parse_two_col_csv()` to accept `#` provenance comments above CSV headers, wired fitted AIREBO constants (`k_steric = 80.34 N/m`, `onset = 0.219 stroke`, `γ = 5.928e-13 kg/s`, `τ = 59.04 ps`) + `CalibratedMaterial::diamond_100_airebo_300k()` / `MaterialPreset::calibration_provenance()`, and added a CI gate asserting `< 5%` relative PMF RMS error (`3.14%`, `R² = 0.9876`).
  - Fixed a WGSL reserved keyword (`target` → `dev_col`) in `shaders.wgsl` and added a permanent `naga` parse+validate unit test (`wgsl_shader_parses_and_validates`) in `steric-app`.
- **Phase 2 P3 (Visual Slice) — Live Animated 3D Flywheel Rotor & Phase-Offset Eccentric Camshaft (`steric-app`):**
  - Added procedural `build_cylinder_y` and hollow chamfered `build_flywheel_rim_y` CAD meshes (`mesh.rs`) and instanced external power-clock rendering (`renderer.rs`, `shaders.wgsl`) driven live by `SimWorld::flywheel_state()` (and synced during timeline scrubbing), displaying the spoked flywheel rotor, rim speed-deviation sheen (warm load dip vs. emerald elastic energy return), horizontal axle, static bearing blocks, and up to 8 phase-offset eccentric camshaft lobes beside the circuit with guaranteed clearance.
- **Phase 2 P2 — Autonomous 8-Phase Streaming Reversible CPU & Periodic Entropy-Scrub Checkpoints (`steric-sim`, `steric-eda`, `steric-app`):**
  - Added hierarchical cooling checkpoints (`checkpoint.rs`, `ScrubGroup::TmrDualRail`, `ScrubGroup::DualRailParity`, `EntropyScrubTracker`, `SimWorld::scrub_entropy_checkpoint`) with honest Landauer syndrome-erasure accounting (`EnergyTelemetry::entropy_scrub_dissipation`) and First-Law energy re-closure after healing injected thermal bit flips.
  - Added `streaming_cpu.rs` (`synthesize_streaming_rev_risc4`, CLI `--builtin streaming_rev_risc4` / `streaming_rev_risc4_tmr`, and the **Streaming 8-Phase CPU** preset in `steric-app`): a 16-stage (`2 × 8` phases) closed-loop 2-Tier 3D Mirror reversible Fibonacci CPU (`302` rods single-core / `906` rods TMR) running on `ClockTopology::ReversiblePipelined` under a coupled `Q = 1e6` `ResonantFlywheel` with 0 DRC errors/warnings, `< 0.50 kT/gate-op`, `> 98%` adiabatic flywheel energy recycling, and live TMR fault healing at 300 K.
- **Phase 2 P1 — WebGPU Browser Target (`wasm32-unknown-unknown`) & Static Demo Bundle:**
  - Ported `steric-app` and `steric-eda` to `wasm32-unknown-unknown` using `web-time`, `lumina-engine/webgpu`, browser `<input type="file">` / `Blob` / pure-Rust Store-mode `.zip` split-plate STL export fallbacks (`platform_io`), and analytical CPU ray-OBB picking (`ray_pick_circuit`) to avoid blocking synchronous GPU readbacks on WebGPU.
  - Added [`web/index.html`](web/index.html) and [`web/Trunk.toml`](web/Trunk.toml) static WebGPU demo bundle launching directly into the 2-Tier 3D Mirror **Pendulum Reversible CPU**, plus a zero-warning `wasm32-unknown-unknown` CI gate.
- **Phase 2 P1 — Pendulum Reversible Assembler & Live Studio Editor (`steric-eda`, `steric-app`):**
  - Added `pendulum_asm` in `steric-eda`: full Pendulum ISA assembler (`ADD`, `SUB`, `XOR`, `ROTL`, `ROTR`, `SWAP`, `BNEZ`, `COMEFROM`, `NOP`), `.init` register directives, symbolic forward/backward branch labels, bijectivity validation with exact line/column spans, 4 starter reversible programs (`PENDULUM_TEMPLATES`), and a program-specialized zero-garbage 4-register 2-Tier 3D Mirror core (`synthesize_pendulum_program_core`, `run_pendulum_program_physical_step`).
  - Added the syntax-highlighted **Pendulum ASM** (`P`) bottom drawer tab in `steric-app` with inline diagnostics, `Assemble & Load`, `Step 1` / `Step 4`, `Reset`, synchronized `Forward (+1) | Reverse (-1)` direction control, live `(R0..R3, PC, BR)` telemetry, and exact reset verification badge.
