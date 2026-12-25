# Changelog

All notable changes to `steric` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Phase 2 P1 — WebGPU Browser Target (`wasm32-unknown-unknown`) & Static Demo Bundle:**
  - Ported `steric-app` and `steric-eda` to `wasm32-unknown-unknown` using `web-time`, `lumina-engine/webgpu`, browser `<input type="file">` / `Blob` / pure-Rust Store-mode `.zip` split-plate STL export fallbacks (`platform_io`), and analytical CPU ray-OBB picking (`ray_pick_circuit`) to avoid blocking synchronous GPU readbacks on WebGPU.
  - Added [`web/index.html`](web/index.html) and [`web/Trunk.toml`](web/Trunk.toml) static WebGPU demo bundle launching directly into the 2-Tier 3D Mirror **Pendulum Reversible CPU**, plus a zero-warning `wasm32-unknown-unknown` CI gate.
- **Phase 2 P1 — Pendulum Reversible Assembler & Live Studio Editor (`steric-eda`, `steric-app`):**
  - Added `pendulum_asm` in `steric-eda`: full Pendulum ISA assembler (`ADD`, `SUB`, `XOR`, `ROTL`, `ROTR`, `SWAP`, `BNEZ`, `COMEFROM`, `NOP`), `.init` register directives, symbolic forward/backward branch labels, bijectivity validation with exact line/column spans, 4 starter reversible programs (`PENDULUM_TEMPLATES`), and a program-specialized zero-garbage 4-register 2-Tier 3D Mirror core (`synthesize_pendulum_program_core`, `run_pendulum_program_physical_step`).
  - Added the syntax-highlighted **Pendulum ASM** (`P`) bottom drawer tab in `steric-app` with inline diagnostics, `Assemble & Load`, `Step 1` / `Step 4`, `Reset`, synchronized `Forward (+1) | Reverse (-1)` direction control, live `(R0..R3, PC, BR)` telemetry, and exact reset verification badge.
