# `steric` — Phase 4 Roadmap (Autonomous Mechanical Computing, Atomistic Co-Design & Foundry Tapeout)

> **Status:** Active — **P4-A, P4-B & P4-D Complete**, remaining: **P4-C** (Follow-on to M1–M11, Reversible Milestones R1–R5, Phase 2 P1–P4, and Phase 3 P3-A–P3-D)

---

## Execution Order

```text
P4-A (Closed-Loop eutactic <-> steric Material Ingestion & Anharmonic Steric Contact Law)
  ├─► P4-B (Autonomous Stored-Program 8-Phase Computer: On-Fabric PC/BR/ROM/BNEZ + Janus Compiler)
  ├─► P4-C (GPU-Native TMR Entropy-Scrub Kernels & Multi-Core Network-on-Rod Wafer Fabric)
  └─► P4-D (Foundry & Desktop Fab Tapeout: PDK-2 Binary GDSII + SVG Masks & Exploded Assembly Viewer)
```

---

## P4-A — Closed-Loop `eutactic` ↔ `steric` Material Ingestion & Anharmonic Steric Contact Law ✅ Complete

**Shipped Results:**
- **Conservative Cubic Anharmonic Steric Contact Law (`steric-sim` CPU + WGSL GPU):**
  - Added explicit `StericWallLaw::{Linear, AnharmonicCubic { cubic_ratio_per_stroke2 }}` (`F(p) = k1*p + k3*p^3`, `U(p) = 0.5*k1*p^2 + 0.25*k3*p^4`) across `steric.rs` (`eval_steric_box_with_cubic`), `model.rs` (`CircuitSpec::steric_wall_law`), `solver.rs` (all 4 CPU/CSR/Rayon loops), and `gpu.rs` / `physics.wgsl` (packing `is_rod_a` into bit 31 of `other_seg_flag` so `GpuCsrInterlock` stays strictly 32 bytes with zero VRAM overhead at `1M` rods).
  - Added exact 2-variable NNLS anharmonic PMF fitter (`AnharmonicPmfFit`, `fit_steric_pmf_anharmonic`), cutting real 320-atom LAMMPS AIREBO H-diamond(100) PMF relative RMSE by **3.8×** from `3.14%` (`0.129 nN`, `R² = 0.9876`) down to **`0.83%` (`0.034 nN`, `R² = 0.99911`, `k1 = 41.21 N/m`, `k3 = 1.13e22 N/m³`, `β = 43.74 / stroke²`)**.
- **Closed-Loop `eutactic` ↔ `steric` Material Ingestion (`steric-sim`, `steric-eda`, `steric-app`, `data/calibration/`):**
  - Added `CalibratedMaterial::{from_json, to_json_pretty, effective_wall, apply_to_circuit, eutactic_pdk0_delta_300k, silicon_mems_soi}` with exact Newton force-balance clock-drive capping (`p_max = 0.075` strokes) and automatic SI unit rescaling (`mass_kg`, `stiffness_npm`, `detent_barrier_j`, flywheel inertia).
  - Exported and archived a real 2,215-atom `eutactic` Two-Scale Conservative Neural Δ-Solver fixture (`data/calibration/eutactic_pdk0_delta_300k.json`: `k1 = 153.06 N/m`, `M0 = 1.522e-23 kg`, `τ = 44.73 ps`) and refreshed `data/calibration/diamond_100_airebo_300k.json` with anharmonic cubic coefficients.
  - Wired `--material-json FILE.json` into both `steric-eda` and `steric-app`, and added File → **Load Calibrated Material…** (desktop `rfd` + `wasm32` `<input type="file">`) plus an Inspector **Calibration & Contact Wall** A/B switcher (`Preset Default`, `AIREBO Anharmonic`, `eutactic Δ-NN (2,215 atoms)`, `SOI Silicon MEMS`, `FDM PLA Incline`, `Load Material JSON…`).
- **Verified P4-A Gates:**
  - `p4a_gate_anharmonic_airebo_below_1pct_and_closed_loop_eutactic_ingestion`: `< 1%` AIREBO anharmonic PMF RMSE (`0.83%`), First-Law residual `< 1e-4`, 4/4 NOR truth table and conservative Fredkin swap under both AIREBO Anharmonic and `eutactic` Δ-NN profiles.
  - `p4a_gate_anharmonic_cubic_wall_gpu_matches_cpu_f64_oracle`: live Apple Metal GPU anharmonic cubic wall matches `f64` CPU oracle to **`max_dq = 9.239e-6` stroke** and **`8.376e-5` relative steric energy** (`0.00984` vs `0.00984`) across `10,000` steps.

---

## P4-B — Autonomous Stored-Program 8-Phase Computer & Structured Reversible Language (`Janus` → Pendulum) ✅ Complete

**Shipped Results:**
- **Pure-Rust Janus Structured Reversible Language Compiler (`crates/steric-eda/src/janus.rs`):**
  - Added recursive-descent lexer/parser, bijectivity static validator with exact 1-based `(line, col, len)` spans, scoped `local`/`delocal` zero-ancilla verifier, compile-time acyclic inliner, exact syntactic program inverter (`uncall`), and 1-to-1 symbolic lowering to `PendulumProgram` + `PendulumProgram::pad_to_rom_len` modular branch-offset remapping (`rom_len ∈ {4, 8, 16}`).
  - Supports `init`, `mem` (keyed or `[v0, v1, v2, v3]`), `procedure`, `call`/`uncall`, `local`/`delocal`, reversible updates (`+=`, `-=`, `^=`, `<=>`, `^= m[r]`, `<=> m[r]`, `rotl`, `rotr`, `skip`), and zero-history reversible control flow (`if rC == 0 then ... fi rC == 0`, `from rC == 0 do ... until rC == 0`) lowering directly to paired `BNEZ`/`COMEFROM`, plus 4 starter `JANUS_TEMPLATES` (`Bijective Fibonacci Loop`, `SRAM Array Loop Accumulator`, `Bennett Compute / Uncall Proof`, `Conditional Swap (if / fi)`).
- **Autonomous Stored-Program 8-Phase Reversible Computer (`crates/steric-eda/src/autonomous_computer.rs`):**
  - Synthesizes a completely self-driving 2-Tier 3D Mirror 8-phase computer onto one unified `CircuitSpec` under one shared `Q = 1e6` `ResonantFlywheel` with **zero host control stepping during execution**: circulating `R0..R3`, `cin`, `M0..M3` (1-pass conservative Fredkin 4-to-1 binary word-routed mechanical SRAM bank), `PC` (`2..=4` bits), `BR` (`2..=4` bits), and `ACTIVE` thread-valid token, plus a single physical `DIR` direction lever.
  - Implements exact forward/reverse symmetry in 5 zero-garbage blocks: Block 1 Reverse Pre-Step (`DIR == 1`: `PC <- (PC - step(BR)) mod rom_len`), Block 2 MSB-first binary `Split` one-hot `PC` decode + mask-programmed bijective CNOT steric ROM + `DIR` opcode modulation (`ADD <-> SUB`, `ROTL <-> ROTR`), Block 3 pipelined Beneš routers + zero-history `BNEZ`/`COMEFROM` non-zero comparator + parallel 7-stage Cuccaro/`XOR`/`SWAP`/`EXCH`/`XORL` datapath, Block 4 Mirror ROM Uncompute (`Unsplit` + zero-clamps), and Block 5 Forward Post-Step (`DIR == 0`: `PC <- (PC + step(BR)) mod rom_len`).
  - Added live GPU `ConstantTarget` update (`GpuSimWorld::set_constant_input`) and `1024`-step command-buffer batching in `steric-sim::gpu` (`312.6 M segment-steps/s` on Apple Metal), `--janus FILE.janus` & `--builtin autonomous_computer` in `steric-eda`, and the **Autonomous Janus CPU** preset + **Pendulum ASM | Janus** switcher, syntax highlighter, and **Autonomous ROM** synthesis button in `steric-app`.
- **Verified P4-B Gates:**
  - `p4b_gate_autonomous_computer_drc_clean_zero_errors_zero_warnings`: **`0` DRC errors and `0` DRC warnings** across all 4 compiled Janus templates (`19,177` to `25,710` rods, `max_fanout <= 6`, balanced Tier-0 / Z-coupler / Tier-1 mirror stacks).
  - `verify_interlock_graph_bijective_forward_and_reverse_all_janus_templates`: **128/128** autonomous passes (16 forward + `DIR` flip + 16 reverse per template) match `PendulumState::step_arch` bit-for-bit across all 4 Janus templates with zero non-complementary dual-rail pairs and zero ancilla leaks.
  - `p4b_gate_autonomous_adiabatic_sub_landauer_energy_audit_gpu`: **`0.2896 kT/op`** (`< 0.50 kT/op`, `42%` below Landauer `kT ln 2`) and **`100.00%` flywheel energy recycling** at `T = 2400 T0` (`41.7 MHz`) on the 19,177-rod Janus Fibonacci computer (`rel_residual = 3.3e-3` over `1.5M` `f32` GPU steps).
  - `p4b_gate_janus_autonomous_loop_and_sram_runs_forward_and_reverses_on_dir_flip_gpu`: compiled Janus loop + SRAM program (`17,865` rods, `22` cycles/pass) runs 3 autonomous forward passes (`COMEFROM`, `ADD`, `BNEZ` backward jump `PC: 2 -> 0`, `BR = 2`) on live 300 K Metal GPU with zero host control updates, flips **only** the physical `DIR` lever during `u = 0.00..0.09`, and reverses 3 autonomous passes back to exact initial `(PC=0, BR=0, R0..R3=[0,1,8,0], M0..M3=[3,5,2,4], cin=false, active=true)` (`89.26%` flywheel recycling at fast 714 MHz clock).

---

## P4-C — GPU-Native TMR Entropy-Scrub Kernels & Multi-Core Network-on-Rod (`NoR`) Wafer Fabric

- Port `ScrubGroup::TmrDualRail` and `DualRailParity` majority-vote healing + Landauer syndrome-heat accounting directly into a WGSL compute kernel (`physics.wgsl` + `gpu.rs`).
- Add a tiled multi-core `NoR` generator (`N × M` streaming cores linked via steric FIFO channels under one shared GPU resonant flywheel) and a live **Multi-Core Wafer** workbench preset.
- **Verification Gate (P4-C):** `100k+`-rod TMR multi-core wafer heals injected 300 K thermal bit flips live on Metal GPU with honest Landauer scrub accounting at `>= 60 fps`.

---

## P4-D — Foundry & Desktop Fab Tapeout (`PDK-2` Binary GDSII + SVG Masks & Exploded Assembly Viewer) ✅ Complete

**Shipped Results:**
- **Pure-Rust Binary GDSII v6.0 (`.gds`) + Multi-Layer SVG Mask Exporter (`crates/steric-eda/src/gdsii.rs`):**
  - Implemented standards-compliant GDSII Stream Format v6.0 binary writer (`HEADER`, `BGNLIB`, `LIBNAME`, `UNITS` with `1 nm` database unit / `1e-3 µm` user unit, `BGNSTR`, `STRNAME`, closed 5-point `BOUNDARY` `i32` polygons, `ENDEL`, `ENDSTR`, `ENDLIB`, big-endian Excess-64 `REAL8` codec), matching color-coded 5-layer SVG lithographic mask exporter (`export_pdk2_svg_masks` with die dimensions, layer legend, and calibrated `µm` scale bar), and round-trip binary parser/validator (`parse_and_validate_gdsii` → `GdsiiAudit`).
  - Emits the full 5-layer `PDK-2` SOI Silicon MEMS stack (`1/0` SOI Device Silicon, `2/0` Folded-Beam Compliant Flexures, `3/0` Interdigitated Electrostatic Comb-Drive Fingers, `4/0` Sacrificial Oxide Release Windows & Anchor Vias, `5/0` Wire-Bond Pads & Perimeter Die Seal-Ring Frame) honoring `Pdk2MemsRules::soi_2um()` (`min_beam_width >= 0.25 µm`, release gap `>= 0.35 µm`).
  - Wired `--export-gds FILE.gds` and `--export-svg FILE.svg` into `steric-eda`, added cross-platform binary save (`platform_io::save_binary_file`), and wired **Export PDK-2 GDSII Mask…** & **Export PDK-2 SVG Mask…** into `steric-app`'s File dropdown and native platform File menu.
- **Exploded Assembly Slider & Z=0 Build-Plate Preview (`crates/steric-app/src/`):**
  - *Note: Exported Desktop Fab split-plate STLs have never been physically 3D-printed or bench-tested; all build-plate layouts, tolerances, and watertightness checks are software-verified only.*
  - Extended `ViewSettings` with `explode_factor` (`0.0..=1.0`) and `build_plate_preview`, driving GPU-side vertical Z-layer separation (stationary guides, Tier-0 rods, Z-couplers, Tier-1 mirror rods, and lateral camshaft pull-out) and a flat `Z = 0` 4-plate build-bed preview (`plate_frame`, `plate_rods`, `plate_camshaft`, `plate_clearance_coupon`) in `renderer.rs` + `shaders.wgsl`.
  - Added **Explode Assembly** (`0%–100%`), **Build-Plate Preview**, and a live 4-plate **Build-Plate BOM** card (`<= 220×220 mm` bed-fit badge, per-plate millimeter footprints, and active scale/clearance via `compute_split_plate_bom`) inside `3D Cutaway & Guides`, plus `View → Build-Plate Preview` in `menu.rs`.
- **Verified P4-D Gates:**
  - `gdsii::tests::pdk2_cuccaro1_gdsii_roundtrip_and_svg_masks_pass_all_rules`: exported `PDK-2` `cuccaro1.gds` (`166,178` bytes, `2,594` closed polygons across all 5 layers, `167.96 × 89.28 µm` die, `0.250 µm` min feature width, `0` unclosed/zero-area/min-width violations, `PDK-2 PASS`) and `163,149`-byte multi-layer SVG mask set; `pdk2_shift_register_gdsii_roundtrip_and_svg_masks_pass_all_rules` and `real8_excess64_roundtrip_matches_gdsii_spec_vectors` pass cleanly.
  - `renderer::tests::exploded_assembly_layers_separate_monotonically_and_build_plate_is_grounded`, `renderer::tests::wgsl_shader_parses_and_validates`, and `tests::workbench_layout_exploded_and_build_plate_preview_bom` (`960×600` & `1360×840`, dark & light) all pass cleanly alongside zero-warning clippy and `wasm32-unknown-unknown` builds.
