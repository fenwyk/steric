# `steric` — Phase 4 Roadmap (Autonomous Mechanical Computing, Atomistic Co-Design & Foundry Tapeout)

> **Status:** Active — **P4-A Complete**, ready for **P4-B** (Follow-on to M1–M11, Reversible Milestones R1–R5, Phase 2 P1–P4, and Phase 3 P3-A–P3-D)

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

## P4-B — Autonomous Stored-Program 8-Phase Computer & Structured Reversible Language (`Janus` → Pendulum)

- Synthesize physical on-fabric reversible `PC`, `BR`, `DIR` registers, physical `BNEZ`/`COMEFROM` zero-comparator, and steric-interlock Instruction ROM inside `streaming_computer.rs` so programs loop and reverse autonomously off a single `Q = 1e6` resonant flywheel with zero host stepping.
- Add a pure-Rust **Janus** structured reversible language compiler targeting Pendulum ASM (`procedure`, `local`/`delocal`, `if/then/else/fi`, `from/do/loop/until`, `+=`, `-=`, `^=`, `<=>`, `call`/`uncall`) plus workbench editor integration.
- **Verification Gate (P4-B):** Compiled Janus algorithm runs forward $N$ cycles and reverses $N$ cycles autonomously on the stored-program 8-phase fabric back to exact initial `PC`, `BR`, registers, and `rev_sram` with `0` DRC errors/warnings and `< 0.50 kT/op`.

---

## P4-C — GPU-Native TMR Entropy-Scrub Kernels & Multi-Core Network-on-Rod (`NoR`) Wafer Fabric

- Port `ScrubGroup::TmrDualRail` and `DualRailParity` majority-vote healing + Landauer syndrome-heat accounting directly into a WGSL compute kernel (`physics.wgsl` + `gpu.rs`).
- Add a tiled multi-core `NoR` generator (`N × M` streaming cores linked via steric FIFO channels under one shared GPU resonant flywheel) and a live **Multi-Core Wafer** workbench preset.
- **Verification Gate (P4-C):** `100k+`-rod TMR multi-core wafer heals injected 300 K thermal bit flips live on Metal GPU with honest Landauer scrub accounting at `>= 60 fps`.

---

## P4-D — Foundry & Desktop Fab Tapeout (`PDK-2` Binary GDSII + SVG Masks & Exploded Assembly Viewer)

- Add pure-Rust binary **GDSII (`.gds`)** + multi-layer **SVG** lithographic mask exporter for `PDK-2` Silicon MEMS (SOI device silicon + drawn folded-beam flexures + electrostatic comb-drive fingers, sacrificial oxide vias, upper structural layer, anchor bond pads), verified by a binary GDSII parser round-trip test.
- Add an **Exploded Assembly** slider and build-plate preview mode (`plate_frame`, `plate_rods`, `plate_camshaft`, `plate_clearance_coupon` + BOM/clearance readout) in `steric-app` for `PolymerMm` kits.
- **Verification Gate (P4-D):** Exported `PDK-2` `cuccaro1.gds` passes binary GDSII structural/layer validation matching `Pdk2MemsRules` clearances; exploded view & plate preview pass headless layout and WGSL checks.
