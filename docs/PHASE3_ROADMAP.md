# `steric` — Phase 3 Roadmap (Programmable Mechanical Silicon)

> **Status:** ✅ **Phase 3 Complete (P3-A, P3-B, P3-C & P3-D Shipped)** (Follow-on to M1–M11, Reversible Milestones R1–R5, and Phase 2 P1–P4)  
> **Baseline:** `steric` ships a LAMMPS AIREBO–calibrated reduced-order BAOAB + Coulomb engine (`steric-sim`) with coupled $Q = 10^6$ resonant flywheels, entropy-scrub checkpoints, and a `198.7 M rod-steps/s` WGSL zero-scatter CSR GPU compute backend (`100k+` rods); a full reversible mechanical EDA pipeline (`steric-eda`) spanning Verilog RTL, Yosys, RevLib `.real`, Pendulum ASM, autonomous 8-phase streaming `rev_risc4` (single & TMR), parameterized 2-Tier 3D Mirror mechanical SRAM (`rev_sram(words, bits)` up to 1 Kbit), and `rev_risc16_soc`; and a native + `wasm32` WebGPU 3D CAD workbench (`steric-app`) with animated 3D flywheels/camshafts and zero-copy GPU compute rendering.

---

## Execution Order

```text
P3-A (GPU-Native Resonant Flywheel + Parallel Reductions + 1M-Rod Scaling + Live GPU Telemetry)
  ├─► P3-B (Unified 8-Phase Streaming Programmable Computer + Live Steric-Coupled rev_sram Bus)
  ├─► P3-C (Printable Hand-Crank "Desktop Fab" Kit + PolymerMm Incline Calibration Pipeline)
  └─► P3-D (PDK-2 Silicon MEMS Flexure Regime ~1 um + Polished Browser WebGPU Showcase)
```

---

## P3-A — GPU-Native Resonant Flywheel, Parallel Reductions & `1M`-Rod Scaling ✅ Complete

**Shipped Results:**
- **WGSL Parallel Tree Reductions + GPU-Native Coupled `ResonantFlywheel`:** Added deterministic 2-level `@workgroup_size(256)` shared-memory reductions (`step_baoab_part1` → `finalize_part1` → `step_baoab_part2` → `finalize_part2`) and fast-math-proof 32-bit fixed-point + sub-tick phase accumulation in `crates/steric-sim/src/physics.wgsl` and `gpu.rs`.
- **Verified against `f64` CPU Oracle:** `3.98e-6` stroke on `AdiabaticInverter`, `9.94e-7` stroke on `ShiftRegister4Bit`, `2.57e-3` stroke on 8-phase `ReversiblePipelined`, and `3.85e-3` stroke / `9.62e-5` `|Δω/ω|` / `98.65%` vs `98.66%` recycled energy on a coupled `Q = 1e6` `ResonantFlywheel` across `160,000` steps.
- **`1,000,000`-Rod (`1M`) Metal GPU Scaling:** `p3a_gate_1m_rod_coupled_flywheel_fabric_simulates_on_gpu` passes at **`265.8 M rod-steps/s`** (`250` steps in `0.941 s`, `98,690` live steric contacts, `187,500` active high rods, zero NaNs).
- **Live GPU Telemetry & Flywheel Scope in `steric-app`:** Single-buffer double-buffered 160-byte async readback + single-`ComputePass` batching + barrier-free kinematic fast path stream live `Heat`, `Contacts`, `First-Law Energy Audit`, `Landauer Gauge`, `Flywheel Scope`, animated 3D flywheel kinematics, and selected-rod inspection at **79 fps** on **Mechanical SRAM (8×16)** and **71 fps** on **100k-Rod GPU Fabric** (`102,400` rods).

**Problem solved:** Eliminates the last split between GPU and CPU simulation capabilities — today `GpuSimWorld` supports kinematic clocks only, so `ResonantFlywheel` circuits stay CPU-bound, and the `102,400`-rod GPU preset reports static zeros for `Heat`, `Contacts`, and selected-rod inspection in `steric-app`.

1. **WGSL Parallel Tree Reductions (`steric-sim/src/physics.wgsl`, `gpu.rs`):**
   - Add a deterministic workgroup tree-reduction pass (`@workgroup_size(256)`) accumulating per-step `tau_load` (exact analytic reaction torque $-\partial U / \partial \theta$ across clock drives and modulated detent barriers), `K`, `U_axial`, `U_detent`, `U_stop`, `U_clock`, `U_steric`, `Q_diss`, and `active_contacts` into a compact `GpuTelemetrySummary` buffer.
   - Maintain a GPU-resident coupled `ResonantFlywheel` state (`theta`, `omega`, `omega_min`, `omega_max`, `flywheel_energy_injected`, `flywheel_energy_returned`, `bearing_loss`, `external_drive_work`, `first_law_residual`) updated inside a single-thread WGSL flywheel integrator pass (`step_flywheel_part1` / `step_flywheel_part2`) between rod BAOAB passes — zero CPU round-trips per substep!
   - Support GPU-side `ClockSchedule` waveform evaluation directly inside WGSL (`eval_clock_val_deriv`) so coupled flywheel steps advance `theta -> theta + dt * omega` completely autonomously on GPU for arbitrary batch sizes without pre-sampling clock tables on CPU.
2. **`1,000,000`-Rod (`1M`) Chip-Scale Verification (`steric-sim`):**
   - Scale the zero-scatter CSR GPU backend cleanly to `1,000,000+` rods (`256`-thread 2D workgroup dispatch, bounded VRAM footprint), benchmarking live Metal GPU throughput and verifying finite trajectories, bit-wave propagation, and First-Law energy bounds.
   - Verify coupled GPU `ResonantFlywheel` trajectories (`q`, `v`, `omega`, `theta`, `flywheel_energy_recycled`) against the `f64` CPU `SimWorld` oracle across a full clock cycle.
3. **Live GPU Telemetry, Flywheel Scope & Async Single-Rod Inspection (`steric-app`):**
   - Route both large `Kinematic` AND large `ResonantFlywheel` circuits (including **Mechanical SRAM (8×16)** and **100k-Rod GPU Fabric**) onto zero-copy `GpuSimWorld` with a small periodic non-blocking telemetry readback (`64`-byte `GpuTelemetrySummary` + selected-rod `32`-byte slice) so `Heat`, `Contacts`, `Landauer Gauge`, `Flywheel Scope`, and the right-hand rod Inspector all stay live at 60 fps!
4. **Verification Gate (P3-A):**
   - `naga` validates `physics.wgsl` cleanly; GPU coupled `ResonantFlywheel` matches `f64` CPU oracle (`max_dq < 5e-3`, `|Δω/ω| < 1e-4`, First-Law residual `< 1e-3`); **1,000,000-rod** reversible fabric runs on Metal GPU with zero NaNs and live bit-wave propagation; `steric-app` displays live GPU `Heat`, `Contacts`, `Flywheel Scope`, and rod inspection on both **Mechanical SRAM (8×16)** and **100k-Rod GPU Fabric**.

---

## P3-B — Unified 8-Phase Streaming Programmable Computer & Live `rev_sram` Memory Bus ✅ Complete

**Shipped Results:**
- **Addressable Physical Mechanical SRAM Port (`steric-eda/src/memory.rs`):** Implemented `synthesize_rev_sram_with_port` (`words in 2..=4`, `bits in 1..=16`, `596` rods for `4×4`, `max_fanout = 4`, `0` DRC errors/warnings) with a circulating word-index slot counter and strictly bijective physical Stage-0 `addr == slot` comparator + conservative Fredkin `EXCH` + Toffoli `XORL` port, verified live at 300 K under a coupled `Q = 1e6` flywheel executing forward `EXCH`, `XORL`, and self-inverse reverse `EXCH`.
- **Unified 8-Phase Streaming Programmable Computer (`steric-eda/src/streaming_computer.rs`, `pendulum_asm.rs`, `reversible_cpu.rs`):** Extended the Pendulum ISA & assembler with `.mem`, `EXCH Rd, [Ra]`, `XORL Rd, [Ra]`, and `"SRAM Array Accumulator (EXCH / XORL)"`. Synthesized 4-bit single-core (`2,707` rods), 4-bit TMR (`8,121` rods, `33` CPU+SRAM `ScrubGroup::TmrDualRail` checkpoints), and 16-bit `streaming_rev_risc16` onto one unified 2-Tier 3D Mirror `ReversiblePipelined` fabric with zero-garbage binary CNOT uncompute trees, stationary ancilla zero-clamps, and flywheel-shaft-locked adiabatic rest-window control ramping (`0` DRC errors, `0` DRC warnings across all 3 variants).
- **Verified P3-B Physics & Energy Gates:**
  - 300 K forward + reverse execution (`XORL`, `EXCH`, `ADD` → `SUB`, `EXCH`, `XORL`): exact forward state (`R=[7,1,0,2], M=[3,3,2,4]`) and exact bijective reset (`R=[0,1,0,2], M=[3,5,2,4]`, `cin = 0`, `92.14%` flywheel recycling at `T = 140`).
  - Adiabatic steady-state audit (`T = 2400`, `41.7 MHz`): **`0.4054 kT/op`** (`< 0.50 kT/op` and `41.5%` below Landauer `ln 2`), **`100.00%` flywheel energy recycling**, and **`2.991e-6` First-Law residual**.
  - TMR entropy-scrub gate heals simultaneous injected bit flips across both CPU registers and circulating `rev_sram` words.
- **CLI & `steric-app` Integration:** Added `--builtin rev_sram_port`, `streaming_computer`, `streaming_computer_tmr`, `streaming_rev_risc16`, the GPU-accelerated **Streaming Computer + SRAM** (`60 fps` on Metal with live `Flywheel Scope`) workbench preset, and `EXCH`/`XORL`/`.mem`/`SRAM=[M0..M3]` support in the **Pendulum ASM** tab.

**Problem solved:** Connects our autonomous 8-phase streaming reversible CPU and parameterized `rev_sram` bank into a single-clock programmable reversible computer with real physical load/store memory operations.

1. **Bijective Fredkin Load/Store Port (`steric-eda/src/memory.rs`):**
   - Add an addressable reversible `EXCH` (bijective swap) and `XOR_LOAD` memory port at Stage 0 of `rev_sram(words, bits)` using conservative Fredkin switches gated by a circulating word-index counter (`addr == slot`).
2. **Programmable Streaming 8-Phase Reversible Core (`streaming_rev_risc16` / `pendulum_asm`):**
   - Extend `pendulum_asm` with reversible memory instructions (`EXCH Rd, [Ra]`, `XORL Rd, [Ra]`) and lower user programs onto a unified 8-phase `ReversiblePipelined` 2-Tier 3D Mirror fabric coupled directly to `rev_sram` under one shared `Q = 1e6` resonant flywheel.
   - Support optional TMR entropy-scrub checkpoints across both architectural registers and SRAM word ports.
3. **Verification Gate (P3-B):**
   - A multi-instruction Pendulum program performing in-memory array accumulation (`EXCH`/`ADD`) executes forward N cycles and reverses N cycles across the live coupled CPU + SRAM fabric back to exact initial register AND SRAM word state with `0` DRC errors/warnings and `< 0.50 kT/gate-op`.

---

## P3-C — Printable Hand-Crank "Desktop Fab" Kit & `PolymerMm` Incline Calibration Pipeline ✅ Complete

> **Hardware status (untested in physical print):** The exported `--split-plates` STL parts and clearance coupon have **never been physically 3D-printed or bench-tested on real hardware**. All watertight 2-manifold checks, bed-fit audits, and Stribeck–Coulomb jam sweeps are software-verified only, and `data/calibration/polymer_pla_incline.csv` is a reference synthetic PLA dataset validating the regression pipeline until replaced with real benchtop measurements.

**Shipped Results:**
- **Complete Printable Hand-Crank "Desktop Fab" Kit (`crates/steric-eda/src/export.rs`, `steric-eda` CLI):**
  - Added `StlMeshAudit` + `audit_ascii_stl_mesh` (exact half-edge watertight 2-manifold & millimeter bounds verification), `45°` bottom elephant-foot chamfers (`elephant_foot_chamfer_mm = 0.30 mm` default, `--stl-chamfer`), octagonal keyed camshafts, ergonomic offset hand-crank arm + knurled finger-grip handle, phase-offset eccentric cam lobes with raised keying bosses, `-X` camshaft bearing journal cradles, 4 stepped tapered snap-fit housing alignment dowels + matching top retaining cap frame, compact 2D shelf bed packing, and companion `plate_clearance_coupon.stl` (`0.15 / 0.25 / 0.35 mm` tactile-pipped slotted gauge block + `45 mm` test slider rod, toggleable via `--no-coupon`).
  - Verified all plates of both `rev_fredkin` (`plate_frame` `68.2×135.5×9.7 mm`, `plate_rods` `197.0×14.8×2.0 mm`, `plate_camshaft` `25.4×70.6×11.0 mm`, `plate_clearance_coupon` `45.0×19.9×5.1 mm`) and `cuccaro1` (`plate_frame` `202.1×167.3×14.5 mm`, `plate_rods` `196.5×86.8×2.0 mm`, `plate_camshaft` `69.8×86.5×11.0 mm`, `plate_clearance_coupon` `45.0×19.9×5.1 mm`) fit cleanly within a standard `220×220 mm` desktop FDM build plate, sit at `z_min = 0.00 mm`, and pass exact watertight 2-manifold auditing (`0` open edges, `0` non-manifold edges, `0` degenerate triangles).
- **Incline-Plane Macro Friction Calibration (`crates/steric-sim/src/calibrate.rs`, `steric-calibrate --incline`, `data/calibration/`):**
  - Added `InclineSample`, `InclineFrictionFit`, `parse_incline_csv`, `fit_incline_friction`, `calibrate_polymer_incline_profile`, `CalibratedMaterial::polymer_pla_incline()`, and `steric-calibrate --incline FILE.csv`, wiring calibrated FDM PLA-on-PLA 0.25 mm coupon constants (`mu_s = 0.2398`, `mu_k = 0.1721`, `sleeve_preload_n = 6.55 mN`, `R² = 1.00000`, `static RMSE = 0.023 mN`, `kinetic RMSE = 0.036 mN`) into `Regime::polymer_pla()` and `MaterialPreset::PolymerMm.calibration_provenance()`, with archived CSV + JSON provenance under `data/calibration/polymer_pla_incline.{csv,_300k.json}` and `< 1%` synthetic + archived recovery verified in CI.

**Problem solved:** Closes Phase 2 P3 Item 3 in software by generating watertight `--split-plates` STL assemblies with camshaft/crank geometry and adding the macro-friction incline-plane calibration pipeline (physical printing and bench testing remain unverified).

1. **Complete Printable Mechanism Generator (`steric-eda/src/export.rs`):**
   - Generate printable eccentric camshafts, crank handles, snap-fit housing alignment dowels, elephant-foot bottom chamfers, and a companion `0.15 / 0.25 / 0.35 mm` rod-clearance calibration coupon alongside `--split-plates` STL beds for `rev_fredkin` and `cuccaro1`.
2. **Incline-Plane Macro Friction Calibration (`steric-sim/src/calibrate.rs`, `steric-calibrate`):**
   - Add `fit_incline_friction` and `steric-calibrate --incline` to convert measured static breakaway and constant-velocity slide angles directly into calibrated `MaterialPreset::PolymerMm` parameters (`mu_s`, `mu_k`, `sleeve_preload_n`) with archived JSON provenance under `data/calibration/`.
3. **Verification Gate (P3-C):**
   - Exported `--split-plates` STL kits pass watertight manifold mesh & bounding-box checks with printable camshaft/crank parts included; `steric-calibrate --incline` recovers synthetic and measured friction parameters within `< 1%` in CI.

---

## P3-D — `PDK-2` Silicon MEMS Flexure Regime (`~1 μm`) & Polished Browser WebGPU Showcase ✅ Complete

**Shipped Results:**
- **`PDK-2` Monolithic SOI Silicon MEMS Flexure Regime (`steric-sim`, `steric-eda`):**
  - Added `UnitScale::silicon_mems_um()` (`L0 = 2.0 μm`, `M0 = 1.0 pg`, `T0 = 1.0 μs` → `F0 = 2.0 μN`, `E0 = 4.0 pJ`, `K0 = 1.0 N/m`), `Regime::MemsFlexure` / `Regime::silicon_mems()` (`<110>` SOI DRIE folded-beam flexure `w = 0.25 μm`, `L_b = 28 μm`, `k_flex = 0.12 N/m`, ~10 Pa vacuum squeeze-film `Q = 500`, zero sliding-contact friction), and `MaterialPreset::SiliconMemsUm` with full CPU BAOAB + WGSL GPU compute shader (`physics.wgsl`) parity.
  - Added `Pdk2MemsRules::soi_2um()` and `run_pdk2_mems_drc` enforcing flexure beam width (`>= 0.25 μm`), aspect ratio (`15 <= L/w <= 120`), HF-vapor etch-release clearance (`>= 0.35 μm`), zero sliding-contact guides, zero loose rotary pin joints, and anti-stiction shuttle length caps (`<= 240 μm`), plus `--pdk pdk2` / `--material mems` CLI support (`127.4 × 46.7 × 4.9 μm`, `0` DRC errors, `0` warnings on `cuccaro1`).
  - Verified `p3d_gate_pdk2_silicon_mems_adder_and_shift_register_pass_drc_and_mhz_resonant_first_law`: both the `PDK-2` Silicon MEMS 4-bit shift register and 1-bit Cuccaro reversible adder pass `Pdk2MemsRules` DRC (`0` errors, `0` warnings) and execute cleanly in the MHz-band resonant comb-drive regime with exact First-Law energy closure (`< 1e-3`).
- **Polished Production WebGPU Showcase (`web/`, `steric-app`, `Cargo.toml`):**
  - Added `[profile.wasm-release]` (`opt-level = "z"`, LTO, `wasm-opt -Oz`) compiling cleanly with zero warnings via `trunk build --release` to **`6.52 MB` (`2.86 MiB` gzipped)**.
  - Added **Silicon MEMS (µm)** to `steric-app` (Scale selector, `µm`/`µs`/`SOI MEMS` telemetry, resonant comb-drive `CuccaroAdder4`), and upgraded `web/index.html` with a collapsible floating **Guided Tour** pill switcher (`Pendulum CPU` · `Streaming + SRAM` · `Silicon MEMS (µm)` · `100k GPU Fabric`) supporting live zero-reload tour switching + shareable `?tour=<key>` deep links.

**Problem solved:** Bridges the six-order-of-magnitude gap between `0.4 nm` diamondoid and `3 mm` 3D-printed PLA with a lithographically manufacturable silicon MEMS flexure technology, and turns the `web/` WebGPU target into a polished public showcase.

1. **`PDK-2` Silicon MEMS Flexure Technology (`steric-sim`, `steric-eda`):**
   - Add `MaterialPreset::SiliconMemsUm` (`L0 = 2.0 μm`, `M0 = 1.0e-12 kg`, `T0 = 1.0 μs`, monolithic Si compliant flexure springs replacing sliding guides, squeeze-film air/vacuum damping, MHz comb-drive resonant clocks).
   - Provide DRC rules (`Pdk2MemsRules`) enforcing minimum flexure beam aspect ratios, etch-release clearances, and zero sliding-contact assumptions.
2. **Production WebGPU Demo (`web/`, `steric-app`):**
   - Optimize `wasm32` bundle size, verify live in-browser WebGPU compute (`100k` rods + `Flywheel Scope` + `Pendulum ASM`), and add a guided one-click tour switcher in the browser landing shell.
3. **Verification Gate (P3-D):**
   - `PDK-2` silicon MEMS reversible adder & shift register pass DRC and simulate cleanly in MHz resonant regime with First-Law energy closure; `web/` release bundle builds cleanly and passes automated WebGPU smoke checks.
