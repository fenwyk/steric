# `steric` — Phase 2 Roadmap (Next Frontiers)

> **Status:** Complete (Software, MD & GPU Milestones) — **P1, P2, P3 (3D Visual + LAMMPS AIREBO MD Calibration), and P4 Shipped** *(P3 Item 3 physical FDM/resin print & hand-crank incline test remains hardware-bench)*  
> **Baseline:** `steric` currently ships a verified reduced-unit BAOAB + Coulomb physics engine (`steric-sim`), Yosys/Verilog + Bennett/Bijective `RevNetlist` 2-Tier 3D Mirror EDA (`steric-eda`), `PDK-0` linear & `PDK-1` Merkle rotary fabrics (`rev_alu4`, `rev_risc4` Pendulum bijective CPU), coupled $Q = 10^6$ resonant flywheel energy recycling (`> 98%`), CSR/Rayon 10,240-rod scaling, and a 60 fps `lumina-ui` + `wgpu 31` desktop workbench (`steric-app`).

---

## Recommended Execution Order

```text
P1 (Browser WebGPU WASM Demo + Interactive Pendulum Assembly Editor)
  └─► P2 (Autonomous 8-Phase Streaming Reversible CPU + Entropy-Scrub Checkpoints)
        ├─► P3 (3D Visual Flywheel/Camshaft + Real LAMMPS MD Fits & 3D-Printed Macro Validation)
        └─► P4 (WGSL GPU Compute Physics for 100k–1M+ Rod SoCs & Mechanical SRAM)
```

---

## P1 — Browser WebGPU Demo (`wasm32`) & Interactive Pendulum Assembly Runner *(Done)*

**Problem solved:** Completes the zero-install browser consumer tier specified in [M1_SPEC.md](M1_SPEC.md) and turns `rev_risc4` from a fixed Fibonacci demonstration into a live programmable reversible computer.

1. **`steric-app` WebGPU / `wasm32-unknown-unknown` Target:**
   - Replace desktop-only `std::time::Instant` calls with `web-time::Instant` and gate `rfd` native file dialogs behind `#[cfg(not(target_arch = "wasm32"))]` with browser file-input / Blob-download fallbacks for JSON circuit open and STL/CSV export.
   - Verify full `steric-sim`, `steric-eda` (including zero-dependency pure-Rust Verilog RTL & `RevNetlist` compilation), and `steric-app` (`lumina-ui` + `wgpu 31` WebGPU `foreign_viewport`) compile cleanly to `wasm32-unknown-unknown` with CI checks.
   - Ship a zero-install static demo bundle so anyone can orbit the 2-Tier 3D Mirror `Pendulum Reversible CPU`, edit Verilog RTL, inspect the `Landauer Gauge`, and watch `Flywheel Scope` directly in Chrome/Safari/Firefox WebGPU.
2. **Interactive Pendulum Assembly Drawer Tab (`steric-app`):**
   - Add a syntax-highlighted **Pendulum ASM** editor tab (`ADD`, `SUB`, `XOR`, `ROTL`, `ROTR`, `SWAP`, `BNEZ`, `COMEFROM`, `NOP`) backed by `lumina-ui`'s `code_editor` with inline diagnostics and starter reversible programs (Fibonacci, reversible Euclid/XOR swap, conditional loop).
   - Step N cycles forward in 3D, flip `Forward (+1) | Reverse (-1)`, and watch the live `rev_risc4` registers (`R0..R3`, `PC`, `BR`) physically un-execute custom user code back to reset.
3. **Verification Gate (P1):**
   - `cargo check --target wasm32-unknown-unknown --workspace` passes in CI with zero warnings.
   - Custom multi-instruction Pendulum assembly programs assemble, execute forward N steps and reverse N steps back to exact initial state `(R0..R3, PC, BR)` with zero residual ancillas.

---

## P2 — Autonomous 8-Phase Streaming Reversible CPU & Entropy-Scrub Checkpoints *(Done)*

**Problem solved:** Bridges the gap between single-step retractile `rev_risc4` (`48` phases/instruction) and a continuously ticking `1 op/cycle` autonomous sub-`kT` processor capable of surviving rare thermal bit flips over billions of cycles.

1. **Closed-Loop 8-Phase `ReversiblePipelined` CPU (`steric-eda`):**
   - Lower the `rev_risc4` bijective datapath + register file onto `ClockTopology::ReversiblePipelined` (`φ0..φ7`) using R1's time-reversible symmetric mutual-exclusion locks and 30 kT adiabatically modulated holding detents.
   - Close register feedback cleanly across `Tier 0 (F)` → `Z-Coupler` → `Tier 1 (F⁻¹)` so instructions stream continuously at 1 cycle cadence under a coupled high-$Q$ resonant flywheel.
2. **Periodic Entropy-Scrub / Cooling Checkpoints (`steric-sim`, `steric-eda`):**
   - Implement the hierarchical cooling checkpoint architecture from [REVERSIBLE_COMPUTING_PLAN.md §5](REVERSIBLE_COMPUTING_PLAN.md#5-thermal-error-containment--entropy-scrub-checkpoints): every $M$ cycles, a triple-modular / parity majority-vote scrub corrects any rare Brownian escape error and dumps $\approx 1\,k_B T$ per checkpoint bit amortized over $M$ operations ($\ll 10^{-3}\,k_B T/\text{op}$).
3. **Verification Gate (P2):**
   - Autonomous 8-phase `rev_risc4` runs 20+ continuous Fibonacci cycles at `300 K` under `ResonantFlywheel` with `< 0.50 kT/gate-op`, `0` unrecovered errors, and an injected `SimWorld::inject_thermal_bit_flip` fault cleanly detected and healed at the next entropy-scrub checkpoint.

---

## P3 — Visual 3D Flywheel/Camshaft & Physical Validation (MD + 3D Printing)

**Problem solved:** Connects the reduced-order model directly to real atomistic MD data and physical desktop prototypes while making power-clock mechanics immediately visible in the 3D viewport.

1. **Animated 3D Flywheel & Camshaft in `steric-app` (`renderer.rs`) *(Done)*:**
   - Render the rotating resonant flywheel rotor (driven live by `SimWorld::flywheel_state()`) and phase-offset eccentric camshaft lobes beside the circuit assembly so users can visually see flywheel rotation, slight load-induced phase dip, and elastic energy return.
2. **Real Atomistic MD Parameter Fits (`steric-calibrate`) *(Done)*:**
   - Executed the exported 320-atom LAMMPS AIREBO H-diamond(100) PMF deck (`k_steric = 80.34 N/m`, `onset = 0.219 stroke`, `3.14%` relative RMS error, `R² = 0.9876`) and 432-atom periodic `C(100)-(1×1):2H` 300 K free-coast ringdown (`τ = 59.04 ps`, `γ = 5.928e-13 kg/s`), archived tables + fitted JSON under [`data/calibration/`](../data/calibration/), wired provenance metadata into `MaterialPreset::DiamondNm` / `CalibratedMaterial::diamond_100_airebo_300k()`, and enforced `< 5%` relative PMF RMS error in CI.
3. **Macro 3D-Printed `polymer-mm` Prototype Validation:**
   - Print and hand-crank `--split-plates` models for `rev_fredkin` and `cuccaro1` (FDM/resin), validate clearance tolerances (`--stl-clearance`), measure real dry static/kinetic friction $\mu_s, \mu_k$ on a simple incline test, and feed those measurements back into `MaterialPreset::PolymerMm`.
4. **Verification Gate (P3):**
   - Fitted MD parameters reproduce LAMMPS PMF curves within `< 5%` RMS error in CI; `steric-app` renders the live rotating flywheel/camshaft at 60 fps with zero DRC or layout regressions.

---

## P4 — WGSL GPU Compute Physics (`100k–1M+` Rods) & Mechanical SRAM *(Done)*

**Problem solved:** Scales nanomechanical simulation from `~10,000` CPU rods to chip-scale `100,000–1,000,000+` rod assemblies with zero CPU→GPU state upload overhead.

1. **WGSL BAOAB + CSR Compute Pipeline (`steric-sim/gpu` / `steric-app`):**
   - Upload the static CSR interlock adjacency buffers (`csr_offsets`, `csr_interlocks`) once per circuit load and run B-A1-O-A2-B + zero-scatter CSR steric force gather in WGSL compute shaders (`256`-thread workgroups), sharing `RodGpuState` directly with the `wgpu 31` CAD vertex shader.
   - Keep the CPU `SimWorld` as the exact `f64` reference oracle (`f32` GPU compute verified against `f64` CPU trajectories and energy bounds in CI).
2. **Mechanical Register File & Shift-Memory Bank (`steric-eda`):**
   - Add a parameterized reversible dual-rail shift-loop / rotary SRAM bank generator (`rev_sram(words, bits)`) so multi-kilobit mechanical memory can be co-synthesized alongside a 16-bit reversible RISC core (`rev_risc16`).
3. **Verification Gate (P4):**
   - 100,000+ rod reversible fabric simulates and renders interactively in `steric-app`, and WGSL compute trajectories match the `f64` CPU reference within bounded tolerance across a full clock cycle.
