# Large-Scale Reversible Nanomechanical Computing — Architecture & Roadmap

> **Status:** Implemented (Milestones R1–R5 Complete & CI-Verified)  
> **Scope:** Scaling `steric` from hand-built 9–14 rod sub-Landauer gates (`reversible.rs`) to **1,000–50,000+ rod** automatically synthesized, pipelined, sub-`kT` reversible mechanical computers — culminating in a bijective Pendulum-style reversible RISC CPU driven by a coupled high-$Q$ resonant flywheel.

---

## 1. Why Large-Scale Reversible Computing Is Rod Logic's Defining Advantage

Electronic adiabatic CMOS has struggled for decades to reach practical sub-Landauer operation at scale primarily because **recovering electrostatic energy requires high-$Q$ on-chip resonant power-clocks**, and planar silicon inductors are bulky and lossy at GHz frequencies.

Nanomechanical rod logic reverses that tradeoff:

1. **Intrinsic High-$Q$ Mechanical Energy Recovery:** A diamondoid resonant flywheel / harmonic camshaft naturally achieves $Q \sim 10^5\text{–}10^7$, recycling kinetic and elastic spring energy back out of retracting rods without inductive losses.
2. **Data-Independent Reactive Load via Dual-Rail Symmetry:** `steric-eda` already lowers every logical bit into a complementary pair `(x_p, x_n)` where *exactly one* rail strokes and *one* rail is blocked per cycle. The camshaft therefore sees a nearly constant reactive load independent of program data.
3. **Verified Sub-`kT` Physics Floor:** `steric-sim` already demonstrates conservative First-Law energy closure (`residual < 1e-4`) and sub-Landauer dissipation ($< k_B T \ln 2 \approx 0.693\,k_B T$) at $300\text{ K}$ in [reversible.rs](../crates/steric-sim/src/reversible.rs):
   - **14-rod Fredkin (CSWAP) Gate:** `0.448 kT` (`1.86 zJ`) at `416.7 MHz`.
   - **9-rod Bennett 2-Bit Counter Step:** `0.3425 kT` (`1.42 zJ`) at `370.4 MHz`.

---

## 2. Current Baseline vs. Large-Scale Requirements

| Dimension | `steric` Today | Large-Scale Reversible Target (1k–50k+ rods) |
| :--- | :--- | :--- |
| **Clock Topology** | `Retractile` (requires $D$ distinct phases; throughput $\propto 1/(2D)$) or irreversible `FourPhasePipelined` | **Pipelined Reversible (SCRL / Split-Level)** — constant 8-phase camshaft, $1\text{ op/cycle}$ throughput independent of depth $D$ |
| **Clock Power Source** | Ideal infinite-mass kinematic schedule $c(t)$ | Optional **coupled finite-inertia high-$Q$ resonant flywheel** DOF $\theta(t)$ measuring true energy recovery & phase jitter |
| **Synthesis Input** | Irreversible Yosys JSON (destroys bits every cycle) | **Automated Bennett Compute–Copy–Uncompute** (from Yosys JSON + pebbling) **and** native **bijective gate IR** (Fredkin/Toffoli/Peres/CNOT + Pendulum ISA) |
| **3D Physical Fabric** | 2-layer planar (`z = 0.0 / 0.52`), 4-row `S`-serpentine | **2-Tier 3D Mirror Z-Stack** (`F` on `z = 0.0 / 0.52`, mirror `F⁻¹` directly above on `z = 1.60 / 2.12`) with $O(1)$ vertical Z-coupler pins |
| **Thermal Stability** | Zero detents (`detent_barrier_j = 0.0`) — fine for 14 rods, drifts over long multi-kilo-rod runs | **Adiabatically modulated phase-gated locks** (zero snap-through) + periodic cooling/ECC entropy-scrub checkpoints |
| **Demonstrator Scale** | 14-rod Fredkin gate; 9-rod Bennett step | **Reversible 4-bit ALU** & **4-bit Pendulum-style Bijective RISC CPU** (`rev_risc4`) capable of physical **forward and reverse execution** |

---

## 3. Recommended Execution Order

To deliver the highest scientific and practical payoff earliest without destabilizing existing `PDK-0`/`PDK-1` workflows, execute in this order:

```text
R1 (Pipelined Reversible Clock + Modulated Locks in steric-sim)
  └─► R3 (Automated Bennett/Bijective Synthesis + 2-Tier 3D Mirror P&R in steric-eda)
        └─► R4 (Reversible 4-Bit ALU + Pendulum Bijective RISC CPU Demonstrators)
              ├─► R2 (Coupled High-Q Resonant Flywheel Clock DOF in steric-sim)
              └─► R5 (10k+ Rod Solver Scaling + steric-app Reversible Diagnostics)
```

**Why R1 → R3 → R4 before R2:** Proving constant-phase pipelined sub-Landauer synthesis and a zero-garbage bijective CPU under exact kinematic First-Law accounting validates the entire compiler and 3D physical fabric first; plugging in the dynamic flywheel DOF (R2) then tests real mechanical energy recycling against an already-verified 1,000+ rod processor workload.

---

## 4. Phased Technical Plan

### Milestone R1 — Constant-Phase Pipelined Reversible Clocking & Modulated Locks (`steric-sim`)

**Problem solved:** Eliminates the $O(D)$ clock-phase explosion and $1/(2D)$ throughput collapse of naive retractile clocking while preventing thermal drift in large circuits.

1. **Pipelined Reversible Power-Clock (`clock.rs`):**
   - Add `ClockTopology::ReversiblePipelined` (8-phase split-level / SCRL-style mechanical clock, `φ0..φ7`).
   - Each pipeline stage $k$ computes forward on its assigned phase while stage $k+1$ latches a copy; once stage $k+1$ holds the result, stage $k$'s mirror uncompute interlocks hold the reverse reference so stage $k$ retracts smoothly back to `0` along a single-valued potential surface (zero snap-through, zero bit erasure).
   - Preserves $1\text{ operation / clock cycle}$ throughput at any circuit depth $D$ using a fixed 8-camshaft drive.
2. **Adiabatically Modulated Detents (`model.rs`, `solver.rs`):**
   - Extend `RodSpec` with an optional `detent_gate_phase: Option<usize>` (default `None`, preserving 100% backward compatibility).
   - Rather than a static bistable barrier (which forces snap-through dissipation $\sim U_{\text{detent}}$ on every switch), barrier stiffness scales smoothly with the gating clock waveform $g(\phi) \in [0, 1]$: barrier is $0$ during transition and rises adiabatically *only after* the rod has settled into its logic well.
   - Prevents Brownian escape errors in deep pipelines without sacrificing sub-`kT` energy scaling.
3. **Verification Gate (R1):**
   - 8-stage pipelined reversible dual-rail shift/XOR chain (`~96 rods`) runs continuously at $300\text{ K}$ with:
     - `0` logic bit errors across 20 full cycles,
     - dissipation `< 0.50 kT / gate-op` at adiabatic frequency,
     - exact First-Law energy residual `< 1e-4`.

---

### Milestone R2 — Coupled Resonant Flywheel Power-Clock (`steric-sim`)

**Problem solved:** Moves beyond an infinite-mass idealized clock to model actual mechanical energy recovery, flywheel $Q$-factor losses, and clock-rail phase jitter under real workloads.

1. **Dynamic Flywheel / Camshaft State (`clock.rs`, `solver.rs`):**
   - Introduce `ClockDriveMode`:
     - `Kinematic` (existing prescribed $\theta(t) = \omega t$, default for fast sweeps).
     - `ResonantFlywheel { inertia_kg_m2, quality_factor, target_omega, drive_torque_limit }` — adds a coupled rotational degree of freedom $(\theta, \dot\theta)$ integrated symplectically alongside all rod DOFs inside the BAOAB loop.
   - Reaction torque from every clock-driven rod is summed directly:
     $$\tau_{\text{load}}(\theta, \mathbf{q}) = -\sum_{i} \frac{\partial U_{\text{clk},i}(q_i, \theta)}{\partial \theta}.$$
   - A gentle, low-bandwidth replenishment torque balances intrinsic flywheel bearing loss ($\propto \dot\theta / Q$) and circuit phonon dissipation so average speed stays locked to $\omega_{\text{target}}$.
2. **Energy Accounting Upgrade (`EnergyTelemetry`):**
   - Track `flywheel_kinetic`, `flywheel_bearing_loss`, `external_drive_work`, and `net_energy_recycled_fraction` (ratio of elastic energy returned to the flywheel vs. peak elastic energy injected per cycle).
3. **Verification Gate (R2):**
   - On a 500+ rod dual-rail reversible ALU at $Q = 10^6$:
     - `> 98%` of peak clock spring energy is recycled back into the flywheel per cycle.
     - Dual-rail balance keeps peak-to-peak flywheel angular velocity ripple $|\Delta \dot\theta / \dot\theta| < 0.5\%$ across arbitrary operand transitions (verified against an unbalanced single-rail control that exhibits measurable phase ringing).
     - Closed First-Law residual (including flywheel kinetic energy and bearing loss) stays `< 1e-4`.

---

### Milestone R3 — Reversible Synthesis, Bijective IR & 2-Tier 3D Mirror P&R (`steric-eda`)

**Problem solved:** Enables automatic compilation of large circuits into sub-Landauer 3D mechanical layouts without cross-die ancilla routing congestion.

1. **Two Synthesis Frontends (`crates/steric-eda/src/reversible_synth.rs`):**
   - **Frontend A — Automated Bennett Compute–Copy–Uncompute (Yosys JSON → Reversible SCRL):**
     - Ingests any combinational Yosys JSON DAG (same `yosys.rs` parser used today).
     - Lowers every gate into dual-rail forward stages $F_0 \dots F_{L-1}$, inserts a non-destructive dual-rail output copy stage $C$, and generates the exact reverse mirror network $F_{L-1}^{-1} \dots F_0^{-1}$ that restores every internal ancilla rod to `q = 0`.
     - Supports **Bennett pebbling** (`PebbleSchedule::Linear` vs. `PebbleSchedule::LogSpace { checkpoints }`) for deep pipelines to bound live rod count to $O(S \log T)$.
   - **Frontend B — Native Bijective Gate IR (`RevNetlist`):**
     - Explicit enum `RevGate { Cnot, Toffoli, Fredkin, Peres, Swap }` (no `Any`, clean `serde` JSON & `.real` RevLib parser).
     - Lowers directly to conservative dual-rail mechanical macros without converting through irreversible Boolean intermediates — cutting ancilla overhead by `3×–5×` on arithmetic blocks (e.g., Cuccaro ripple-carry adder uses only 1 ancilla bit for arbitrary bit-width $N$).
2. **2-Tier 3D Mirror Floorplan (`crates/steric-eda/src/mirror_pnr.rs`):**
   - Exploits the third dimension cleanly for both `PDK-0` (linear) and `PDK-1` (Merkle rotary):
     - **Tier 0 (Forward Compute `F`):** X-rods at `z = 0.0`, Y-rods at `z = 0.52` (cranks at `z = -0.40` / `+0.92` for `PDK-1`).
     - **Tier 1 (Mirror Uncompute `F⁻¹`):** Exact spatial mirror stacked directly above at `z = 1.60` / `z = 2.12` (cranks at `z = +1.20` / `+2.52`), leaving a clean `0.28`–`0.68` vertical clearance envelope.
     - **Vertical Z-Coupler Pins:** Short rigid vertical pin linkages couple matching `(F_k, F_k⁻¹)` nodes directly in $Z$, eliminating cross-die return routing tracks.
   - Reuses the existing 4-pass barycenter ordering + 4-row `S`-serpentine folding within each tier so large reversible circuits maintain a compact near-square footprint.
3. **Reversible Mechanical DRC (`drc.rs`):**
   - Swept-AABB 3D collision checks across all 4 Z-layers + Z-coupler pins + `PDK-1` crank sweeps.
   - **Static Uncompute Balance Check:** Verifies every ancilla rod has a matched uncompute driver on the complementary clock phase and returns to `q = 0` at cycle closure (catching "orphaned garbage" statically before simulation).
   - **Dual-Rail Load Symmetry Audit:** Reports max clock-phase load imbalance across all 8 phases.
4. **Verification Gate (R3):**
   - Synthesizing a 4-bit Cuccaro reversible adder from `RevNetlist` and a 4-bit combinational block from Yosys JSON both pass 3D DRC with **0 errors, 0 warnings**, return every ancilla rod to `q < 0.05` at end-of-cycle, and dissipate `< 0.5 kT / gate-op` at $300\text{ K}$.

---

### Milestone R4 — Large-Scale Demonstrators: Reversible ALU & Pendulum Bijective RISC CPU

**Problem solved:** Proves end-to-end large-scale reversible computing on a real programmable processor that runs indefinitely with zero garbage accumulation.

1. **`--builtin rev_alu4` (4-Bit Reversible Arithmetic/Logic Unit):**
   - Bijective in-place `(A, B, OP) → (A, A ⊕_op B, OP)` supporting `ADD`, `SUB`, `XOR`, `ROTL` using Cuccaro reversible ripple-carry addition (`< 0.5 kT / bit-op` at $300\text{ K}$).
2. **`--builtin rev_risc4` (4-Bit Pendulum-Style Bijective Mechanical RISC CPU):**
   - Inspired by Vieri / Frank's **Pendulum** reversible architecture:
     - **Registers:** `R0..R3` (4-bit dual-rail reversible registers), `PC` (program counter), `BR` (reversible branch-offset register), and `DIR ∈ {+1, -1}` (execution direction bit).
     - **Bijective ISA:**
       - `ADD rd, rs` (`rd ← rd + rs mod 16`; inverse is `SUB`)
       - `SUB rd, rs` (`rd ← rd - rs mod 16`; inverse is `ADD`)
       - `XOR rd, rs` (`rd ← rd ^ rs`; self-inverse)
       - `ROTL rd` (1-bit circular rotate left; inverse is `ROTR`)
       - `SWAP rd, rs` (Fredkin register swap; self-inverse)
       - `BNEZ rs, imm` / paired `COMEFROM` (XORs `imm` into `BR` when `rs != 0`, and `PC ← PC + DIR * (BR == 0 ? 1 : BR)` — strictly 1-to-1 reversible control flow with zero branch-history garbage!).
     - **Physical Reverse Execution Demo:** Run Fibonacci forward for 6 cycles `(0,1) → (1,1) → (1,2) → (3,2) → (3,5) → (8,5) → (8,13)`, flip `DIR = -1`, and watch the exact same 3D mechanical CPU physically **un-execute Fibonacci backward** back to `(0, 1)`!
3. **Macro 3D-Printable Reversible Demonstrator:**
   - Extend `--split-plates` STL exporter for a 3D-printed `polymer-mm` hand-cranked Fredkin gate & 1-bit reversible Cuccaro adder desk model (support-free flat-bed plates with camshaft).
4. **Verification Gate (R4):**
   - `rev_risc4` executes 6 forward + 6 reverse Fibonacci instructions at $300\text{ K}$ on `PDK-1` with **0 DRC errors/warnings**, exact forward and reverse register recovery back to `(0, 1)`, zero residual ancilla bits, and verified **sub-Landauer energy per instruction** (`< kT ln 2` per gate-op).

---

### Milestone R5 — 10,000+ Rod Solver Scaling & `steric-app` Reversible Diagnostics

**Problem solved:** Makes multi-thousand-rod reversible computers fast to simulate in CI and intuitive to inspect visually in `steric-app`.

1. **Solver Scaling (`steric-sim`):**
   - Static CSR (compressed sparse row) interlock adjacency list per rod so per-step steric force evaluation is $O(E)$ with contiguous L1-friendly memory access (zero scatter contention).
   - Optional `rayon` feature (`steric-sim/parallel`) for multi-threaded BAOAB integration across rod chunks on `> 2,000` rod circuits, targeting `> 300M DOF-steps/sec` on Apple Silicon / desktop multi-core CPUs.
2. **Workbench Reversible Mode (`steric-app`):**
   - **3D Tier Cutaway Presets:** One-click slice toggles for `Both Tiers`, `Forward Tier (F)`, and `Mirror Uncompute Tier (F⁻¹)` alongside existing `Z Slice` slider.
   - **Landauer Gauge:** Live inspector readout showing `Q_diss / (kT ln 2)` per gate-op (green badge when operating in the sub-Landauer regime `< 1.0× Landauer`).
   - **Bijective Direction Control:** For `rev_risc4`, a `Forward (+1) | Reverse (-1)` segmented control in the left sidebar lets users flip `DIR` live and watch the 3D processor run backward!
   - **Flywheel Scope Tab:** When `ResonantFlywheel` is active, plot $\dot\theta(t)$ phase stability and `% Energy Recycled` inside the collapsible Analysis Drawer.

---

## 5. Thermal Error Containment & Entropy-Scrub Checkpoints

At $10^4\text{–}10^6$ rods running for billions of cycles at $300\text{ K}$, even an exponentially rare thermal bit flip ($p_{\text{err}} \sim e^{-\Delta E / k_B T}$) will eventually occur. In an un-guarded reversible machine, a single flipped bit breaks uncomputation and leaves a stuck rod.

`steric` models the complete physical solution cleanly:

1. **Modulated Holding Wells (R1):** Adiabatically ramped locks keep $\Delta E \ge 40\,k_B T$ during hold windows ($p_{\text{err}} < 10^{-17}$ per cycle) with zero snap-through cost during transitions.
2. **Hierarchical Entropy-Scrub / Cooling Checkpoints:** Every $M$ reversible instructions (e.g., $M = 10^4\text{–}10^6$), an explicit irreversible majority-vote / parity check corrects any rare thermal drift and dumps accumulated entropy into the thermal bath, paying $\approx 1\,k_B T$ per checkpoint bit amortized over $M$ operations ($\Delta Q_{\text{avg}} \approx 1/M\,k_B T \ll 10^{-3}\,k_B T/\text{op}$).
3. **CI Fault-Injection Harness (`steric-sim`):** Add a deterministic fault-injection test (`inject_thermal_bit_flip(rod_idx)`) that verifies both failure detection (uncompute residual spike) and recovery at the next checkpoint.

---

## 6. Summary Acceptance Matrix

| Milestone | Key Deliverable | Primary CI Ground-Truth Gate |
| :--- | :--- | :--- |
| **R1** | `ClockTopology::ReversiblePipelined` + modulated detents | 8-stage reversible pipeline `< 0.50 kT/gate-op` at $300\text{ K}$, `0` errors, residual `< 1e-4` |
| **R2** | `ResonantFlywheel` coupled clock DOF | `> 98%` elastic energy recycled, `< 0.5%` $\dot\theta$ ripple under dual-rail load, closed First-Law audit |
| **R3** | Automated Bennett + `RevNetlist` synthesis & 2-tier 3D mirror P&R | 4-bit Cuccaro adder + Yosys combinational block: `0` DRC errors/warnings, ancilla reset `< 0.05`, `< 0.5 kT/gate-op` |
| **R4** | `rev_alu4` & `rev_risc4` Pendulum bijective RISC CPU | 6 forward + 6 reverse Fibonacci cycles recover `(0, 1)` at $300\text{ K}$ with zero garbage & sub-`kT` per gate-op |
| **R5** | CSR/Rayon scaling + `steric-app` Landauer/Tier/Reverse UI | `10,000+` rod sweep runs cleanly in CI; `steric-app` headless layout tests pass at `960×600` & `1360×840` |
