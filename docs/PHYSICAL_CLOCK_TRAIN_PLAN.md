# Physical Clock-Train & Cam-Follower Transmission Plan (`steric`)

> **Status:** Level 1 (Physically Faithful 3D Mechanical Transmission driven by the live `ResonantFlywheel`), **Level 2 Milestone M1** (Opt-In `ClockTrainPhysicsMode::PhysicalCamLumped`, Moreau stick-slip cam pressure-angle wedging, clearance backlash, exact First-Law accounting, live Workbench toggle + diagnostics, and `steric-eda --clock-train cam` CLI audit), and **Level 2 Milestone M2** (GPU WGSL zero-extra-shared-memory 16-bar workgroup tree reduction, live GPU cam-follower contact/wedging/stick-slip/flywheel sliding torque, load-invariant bar mass & contact stiffness scaling up to 1M rods, and live zero-stall 3D rail sync & inspector diagnostics) implemented; Milestones M3–M4 (`PhysicalCamElastic` axial skew, matched dwell-cam STL export) designed for staged rollout.

## 1. Motivation & User Workflows

In `steric-sim`, `ClockDriveMode::ResonantFlywheel` already simulates a real rotating flywheel `(θ, ω)` with finite inertia $I$, bearing quality factor $Q$, and exact conservative reaction torque $\tau_{\text{load}} = -\partial U / \partial \theta$ summed across every rod's compliant clock spring.

However, real physical rod-logic machines — whether 3D-printed PLA desktop kits (`PolymerMm`), SOI silicon MEMS (`SiliconMemsUm`), or Drexler/Merkle diamondoid CPUs (`DiamondNm`) — transmit motion from the flywheel through a **physical mechanical drive train**:

$$\text{Flywheel } (\theta, \omega) \;\longrightarrow\; \text{Camshaft \& } N \text{ Cam Lobes} \;\longrightarrow\; \text{Scotch-Yoke Followers \& Bellcranks} \;\longrightarrow\; N \text{ Phase Clock-Bus Rails} \;\longrightarrow\; \text{Compliant Drive Tines} \;\longrightarrow\; \text{Logic Rods}$$

This plan separates the problem into two clean levels so every user pays only for the physics fidelity their workflow needs:

| Level | Scope | Physics Solver Overhead | Who Benefits |
|---|---|---|---|
| **Level 1** *(default)* | Visually and kinematically faithful 3D transmission driven by exact live `(θ, c_p(θ))` and per-rod `q` (visible tine deflection under steric load) | **0%** (`< 0.02 ms` overview, `< 0.3 ms` zoomed-in LOD) | Logic designers, Verilog/Janus programmers, educators, Landauer adiabatic energy audits, 100k-rod GPU fabrics |
| **Level 2** *(opt-in physics toggle)* | Explicit rigid-body cam-to-follower contact, backlash, Coulomb wedging, massive/elastic `ClockBar` DOFs, and separate drive-train dissipation telemetry | **2×–4×** smaller `dt` (lumped) / **3×–8×** (elastic skew) — opt-in only | 3D-print makers (`PolymerMm`), MEMS tribology/wear engineers (`SiliconMemsUm`), GHz wafer-scale clock-skew researchers |

---

## 2. Level 1 Architecture (3D Mechanical Transmission on Live Flywheel Physics)

Level 1 keeps the zero-overhead analytical compliant-spring coupling $U_i = \tfrac{1}{2} k_i (q_i - c_{p_i}(\theta))^2$ in `steric-sim` while replacing the previously disconnected floating side camshaft with a real, physically linked 3D transmission in `steric-app`:

1. **Flywheel & Eccentric Camshaft (`X = shaft_x`, along `Y`):**
   - Rotates at the exact live `ResonantFlywheel` angle $\theta$ (or kinematic phase angle).
   - Emits $N = \text{num\_phases}$ phase-coded cam lobes at `y_p` with angular offsets $2\pi p / N$.
2. **Scotch-Yoke Cam Followers (`KIND_CLOCK_FOLLOWER`):**
   - Each cam lobe `p` sits inside a machined slotted yoke frame mounted on linear guideways at `y_p`, translating along `+X` by the exact live phase displacement `c_p(θ) ∈ [0, 1]` stroke units (`u.phase_disp[p]`).
   - A horizontal transfer link spans from the follower yoke directly into the die's under-plane clock bus (for X-axis phases) or into a **45° miter bellcrank** (`X → Y` motion converter) for Y-axis phases.
3. **Under-Die Phase Clock-Bus Rails (`KIND_CLOCK_BUS`):**
   - Each active clock phase `p` gets a dedicated phase-coded rail riding cleanly underneath Tier 0 (`z = -0.68 - 0.24 * layer_slot`), moving in lockstep by `c_p(θ)` along the exact drive axis (`+X` for even X-rod phases, `+Y` for odd Y-rod phases) of the rods it powers.
   - Rails only span the bounding footprint of rods actually driven by phase `p`, keeping the underside crisp and readable.
4. **Compliant Spring Drive Tines (`KIND_CLOCK_TINE`, Close-Up LOD):**
   - Dedicated `clock_tine_instances` GPU buffer (always uploaded, culled at `camera.distance > 180.0` just like `knob_instances` so overview FPS stays untouched at 60 fps even on 102,400-rod fabrics).
   - Each tine spans vertically from the moving phase clock-bus rail (`base = origin + axis * c_p(θ)`) directly up to the clocked rod's bottom anchor (`tip = origin + axis * q_rod`)!
   - **Shear-flex visualization in `vs_main`:** Vertices at the bottom of the tine (`v.pos.z = -0.5`) track the clock bus displacement `c_p(θ)`, while vertices at the top (`v.pos.z = +0.5`) track the rod's actual displacement `q_rod`. When a rod moves freely, the tine stays upright; when a rod is **sterically blocked** by an interlock, you literally see the clock rail keep moving while the compliant spring tine visibly leans/flexes under load!

---

## 3. Level 2 Design (Opt-In `ClockTrainPhysicsMode` for Manufacturability)

Level 2 promotes the clock drive train from kinematic visual linkage to **first-class simulated physics**, gated behind an opt-in mode on `ClockSchedule` / `CircuitSpec` so zero-overhead ideal-spring simulation remains the default.

### 3.1 Public Data Model (`steric-sim::clock` & `steric-sim::model`)

```rust
/// Opt-in physical fidelity for the mechanical power-clock transmission.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ClockTrainPhysicsMode {
    /// Default zero-overhead ideal-skew clock: every rod couples to `c_p(theta)` via its
    /// compliant spring with exact reaction torque on the `ResonantFlywheel`.
    IdealSpring,
    /// Explicit massive rigid `ClockBar` per phase driven by physical cam-to-follower contact
    /// (pressure-angle wedging, print-clearance backlash, cam sliding friction & wear).
    PhysicalCamLumped(CamFollowerSpec),
    /// Multi-segment axially elastic `ClockBar` per phase capturing GHz acoustic wave lag
    /// (mechanical clock skew), bus elastic sag, and longitudinal bus resonance.
    PhysicalCamElastic {
        cam: CamFollowerSpec,
        /// Number of axial elastic finite elements per clock-bus rail (`4..=64`).
        bus_segments: usize,
        /// Young's modulus / axial wave stiffness scale (defaults to active `MaterialPreset`).
        axial_stiffness_scale: f64,
    },
}

/// Physical parameters of the cam-to-follower contact interface for Level 2 simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CamFollowerSpec {
    /// Pitch-circle base radius of each cam lobe in stroke units (governs max pressure angle).
    pub base_radius_strokes: f64,
    /// Total diametral backlash clearance between cam lobe and desmodromic yoke (stroke units).
    /// Maps directly from the 30-second Printer Calibration Wizard (`cal_clearance_mm / mm_per_stroke`).
    pub backlash_strokes: f64,
    /// Cam-to-follower contact stiffness (in reduced `k0` multiples).
    pub contact_stiffness_k0: f64,
    /// Kinetic & static Coulomb friction coefficient at the cam-follower sliding interface.
    pub cam_mu_static: f64,
    pub cam_mu_kinetic: f64,
    /// Effective mass of each phase's follower yoke + rigid clock-bus bar (in rod-mass units).
    pub bar_mass_rods: f64,
    /// Desmodromic (captive push+pull yoke) vs. spring-return unilateral follower.
    pub desmodromic: bool,
}
```

### 3.2 Mechanics, Wedging & First-Law Accounting

For each clock phase $p \in 0..N$, let $b_p$ be the physical `ClockBar` displacement (or vector $b_{p,0..M-1}$ in `PhysicalCamElastic` mode) and $s_p(\theta) = c_p(\theta)$ be the cam profile's instantaneous geometric lift at flywheel angle $\theta$:

1. **Backlash-Gapped Desmodromic Contact:**
   Define the clearance-shifted penetration $\Delta_p = s_p(\theta) - b_p$:
   - Inside the deadband $|\Delta_p| \le \tfrac{1}{2}\delta_{\text{cam}}$: normal cam force $F_{N,p} = 0$ (free coast / backlash lag!).
   - Push contact ($\Delta_p > \tfrac{1}{2}\delta_{\text{cam}}$): $F_{N,p} = k_{\text{cam}} (\Delta_p - \tfrac{1}{2}\delta_{\text{cam}})$.
   - Pull/return contact ($\Delta_p < -\tfrac{1}{2}\delta_{\text{cam}}$): $F_{N,p} = k_{\text{cam}} (\Delta_p + \tfrac{1}{2}\delta_{\text{cam}})$ if `desmodromic`, else `0` (relying on return spring).
2. **Cam Pressure Angle $\alpha_p(\theta)$ & Wedging Criterion:**
   For a flat-face or roller Scotch-yoke follower on base radius $R_0$, the local cam pressure angle satisfies:
   $$\tan\alpha_p(\theta) = \frac{|ds_p / d\theta|}{R_0 + s_p(\theta)}$$
   Normal force $F_{N,p}$ generates a transverse side-load $F_{\perp,p} = |F_{N,p}| \tan\alpha_p(\theta)$ on the follower guideway, adding sliding drag $\mu \cdot F_{\perp,p}$ opposing $\dot{b}_p$ plus cam-surface sliding friction at velocity $v_{\text{slip}} = \omega (R_0 + s_p(\theta))$.
   - Whenever $\mu_s \tan\alpha_p(\theta) \ge 1$ (classic self-locking cam wedge), the follower **physically binds in simulation**, spiking flywheel load torque $\tau_{\text{load}}$ and flagging a structured `CamWedgeDiagnostic { phase, angle_deg, pressure_angle_deg, peak_torque }`!
3. **Exact Flywheel Reaction Torque & First-Law Split:**
   $$\tau_{\text{cam},p} = F_{N,p} \frac{ds_p}{d\theta} + \tau_{\text{fric},p}$$
   - Every rod $i$ in phase $p$ couples to the **physical bar coordinate** $b_{p,m(i)}$ instead of ideal $c_p(\theta)$: $U_i = \tfrac{1}{2} k_i (q_i - b_{p,m(i)})^2$, applying equal-and-opposite reaction force $+k_i (q_i - b_{p,m(i)})$ onto bar segment $m(i)$.
   - `EnergyTelemetry` gains two additive breakdown fields (keeping total First-Law residual $|\Delta E_{\text{total}}| < 10^{-5}$):
     - `clock_train_dissipation`: friction + impact damping lost in the cam/follower/guideway train.
     - `max_clock_skew_strokes`: $\max_{p,m} |b_{p,m} - c_p(\theta)|$ (instantaneous lag + elastic skew across the die).
4. **CFL Timestep Safety:**
   - Compute $\omega_{\max,\text{cam}} = \sqrt{k_{\text{cam}} / m_{\text{bar}}}$ (and axial mode $\omega_{\max,\text{bus}} = 2\sqrt{k_{\text{axial}} / m_{\text{seg}}}$ in elastic mode).
   - Auto-scale `dt_reduced` (or sub-cycle the 8 clock-bar DOFs at `sub = 4..=8` inner Verlet steps per outer rod step so 100k logic rods don't pay the smaller `dt` when only 8 clock bars have high eigenfrequency!).
   - **Key insight — Sub-cycling the 8 clock bars eliminates most of the GPU throughput penalty!** Updating 8 lumped (or 64 segmented) clock bars inside `finalize_part1` / `finalize_part2` in shared memory adds negligible wall-clock time while preserving exact symplectic stability!

### 3.3 GPU Compute Integration (`crates/steric-sim/src/physics.wgsl`)

- Extend `wg_partials` with an `8`-element phase force accumulator `phase_f_acc[8]` (or `phase_seg_f_acc` for segmented bars) reduced in parallel inside the existing workgroup tree — **zero global atomic contention** even when 12,800 rods share a single phase on the 100k-rod fabric.
- `finalize_part1` / `finalize_part2` integrate the 8 `ClockBar` states alongside `(fw_theta, fw_omega)` using BAOAB + cam-follower contact, writing updated `bar_q[0..8]` into `WorldState` for both the next rod pass and zero-copy 3D rendering.

### 3.4 Consumer-Tier Surface (Outside-In Workflow Integration)

- **Workbench UI (`steric-app`):**
  - **Inspector → Calibration & Contact Wall** and **Fab → Desktop Fab / PDK-2 MEMS**: segmented control `Clock Train: Ideal Spring | Physical Cam | Elastic Skew` (default `Ideal Spring`), auto-seeded with the active calibrated printer's `cal_clearance_mm` and `cam_mu_static` when switching to `PolymerMm`!
  - **Jam-Margin Sweep (`steric-sim::jam_margin`):** When `PhysicalCamLumped` is enabled, sweeps both rod-interlock jamming AND cam pressure-angle wedging / backlash handoff failure, highlighting failing cam lobes directly in 3D (`ColorMode::JamMargin`).
  - **Flywheel Scope & First-Law Audit:** Displays split `Logic Heat` vs. `Cam-Train Friction`, peak cam pressure angle $\alpha_{\max}$, peak Hertzian contact load, and `Clock Skew` (ps / stroke).
- **Manufacturable STL & GDSII Export (`steric-eda`):**
  - `export_split_plates_stl` generates the exact shaped dwell-cam lobes matching `CamFollowerSpec::base_radius_strokes` and `backlash_strokes` so what passes `PhysicalCamLumped` simulation is geometrically identical to `plate_camshaft.stl`!
- **CLI & CI (`steric-eda` / `steric-bench`):**
  - `--clock-train ideal|cam|elastic` flag on `steric-eda` testbenches and engineering reports.

### 3.5 Phased Implementation Milestones

1. **M1 — CPU `PhysicalCamLumped` + `PolymerMm` Cam-Wedging & Backlash Gate (`steric-sim`):**
   - Implement `ClockTrainPhysicsMode::PhysicalCamLumped` in `SimWorld` with inner sub-cycling, exact First-Law conservation (`< 1e-6`), and unit tests proving: (a) steep low-$R_0$ cam wedges when $\mu_s \tan\alpha > 1$ while properly sized $R_0$ runs cleanly, (b) excessive print backlash delays retraction and triggers measurable steric collision heat, (c) frictionless desmodromic cam retains sub-$kT$ Landauer adiabatic scaling.
2. **M2 — GPU `physics.wgsl` 8-Phase Tree Reduction (`steric-sim`):**
   - Add `phase_f_acc[8]` workgroup reduction and cam-follower BAOAB update inside `finalize_part1`/`finalize_part2`, verified to match CPU `SimWorld` bit-closely on 4k–100k rod fabrics.
3. **M3 — `PhysicalCamElastic` Acoustic Skew & MEMS Cam-Wear Analyzer (`steric-sim`, `steric-eda`):**
   - Multi-segment axial `ClockBar` integration + `mems_reliability` Archard PV wear budget for cam-follower contact.
4. **M4 — Workbench Opt-In Toggle, 3D Cam-Lobe Jam Heatmap & Matched Dwell-Cam STL Export (`steric-app`, `steric-eda`):**
   - Wire UI toggle, live split dissipation telemetry, and matched shaped dwell-cam STL mesh emission in `export.rs`.
