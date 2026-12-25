# Physics & Unit Architecture (`steric-sim`)

`steric-sim` is a reduced-order "Mechanical SPICE" solver designed to simulate both nanometer-scale diamondoid rod logic (`diamond-nm`) and millimeter-scale 3D-printed macro mechanisms (`polymer-mm`) with identical conservative mechanics and exact thermodynamic accounting.

## 1. SI Boundary, Reduced-Unit Core

All public APIs, serialized `CircuitSpec` files, and UI readouts use **SI units** (`m`, `kg`, `s`, `N`, `J`, `K`). Internally, `SimWorld` integrates in dimensionless reduced units defined by `UnitScale`:

| Preset | Stroke $L_0$ | Reference Mass $m_0$ | Reference Time $T_0$ | Energy $E_0 = m_0 L_0^2 / T_0^2$ |
| :--- | :--- | :--- | :--- | :--- |
| **`diamond-nm`** | $0.4\text{ nm}$ | $3.5 \times 10^{-23}\text{ kg}$ | $1.0\text{ ps}$ | $5.6 \times 10^{-18}\text{ J}$ ($1{,}352\,k_B T$ at $300\text{ K}$) |
| **`polymer-mm`** | $3.0\text{ mm}$ | $1.0\text{ g}$ | $10.0\text{ ms}$ | $9.0 \times 10^{-5}\text{ J}$ |

Operating in reduced units keeps every displacement $q \in [0, 1]$, stiffness $k \sim \mathcal{O}(1\text{–}10^2)$, and timestep $\Delta t \approx 0.004\text{–}0.005$ well inside IEEE-754 `f64` sweet spots across 10+ orders of magnitude in length and 20 orders of magnitude in mass.

## 2. Integrator & First-Law Energy Audit

`SimWorld` advances every lumped axial segment using a **BAOAB Langevin / Velocity-Verlet** splitting:

1. **B + A1:** Half velocity kick with conservative forces (axial springs, bistable detents, hard stops, clock drives, 2-body steric interlocks) + half position drift.
2. **O (Thermostat / Friction):**
   - *Nanoscale (`Regime::Nanoscale`)*: Exact Ornstein–Uhlenbeck update with precomputed attenuation $c = e^{-\gamma \Delta t / m}$ and exact 128-level Marsaglia–Tsang Ziggurat Gaussian thermal bath $\sigma = \sqrt{(1 - c^2) k_B T / m}$.
   - *Macroscale (`Regime::Macro`)*: Stribeck-regularized dry Coulomb friction amplified by guide-sleeve normal preload and orthogonal steric contact side-loads, reproducing physical wedging/jamming at high friction ($\mu_s \ge 0.8$).
3. **Exact Midpoint Clock Work:** At frozen midpoint $q_1$, clock work $\Delta W_{\text{clk}} = U_{\text{clk}}(q_1, t + \Delta t) - U_{\text{clk}}(q_1, t)$ is accumulated directly, giving machine-precision First-Law closure:
   $$\text{Residual} = \left(E_{\text{mech}}(t) - E_{\text{mech}}(0)\right) - \left(W_{\text{clk}} - Q_{\text{diss}}\right) \approx 0.$$
4. **A2 + B:** Second half drift, conservative force evaluation (with inline AABB fast-reject across non-contacting steric interlocks), and second half kick.

## 3. Smooth $C^1$ Steric Interlock SDF

Each 2-body steric lock forbids a beveled rectangle $[a_{\min}, a_{\max}] \times [b_{\min}, b_{\max}]$ in $(q_a, q_b)$ configuration space using an exact $C^1$ rounded-box signed distance function (`steric.rs`). This guarantees smooth analytic force gradients ($\nabla U$ verified against finite differences to $10^{-7}$) and prevents discontinuous energy injection during sliding contact.

## 4. Sub-Landauer Reversible Thermodynamics & Coupled Flywheel

`steric-sim` supports three power-clock topologies (`clock.rs`) and two actuation modes:

- **`FourPhasePipelined`:** High-throughput overlapping 4-phase push/reset clocks with bistable detents ($45\,k_B T$ at $300\text{ K}$) for sequential state machines, counters, ALUs, and RISC cores.
- **`Retractile` (Bennett / Drexler Adiabatic):** Forward-compute (`φ0 → φ1 → ... → φN`) followed by exact reverse-order retraction (`φN → ... → φ1 → φ0`) with pure phonon drag ($3.5 \times 10^{-13}\text{ kg/s}$). Energy dissipation scales as $Q_{\text{diss}} \propto 1 / T_{\text{clk}}$ and crosses cleanly **below Landauer's limit** ($k_B T \ln 2 \approx 0.693\,k_B T$):
  - **14-rod Universal Reversible Fredkin (CSWAP) Gate:** `0.448 kT` (`1.86 zJ`) at `416.7 MHz`.
  - **9-rod Bennett Reversible 2-Bit Counter Step:** `0.3425 kT` (`1.42 zJ`) at `370.4 MHz`.
- **`ReversiblePipelined` (Constant 8-Phase SCRL + Modulated Detents):** Fixed 8-camshaft schedule (`φ0..φ7`) delivering `1 op/cycle` throughput at arbitrary depth $D$ using time-reversible symmetric interlocks (`[0.015, 1.45]^2`, smooth circular bevel) and adiabatically gated holding barriers (`RodSpec::detent_gate_phase`, `ClockChannel::DetentGate`) that raise $30\,k_B T$ wells strictly inside settled hold windows (`0` snap-through, `< 0.50 kT/gate-op`, `0` errors across 20 cycles at `300 K` on a 96-rod 8-stage pipeline).
- **`ClockDriveMode::ResonantFlywheel`:** Symplectically couples a finite-inertia rotational flywheel DOF $(\theta, \dot\theta)$ inside the BAOAB integrator with analytic reaction torque $\tau_{\text{load}} = -\partial U/\partial\theta$, intrinsic bearing $Q$-loss, and low-bandwidth replenishment drive. Verified on the 580-rod dual-rail `rev_alu4` at $Q = 10^6$: `> 98%` elastic energy recycling per cycle, `< 0.5%` angular-velocity ripple, and closed First-Law residual `< 1e-4`.
- **10,000+ Rod CSR / Rayon Scaling:** Static CSR interlock adjacency per segment removes scatter contention and supports optional multi-core parallel force evaluation (`--features parallel`), verified on a 10,240-rod reversible pipeline.

## 5. Ground-Truth MD & Macro Calibration (`steric-calibrate`)

`calibrate.rs` fits compact steric parameters directly against external atomistic MD or macro load-cell CSV tables, and exports a runnable 320-atom **LAMMPS AIREBO H-diamond(100)** potential-of-mean-force deck (`steric-calibrate --export-lammps ./md_deck`).
