# `steric` — Architecture & M1 Specification

> **Repository:** `https://github.com/fenwyk/steric`  
> **Goal:** Build the missing middle of nanomechanical computing—a reduced-order physical simulator ("Mechanical SPICE"), mechanical PDK + 3D EDA pipeline, and high-craft interactive 3D workbench bridging single-gate atomistic MD and full synthesized mechanical CPUs.

---

## 1. Workspace Split & Crate Boundaries

Clean 3-crate Cargo workspace (`edition = "2024"`, `unsafe_code = "forbid"`, strict clippy policy with `unwrap_used`/`expect_used`/`panic = "deny"` in libraries, explicit enums over `Any`/downcasting):

```text
steric/
├── Cargo.toml
├── clippy.toml
├── crates/
│   ├── steric-sim/   # Headless physics core, reduced-unit solver, PDK-0 cells, telemetry, serde
│   ├── steric-eda/   # Netlist IR, mechanical DRC (M1 stub -> M2-M3 Yosys + 3D P&R + STL/MD export)
│   └── steric-app/   # Interactive 3D workbench (lumina-ui 0.3 + custom wgpu 31 foreign_viewport)
└── docs/
    └── M1_SPEC.md
```

- **`steric-sim`** has **zero GPU, UI, or OS dependencies**. It builds cleanly on native desktop, headless CI, and `wasm32-unknown-unknown`, and exposes a thin CLI binary (`steric-sim` / `steric` in M2) for scripted parameter sweeps and CI regression assertions.
- **`steric-eda`** depends only on `steric-sim` (data/PDK/DRC contracts). In M1 it holds the clean circuit IR and builder APIs so M2–M3 Yosys synthesis and 3D Place & Route slot straight in without changing solver internals.
- **`steric-app`** depends on `steric-sim`, `steric-eda`, `lumina-ui 0.3` (from crates.io), `lumina-engine 0.3`, `wgpu 31`, and `glam`. It renders the 3D assembly into a shared-device `foreign_viewport` texture with zero CPU readback.

---

## 2. Outside-In User Workflow Gate

1. **Consumer tiers:**
   - **Library / Rust callers (`steric-sim`):** Build circuits programmatically or load `.steric.toml`/JSON specs, step deterministically, extract energy/error metrics.
   - **Headless CLI / CI:** Run reproducible frequency/temperature sweeps (`diamond-nm`, `polymer-mm`), assert First-Law energy conservation, dissipation ceilings, and zero-jam invariants in CI.
   - **Desktop Workbench (`steric-app`):** Native macOS/Linux/Windows interactive 3D CAD + oscilloscope + inspector powered by `lumina-ui` and `wgpu`.
   - **Browser Demo (`wasm32` WebGPU):** Same `steric-app` compiled to WebGPU/WASM for zero-install interactive inspection of M1–M4 circuits.
2. **Coexistence & clean boundaries:**
   - `steric-sim` owns no global state, no static RNG, and no global tracing subscriber—every `World` takes an explicit seed and returns structured diagnostics/trace rings.
   - `steric-app` uses `lumina-ui`'s native menu bar, standard theme system (light & dark), and `foreign_viewport` input routing without hijacking global hooks.
3. **Zero-config defaults + extensibility:**
   - Opening `steric-app` boots directly into a running, sunlit CAD view of the **4-phase 4-bit shift register** with sensible studio lighting, chamfered rods, phase palette, and live energy readout—zero setup required.
   - Every PDK material preset (`diamond-nm`, `polymer-mm`, or user-defined TOML) parameterizes `(L_0, M_0, T_0)` and regime dissipation cleanly without touching solver code.
4. **Operational loops beyond happy-path demos:**
   - **Deterministic trace replay:** Record compact per-tick `(q, v, energy, contacts)` ring buffers so users can scrub backward through a jam or thermal bit-flip at 1° clock-phase resolution.
   - **Automated sweeps & CSV/JSON export:** Measure adiabatic dissipation (`E_diss` vs `1 / T_clk`) and bit-error rate (`BER` vs `T_kelvin`) reproducibly for A/B architecture comparisons.
   - **First-Law invariant self-checks:** Built-in energy-audit counter continuously compares mechanical energy change against `W_clock − Q_dissipated`.
5. **First-person live feel (M1 verification gate):**
   - Exercise live orbit/pan/zoom, rod click-picking, X/Y/Z slice sliders, split-pane resizing, light + dark themes, and play/pause/phase-scrub in the real window before declaring M1 done.

---

## 3. M1 Physics Core (`steric-sim`)

### 3.1 Unit Architecture: SI Boundary, Reduced Internal Coordinates

All public configs, PDK specs, and UI readouts use explicit **SI units** (`m`, `kg`, `s`, `J`, `N`, `K`, `Hz`). On compilation into a `SimWorld`, `UnitScale { length_m, mass_kg, time_s }` converts every quantity into dimensionless reduced units where stroke `L_0 = 1.0`, unit-rod mass `M_0 = 1.0`, and characteristic period `T_0 = 1.0`:

| Derived Scale | Formula | `diamond-nm` (300 K) | `polymer-mm` (PLA macro) |
| :--- | :--- | :--- | :--- |
| Length `L_0` | Stroke length | `0.4 nm` (`4e-10 m`) | `3.0 mm` (`3e-3 m`) |
| Mass `M_0` | Reference 10-pitch rod | `3.5e-23 kg` | `3.4e-4 kg` |
| Time `T_0` | Reference mechanical scale | `1.0 ps` (`1e-12 s`) | `1.0 ms` (`1e-3 s`) |
| Energy `E_0` | `M_0 * L_0^2 / T_0^2` | `5.6e-18 J` (~1350 *k*T) | `3.06e-3 J` |
| Force `F_0` | `M_0 * L_0 / T_0^2` | `14.0 nN` | `1.02 N` |

**Why:** Keeps every solver state variable, stiffness, contact tolerance, and 3D viewport coordinate near `O(1)`—eliminating `f32` underflow/overflow for future WGSL compute shaders and preventing `f32` depth-buffer precision collapse at nanometer scale.

### 3.2 Mechanical Primitives & Potential Energy

Every rod `r` slides along a fixed world axis (`X`, `Y`, or `Z`) and is discretized into `N_seg >= 1` axial lumped segments (default `1` for local gate rods; `> 1` for long bus rods to capture finite acoustic wave velocity and longitudinal ringing). Each segment `i` holds scalar displacement `q_i` (nominal `0.0` = logic `0`, `1.0` = logic `1`) and velocity `v_i`.

Total conservative potential energy:

$$U(\mathbf{q}, t) = U_{\text{axial}} + U_{\text{detent}} + U_{\text{stop}} + U_{\text{clock}}(\mathbf{q}, t) + U_{\text{steric}}(\mathbf{q})$$

1. **Axial elasticity** (between adjacent segments of the same rod):
   $$U_{\text{axial}} = \frac{1}{2} k_{\text{axial}} (q_{i+1} - q_i)^2$$
2. **Bistable detent well** (for latches and signal rods, smooth $C^\infty$ minima at `0` and `1`, barrier `E_b` at `0.5`):
   $$U_{\text{detent}}(q) = 16\, E_b\, q^2 (1 - q)^2$$
3. **Travel hard stops** (smooth one-sided quadratic walls outside `[q_min, q_max]`):
   $$U_{\text{stop}}(q) = \frac{1}{2} k_{\text{stop}} \left(\max(0, q_{\min} - q)^2 + \max(0, q - q_{\max})^2\right)$$
4. **Compliant multi-phase power-clock** (4-phase raised-cosine / smooth trapezoidal waveform $c_p(t) \in [0, 1]$):
   - Drives a rod segment through a finite elastic drive spring $k_{\text{clk}}$ (bidirectional for clock bars, or directional push/restore coupling for logic rods).
   - **Key adiabatic behavior:** When a rod is sterically blocked by a lock knob, the drive spring elastically compresses instead of snapping, and returns its stored elastic energy to the clock source as $c_p(t)$ retracts.
5. **2-Body Steric Interlock Potential** (between crossing rods `A` and `B`):
   - A knob-on-knob interference region is defined as a rounded forbidden rectangle $[a_{\text{lo}}, a_{\text{hi}}] \times [b_{\text{lo}}, b_{\text{hi}}]$ with corner bevel radius $r_c$ in $(q_A, q_B)$ configuration space.
   - Let $d(q_A, q_B)$ be the exact signed distance to that rounded rectangle (negative inside), and penetration $\delta = \max(0, -d)$:
     $$U_{\text{steric}}(q_A, q_B) = \frac{1}{2} k_{\text{steric}}\, \delta^2$$
   - Because the rounded-box SDF is $C^1$ everywhere near contact onset, forces $\mathbf{F} = -\nabla U_{\text{steric}}$ are continuous, strictly obey Newton's third law (naturally exposing mechanical back-driving and race conditions), and yield exact contact normals for macro friction and diagnostic force glyphs.

### 3.3 Integrator & Dissipation Regimes

We use the **BAOAB Langevin splitting integrator** (Leimkuhler & Matthews):

1. **B:** $v \leftarrow v + \frac{\Delta t}{2m} F_{\text{cons}}(q, t)$
2. **A:** $q \leftarrow q + \frac{\Delta t}{2} v$
3. **O (Regime dissipation + thermostat):**
   - **`Regime::Nanoscale`** — exact Ornstein-Uhlenbeck update with phonon drag $\gamma$ and temperature $T$:
     $$v \leftarrow c\, v + \sqrt{1 - c^2}\sqrt{\frac{k_B T}{m}}\,\xi, \quad c = e^{-\gamma \Delta t / m}, \quad \xi \sim \mathcal{N}(0, 1)$$
     At $T = 0, \gamma = 0$, BAOAB reduces identically to symplectic Velocity Verlet.
   - **`Regime::Macro`** — regularized Coulomb/Stribeck dry friction proportional to sleeve preload + active steric contact normal force $N = |F_{\text{steric},\perp}|$, plus viscous air/material damping and optional gravity. Captures real-world pressure-angle wedging on 3D-printed mechanisms.
4. **A:** $q \leftarrow q + \frac{\Delta t}{2} v$
5. **B:** $v \leftarrow v + \frac{\Delta t}{2m} F_{\text{cons}}(q, t + \Delta t)$

### 3.4 Exact Energy Accounting (First-Law Audit)

Every step records:
- Mechanical energy $E_{\text{mech}} = K + U$
- Clock work injected $\Delta W_{\text{clk}}$ (integrated via midpoint rule over $c_p(t)$ change)
- Heat dissipated to bath $\Delta Q_{\text{diss}} = \sum \frac{1}{2} m (v_{\text{pre-O}}^2 - v_{\text{post-O}}^2)$

In conservative mode (`T = 0, γ = 0`), $\Delta E_{\text{mech}} - W_{\text{clk}} = 0$ within integration tolerance; in dissipative mode, net cycle dissipation $Q_{\text{cycle}} = W_{\text{clk,cycle}} - \Delta E_{\text{mech}}$ directly measures energy per logic op in `zJ` and `*k*T`.

---

## 4. M1 Built-In Circuits & Stopping-Rule Benchmarks

M1 is complete when all five verification gates pass automatically:

1. **Conservative Energy Invariant:** Free harmonic/axial chain + blocked clock-spring bounce at $T = 0, \gamma = 0$ holds $|\Delta E - W_{\text{clk}}| / E_{\text{peak}} < 10^{-5}$ over 100,000 steps.
2. **Boltzmann Equilibration:** Single damped rod in `diamond-nm` at `300 K` converges to $\langle \frac{1}{2} m v^2 \rangle = \frac{1}{2} k_B T$ within 2% across ensemble/time average.
3. **Clocked Rod-Logic Inverter & 2-Input NOR Gate:**
   - Verified truth tables across all input combinations (`0`/`1` output margins $> 0.85$ stroke).
   - **Adiabatic dissipation sweep:** Varying clock period $T_{\text{clk}}$ across 2 decades produces the theoretical $\propto 1/T_{\text{clk}}$ curve and crosses below **$1\,k_B T$/op** in the slow-clock regime.
   - **Thermal error sweep:** Elevated temperature / reduced barrier height measurably induces bit flips, confirming the noise model isn't cosmetic.
4. **4-Phase 4-Bit Shift Register (Active Restoration):**
   - Multi-stage clocked interlock chain propagating an arbitrary bit pattern (e.g., `1011`) cleanly across multiple full cycles with zero cumulative backlash.
   - Passes in both `diamond-nm` (300 K) and `polymer-mm` (with static Coulomb friction enabled); a negative test with steep pressure angle / high $\mu_s$ demonstrably jams and triggers a contact-stress alert.
5. **Live Interactive 3D Workbench Verification:**
   - Runs at 60–120 fps on M4 macOS inside `lumina-ui`.
   - Clicking any rod highlights its net and plots live `q(t)`, velocity, and steric force; switching `diamond-nm` ↔ `polymer-mm`, scrubbing clock phase, slicing X/Y/Z layers, and toggling color modes (Logic / Phase / Stress / Dissipation) all work smoothly.

---

## 5. M1 3D Renderer & `lumina-ui` Workbench (`steric-app`)

### 5.1 GPU Data Layout & Rendering Pipeline (`wgpu 31`)

- **Shared device:** Obtains `Arc<wgpu::Device>` and `Arc<wgpu::Queue>` from `lumina-ui`'s `SetupContext`, renders into an offscreen RGBA8/sRGB + `Depth32Float` target (4× MSAA optional) registered via `register_foreign_texture`, resized synchronously on `ViewportEvent::Resize`.
- **Static buffers (per circuit load):**
  - `RodStatic`: base origin, axis enum, length, cross-section `(w, h)`, rod/net ID, clock phase ID.
  - `KnobStatic`: parent `rod_id`, local offset, size, interlock ID.
  - `GuideStatic`: cutaway guide rails, housing frames, and clock comb geometry.
- **Dynamic buffer (per frame — 8 bytes/DOF):**
  - `SegmentState { q: f32, diag: f32 }` uploaded in one `queue.write_buffer` call.
  - Vertex shaders displace every rod segment and attached knob directly from `SegmentState[rod_id]`—zero CPU matrix builds per frame.
- **Render passes (4–5 instanced draw calls total):**
  1. **Main CAD pass:** Chamfered rod prisms (~36 tris) + chamfered knobs (~24 tris) + translucent/cutaway guides + emissive contact-force glyphs. Studio 3-point + hemisphere CAD lighting, bevel specular highlights, procedural contact/crevice darkening, and hardware X/Y/Z clip planes.
  2. **On-demand GPU Picking pass (`R32Uint`):** Triggered only on pointer click/hover-inspect; renders `rod_id + 1` to pick any single rod in O(1) GPU time.

### 5.2 Workbench Layout (`lumina-ui 0.3`)

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Top Toolbar: [Circuit Preset ▾] [Regime: diamond-nm | polymer-mm]        │
│              [▶ Play / Pause] [Step 1°] [Speed: 1 cyc/2s] [Color Mode ▾] │
├────────────────────┬──────────────────────────────────┬──────────────────┤
│ Left Panel         │ Center: 3D ForeignViewport       │ Right Inspector  │
│ • Circuit Tree     │ • Orbit / Pan / Zoom / Reset     │ • Selected Rod   │
│ • Clock Phase Ring │ • Click-to-pick rod & net        │   q, v, F_steric │
│ • X/Y/Z Slice Bars │ • Live HUD (tabular nums):       │ • Live q(t) Plot │
│ • Guide X-Ray      │   T, f_clk, E_diss (kT/op), FPS  │ • Energy Audit   │
├────────────────────┴──────────────────────────────────┴──────────────────┤
│ Bottom Drawer (collapsible): Phase Timeline Scrubber & Sweep Curves      │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 6. M1 Implementation Order

1. **Scaffold workspace** (`Cargo.toml`, `clippy.toml`, 3 crates, CI).
2. **Build `steric-sim` core:** `UnitScale`, `Regime`, rod/segment/knob/clock data structures, rounded-box steric SDF, BAOAB integrator, exact energy audit, and tests 1 & 2 (conservation + Boltzmann).
3. **Build `PDK-0` standard circuits & sweeps:** Inverter, 2-input NOR, 4-phase 4-bit shift register, `diamond-nm` and `polymer-mm` presets, and tests 3 & 4 (truth tables, adiabatic $1/T$ curve, BER, macro friction wedging).
4. **Build `steric-app` 3D viewport + workbench:** Custom instanced `wgpu 31` CAD renderer (chamfered rods/knobs, guides, contacts, clip planes, ID picking) wired into `lumina-ui`'s `foreign_viewport` with toolbar, inspector, slice controls, and phase timeline.
5. **Live verification & polish:** Exercise all interactive flows in the running native app, verify `cargo clippy --all-targets` and full test suite green, and commit M1 cleanly.
