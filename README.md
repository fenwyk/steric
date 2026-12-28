![steric — Mechanical SPICE, reversible EDA & 3D CAD for sub-Landauer nanomechanical computing](docs/assets/banner.png)

# steric

**Reduced-order physics ("Mechanical SPICE"), reversible mechanical EDA, and interactive 3D CAD for diamondoid rod logic, SOI silicon MEMS flexures, and sub-Landauer computing.**

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`).

**[Try the Live WebGPU Workbench →](https://fenwyk.github.io/steric/)** *(zero-install Chrome / Edge / Safari 26+ WebGPU — includes Guided Tour stops: [Pendulum 2-Tier CPU](https://fenwyk.github.io/steric/?tour=pendulum) · [8-Phase Streaming Computer](https://fenwyk.github.io/steric/?tour=streaming) · [PDK-2 Silicon MEMS Adder](https://fenwyk.github.io/steric/?tour=mems) · [100k-Rod GPU Fabric](https://fenwyk.github.io/steric/?tour=gpu100k))*

![steric Lattice Dark workbench showing the 8-Phase Streaming Reversible CPU with Resonant Flywheel and live Timeline Scrubber](docs/assets/workbench.png)

## Why `steric`?

Mechanical computing has always been stuck between two extremes: atomistic molecular dynamics can only simulate a single logic gate for nanoseconds, while abstract gate-level simulators ignore thermal bit flips, steric wall stiffness, friction jamming, and Landauer heat dissipation.

`steric` fills that missing middle in one native GPU workbench and EDA toolchain—bridging calibrated single-contact physics all the way up to autonomous stored-program mechanical CPUs and 3D-printable hardware:

- **Three physical scales, one solver** — Switch seamlessly between LAMMPS/`eutactic`-calibrated **Diamond (`nm`)** sliding/rotary rods (`PDK-0` / `PDK-1`), monolithic **Silicon MEMS (`µm`)** SOI compliant flexures (`PDK-2`), and incline-plane calibrated **Polymer (`mm`)** 3D-printable mechanisms—all audited against exact First-Law energy conservation.
- **Compile Verilog, Yosys, RevLib, Pendulum ASM, or Janus directly to 3D rods** — Synthesize combinational and sequential RTL, automated Bennett reversible circuits, or structured **Janus** reversible programs (`procedure`/`call`/`uncall`, `local`/`delocal`, `if/fi`, `from/until`, SRAM) into DRC-clean 2-Tier 3D Mirror layouts.
- **Simulate up to `1,000,000` rods on GPU with live flywheel coupling** — Zero-scatter WGSL WebGPU compute drives BAOAB Langevin dynamics, cubic anharmonic steric contacts, and coupled $Q = 10^6$ resonant flywheels directly into the 3D CAD viewport (`71+ fps` live on `100k` rods, `265.8 M rod-steps/s` on `1M` rods).
- **Author, verify, poke, run, and reverse live in 3D** — Sketch custom rod logic directly on a snapped 2.5D **Blank Mechanical Grid** using the viewport **`Orbit (1) | Poke (2) | Draw Rod (3) | Lock (4)`** tool strip, grab any rod with the compliant virtual-spring **Poke** tool (or drag empty space as a manual **Hand Crank**) to feel steric locks block live, edit selected rod properties & interlock polarities inline with 64-step **`⌘Z`/`⇧⌘Z`** Undo/Redo, stamp or save reusable **`.steric-cell`** standard cells, switch into the full-height side-by-side **`Author` Studio** (`Verilog RTL | Pendulum / Janus | Testbench`) with bidirectional **Source ↔ 3D Cross-Probing**, run the real-physics **Truth-Table Testbench** (verified against the Boolean Verilog oracle with one-click **Drive 3D**), step forward and backward through Janus/Pendulum programs in the **Time-Travel Debugger** with register/SRAM diff highlighting and **Energy & Load Hotspots**, switch seamlessly across **`Simulate | Author | Analyze | Fab`** modes, hit **`⌘K`** for plain-language Command Palette search or **`⌘N`** for the categorized New Circuit Wizard, right-click any rod in 3D to isolate its steric interlocks or clock phase, pin multiple rods into the stacked **Signal Analyzer**, flip a single physical `DIR` lever to reverse an autonomous stored-program CPU back to its exact initial state, attach live 3D sorting rotors, linear valves, or 3-DOF robotic arms to any output rod directly in the sidebar, run off-thread Adiabatic/Thermal sweeps with one-click clock optimization, and follow the 5-step **Guided Playbook**.
- **Save `.steric` projects, export review packages, foundry MEMS masks, or print-and-crank kits** — Save/restore unified `.steric` project bundles (`⌘S`/`⇧⌘O` and `--project`) including **Shareable WebGPU Story** camera/lens/explode slide tours, compare runs side-by-side in the **A/B Experiment Bench** (`Auto A/B 1× vs 4× Adiabatic` + live Landauer deltas), export one-click **Engineering Review Packages** (`⇧⌘P` / `steric-eda --report-dir`) bundling `REPORT.md`, `ASSEMBLY_GUIDE.md`, `report.json`, pure-Rust GPU PNG renders, circuit JSON, HDL source, and masks, run desktop 3D-print **Jam-Margin & Tolerance Envelope Sweeps** (`μs ∈ [0.15, 0.45]`) with a live **3D Jam Margin Heatmap** lens, calibrate any FDM printer in-app via the **30-Second Printer Calibration Wizard** (`0.15 / 0.25 / 0.35 mm` gauge coupon + tilt-slip angle), step through the 5-step **Exploded Assembly Guide**, audit all built-in circuits (`steric-eda --audit-presets`), tape out binary **GDSII v6.0** (`.gds`) + **SVG** `PDK-2` **Multi-Poly Surface (`POLY1/POLY2/METAL`)** or **Planar SOI** MEMS masks with 2D inter-polygon overlap DRC and live **MEMS Reliability & Tribology** analysis (bending strain, stiction safety factor, and Archard wear endurance across `Bare Si / FDTS / ALD Al₂O₃ / UNCD / Non-Contact`), pack watertight `<= 220×220 mm` flat-bed STL kits with raised **embossed 3D pin & frame labels**, or deploy the zero-install **`2.86 MiB`** WebGPU showcase ([`web/`](web/)).

> **`steric` + [`eutactic`](https://github.com/fenwyk/eutactic):** `eutactic` is the physical atomistic layer underneath `steric`. Author, verify, and calibrate `10³–4×10⁶`-atom mechanisms in `eutactic` and drop the exported material JSON directly into `steric` (`--material-json`) for closed-loop stiffness, anharmonic PMF, mass, and phonon-drag fidelity.

## Quick Start

```bash
# 1. Launch the interactive 3D workbench (native desktop)
cargo run --release -p steric-app

# 2. Synthesize an autonomous stored-program Janus reversible computer with DRC
cargo run --release -p steric-eda --bin steric-eda -- --builtin autonomous_computer --circuit autonomous_janus.json

# 3. Export a ready-to-print hand-crank Desktop Fab STL kit (<= 220x220 mm bed)
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --material polymer --split-plates ./plates_cuccaro1
```

<details>
<summary><strong>Full headless CLI, calibration, WebGPU &amp; test cheatsheet</strong></summary>

```bash
# Run all physics, calibration, reversible sub-kT, and EDA verification gates
cargo test --release --workspace
cargo test --release -p steric-sim --features parallel

# Run headless sub-kT Fredkin/Bennett & shift-register benchmarks
cargo run --release -p steric-sim --bin steric-bench

# Compile custom Janus, Yosys JSON (Bennett reversible), or RevLib .real designs
cargo run --release -p steric-eda --bin steric-eda -- --janus program.janus --circuit program_auto.json
cargo run --release -p steric-eda --bin steric-eda -- --yosys design.json --bennett --circuit design_rev.json
cargo run --release -p steric-eda --bin steric-eda -- --real circuit.real --circuit circuit_rev.json

# Target PDK-1 Merkle rotary linkages or PDK-2 monolithic SOI silicon MEMS flexures (+ GDSII/SVG tapeout)
cargo run --release -p steric-eda --bin steric-eda -- --builtin rev_risc4 --pdk pdk1 --circuit rev_risc4_pdk1.json
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --pdk pdk2 --export-gds cuccaro1.gds --export-svg cuccaro1_masks.svg

# Ingest calibrated LAMMPS AIREBO or eutactic neural Δ-NN material profiles
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro1 --material-json data/calibration/eutactic_pdk0_delta_300k.json
cargo run --release -p steric-app -- --material-json data/calibration/diamond_100_airebo_300k.json
cargo run --release -p steric-app -- --load rev_risc4_pdk1.json --hexapod

# Export a LAMMPS AIREBO calibration deck or fit polymer friction from incline-plane CSV trials
cargo run --release -p steric-sim --bin steric-calibrate -- --export-lammps ./md_deck --out calibrated.json
cargo run --release -p steric-sim --bin steric-calibrate -- --incline data/calibration/polymer_pla_incline.csv --out polymer_pla.json

# Audit all 15 built-in circuits (DRC, JSON round-trip, First-Law stepping) or export a Review Package
cargo run --release -p steric-eda --bin steric-eda -- --audit-presets
cargo run --release -p steric-eda --bin steric-eda -- --builtin cuccaro4 --pdk pdk2 --save-project cuccaro4.steric --report-dir ./review_cuccaro4
cargo run --release -p steric-app -- --project cuccaro4.steric

# Verify browser WebGPU compilation and build the static showcase bundle (requires Trunk)
cargo check --target wasm32-unknown-unknown --workspace
(cd web && trunk build --release)
```

</details>

## Sub-Landauer Reversible Computing & Verified Physics

Conventional mechanical logic slams against two physical walls: static bistable detents snap irreversibly (dissipating orders of magnitude above $k_B T \ln 2$), and fixed-phase cascades stall as circuit depth grows.

`steric` solves both mechanistically across its physics core and EDA compiler:

- **Constant 8-phase SCRL clocking + 2-Tier 3D Mirror uncompute:** Forward logic (`z = 0.0 / 0.52`) and its exact mirror inverse (`z = 1.60 / 2.12`, linked by vertical Z-couplers) run on an overlapping 8-phase schedule with adiabatically modulated detents—achieving 1 op/cycle throughput with zero snap-through and zero garbage bits.
- **Autonomous stored-program Janus computer:** Compiles high-level reversible **Janus** loops and procedures into a self-driving 2-Tier 3D Mirror fabric with on-fabric `PC`/`BR`, mask-programmed steric Instruction ROM, physical `BNEZ`/`COMEFROM` zero-comparator, and 1-pass Fredkin-routed mechanical SRAM—all driven off one coupled $Q = 10^6$ resonant flywheel with zero host stepping.
- **Closed-loop atomistic & macro calibration:** Cubic anharmonic contact walls ($F = k_1 p + k_3 p^3$) fit real 320-atom LAMMPS `AIREBO` diamond(100) PMFs and 2,215-atom `eutactic` neural Δ-NN cells to `< 1%` RMSE, while multi-load incline-plane regressions calibrate FDM PLA Coulomb friction for desktop prints.

| Verified Gate / Benchmark | Measured Result | Conditions / Oracle |
| --- | ---: | --- |
| Autonomous Janus CPU (`19,177` rods, 41.7 MHz) | **`0.2896 kT/op`** (`42% < kT ln 2`) | **`100.00%`** flywheel elastic recycling (Metal GPU) |
| Autonomous Janus CPU forward + `DIR`-flip reverse | **Bit-exact reset** (`PC, BR, R0..R3, M0..M3`) | Live `300 K` Metal GPU (`17,865` rods, `0` DRC issues) |
| Streaming CPU + coupled `rev_sram` (`2,707` rods) | **`0.4054 kT/op`** / **`100.00%`** recycling | `2.99e-6` First-Law residual; live TMR fault healing |
| `1,000,000`-rod coupled flywheel fabric (`1M` interlocks) | **`265.8 M rod-steps/s`** | Apple M4 Metal (`98,690` live contacts, zero NaNs) |
| LAMMPS `AIREBO` H-diamond(100) anharmonic wall fit | **`0.83%` RMSE** (`R² = 0.99911`) | `3.8×` tighter than linear wall (`3.14%` RMSE) |
| Printable Desktop Fab `--split-plates` (`rev_fredkin`, `cuccaro1`) | **`0` open / non-manifold edges** | Fits `<= 220×220 mm` bed, `z_min = 0.00 mm` |
| `PDK-2` SOI Silicon MEMS GDSII v6.0 tapeout (`cuccaro1.gds`) | **`2,594` closed polygons, 5 layers** | `167.96 × 89.28 µm` die, `0.250 µm` min width (`PDK-2 PASS`) |

## Workspace

| Crate / Dir | Role | Highlights |
| --- | --- | --- |
| **`steric-sim`** | Headless Mechanical SPICE & WGSL GPU compute | SI/reduced BAOAB Langevin & Velocity-Verlet solver, cubic anharmonic 2D rounded-box steric SDF, 3 clocking topologies, coupled $Q = 10^6$ resonant flywheel, TMR/parity entropy-scrub checkpoints, `DiamondNm` / `SiliconMemsUm` / `PolymerMm` regimes, `wgpu 31` zero-scatter CSR compute (`1M+` rods), and `steric-calibrate` / `steric-bench` CLIs. |
| **`steric-eda`** | Reversible & RTL mechanical EDA compiler | Built-in Verilog RTL, **Janus** structured reversible compiler, **Pendulum ASM** assembler, Yosys JSON + Bennett synthesis, RevLib `.real` I/O, parameterized mechanical SRAM (`rev_sram`), streaming & autonomous stored-program CPUs, 2-Tier 3D Mirror P&R (`PDK-0` / `PDK-1` / `PDK-2`), swept-AABB + MEMS + uncompute DRC, `PDK-2` binary GDSII v6.0 + multi-layer SVG masks, and watertight `--split-plates` STL export. |
| **`steric-app`** | Interactive 3D CAD workbench | `lumina-ui` + shared-device `wgpu 31` instanced CAD viewport with toggleable live 3D flywheel rotor & eccentric camshaft (`G`), zero-copy GPU compute (`71+ fps` at `100k` rods), native platform menu bar (`File`/`Edit`/`View`/`Simulation`/`Help`), persisted **Preferences** (`⌘,`) with **Lattice** + `lumina-ui` built-in/custom TOML & JSON themes, **Export Current Theme…**, and live-preview configurable accent color (synced to 2D chrome and 3D selection rims), **Keyboard Shortcuts** directory (`⌘/` / `?`), syntax-highlighted Verilog / Pendulum ASM / Janus editors, Tier Cutaway, Exploded Assembly slider & Z=0 Build-Plate Preview + BOM, **Landauer Gauge**, **Flywheel Scope**, and native/browser JSON / `.zip` STL / `.gds` / `.svg` I/O. |
| **`web/`** | Browser WebGPU showcase | Zero-install `wasm32-unknown-unknown` Trunk bundle (`2.86 MiB` gzipped) with a floating **Guided Tour** (`?tour=pendulum\|streaming\|mems\|gpu100k`). |

## Documentation

- [Physics & Unit Architecture](docs/PHYSICS_AND_UNITS.md) — Reduced scaling, BAOAB Langevin integration, First-Law energy audit, and sub-Landauer scaling.
- [Mechanical PDKs & EDA Pipeline](docs/PDK_AND_EDA.md) — `PDK-0` / `PDK-1` / `PDK-2` rules, sequential synthesis, 3D P&R, DRC, and split-plate STL export.
- [Large-Scale Reversible Computing Plan](docs/REVERSIBLE_COMPUTING_PLAN.md) — 8-phase SCRL clocking, 2-Tier 3D Mirror uncompute P&R, Pendulum CPUs, and resonant flywheels.
- [Calibration Archive (`data/calibration/`)](data/calibration/README.md) — Real LAMMPS `AIREBO`, `eutactic` neural Δ-NN, and PLA incline-plane calibration CSVs & JSON profiles.
- [Phase 2](docs/PHASE2_ROADMAP.md), [Phase 3](docs/PHASE3_ROADMAP.md) & [Phase 4](docs/PHASE4_ROADMAP.md) Roadmaps — Completed milestones and active frontiers (GPU TMR wafer & `PDK-2` GDSII tapeout).
- [M1 Specification](docs/M1_SPEC.md), [Verilog Examples](examples/verilog/) & [Changelog](CHANGELOG.md) — Original design spec, RTL examples, and detailed release notes.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.
