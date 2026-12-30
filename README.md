![steric — Mechanical SPICE, reversible EDA & 3D CAD for sub-Landauer nanomechanical computing](docs/assets/banner.png)

# steric

**Reduced-order physics ("Mechanical SPICE"), reversible mechanical EDA, and interactive 3D CAD for diamondoid rod logic, SOI silicon MEMS flexures, and sub-Landauer computing.**

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`).

**[Explore the Docsite & Benchmarks →](https://fenwyk.github.io/steric/)** · **[Launch Live WebGPU Workbench →](https://fenwyk.github.io/steric/app/)** *(zero-install Chrome / Edge / Safari 26+ WebGPU — 6 Guided Tour stops: [Pendulum 2-Tier CPU](https://fenwyk.github.io/steric/app/?tour=pendulum) · [Autonomous Janus CPU](https://fenwyk.github.io/steric/app/?tour=janus) · [8-Phase Streaming Computer](https://fenwyk.github.io/steric/app/?tour=streaming) · [PDK-2 Silicon MEMS Adder](https://fenwyk.github.io/steric/app/?tour=mems) · [Desktop Fab Polymer Adder](https://fenwyk.github.io/steric/app/?tour=fab) · [100k-Rod GPU Fabric](https://fenwyk.github.io/steric/app/?tour=gpu100k))*

![steric Lattice Dark workbench showing the 8-Phase Streaming Reversible CPU with Resonant Flywheel and live Timeline Scrubber](docs/assets/workbench.png)

## Why `steric`?

Mechanical computing has always been stuck between two extremes: atomistic molecular dynamics can only simulate a single logic gate for nanoseconds, while abstract gate-level simulators ignore thermal bit flips, steric wall stiffness, friction jamming, and Landauer heat dissipation.

`steric` fills that missing middle in one native GPU workbench and EDA toolchain—bridging calibrated single-contact physics all the way up to autonomous stored-program mechanical CPUs and 3D-printable hardware:

- **Three physical scales, one solver** — Switch seamlessly between LAMMPS/`eutactic`-calibrated **Diamond (`nm`)** sliding/rotary rods (`PDK-0` / `PDK-1`), monolithic **Silicon MEMS (`µm`)** SOI compliant flexures (`PDK-2`), and **Polymer (`mm`)** 3D-printable mechanisms (with an incline-plane friction calibration pipeline)—all audited against exact First-Law energy conservation.
- **Compile Verilog, Yosys, RevLib, Pendulum ASM, or Janus directly to 3D rods** — Synthesize combinational and sequential RTL, automated Bennett reversible circuits, or structured **Janus** reversible programs (`procedure`/`call`/`uncall`, `local`/`delocal`, `if/fi`, `from/until`, SRAM) into DRC-clean 2-Tier 3D Mirror layouts.
- **Simulate up to `1,000,000` rods on GPU with live flywheel coupling** — Zero-scatter WGSL WebGPU compute drives BAOAB Langevin dynamics, cubic anharmonic steric contacts, and coupled $Q = 10^6$ resonant flywheels directly into the 3D CAD viewport (`71+ fps` live on `100k` rods, `265.8 M rod-steps/s` on `1M` rods).
- **Author, poke, verify, and reverse live in 3D** — Sketch rod logic directly on a snapped 2.5D **Blank Mechanical Grid**, grab any rod with a physics-honest **Poke** spring or manual **Hand Crank**, stamp reusable **`.steric-cell`** gates, work side-by-side in the **Split `Author` Studio** (`Verilog RTL | Pendulum / Janus | Testbench`) with bidirectional **Source ↔ 3D Cross-Probing**, exhaustive **Physics Testbench** verification, and a **Janus/Pendulum Time-Travel Debugger**—all with `⌘K` Command Palette search, `⌘N` New Circuit Wizard, `⌘Z`/`⇧⌘Z` Undo/Redo, customizable themes & accents, and a 5-step **Guided Playbook**.
- **Export desktop FDM STLs or audit real Silicon MEMS** — Sweep PLA friction margins with a live **3D Jam Margin Heatmap**, run the in-app 30-second printer calibration wizard, export PrusaSlicer-verified watertight `<= 220×220 mm` flat-bed STLs *(never physically printed or tested yet)* with **embossed 3D pin labels** and a **5-step Exploded Assembly Guide**, audit **7-layer Multi-Poly, MEMSCAP PolyMUMPs Rev 14 (`45/49/51`), and Planar SOI `PDK-2` GDSII/SVG masks** with KLayout `.lyp`/`.drc` export, real **2D overlap DRC**, and **MEMS Reliability & Tribology** analysis, compare runs side-by-side in the **A/B Experiment Bench**, and save/share **`.steric`** bundles with **WebGPU Stories** or deploy the **`3.53 MiB`** WebGPU showcase ([`web/`](web/)).

> **`steric` + [`eutactic`](https://github.com/fenwyk/eutactic):** `eutactic` is the physical atomistic layer underneath `steric`. Author, verify, and calibrate `10³–4×10⁶`-atom mechanisms in `eutactic` and drop the exported material JSON directly into `steric` (`--material-json`) for closed-loop stiffness, anharmonic PMF, mass, and phonon-drag fidelity.

## Interactive Authoring, Desktop Fab & Honest MEMS Workflows

- **Tactile 2.5D Authoring Sandbox:** Switch between **`Orbit (1) | Poke (2) | Draw Rod (3) | Lock (4)`** right on the 3D canvas. Grab any rod with a critically damped virtual-hand spring to feel steric locks physically block (`SLIDING` vs. `BLOCKED BY INTERLOCK` force pill), drag empty space to turn the camshaft as a manual **Hand Crank**, sketch rods on a snapped 2.5D grid with live ghost previews, click X/Y crossings to cycle `NOT / BUF / Symmetric` interlocks, edit rod properties & interlock polarities inline in the Right Inspector with 64-step **`⌘Z`/`⇧⌘Z`** Undo/Redo, and save/stamp **`.steric-cell`** standard cells (`NOT`, `NOR2`, `2-Phase Latch`, `Fan-Out Split`).
- **Split `Author` Studio, Cross-Probing & Time-Travel Debugging:** Full-height side-by-side **`Verilog RTL | Pendulum / Janus | Testbench`** Studio beside the live 3D viewport. Click any **Cross-Probe** chip (`L5 · cin (3)`, `L7 · ADD R0, R1`) to isolate its physical rods in 3D via zero-rebuild GPU `FLAG_ISOLATED`, or click **Source** in the Right Inspector to jump back from any rod to its originating code line. Verify circuits exhaustively in the real-physics **Truth-Table Testbench** (checked against the Verilog Boolean oracle with `kT`/force readouts and one-click **Drive 3D**), and step forward/backward through reversible programs in the docked **Time-Travel Debugger** (`Back | Step | +4 | Flip DIR | Rewind`, register/SRAM diff tiles, `EXACT RESET VERIFIED`, and clickable **Energy & Load Hotspots**).
- **Maker-First "Print & Crank" Desktop Fab Loop (`PolymerMm`):** Run Stribeck–Coulomb **Jam-Margin & Tolerance Envelope Sweeps** (`μs ∈ [0.15, 0.45]`, `−0.05 / 0.00 / +0.05 mm` clearance offsets) and inspect binding risks directly in 3D via the **`Jam Margin`** heatmap lens (`Safe Emerald → Marginal Amber → Jam Risk Coral`). Calibrate any FDM printer in-app via the **30-Second Printer Calibration Wizard** (export the `0.15 / 0.25 / 0.35 mm` gauge coupon STL, pick the tightest smooth slot, enter tilt-slip breakaway angle `θ`, and apply a calibrated `Polymer (mm)` profile live). Export watertight flat-bed STL kits with raised **embossed 3D pin & frame labels** (`A`, `B`, `OUT`, `BASE`, `CAP`) and walk through the **5-Step Exploded Assembly Guide** synced live to the 3D Explode slider (also bundled as `ASSEMBLY_GUIDE.md` in Engineering Review Packages).
- **Honest `PDK-2` MEMS Realism, MEMSCAP PolyMUMPs & KLayout Interop:** Switch `PDK-2` tapeout between **7-layer Multi-Poly Surface Micromachining** (`POLY1 1/0`, `POLY2 6/0`, `FLEXURES 2/0`, `COMBS 3/0`, `OXIDE VIAS 4/0`, `METAL BUS 7/0`, `BOND PADS 5/0`), **MEMSCAP PolyMUMPs Rev 14** (`POLY0 13/0`, `ANCHOR1 43/0`, `POLY1 45/0`, `VIA 48/0`, `POLY2 49/0`, `DIMPLE 50/0`, `METAL 51/0` at `2.0 µm` line/space), and **Planar Single-Layer SOI** (`1/0` only) with auto-generated KLayout `.lyp` / `.drc` files and real **2D inter-polygon overlap DRC**. Audit physical feasibility in the **Silicon MEMS Reliability & Tribology Analyzer** (folded-beam bending strain & fatigue margin, stiction safety factor $F_{\text{restore}}/F_{\text{adhesion}}$, and Archard wear lifetime across `Bare Si`, `FDTS SAM`, `ALD Al₂O₃`, `UNCD/DLC`, and `Non-Contact Capacitive`). Compare runs side-by-side in **`A/B & Stories`** (`Capture A / B` or one-click **`Auto A/B (1× vs 4× Adiabatic)`** with heat/cycle & Landauer deltas) and record **Shareable WebGPU Stories** (annotated camera, lens, explode, and isolation slides persisted inside `.steric` bundles).

> **3D-Printed Parts Status:** The exported Desktop Fab STL parts (`plate_frame.stl`, `plate_rods.stl`, `plate_camshaft.stl`, and `plate_clearance_coupon.stl`) have **never been physically 3D-printed or bench-tested on real hardware**. Watertight 2-manifold geometry, flat-bed packing (`<= 220×220 mm`), clearances, and Stribeck–Coulomb jam margins are verified in software and simulation only, and the bundled `data/calibration/polymer_pla_incline.csv` profile is a reference synthetic PLA dataset rather than physical bench measurements. Real FDM prints may require tolerance tuning or mechanical adjustments.

## Quick Start

```bash
# 1. Launch the interactive 3D workbench (native desktop)
cargo run --release -p steric-app

# 2. Synthesize an autonomous stored-program Janus reversible computer with DRC
cargo run --release -p steric-eda --bin steric-eda -- --builtin autonomous_computer --circuit autonomous_janus.json

# 3. Export a hand-crank Desktop Fab STL kit (<= 220x220 mm bed; mesh-verified, never physically print-tested)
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

# Target PDK-1 Merkle rotary linkages or PDK-2 MEMS flexures (+ Multi-Poly / MEMSCAP PolyMUMPs GDSII, SVG & KLayout decks)
cargo run --release -p steric-eda --bin steric-eda -- --builtin rev_risc4 --pdk pdk1 --circuit rev_risc4_pdk1.json
cargo run --release -p steric-eda --bin steric-eda -- --builtin full-adder --pdk pdk2 --pdk2-stack polymumps --export-gds full_adder_mumps.gds --export-svg full_adder_mumps.svg --export-lyp polymumps.lyp --export-drc polymumps.drc

# Run the external EDA verification gate (Yosys RTL + PrusaSlicer CLI STL + KLayout GDSII DRC)
./scripts/verify_external_eda.sh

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
- **Closed-loop atomistic & macro calibration:** Cubic anharmonic contact walls ($F = k_1 p + k_3 p^3$) fit real 320-atom LAMMPS `AIREBO` diamond(100) PMFs and 2,215-atom `eutactic` neural Δ-NN cells to `< 1%` RMSE, while multi-load incline-plane regressions let makers fit FDM PLA Coulomb friction from their own prints (the bundled PLA CSV is a synthetic reference profile, as exported STLs have never been physically printed or tested).

| Verified Gate / Benchmark | Measured Result | Conditions / Oracle |
| --- | ---: | --- |
| Autonomous Janus CPU (`19,177` rods, 41.7 MHz) | **`0.2896 kT/op`** (`42% < kT ln 2`) | **`100.00%`** flywheel elastic recycling (Metal GPU) |
| Autonomous Janus CPU forward + `DIR`-flip reverse | **Bit-exact reset** (`PC, BR, R0..R3, M0..M3`) | Live `300 K` Metal GPU (`17,865` rods, `0` DRC issues) |
| Streaming CPU + coupled `rev_sram` (`2,707` rods) | **`0.4054 kT/op`** / **`100.00%`** recycling | `2.99e-6` First-Law residual; live TMR fault healing |
| `1,000,000`-rod coupled flywheel fabric (`1M` interlocks) | **`265.8 M rod-steps/s`** | Apple M4 Metal (`98,690` live contacts, zero NaNs) |
| LAMMPS `AIREBO` H-diamond(100) anharmonic wall fit | **`0.83%` RMSE** (`R² = 0.99911`) | `3.8×` tighter than linear wall (`3.14%` RMSE) |
| Printable Desktop Fab `--split-plates` (`rev_fredkin`, `cuccaro1`) | **`0` open / non-manifold edges** | PrusaSlicer `2.9.8` CLI verified (`0` floating/bridge warnings, `>= 0.45 mm` embossed labels, `<= 220×220 mm`, `z_min = 0.00 mm` — *mesh/slicer verified only; never physically printed*) |
| `PDK-2` Multi-Poly & MEMSCAP PolyMUMPs GDSII v6.0 (`full_adder`) | **7 layers (`0` KLayout DRC errors)** | Verified in KLayout `0.30.14` (`klayout.db`) & `gdstk 1.0.3`: `0` width & `0` spacing violations across `MultiPolySurface` (`0.25/0.35 µm`) and `PolyMUMPs` (`45/49/51`, `2.0/4.0/3.0 µm`) |
| Live Yosys `0.72` RTL → `steric-eda` (`full_adder`, `counter_2bit`, `alu_cpu_4bit`, sync-reset LFSR) | **`0` DRC errors · `8/8` physics pass** | Verified via live `yosys 0.72` (`synth`, `dfflegalize`, `abc`) + exhaustive BAOAB truth-table & Bennett 2-Tier Mirror synthesis |

## Workspace

| Crate / Dir | Role | Highlights |
| --- | --- | --- |
| **`steric-sim`** | Headless Mechanical SPICE & WGSL GPU compute | SI/reduced BAOAB Langevin & Velocity-Verlet solver, compliant virtual-spring `PokeHandle` & hand-crank physics, Stribeck–Coulomb **Jam-Margin Sweep** & 30s printer calibration fitter, **Silicon MEMS Reliability & Tribology** engine (bending strain, stiction SF, Archard wear across 5 coatings), cubic anharmonic 2D steric SDF, 3 clocking topologies, coupled $Q = 10^6$ resonant flywheel, TMR/parity entropy-scrub checkpoints, `DiamondNm` / `SiliconMemsUm` / `PolymerMm` regimes, `wgpu 31` zero-scatter CSR compute (`1M+` rods), and `steric-calibrate` / `steric-bench` CLIs. |
| **`steric-eda`** | Reversible & RTL mechanical EDA compiler | Built-in Verilog RTL (with source-line maps & Boolean oracle netlist), **Janus** structured reversible compiler (1:1 instruction-to-line mapping), **Pendulum ASM** assembler, Yosys JSON + Bennett synthesis, RevLib `.real` I/O, parameterized mechanical SRAM (`rev_sram`), streaming & autonomous stored-program CPUs, 2-Tier 3D Mirror P&R (`PDK-0` / `PDK-1` / `PDK-2`), swept-AABB + MEMS + real 2D mask-overlap + uncompute DRC, 7-layer Multi-Poly & Planar SOI `PDK-2` binary GDSII v6.0 + SVG masks, watertight embossed `--split-plates` STL export + `ASSEMBLY_GUIDE.md`, and schema-v1 `.steric` project/story bundles. |
| **`steric-app`** | Interactive 3D CAD workbench | `lumina-ui` + shared-device `wgpu 31` instanced CAD viewport (`Orbit / Poke / Draw Rod / Lock`, live 3D flywheel & camshaft `G`, 5 color lenses incl. **Jam Margin Heatmap**, zero-copy GPU compute `71+ fps` at `100k` rods), **Split `Author` Studio** (`Verilog RTL | Pendulum / Janus | Testbench` + Cross-Probe Bar + Time-Travel Debugger), **Maker Fab & Calibration Studio** (Jam-Margin Sweep, 30s Printer Calibration Wizard, 5-Step Exploded Assembly Guide, `PDK-2` MEMS & Tribology tab), **A/B Experiment Bench & WebGPU Stories**, live editable Right Inspector + 64-step Undo/Redo + `.steric-cell` palette, `⌘K` Command Palette, `⌘N` New Circuit Wizard, persisted **Preferences** (`⌘,`) with custom TOML/JSON themes & configurable accent color, **Keyboard Shortcuts** (`⌘/` / `?`), and native/browser `.steric` / `.steric-cell` / `.zip` STL / `.gds` / `.svg` / Review Package I/O. |
| **`web/` & `site/`** | Docsite & WebGPU showcase | Lattice-themed landing page + multi-page documentation site (`site/build.py`) hosting the zero-install `wasm32-unknown-unknown` Trunk WebGPU workbench at `/app/` with a 6-stop **Guided Tour** (`?tour=pendulum\|janus\|streaming\|mems\|fab\|gpu100k`). |

## Documentation

- [Physics & Unit Architecture](docs/PHYSICS_AND_UNITS.md) — Reduced scaling, BAOAB Langevin integration, First-Law energy audit, and sub-Landauer scaling.
- [Mechanical PDKs & EDA Pipeline](docs/PDK_AND_EDA.md) — `PDK-0` / `PDK-1` / `PDK-2` rules, sequential synthesis, 3D P&R, DRC, and split-plate STL export.
- [Large-Scale Reversible Computing Plan](docs/REVERSIBLE_COMPUTING_PLAN.md) — 8-phase SCRL clocking, 2-Tier 3D Mirror uncompute P&R, Pendulum CPUs, and resonant flywheels.
- [Calibration Archive (`data/calibration/`)](data/calibration/README.md) — Real LAMMPS `AIREBO`, `eutactic` neural Δ-NN, and reference synthetic PLA incline-plane calibration CSVs & JSON profiles.
- [Phase 2](docs/PHASE2_ROADMAP.md), [Phase 3](docs/PHASE3_ROADMAP.md) & [Phase 4](docs/PHASE4_ROADMAP.md) Roadmaps — Completed milestones and active frontiers (GPU TMR wafer & `PDK-2` GDSII tapeout).
- [M1 Specification](docs/M1_SPEC.md), [Verilog Examples](examples/verilog/) & [Changelog](CHANGELOG.md) — Original design spec, RTL examples, and detailed release notes.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.
