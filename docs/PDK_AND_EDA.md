# Mechanical PDKs & EDA Pipeline (`steric-eda`)

`steric-eda` compiles standard Boolean netlists and **Yosys `write_json`** output (combinational or sequential `$_DFF_P_`) into DRC-clean, physically verified 3D mechanical layouts and 3D-printable STL assemblies.

## 1. Mechanical Process Design Kits

| Feature | `PDK-0` (Drexler Sliding Rods) | `PDK-1` (Merkle Rotary Linkages) |
| :--- | :--- | :--- |
| **Motion Primitive** | `MotionKind::Linear(Axis)` | `MotionKind::Rotary` (ring links) & `MotionKind::ParallelCrank` (4-bar coupler bars) |
| **Bearings / Guides** | Slotted linear guide sleeves | Zero sliding sleeves — covalent rotary joints / pivot pins |
| **2-Layer Fabric** | Even = X (`z = 0.0`), Odd = Y (`z = 0.52`) | Even = Lock bars (`z = 0.0`, cranks at `z = -0.40`), Odd = Balance bars (`z = 0.52`, cranks at `z = +0.92`) |
| **Multi-Fanout Stroke** | Uniform `1.0` stroke along rod | Uniform `1.0` stroke chord (`R = 1.55`, `37.6°` sweep, `0.083` camber) via twin 4-bar cranks |

## 2. Dual-Rail 4-Phase Sequential Synthesis

In `ClockTopology::FourPhasePipelined`, forward-order reset forbids non-inverting (`BlockOnZero`) locks because downstream rods would collide on reset. To support arbitrary Boolean logic (including `XOR`, adders, ALUs, and CPUs) with pure `BlockOnOne` (`NOT`/`NOR2`) locks:

1. **Dual-Rail Lowering (`sequential.rs`):** Every net is lowered to a matched-level complementary pair `(pos, neg)`:
   - `NOT` is a zero-cost rail swap.
   - `BUF` (+1 phase) is two `NOT` locks `(NOT(neg), NOT(pos))`.
   - Every 2-input gate (`NOR2`, `OR2`, `AND2`, `NAND2`, `XOR2`, `XNOR2`, `ANDNOT2`) lowers to an exact uniform 2-phase `NOT`/`NOR2` subnetwork.
2. **Zero-Latency Fan-Out Legalization:** A reverse-level pass clones any node driving more than `max_fanout = 6` downstream steric locks (including paired dual-rail primary inputs) with zero added clock cycles.
3. **Zero-Overpass Feedback Closure:** Every `$_DFF_P_` register's next-state `D` pair is padded to odd level `4K - 1` (Phase 3, Y-layer `z = 0.52`) and closes straight onto Level 0 `Q` rods (Phase 0, X-layer `z = 0.0`) with zero extra routing layers.

## 3. Barycenter Ordering & Folded 2D Floorplans

`place_and_route_sequential_with_pdk` runs 4 alternating forward/backward **barycenter sweeps** to cluster connected rods, then selects a compact 2D topology:

- **`K = 1` (4 levels, e.g. `counter2`):** Tight `2 × 2` square (`10.2 × 8.5 nm`).
- **`K = 2..3` (8–12 levels, e.g. `acc4`):** 2-row U-turn racetrack (`37.0 × 36.0 nm`).
- **`K >= 4` (16+ levels, e.g. `alu4`, `risc4`):** 4-row closed **`S`-serpentine** (`8` Y-bands × `w + 1` columns), placing the Phase-3 feedback spine directly adjacent to Level 0 (`C_0 → C_1`) for a near-square die (`187.0 × 201.8 nm` for the 581-rod 4-bit ALU CPU) with **0 DRC errors and 0 warnings**.

## 4. Swept-AABB 3D Mechanical DRC (`drc.rs`)

Every synthesized layout is checked across full `[0, 1]` travel for:
- Rod-body vs. rod-body 3D clearance (including `ParallelCrank` circular camber)
- Unplanned knob-vs-knob interference between non-interlocked rods
- `PDK-1` crank-arm vs. crank-arm and crank-arm vs. bar collisions across all `37.6°` sweeps
- Fan-out force budget (`<= 6`), Euler slenderness, and pipelined reset-safety polarity rules

## 5. Reversible Synthesis, 2-Tier 3D Mirror P&R & Bijective CPUs

`steric-eda` includes two full reversible compilation frontends (`reversible_synth.rs`) feeding a shared 2-Tier 3D Mirror fabric (`mirror_pnr.rs`):

- **Frontend A — Automated Bennett Compute–Copy–Uncompute (`bennett_compile_netlist`):** Compiles any combinational Yosys JSON or `Netlist` into a zero-garbage bijective `RevNetlist` under either `PebbleSchedule::Linear` or hierarchical `PebbleSchedule::LogSpace { checkpoints }`.
- **Frontend B — Native Bijective Gate IR (`RevNetlist` + `.real` RevLib):** Explicit `RevGate { Cnot, Toffoli, Fredkin, Peres, PeresInv, Swap, Not }` IR lowering directly into uniform 2-phase dual-rail `BlockOnOne` macros (e.g., 1-ancilla Cuccaro ripple-carry adder, `rev_alu4`, and the 488-rod `PDK-1` Pendulum bijective `rev_risc4` RISC CPU supporting physical forward `DIR = +1` and reverse `DIR = -1` Fibonacci execution).
- **2-Tier 3D Mirror Stack:** Tier 0 Forward Compute `F` sits on `z = 0.0 / 0.52` (`PDK-1` cranks at `-0.38 / +0.90`), vertical Z-coupler pins engage at `z = 1.06`, and Tier 1 Mirror Uncompute `F⁻¹` folds directly above on `z = 1.60 / 2.12` (`PDK-1` cranks at `+1.22 / +2.50`), verified by `run_reversible_drc` (4-layer swept-AABB + Z-coupler clearance + static uncompute balance check + dual-rail phase load symmetry audit) with **0 errors and 0 warnings**.

## 6. Printable STL Export & Verilog Workflow

> **Hardware status (untested in physical print):** The exported `--split-plates` STL parts and clearance coupons have **never been physically 3D-printed or bench-tested on real hardware**. Watertight 2-manifold geometry, flat-bed packing (`<= 220×220 mm`), clearances, and Stribeck–Coulomb jam margins are verified in software and simulation only; physical prints may require printer-specific tolerance tuning or mechanical adjustments.

```bash
# Built-in designs: full-adder | counter2 | acc4 | alu4 | risc4 | cuccaro1 | cuccaro4 | rev_fredkin | rev_alu4 | rev_risc4
cargo run --release -p steric-eda --bin steric-eda -- \
  --builtin rev_risc4 --pdk pdk1 --circuit rev_risc4_pdk1.json
cargo run --release -p steric-eda --bin steric-eda -- \
  --builtin cuccaro1 --material polymer --split-plates ./plates_cuccaro1

# Open any synthesized circuit JSON directly in the 3D workbench:
cargo run --release -p steric-app -- --load rev_risc4_pdk1.json
```

`--split-plates DIR` outputs separate support-free build plates laid flat on `z = 0.0 mm` (`plate_frame.stl` with solid `BASE` and flat-on-bed `CAP` guide decks, `plate_rods.stl` with knobs oriented strictly `+Z` and `>= 0.45 mm` embossed I/O tabs, `plate_cranks_pins.stl`, and `plate_camshaft.stl` with flat-faceted octagonal shaft). See `examples/verilog/synth.sh` for the Yosys Verilog RTL workflow.

## 7. External Foundry (`PDK-2` / MEMSCAP PolyMUMPs), KLayout & Slicer Verification

`steric-eda` supports three `PDK-2` lithographic stacks via `--pdk2-stack multipoly|polymumps|soi`:
- **Multi-Poly Surface (`1/0`–`7/0`):** `0.25 µm` min width / `0.35 µm` min spacing, `POLY1 (1/0)` X-shuttles, `POLY2 (6/0)` Y-shuttles & upper flexures, and non-crossing nested L-routed `METAL (7/0)` clock buses.
- **MEMSCAP PolyMUMPs Rev 14 (`13/43/45/48/49/50/51`):** `2.0 µm` POLY1/POLY2 width & spacing, `4.0 µm` `ANCHOR1`/`VIA` cuts, `2.0 µm` anti-stiction `DIMPLE` etches, `POLY0` ground shield, and `3.0 µm` `METAL` buses/pads.
- **Planar Single-Layer SOI (`1/0` only):** Honestly flags perpendicular X/Y crossover welds in 2D overlap DRC.

Companion KLayout Layer Properties (`--export-lyp`) and runnable batch DRC decks (`--export-drc`) are generated directly from the active stack. Run `./scripts/verify_external_eda.sh` to execute live **Yosys**, **PrusaSlicer CLI**, and **KLayout (`klayout.db`) / `gdstk`** verification end-to-end.
