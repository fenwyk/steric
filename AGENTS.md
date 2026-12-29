# `steric` — Repository & Engineering Conventions

## Mission & Boundary

`steric` is the **reduced-order nanomechanical & macro rod-logic physics, EDA, and CAD workbench** companion to `../eutactic`:
- Own circuit-scale BAOAB Langevin & Velocity-Verlet rod-logic physics (`steric-sim`), Verilog/Pendulum/Janus compilers, 2-tier 3D Place & Route, Mechanical DRC, STL/GDSII/SVG tapeout (`steric-eda`), and the interactive `lumina-ui` + `wgpu 31` CAD workbench (`steric-app`).
- Ingest atomistic material calibrations (`C(100)` AIREBO, polymer incline, SOI MEMS) via `CalibratedMaterial` / `eutactic` JSON seams rather than duplicating atomistic MD here.

## Non-Negotiable Architecture Invariants

1. **No `unsafe`, no panics in libraries, no `Any` downcasting:**
   - Workspace `Cargo.toml` enforces `unsafe_code = "forbid"`, `missing_docs = "warn"` on libs, `clippy::all = "warn"`, and `unwrap_used` / `expect_used` / `panic = "deny"` (relaxed in tests via `clippy.toml`).
   - Use explicit enums and static typing for closed sets of rod roles, drive kinds, clock topologies, color modes, and DRC findings.
2. **Thin LTO in release & fast dev physics:**
   - Keep `[profile.release] lto = "thin"` and `[profile.dev.package.steric-sim] opt-level = 3` / `steric-eda` `opt-level = 2` so cross-crate physics/PnR hot loops inline cleanly and stay interactive in debug builds.
3. **Zero-copy shared-device rendering & GPU compute parity (`lumina-ui` + `wgpu 31`):**
   - Render the 3D CAD viewport via `lumina-ui` `foreign_viewport` sharing `wgpu 31` directly—zero GPU→CPU→GPU texture readback.
   - Keep WGSL GPU compute (`crates/steric-sim/src/gpu.rs`) mathematically matched against the `f64` CPU oracle (verified on Apple Metal in CI).
   - Keep sidebar/HUD widget counts strictly bounded (`< 2,500` `ViewTree` nodes even on `100k-Rod GPU Fabric`) and distance-gate high-count 3D close-up buffers (steric knobs & compliant spring tines) so overview stays locked at 60 fps.
4. **UI design system, plain-language copy hygiene & automated E2E gates:**
   - Follow Lattice theme tokens (`Space::*`, `TextTier`, `.monospace().tabular_nums()`, `dialog_shell` for modals, vector SVGs in `src/icons.rs`). Never emit emoji or raw Unicode fallback glyphs, `{:?}` debug formatting, or literal Markdown backticks in user-facing UI strings—enforced mechanically by `crates/steric-app/tests/copy_hygiene.rs`.
   - Maintain real interactive `lumina_ui::testing::TestHarness` end-to-end coverage in `crates/steric-app/src/workflow_e2e.rs` (mode switches, preset switching + UI node-count ceiling, modal responsive bounds & backdrop occlusion, authoring/testbench/debugger/project round-trip) and verify live 3D visual changes via `lumina` MCP (`--features devtools`).
   - Every user-visible feature, flag, DRC rule, or physics behavior change updates rustdoc, `CHANGELOG.md`, `README.md`, and `docs/` in the same change.
