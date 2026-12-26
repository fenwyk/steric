# Third-Party Notices & Scientific Provenance

`steric` itself (all Rust source code, WGSL compute/render shaders, EDA netlists, calibration harnesses, archived calibration datasets, and the WebGPU showcase in `web/`) is dual-licensed under the **MIT License** or **Apache License, Version 2.0**, at your option.

This file documents third-party creative attributions and scientific provenance for components referenced or adapted in `steric`.

---

## 1. UI Vector Iconography (ISC License)

Several `24×24` stroked vector icon paths in `crates/steric-app/src/icons.rs` follow the visual geometry and conventions of **Lucide Icons**, which is distributed under the ISC License:

> ISC License
>
> Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.
>
> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

## 2. Calibration Data & Scientific Provenance

`steric` is a clean-room implementation and **does not include, copy, link, or redistribute** source code or parameter tables from LAMMPS, Yosys, or other GPL-licensed simulation or EDA software.

- **Atomistic MD Calibration Fixtures (`data/calibration/airebo_diamond100_*.csv`, `data/calibration/diamond_100_airebo_300k.json`):**
  Numerical quasistatic potential-of-mean-force (PMF) and bearing-sleeve velocity ringdown trajectories generated locally using an external LAMMPS installation running the published AIREBO hydrocarbon potential, then fitted by `steric-calibrate` into compact reduced-order parameters:
  - S. J. Stuart, A. B. Tutein, and J. A. Harrison, *"A reactive potential for hydrocarbons with intermolecular interactions,"* J. Chem. Phys. **112**, 6472–6486 (2000).
  - No LAMMPS source code or `CH.airebo` parameter files are distributed in this repository.
- **Closed-Loop `eutactic` Material Profile (`data/calibration/eutactic_pdk0_delta_300k.json`):**
  Exported from [`eutactic`](https://github.com/fenwyk/eutactic) (`MIT OR Apache-2.0`) using its Two-Scale Conservative Neural Δ-Solver.
- **Nanomechanical & Reversible Computing Architecture:**
  Clean-room reduced-order physics and EDA implementations following open published literature:
  - K. E. Drexler, *Nanosystems: Molecular Machinery, Manufacturing, and Computation*, Wiley (1992).
  - R. C. Merkle, R. A. Freitas Jr., T. Hogg, T. E. Moore, M. S. Moses, and J. Ryley, *"Mechanical Computing Systems Using Only Links and Rotary Joints,"* J. Mechanisms Robotics **10**(6), 061006 (2018).
  - C. H. Bennett, *"Logical Reversibility of Computation,"* IBM J. Res. Dev. **17**(6), 525–532 (1973); E. Fredkin and T. Toffoli, *"Conservative Logic,"* Int. J. Theor. Phys. **21**, 219–253 (1982).
  - S. A. Cuccaro, T. G. Draper, S. A. Kutin, and D. P. Moulton, *"A new quantum ripple-carry addition circuit,"* arXiv:quant-ph/0410184 (2004).
  - C. Vieri, *"Reversible Computer Engineering and Architecture"* (Pendulum ISA), Ph.D. Thesis, MIT (1999).
- **File Format Interoperability (`crates/steric-eda`, `crates/steric-sim/src/calibrate.rs`):**
  Clean-room parsers and exporters for open community interchange formats (Yosys `write_json`, RevLib `.real`, ASCII STL, and LAMMPS calibration input decks).

---

## 3. Rust Crate Dependencies

All direct and transitive Rust crate dependencies are verified automatically on every commit via `cargo-deny` (`deny.toml`) to ensure compatibility with `MIT OR Apache-2.0` (permissive licenses plus unmodified file-level `MPL-2.0` `option-ext` via `dirs`/`tray-icon`/`lumina-engine` under `--all-features`; zero GPL/AGPL/LGPL-only crates).
