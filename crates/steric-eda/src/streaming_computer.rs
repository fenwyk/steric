//! Phase 3 P3-B: Unified 8-Phase Streaming Programmable Reversible Computer & Live Steric-Coupled
//! `rev_sram` Memory Bus (`steric-eda`).
//!
//! Combines a programmable 2-Tier 3D Mirror 8-phase streaming reversible CPU (`R0..R3`, `cin`,
//! supporting the full Pendulum ISA: `ADD`, `SUB`, `XOR`, `ROTL`, `ROTR`, `SWAP`, `EXCH`, `XORL`,
//! `BNEZ`, `COMEFROM`, `NOP`) with a physically steric-coupled rotary shift-loop mechanical SRAM
//! bank (`rev_sram(words, bits)`) inside **one unified [`CircuitSpec`]** running on a single
//! [`ClockTopology::ReversiblePipelined`] (`φ0..φ7`) clock and a single shared `Q = 1e6`
//! [`ClockDriveMode::ResonantFlywheel`].

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveMode, ClockDriveSpec,
    ClockSchedule, ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset,
    RodRole, RodSpec, ScrubGroup, SimWorld,
};

use crate::mirror_pnr::{RevCircuitAudit, TIER1_Z_OFFSET};
use crate::pdk::Pdk0Rules;
use crate::pendulum_asm::PendulumProgram;
use crate::reversible_cpu::{PendulumInstr, PendulumState};

/// Evaluates a 3-bit bijective macro-gate truth table `(in0, in1, in2) -> (out0, out1, out2)`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Bijective3 {
    /// Conservative Fredkin swap controlled by `in0`: `(c, a, b) -> (c, c?b:a, c?a:b)`.
    Fredkin,
    /// Reversible Toffoli XOR: `(c, a, b) -> (c, a, b ^ (c & a))`.
    Toffoli,
    /// Cuccaro forward `MAJ(c, b, a) -> (a^c, a^b, maj(a,b,c))`.
    Maj,
    /// Top-bit modular `SUM(c, b, a) -> (c, a^b^c, a)`.
    Sum,
    /// Cuccaro mirror `UMA(c', b', cout) -> (c, s, a)`.
    Uma,
    /// Equality-XOR into ancilla: `(a, b, anc) -> (a, b, anc ^ (a == b))`.
    XnorAnc,
}

impl Bijective3 {
    pub(crate) const fn eval(self, bits: [bool; 3]) -> [bool; 3] {
        let [w0, w1, w2] = bits;
        match self {
            Self::Fredkin => [w0, if w0 { w2 } else { w1 }, if w0 { w1 } else { w2 }],
            Self::Toffoli => [w0, w1, w2 ^ (w0 && w1)],
            Self::Maj => {
                let (c, b, a) = (w0, w1, w2);
                [a ^ c, a ^ b, (a && b) || (a && c) || (b && c)]
            }
            Self::Sum => [w0, w0 ^ w1 ^ w2, w2],
            Self::Uma => {
                let (cp, bp, cout) = (w0, w1, w2);
                let a = cout ^ (cp && bp);
                let c = cp ^ a;
                let s = c ^ bp;
                [c, s, a]
            }
            Self::XnorAnc => [w0, w1, w2 ^ (w0 == w1)],
        }
    }
}

/// Reusable 2-Tier 3D Mirror 8-phase planar crossing grid builder shared by
/// `synthesize_rev_sram_with_port` (`memory.rs`), `synthesize_streaming_computer`, and
/// `synthesize_autonomous_computer`.
///
/// Records logical rods and orthogonal `(rod_a, rod_b)` interlocks during construction, then runs
/// a compact 2-tier folded 2D interval-packing Place & Route pass in [`Self::finish`]:
/// - Computes per-tier topological pipeline stages from the 8-phase interlock graph,
/// - Folds Tier 1 Right → Left directly over Tier 0 so wrap-around loops close via short vertical
///   Z-couplers instead of chip-spanning horizontal rods,
/// - Packs X-rods onto compact Y-tracks (with lane continuation) and Y-rods onto compact per-stage
///   X-columns using left-edge interval packing with full pitch clearance,
/// - Auto-segments long rods and emits knobs & guides so the resulting [`CircuitSpec`] passes
///   `run_reversible_drc` with 0 errors and 0 warnings.
pub(crate) struct MirrorGridBuilder {
    pub(crate) rules: Pdk0Rules,
    pub(crate) detent_j: f64,
    pub(crate) use_modulated_detents: bool,
    pub(crate) rods: Vec<RodSpec>,
    pub(crate) drives: Vec<ClockDriveSpec>,
    pub(crate) raw_edges: Vec<(usize, usize)>,
    pub(crate) dual_rail_pairs: Vec<(usize, usize)>,
    pub(crate) ancilla_rails: Vec<(String, usize, usize)>,
    pub(crate) tier0_rod_count: usize,
    pub(crate) z_coupler_count: usize,
    pub(crate) tier1_rod_count: usize,
}

impl MirrorGridBuilder {
    pub(crate) fn new(material: MaterialPreset, use_modulated_detents: bool) -> Self {
        let rules = Pdk0Rules::for_material(material);
        let scale = rules.scale();
        let detent_j = if use_modulated_detents {
            match material {
                MaterialPreset::DiamondNm => 30.0 * BOLTZMANN_J_PER_K * 300.0,
                MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => {
                    0.12 * scale.energy_j()
                }
            }
        } else {
            0.0
        };
        Self {
            rules,
            detent_j,
            use_modulated_detents,
            rods: Vec::new(),
            drives: Vec::new(),
            raw_edges: Vec::new(),
            dual_rail_pairs: Vec::new(),
            ancilla_rails: Vec::new(),
            tier0_rod_count: 0,
            z_coupler_count: 0,
            tier1_rod_count: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_rod(
        &mut self,
        name: String,
        role: RodRole,
        axis: Axis,
        phase: usize,
        tier1: bool,
        init_q: f64,
        const_target: Option<f64>,
    ) -> usize {
        let scale = self.rules.scale();
        let k0 = scale.stiffness_npm();
        let id = self.rods.len();
        let z = match (axis, tier1) {
            (Axis::X, false) => 0.0_f32,
            (Axis::Y, false) => self.rules.layer_z,
            (Axis::X, true) => TIER1_Z_OFFSET,
            (Axis::Y, true) => TIER1_Z_OFFSET + self.rules.layer_z,
            (Axis::Z, _) => 0.0_f32,
        };
        let mut r = RodSpec::default_for_scale(name, role, axis, phase, [0.0, 0.0, z], 2.4, scale);
        r.cross_section = self.rules.rod_cross_section;
        r.initial_q = init_q;
        r.segments = 1;
        r.detent_barrier_j = if const_target.is_some() {
            0.0
        } else {
            self.detent_j
        };
        r.detent_gate_phase = if const_target.is_none() && self.use_modulated_detents {
            Some(phase)
        } else {
            None
        };
        self.rods.push(r);
        if tier1 {
            self.tier1_rod_count += 1;
        } else {
            self.tier0_rod_count += 1;
        }
        if let Some(goal) = const_target {
            self.drives.push(ClockDriveSpec {
                rod: id,
                segment: 0,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: goal,
                stiffness_npm: 4.0 * k0,
            });
        } else {
            self.drives.push(ClockDriveSpec {
                rod: id,
                segment: 0,
                phase,
                channel: ClockChannel::Main,
                kind: DriveKind::Bidirectional,
                constant_target: 0.0,
                stiffness_npm: 0.35 * k0,
            });
        }
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_pair(
        &mut self,
        name: &str,
        role: RodRole,
        axis: Axis,
        phase: usize,
        tier1: bool,
        init_val: Option<bool>,
        const_val: Option<bool>,
    ) -> (usize, usize) {
        let (qp, qn) = if let Some(cv) = const_val {
            if cv { (1.0, 0.0) } else { (0.0, 1.0) }
        } else if let Some(iv) = init_val {
            if iv { (1.0, 0.0) } else { (0.0, 1.0) }
        } else {
            (0.0, 0.0)
        };
        let p = self.spawn_rod(
            format!("{name}_p"),
            role,
            axis,
            phase,
            tier1,
            qp,
            const_val.map(|v| if v { 1.0 } else { 0.0 }),
        );
        let n = self.spawn_rod(
            format!("{name}_n"),
            role,
            axis,
            phase,
            tier1,
            qn,
            const_val.map(|v| if v { 0.0 } else { 1.0 }),
        );
        self.dual_rail_pairs.push((p, n));
        (p, n)
    }

    pub(crate) fn connect(&mut self, rod_a: usize, rod_b: usize) {
        self.raw_edges.push((rod_a, rod_b));
    }

    pub(crate) fn pair_init_bit(&self, pair: (usize, usize)) -> bool {
        self.rods[pair.0].initial_q > 0.5
    }

    pub(crate) fn pair_is_active_init(&self, pair: (usize, usize)) -> bool {
        self.rods[pair.0].initial_q > 0.5 || self.rods[pair.1].initial_q > 0.5
    }

    /// Emits a 3-bit bijective 8-minterm Y-stage cell on odd phase `phase` with exact collision-free
    /// `t = 0` initialization for `phase >= 5`.
    pub(crate) fn emit_cell3(
        &mut self,
        tag: &str,
        phase: usize,
        tier1: bool,
        kind: Bijective3,
        in3: [(usize, usize); 3],
        out3: [Option<(usize, usize)>; 3],
    ) {
        let mut active_m: Option<usize> = None;
        if phase == 7 {
            let b_in = [
                self.pair_init_bit(in3[0]),
                self.pair_init_bit(in3[1]),
                self.pair_init_bit(in3[2]),
            ];
            active_m = Some(
                usize::from(b_in[0]) | (usize::from(b_in[1]) << 1) | (usize::from(b_in[2]) << 2),
            );
        } else if phase == 5 {
            for m in 0..8usize {
                let bits_in = [(m & 1) == 1, ((m >> 1) & 1) == 1, ((m >> 2) & 1) == 1];
                let bits_out = kind.eval(bits_in);
                let mut ok = true;
                for k in 0..3 {
                    if self.pair_is_active_init(in3[k]) && bits_in[k] != self.pair_init_bit(in3[k])
                    {
                        ok = false;
                        break;
                    }
                    if let Some(op) = out3[k]
                        && self.pair_is_active_init(op)
                        && bits_out[k] != self.pair_init_bit(op)
                    {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    active_m = Some(m);
                    break;
                }
            }
        }

        for m in 0..8usize {
            let bits_in = [(m & 1) == 1, ((m >> 1) & 1) == 1, ((m >> 2) & 1) == 1];
            let bits_out = kind.eval(bits_in);
            let q0 = if active_m == Some(m) { 1.0 } else { 0.0 };
            let mid = self.spawn_rod(
                format!("{tag}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                phase,
                tier1,
                q0,
                None,
            );
            for k in 0..3 {
                let (ip, in_r) = in3[k];
                self.connect(if bits_in[k] { in_r } else { ip }, mid);
            }
            for k in 0..3 {
                if let Some((op, on_r)) = out3[k] {
                    self.connect(mid, if bits_out[k] { on_r } else { op });
                }
            }
        }
    }

    /// Emits a 2-input 4-minterm Y-stage cell (`mode`: `0 = AND`, `1 = XNOR`, `2 = XOR`) with exact
    /// collision-free `t = 0` initialization for `phase >= 5`.
    pub(crate) fn emit_cell2(
        &mut self,
        tag: &str,
        phase: usize,
        tier1: bool,
        mode: u8,
        in2: [(usize, usize); 2],
        out: (usize, usize),
    ) {
        let mut active_m: Option<usize> = None;
        if phase == 7 {
            let b0 = self.pair_init_bit(in2[0]);
            let b1 = self.pair_init_bit(in2[1]);
            active_m = Some(usize::from(b0) | (usize::from(b1) << 1));
        } else if phase == 5 {
            for m in 0..4usize {
                let b0 = (m & 1) == 1;
                let b1 = ((m >> 1) & 1) == 1;
                let res = match mode {
                    0 => b0 && b1,
                    1 => b0 == b1,
                    _ => b0 ^ b1,
                };
                let ok0 = !self.pair_is_active_init(in2[0]) || b0 == self.pair_init_bit(in2[0]);
                let ok1 = !self.pair_is_active_init(in2[1]) || b1 == self.pair_init_bit(in2[1]);
                let oko = !self.pair_is_active_init(out) || res == self.pair_init_bit(out);
                if ok0 && ok1 && oko {
                    active_m = Some(m);
                    break;
                }
            }
        }

        for m in 0..4usize {
            let b0 = (m & 1) == 1;
            let b1 = ((m >> 1) & 1) == 1;
            let res = match mode {
                0 => b0 && b1,
                1 => b0 == b1,
                _ => b0 ^ b1,
            };
            let q0 = if active_m == Some(m) { 1.0 } else { 0.0 };
            let mid = self.spawn_rod(
                format!("{tag}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                phase,
                tier1,
                q0,
                None,
            );
            self.connect(if b0 { in2[0].1 } else { in2[0].0 }, mid);
            self.connect(if b1 { in2[1].1 } else { in2[1].0 }, mid);
            self.connect(mid, if res { out.1 } else { out.0 });
        }
    }

    /// Locks a guaranteed-zero (`false`: `p = 0, n = 1`) dual-rail X-rod ancilla's `p` rail at
    /// `0.0` with a stationary orthogonal Y-rod clamp (`ConstantTarget = 1.0`) so `p` never snaps
    /// from `0 -> 1` when its predecessor `φ_{p-1}` retracts (eliminating snap-through heat!).
    pub(crate) fn emit_zero_clamp(&mut self, tag: &str, tier1: bool, anc_pair: (usize, usize)) {
        let clamp = self.spawn_rod(
            format!("{tag}_zclamp"),
            RodRole::Input,
            Axis::Y,
            0,
            tier1,
            1.0,
            Some(1.0),
        );
        self.connect(anc_pair.0, clamp);
    }

    /// Emits a strictly 2-to-2 bijective `CNOT` merge `(a, b) -> (a_out, a ^ b)` on odd `phase`,
    /// where `b == a` so `a ^ b == 0` is zero-clamped with zero snap-through dissipation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_cnot_merge(
        &mut self,
        tag: &str,
        phase: usize,
        tier1: bool,
        a_in: (usize, usize),
        b_in: (usize, usize),
        a_out: (usize, usize),
        zero_out: (usize, usize),
    ) {
        let active_m = if phase == 7 {
            let ba = self.pair_init_bit(a_in);
            let bb = self.pair_init_bit(b_in);
            Some(usize::from(ba) | (usize::from(bb) << 1))
        } else if phase == 5 {
            let ba = self.pair_init_bit(a_out);
            let bz = self.pair_init_bit(zero_out);
            let bb = ba ^ bz;
            Some(usize::from(ba) | (usize::from(bb) << 1))
        } else {
            None
        };
        for m in 0..4usize {
            let ba = (m & 1) == 1;
            let bb = ((m >> 1) & 1) == 1;
            let bx = ba ^ bb;
            let mid = self.spawn_rod(
                format!("{tag}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                phase,
                tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.connect(if ba { a_in.1 } else { a_in.0 }, mid);
            self.connect(if bb { b_in.1 } else { b_in.0 }, mid);
            self.connect(mid, if ba { a_out.1 } else { a_out.0 });
            self.connect(mid, if bx { zero_out.1 } else { zero_out.0 });
        }
    }

    /// Emits a 2-phase dual-rail Y-rod pass-through `src -> y -> dst` with exact collision-free
    /// `t = 0` initialization.
    pub(crate) fn emit_pass(
        &mut self,
        tag: &str,
        phase: usize,
        tier1: bool,
        src: (usize, usize),
        dst: (usize, usize),
    ) {
        let init_bit = if phase == 7 {
            Some(self.pair_init_bit(src))
        } else if phase == 5 {
            Some(self.pair_init_bit(dst))
        } else {
            None
        };
        let y = self.spawn_pair(tag, RodRole::Logic, Axis::Y, phase, tier1, init_bit, None);
        self.connect(src.0, y.1);
        self.connect(src.1, y.0);
        self.connect(y.0, dst.1);
        self.connect(y.1, dst.0);
    }

    /// Runs compact 2-tier folded 2D interval-packing Place & Route, auto-segments long rods for
    /// 0 slenderness warnings, emits knobs, interlocks, and guides, and builds the complete
    /// [`CircuitSpec`] and [`RevCircuitAudit`].
    #[allow(clippy::too_many_lines)]
    pub(crate) fn finish(
        mut self,
        name: String,
        description: String,
        period_reduced: f64,
        use_resonant_flywheel: bool,
    ) -> (CircuitSpec, RevCircuitAudit) {
        let n = self.rods.len();
        let scale = self.rules.scale();
        let k0 = scale.stiffness_npm();
        let pitch = self.rules.track_pitch;
        let pack_gap = pitch;
        let min_rod_len = 2.4_f32;
        let knob_z = 0.5 * self.rules.layer_z;
        let min_w = self.rules.rod_cross_section[0]
            .min(self.rules.rod_cross_section[1])
            .max(1.0e-4);
        let max_single_len = (self.rules.max_slenderness_single_seg * min_w - 0.5).max(3.5);

        let is_x: Vec<bool> = self.rods.iter().map(|r| r.axis == Axis::X).collect();
        let is_tier1: Vec<bool> = self
            .rods
            .iter()
            .map(|r| r.origin[2] >= 0.5 * TIER1_Z_OFFSET)
            .collect();
        let mut is_const = vec![false; n];
        for d in &self.drives {
            if d.kind == DriveKind::ConstantTarget && d.rod < n {
                is_const[d.rod] = true;
            }
        }

        // Build orthogonal adjacency and same-tier directed phase graph (`phase -> (phase + 1) % 8`).
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut dir_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_deg = vec![0usize; n];
        for &(a, b) in &self.raw_edges {
            if a >= n || b >= n {
                continue;
            }
            neighbors[a].push(b);
            neighbors[b].push(a);
            if !is_const[a] && !is_const[b] && is_tier1[a] == is_tier1[b] {
                let pa = self.rods[a].phase % 8;
                let pb = self.rods[b].phase % 8;
                if pb == (pa + 1) % 8 {
                    dir_adj[a].push(b);
                    in_deg[b] += 1;
                } else if pa == (pb + 1) % 8 {
                    dir_adj[b].push(a);
                    in_deg[a] += 1;
                }
            }
        }
        for nb in &mut neighbors {
            nb.sort_unstable();
            nb.dedup();
        }

        // 1. Per-tier topological pipeline stage assignment via Kahn's longest-path BFS.
        let mut tier_stage = vec![0usize; n];
        let mut visited = vec![false; n];
        for tier_flag in [false, true] {
            let mut rem_in = in_deg.clone();
            let mut q = VecDeque::new();
            for i in 0..n {
                if !is_const[i] && is_tier1[i] == tier_flag && rem_in[i] == 0 {
                    q.push_back(i);
                    visited[i] = true;
                }
            }
            while let Some(u) = q.pop_front() {
                let next_s = tier_stage[u] + 1;
                for &v in &dir_adj[u] {
                    if next_s > tier_stage[v] {
                        tier_stage[v] = next_s;
                    }
                    rem_in[v] = rem_in[v].saturating_sub(1);
                    if rem_in[v] == 0 && !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            // Fallback for any pure single-tier cycle not reached from an in-degree-0 root.
            loop {
                let seed = (0..n)
                    .filter(|&i| !is_const[i] && is_tier1[i] == tier_flag && !visited[i])
                    .min_by_key(|&i| (usize::from(!self.rods[i].phase.is_multiple_of(8)), i));
                let Some(root) = seed else {
                    break;
                };
                visited[root] = true;
                let mut cq = VecDeque::new();
                cq.push_back(root);
                while let Some(u) = cq.pop_front() {
                    let next_s = tier_stage[u] + 1;
                    for &v in &dir_adj[u] {
                        if !visited[v] {
                            visited[v] = true;
                            tier_stage[v] = next_s;
                            cq.push_back(v);
                        }
                    }
                }
            }
        }

        // Place `ConstantTarget` rods (`zclamp`, `DIR` taps, port controls) at their incident stage.
        for i in 0..n {
            if !is_const[i] {
                continue;
            }
            let same_tier_s = neighbors[i]
                .iter()
                .copied()
                .filter(|&nb| !is_const[nb] && is_tier1[nb] == is_tier1[i])
                .map(|nb| tier_stage[nb])
                .min();
            let any_s = neighbors[i]
                .iter()
                .copied()
                .filter(|&nb| !is_const[nb])
                .map(|nb| tier_stage[nb])
                .min();
            tier_stage[i] = same_tier_s.or(any_s).unwrap_or(0);
        }

        // 2. Fold Tier 1 Right -> Left directly over Tier 0 so wrap-around stages align at X ~ 0.
        let max_s0 = (0..n)
            .filter(|&i| !is_tier1[i])
            .map(|i| tier_stage[i])
            .max()
            .unwrap_or(0);
        let max_s1 = (0..n)
            .filter(|&i| is_tier1[i])
            .map(|i| tier_stage[i])
            .max()
            .unwrap_or(0);
        let fold_stage: Vec<usize> = (0..n)
            .map(|i| {
                if !is_tier1[i] {
                    tier_stage[i]
                } else {
                    (tier_stage[i] * max_s0)
                        .checked_div(max_s1)
                        .map_or(0, |q| max_s0.saturating_sub(q))
                }
            })
            .collect();

        // 3. Initial coarse Y-track assignment for X-rods with phase-parity track interleaving:
        //    8-phase X-rods alternate `phase in {0, 4}` (parity 0 -> even Y-tracks `0, 2, 4, ...`)
        //    and `phase in {2, 6}` (parity 1 -> odd Y-tracks `1, 3, 5, ...`). Adjacent stages
        //    ping-pong between track `2k` and `2k+1`, shrinking pass-through Y-rods to 1 pitch
        //    so dozens of parallel pass-throughs pack into just 2 X-columns per stage!
        let mut x_track = vec![usize::MAX; n];
        let mut rod_y = vec![0.0_f32; n];
        for tier_flag in [false, true] {
            let mut x_ids: Vec<(usize, usize, usize)> = Vec::new();
            for i in 0..n {
                if !is_x[i] || is_tier1[i] != tier_flag {
                    continue;
                }
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                for &nb in &neighbors[i] {
                    lo = lo.min(fold_stage[nb]);
                    hi = hi.max(fold_stage[nb]);
                }
                if lo == usize::MAX {
                    lo = fold_stage[i];
                    hi = fold_stage[i];
                }
                x_ids.push((lo, hi, i));
            }
            x_ids.sort_by_key(|&(lo, _, id)| (lo, id));

            // Track holds `(end_stage, occupied)` at physical index `t_idx` (`even` for parity 0,
            // `odd` for parity 1).
            let mut track_ends: Vec<Option<usize>> = Vec::new();
            for (lo, hi, id) in x_ids {
                let parity = if is_const[id] {
                    // Place constant taps on whichever parity matches their nearest clocked neighbor.
                    0usize
                } else {
                    (self.rods[id].phase / 2) % 2
                };

                // Compute preferred Y-track from already-placed 2-hop X-rod neighbors (including
                // cross-tier Z-coupler neighbors so Tier 1 aligns vertically above Tier 0).
                let mut sum_t = 0usize;
                let mut cnt_t = 0usize;
                for &y_nb in &neighbors[id] {
                    for &x_nb in &neighbors[y_nb] {
                        if x_nb != id && is_x[x_nb] && x_track[x_nb] != usize::MAX {
                            sum_t += x_track[x_nb];
                            cnt_t += 1;
                        }
                    }
                }
                let pref = sum_t.checked_div(cnt_t);

                let mut chosen: Option<usize> = None;
                let mut best_dist = usize::MAX;
                for (t_idx, &slot) in track_ends.iter().enumerate() {
                    if !is_const[id] && (t_idx % 2) != parity {
                        continue;
                    }
                    let free = match slot {
                        None => true,
                        Some(end_s) => end_s + 2 <= lo,
                    };
                    if free {
                        let d = pref.map_or(t_idx, |p| t_idx.abs_diff(p));
                        if d < best_dist {
                            best_dist = d;
                            chosen = Some(t_idx);
                        }
                    }
                }
                let t_idx = if let Some(c) = chosen {
                    track_ends[c] = Some(hi);
                    c
                } else {
                    while track_ends.len() % 2 != parity {
                        track_ends.push(None);
                    }
                    track_ends.push(Some(hi));
                    track_ends.len() - 1
                };
                x_track[id] = t_idx;
                rod_y[id] = (t_idx as f32) * pitch;
            }
        }

        // Helper: computes exact centered physical `[body_min, body_max]` along a rod's axis
        // given the coordinates of its incident orthogonal rods.
        let compute_body_span = |rod_idx: usize, coord_of_neighbor: &[f32]| -> (f32, f32) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &nb in &neighbors[rod_idx] {
                let c = coord_of_neighbor[nb];
                lo = lo.min(c);
                hi = hi.max(c);
            }
            if !lo.is_finite() {
                lo = 0.0;
                hi = 0.0;
            }
            let mut bmin = lo - 0.55;
            let mut bmax = hi + 0.55;
            if bmax - bmin < min_rod_len {
                let mid = 0.5 * (bmin + bmax);
                bmin = mid - 0.5 * min_rod_len;
                bmax = mid + 0.5 * min_rod_len;
            }
            (bmin, bmax)
        };

        // 4. Alternating exact-geometry 2D interval packing & legalization loop.
        //    Pack Y-rods per stage into compact X-columns (Tier 0 L->R, Tier 1 R->L), then
        //    verify/legalize X-rod Y-tracks against exact physical `pack_gap` clearance.
        let mut rod_x = vec![0.0_f32; n];
        let mut total_x_cols = 1usize;

        for _iter in 0..12 {
            // 4a. Compute exact physical Y-spans of all Y-rods and pack per stage into X-columns.
            let mut y_spans = vec![(0.0_f32, min_rod_len); n];
            for i in 0..n {
                if !is_x[i] {
                    y_spans[i] = compute_body_span(i, &rod_y);
                }
            }

            let pack_tier_y_cols = |tier_flag: bool| -> (Vec<(usize, usize)>, usize) {
                let mut by_stage: HashMap<usize, Vec<usize>> = HashMap::new();
                for i in 0..n {
                    if !is_x[i] && is_tier1[i] == tier_flag {
                        by_stage.entry(tier_stage[i]).or_default().push(i);
                    }
                }
                let mut stages: Vec<usize> = by_stage.keys().copied().collect();
                stages.sort_unstable();

                let mut assigned: Vec<(usize, usize)> = Vec::new();
                let mut col_cursor = 0usize;
                for s in stages {
                    let Some(mut y_ids) = by_stage.remove(&s) else {
                        continue;
                    };
                    y_ids.sort_by(|&a, &b| {
                        y_spans[a]
                            .0
                            .total_cmp(&y_spans[b].0)
                            .then_with(|| y_spans[a].1.total_cmp(&y_spans[b].1))
                            .then_with(|| a.cmp(&b))
                    });
                    // Left-edge interval packing in Y for this stage's Y-rods.
                    let mut col_ends: Vec<f32> = Vec::new();
                    for y_id in y_ids {
                        let (ymin, ymax) = y_spans[y_id];
                        let mut placed = None;
                        for (c_idx, end_y) in col_ends.iter_mut().enumerate() {
                            if *end_y + pack_gap <= ymin {
                                *end_y = ymax;
                                placed = Some(c_idx);
                                break;
                            }
                        }
                        let local_c = if let Some(c) = placed {
                            c
                        } else {
                            col_ends.push(ymax);
                            col_ends.len() - 1
                        };
                        assigned.push((y_id, col_cursor + local_c));
                    }
                    // Keep at least 2 column slots per stage so adjacent even stages have >= 4.8
                    // stroke units separation and ping-pong cleanly onto shared Y-tracks.
                    col_cursor += col_ends.len().max(2);
                }
                (assigned, col_cursor.max(1))
            };

            let (t0_cols, t0_width) = pack_tier_y_cols(false);
            let (t1_cols, t1_width) = pack_tier_y_cols(true);
            total_x_cols = t0_width.max(t1_width).max(1);
            let max_col = total_x_cols - 1;

            // Stretch the narrower tier proportionally in integer column steps so Tier 0 (L->R)
            // and Tier 1 (R->L) align cleanly at both `col = 0` and `col = max_col`.
            let map_col = |c: usize, width: usize, reverse: bool| -> usize {
                let scaled = if width <= 1 || max_col == 0 {
                    0
                } else {
                    (c * max_col) / (width - 1)
                };
                if reverse {
                    max_col.saturating_sub(scaled)
                } else {
                    scaled
                }
            };
            for (y_id, c) in t0_cols {
                rod_x[y_id] = (map_col(c, t0_width, false) as f32) * pitch;
            }
            for (y_id, c) in t1_cols {
                rod_x[y_id] = (map_col(c, t1_width, true) as f32) * pitch;
            }

            // 4b. Verify exact physical X-interval clearance on every Y-track and legalize any
            //     overlaps (e.g., multi-stage `ConstantTarget` control buses or turnaround rods).
            let mut x_spans = vec![(0.0_f32, min_rod_len); n];
            for i in 0..n {
                if is_x[i] {
                    x_spans[i] = compute_body_span(i, &rod_x);
                }
            }

            let mut moved = 0usize;
            for tier_flag in [false, true] {
                let mut max_t = 0usize;
                for i in 0..n {
                    if is_x[i] && is_tier1[i] == tier_flag && x_track[i] != usize::MAX {
                        max_t = max_t.max(x_track[i] + 1);
                    }
                }
                let mut tracks: Vec<Vec<(f32, f32, usize)>> = vec![Vec::new(); max_t];
                for i in 0..n {
                    if is_x[i] && is_tier1[i] == tier_flag {
                        let t = x_track[i];
                        tracks[t].push((x_spans[i].0, x_spans[i].1, i));
                    }
                }
                let mut evicted: Vec<(f32, f32, usize)> = Vec::new();
                for members in &mut tracks {
                    members.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
                    let mut kept: Vec<(f32, f32, usize)> = Vec::with_capacity(members.len());
                    for item in members.drain(..) {
                        if let Some(&(_, prev_max, _)) = kept.last() {
                            if prev_max + pack_gap <= item.0 {
                                kept.push(item);
                            } else {
                                evicted.push(item);
                            }
                        } else {
                            kept.push(item);
                        }
                    }
                    *members = kept;
                }
                // Re-insert any evicted X-rods into the nearest conflict-free track (preferring
                // matching phase parity to preserve compact 1-pitch pass-through Y-rods).
                evicted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
                for (xmin, xmax, id) in evicted {
                    let old_t = x_track[id];
                    let parity = (self.rods[id].phase / 2) % 2;
                    let mut placed: Option<usize> = None;
                    let mut best_score = usize::MAX;
                    for (t_idx, members) in tracks.iter().enumerate() {
                        let fits = members
                            .iter()
                            .all(|&(a, b, _)| b + pack_gap <= xmin || xmax + pack_gap <= a);
                        if fits {
                            let parity_pen = if !is_const[id] && (t_idx % 2) != parity {
                                10_000
                            } else {
                                0
                            };
                            let score = parity_pen + t_idx.abs_diff(old_t);
                            if score < best_score {
                                best_score = score;
                                placed = Some(t_idx);
                            }
                        }
                    }
                    let new_t = if let Some(c) = placed {
                        tracks[c].push((xmin, xmax, id));
                        c
                    } else {
                        tracks.push(vec![(xmin, xmax, id)]);
                        tracks.len() - 1
                    };
                    if new_t != old_t {
                        x_track[id] = new_t;
                        rod_y[id] = (new_t as f32) * pitch;
                        moved += 1;
                    }
                }
            }

            if moved == 0 {
                break;
            }
        }

        // 4c. Monotone fixed-point safety net: guarantees 0 same-column Y-overlaps AND 0
        //     same-track X-overlaps before emitting final geometry. Each eviction moves a
        //     colliding rod onto a brand-new singleton column/track, so termination is exact.
        {
            let mut overflow_col = total_x_cols + 2;
            let mut overflow_y = [
                (0..n)
                    .filter(|&i| is_x[i] && !is_tier1[i] && x_track[i] != usize::MAX)
                    .map(|i| x_track[i] + 1)
                    .max()
                    .unwrap_or(0)
                    + 1,
                (0..n)
                    .filter(|&i| is_x[i] && is_tier1[i] && x_track[i] != usize::MAX)
                    .map(|i| x_track[i] + 1)
                    .max()
                    .unwrap_or(0)
                    + 1,
            ];
            loop {
                let mut any_moved = false;

                // Resolve any residual Y-column overlaps.
                let mut y_spans = vec![(0.0_f32, min_rod_len); n];
                for i in 0..n {
                    if !is_x[i] {
                        y_spans[i] = compute_body_span(i, &rod_y);
                    }
                }
                for tier_flag in [false, true] {
                    let mut by_col: HashMap<i64, Vec<usize>> = HashMap::new();
                    for i in 0..n {
                        if !is_x[i] && is_tier1[i] == tier_flag {
                            let key = (rod_x[i] / pitch).round() as i64;
                            by_col.entry(key).or_default().push(i);
                        }
                    }
                    let mut keys: Vec<i64> = by_col.keys().copied().collect();
                    keys.sort_unstable();
                    for key in keys {
                        let Some(mut members) = by_col.remove(&key) else {
                            continue;
                        };
                        members.sort_by(|&a, &b| {
                            y_spans[a]
                                .0
                                .total_cmp(&y_spans[b].0)
                                .then_with(|| a.cmp(&b))
                        });
                        let mut prev_end = f32::NEG_INFINITY;
                        for y_id in members {
                            let (ymin, ymax) = y_spans[y_id];
                            if prev_end + pack_gap <= ymin {
                                prev_end = ymax;
                            } else {
                                rod_x[y_id] = (overflow_col as f32) * pitch;
                                overflow_col += 1;
                                any_moved = true;
                            }
                        }
                    }
                }

                // Resolve any residual X-track overlaps (including any created by `overflow_col`).
                let mut x_spans = vec![(0.0_f32, min_rod_len); n];
                for i in 0..n {
                    if is_x[i] {
                        x_spans[i] = compute_body_span(i, &rod_x);
                    }
                }
                for (ti, tier_flag) in [false, true].into_iter().enumerate() {
                    let mut by_track: HashMap<usize, Vec<usize>> = HashMap::new();
                    for i in 0..n {
                        if is_x[i] && is_tier1[i] == tier_flag {
                            by_track.entry(x_track[i]).or_default().push(i);
                        }
                    }
                    let mut keys: Vec<usize> = by_track.keys().copied().collect();
                    keys.sort_unstable();
                    for key in keys {
                        let Some(mut members) = by_track.remove(&key) else {
                            continue;
                        };
                        members.sort_by(|&a, &b| {
                            x_spans[a]
                                .0
                                .total_cmp(&x_spans[b].0)
                                .then_with(|| a.cmp(&b))
                        });
                        let mut prev_end = f32::NEG_INFINITY;
                        for x_id in members {
                            let (xmin, xmax) = x_spans[x_id];
                            if prev_end + pack_gap <= xmin {
                                prev_end = xmax;
                            } else {
                                let new_t = overflow_y[ti];
                                overflow_y[ti] += 1;
                                x_track[x_id] = new_t;
                                rod_y[x_id] = (new_t as f32) * pitch;
                                any_moved = true;
                            }
                        }
                    }
                }

                if !any_moved {
                    break;
                }
            }
        }

        // 5. Commit final rod origins, lengths, axial segments, knobs, interlocks, and guides.
        let mut local_knobs: Vec<Vec<(f32, f32, [f32; 3])>> = vec![Vec::new(); n];
        let mut interlocks: Vec<InterlockSpec> = Vec::with_capacity(self.raw_edges.len());
        let k_size = [0.24_f32, 0.24, 0.15];
        for &(rod_a, rod_b) in &self.raw_edges {
            if rod_a >= n || rod_b >= n {
                continue;
            }
            let (x_rod, y_rod) = if is_x[rod_a] {
                (rod_a, rod_b)
            } else {
                (rod_b, rod_a)
            };
            let x_cross = rod_x[y_rod];
            let y_cross = rod_y[x_rod];
            let zx = self.rods[x_rod].origin[2];
            let zy = self.rods[y_rod].origin[2];
            let crosses_tiers = (zy - zx).abs() > self.rules.layer_z + 0.25;
            let anchor_z = if crosses_tiers {
                self.z_coupler_count += 1;
                0.5 * (zx + zy)
            } else {
                zx + knob_z
            };
            let dz_x = (anchor_z - zx).clamp(-knob_z, knob_z);
            let dz_y = (anchor_z - zy).clamp(-knob_z, knob_z);
            local_knobs[x_rod].push((x_cross, dz_x, k_size));
            local_knobs[y_rod].push((y_cross, dz_y, k_size));
            interlocks.push(InterlockSpec {
                rod_a,
                seg_a: 0,
                rod_b,
                seg_b: 0,
                a_range: [0.015, 1.45],
                b_range: [0.015, 1.45],
                bevel_radius: 0.22,
                stiffness_npm: 480.0 * k0,
                pressure_angle_rad: 0.0,
                world_anchor: [x_cross, y_cross, anchor_z],
            });
        }

        let mut knobs: Vec<KnobSpec> = Vec::with_capacity(interlocks.len() * 2);
        let mut guides: Vec<GuideSpec> = Vec::with_capacity(n);

        for (rod_idx, k_list) in local_knobs.iter().enumerate() {
            let rod = &mut self.rods[rod_idx];
            let x_axis = rod.axis == Axis::X;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &(c, _, _) in k_list {
                lo = lo.min(c);
                hi = hi.max(c);
            }
            if !lo.is_finite() {
                lo = 0.0;
                hi = 0.0;
            }
            let mut body_min = lo - 0.55;
            let mut body_max = hi + 0.55;
            if body_max - body_min < min_rod_len {
                let mid = 0.5 * (body_min + body_max);
                body_min = mid - 0.5 * min_rod_len;
                body_max = mid + 0.5 * min_rod_len;
            }
            let length = body_max - body_min;
            rod.length = length;
            if x_axis {
                rod.origin[0] = body_min;
                rod.origin[1] = rod_y[rod_idx];
            } else {
                rod.origin[0] = rod_x[rod_idx];
                rod.origin[1] = body_min;
            }
            rod.segments = if length > max_single_len { 2 } else { 1 };
            rod.axial_stiffness_npm = 420.0 * k0;

            for &(c, dz, ks) in k_list {
                let off = c - body_min;
                let local_offset = if x_axis {
                    [off, 0.0, dz]
                } else {
                    [0.0, off, dz]
                };
                knobs.push(KnobSpec {
                    rod: rod_idx,
                    local_offset,
                    size: ks,
                });
            }

            if self.rules.material != MaterialPreset::SiliconMemsUm {
                let guide_z = if x_axis {
                    rod.origin[2] - 0.28
                } else {
                    rod.origin[2] + 0.28
                };
                let guide = if x_axis {
                    GuideSpec {
                        center: [rod.origin[0] + 0.5 * length + 0.5, rod.origin[1], guide_z],
                        size: [length + 1.0, 0.52, 0.14],
                    }
                } else {
                    GuideSpec {
                        center: [rod.origin[0], rod.origin[1] + 0.5 * length + 0.5, guide_z],
                        size: [0.52, length + 1.0, 0.14],
                    }
                };
                guides.push(guide);
            }
        }

        let mut split_drives: Vec<ClockDriveSpec> = Vec::with_capacity(self.drives.len() * 2);
        for d in self.drives {
            let segs = self.rods[d.rod].segments.max(1);
            let seg_k = d.stiffness_npm / (segs as f64);
            for seg in 0..segs {
                let mut sd = d.clone();
                sd.segment = seg;
                sd.stiffness_npm = seg_k;
                split_drives.push(sd);
            }
        }
        let seg_for = |r: &RodSpec, anchor: [f32; 3]| -> usize {
            if r.segments <= 1 {
                return 0;
            }
            let (coord, orig) = if r.axis == Axis::X {
                (anchor[0], r.origin[0])
            } else {
                (anchor[1], r.origin[1])
            };
            let frac = ((coord - orig) / r.length.max(1.0e-4)).clamp(0.0, 0.999);
            ((frac * (r.segments as f32)) as usize).min(r.segments - 1)
        };
        for il in &mut interlocks {
            il.seg_a = seg_for(&self.rods[il.rod_a], il.world_anchor);
            il.seg_b = seg_for(&self.rods[il.rod_b], il.world_anchor);
        }

        let base_clock = ClockSchedule::new(ClockTopology::ReversiblePipelined, period_reduced);
        let clock = if use_resonant_flywheel {
            let inertia_red = ((self.rods.len() as f64) * 5.0e4).max(2.0e7);
            base_clock.with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                scale,
                inertia_red,
                1.0e6,
                period_reduced,
                250.0,
            ))
        } else {
            base_clock
        };

        let spec = CircuitSpec {
            name,
            description,
            scale,
            regime: self.rules.material.regime(),
            clock,
            dt_reduced: 0.0015,
            rods: self.rods,
            knobs,
            drives: split_drives,
            interlocks,
            guides,
            steric_wall_law: steric_sim::StericWallLaw::Linear,
            io_metadata: Vec::new(),
            hexapod_actuator: None,
            mechanisms: Vec::new(),
        };
        let audit = RevCircuitAudit {
            ancillas_verified_clean: true,
            dual_rail_pairs: self.dual_rail_pairs,
            ancilla_rails: self.ancilla_rails,
            tier0_rod_count: self.tier0_rod_count,
            z_coupler_count: self.z_coupler_count,
            tier1_rod_count: self.tier1_rod_count,
        };
        (spec, audit)
    }
}

/// Returns the exact continuous camshaft revolution count (`theta / 2*pi` for a coupled
/// `ResonantFlywheel`, or `t / period` in `Kinematic` mode).
pub(crate) fn clock_revolutions(world: &SimWorld) -> f64 {
    if let Some((theta, _)) = world.flywheel_state() {
        theta / std::f64::consts::TAU
    } else {
        world.time_reduced() / world.clock().period_reduced
    }
}

/// Steps `world` forward until the physical camshaft reaches `target_rev` revolutions.
pub(crate) fn step_until_rev(world: &mut SimWorld, target_rev: f64) {
    let dt = world.dt_reduced();
    let period = world.clock().period_reduced;
    for _ in 0..8 {
        let cur = clock_revolutions(world);
        let rem = target_rev - cur;
        if rem <= 1.0e-5 {
            break;
        }
        let rev_per_t0 = world.flywheel_state().map_or(1.0 / period, |(_, omega)| {
            (omega / std::f64::consts::TAU).max(0.25 / period)
        });
        let steps = ((rem / rev_per_t0) / dt).round().max(1.0) as u64;
        world.step_n(steps);
    }
}

/// Adiabatically ramps any changing `ConstantTarget` dual-rail pairs over the first `40%` of the
/// phase window `[cur_rev, target_rev]`, then coasts to `target_rev` locked to the flywheel shaft.
pub(crate) fn ramp_pairs_until_rev(
    world: &mut SimWorld,
    targets: &[((usize, usize), bool)],
    target_rev: f64,
) {
    let mut changes: Vec<(usize, f64, f64)> = Vec::new();
    for &((p, n), bit) in targets {
        let tp = if bit { 1.0 } else { 0.0 };
        let tn = if bit { 0.0 } else { 1.0 };
        let qp = world.rod_snapshot(p).map_or(tp, |s| s.q.clamp(0.0, 1.0));
        let qn = world.rod_snapshot(n).map_or(tn, |s| s.q.clamp(0.0, 1.0));
        if (qp - tp).abs() > 0.25 {
            changes.push((p, qp, tp));
        } else {
            world.set_constant_input(p, tp);
        }
        if (qn - tn).abs() > 0.25 {
            changes.push((n, qn, tn));
        } else {
            world.set_constant_input(n, tn);
        }
    }
    if changes.is_empty() {
        step_until_rev(world, target_rev);
        return;
    }
    let start_rev = clock_revolutions(world);
    let span = (target_rev - start_rev).max(0.0);
    let ramp_span = span * 0.32;
    let chunks = 20usize;
    for c in 1..=chunks {
        let s = (c as f64) / (chunks as f64);
        let w = 0.5 * (1.0 - (std::f64::consts::PI * s).cos());
        for &(rod_id, q0, q1) in &changes {
            world.set_constant_input(rod_id, q0 + (q1 - q0) * w);
        }
        step_until_rev(world, start_rev + ramp_span * s);
    }
    for &(rod_id, _, q1) in &changes {
        world.set_constant_input(rod_id, q1);
    }
    step_until_rev(world, target_rev);
}

/// Configuration for [`synthesize_streaming_computer`] and [`synthesize_streaming_rev_risc16`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamingComputerOptions {
    /// Material & scale preset (`DiamondNm` or `PolymerMm`).
    pub material: MaterialPreset,
    /// 8-phase clock period in reduced `T0` units (e.g. `240.0` for ~417 MHz sub-`kT` diamond).
    pub period_reduced: f64,
    /// Register and SRAM word width in bits (`4` for interactive Pendulum, `16` for `streaming_rev_risc16`).
    pub word_bits: usize,
    /// Number of circulating words in the coupled `rev_sram` bank (`4` default, `2..=4`).
    pub sram_words: usize,
    /// Number of redundant physical replicas (`1` = single core, `3` = TMR with CPU + SRAM checkpoints).
    pub replicas: usize,
    /// Enable `30 kT` adiabatically modulated holding detents.
    pub use_modulated_detents: bool,
    /// Attach one shared `Q = 1e6` [`ClockDriveMode::ResonantFlywheel`] across CPU + `rev_sram`.
    pub use_resonant_flywheel: bool,
}

impl StreamingComputerOptions {
    /// Standard 4-bit single-core unified streaming computer + `4×4` coupled `rev_sram` under `Q = 1e6` flywheel.
    #[must_use]
    pub const fn single_core_4bit(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            word_bits: 4,
            sram_words: 4,
            replicas: 1,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }

    /// Triple-Modular Redundant (3-replica) 4-bit unified streaming computer + coupled `rev_sram`
    /// with TMR entropy-scrub checkpoints covering both CPU registers and SRAM word ports.
    #[must_use]
    pub const fn tmr_4bit(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            word_bits: 4,
            sram_words: 4,
            replicas: 3,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }

    /// 16-bit unified streaming reversible RISC computer + `4×16` coupled `rev_sram` under `Q = 1e6` flywheel.
    #[must_use]
    pub const fn streaming_rev_risc16(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            word_bits: 16,
            sram_words: 4,
            replicas: 1,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }
}

/// Decoded Beneš routing + opcode control vector driving one pass of the unified streaming
/// reversible computer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingControl {
    /// Pre-router stage A swaps: `(R0↔R1, R2↔R3)`.
    pub pre_a: [bool; 2],
    /// Pre-router stage B swaps: `(R1↔R2, R0↔R3)`.
    pub pre_b: [bool; 2],
    /// Pre-router stage C swaps: `(R0↔R2, R1↔R3)`.
    pub pre_c: [bool; 2],
    /// Post-router stage C swaps: `(R0↔R2, R1↔R3)`.
    pub post_c: [bool; 2],
    /// Post-router stage B swaps: `(R1↔R2, R0↔R3)`.
    pub post_b: [bool; 2],
    /// Post-router stage A swaps: `(R0↔R1, R2↔R3)`.
    pub post_a: [bool; 2],
    /// Enable Cuccaro modular addition/subtraction (`b_eff = B`).
    pub en_arith: bool,
    /// Enable pre/post complement of `A` for modular subtraction (`SUB`).
    pub en_sub: bool,
    /// Enable bitwise XOR (`A <- A ^ B`).
    pub en_xor: bool,
    /// Enable 1-bit circular rotate left (`ROTL`).
    pub en_rotl: bool,
    /// Enable 1-bit circular rotate right (`ROTR`).
    pub en_rotr: bool,
    /// Enable bijective Fredkin memory exchange (`EXCH Rd, [Ra]`).
    pub en_exch: bool,
    /// Enable bijective Toffoli XOR-load (`XORL Rd, [Ra]`).
    pub en_xorl: bool,
}

/// 6-stage Beneš pre/post routing switch tuple `(pre_a, pre_b, pre_c, post_c, post_b, post_a)`.
pub type BenesRoute = (
    [bool; 2],
    [bool; 2],
    [bool; 2],
    [bool; 2],
    [bool; 2],
    [bool; 2],
);

impl StreamingControl {
    /// Applies the 3-stage Beneš pre-router `A -> B -> C` to a 4-register slot mapping.
    #[must_use]
    #[allow(clippy::manual_swap)]
    pub const fn apply_pre(pre_a: [bool; 2], pre_b: [bool; 2], pre_c: [bool; 2]) -> [usize; 4] {
        let mut s = [0usize, 1, 2, 3];
        if pre_a[0] {
            let t = s[0];
            s[0] = s[1];
            s[1] = t;
        }
        if pre_a[1] {
            let t = s[2];
            s[2] = s[3];
            s[3] = t;
        }
        if pre_b[0] {
            let t = s[1];
            s[1] = s[2];
            s[2] = t;
        }
        if pre_b[1] {
            let t = s[0];
            s[0] = s[3];
            s[3] = t;
        }
        if pre_c[0] {
            let t = s[0];
            s[0] = s[2];
            s[2] = t;
        }
        if pre_c[1] {
            let t = s[1];
            s[1] = s[3];
            s[3] = t;
        }
        s
    }

    /// Applies the 3-stage Beneš post-router `C -> B -> A` to a 4-register slot mapping.
    #[must_use]
    #[allow(clippy::manual_swap)]
    pub const fn apply_post(
        mut s: [usize; 4],
        post_c: [bool; 2],
        post_b: [bool; 2],
        post_a: [bool; 2],
    ) -> [usize; 4] {
        if post_c[0] {
            let t = s[0];
            s[0] = s[2];
            s[2] = t;
        }
        if post_c[1] {
            let t = s[1];
            s[1] = s[3];
            s[3] = t;
        }
        if post_b[0] {
            let t = s[1];
            s[1] = s[2];
            s[2] = t;
        }
        if post_b[1] {
            let t = s[0];
            s[0] = s[3];
            s[3] = t;
        }
        if post_a[0] {
            let t = s[0];
            s[0] = s[1];
            s[1] = t;
        }
        if post_a[1] {
            let t = s[2];
            s[2] = s[3];
            s[3] = t;
        }
        s
    }

    /// Finds exact `(pre_a, pre_b, pre_c)` moving `rd -> slot 0` and `rs -> slot 1`, plus exact
    /// `(post_c, post_b, post_a)` restoring all 4 registers (or swapping `rd <-> rs` if `do_swap`).
    #[must_use]
    pub fn route_pair(rd: usize, rs: usize, do_swap: bool) -> BenesRoute {
        let rd4 = rd & 3;
        let rs4 = rs & 3;
        let mut chosen_pre = ([false; 2], [false; 2], [false; 2]);
        let mut mid = [0usize, 1, 2, 3];
        for mask in 0u8..64 {
            let pa = [(mask & 1) != 0, (mask & 2) != 0];
            let pb = [(mask & 4) != 0, (mask & 8) != 0];
            let pc = [(mask & 16) != 0, (mask & 32) != 0];
            let s = Self::apply_pre(pa, pb, pc);
            if s[0] == rd4 && s[1] == rs4 {
                chosen_pre = (pa, pb, pc);
                mid = s;
                break;
            }
        }
        if !do_swap {
            return (
                chosen_pre.0,
                chosen_pre.1,
                chosen_pre.2,
                chosen_pre.2,
                chosen_pre.1,
                chosen_pre.0,
            );
        }
        let mut target = [0usize, 1, 2, 3];
        target[rd4] = rs4;
        target[rs4] = rd4;
        for mask in 0u8..64 {
            let pc = [(mask & 1) != 0, (mask & 2) != 0];
            let pb = [(mask & 4) != 0, (mask & 8) != 0];
            let pa = [(mask & 16) != 0, (mask & 32) != 0];
            if Self::apply_post(mid, pc, pb, pa) == target {
                return (chosen_pre.0, chosen_pre.1, chosen_pre.2, pc, pb, pa);
            }
        }
        (
            chosen_pre.0,
            chosen_pre.1,
            chosen_pre.2,
            chosen_pre.2,
            chosen_pre.1,
            chosen_pre.0,
        )
    }

    /// Decodes any [`PendulumInstr`] into exact Beneš routing + execution controls.
    #[must_use]
    pub fn decode(instr: PendulumInstr) -> Self {
        let mut ctrl = Self::default();
        let (rd, rs, do_swap) = match instr {
            PendulumInstr::Add { rd, rs } => {
                ctrl.en_arith = true;
                (rd, rs, false)
            }
            PendulumInstr::Sub { rd, rs } => {
                ctrl.en_arith = true;
                ctrl.en_sub = true;
                (rd, rs, false)
            }
            PendulumInstr::Xor { rd, rs } => {
                ctrl.en_xor = true;
                (rd, rs, false)
            }
            PendulumInstr::Rotl { rd } => {
                ctrl.en_rotl = true;
                (rd, (rd + 1) & 3, false)
            }
            PendulumInstr::Rotr { rd } => {
                ctrl.en_rotr = true;
                (rd, (rd + 1) & 3, false)
            }
            PendulumInstr::Swap { rd, rs } => (rd, rs, true),
            PendulumInstr::Exch { rd, ra } => {
                ctrl.en_exch = true;
                (rd, ra, false)
            }
            PendulumInstr::XorLoad { rd, ra } => {
                ctrl.en_xorl = true;
                (rd, ra, false)
            }
            PendulumInstr::Bnez { .. } | PendulumInstr::ComeFrom { .. } | PendulumInstr::Nop => {
                return ctrl;
            }
        };
        let (pa, pb, pc, q_c, q_b, q_a) = Self::route_pair(rd, rs, do_swap);
        ctrl.pre_a = pa;
        ctrl.pre_b = pb;
        ctrl.pre_c = pc;
        ctrl.post_c = q_c;
        ctrl.post_b = q_b;
        ctrl.post_a = q_a;
        ctrl
    }
}

/// Control rod handles inside one replica of [`StreamingComputerLayout`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingControlRods {
    /// Per-bit pre-router A switch pairs `[pair_idx][bit]` (`φ1` rest `u = 0.00`).
    pub pre_a: [Vec<(usize, usize)>; 2],
    /// Per-bit pre-router B switch pairs `[pair_idx][bit]` (`φ3` rest `u = 0.25`).
    pub pre_b: [Vec<(usize, usize)>; 2],
    /// Per-bit pre-router C switch pairs `[pair_idx][bit]` (`φ5` rest `u = 0.50`).
    pub pre_c: [Vec<(usize, usize)>; 2],
    /// Per-bit post-router C switch pairs `[pair_idx][bit]` (`φ3` rest `u = 0.25`).
    pub post_c: [Vec<(usize, usize)>; 2],
    /// Per-bit post-router B switch pairs `[pair_idx][bit]` (`φ5` rest `u = 0.50`).
    pub post_b: [Vec<(usize, usize)>; 2],
    /// Per-bit post-router A switch pairs `[pair_idx][bit]` (`φ7` rest `u = 0.75`).
    pub post_a: [Vec<(usize, usize)>; 2],
    /// Per-bit `en_arith` set pairs at `o = 3` (`φ7` rest `u = 0.75`).
    pub en_arith_set: Vec<(usize, usize)>,
    /// Per-bit `en_arith` uncompute pairs at `o = odd_sub_post` (`φ1` rest `u = 0.00`).
    pub en_arith_clr: Vec<(usize, usize)>,
    /// Per-bit `en_sub` pre-complement pairs at `o = 3` (`φ7` rest `u = 0.75`).
    pub en_sub_pre: Vec<(usize, usize)>,
    /// Per-bit `en_sub` post-complement pairs at `o = odd_sub_post` (`φ1` rest `u = 0.00`).
    pub en_sub_post: Vec<(usize, usize)>,
    /// Per-bit `en_xor` pairs at `o = 6` (`φ5` rest `u = 0.50`).
    pub en_xor: Vec<(usize, usize)>,
    /// `ROTR` step-A control pairs at `o = 4` (`φ1` rest `u = 0.00`).
    pub en_rotr: Vec<(usize, usize)>,
    /// `ROTL`/`ROTR` middle swap pairs at `o = 5` (`φ3` rest `u = 0.25`).
    pub en_rot_mid: Vec<(usize, usize)>,
    /// `ROTL` step-B control pairs at `o = odd_rotl_b` (`φ5` rest `u = 0.50`).
    pub en_rotl: Vec<(usize, usize)>,
    /// Cycle-1 `en_exch_set` control pair at `o = 5` (`φ3` rest `u = 0.25`).
    pub en_exch_set: (usize, usize),
    /// Cycle-2 `en_exch_clr` control pair at `o = 10` (`φ5` rest `u = 0.50`).
    pub en_exch_clr: (usize, usize),
    /// Cycle-1 `en_xorl_set` control pair at `o = 5` (`φ3` rest `u = 0.25`).
    pub en_xorl_set: (usize, usize),
    /// Cycle-2 `en_xorl_clr` control pair at `o = 11` (`φ7` rest `u = 0.75`).
    pub en_xorl_clr: (usize, usize),
}

/// Complete physical unified 2-Tier 3D Mirror 8-phase streaming programmable computer +
/// steric-coupled `rev_sram` bank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingComputerLayout {
    /// Ready-to-simulate unified 3D [`CircuitSpec`] on [`ClockTopology::ReversiblePipelined`].
    pub spec: CircuitSpec,
    /// Word width in bits (`4` or `16`).
    pub word_bits: usize,
    /// Number of circulating SRAM words (`2..=4`).
    pub sram_words: usize,
    /// Number of CPU pipeline stages (`8 * cpu_cycles`, e.g. `40` for 4-bit).
    pub cpu_stages: usize,
    /// Number of clock cycles per CPU pass (`cpu_stages / 8`, coprime to `sram_words`).
    pub cpu_cycles_per_pass: usize,
    /// Per-replica architectural register readout rods at Stage 0 (`φ0`): `[rep][reg][bit]`.
    pub replica_regs: Vec<Vec<Vec<(usize, usize)>>>,
    /// Per-replica `cin` ancilla readout rod at Stage 0 (`φ0`).
    pub replica_cin: Vec<(usize, usize)>,
    /// Per-replica SRAM word readout rods at phase `φ7`: `[rep][ring_slot][bit]`.
    pub replica_sram_words: Vec<Vec<Vec<(usize, usize)>>>,
    /// Per-replica circulating SRAM slot-ID readout rods at phase `φ7`: `[rep][ring_slot][addr_bit]`.
    pub replica_sram_slots: Vec<Vec<Vec<(usize, usize)>>>,
    /// Per-replica live control input rod handles.
    pub replica_controls: Vec<StreamingControlRods>,
    /// Ready-to-run [`ScrubGroup::TmrDualRail`] checkpoints covering both CPU registers AND SRAM
    /// word ports (populated when `replicas >= 3`).
    pub scrub_groups: Vec<ScrubGroup>,
    /// Total reversible bit-stage operations completed per clock cycle across CPU + SRAM.
    pub stage_ops_per_cycle: usize,
    /// Static reversible DRC audit metadata.
    pub audit: RevCircuitAudit,
}

impl StreamingComputerLayout {
    fn decode_pair(world: &SimWorld, p_id: usize, n_id: usize) -> Option<bool> {
        let qp = world.rod_snapshot(p_id)?.q;
        let qn = world.rod_snapshot(n_id)?.q;
        if qp > 0.65 && qn < 0.35 {
            Some(true)
        } else if qn > 0.65 && qp < 0.35 {
            Some(false)
        } else {
            None
        }
    }

    /// Reads `[R0, R1, R2, R3]` from `replica` at Stage 0 (`φ0` hold window, `u ≈ 0.25`).
    #[must_use]
    pub fn read_replica_registers(&self, world: &SimWorld, replica: usize) -> Option<[u16; 4]> {
        let regs = self.replica_regs.get(replica)?;
        let mut out = [0_u16; 4];
        for r in 0..4 {
            for (b, &(p, n)) in regs[r].iter().enumerate() {
                if b >= 16 {
                    break;
                }
                if Self::decode_pair(world, p, n)? {
                    out[r] |= 1_u16 << b;
                }
            }
        }
        Some(out)
    }

    /// Reads majority-voted `[R0, R1, R2, R3]` across replicas (identical to replica 0 for single core).
    #[must_use]
    pub fn read_registers(&self, world: &SimWorld) -> Option<[u16; 4]> {
        if self.replica_regs.len() == 1 {
            return self.read_replica_registers(world, 0);
        }
        let mut out = [0_u16; 4];
        for r in 0..4 {
            for b in 0..self.word_bits.min(16) {
                let mut ones = 0usize;
                let mut zeros = 0usize;
                for rep in &self.replica_regs {
                    match Self::decode_pair(world, rep[r][b].0, rep[r][b].1) {
                        Some(true) => ones += 1,
                        Some(false) => zeros += 1,
                        None => {}
                    }
                }
                if ones > zeros {
                    out[r] |= 1_u16 << b;
                } else if zeros == ones {
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Reads the `cin` ancilla bit for `replica` (must remain `Some(false)`).
    #[must_use]
    pub fn read_replica_cin(&self, world: &SimWorld, replica: usize) -> Option<bool> {
        let &(p, n) = self.replica_cin.get(replica)?;
        Self::decode_pair(world, p, n)
    }

    /// Reads all circulating `rev_sram` words ordered by logical slot ID `0..self.sram_words`
    /// from `replica` at phase `φ7` (`u ≈ 0.0`).
    #[must_use]
    pub fn read_replica_sram_words(&self, world: &SimWorld, replica: usize) -> Option<Vec<u16>> {
        let w_rods = self.replica_sram_words.get(replica)?;
        let s_rods = self.replica_sram_slots.get(replica)?;
        let mut out = vec![0_u16; self.sram_words];
        let mut seen = vec![false; self.sram_words];
        for ring_slot in 0..self.sram_words {
            let mut slot_id = 0usize;
            for (a, &(p, n)) in s_rods[ring_slot].iter().enumerate() {
                if Self::decode_pair(world, p, n)? {
                    slot_id |= 1usize << a;
                }
            }
            if slot_id >= self.sram_words || seen[slot_id] {
                return None;
            }
            let mut word = 0_u16;
            for (b, &(p, n)) in w_rods[ring_slot].iter().enumerate() {
                if b >= 16 {
                    break;
                }
                if Self::decode_pair(world, p, n)? {
                    word |= 1_u16 << b;
                }
            }
            out[slot_id] = word;
            seen[slot_id] = true;
        }
        Some(out)
    }

    /// Reads majority-voted circulating `rev_sram` words across all replicas.
    #[must_use]
    pub fn read_sram_words(&self, world: &SimWorld) -> Option<Vec<u16>> {
        if self.replica_sram_words.len() == 1 {
            return self.read_replica_sram_words(world, 0);
        }
        let mut out = vec![0_u16; self.sram_words];
        let mut all_rep: Vec<Vec<u16>> = Vec::with_capacity(self.replica_sram_words.len());
        for rep in 0..self.replica_sram_words.len() {
            if let Some(words) = self.read_replica_sram_words(world, rep) {
                all_rep.push(words);
            }
        }
        if all_rep.is_empty() {
            return None;
        }
        for slot in 0..self.sram_words {
            for b in 0..self.word_bits.min(16) {
                let ones = all_rep.iter().filter(|w| ((w[slot] >> b) & 1) == 1).count();
                if ones * 2 > all_rep.len() {
                    out[slot] |= 1_u16 << b;
                }
            }
        }
        Some(out)
    }

    /// Drives the physical opcode & Beneš routing control rods across all replicas inside `world`
    /// directly (convenience helper for static / preview setups).
    pub fn apply_control_live(
        &self,
        world: &mut SimWorld,
        ctrl: StreamingControl,
        pulse_exch_set: bool,
        pulse_exch_clr: bool,
        pulse_xorl_set: bool,
        pulse_xorl_clr: bool,
    ) {
        let mut set_pair = |pair: (usize, usize), val: bool| {
            world.set_constant_input(pair.0, if val { 1.0 } else { 0.0 });
            world.set_constant_input(pair.1, if val { 0.0 } else { 1.0 });
        };
        let rot_mid = ctrl.en_rotl || ctrl.en_rotr;
        for rc in &self.replica_controls {
            for i in 0..2 {
                for &p in &rc.pre_a[i] {
                    set_pair(p, ctrl.pre_a[i]);
                }
                for &p in &rc.pre_b[i] {
                    set_pair(p, ctrl.pre_b[i]);
                }
                for &p in &rc.pre_c[i] {
                    set_pair(p, ctrl.pre_c[i]);
                }
                for &p in &rc.post_c[i] {
                    set_pair(p, ctrl.post_c[i]);
                }
                for &p in &rc.post_b[i] {
                    set_pair(p, ctrl.post_b[i]);
                }
                for &p in &rc.post_a[i] {
                    set_pair(p, ctrl.post_a[i]);
                }
            }
            for &p in &rc.en_arith_set {
                set_pair(p, ctrl.en_arith);
            }
            for &p in &rc.en_arith_clr {
                set_pair(p, ctrl.en_arith);
            }
            for &p in &rc.en_sub_pre {
                set_pair(p, ctrl.en_sub);
            }
            for &p in &rc.en_sub_post {
                set_pair(p, ctrl.en_sub);
            }
            for &p in &rc.en_xor {
                set_pair(p, ctrl.en_xor);
            }
            for &p in &rc.en_rotr {
                set_pair(p, ctrl.en_rotr);
            }
            for &p in &rc.en_rot_mid {
                set_pair(p, rot_mid);
            }
            for &p in &rc.en_rotl {
                set_pair(p, ctrl.en_rotl);
            }
            set_pair(rc.en_exch_set, pulse_exch_set);
            set_pair(rc.en_exch_clr, pulse_exch_clr);
            set_pair(rc.en_xorl_set, pulse_xorl_set);
            set_pair(rc.en_xorl_clr, pulse_xorl_clr);
        }
    }

    /// Executes one full `cpu_cycles_per_pass`-cycle physical pass for `instr` inside `world`,
    /// locked to the physical flywheel shaft angle `θ / 2π` and pulsing every control group ONLY
    /// on Wave 0's exact cycle during its downstream odd phase's retracted `0.0` rest window
    /// (`φ1` at `u = 0.00`, `φ3` at `u = 0.25`, `φ5` at `u = 0.50`, `φ7` at `u = 0.75`).
    pub fn execute_physical_pass(&self, world: &mut SimWorld, instr: PendulumInstr) {
        let _ = self.execute_physical_pass_capturing_entry(world, instr);
    }

    /// Same as [`Self::execute_physical_pass`], additionally capturing `(regs, cin, sram_words)` at
    /// Stage 0 (`φ0` hold dead-center `u = 0.25` of Cycle 0, before the new instruction mutates Wave 0).
    pub fn execute_physical_pass_capturing_entry(
        &self,
        world: &mut SimWorld,
        instr: PendulumInstr,
    ) -> (Option<[u16; 4]>, Option<bool>, Option<Vec<u16>>) {
        let ctrl = StreamingControl::decode(instr);
        let passes = self.cpu_cycles_per_pass;
        let rotl_cyc = if self.word_bits == 4 { 3 } else { 9 };
        let last_cyc = passes - 1;
        let rot_mid = ctrl.en_rotl || ctrl.en_rotr;
        let mut entry_regs = None;
        let mut entry_cin = None;
        let mut entry_sram = None;

        let is_16bit = self.word_bits > 4;
        let mut base_rev = clock_revolutions(world).floor();
        for cyc in 0..passes {
            // u = 0.00..0.10 (φ1 rest): pre_a (cyc 0), en_rotr (cyc 1), en_exch_clr (16-bit cyc 3),
            // en_sub_post & en_arith_clr (last_cyc).
            let mut t_p1: Vec<((usize, usize), bool)> = Vec::new();
            for rc in &self.replica_controls {
                for i in 0..2 {
                    for &p in &rc.pre_a[i] {
                        t_p1.push((p, cyc == 0 && ctrl.pre_a[i]));
                    }
                }
                for &p in &rc.en_rotr {
                    t_p1.push((p, cyc == 1 && ctrl.en_rotr));
                }
                if is_16bit {
                    t_p1.push((rc.en_exch_clr, cyc == 3 && ctrl.en_exch));
                }
                for &p in &rc.en_sub_post {
                    t_p1.push((p, cyc == last_cyc && ctrl.en_sub));
                }
                for &p in &rc.en_arith_clr {
                    t_p1.push((p, cyc == last_cyc && ctrl.en_arith));
                }
            }
            ramp_pairs_until_rev(world, &t_p1, base_rev + 0.25);
            if cyc == 0 {
                entry_regs = self.read_registers(world);
                entry_cin = self.read_replica_cin(world, 0);
                entry_sram = self.read_sram_words(world);
            }

            // u = 0.25..0.35 (φ3 rest): pre_b (cyc 0), en_exch_set & en_xorl_set & en_rot_mid (cyc 1),
            // en_xorl_clr (16-bit cyc 3), post_c (last_cyc).
            let mut t_p3: Vec<((usize, usize), bool)> = Vec::new();
            for rc in &self.replica_controls {
                for i in 0..2 {
                    for &p in &rc.pre_b[i] {
                        t_p3.push((p, cyc == 0 && ctrl.pre_b[i]));
                    }
                    for &p in &rc.post_c[i] {
                        t_p3.push((p, cyc == last_cyc && ctrl.post_c[i]));
                    }
                }
                for &p in &rc.en_rot_mid {
                    t_p3.push((p, cyc == 1 && rot_mid));
                }
                t_p3.push((rc.en_exch_set, cyc == 1 && ctrl.en_exch));
                t_p3.push((rc.en_xorl_set, cyc == 1 && ctrl.en_xorl));
                if is_16bit {
                    t_p3.push((rc.en_xorl_clr, cyc == 3 && ctrl.en_xorl));
                }
            }
            ramp_pairs_until_rev(world, &t_p3, base_rev + 0.50);

            // u = 0.50..0.60 (φ5 rest): pre_c (cyc 0), en_xor (cyc 1), en_exch_clr (4-bit cyc 2),
            // en_rotl (rotl_cyc), post_b (last_cyc).
            let mut t_p5: Vec<((usize, usize), bool)> = Vec::new();
            for rc in &self.replica_controls {
                for i in 0..2 {
                    for &p in &rc.pre_c[i] {
                        t_p5.push((p, cyc == 0 && ctrl.pre_c[i]));
                    }
                    for &p in &rc.post_b[i] {
                        t_p5.push((p, cyc == last_cyc && ctrl.post_b[i]));
                    }
                }
                for &p in &rc.en_xor {
                    t_p5.push((p, cyc == 1 && ctrl.en_xor));
                }
                if !is_16bit {
                    t_p5.push((rc.en_exch_clr, cyc == 2 && ctrl.en_exch));
                }
                for &p in &rc.en_rotl {
                    t_p5.push((p, cyc == rotl_cyc && ctrl.en_rotl));
                }
            }
            ramp_pairs_until_rev(world, &t_p5, base_rev + 0.75);

            // u = 0.75..0.85 (φ7 rest): en_sub_pre & en_arith_set (cyc 0), en_xorl_clr (4-bit cyc 2), post_a (last_cyc).
            let mut t_p7: Vec<((usize, usize), bool)> = Vec::new();
            for rc in &self.replica_controls {
                for i in 0..2 {
                    for &p in &rc.post_a[i] {
                        t_p7.push((p, cyc == last_cyc && ctrl.post_a[i]));
                    }
                }
                for &p in &rc.en_sub_pre {
                    t_p7.push((p, cyc == 0 && ctrl.en_sub));
                }
                for &p in &rc.en_arith_set {
                    t_p7.push((p, cyc == 0 && ctrl.en_arith));
                }
                if !is_16bit {
                    t_p7.push((rc.en_xorl_clr, cyc == 2 && ctrl.en_xorl));
                }
            }
            ramp_pairs_until_rev(world, &t_p7, base_rev + 1.02);
            base_rev += 1.0;
        }
        (entry_regs, entry_cin, entry_sram)
    }
}

/// Summary report from running a multi-instruction Pendulum program forward `N` instructions and
/// reverse `N` instructions across the live coupled 3D CPU + `rev_sram` physics engine.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingProgramReport {
    /// Registers `[R0..R3]` after completing `forward_steps` instructions forward.
    pub forward_regs: [u16; 4],
    /// Circulating `rev_sram` words `[M0..M3]` after completing `forward_steps` instructions forward.
    pub forward_mem: Vec<u16>,
    /// Registers `[R0..R3]` after reversing `forward_steps` instructions back to start.
    pub reversed_regs: [u16; 4],
    /// Circulating `rev_sram` words `[M0..M3]` after reversing `forward_steps` instructions back to start.
    pub reversed_mem: Vec<u16>,
    /// Total 8-phase clock cycles simulated (including rotary slot-alignment passes).
    pub total_cycles: usize,
    /// Measured physical dissipation in `kT` per reversible bit-stage operation.
    pub kt_per_stage_op: f64,
    /// Measured resonant flywheel net energy recycling fraction (`0.0..=1.0`).
    pub flywheel_recycled_frac: f64,
    /// True when `cin` stayed `0` on every readout and reversed `(regs, mem)` match initial state bit-for-bit.
    pub exact_bijective_reset: bool,
}

/// Synthesizes the **Unified 8-Phase Streaming Programmable Reversible Computer + Coupled `rev_sram`**
/// onto one 2-Tier 3D Mirror [`CircuitSpec`] on [`ClockTopology::ReversiblePipelined`] under one
/// shared `Q = 1e6` resonant flywheel.
///
/// # Errors
/// Returns [`crate::reversible_synth::RevSynthError`] if `word_bits` is not `4` or `16`, or
/// `sram_words` is not in `2..=4`.
#[allow(clippy::too_many_lines)]
pub fn synthesize_streaming_computer(
    program: &PendulumProgram,
    options: StreamingComputerOptions,
) -> Result<StreamingComputerLayout, crate::reversible_synth::RevSynthError> {
    if !matches!(options.word_bits, 4 | 16) || !(2..=4).contains(&options.sram_words) {
        return Err(crate::reversible_synth::RevSynthError::InvalidGate {
            gate_index: 0,
            message: "synthesize_streaming_computer supports word_bits in {4, 16} and sram_words in 2..=4"
                .to_owned(),
        });
    }

    let w_bits = options.word_bits;
    let sram_words = options.sram_words;
    let addr_bits = if sram_words <= 2 { 1 } else { 2 };
    let replicas = options.replicas.max(1);

    let cpu_cycles = if w_bits == 4 { 5usize } else { 11usize };
    let cpu_stages = cpu_cycles * 8;
    let half_cpu = cpu_stages / 2;
    let odd_count = cpu_stages / 2;
    let sram_stages = sram_words * 8;
    let half_sram = sram_stages / 2;

    let mut g = MirrorGridBuilder::new(options.material, options.use_modulated_detents);

    let mut replica_regs: Vec<Vec<Vec<(usize, usize)>>> = Vec::with_capacity(replicas);
    let mut replica_cin: Vec<(usize, usize)> = Vec::with_capacity(replicas);
    let mut replica_sram_words: Vec<Vec<Vec<(usize, usize)>>> = Vec::with_capacity(replicas);
    let mut replica_sram_slots: Vec<Vec<Vec<(usize, usize)>>> = Vec::with_capacity(replicas);
    let mut replica_controls: Vec<StreamingControlRods> = Vec::with_capacity(replicas);

    let odd_cuccaro_start = 9usize;
    let cuccaro_len = 2 * w_bits - 1;
    let odd_sub_post = odd_cuccaro_start + cuccaro_len;
    let odd_post_c = odd_count - 3;
    let odd_post_b = odd_count - 2;
    let odd_post_a = odd_count - 1;
    let odd_rotl_b = odd_sub_post - 2;

    for rep in 0..replicas {
        // 1. Architectural even-stage X-rods (`4 * w_bits + 1` wires across `odd_count` even stages).
        let arch_wires = 4 * w_bits + 1;
        let mut cpu_even: Vec<Vec<(usize, usize)>> = Vec::with_capacity(odd_count);
        for e in 0..odd_count {
            let stage = e * 2;
            let phase = stage % 8;
            let tier1 = stage >= half_cpu;
            let mut row = Vec::with_capacity(arch_wires);
            for w in 0..arch_wires {
                let init_bit = if phase >= 5 {
                    if e == odd_count - 1 && w < 4 * w_bits {
                        let r_idx = w / w_bits;
                        let bit = w % w_bits;
                        Some(
                            (u64::from(program.initial_regs[r_idx])
                                .checked_shr(bit as u32)
                                .unwrap_or(0)
                                & 1)
                                == 1,
                        )
                    } else {
                        Some(false)
                    }
                } else {
                    None
                };
                let role = if e == 0 && w < 4 * w_bits {
                    RodRole::Output
                } else {
                    RodRole::Logic
                };
                let pair = g.spawn_pair(
                    &format!("r{rep}_ce{stage}_w{w}"),
                    role,
                    Axis::X,
                    phase,
                    tier1,
                    init_bit,
                    None,
                );
                row.push(pair);
            }
            cpu_even.push(row);
        }

        let mut rep_reg_map: Vec<Vec<(usize, usize)>> =
            (0..4).map(|_| Vec::with_capacity(w_bits)).collect();
        for r in 0..4 {
            for b in 0..w_bits {
                rep_reg_map[r].push(cpu_even[0][r * w_bits + b]);
            }
        }
        let cin_pair = cpu_even[0][4 * w_bits];
        g.ancilla_rails
            .push((format!("rep{rep}_cin"), cin_pair.0, cin_pair.1));
        replica_regs.push(rep_reg_map);
        replica_cin.push(cin_pair);

        // 2. Coupled `rev_sram(sram_words, w_bits)` data lanes & circulating slot-counter lanes.
        //    Skip spawning odd stages replaced by physical port gates (`sram_exch_in+1`, `sram_xorl_in+1`,
        //    `sram_eq_in+1`, `sram_eq_unc_in+1`) so zero unwired dummy rods waste clock energy!
        let sram_exch_in = 14 % sram_stages;
        let sram_xorl_in = 16 % sram_stages;
        let uncomp_off = if w_bits == 4 { 0usize } else { 2usize };
        let o_exf_unc = 10 + uncomp_off;
        let o_xof_unc = 11 + uncomp_off;
        let o_ahit_unc = 12 + uncomp_off;
        let o_eq_unc = 13 + uncomp_off;
        let sram_eq_in = 6 % sram_stages;
        let sram_eq_unc_in = (o_eq_unc * 2) % sram_stages;
        let mut sram_data: Vec<Vec<(usize, usize)>> = Vec::with_capacity(w_bits);
        for b in 0..w_bits {
            let mut stages = Vec::with_capacity(sram_stages);
            for s in 0..sram_stages {
                if s == (sram_exch_in + 1) % sram_stages || s == (sram_xorl_in + 1) % sram_stages {
                    stages.push((usize::MAX, usize::MAX));
                    continue;
                }
                let phase = s % 8;
                let axis = if s.is_multiple_of(2) {
                    Axis::X
                } else {
                    Axis::Y
                };
                let tier1 = s >= half_sram;
                let ring_slot = s / 8;
                let logical_w = sram_words - 1 - ring_slot;
                let word_val = program.initial_mem.get(logical_w).copied().unwrap_or(0);
                let init_bit = if phase >= 5 {
                    Some((u64::from(word_val).checked_shr(b as u32).unwrap_or(0) & 1) == 1)
                } else {
                    None
                };
                let role = if phase == 0 {
                    RodRole::Output
                } else {
                    RodRole::Logic
                };
                stages.push(g.spawn_pair(
                    &format!("r{rep}_sram_b{b}_s{s}"),
                    role,
                    axis,
                    phase,
                    tier1,
                    init_bit,
                    None,
                ));
            }
            sram_data.push(stages);
        }

        let mut sram_slot: Vec<Vec<(usize, usize)>> = Vec::with_capacity(addr_bits);
        for a in 0..addr_bits {
            let mut stages = Vec::with_capacity(sram_stages);
            for s in 0..sram_stages {
                if s == (sram_eq_in + 1) % sram_stages || s == (sram_eq_unc_in + 1) % sram_stages {
                    stages.push((usize::MAX, usize::MAX));
                    continue;
                }
                let phase = s % 8;
                let axis = if s.is_multiple_of(2) {
                    Axis::X
                } else {
                    Axis::Y
                };
                let tier1 = s >= half_sram;
                let ring_slot = s / 8;
                let logical_w = sram_words - 1 - ring_slot;
                let init_bit = if phase >= 5 {
                    Some(((logical_w >> a) & 1) == 1)
                } else {
                    None
                };
                stages.push(g.spawn_pair(
                    &format!("r{rep}_slot_a{a}_s{s}"),
                    RodRole::Logic,
                    axis,
                    phase,
                    tier1,
                    init_bit,
                    None,
                ));
            }
            sram_slot.push(stages);
        }

        let mut rep_sw = Vec::with_capacity(sram_words);
        let mut rep_ss = Vec::with_capacity(sram_words);
        for rs in 0..sram_words {
            // Read both SRAM data and slot IDs at even stage `rs * 8` (`φ0`), matching CPU Stage 0
            // (`replica_regs`, `replica_cin`) so CPU + SRAM readout AND TMR scrub checkpoints all
            // share the exact same dead-center `φ0` hold plateau (`u = 0.25`)!
            let st = rs * 8;
            rep_sw.push((0..w_bits).map(|b| sram_data[b][st]).collect());
            rep_ss.push((0..addr_bits).map(|a| sram_slot[a][st]).collect());
        }
        replica_sram_words.push(rep_sw);
        replica_sram_slots.push(rep_ss);

        for slot_lane in sram_slot.iter().take(addr_bits) {
            for s in 0..sram_stages {
                if s == sram_eq_in
                    || s == (sram_eq_in + 1) % sram_stages
                    || s == sram_eq_unc_in
                    || s == (sram_eq_unc_in + 1) % sram_stages
                {
                    continue;
                }
                let nxt = (s + 1) % sram_stages;
                let (pc, nc) = slot_lane[s];
                let (pn, nn) = slot_lane[nxt];
                g.connect(pc, nn);
                g.connect(nc, pn);
            }
        }
        for data_lane in sram_data.iter().take(w_bits) {
            for s in 0..sram_stages {
                if s == sram_exch_in
                    || s == (sram_exch_in + 1) % sram_stages
                    || s == sram_xorl_in
                    || s == (sram_xorl_in + 1) % sram_stages
                {
                    continue;
                }
                let nxt = (s + 1) % sram_stages;
                let (pc, nc) = data_lane[s];
                let (pn, nn) = data_lane[nxt];
                g.connect(pc, nn);
                g.connect(nc, pn);
            }
        }

        // 3. Per-bit constant control input rods (`max_fanout <= 4 <= 6` on every rod).
        let make_ctrl_vec =
            |g: &mut MirrorGridBuilder, tag: &str, n: usize, tier1: bool| -> Vec<(usize, usize)> {
                (0..n)
                    .map(|i| {
                        g.spawn_pair(
                            &format!("r{rep}_ctrl_{tag}_{i}"),
                            RodRole::Input,
                            Axis::X,
                            0,
                            tier1,
                            None,
                            Some(false),
                        )
                    })
                    .collect()
            };

        let pre_a = [
            make_ctrl_vec(&mut g, "pre_a0", w_bits, false),
            make_ctrl_vec(&mut g, "pre_a1", w_bits, false),
        ];
        let pre_b = [
            make_ctrl_vec(&mut g, "pre_b0", w_bits, false),
            make_ctrl_vec(&mut g, "pre_b1", w_bits, false),
        ];
        let pre_c = [
            make_ctrl_vec(&mut g, "pre_c0", w_bits, false),
            make_ctrl_vec(&mut g, "pre_c1", w_bits, false),
        ];
        let post_c = [
            make_ctrl_vec(&mut g, "post_c0", w_bits, true),
            make_ctrl_vec(&mut g, "post_c1", w_bits, true),
        ];
        let post_b = [
            make_ctrl_vec(&mut g, "post_b0", w_bits, true),
            make_ctrl_vec(&mut g, "post_b1", w_bits, true),
        ];
        let post_a = [
            make_ctrl_vec(&mut g, "post_a0", w_bits, true),
            make_ctrl_vec(&mut g, "post_a1", w_bits, true),
        ];

        let en_arith_set = make_ctrl_vec(&mut g, "arith_set", w_bits, false);
        let en_arith_clr = make_ctrl_vec(&mut g, "arith_clr", w_bits, true);
        let en_sub_pre = make_ctrl_vec(&mut g, "sub_pre", w_bits, false);
        let en_sub_post = make_ctrl_vec(&mut g, "sub_post", w_bits, true);
        let en_xor = make_ctrl_vec(&mut g, "xor", w_bits, false);

        let en_rotr = make_ctrl_vec(&mut g, "rotr", (w_bits / 2).max(1), false);
        let en_rot_mid = make_ctrl_vec(&mut g, "rot_mid", w_bits / 2, false);
        let en_rotl = make_ctrl_vec(&mut g, "rotl", (w_bits / 2).max(1), true);

        let en_exch_set = g.spawn_pair(
            &format!("r{rep}_ctrl_exch_set"),
            RodRole::Input,
            Axis::X,
            0,
            false,
            None,
            Some(false),
        );
        let en_exch_clr = g.spawn_pair(
            &format!("r{rep}_ctrl_exch_clr"),
            RodRole::Input,
            Axis::X,
            0,
            true,
            None,
            Some(false),
        );
        let en_xorl_set = g.spawn_pair(
            &format!("r{rep}_ctrl_xorl_set"),
            RodRole::Input,
            Axis::X,
            0,
            false,
            None,
            Some(false),
        );
        let en_xorl_clr = g.spawn_pair(
            &format!("r{rep}_ctrl_xorl_clr"),
            RodRole::Input,
            Axis::X,
            0,
            true,
            None,
            Some(false),
        );

        replica_controls.push(StreamingControlRods {
            pre_a: pre_a.clone(),
            pre_b: pre_b.clone(),
            pre_c: pre_c.clone(),
            post_c: post_c.clone(),
            post_b: post_b.clone(),
            post_a: post_a.clone(),
            en_arith_set: en_arith_set.clone(),
            en_arith_clr: en_arith_clr.clone(),
            en_sub_pre: en_sub_pre.clone(),
            en_sub_post: en_sub_post.clone(),
            en_xor: en_xor.clone(),
            en_rotr: en_rotr.clone(),
            en_rot_mid: en_rot_mid.clone(),
            en_rotl: en_rotl.clone(),
            en_exch_set,
            en_exch_clr,
            en_xorl_set,
            en_xorl_clr,
        });

        // 4. Local zero-garbage ancilla chains (live ONLY over their active stage span).
        let spawn_anc_chain = |g: &mut MirrorGridBuilder,
                               tag: &str,
                               e_start: usize,
                               e_end: usize|
         -> Vec<(usize, usize)> {
            (e_start..=e_end)
                .map(|e| {
                    let stage = e * 2;
                    let phase = stage % 8;
                    let tier1 = stage >= half_cpu;
                    let init_bit = if phase >= 5 { Some(false) } else { None };
                    g.spawn_pair(
                        &format!("r{rep}_{tag}_e{e}"),
                        RodRole::Logic,
                        Axis::X,
                        phase,
                        tier1,
                        init_bit,
                        None,
                    )
                })
                .collect()
        };

        let b_eff: Vec<Vec<(usize, usize)>> = (0..w_bits)
            .map(|b| spawn_anc_chain(&mut g, &format!("beff{b}"), 4, odd_sub_post))
            .collect();
        // Initialize `eq_anc` and `addr_hit` on `phase >= 5` stages to match the exact `t = 0`
        // circulating `sram_slot` word (with `B = 0` on Waves 1..4) so `o_ahit_unc` and `o_eq_unc`
        // uncompute cleanly to `0` from Cycle 0 onward with zero clamp collisions!
        let logical_slot_at_stage = |stage: usize| -> usize {
            let s = stage % sram_stages;
            let ring_slot = s / 8;
            sram_words - 1 - ring_slot
        };
        let eq_anc: Vec<Vec<(usize, usize)>> = (0..addr_bits)
            .map(|a| {
                (4..=o_eq_unc)
                    .map(|e| {
                        let stage = e * 2;
                        let phase = stage % 8;
                        let tier1 = stage >= half_cpu;
                        let init_bit = if phase >= 5 {
                            let slot_bit = ((logical_slot_at_stage(stage) >> a) & 1) == 1;
                            Some(!slot_bit) // `B[a] == 0` at `e < odd_count - 1`, so `(0 == slot_bit) == !slot_bit`.
                        } else {
                            None
                        };
                        g.spawn_pair(
                            &format!("r{rep}_eq{a}_e{e}"),
                            RodRole::Logic,
                            Axis::X,
                            phase,
                            tier1,
                            init_bit,
                            None,
                        )
                    })
                    .collect()
            })
            .collect();
        let addr_hit: Vec<(usize, usize)> = (5..=o_ahit_unc)
            .map(|e| {
                let stage = e * 2;
                let phase = stage % 8;
                let tier1 = stage >= half_cpu;
                let init_bit = if phase >= 5 {
                    Some(logical_slot_at_stage(stage) == 0)
                } else {
                    None
                };
                g.spawn_pair(
                    &format!("r{rep}_ahit_e{e}"),
                    RodRole::Logic,
                    Axis::X,
                    phase,
                    tier1,
                    init_bit,
                    None,
                )
            })
            .collect();
        let exch_fire_0 = spawn_anc_chain(&mut g, "exf", 6, 6)[0];
        let xorl_fire_0 = spawn_anc_chain(&mut g, "xof", 6, 6)[0];

        // Binary CNOT merge tree levels for `exch_b` (starts after `o = 7` at `e = 8`) and `xorl_b`
        // (starts after `o = 8` at `e = 9`): reduces `w_bits -> w_bits/2 -> ... -> 1` cleanly back
        // to 0 with `max_fanout <= 4` and zero snap-through!
        let tree_levels = if w_bits == 4 { 2usize } else { 4usize };
        let exch_b_e7: Vec<(usize, usize)> = (0..w_bits)
            .map(|b| spawn_anc_chain(&mut g, &format!("exb{b}"), 7, 7)[0])
            .collect();
        let xorl_b_e7: Vec<(usize, usize)> = (0..w_bits)
            .map(|b| spawn_anc_chain(&mut g, &format!("xob{b}"), 7, 7)[0])
            .collect();
        let xorl_b_e8: Vec<(usize, usize)> = (0..w_bits)
            .map(|b| spawn_anc_chain(&mut g, &format!("xob8_{b}"), 8, 8)[0])
            .collect();
        let mut exch_tree: Vec<Vec<(usize, usize)>> = Vec::with_capacity(tree_levels + 1);
        let mut xorl_tree: Vec<Vec<(usize, usize)>> = Vec::with_capacity(tree_levels + 1);
        for lv in 0..=tree_levels {
            let count = w_bits >> lv;
            let e_ex = 8 + lv;
            let e_xo = 9 + lv;
            exch_tree.push(
                (0..count)
                    .map(|k| spawn_anc_chain(&mut g, &format!("ext{lv}_{k}"), e_ex, e_ex)[0])
                    .collect(),
            );
            xorl_tree.push(
                (0..count)
                    .map(|k| spawn_anc_chain(&mut g, &format!("xot{lv}_{k}"), e_xo, e_xo)[0])
                    .collect(),
            );
        }

        // 5. Wire all `odd_count` odd compute stages.
        for o in 0..odd_count {
            let stage = o * 2 + 1;
            let phase = stage % 8;
            let tier1 = stage >= half_cpu;
            let e_cur = o;
            let e_nxt = (o + 1) % odd_count;
            let mut handled = vec![false; arch_wires];

            let wire_reg_swap = |g: &mut MirrorGridBuilder,
                                 handled: &mut [bool],
                                 r_a: usize,
                                 r_b: usize,
                                 ctrl_vec: &[(usize, usize)],
                                 tag: &str| {
                for (b, &ctrl_pair) in ctrl_vec.iter().enumerate().take(w_bits) {
                    let wa = r_a * w_bits + b;
                    let wb = r_b * w_bits + b;
                    handled[wa] = true;
                    handled[wb] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_{tag}_b{b}"),
                        phase,
                        tier1,
                        Bijective3::Fredkin,
                        [ctrl_pair, cpu_even[e_cur][wa], cpu_even[e_cur][wb]],
                        [None, Some(cpu_even[e_nxt][wa]), Some(cpu_even[e_nxt][wb])],
                    );
                }
            };

            if o == 0 {
                wire_reg_swap(&mut g, &mut handled, 0, 1, &pre_a[0], "prea0");
                wire_reg_swap(&mut g, &mut handled, 2, 3, &pre_a[1], "prea1");
            } else if o == 1 {
                wire_reg_swap(&mut g, &mut handled, 1, 2, &pre_b[0], "preb0");
                wire_reg_swap(&mut g, &mut handled, 0, 3, &pre_b[1], "preb1");
            } else if o == 2 {
                wire_reg_swap(&mut g, &mut handled, 0, 2, &pre_c[0], "prec0");
                wire_reg_swap(&mut g, &mut handled, 1, 3, &pre_c[1], "prec1");
            } else if o == 3 {
                // Strictly bijective 2-to-2 `eq{a}`: `(B[a], slot[a]) -> (slot_next[a], B[a] == slot[a])`.
                for a in 0..addr_bits {
                    let wb = w_bits + a;
                    let b_in = cpu_even[e_cur][wb];
                    let s_in = sram_slot[a][sram_eq_in];
                    let s_out = sram_slot[a][(sram_eq_in + 2) % sram_stages];
                    let eq_out = eq_anc[a][0];
                    let b_init = g.rods[b_in.0].initial_q > 0.5;
                    let s_init = g.rods[s_in.0].initial_q > 0.5;
                    let active_m = usize::from(b_init) | (usize::from(s_init) << 1);
                    for m in 0..4usize {
                        let bb = (m & 1) == 1;
                        let bs = ((m >> 1) & 1) == 1;
                        let is_eq = bb == bs;
                        let mid = g.spawn_rod(
                            format!("r{rep}_o{o}_eq{a}_m{m}"),
                            RodRole::Logic,
                            Axis::Y,
                            phase,
                            tier1,
                            if m == active_m { 1.0 } else { 0.0 },
                            None,
                        );
                        g.connect(if bb { b_in.1 } else { b_in.0 }, mid);
                        g.connect(if bs { s_in.1 } else { s_in.0 }, mid);
                        g.connect(mid, if bs { s_out.1 } else { s_out.0 });
                        g.connect(mid, if is_eq { eq_out.1 } else { eq_out.0 });
                    }
                }
                for b in 0..w_bits {
                    let wa = b;
                    let wb = w_bits + b;
                    handled[wa] = true;
                    handled[wb] = true;
                    g.emit_cell2(
                        &format!("r{rep}_o{o}_subp{b}"),
                        phase,
                        tier1,
                        2,
                        [en_sub_pre[b], cpu_even[e_cur][wa]],
                        cpu_even[e_nxt][wa],
                    );
                    // Strictly injective `beff{b}`: `B[b] -> (B_next[b], en_arith & B[b])` (`en_arith` is ConstantTarget).
                    let en_a = en_arith_set[b];
                    let b_in = cpu_even[e_cur][wb];
                    let b_out = cpu_even[e_nxt][wb];
                    let bf_out = b_eff[b][0];
                    let b_init = g.rods[b_in.0].initial_q > 0.5;
                    let active_m = usize::from(b_init) << 1; // en_arith_set starts false at t=0.
                    for m in 0..4usize {
                        let be = (m & 1) == 1;
                        let bb = ((m >> 1) & 1) == 1;
                        let bf = be && bb;
                        let mid = g.spawn_rod(
                            format!("r{rep}_o{o}_beff{b}_m{m}"),
                            RodRole::Logic,
                            Axis::Y,
                            phase,
                            tier1,
                            if m == active_m { 1.0 } else { 0.0 },
                            None,
                        );
                        g.connect(if be { en_a.1 } else { en_a.0 }, mid);
                        g.connect(if bb { b_in.1 } else { b_in.0 }, mid);
                        g.connect(mid, if bb { b_out.1 } else { b_out.0 });
                        g.connect(mid, if bf { bf_out.1 } else { bf_out.0 });
                    }
                }
            } else if o == 4 {
                if addr_bits == 1 {
                    g.emit_pass(
                        &format!("r{rep}_o{o}_ahit1"),
                        phase,
                        tier1,
                        eq_anc[0][0],
                        addr_hit[0],
                    );
                    g.emit_pass(
                        &format!("r{rep}_o{o}_peq0"),
                        phase,
                        tier1,
                        eq_anc[0][0],
                        eq_anc[0][1],
                    );
                } else {
                    // Strictly 2-to-3 injective `ahit`: `(eq0, eq1) -> (eq0', eq1', eq0 & eq1)`.
                    let e0 = eq_anc[0][0];
                    let e1 = eq_anc[1][0];
                    let e0_nxt = eq_anc[0][1];
                    let e1_nxt = eq_anc[1][1];
                    let ah_out = addr_hit[0];
                    for m in 0..4usize {
                        let b0 = (m & 1) == 1;
                        let b1 = ((m >> 1) & 1) == 1;
                        let hit = b0 && b1;
                        let mid = g.spawn_rod(
                            format!("r{rep}_o{o}_ahit_m{m}"),
                            RodRole::Logic,
                            Axis::Y,
                            phase,
                            tier1,
                            0.0,
                            None,
                        );
                        g.connect(if b0 { e0.1 } else { e0.0 }, mid);
                        g.connect(if b1 { e1.1 } else { e1.0 }, mid);
                        g.connect(mid, if b0 { e0_nxt.1 } else { e0_nxt.0 });
                        g.connect(mid, if b1 { e1_nxt.1 } else { e1_nxt.0 });
                        g.connect(mid, if hit { ah_out.1 } else { ah_out.0 });
                    }
                }
                if w_bits == 4 {
                    handled[0] = true;
                    handled[2] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_rotra"),
                        phase,
                        tier1,
                        Bijective3::Fredkin,
                        [en_rotr[0], cpu_even[e_cur][0], cpu_even[e_cur][2]],
                        [None, Some(cpu_even[e_nxt][0]), Some(cpu_even[e_nxt][2])],
                    );
                }
            } else if o == 5 {
                // Single unified 8-minterm `memfire` cell: `(en_exch, en_xorl, addr_hit) ->
                // (addr_hit[1], en_exch & addr_hit, en_xorl & addr_hit)` — strictly injective on
                // clocked `addr_hit` with ZERO dangling sink rods!
                for m in 0..8usize {
                    let be = (m & 1) == 1;
                    let bx = ((m >> 1) & 1) == 1;
                    let bh = ((m >> 2) & 1) == 1;
                    let f_ex = be && bh;
                    let f_xo = bx && bh;
                    let mid = g.spawn_rod(
                        format!("r{rep}_o{o}_mfire_m{m}"),
                        RodRole::Logic,
                        Axis::Y,
                        phase,
                        tier1,
                        0.0,
                        None,
                    );
                    g.connect(if be { en_exch_set.1 } else { en_exch_set.0 }, mid);
                    g.connect(if bx { en_xorl_set.1 } else { en_xorl_set.0 }, mid);
                    g.connect(if bh { addr_hit[0].1 } else { addr_hit[0].0 }, mid);
                    g.connect(mid, if bh { addr_hit[1].1 } else { addr_hit[1].0 });
                    g.connect(mid, if f_ex { exch_fire_0.1 } else { exch_fire_0.0 });
                    g.connect(mid, if f_xo { xorl_fire_0.1 } else { xorl_fire_0.0 });
                }
                if w_bits == 4 {
                    for (pair_i, &rot_pair) in en_rot_mid.iter().enumerate().take(2) {
                        let w0 = pair_i * 2;
                        let w1 = pair_i * 2 + 1;
                        handled[w0] = true;
                        handled[w1] = true;
                        g.emit_cell3(
                            &format!("r{rep}_o{o}_rotm{pair_i}"),
                            phase,
                            tier1,
                            Bijective3::Fredkin,
                            [rot_pair, cpu_even[e_cur][w0], cpu_even[e_cur][w1]],
                            [None, Some(cpu_even[e_nxt][w0]), Some(cpu_even[e_nxt][w1])],
                        );
                    }
                }
            } else if o == 6 {
                for (b, &xor_pair) in en_xor.iter().enumerate().take(w_bits) {
                    let wa = b;
                    let wb = w_bits + b;
                    handled[wa] = true;
                    handled[wb] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_xor{b}"),
                        phase,
                        tier1,
                        Bijective3::Toffoli,
                        [xor_pair, cpu_even[e_cur][wb], cpu_even[e_cur][wa]],
                        [None, Some(cpu_even[e_nxt][wb]), Some(cpu_even[e_nxt][wa])],
                    );
                }
                if w_bits <= 4 {
                    for b in 0..w_bits {
                        g.emit_pass(
                            &format!("r{rep}_o{o}_exfb{b}"),
                            phase,
                            tier1,
                            exch_fire_0,
                            exch_b_e7[b],
                        );
                        g.emit_pass(
                            &format!("r{rep}_o{o}_xofb{b}"),
                            phase,
                            tier1,
                            xorl_fire_0,
                            xorl_b_e7[b],
                        );
                    }
                } else {
                    for grp in 0..(w_bits / 4) {
                        let ey = g.spawn_pair(
                            &format!("r{rep}_o{o}_exg{grp}"),
                            RodRole::Logic,
                            Axis::Y,
                            phase,
                            tier1,
                            Some(false),
                            None,
                        );
                        g.connect(exch_fire_0.0, ey.1);
                        g.connect(exch_fire_0.1, ey.0);
                        let xy = g.spawn_pair(
                            &format!("r{rep}_o{o}_xog{grp}"),
                            RodRole::Logic,
                            Axis::Y,
                            phase,
                            tier1,
                            Some(false),
                            None,
                        );
                        g.connect(xorl_fire_0.0, xy.1);
                        g.connect(xorl_fire_0.1, xy.0);
                        for k in 0..4 {
                            let b = grp * 4 + k;
                            g.connect(ey.0, exch_b_e7[b].1);
                            g.connect(ey.1, exch_b_e7[b].0);
                            g.connect(xy.0, xorl_b_e7[b].1);
                            g.connect(xy.1, xorl_b_e7[b].0);
                        }
                    }
                }
            } else if o == 7 {
                // Physical steric memory bus Port A — Strict 3-to-3 Bijective Fredkin `EXCH` (`SRAM <-> A`).
                let s_in = sram_exch_in;
                let s_out = (s_in + 2) % sram_stages;
                for b in 0..w_bits {
                    handled[b] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_exch{b}"),
                        phase,
                        tier1,
                        Bijective3::Fredkin,
                        [exch_b_e7[b], sram_data[b][s_in], cpu_even[e_cur][b]],
                        [
                            Some(exch_tree[0][b]),
                            Some(sram_data[b][s_out]),
                            Some(cpu_even[e_nxt][b]),
                        ],
                    );
                }
            } else if o == 8 {
                // Physical steric memory bus Port B — Strict 3-to-3 Bijective Toffoli `XORL` (`A ^= xorl_b & SRAM`).
                let s_in = sram_xorl_in;
                let s_out = (s_in + 2) % sram_stages;
                for b in 0..w_bits {
                    handled[b] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_xorl{b}"),
                        phase,
                        tier1,
                        Bijective3::Toffoli,
                        [xorl_b_e8[b], sram_data[b][s_in], cpu_even[e_cur][b]],
                        [
                            Some(xorl_tree[0][b]),
                            Some(sram_data[b][s_out]),
                            Some(cpu_even[e_nxt][b]),
                        ],
                    );
                }
            } else if o >= odd_cuccaro_start && o < odd_sub_post {
                let step = o - odd_cuccaro_start;
                let (bit_i, kind) = if step < w_bits - 1 {
                    (step, Bijective3::Maj)
                } else if step == w_bits - 1 {
                    (w_bits - 1, Bijective3::Sum)
                } else {
                    (2 * w_bits - 2 - step, Bijective3::Uma)
                };
                let beff_cur_idx = e_cur - 4;
                let beff_nxt_idx = e_nxt - 4;
                let carry_in = if bit_i == 0 {
                    handled[4 * w_bits] = true;
                    cpu_even[e_cur][4 * w_bits]
                } else {
                    b_eff[bit_i - 1][beff_cur_idx]
                };
                let carry_out = if bit_i == 0 {
                    cpu_even[e_nxt][4 * w_bits]
                } else {
                    b_eff[bit_i - 1][beff_nxt_idx]
                };
                handled[bit_i] = true;
                g.emit_cell3(
                    &format!("r{rep}_o{o}_cuc{step}"),
                    phase,
                    tier1,
                    kind,
                    [carry_in, cpu_even[e_cur][bit_i], b_eff[bit_i][beff_cur_idx]],
                    [
                        Some(carry_out),
                        Some(cpu_even[e_nxt][bit_i]),
                        Some(b_eff[bit_i][beff_nxt_idx]),
                    ],
                );
                if o == odd_rotl_b && w_bits == 4 {
                    handled[0] = true;
                    handled[2] = true;
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_rotlb"),
                        phase,
                        tier1,
                        Bijective3::Fredkin,
                        [en_rotl[0], cpu_even[e_cur][0], cpu_even[e_cur][2]],
                        [None, Some(cpu_even[e_nxt][0]), Some(cpu_even[e_nxt][2])],
                    );
                }
            } else if o == odd_sub_post {
                for b in 0..w_bits {
                    handled[b] = true;
                    g.emit_cell2(
                        &format!("r{rep}_o{o}_subq{b}"),
                        phase,
                        tier1,
                        2,
                        [en_sub_post[b], cpu_even[e_cur][b]],
                        cpu_even[e_nxt][b],
                    );
                }
            } else if o == odd_post_c {
                wire_reg_swap(&mut g, &mut handled, 0, 2, &post_c[0], "postc0");
                wire_reg_swap(&mut g, &mut handled, 1, 3, &post_c[1], "postc1");
            } else if o == odd_post_b {
                wire_reg_swap(&mut g, &mut handled, 1, 2, &post_b[0], "postb0");
                wire_reg_swap(&mut g, &mut handled, 0, 3, &post_b[1], "postb1");
            } else if o == odd_post_a {
                wire_reg_swap(&mut g, &mut handled, 0, 1, &post_a[0], "posta0");
                wire_reg_swap(&mut g, &mut handled, 2, 3, &post_a[1], "posta1");
            }

            // Zero-garbage binary CNOT uncompute trees for `exch_b` (`o = 8..8+tree_levels`) and
            // `xorl_b` (`o = 9..9+tree_levels`), clamping every uncomputed zero ancilla to eliminate
            // snap-through dissipation!
            if o >= 8 && o < 8 + tree_levels {
                let lv = o - 8;
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                for k in 0..exch_tree[lv + 1].len() {
                    let z_out = g.spawn_pair(
                        &format!("r{rep}_exm{lv}_{k}_z"),
                        RodRole::Logic,
                        Axis::X,
                        next_phase,
                        next_t1,
                        init_b,
                        None,
                    );
                    g.emit_cnot_merge(
                        &format!("r{rep}_o{o}_exm{lv}_{k}"),
                        phase,
                        tier1,
                        exch_tree[lv][2 * k],
                        exch_tree[lv][2 * k + 1],
                        exch_tree[lv + 1][k],
                        z_out,
                    );
                    g.emit_zero_clamp(&format!("r{rep}_exm{lv}_{k}"), next_t1, z_out);
                }
            }
            if o >= 9 && o < 9 + tree_levels {
                let lv = o - 9;
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                for k in 0..xorl_tree[lv + 1].len() {
                    let z_out = g.spawn_pair(
                        &format!("r{rep}_xom{lv}_{k}_z"),
                        RodRole::Logic,
                        Axis::X,
                        next_phase,
                        next_t1,
                        init_b,
                        None,
                    );
                    g.emit_cnot_merge(
                        &format!("r{rep}_o{o}_xom{lv}_{k}"),
                        phase,
                        tier1,
                        xorl_tree[lv][2 * k],
                        xorl_tree[lv][2 * k + 1],
                        xorl_tree[lv + 1][k],
                        z_out,
                    );
                    g.emit_zero_clamp(&format!("r{rep}_xom{lv}_{k}"), next_t1, z_out);
                }
            }

            // Clean zero-garbage bijective ancilla uncompute checks with zero-clamps!
            if o == o_exf_unc {
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                let ec_out = g.spawn_pair(
                    &format!("r{rep}_exf_clr"),
                    RodRole::Logic,
                    Axis::X,
                    next_phase,
                    next_t1,
                    init_b,
                    None,
                );
                g.emit_cell3(
                    &format!("r{rep}_o{o}_exf_unc"),
                    phase,
                    tier1,
                    Bijective3::Toffoli,
                    [en_exch_clr, addr_hit[o - 5], exch_tree[tree_levels][0]],
                    [None, Some(addr_hit[o + 1 - 5]), Some(ec_out)],
                );
                g.emit_zero_clamp(&format!("r{rep}_exf_clr"), next_t1, ec_out);
                g.ancilla_rails
                    .push((format!("rep{rep}_exch_fire"), ec_out.0, ec_out.1));
            }
            if o == o_xof_unc {
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                let xc_out = g.spawn_pair(
                    &format!("r{rep}_xof_clr"),
                    RodRole::Logic,
                    Axis::X,
                    next_phase,
                    next_t1,
                    init_b,
                    None,
                );
                g.emit_cell3(
                    &format!("r{rep}_o{o}_xof_unc"),
                    phase,
                    tier1,
                    Bijective3::Toffoli,
                    [en_xorl_clr, addr_hit[o - 5], xorl_tree[tree_levels][0]],
                    [None, Some(addr_hit[o + 1 - 5]), Some(xc_out)],
                );
                g.emit_zero_clamp(&format!("r{rep}_xof_clr"), next_t1, xc_out);
                g.ancilla_rails
                    .push((format!("rep{rep}_xorl_fire"), xc_out.0, xc_out.1));
            }
            if o == o_ahit_unc {
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                let ah_clr = g.spawn_pair(
                    &format!("r{rep}_ahit_clr"),
                    RodRole::Logic,
                    Axis::X,
                    next_phase,
                    next_t1,
                    init_b,
                    None,
                );
                if addr_bits == 1 {
                    g.emit_cnot_merge(
                        &format!("r{rep}_o{o}_ahit_unc"),
                        phase,
                        tier1,
                        eq_anc[0][o - 4],
                        addr_hit[o - 5],
                        eq_anc[0][o + 1 - 4],
                        ah_clr,
                    );
                } else {
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_ahit_unc"),
                        phase,
                        tier1,
                        Bijective3::Toffoli,
                        [eq_anc[0][o - 4], eq_anc[1][o - 4], addr_hit[o - 5]],
                        [
                            Some(eq_anc[0][o + 1 - 4]),
                            Some(eq_anc[1][o + 1 - 4]),
                            Some(ah_clr),
                        ],
                    );
                }
                g.emit_zero_clamp(&format!("r{rep}_ahit_clr"), next_t1, ah_clr);
                g.ancilla_rails
                    .push((format!("rep{rep}_addr_hit"), ah_clr.0, ah_clr.1));
            }
            if o == o_eq_unc {
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                let s_out = (sram_eq_unc_in + 2) % sram_stages;
                for a in 0..addr_bits {
                    let wb = w_bits + a;
                    handled[wb] = true;
                    let eq_clr = g.spawn_pair(
                        &format!("r{rep}_eq{a}_clr"),
                        RodRole::Logic,
                        Axis::X,
                        next_phase,
                        next_t1,
                        init_b,
                        None,
                    );
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_eq{a}_unc"),
                        phase,
                        tier1,
                        Bijective3::XnorAnc,
                        [
                            cpu_even[e_cur][wb],
                            sram_slot[a][sram_eq_unc_in],
                            eq_anc[a][o - 4],
                        ],
                        [
                            Some(cpu_even[e_nxt][wb]),
                            Some(sram_slot[a][s_out]),
                            Some(eq_clr),
                        ],
                    );
                    g.emit_zero_clamp(&format!("r{rep}_eq{a}_clr"), next_t1, eq_clr);
                    g.ancilla_rails
                        .push((format!("rep{rep}_eq{a}"), eq_clr.0, eq_clr.1));
                }
            }
            if o == odd_sub_post {
                let next_phase = (o * 2 + 2) % 8;
                let next_t1 = (o * 2 + 2) >= half_cpu;
                let init_b = if next_phase >= 5 { Some(false) } else { None };
                for b in 0..w_bits {
                    let wb = w_bits + b;
                    handled[wb] = true;
                    let bf_clr = g.spawn_pair(
                        &format!("r{rep}_bf{b}_clr"),
                        RodRole::Logic,
                        Axis::X,
                        next_phase,
                        next_t1,
                        init_b,
                        None,
                    );
                    g.emit_cell3(
                        &format!("r{rep}_o{o}_bf{b}_unc"),
                        phase,
                        tier1,
                        Bijective3::Toffoli,
                        [
                            en_arith_clr[b],
                            cpu_even[e_cur][wb],
                            b_eff[b][odd_sub_post - 4],
                        ],
                        [None, Some(cpu_even[e_nxt][wb]), Some(bf_clr)],
                    );
                    g.emit_zero_clamp(&format!("r{rep}_bf{b}_clr"), next_t1, bf_clr);
                    g.ancilla_rails
                        .push((format!("rep{rep}_beff{b}"), bf_clr.0, bf_clr.1));
                }
            }

            // Pass through untouched architectural wires.
            for (w, &was_handled) in handled.iter().enumerate() {
                if !was_handled {
                    g.emit_pass(
                        &format!("r{rep}_o{o}_pw{w}"),
                        phase,
                        tier1,
                        cpu_even[e_cur][w],
                        cpu_even[e_nxt][w],
                    );
                }
            }

            // Pass through live ancilla chains.
            if (4..odd_sub_post).contains(&o) {
                let ci = o - 4;
                let ni = o + 1 - 4;
                let active_cuc = if o >= odd_cuccaro_start && o < odd_sub_post {
                    let step = o - odd_cuccaro_start;
                    let bit_i = if step < w_bits - 1 {
                        step
                    } else if step == w_bits - 1 {
                        w_bits - 1
                    } else {
                        2 * w_bits - 2 - step
                    };
                    Some(bit_i)
                } else {
                    None
                };
                for (b, bf_chain) in b_eff.iter().enumerate().take(w_bits) {
                    let touched_by_cuc =
                        active_cuc.is_some_and(|bi| b == bi || (bi > 0 && b == bi - 1));
                    if !touched_by_cuc {
                        g.emit_pass(
                            &format!("r{rep}_o{o}_pbf{b}"),
                            phase,
                            tier1,
                            bf_chain[ci],
                            bf_chain[ni],
                        );
                    }
                }
            }
            if (5..o_eq_unc).contains(&o) && o != o_ahit_unc {
                for (a, eq_chain) in eq_anc.iter().enumerate().take(addr_bits) {
                    g.emit_pass(
                        &format!("r{rep}_o{o}_peq{a}"),
                        phase,
                        tier1,
                        eq_chain[o - 4],
                        eq_chain[o + 1 - 4],
                    );
                }
            }
            if (6..o_ahit_unc).contains(&o) && o != o_exf_unc && o != o_xof_unc {
                g.emit_pass(
                    &format!("r{rep}_o{o}_pah"),
                    phase,
                    tier1,
                    addr_hit[o - 5],
                    addr_hit[o + 1 - 5],
                );
            }
            if o == 7 {
                for b in 0..w_bits {
                    g.emit_pass(
                        &format!("r{rep}_o{o}_pxb{b}"),
                        phase,
                        tier1,
                        xorl_b_e7[b],
                        xorl_b_e8[b],
                    );
                }
            }
        }
    }

    // 6. TMR entropy-scrub checkpoints spanning BOTH CPU registers AND coupled SRAM word ports.
    let mut scrub_groups = Vec::new();
    if replicas >= 3 {
        for (r, r0) in replica_regs[0].iter().enumerate().take(4) {
            for (b, &bit0) in r0.iter().enumerate().take(w_bits) {
                scrub_groups.push(ScrubGroup::TmrDualRail {
                    name: format!("cpu_r{r}_b{b}"),
                    replicas: [bit0, replica_regs[1][r][b], replica_regs[2][r][b]],
                });
            }
        }
        scrub_groups.push(ScrubGroup::TmrDualRail {
            name: "cpu_cin".to_owned(),
            replicas: [replica_cin[0], replica_cin[1], replica_cin[2]],
        });
        for (slot, s0) in replica_sram_words[0].iter().enumerate().take(sram_words) {
            for (b, &bit0) in s0.iter().enumerate().take(w_bits) {
                scrub_groups.push(ScrubGroup::TmrDualRail {
                    name: format!("sram_w{slot}_b{b}"),
                    replicas: [
                        bit0,
                        replica_sram_words[1][slot][b],
                        replica_sram_words[2][slot][b],
                    ],
                });
            }
        }
    }

    let rod_total = g.rods.len();
    let name = if replicas >= 3 {
        format!(
            "Unified 8-Phase Streaming Computer ({w_bits}-bit + {sram_words}x{w_bits} SRAM, TMR, {rod_total} rods)"
        )
    } else {
        format!(
            "Unified 8-Phase Streaming Computer ({w_bits}-bit + {sram_words}x{w_bits} SRAM, {rod_total} rods)"
        )
    };
    let description = format!(
        "Unified 2-Tier 3D Mirror 8-phase programmable reversible computer ({w_bits}-bit Pendulum ISA) physically steric-coupled to a {sram_words}x{w_bits} rotary rev_sram bank via Fredkin EXCH/XORL ports under one shared Q=1e6 resonant flywheel."
    );
    let (spec, audit) = g.finish(
        name,
        description,
        options.period_reduced,
        options.use_resonant_flywheel,
    );

    let stage_ops_per_cycle =
        ((4 * w_bits + 1) * cpu_stages + (w_bits + addr_bits) * sram_stages) * replicas;

    Ok(StreamingComputerLayout {
        spec,
        word_bits: w_bits,
        sram_words,
        cpu_stages,
        cpu_cycles_per_pass: cpu_cycles,
        replica_regs,
        replica_cin,
        replica_sram_words,
        replica_sram_slots,
        replica_controls,
        scrub_groups,
        stage_ops_per_cycle,
        audit,
    })
}

/// Convenience builder for the 16-bit unified streaming reversible RISC computer + `4×16`
/// physically steric-coupled `rev_sram` bank (`streaming_rev_risc16`).
///
/// # Errors
/// Returns [`crate::reversible_synth::RevSynthError`] only if internal synthesis fails.
pub fn synthesize_streaming_rev_risc16(
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<StreamingComputerLayout, crate::reversible_synth::RevSynthError> {
    let default_prog = PendulumProgram {
        instructions: vec![
            PendulumInstr::XorLoad { rd: 0, ra: 2 },
            PendulumInstr::Exch { rd: 3, ra: 2 },
            PendulumInstr::Add { rd: 3, rs: 1 },
            PendulumInstr::Exch { rd: 3, ra: 2 },
            PendulumInstr::Add { rd: 2, rs: 1 },
        ],
        source_lines: vec![1, 2, 3, 4, 5],
        initial_regs: [0, 1, 0, 0],
        initial_mem: [3, 5, 2, 4],
        labels: Vec::new(),
    };
    synthesize_streaming_computer(
        &default_prog,
        StreamingComputerOptions::streaming_rev_risc16(material, period_reduced),
    )
}

/// Executes a multi-instruction [`PendulumProgram`] forward `forward_steps` instructions and then
/// reverses `forward_steps` instructions back to start across the **live coupled physical
/// `SimWorld`** (`300 K`, shared `Q = 1e6` `ResonantFlywheel`).
///
/// # Errors
/// Returns an error string if `SimWorld` creation fails or any register/SRAM/ancilla readout
/// becomes indeterminate during physical simulation.
pub fn run_streaming_computer_forward_and_reverse(
    layout: &StreamingComputerLayout,
    program: &PendulumProgram,
    forward_steps: usize,
    seed: u64,
) -> Result<StreamingProgramReport, String> {
    let mut world = SimWorld::new(layout.spec.clone(), seed)
        .map_err(|e| format!("SimWorld creation failed: {e}"))?;
    world.set_trace_recording(0, 1);

    let mut arch = program.initial_state();
    let mut total_cycles = 0usize;
    let mut current_pass = 0usize;
    let mut all_cin_clean = true;
    type CapturedEntry = (Option<[u16; 4]>, Option<Vec<u16>>);
    let mut captured_fwd: Option<CapturedEntry> = None;

    let run_one_instr = |world: &mut SimWorld,
                         arch: &mut PendulumState,
                         total_cycles: &mut usize,
                         current_pass: &mut usize,
                         capture_entry: Option<&mut Option<CapturedEntry>>,
                         all_cin_clean: &mut bool|
     -> Result<(), String> {
        let Some((_, eff_instr)) = program.next_effective_instr(arch) else {
            return Err("empty program".to_owned());
        };
        let mut cap = capture_entry;
        if let PendulumInstr::Exch { ra, .. } | PendulumInstr::XorLoad { ra, .. } = eff_instr {
            let target_slot = (arch.regs[ra & 3] as usize) % layout.sram_words;
            let mut guard = 0usize;
            while ((*current_pass * layout.cpu_cycles_per_pass) % layout.sram_words) != target_slot
            {
                let (regs_opt, cin_opt, sram_opt) =
                    layout.execute_physical_pass_capturing_entry(world, PendulumInstr::Nop);
                if let Some(slot) = cap.take() {
                    *slot = Some((regs_opt, sram_opt));
                    if cin_opt != Some(false) {
                        *all_cin_clean = false;
                    }
                }
                *total_cycles += layout.cpu_cycles_per_pass;
                *current_pass += 1;
                guard += 1;
                if guard > layout.sram_words {
                    return Err(
                        "SRAM slot alignment failed (cpu_cycles not coprime to sram_words)"
                            .to_owned(),
                    );
                }
            }
        }
        let (regs_opt, cin_opt, sram_opt) =
            layout.execute_physical_pass_capturing_entry(world, eff_instr);
        if let Some(slot) = cap.take() {
            *slot = Some((regs_opt, sram_opt));
            if cin_opt != Some(false) {
                *all_cin_clean = false;
            }
        }
        *total_cycles += layout.cpu_cycles_per_pass;
        *current_pass += 1;
        arch.step_arch(&program.instructions);
        Ok(())
    };

    for _ in 0..forward_steps {
        run_one_instr(
            &mut world,
            &mut arch,
            &mut total_cycles,
            &mut current_pass,
            None,
            &mut all_cin_clean,
        )?;
    }

    arch.flip_direction();
    for rev_i in 0..forward_steps {
        let cap = if rev_i == 0 {
            Some(&mut captured_fwd)
        } else {
            None
        };
        run_one_instr(
            &mut world,
            &mut arch,
            &mut total_cycles,
            &mut current_pass,
            cap,
            &mut all_cin_clean,
        )?;
    }

    let (forward_regs, forward_mem) = if let Some((r_opt, m_opt)) = captured_fwd {
        (
            r_opt.ok_or_else(|| "indeterminate forward CPU register readout".to_owned())?,
            m_opt.ok_or_else(|| "indeterminate forward SRAM readout".to_owned())?,
        )
    } else {
        let base_rev = clock_revolutions(&world).floor();
        step_until_rev(&mut world, base_rev + 0.25);
        (
            layout
                .read_registers(&world)
                .ok_or_else(|| "indeterminate forward CPU register readout".to_owned())?,
            layout
                .read_sram_words(&world)
                .ok_or_else(|| "indeterminate forward SRAM readout".to_owned())?,
        )
    };

    let base_rev = clock_revolutions(&world).floor();
    let mut idle_p1: Vec<((usize, usize), bool)> = Vec::new();
    for rc in &layout.replica_controls {
        for pre_group in &rc.pre_a {
            for &p in pre_group {
                idle_p1.push((p, false));
            }
        }
        for &p in &rc.en_rotr {
            idle_p1.push((p, false));
        }
        for &p in &rc.en_sub_post {
            idle_p1.push((p, false));
        }
        for &p in &rc.en_arith_clr {
            idle_p1.push((p, false));
        }
    }
    ramp_pairs_until_rev(&mut world, &idle_p1, base_rev + 0.25);
    let reversed_regs = layout
        .read_registers(&world)
        .ok_or_else(|| "indeterminate reversed CPU register readout".to_owned())?;
    let reversed_mem = layout
        .read_sram_words(&world)
        .ok_or_else(|| "indeterminate reversed SRAM readout".to_owned())?;
    if layout.read_replica_cin(&world, 0) != Some(false) {
        all_cin_clean = false;
    }

    let energy = world.energy();
    let diss_kt = world
        .scale()
        .energy_in_kt(energy.cumulative_dissipation, 300.0);
    let total_stage_ops = (total_cycles.max(1) * layout.stage_ops_per_cycle) as f64;
    let kt_per_stage_op = diss_kt / total_stage_ops;
    let flywheel_recycled_frac = energy.net_energy_recycled_fraction();

    let init_regs: [u16; 4] = [
        u16::from(program.initial_regs[0]),
        u16::from(program.initial_regs[1]),
        u16::from(program.initial_regs[2]),
        u16::from(program.initial_regs[3]),
    ];
    let init_mem: Vec<u16> = (0..layout.sram_words)
        .map(|i| u16::from(program.initial_mem.get(i).copied().unwrap_or(0)))
        .collect();
    let exact_bijective_reset =
        all_cin_clean && reversed_regs == init_regs && reversed_mem == init_mem;

    Ok(StreamingProgramReport {
        forward_regs,
        forward_mem,
        reversed_regs,
        reversed_mem,
        total_cycles,
        kt_per_stage_op,
        flywheel_recycled_frac,
        exact_bijective_reset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::run_reversible_drc;
    use crate::pendulum_asm::{PENDULUM_TEMPLATES, assemble_pendulum};

    #[test]
    fn benes_routing_covers_all_12_ordered_register_pairs_and_swap() {
        for rd in 0..4 {
            for rs in 0..4 {
                if rd == rs {
                    continue;
                }
                for do_swap in [false, true] {
                    let (pa, pb, pc, qc, qb, qa) = StreamingControl::route_pair(rd, rs, do_swap);
                    let mid = StreamingControl::apply_pre(pa, pb, pc);
                    assert_eq!(mid[0], rd, "pre-route failed rd={rd} rs={rs}");
                    assert_eq!(mid[1], rs, "pre-route failed rd={rd} rs={rs}");
                    let end = StreamingControl::apply_post(mid, qc, qb, qa);
                    let mut expected = [0usize, 1, 2, 3];
                    if do_swap {
                        expected.swap(rd, rs);
                    }
                    assert_eq!(
                        end, expected,
                        "post-route failed rd={rd} rs={rs} swap={do_swap}"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_computer_single_tmr_and_16bit_pass_reversible_3d_drc_with_zero_issues() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let prog = assemble_pendulum(PENDULUM_TEMPLATES[4].source).unwrap();

        for opts in [
            StreamingComputerOptions::single_core_4bit(MaterialPreset::DiamondNm, 240.0),
            StreamingComputerOptions::tmr_4bit(MaterialPreset::DiamondNm, 240.0),
            StreamingComputerOptions::streaming_rev_risc16(MaterialPreset::DiamondNm, 240.0),
        ] {
            let layout = synthesize_streaming_computer(&prog, opts).unwrap();
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "streaming_computer (bits={}, replicas={}) failed DRC: {issues:#?}",
                opts.word_bits,
                opts.replicas
            );
            if opts.replicas >= 3 {
                // Verify TMR scrub groups cover BOTH CPU registers (4*4 + 1 = 17) AND SRAM words (4*4 = 16)!
                assert_eq!(layout.scrub_groups.len(), 33);
            }
        }
    }

    #[test]
    fn p3b_adiabatic_sub_landauer_energy_audit() {
        let src = "\
            .init R0=0, R1=1, R2=0, R3=2\n\
            .mem M0=3, M1=5, M2=2, M3=4\n\
            XORL R0, [R2]\n\
            EXCH R0, [R1]\n\
            ADD R0, R3\n";
        let prog = assemble_pendulum(src).unwrap();
        // T = 2400 T0 (41.7 MHz diamond clock, matching P2 `streaming_rev_risc4` adiabatic audit).
        let slow_period = 2400.0;
        let mut layout = synthesize_streaming_computer(
            &prog,
            StreamingComputerOptions::single_core_4bit(MaterialPreset::DiamondNm, slow_period),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.002;
        layout.spec.regime = steric_sim::Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut world = SimWorld::new(layout.spec.clone(), 7).unwrap();
        world.set_trace_recording(0, 1);
        let warmup_steps = (0.25 * slow_period / world.dt_reduced()).round() as u64;
        let steps_per_cycle = (slow_period / world.dt_reduced()).round() as u64;
        world.step_n(warmup_steps);
        world.reset_energy_counters();
        world.step_n(steps_per_cycle);
        let e = world.energy();
        let kt_total = world.scale().energy_in_kt(e.cumulative_dissipation, 300.0);
        let kt_per_op = kt_total / (layout.stage_ops_per_cycle as f64);
        let recycled = e.net_energy_recycled_fraction();
        let residual = e.first_law_residual().abs();
        eprintln!(
            "P3-B Adiabatic Audit (T=2400, 41.7 MHz): total={kt_total:.2} kT, diss={kt_per_op:.4} kT/op, recycled={:.2}%, residual={residual:.3e}",
            recycled * 100.0
        );
        assert!(
            kt_per_op < 0.50,
            "expected < 0.50 kT/op at adiabatic speed, got {kt_per_op:.4} kT/op"
        );
        assert!(
            recycled > 0.98,
            "expected > 98% flywheel recycling at adiabatic speed, got {:.2}%",
            recycled * 100.0
        );
        assert!(
            residual < 1.0e-4,
            "expected First-Law residual < 1e-4, got {residual:.3e}"
        );
    }

    #[test]
    fn p3b_gate_streaming_computer_coupled_sram_executes_forward_and_reverses_to_exact_reset() {
        // Multi-instruction Pendulum program exercising `XORL`, `EXCH`, and `ADD` forward and
        // `SUB`, `EXCH`, and `XORL` in reverse across live coupled 3D CPU + 4x4 `rev_sram` under
        // one shared `Q = 1e6` resonant flywheel at 300 K!
        let src = "\
            .init R0=0, R1=1, R2=0, R3=2\n\
            .mem M0=3, M1=5, M2=2, M3=4\n\
            XORL R0, [R2]\n\
            EXCH R0, [R1]\n\
            ADD R0, R3\n";
        let prog = assemble_pendulum(src).unwrap();
        let mut layout = synthesize_streaming_computer(
            &prog,
            StreamingComputerOptions::single_core_4bit(MaterialPreset::DiamondNm, 140.0),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.002;

        let report = run_streaming_computer_forward_and_reverse(&layout, &prog, 3, 2026).unwrap();
        eprintln!(
            "P3-B Gate (300 K, T=140): fwd_regs={:?} fwd_mem={:?} rev_regs={:?} rev_mem={:?} cycles={} diss={:.4} kT/op recycled={:.2}%",
            report.forward_regs,
            report.forward_mem,
            report.reversed_regs,
            report.reversed_mem,
            report.total_cycles,
            report.kt_per_stage_op,
            report.flywheel_recycled_frac * 100.0
        );

        // Forward trace:
        // 1. XORL R0, [R2=0]: R0 = 0 ^ M[0](3) = 3
        // 2. EXCH R0, [R1=1]: swap R0(3) <-> M[1](5) => R0 = 5, M[1] = 3
        // 3. ADD  R0, R3(=2): R0 = 5 + 2 = 7
        assert_eq!(
            report.forward_regs,
            [7, 1, 0, 2],
            "forward regs mismatch: {report:#?}"
        );
        assert_eq!(
            report.forward_mem,
            vec![3, 3, 2, 4],
            "forward SRAM mismatch: {report:#?}"
        );
        assert!(
            report.exact_bijective_reset,
            "reverse reset failed: {report:#?}"
        );
        assert_eq!(report.reversed_regs, [0, 1, 0, 2]);
        assert_eq!(report.reversed_mem, vec![3, 5, 2, 4]);
        assert!(
            report.flywheel_recycled_frac > 0.90,
            "expected > 90% flywheel energy recycling at 300 K / T=140, got {:.2}%",
            report.flywheel_recycled_frac * 100.0
        );
    }

    #[test]
    fn tmr_streaming_computer_scrub_checkpoints_heal_cpu_and_sram_faults() {
        let prog = assemble_pendulum(PENDULUM_TEMPLATES[4].source).unwrap();
        let layout = synthesize_streaming_computer(
            &prog,
            StreamingComputerOptions::tmr_4bit(MaterialPreset::DiamondNm, 140.0),
        )
        .unwrap();
        let mut world = SimWorld::new(layout.spec.clone(), 42).unwrap();
        world.set_trace_recording(0, 1);

        // Advance to φ0 dead-center hold (`u = 0.25`) where CPU Stage 0 AND SRAM Stage 0 both hold active bits!
        step_until_rev(&mut world, 0.25);
        assert_eq!(layout.read_registers(&world), Some([0, 1, 0, 0]));
        assert_eq!(layout.read_sram_words(&world), Some(vec![3, 5, 2, 4]));

        // Inject thermal bit-flip faults in Replica 0's R1[0] AND Replica 1's SRAM slot 0 bit 0!
        let (r1_p, r1_n) = layout.replica_regs[0][1][0];
        world.inject_thermal_bit_flip(r1_p);
        world.inject_thermal_bit_flip(r1_n);
        let (m0_p, m0_n) = layout.replica_sram_words[1][0][0];
        world.inject_thermal_bit_flip(m0_p);
        world.inject_thermal_bit_flip(m0_n);

        let scrub = world.scrub_entropy_checkpoint(&layout.scrub_groups, 300.0);
        assert_eq!(
            scrub.bits_healed, 2,
            "expected TMR checkpoint to heal both CPU & SRAM faults: {scrub:#?}"
        );
        assert_eq!(scrub.unrecoverable_faults, 0);
        assert!(scrub.total_scrub_kt > 0.0);
        assert_eq!(layout.read_replica_registers(&world, 0), Some([0, 1, 0, 0]));
        assert_eq!(
            layout.read_replica_sram_words(&world, 1),
            Some(vec![3, 5, 2, 4])
        );
    }
}
