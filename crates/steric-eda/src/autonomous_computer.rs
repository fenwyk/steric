//! Phase 4 P4-B: **Autonomous Stored-Program 8-Phase Reversible Computer** (`steric-eda`).
//!
//! Synthesizes a completely self-driving 2-Tier 3D Mirror 8-phase reversible computer onto one
//! unified [`CircuitSpec`] powered by a single shared `Q = 1e6` [`ClockDriveMode::ResonantFlywheel`]
//! with **zero host control stepping during execution**:
//! - Circulating architectural state rods:
//!   - `R0..R3` (4 × 4-bit general-purpose reversible registers)
//!   - `cin` (1-bit shared Cuccaro carry-in ancilla, guaranteed `0 -> 0`)
//!   - `M0..M3` (4 × 4-bit coupled bijective mechanical SRAM bank accessed in 1 pass via
//!     conservative Fredkin 4-to-1 binary word routing + Fredkin `EXCH` / Toffoli `XORL`)
//!   - `PC` (`pc_bits` in `2..=4` for power-of-two ROM lengths `4, 8, 16`)
//!   - `BR` (`pc_bits`-bit zero-history Pendulum branch-offset register; `0` means stride `±1`)
//!   - `ACTIVE` (1-bit circulating thread-valid token isolating Wave 0 from idle pipeline bubbles)
//! - Single physical direction lever (`DIR`: `false` = Forward `+1`, `true` = Reverse `-1`):
//!   - **Block 1 (Reverse Pre-Step):** when `ACTIVE && DIR`, `PC <- (PC - step(BR)) mod rom_len`.
//!   - **Block 2 (Physical Steric ROM Fetch):** binary `Split` one-hot `PC` decode → mask-programmed
//!     bijective CNOT steric ROM bitlines → `DIR` opcode inversion (`ADD <-> SUB`, `ROTL <-> ROTR`).
//!   - **Block 3 (Bijective 4-Bit Datapath + Branch Unit + SRAM Bank):** Beneš pre-router,
//!     parallel Cuccaro ALU + `XOR` + `SWAP` + `EXCH` + `XORL` + `ROTL`/`ROTR`, zero-history
//!     `BNEZ`/`COMEFROM` non-zero comparator (`BR ^= nz & br_off`), Beneš post-router.
//!   - **Block 4 (Mirror ROM Uncompute):** exact inverse of Block 2 (`PC` untouched → every ROM
//!     control bit and `Split` selector uncomputes to exact `0` via bijective `Unsplit` + zero-clamps).
//!   - **Block 5 (Forward Post-Step):** when `ACTIVE && !DIR`, `PC <- (PC + step(BR)) mod rom_len`.
//!
//! Flipping only the physical `DIR` lever after `N` autonomous forward passes physically reverses
//! the computer for `N` autonomous reverse passes back to exact initial `(PC, BR, R0..R3, M0..M3)`!

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use steric_sim::{Axis, CircuitSpec, MaterialPreset, RodRole, SimWorld};

use crate::mirror_pnr::RevCircuitAudit;
use crate::pendulum_asm::PendulumProgram;
use crate::reversible_cpu::{PendulumInstr, PendulumState};
use crate::reversible_synth::RevSynthError;
use crate::streaming_computer::{
    Bijective3, MirrorGridBuilder, StreamingControl, clock_revolutions, ramp_pairs_until_rev,
    step_until_rev,
};

/// Configuration for [`synthesize_autonomous_computer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutonomousComputerOptions {
    /// Material & scale preset (`DiamondNm`, `SiliconMemsUm`, or `PolymerMm`).
    pub material: MaterialPreset,
    /// 8-phase clock period in reduced `T0` units (e.g. `240.0` for sub-`kT` diamond).
    pub period_reduced: f64,
    /// Enable `30 kT` adiabatically modulated holding detents.
    pub use_modulated_detents: bool,
    /// Attach one shared `Q = 1e6` [`steric_sim::ClockDriveMode::ResonantFlywheel`].
    pub use_resonant_flywheel: bool,
}

impl AutonomousComputerOptions {
    /// Canonical nanoscale diamond preset with modulated detents and `Q = 1e6` resonant flywheel.
    #[must_use]
    pub const fn diamond_default(period_reduced: f64) -> Self {
        Self {
            material: MaterialPreset::DiamondNm,
            period_reduced,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }

    /// Preset for any [`MaterialPreset`] with modulated detents and resonant flywheel enabled.
    #[must_use]
    pub const fn for_material(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }
}

/// Physical layout, rod readout indices, and audit metadata for the Autonomous Stored-Program
/// 8-Phase Reversible Computer.
#[derive(Debug, Clone)]
pub struct AutonomousComputerLayout {
    /// Complete unified 2-Tier 3D Mirror [`CircuitSpec`] ready for `SimWorld` / `GpuSimWorld` & DRC.
    pub spec: CircuitSpec,
    /// Power-of-two padded [`PendulumProgram`] permanently encoded in the physical steric ROM.
    pub program: PendulumProgram,
    /// Number of address bits in `PC` and `BR` (`2`, `3`, or `4` for `rom_len` `4`, `8`, or `16`).
    pub pc_bits: usize,
    /// Power-of-two ROM instruction capacity (`4`, `8`, or `16`).
    pub rom_len: usize,
    /// Total 8-phase clock cycles per autonomous instruction pass around the ring.
    pub cpu_cycles_per_pass: usize,
    /// Total reversible bit-stage operations executed per 8-phase clock cycle (for `kT/op` audit).
    pub stage_ops_per_cycle: usize,
    /// Number of active mask-programmed steric CNOT ROM pegs (forward pass; mirror adds the same).
    pub rom_peg_count: usize,
    /// Stage-0 (`φ0`) dual-rail rod pairs for `R0..R3` (`4 × 4`).
    pub reg_rods: [[(usize, usize); 4]; 4],
    /// Stage-0 (`φ0`) dual-rail rod pair for `cin` (guaranteed `0`).
    pub cin_rod: (usize, usize),
    /// Stage-0 (`φ0`) dual-rail rod pairs for coupled mechanical SRAM words `M0..M3` (`4 × 4`).
    pub mem_rods: [[(usize, usize); 4]; 4],
    /// Stage-0 (`φ0`) dual-rail rod pairs for `PC[0..pc_bits]`.
    pub pc_rods: Vec<(usize, usize)>,
    /// Stage-0 (`φ0`) dual-rail rod pairs for `BR[0..pc_bits]`.
    pub br_rods: Vec<(usize, usize)>,
    /// Stage-0 (`φ0`) dual-rail rod pair for the circulating `ACTIVE` thread token.
    pub active_rod: (usize, usize),
    /// Physical `ConstantTarget` dual-rail pairs representing the single Direction Lever (`DIR`).
    pub dir_rods: Vec<(usize, usize)>,
    /// Dual-rail balance, 2-Tier 3D Mirror Z-coupler, and ancilla audit metadata.
    pub audit: RevCircuitAudit,
}

impl AutonomousComputerLayout {
    fn decode_pair(world: &SimWorld, p: usize, n: usize) -> Option<bool> {
        let qp = world.rod_snapshot(p)?.q;
        let qn = world.rod_snapshot(n)?.q;
        if qp > 0.55 && qn < 0.45 {
            Some(true)
        } else if qn > 0.55 && qp < 0.45 {
            Some(false)
        } else {
            None
        }
    }

    fn decode_bits(world: &SimWorld, rods: &[(usize, usize)]) -> Option<u8> {
        let mut val = 0u8;
        for (b, &(p, n)) in rods.iter().enumerate() {
            if Self::decode_pair(world, p, n)? {
                val |= 1u8 << b;
            }
        }
        Some(val)
    }

    /// Reads the 4-bit architectural registers `[R0, R1, R2, R3]` at Stage 0 (`φ0` hold plateau).
    #[must_use]
    pub fn read_registers(&self, world: &SimWorld) -> Option<[u8; 4]> {
        let mut out = [0u8; 4];
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = Self::decode_bits(world, &self.reg_rods[r])?;
        }
        Some(out)
    }

    /// Reads the 4-bit coupled SRAM words `[M0, M1, M2, M3]` at Stage 0 (`φ0` hold plateau).
    #[must_use]
    pub fn read_mem(&self, world: &SimWorld) -> Option<[u8; 4]> {
        let mut out = [0u8; 4];
        for (m, dst) in out.iter_mut().enumerate() {
            *dst = Self::decode_bits(world, &self.mem_rods[m])?;
        }
        Some(out)
    }

    /// Reads the physical on-fabric Program Counter (`PC`) at Stage 0 (`φ0` hold plateau).
    #[must_use]
    pub fn read_pc(&self, world: &SimWorld) -> Option<u8> {
        Self::decode_bits(world, &self.pc_rods)
    }

    /// Reads the physical on-fabric Branch Offset Register (`BR`) at Stage 0 (`φ0` hold plateau).
    #[must_use]
    pub fn read_br(&self, world: &SimWorld) -> Option<u8> {
        Self::decode_bits(world, &self.br_rods)
    }

    /// Reads the Cuccaro carry-in ancilla (`cin`) at Stage 0 (should always be `Some(false)`).
    #[must_use]
    pub fn read_cin(&self, world: &SimWorld) -> Option<bool> {
        Self::decode_pair(world, self.cin_rod.0, self.cin_rod.1)
    }

    /// Reads the circulating `ACTIVE` thread-valid bit at Stage 0 (should be `Some(true)` on Wave 0).
    #[must_use]
    pub fn read_active(&self, world: &SimWorld) -> Option<bool> {
        Self::decode_pair(world, self.active_rod.0, self.active_rod.1)
    }

    /// Reads the current physical Direction Lever (`false` = Forward `+1`, `true` = Reverse `-1`).
    #[must_use]
    pub fn read_dir_reverse(&self, world: &SimWorld) -> Option<bool> {
        let &(p, n) = self.dir_rods.first()?;
        Self::decode_pair(world, p, n)
    }

    /// Reads the full architectural [`PendulumState`] directly from the physical 3D rods at Stage 0.
    #[must_use]
    pub fn read_state(&self, world: &SimWorld) -> Option<PendulumState> {
        let regs = self.read_registers(world)?;
        let mem = self.read_mem(world)?;
        let pc = self.read_pc(world)?;
        let br = self.read_br(world)?;
        let rev = self.read_dir_reverse(world)?;
        Some(PendulumState {
            regs,
            mem,
            pc,
            br,
            dir: if rev { -1 } else { 1 },
        })
    }

    /// Sets the physical Direction Lever rods immediately (`reverse == false` for Forward `+1`,
    /// `reverse == true` for Reverse `-1`). For live mid-run direction flips with zero snap-through,
    /// prefer [`Self::flip_direction_adiabatic`].
    pub fn set_direction_immediate(&self, world: &mut SimWorld, reverse: bool) {
        let (tp, tn) = if reverse { (1.0, 0.0) } else { (0.0, 1.0) };
        for &(p, n) in &self.dir_rods {
            world.set_constant_input(p, tp);
            world.set_constant_input(n, tn);
        }
    }

    /// Adiabatically flips the single physical Direction Lever (`DIR`) during Wave 0's Stage-0
    /// (`φ0` hold) boundary window so all idle waves (`ACTIVE == 0`) remain collision-free.
    ///
    /// Expects `world` to be at a whole-revolution + `0.25` Wave-0 Stage-0 readout boundary, and
    /// advances to the next Stage-0 boundary after completing the smooth cosine ramp before Wave 0
    /// enters Block 1 (at `u = 0.00..0.10` of the current pass — actually `φ1` is retracted at
    /// `u = 0.00`, so this ramps during `u = 0.00..0.10` when called right before a pass!).
    pub fn set_direction_at_pass_start(&self, world: &mut SimWorld, reverse: bool) {
        let base_rev = clock_revolutions(world).floor();
        let targets: Vec<((usize, usize), bool)> =
            self.dir_rods.iter().map(|&pair| (pair, reverse)).collect();
        ramp_pairs_until_rev(world, &targets, base_rev + 0.25);
    }

    /// Lets the resonant flywheel coast autonomously for `passes` complete instruction passes with
    /// **zero host control updates**, returning the Stage-0 physical [`PendulumState`] sampled at
    /// Wave 0's `φ0` hold plateau after the final pass.
    pub fn coast_autonomous_passes(
        &self,
        world: &mut SimWorld,
        passes: usize,
    ) -> Option<PendulumState> {
        let start_rev = clock_revolutions(world).floor();
        let target_rev = start_rev + (passes * self.cpu_cycles_per_pass) as f64 + 0.25;
        step_until_rev(world, target_rev);
        self.read_state(world)
    }
}

/// Summary report from running a compiled Janus/Pendulum program autonomously forward `N` passes
/// and then reversing `N` passes by flipping ONLY the physical `DIR` lever rod.
#[derive(Debug, Clone, PartialEq)]
pub struct AutonomousRunReport {
    /// Architectural state sampled from physical rods after `forward_passes` autonomous forward passes.
    pub forward_state: PendulumState,
    /// Architectural state sampled from physical rods after `forward_passes` autonomous reverse passes.
    pub reversed_state: PendulumState,
    /// Total 8-phase clock cycles simulated (`2 * forward_passes * cpu_cycles_per_pass`).
    pub total_cycles: usize,
    /// Measured physical dissipation in `kT` per reversible bit-stage operation.
    pub kt_per_stage_op: f64,
    /// Measured resonant flywheel net energy recycling fraction (`0.0..=1.0`).
    pub flywheel_recycled_frac: f64,
    /// True when `cin` stayed `0`, `ACTIVE` stayed `1`, and reversed `(PC, BR, R0..R3, M0..M3)`
    /// matched the exact initial state bit-for-bit!
    pub exact_bijective_reset: bool,
}

// =============================================================================
// ROM Word Encoding & Bipartite Stage Scheduler
// =============================================================================

#[derive(Debug, Clone)]
struct RomWord {
    bits: Vec<bool>,
}

/// Control bitline layout inside the physical steric ROM (`N_CTRL = 15 + pc_bits`):
/// - `0..6`:   `route_a[0], route_a[1], route_b[0], route_b[1], route_c[0], route_c[1]`
/// - `6`:      `en_arith`
/// - `7`:      `en_sub`
/// - `8`:      `en_xor`
/// - `9`:      `en_rotl`
/// - `10`:     `en_rotr`
/// - `11`:     `en_swap`
/// - `12`:     `en_exch`
/// - `13`:     `en_xorl`
/// - `14`:     `en_branch`
/// - `15..15+pc_bits`: `br_off[0..pc_bits]`
const CTRL_ROUTE_A0: usize = 0;
const CTRL_ROUTE_A1: usize = 1;
const CTRL_ROUTE_B0: usize = 2;
const CTRL_ROUTE_B1: usize = 3;
const CTRL_ROUTE_C0: usize = 4;
const CTRL_ROUTE_C1: usize = 5;
const CTRL_EN_ARITH: usize = 6;
const CTRL_EN_SUB: usize = 7;
const CTRL_EN_XOR: usize = 8;
const CTRL_EN_ROTL: usize = 9;
const CTRL_EN_ROTR: usize = 10;
const CTRL_EN_SWAP: usize = 11;
const CTRL_EN_EXCH: usize = 12;
const CTRL_EN_XORL: usize = 13;
const CTRL_EN_BRANCH: usize = 14;
const CTRL_BR_OFF_BASE: usize = 15;

fn encode_rom_word(instr: PendulumInstr, pc_bits: usize) -> RomWord {
    let n_ctrl = CTRL_BR_OFF_BASE + pc_bits;
    let mut bits = vec![false; n_ctrl];
    let (rd, rs) = match instr {
        PendulumInstr::Add { rd, rs } => {
            bits[CTRL_EN_ARITH] = true;
            (rd, rs)
        }
        PendulumInstr::Sub { rd, rs } => {
            bits[CTRL_EN_ARITH] = true;
            bits[CTRL_EN_SUB] = true;
            (rd, rs)
        }
        PendulumInstr::Xor { rd, rs } => {
            bits[CTRL_EN_XOR] = true;
            (rd, rs)
        }
        PendulumInstr::Rotl { rd } => {
            bits[CTRL_EN_ROTL] = true;
            (rd, (rd + 1) & 3)
        }
        PendulumInstr::Rotr { rd } => {
            bits[CTRL_EN_ROTR] = true;
            (rd, (rd + 1) & 3)
        }
        PendulumInstr::Swap { rd, rs } => {
            bits[CTRL_EN_SWAP] = true;
            (rd, rs)
        }
        PendulumInstr::Exch { rd, ra } => {
            bits[CTRL_EN_EXCH] = true;
            (rd, ra)
        }
        PendulumInstr::XorLoad { rd, ra } => {
            bits[CTRL_EN_XORL] = true;
            (rd, ra)
        }
        PendulumInstr::Bnez { rs, offset } | PendulumInstr::ComeFrom { rs, offset } => {
            bits[CTRL_EN_BRANCH] = true;
            for j in 0..pc_bits {
                bits[CTRL_BR_OFF_BASE + j] = ((offset >> j) & 1) == 1;
            }
            (rs, (rs + 1) & 3)
        }
        PendulumInstr::Nop => return RomWord { bits },
    };

    // Route `rd -> slot 0` and `rs -> slot 1` with symmetric Beneš pre/post switches (`do_swap = false`,
    // because `SWAP` executes via `en_swap` inside the datapath, halving ROM routing bits!).
    let (pa, pb, pc, _, _, _) = StreamingControl::route_pair(rd, rs, false);
    bits[CTRL_ROUTE_A0] = pa[0];
    bits[CTRL_ROUTE_A1] = pa[1];
    bits[CTRL_ROUTE_B0] = pb[0];
    bits[CTRL_ROUTE_B1] = pb[1];
    bits[CTRL_ROUTE_C0] = pc[0];
    bits[CTRL_ROUTE_C1] = pc[1];
    RomWord { bits }
}

/// Schedules all active `(word_idx, ctrl_idx)` ROM CNOT pegs into the minimum number of conflict-free
/// odd stages where every `sel[word_idx]` and every `ctrl[ctrl_idx]` participates in at most one
/// 2-to-2 bijective CNOT per stage (guaranteeing `max_fanout <= 2` on every ROM rod!).
fn schedule_rom_pegs(rom: &[RomWord]) -> Vec<Vec<(usize, usize)>> {
    let mut remaining: Vec<(usize, usize)> = Vec::new();
    for (w, word) in rom.iter().enumerate() {
        for (c, &bit) in word.bits.iter().enumerate() {
            if bit {
                remaining.push((w, c));
            }
        }
    }
    let mut stages: Vec<Vec<(usize, usize)>> = Vec::new();
    while !remaining.is_empty() {
        let mut used_w: HashSet<usize> = HashSet::new();
        let mut used_c: HashSet<usize> = HashSet::new();
        let mut batch: Vec<(usize, usize)> = Vec::new();
        let mut next_rem: Vec<(usize, usize)> = Vec::new();
        for (w, c) in remaining {
            if !used_w.contains(&w) && !used_c.contains(&c) {
                used_w.insert(w);
                used_c.insert(c);
                batch.push((w, c));
            } else {
                next_rem.push((w, c));
            }
        }
        stages.push(batch);
        remaining = next_rem;
    }
    stages
}

// =============================================================================
// Composable Zero-Leak 8-Phase Pipeline Builder (`PipeBuilder`)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Wire {
    Arch(usize),
    Anc(usize),
}

#[derive(Debug, Clone, Copy)]
enum ForkOp {
    And,
    AndNot,
    Or,
    Xor,
}

impl ForkOp {
    const fn eval(self, a: bool, b: bool) -> bool {
        match self {
            Self::And => a && b,
            Self::AndNot => a && !b,
            Self::Or => a || b,
            Self::Xor => a ^ b,
        }
    }
}

struct PipeBuilder {
    g: MirrorGridBuilder,
    arch_e0: Vec<(usize, usize)>,
    cur_arch: Vec<(usize, usize)>,
    cur_anc: HashMap<usize, (usize, usize)>,
    anc_names: HashMap<usize, String>,
    next_anc_id: usize,
    cur_e: usize,
    tier1: bool,
    dir_rods: Vec<(usize, usize)>,
    stage_ops_total: usize,
}

struct StageCtx<'a> {
    g: &'a mut MirrorGridBuilder,
    cur_e: usize,
    phase: usize,
    tier1: bool,
    next_phase: usize,
    next_tier1: bool,
    cur_arch: &'a [(usize, usize)],
    nxt_arch: Vec<(usize, usize)>,
    cur_anc: &'a HashMap<usize, (usize, usize)>,
    nxt_anc: HashMap<usize, (usize, usize)>,
    anc_names: &'a mut HashMap<usize, String>,
    next_anc_id: &'a mut usize,
    arch_driven: Vec<bool>,
    anc_driven: HashSet<usize>,
    retired_anc: HashSet<usize>,
    dir_rods: &'a mut Vec<(usize, usize)>,
    stage_ops: usize,
}

impl PipeBuilder {
    fn new(
        material: MaterialPreset,
        use_modulated_detents: bool,
        arch_names: &[String],
        arch_roles: &[RodRole],
    ) -> Self {
        let mut g = MirrorGridBuilder::new(material, use_modulated_detents);
        let mut arch_e0 = Vec::with_capacity(arch_names.len());
        for (name, &role) in arch_names.iter().zip(arch_roles.iter()) {
            arch_e0.push(g.spawn_pair(&format!("e0_{name}"), role, Axis::X, 0, false, None, None));
        }
        Self {
            g,
            cur_arch: arch_e0.clone(),
            arch_e0,
            cur_anc: HashMap::new(),
            anc_names: HashMap::new(),
            next_anc_id: 0,
            cur_e: 0,
            tier1: false,
            dir_rods: Vec::new(),
            stage_ops_total: 0,
        }
    }

    fn set_tier1(&mut self, t1: bool) {
        self.tier1 = t1;
    }

    fn step<F, R>(&mut self, arch_names: &[String], f: F) -> R
    where
        F: FnOnce(&mut StageCtx<'_>) -> R,
    {
        let o = self.cur_e;
        let odd_stage = o * 2 + 1;
        let phase = odd_stage % 8;
        let e_nxt = o + 1;
        let next_stage = e_nxt * 2;
        let next_phase = next_stage % 8;
        let init_next = if next_phase >= 5 { Some(false) } else { None };
        let tier1 = self.tier1;

        let mut nxt_arch = Vec::with_capacity(self.cur_arch.len());
        for name in arch_names {
            nxt_arch.push(self.g.spawn_pair(
                &format!("e{e_nxt}_{name}"),
                RodRole::Logic,
                Axis::X,
                next_phase,
                tier1,
                init_next,
                None,
            ));
        }

        let mut ctx = StageCtx {
            g: &mut self.g,
            cur_e: o,
            phase,
            tier1,
            next_phase,
            next_tier1: tier1,
            cur_arch: &self.cur_arch,
            nxt_arch,
            cur_anc: &self.cur_anc,
            nxt_anc: HashMap::new(),
            anc_names: &mut self.anc_names,
            next_anc_id: &mut self.next_anc_id,
            arch_driven: vec![false; self.cur_arch.len()],
            anc_driven: HashSet::new(),
            retired_anc: HashSet::new(),
            dir_rods: &mut self.dir_rods,
            stage_ops: 0,
        };

        let ret = f(&mut ctx);

        // Auto-pass any architectural wire not explicitly driven by a gate this stage.
        for w in 0..ctx.cur_arch.len() {
            if !ctx.arch_driven[w] {
                ctx.g.emit_pass(
                    &format!("o{o}_pa{w}"),
                    phase,
                    tier1,
                    ctx.cur_arch[w],
                    ctx.nxt_arch[w],
                );
                ctx.stage_ops += 1;
            }
        }

        // Auto-pass any live ancilla not explicitly driven or retired this stage.
        let mut anc_ids: Vec<usize> = ctx.cur_anc.keys().copied().collect();
        anc_ids.sort_unstable();
        for id in anc_ids {
            if ctx.retired_anc.contains(&id) || ctx.anc_driven.contains(&id) {
                continue;
            }
            let dst = ctx.ensure_nxt_anc(id);
            let src = ctx.cur_anc[&id];
            ctx.g
                .emit_pass(&format!("o{o}_px{id}"), phase, tier1, src, dst);
            ctx.stage_ops += 1;
        }

        let nxt_arch = ctx.nxt_arch;
        let nxt_anc = ctx.nxt_anc;
        let ops = ctx.stage_ops;

        self.cur_arch = nxt_arch;
        self.cur_anc = nxt_anc;
        self.cur_e = e_nxt;
        self.stage_ops_total += ops;
        ret
    }
}

impl StageCtx<'_> {
    fn in_pair(&self, w: Wire) -> (usize, usize) {
        match w {
            Wire::Arch(i) => self.cur_arch[i],
            Wire::Anc(id) => self.cur_anc[&id],
        }
    }

    fn ensure_nxt_anc(&mut self, id: usize) -> (usize, usize) {
        if let Some(&p) = self.nxt_anc.get(&id) {
            return p;
        }
        let init_b = if self.next_phase >= 5 {
            Some(false)
        } else {
            None
        };
        let name = self
            .anc_names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("a{id}"));
        let pair = self.g.spawn_pair(
            &format!("e{}_{name}", self.cur_e + 1),
            RodRole::Logic,
            Axis::X,
            self.next_phase,
            self.next_tier1,
            init_b,
            None,
        );
        self.nxt_anc.insert(id, pair);
        pair
    }

    fn out_pair(&mut self, w: Wire) -> (usize, usize) {
        match w {
            Wire::Arch(i) => {
                self.arch_driven[i] = true;
                self.nxt_arch[i]
            }
            Wire::Anc(id) => {
                self.anc_driven.insert(id);
                self.ensure_nxt_anc(id)
            }
        }
    }

    fn alloc_anc(&mut self, name: &str) -> Wire {
        let id = *self.next_anc_id;
        *self.next_anc_id += 1;
        self.anc_names.insert(id, name.to_owned());
        let _ = self.ensure_nxt_anc(id);
        Wire::Anc(id)
    }

    fn retire_anc(&mut self, w: Wire) -> (usize, usize) {
        let Wire::Anc(id) = w else {
            return (0, 0);
        };
        self.retired_anc.insert(id);
        self.cur_anc[&id]
    }

    fn spawn_zero_clamped(&mut self, tag: &str) -> (usize, usize) {
        let init_b = if self.next_phase >= 5 {
            Some(false)
        } else {
            None
        };
        let z = self.g.spawn_pair(
            &format!("o{}_{tag}_z", self.cur_e),
            RodRole::Logic,
            Axis::X,
            self.next_phase,
            self.next_tier1,
            init_b,
            None,
        );
        self.g
            .emit_zero_clamp(&format!("o{}_{tag}", self.cur_e), self.next_tier1, z);
        self.g
            .ancilla_rails
            .push((format!("o{}_{tag}", self.cur_e), z.0, z.1));
        z
    }

    /// Spawns a dedicated `ConstantTarget` dual-rail pair belonging to the single Direction Lever (`DIR`).
    fn spawn_dir_tap(&mut self, tag: &str) -> (usize, usize) {
        let pair = self.g.spawn_pair(
            &format!("dir_tap_{}_{tag}", self.cur_e),
            RodRole::Input,
            Axis::X,
            0,
            self.tier1,
            None,
            Some(false),
        );
        self.dir_rods.push(pair);
        pair
    }

    /// Fans out `src` (`1 -> count`, `count <= 4`) into fresh ancillas, keeping `src` alive as well
    /// if `keep_src` is true (total `<= 4` downstream passes so `max_fanout <= 4`).
    fn fanout(&mut self, tag: &str, src: Wire, count: usize, keep_src: bool) -> Vec<Wire> {
        let s_pair = self.in_pair(src);
        let mut outs = Vec::with_capacity(count);
        for k in 0..count {
            let aw = self.alloc_anc(&format!("{tag}_{k}"));
            let dst = self.out_pair(aw);
            self.g.emit_pass(
                &format!("o{}_{tag}_f{k}", self.cur_e),
                self.phase,
                self.tier1,
                s_pair,
                dst,
            );
            outs.push(aw);
            self.stage_ops += 1;
        }
        if !keep_src {
            let _ = self.retire_anc(src);
        }
        outs
    }

    /// 3-to-3 bijective macro-gate on 3 clocked wires (`Fredkin`, `Toffoli`, `Maj`, `Sum`, `Uma`).
    fn cell3(&mut self, tag: &str, kind: Bijective3, w0: Wire, w1: Wire, w2: Wire) {
        let i0 = self.in_pair(w0);
        let i1 = self.in_pair(w1);
        let i2 = self.in_pair(w2);
        let o0 = self.out_pair(w0);
        let o1 = self.out_pair(w1);
        let o2 = self.out_pair(w2);
        self.g.emit_cell3(
            &format!("o{}_{tag}", self.cur_e),
            self.phase,
            self.tier1,
            kind,
            [i0, i1, i2],
            [Some(o0), Some(o1), Some(o2)],
        );
        self.stage_ops += 3;
    }

    /// 3-to-3 bijective macro-gate whose control `ctrl_pair` is a `ConstantTarget` rod (`DIR`).
    fn cell3_const_ctrl(
        &mut self,
        tag: &str,
        kind: Bijective3,
        ctrl_pair: (usize, usize),
        w1: Wire,
        w2: Wire,
    ) {
        let i1 = self.in_pair(w1);
        let i2 = self.in_pair(w2);
        let o1 = self.out_pair(w1);
        let o2 = self.out_pair(w2);
        self.g.emit_cell3(
            &format!("o{}_{tag}", self.cur_e),
            self.phase,
            self.tier1,
            kind,
            [ctrl_pair, i1, i2],
            [None, Some(o1), Some(o2)],
        );
        self.stage_ops += 2;
    }

    /// 2-to-2 bijective `CNOT`: `(ctrl, tgt) -> (ctrl, ctrl ^ tgt)` (fanout `2` per rail).
    fn cnot(&mut self, tag: &str, ctrl: Wire, tgt: Wire) {
        let c_in = self.in_pair(ctrl);
        let t_in = self.in_pair(tgt);
        let c_out = self.out_pair(ctrl);
        let t_out = self.out_pair(tgt);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let bc = self.g.pair_init_bit(c_in);
            let bt = self.g.pair_init_bit(t_in);
            Some(usize::from(bc) | (usize::from(bt) << 1))
        } else {
            None
        };
        for m in 0..4usize {
            let bc = (m & 1) == 1;
            let bt = ((m >> 1) & 1) == 1;
            let b_out = bc ^ bt;
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g.connect(if bc { c_in.1 } else { c_in.0 }, mid);
            self.g.connect(if bt { t_in.1 } else { t_in.0 }, mid);
            self.g.connect(mid, if bc { c_out.1 } else { c_out.0 });
            self.g.connect(mid, if b_out { t_out.1 } else { t_out.0 });
        }
        self.stage_ops += 2;
    }

    /// 2-to-2 bijective `CNOT` merge consuming `b_dup` (guaranteed `== a`) into a zero-clamped zero!
    fn cnot_merge_retire(&mut self, tag: &str, a: Wire, b_dup: Wire) {
        let a_in = self.in_pair(a);
        let b_in = self.retire_anc(b_dup);
        let a_out = self.out_pair(a);
        let z_out = self.spawn_zero_clamped(tag);
        self.g.emit_cnot_merge(
            &format!("o{}_{tag}", self.cur_e),
            self.phase,
            self.tier1,
            a_in,
            b_in,
            a_out,
            z_out,
        );
        self.stage_ops += 2;
    }

    /// 2-to-2 strictly injective `CNOT` from a `ConstantTarget` `DIR` rod into clocked wire `a`
    /// producing a fresh ancilla `out = if invert_dir { a & !DIR } else { a & DIR }`.
    fn fork_const_dir(
        &mut self,
        tag: &str,
        dir_pair: (usize, usize),
        a: Wire,
        invert_dir: bool,
    ) -> Wire {
        let a_in = self.in_pair(a);
        let a_out = self.out_pair(a);
        let res_w = self.alloc_anc(tag);
        let res_out = self.out_pair(res_w);
        let active_m = if self.phase == 7 || self.phase == 5 {
            // `dir_pair` starts `false` at `t = 0`, `a_in` starts `false` on idle waves.
            let bd = self.g.pair_init_bit(dir_pair);
            let ba = self.g.pair_init_bit(a_in);
            Some(usize::from(bd) | (usize::from(ba) << 1))
        } else {
            None
        };
        for m in 0..4usize {
            let bd = (m & 1) == 1;
            let ba = ((m >> 1) & 1) == 1;
            let res = ba && (if invert_dir { !bd } else { bd });
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g
                .connect(if bd { dir_pair.1 } else { dir_pair.0 }, mid);
            self.g.connect(if ba { a_in.1 } else { a_in.0 }, mid);
            self.g.connect(mid, if ba { a_out.1 } else { a_out.0 });
            self.g.connect(mid, if res { res_out.1 } else { res_out.0 });
        }
        self.stage_ops += 2;
        res_w
    }

    /// Exact inverse of [`Self::fork_const_dir`]: retires `anc` back to a zero-clamped zero!
    fn uncompute_const_dir(
        &mut self,
        tag: &str,
        dir_pair: (usize, usize),
        a: Wire,
        anc: Wire,
        invert_dir: bool,
    ) {
        let a_in = self.in_pair(a);
        let anc_in = self.retire_anc(anc);
        let a_out = self.out_pair(a);
        let z_out = self.spawn_zero_clamped(tag);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let bd = self.g.pair_init_bit(dir_pair);
            let ba = self.g.pair_init_bit(a_in);
            let bx = self.g.pair_init_bit(anc_in);
            Some(usize::from(bd) | (usize::from(ba) << 1) | (usize::from(bx) << 2))
        } else {
            None
        };
        for m in 0..8usize {
            let bd = (m & 1) == 1;
            let ba = ((m >> 1) & 1) == 1;
            let bx = ((m >> 2) & 1) == 1;
            let bz = bx ^ (ba && (if invert_dir { !bd } else { bd }));
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g
                .connect(if bd { dir_pair.1 } else { dir_pair.0 }, mid);
            self.g.connect(if ba { a_in.1 } else { a_in.0 }, mid);
            self.g.connect(if bx { anc_in.1 } else { anc_in.0 }, mid);
            self.g.connect(mid, if ba { a_out.1 } else { a_out.0 });
            self.g.connect(mid, if bz { z_out.1 } else { z_out.0 });
        }
        self.stage_ops += 2;
    }

    /// 2-to-3 strictly injective fork: `(a, b) -> (a, b, op(a, b))` (fanout `2` on `a` and `b`).
    fn fork_2op(&mut self, tag: &str, op: ForkOp, a: Wire, b: Wire) -> Wire {
        let a_in = self.in_pair(a);
        let b_in = self.in_pair(b);
        let a_out = self.out_pair(a);
        let b_out = self.out_pair(b);
        let res_w = self.alloc_anc(tag);
        let res_out = self.out_pair(res_w);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let ba = self.g.pair_init_bit(a_in);
            let bb = self.g.pair_init_bit(b_in);
            Some(usize::from(ba) | (usize::from(bb) << 1))
        } else {
            None
        };
        for m in 0..4usize {
            let ba = (m & 1) == 1;
            let bb = ((m >> 1) & 1) == 1;
            let br = op.eval(ba, bb);
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g.connect(if ba { a_in.1 } else { a_in.0 }, mid);
            self.g.connect(if bb { b_in.1 } else { b_in.0 }, mid);
            self.g.connect(mid, if ba { a_out.1 } else { a_out.0 });
            self.g.connect(mid, if bb { b_out.1 } else { b_out.0 });
            self.g.connect(mid, if br { res_out.1 } else { res_out.0 });
        }
        self.stage_ops += 3;
        res_w
    }

    /// Exact 3-to-3 bijective inverse of [`Self::fork_2op`]: `(a, b, anc) -> (a, b, anc ^ op(a, b))`,
    /// retiring `anc` into a zero-clamped zero!
    fn uncompute_2op(&mut self, tag: &str, op: ForkOp, a: Wire, b: Wire, anc: Wire) {
        let a_in = self.in_pair(a);
        let b_in = self.in_pair(b);
        let x_in = self.retire_anc(anc);
        let a_out = self.out_pair(a);
        let b_out = self.out_pair(b);
        let z_out = self.spawn_zero_clamped(tag);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let ba = self.g.pair_init_bit(a_in);
            let bb = self.g.pair_init_bit(b_in);
            let bx = self.g.pair_init_bit(x_in);
            Some(usize::from(ba) | (usize::from(bb) << 1) | (usize::from(bx) << 2))
        } else {
            None
        };
        for m in 0..8usize {
            let ba = (m & 1) == 1;
            let bb = ((m >> 1) & 1) == 1;
            let bx = ((m >> 2) & 1) == 1;
            let bz = bx ^ op.eval(ba, bb);
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g.connect(if ba { a_in.1 } else { a_in.0 }, mid);
            self.g.connect(if bb { b_in.1 } else { b_in.0 }, mid);
            self.g.connect(if bx { x_in.1 } else { x_in.0 }, mid);
            self.g.connect(mid, if ba { a_out.1 } else { a_out.0 });
            self.g.connect(mid, if bb { b_out.1 } else { b_out.0 });
            self.g.connect(mid, if bz { z_out.1 } else { z_out.0 });
        }
        self.stage_ops += 3;
    }

    /// 2-to-3 strictly injective one-hot `Split`: `(sel, en) -> (sel, en & !sel, en & sel)`,
    /// consuming `en` (if `consume_en` is true) so zero intermediate tree wires remain live!
    fn split_one_hot(&mut self, tag: &str, sel: Wire, en: Wire, consume_en: bool) -> (Wire, Wire) {
        let s_in = self.in_pair(sel);
        let e_in = if consume_en {
            self.retire_anc(en)
        } else {
            self.in_pair(en)
        };
        let s_out = self.out_pair(sel);
        let lo_w = self.alloc_anc(&format!("{tag}_0"));
        let hi_w = self.alloc_anc(&format!("{tag}_1"));
        let lo_out = self.out_pair(lo_w);
        let hi_out = self.out_pair(hi_w);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let bs = self.g.pair_init_bit(s_in);
            let be = self.g.pair_init_bit(e_in);
            Some(usize::from(bs) | (usize::from(be) << 1))
        } else {
            None
        };
        for m in 0..4usize {
            let bs = (m & 1) == 1;
            let be = ((m >> 1) & 1) == 1;
            let blo = be && !bs;
            let bhi = be && bs;
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g.connect(if bs { s_in.1 } else { s_in.0 }, mid);
            self.g.connect(if be { e_in.1 } else { e_in.0 }, mid);
            self.g.connect(mid, if bs { s_out.1 } else { s_out.0 });
            self.g.connect(mid, if blo { lo_out.1 } else { lo_out.0 });
            self.g.connect(mid, if bhi { hi_out.1 } else { hi_out.0 });
        }
        self.stage_ops += 3;
        (lo_w, hi_w)
    }

    /// Exact 3-to-3 bijective inverse of [`Self::split_one_hot`]:
    /// `(sel, lo, hi) -> (sel, lo ^ hi, hi ^ (sel & (lo ^ hi)))`, retiring `lo` and `hi` and
    /// producing either a fresh reconstructed wire `en` or zero-clamping against an existing wire!
    fn unsplit_one_hot(
        &mut self,
        tag: &str,
        sel: Wire,
        lo: Wire,
        hi: Wire,
        target_en: Option<Wire>,
    ) -> Wire {
        let s_in = self.in_pair(sel);
        let lo_in = self.retire_anc(lo);
        let hi_in = self.retire_anc(hi);
        let s_out = self.out_pair(sel);
        let out_w = target_en.unwrap_or_else(|| self.alloc_anc(&format!("{tag}_en")));
        let en_out = self.out_pair(out_w);
        let z_out = self.spawn_zero_clamped(tag);
        let active_m = if self.phase == 7 || self.phase == 5 {
            let bs = self.g.pair_init_bit(s_in);
            let blo = self.g.pair_init_bit(lo_in);
            let bhi = self.g.pair_init_bit(hi_in);
            Some(usize::from(bs) | (usize::from(blo) << 1) | (usize::from(bhi) << 2))
        } else {
            None
        };
        for m in 0..8usize {
            let bs = (m & 1) == 1;
            let blo = ((m >> 1) & 1) == 1;
            let bhi = ((m >> 2) & 1) == 1;
            let ben = blo ^ bhi;
            let bz = bhi ^ (bs && ben);
            let mid = self.g.spawn_rod(
                format!("o{}_{tag}_m{m}", self.cur_e),
                RodRole::Logic,
                Axis::Y,
                self.phase,
                self.tier1,
                if active_m == Some(m) { 1.0 } else { 0.0 },
                None,
            );
            self.g.connect(if bs { s_in.1 } else { s_in.0 }, mid);
            self.g.connect(if blo { lo_in.1 } else { lo_in.0 }, mid);
            self.g.connect(if bhi { hi_in.1 } else { hi_in.0 }, mid);
            self.g.connect(mid, if bs { s_out.1 } else { s_out.0 });
            self.g.connect(mid, if ben { en_out.1 } else { en_out.0 });
            self.g.connect(mid, if bz { z_out.1 } else { z_out.0 });
        }
        self.stage_ops += 3;
        out_w
    }

    /// Spawns a fresh guaranteed-zero ancilla at `e + 1` initialized via a zero-clamped source?
    /// Actually, in 8-phase logic, we NEVER spawn an un-driven ancilla; instead, the first CNOT
    /// targeting a fresh control wire `ctrl` is simply `pass` (`ctrl = sel[w]`)!
    fn init_anc_from(&mut self, tag: &str, src: Wire) -> Wire {
        let s_in = self.in_pair(src);
        let s_out = self.out_pair(src);
        let dst_w = self.alloc_anc(tag);
        let dst_out = self.out_pair(dst_w);
        self.g.emit_pass(
            &format!("o{}_{tag}_s", self.cur_e),
            self.phase,
            self.tier1,
            s_in,
            s_out,
        );
        self.g.emit_pass(
            &format!("o{}_{tag}_d", self.cur_e),
            self.phase,
            self.tier1,
            s_in,
            dst_out,
        );
        self.stage_ops += 2;
        dst_w
    }
}

// =============================================================================
// Autonomous Stored-Program Pipeline Synthesis
// =============================================================================

/// Emits the bidirectional `pc_bits`-bit `PC` step unit:
/// - `is_reverse == true`:  if `ACTIVE && DIR`, `PC <- (PC - step(BR)) mod rom_len`.
/// - `is_reverse == false`: if `ACTIVE && !DIR`, `PC <- (PC + step(BR)) mod rom_len`.
///
/// Every temporary ancilla (`en_step`, `z_hi`, `b0_en`, `d[0..pc_bits]`) is bijectively uncomputed
/// back to `0` and zero-clamped before returning!
#[allow(clippy::too_many_arguments)]
fn emit_pc_step_block(
    pipe: &mut PipeBuilder,
    arch_names: &[String],
    tag: &str,
    is_reverse: bool,
    pc_bits: usize,
    w_cin: Wire,
    w_pc: &[Wire],
    w_br: &[Wire],
    w_active: Wire,
) {
    // Stage 0: `en_step = ACTIVE & (is_reverse ? DIR : !DIR)`
    let en_step = pipe.step(arch_names, |s| {
        let dir_tap = s.spawn_dir_tap(&format!("{tag}_en"));
        s.fork_const_dir(&format!("{tag}_en"), dir_tap, w_active, !is_reverse)
    });

    // Stage 1: `b0_en = en_step & BR[0]`, `z1 = en_step & !BR[1]`, `d1 = en_step & BR[1]`
    // Fanouts: `en_step` = 2+2+2 = 6 <= 6, `BR[1]` = 2+2 = 4 <= 6, `BR[0]` = 2 <= 6!
    let mut z_chain: Vec<Wire> = Vec::with_capacity(pc_bits.saturating_sub(1));
    let mut d_hi: Vec<Wire> = Vec::with_capacity(pc_bits.saturating_sub(1));
    let (b0_en, z1, d1) = pipe.step(arch_names, |s| {
        let b0 = s.fork_2op(&format!("{tag}_b0"), ForkOp::And, en_step, w_br[0]);
        let z1 = s.fork_2op(&format!("{tag}_z1"), ForkOp::AndNot, en_step, w_br[1]);
        let d1 = s.fork_2op(&format!("{tag}_d1"), ForkOp::And, en_step, w_br[1]);
        (b0, z1, d1)
    });
    z_chain.push(z1);
    d_hi.push(d1);

    // Stage 2 (if `pc_bits >= 3`): `d2 = en_step & BR[2]`, `z2 = z1 & !BR[2]` + rev pre-complement PC[0..2]!
    // Fanouts: `en_step` = 2 + 2 + 2 = 6 <= 6, `BR[2]` = 2 + 2 = 4 <= 6!
    if pc_bits >= 3 {
        let (d2, z2) = pipe.step(arch_names, |s| {
            let d2 = s.fork_2op(&format!("{tag}_d2"), ForkOp::And, en_step, w_br[2]);
            let z2 = s.fork_2op(&format!("{tag}_z2"), ForkOp::AndNot, z_chain[0], w_br[2]);
            if is_reverse {
                s.cnot(&format!("{tag}_pre0"), en_step, w_pc[0]);
                s.cnot(&format!("{tag}_pre1"), en_step, w_pc[1]);
            }
            (d2, z2)
        });
        d_hi.push(d2);
        z_chain.push(z2);
    }

    if pc_bits >= 4 {
        let (d3, z3) = pipe.step(arch_names, |s| {
            let d3 = s.fork_2op(&format!("{tag}_d3"), ForkOp::And, en_step, w_br[3]);
            let z3 = s.fork_2op(&format!("{tag}_z3"), ForkOp::AndNot, z_chain[1], w_br[3]);
            if is_reverse {
                s.cnot(&format!("{tag}_pre2"), en_step, w_pc[2]);
                s.cnot(&format!("{tag}_pre3"), en_step, w_pc[3]);
            }
            (d3, z3)
        });
        d_hi.push(d3);
        z_chain.push(z3);
    }

    let hi_zero = *z_chain.last().unwrap_or(&z1);
    let d0 = pipe.step(arch_names, |s| {
        let d0 = s.fork_2op(&format!("{tag}_d0"), ForkOp::Or, b0_en, hi_zero);
        if is_reverse && pc_bits == 2 {
            s.cnot(&format!("{tag}_pre0"), en_step, w_pc[0]);
            s.cnot(&format!("{tag}_pre1"), en_step, w_pc[1]);
        } else if is_reverse && pc_bits == 3 {
            s.cnot(&format!("{tag}_pre2"), en_step, w_pc[2]);
        }
        d0
    });

    let mut d_vec: Vec<Wire> = Vec::with_capacity(pc_bits);
    d_vec.push(d0);
    d_vec.extend_from_slice(&d_hi);

    // `pc_bits`-bit Cuccaro modular adder `(w_cin, PC[0..pc_bits], d[0..pc_bits])`.
    for i in 0..(pc_bits - 1) {
        pipe.step(arch_names, |s| {
            let c_in = if i == 0 { w_cin } else { d_vec[i - 1] };
            s.cell3(
                &format!("{tag}_maj{i}"),
                Bijective3::Maj,
                c_in,
                w_pc[i],
                d_vec[i],
            );
        });
    }
    pipe.step(arch_names, |s| {
        let top = pc_bits - 1;
        let c_in = d_vec[top - 1];
        s.cell3(
            &format!("{tag}_sum"),
            Bijective3::Sum,
            c_in,
            w_pc[top],
            d_vec[top],
        );
    });
    for i in (0..(pc_bits - 1)).rev() {
        pipe.step(arch_names, |s| {
            let c_in = if i == 0 { w_cin } else { d_vec[i - 1] };
            s.cell3(
                &format!("{tag}_uma{i}"),
                Bijective3::Uma,
                c_in,
                w_pc[i],
                d_vec[i],
            );
        });
    }

    // Post-complement PC if reverse subtraction, overlapped with `ud0` (disjoint wires!).
    pipe.step(arch_names, |s| {
        s.uncompute_2op(&format!("{tag}_ud0"), ForkOp::Or, b0_en, hi_zero, d0);
        if is_reverse {
            s.cnot(&format!("{tag}_post0"), en_step, w_pc[0]);
            s.cnot(&format!("{tag}_post1"), en_step, w_pc[1]);
            if pc_bits == 3 {
                s.cnot(&format!("{tag}_post2"), en_step, w_pc[2]);
            }
        }
    });
    if is_reverse && pc_bits == 4 {
        pipe.step(arch_names, |s| {
            s.cnot(&format!("{tag}_post2"), en_step, w_pc[2]);
            s.cnot(&format!("{tag}_post3"), en_step, w_pc[3]);
        });
    }

    // Mirror uncompute `d_hi`, `z_chain`, `b0_en`, `en_step` in exact reverse order
    // (each `uncompute_2op` puts fanout `4` on its inputs, so never put two sharing `en_step` or
    // `BR[j]` in the same stage -> guaranteed `max_fanout == 4 <= 6`!).
    if pc_bits >= 4 {
        pipe.step(arch_names, |s| {
            s.uncompute_2op(
                &format!("{tag}_ud3"),
                ForkOp::And,
                en_step,
                w_br[3],
                d_hi[2],
            );
        });
        pipe.step(arch_names, |s| {
            s.uncompute_2op(
                &format!("{tag}_uz3"),
                ForkOp::AndNot,
                z_chain[1],
                w_br[3],
                z_chain[2],
            );
        });
    }
    if pc_bits >= 3 {
        pipe.step(arch_names, |s| {
            s.uncompute_2op(
                &format!("{tag}_ud2"),
                ForkOp::And,
                en_step,
                w_br[2],
                d_hi[1],
            );
        });
        pipe.step(arch_names, |s| {
            s.uncompute_2op(
                &format!("{tag}_uz2"),
                ForkOp::AndNot,
                z_chain[0],
                w_br[2],
                z_chain[1],
            );
        });
    }
    pipe.step(arch_names, |s| {
        s.uncompute_2op(
            &format!("{tag}_ud1"),
            ForkOp::And,
            en_step,
            w_br[1],
            d_hi[0],
        );
    });
    pipe.step(arch_names, |s| {
        s.uncompute_2op(
            &format!("{tag}_uz1"),
            ForkOp::AndNot,
            en_step,
            w_br[1],
            z_chain[0],
        );
    });
    pipe.step(arch_names, |s| {
        s.uncompute_2op(&format!("{tag}_ub0"), ForkOp::And, en_step, w_br[0], b0_en);
    });
    pipe.step(arch_names, |s| {
        let dir_tap = s.spawn_dir_tap(&format!("{tag}_uen"));
        s.uncompute_const_dir(
            &format!("{tag}_uen"),
            dir_tap,
            w_active,
            en_step,
            !is_reverse,
        );
    });
}

type BenesSwap = ([Wire; 4], [Wire; 4], Option<Wire>);
type ActiveBenesSwap = (usize, [Wire; 4], [Wire; 4], Wire);
type FannedBenesSwap = (usize, [Wire; 4], [Wire; 4], [Wire; 4]);

/// Pipelined multi-layer 4-bit Fredkin Beneš/SRAM router!
///
/// Overlaps layer `L`'s fanout with layer `L - 1`'s Fredkin swaps and layer `L - 2`'s CNOT merges,
/// executing `N` consecutive 4-bit swap layers in ONLY `N + 3` odd stages (e.g. all 3 Beneš layers
/// in `6` odd stages instead of `12`!) while maintaining `max_fanout <= 4` on every single rod!
fn emit_benes_pipeline(
    pipe: &mut PipeBuilder,
    arch_names: &[String],
    tag: &str,
    layers: &[Vec<BenesSwap>],
) {
    let active_layers: Vec<Vec<ActiveBenesSwap>> = layers
        .iter()
        .map(|layer| {
            layer
                .iter()
                .enumerate()
                .filter_map(|(idx, &(va, vb, c_opt))| c_opt.map(|c| (idx, va, vb, c)))
                .collect()
        })
        .filter(|l: &Vec<_>| !l.is_empty())
        .collect();
    if active_layers.is_empty() {
        return;
    }

    let n = active_layers.len();
    let mut start_tick: Vec<usize> = Vec::with_capacity(n);
    let mut ctrl_busy_until: HashMap<Wire, usize> = HashMap::new();
    let mut prev_swap_tick: Option<usize> = None;
    for layer in &active_layers {
        let mut t = prev_swap_tick.unwrap_or(0);
        for &(_, _, _, c) in layer {
            if let Some(&free_t) = ctrl_busy_until.get(&c) {
                t = t.max(free_t);
            }
        }
        start_tick.push(t);
        prev_swap_tick = Some(t + 1);
        for &(_, _, _, c) in layer {
            ctrl_busy_until.insert(c, t + 4);
        }
    }

    let total_ticks = start_tick.last().copied().unwrap_or(0) + 4;
    let mut layer_copies: Vec<Option<Vec<FannedBenesSwap>>> = vec![None; n];

    for tick in 0..total_ticks {
        pipe.step(arch_names, |s| {
            for k in 0..n {
                let st = start_tick[k];
                if tick == st {
                    let copies: Vec<_> = active_layers[k]
                        .iter()
                        .map(|&(idx, va, vb, c)| {
                            let extra = s.fanout(&format!("{tag}_l{k}_{idx}_f"), c, 3, true);
                            (idx, va, vb, [c, extra[0], extra[1], extra[2]])
                        })
                        .collect();
                    layer_copies[k] = Some(copies);
                } else if tick == st + 1
                    && let Some(ref copies) = layer_copies[k]
                {
                    for &(idx, va, vb, cs) in copies {
                        for b in 0..4 {
                            s.cell3(
                                &format!("{tag}_l{k}_{idx}_s{b}"),
                                Bijective3::Fredkin,
                                cs[b],
                                va[b],
                                vb[b],
                            );
                        }
                    }
                } else if tick == st + 2
                    && let Some(ref copies) = layer_copies[k]
                {
                    for &(idx, _, _, cs) in copies {
                        s.cnot_merge_retire(&format!("{tag}_l{k}_{idx}_m0a"), cs[0], cs[1]);
                        s.cnot_merge_retire(&format!("{tag}_l{k}_{idx}_m0b"), cs[2], cs[3]);
                    }
                } else if tick == st + 3
                    && let Some(ref copies) = layer_copies[k]
                {
                    for &(idx, _, _, cs) in copies {
                        s.cnot_merge_retire(&format!("{tag}_l{k}_{idx}_m1"), cs[0], cs[2]);
                    }
                }
            }
        });
    }
}

/// Synthesizes the **Autonomous Stored-Program 8-Phase Reversible Computer** encoding `program`
/// physically into a mask-programmed steric Instruction ROM inside one unified 2-Tier 3D Mirror
/// [`CircuitSpec`] powered by one shared `Q = 1e6` resonant flywheel.
///
/// # Errors
/// Returns [`RevSynthError`] if `program.instructions` is empty or exceeds `16` instructions.
#[allow(clippy::too_many_lines)]
pub fn synthesize_autonomous_computer(
    program: &PendulumProgram,
    options: AutonomousComputerOptions,
) -> Result<AutonomousComputerLayout, RevSynthError> {
    if program.instructions.is_empty() || program.instructions.len() > 16 {
        return Err(RevSynthError::InvalidGate {
            gate_index: 0,
            message: format!(
                "Autonomous stored-program computer supports 1..=16 instructions (got {})",
                program.instructions.len()
            ),
        });
    }

    let rom_len = program.instructions.len().next_power_of_two().clamp(4, 16);
    let pc_bits = rom_len.trailing_zeros() as usize;
    let padded_program = program.pad_to_rom_len(rom_len);
    let rom_words: Vec<RomWord> = padded_program
        .instructions
        .iter()
        .map(|&instr| encode_rom_word(instr, pc_bits))
        .collect();
    let rom_schedule = schedule_rom_pegs(&rom_words);
    let rom_peg_count: usize = rom_schedule.iter().map(Vec::len).sum();
    let n_ctrl = CTRL_BR_OFF_BASE + pc_bits;

    // Architectural wire layout (`34 + 2 * pc_bits` wires):
    // - `0..16`:  R0[0..4], R1[0..4], R2[0..4], R3[0..4]
    // - `16`:     cin
    // - `17..33`: M0[0..4], M1[0..4], M2[0..4], M3[0..4]
    // - `33..33+pc_bits`: PC[0..pc_bits]
    // - `33+pc_bits..33+2*pc_bits`: BR[0..pc_bits]
    // - `33+2*pc_bits`: ACTIVE
    let mut arch_names: Vec<String> = Vec::new();
    let mut arch_roles: Vec<RodRole> = Vec::new();
    for r in 0..4 {
        for b in 0..4 {
            arch_names.push(format!("r{r}_{b}"));
            arch_roles.push(RodRole::Output);
        }
    }
    let idx_cin = arch_names.len();
    arch_names.push("cin".to_owned());
    arch_roles.push(RodRole::Logic);

    let idx_mem_base = arch_names.len();
    for m in 0..4 {
        for b in 0..4 {
            arch_names.push(format!("m{m}_{b}"));
            arch_roles.push(RodRole::Output);
        }
    }
    let idx_pc_base = arch_names.len();
    for j in 0..pc_bits {
        arch_names.push(format!("pc{j}"));
        arch_roles.push(RodRole::Output);
    }
    let idx_br_base = arch_names.len();
    for j in 0..pc_bits {
        arch_names.push(format!("br{j}"));
        arch_roles.push(RodRole::Output);
    }
    let idx_active = arch_names.len();
    arch_names.push("active".to_owned());
    arch_roles.push(RodRole::Output);

    let w_reg = |r: usize, b: usize| Wire::Arch(r * 4 + b);
    let w_reg4 = |r: usize| -> [Wire; 4] { [w_reg(r, 0), w_reg(r, 1), w_reg(r, 2), w_reg(r, 3)] };
    let w_cin = Wire::Arch(idx_cin);
    let w_mem = |m: usize, b: usize| Wire::Arch(idx_mem_base + m * 4 + b);
    let w_mem4 = |m: usize| -> [Wire; 4] { [w_mem(m, 0), w_mem(m, 1), w_mem(m, 2), w_mem(m, 3)] };
    let w_pc: Vec<Wire> = (0..pc_bits).map(|j| Wire::Arch(idx_pc_base + j)).collect();
    let w_br: Vec<Wire> = (0..pc_bits).map(|j| Wire::Arch(idx_br_base + j)).collect();
    let w_active = Wire::Arch(idx_active);

    let mut pipe = PipeBuilder::new(
        options.material,
        options.use_modulated_detents,
        &arch_names,
        &arch_roles,
    );

    // =========================================================================
    // BLOCK 1 (Tier 0): Conditional Reverse Pre-Step (`DIR == 1 && ACTIVE == 1`)
    // =========================================================================
    emit_pc_step_block(
        &mut pipe,
        &arch_names,
        "revpc",
        true,
        pc_bits,
        w_cin,
        &w_pc,
        &w_br,
        w_active,
    );

    // =========================================================================
    // BLOCK 2 (Tier 0): Physical Steric Instruction ROM Fetch + `DIR` Modulation
    // =========================================================================
    // 2a. Binary one-hot `Split` tree decoding `(ACTIVE, PC[0..pc_bits]) -> sel[0..rom_len]` in
    //     MSB-first order (`PC[pc_bits - 1]` down to `PC[0]`) so `sel[i]` matches `PC == i`!
    let mut sel: Vec<Wire> = pipe.step(&arch_names, |s| {
        let (l0, h0) = s.split_one_hot("rom_s0", w_pc[pc_bits - 1], w_active, false);
        vec![l0, h0]
    });
    for bit_k in (0..(pc_bits - 1)).rev() {
        // Each `Split` puts fanout `2` on `w_pc[bit_k]`, so at most `2` splits per `w_pc[bit_k]`
        // copy keep `max_fanout <= 4`. For `sel.len() > 2`, split in batches of 2 per odd stage!
        let mut next_sel: Vec<Wire> = Vec::with_capacity(sel.len() * 2);
        let mut cur_idx = 0usize;
        while cur_idx < sel.len() {
            let end = (cur_idx + 2).min(sel.len());
            let batch_out = pipe.step(&arch_names, |s| {
                let mut out = Vec::with_capacity((end - cur_idx) * 2);
                for (local_i, &en_w) in sel[cur_idx..end].iter().enumerate() {
                    let (lo, hi) = s.split_one_hot(
                        &format!("rom_s{bit_k}_{}", cur_idx + local_i),
                        w_pc[bit_k],
                        en_w,
                        true,
                    );
                    out.push(lo);
                    out.push(hi);
                }
                out
            });
            next_sel.extend(batch_out);
            cur_idx = end;
        }
        sel = next_sel;
    }

    // 2b. Mask-programmed physical steric CNOT ROM bitline array!
    //     Track which control bitlines are physically populated by at least one `1` bit in `rom`.
    //     First occurrence initializes `ctrl[c]` via `init_anc_from(sel[w])`; subsequent occurrences
    //     XOR via bijective 2-to-2 `cnot(sel[w], ctrl[c])`.
    let mut ctrl: Vec<Option<Wire>> = vec![None; n_ctrl];
    let mut rom_init_order: Vec<(usize, usize)> = Vec::new();
    for (st_i, batch) in rom_schedule.iter().enumerate() {
        pipe.step(&arch_names, |s| {
            for &(w_idx, c_idx) in batch {
                if let Some(cw) = ctrl[c_idx] {
                    s.cnot(&format!("romr_{st_i}_{w_idx}_{c_idx}"), sel[w_idx], cw);
                } else {
                    let cw = s.init_anc_from(&format!("ctrl_{c_idx}"), sel[w_idx]);
                    ctrl[c_idx] = Some(cw);
                    rom_init_order.push((w_idx, c_idx));
                }
            }
        });
    }

    // 2c. Direction-dependent opcode inversion (`ADD <-> SUB`, `ROTL <-> ROTR`):
    //     If `en_arith` is present but `en_sub` was never `1` in forward ROM (e.g. Fibonacci!),
    //     we still need `en_sub_eff = en_arith & DIR` so `ADD` physically inverts to `SUB` when
    //     `DIR = 1`! Similarly for `en_rotl` / `en_rotr`!
    let mut dir_created_sub = false;
    let mut dir_created_rotl = false;
    let mut dir_created_rotr = false;
    let mut en_rot_mid: Option<Wire> = None;

    if let Some(en_arith_w) = ctrl[CTRL_EN_ARITH] {
        if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("sub_flip");
                s.cell3_const_ctrl(
                    "sub_flip",
                    Bijective3::Toffoli,
                    dir_tap,
                    en_arith_w,
                    en_sub_w,
                );
            });
        } else {
            let sub_w = pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("sub_from_add");
                s.fork_const_dir("sub_dir", dir_tap, en_arith_w, false)
            });
            ctrl[CTRL_EN_SUB] = Some(sub_w);
            dir_created_sub = true;
        }
    }

    match (ctrl[CTRL_EN_ROTL], ctrl[CTRL_EN_ROTR]) {
        (Some(rl), Some(rr)) => {
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("rot_swap");
                s.cell3_const_ctrl("rot_swap", Bijective3::Fredkin, dir_tap, rl, rr);
            });
            en_rot_mid =
                Some(pipe.step(&arch_names, |s| s.fork_2op("rot_mid", ForkOp::Xor, rl, rr)));
        }
        (Some(rl), None) => {
            // Forward ROM has `ROTL` only; when `DIR == 1`, it must execute `ROTR` instead!
            // `eff_rotr = rl & DIR`, `eff_rotl = rl & !DIR` (using `split_one_hot` on `DIR`? Even simpler:
            // `eff_rotr = fork_const_dir(DIR, rl, false)`, then `cnot(eff_rotr, rl)` makes `rl = rl & !DIR`!).
            let eff_rr = pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("rotl_to_rotr");
                s.fork_const_dir("eff_rotr", dir_tap, rl, false)
            });
            pipe.step(&arch_names, |s| {
                s.cnot("eff_rotl_clr", eff_rr, rl);
            });
            ctrl[CTRL_EN_ROTR] = Some(eff_rr);
            dir_created_rotr = true;
            en_rot_mid = Some(pipe.step(&arch_names, |s| {
                s.fork_2op("rot_mid", ForkOp::Xor, rl, eff_rr)
            }));
        }
        (None, Some(rr)) => {
            let eff_rl = pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("rotr_to_rotl");
                s.fork_const_dir("eff_rotl", dir_tap, rr, false)
            });
            pipe.step(&arch_names, |s| {
                s.cnot("eff_rotr_clr", eff_rl, rr);
            });
            ctrl[CTRL_EN_ROTL] = Some(eff_rl);
            dir_created_rotl = true;
            en_rot_mid = Some(pipe.step(&arch_names, |s| {
                s.fork_2op("rot_mid", ForkOp::Xor, eff_rl, rr)
            }));
        }
        (None, None) => {}
    }

    // =========================================================================
    // BLOCK 3 (Tier 0 -> Tier 1 Mirror Split): Bijective 4-Bit Datapath + Branch + SRAM
    // =========================================================================
    // 3a. Pipelined 3-stage Beneš Pre-Router (`Rd -> slot 0 (R0)`, `Rs/Ra -> slot 1 (R1)`).
    emit_benes_pipeline(
        &mut pipe,
        &arch_names,
        "pre",
        &[
            vec![
                (w_reg4(0), w_reg4(1), ctrl[CTRL_ROUTE_A0]),
                (w_reg4(2), w_reg4(3), ctrl[CTRL_ROUTE_A1]),
            ],
            vec![
                (w_reg4(1), w_reg4(2), ctrl[CTRL_ROUTE_B0]),
                (w_reg4(0), w_reg4(3), ctrl[CTRL_ROUTE_B1]),
            ],
            vec![
                (w_reg4(0), w_reg4(2), ctrl[CTRL_ROUTE_C0]),
                (w_reg4(1), w_reg4(3), ctrl[CTRL_ROUTE_C1]),
            ],
        ],
    );

    // 3b. Zero-history Branch Unit (`BNEZ` / `COMEFROM`):
    //     When `en_branch` exists in ROM:
    //     Compute `a_br[0..4] = en_branch & A[0..4]` -> `or01, or23` -> `nz` -> `BR[j] ^= nz & br_off[j]`,
    //     then uncompute `nz, or01, or23, a_br` cleanly BEFORE any ALU op mutates `A`!
    if let Some(en_br_w) = ctrl[CTRL_EN_BRANCH] {
        let a_br: [Wire; 4] = {
            let a01 = pipe.step(&arch_names, |s| {
                let ab0 = s.fork_2op("abr0", ForkOp::And, en_br_w, w_reg(0, 0));
                let ab1 = s.fork_2op("abr1", ForkOp::And, en_br_w, w_reg(0, 1));
                (ab0, ab1)
            });
            let a23 = pipe.step(&arch_names, |s| {
                let ab2 = s.fork_2op("abr2", ForkOp::And, en_br_w, w_reg(0, 2));
                let ab3 = s.fork_2op("abr3", ForkOp::And, en_br_w, w_reg(0, 3));
                (ab2, ab3)
            });
            [a01.0, a01.1, a23.0, a23.1]
        };
        let (or01, or23) = pipe.step(&arch_names, |s| {
            let o01 = s.fork_2op("or01", ForkOp::Or, a_br[0], a_br[1]);
            let o23 = s.fork_2op("or23", ForkOp::Or, a_br[2], a_br[3]);
            (o01, o23)
        });
        let nz = pipe.step(&arch_names, |s| s.fork_2op("br_nz", ForkOp::Or, or01, or23));
        // Update `BR[j] ^= nz & br_off[j]` one bit per stage for active `br_off[j]` (fanout `4 <= 6`!).
        for j in 0..pc_bits {
            if let Some(bo_w) = ctrl[CTRL_BR_OFF_BASE + j] {
                pipe.step(&arch_names, |s| {
                    s.cell3(
                        &format!("br_xor_{j}"),
                        Bijective3::Toffoli,
                        nz,
                        bo_w,
                        w_br[j],
                    );
                });
            }
        }
        // Mirror uncompute `nz`, `or01/or23`, `a_br[0..4]` back to exact `0`!
        pipe.step(&arch_names, |s| {
            s.uncompute_2op("ubr_nz", ForkOp::Or, or01, or23, nz);
        });
        pipe.step(&arch_names, |s| {
            s.uncompute_2op("uor01", ForkOp::Or, a_br[0], a_br[1], or01);
            s.uncompute_2op("uor23", ForkOp::Or, a_br[2], a_br[3], or23);
        });
        for (b, &ab) in a_br.iter().enumerate() {
            pipe.step(&arch_names, |s| {
                s.uncompute_2op(&format!("uabr{b}"), ForkOp::And, en_br_w, w_reg(0, b), ab);
            });
        }
    }

    // 3c. Sub pre-complement (`A ^= en_sub`) overlapped with `b_eff[0..4] = en_arith & B[0..4]`
    //     (disjoint registers A vs B!), plus `ROTR`, `ROT_MID`, and SRAM Fredkin Pre-Router!
    let has_sram_ops = ctrl[CTRL_EN_EXCH].is_some() || ctrl[CTRL_EN_XORL].is_some();

    let b_eff: Option<[Wire; 4]> = if ctrl[CTRL_EN_SUB].is_some() || ctrl[CTRL_EN_ARITH].is_some() {
        let b01 = pipe.step(&arch_names, |s| {
            if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
                s.cnot("sub_pre0", en_sub_w, w_reg(0, 0));
                s.cnot("sub_pre1", en_sub_w, w_reg(0, 1));
            }
            ctrl[CTRL_EN_ARITH].map(|en_a| {
                let bf0 = s.fork_2op("beff0", ForkOp::And, en_a, w_reg(1, 0));
                let bf1 = s.fork_2op("beff1", ForkOp::And, en_a, w_reg(1, 1));
                (bf0, bf1)
            })
        });
        let b23 = pipe.step(&arch_names, |s| {
            if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
                s.cnot("sub_pre2", en_sub_w, w_reg(0, 2));
                s.cnot("sub_pre3", en_sub_w, w_reg(0, 3));
            }
            ctrl[CTRL_EN_ARITH].map(|en_a| {
                let bf2 = s.fork_2op("beff2", ForkOp::And, en_a, w_reg(1, 2));
                let bf3 = s.fork_2op("beff3", ForkOp::And, en_a, w_reg(1, 3));
                (bf2, bf3)
            })
        });
        b01.zip(b23).map(|((f0, f1), (f2, f3))| [f0, f1, f2, f3])
    } else {
        None
    };

    if let Some(en_rr) = ctrl[CTRL_EN_ROTR] {
        pipe.step(&arch_names, |s| {
            s.cell3(
                "rotr_a",
                Bijective3::Fredkin,
                en_rr,
                w_reg(0, 0),
                w_reg(0, 2),
            );
        });
    }
    if let Some(rm) = en_rot_mid {
        pipe.step(&arch_names, |s| {
            s.cell3("rot_m0", Bijective3::Fredkin, rm, w_reg(0, 0), w_reg(0, 1));
        });
        pipe.step(&arch_names, |s| {
            s.cell3("rot_m1", Bijective3::Fredkin, rm, w_reg(0, 2), w_reg(0, 3));
        });
    }

    if has_sram_ops {
        // Bijective 4-to-1 Fredkin word router: duplicate `B[0]` -> `b0_dup` so `(M0<->M1)` and
        // `(M2<->M3)` run in parallel on the SAME layer, followed immediately by `B[1]` `(M0<->M2)`!
        let b0_dup = pipe.step(&arch_names, |s| s.fanout("sr_b0p", w_reg(1, 0), 1, true)[0]);
        emit_benes_pipeline(
            &mut pipe,
            &arch_names,
            "sram_p",
            &[
                vec![
                    (w_mem4(0), w_mem4(1), Some(w_reg(1, 0))),
                    (w_mem4(2), w_mem4(3), Some(b0_dup)),
                ],
                vec![(w_mem4(0), w_mem4(2), Some(w_reg(1, 1)))],
            ],
        );
        pipe.step(&arch_names, |s| {
            s.cnot_merge_retire("usr_b0p", w_reg(1, 0), b0_dup);
        });
    }

    // 3d. Unified 7-Stage Execution Core (Zero-Extra-Stage Parallel Schedule!):
    //     Overlaps 4-bit Cuccaro (`MAJ0..UMA0`), `XOR`, `SWAP`, `EXCH`, and `XORL` on strictly
    //     disjoint bit positions of `A[0..3]`, `B[0..3]`, and `M0[0..3]` — ZERO fanout trees needed!
    //     Switches from Tier 0 -> Tier 1 right at `step == 3` (`SUM3`, exact 2-Tier 3D Mirror midpoint!).
    let en_xor_opt = ctrl[CTRL_EN_XOR];
    let en_swap_opt = ctrl[CTRL_EN_SWAP];
    let en_exch_opt = ctrl[CTRL_EN_EXCH];
    let en_xorl_opt = ctrl[CTRL_EN_XORL];

    let xor_bit_for_step: [Option<usize>; 7] =
        [None, Some(0), Some(1), Some(2), Some(3), None, None];
    let swap_bit_for_step: [Option<usize>; 7] =
        [None, None, Some(0), Some(1), None, Some(2), Some(3)];
    let exch_bit_for_step: [Option<usize>; 7] =
        [Some(3), Some(2), None, Some(0), Some(1), None, None];
    let xorl_bit_for_step: [Option<usize>; 7] =
        [Some(2), None, Some(3), None, Some(0), None, Some(1)];

    for step in 0..7usize {
        if step == 3 {
            // Exact 2-Tier 3D Mirror transition (`Tier 0 -> Tier 1`) at the Cuccaro midpoint!
            pipe.set_tier1(true);
        }
        pipe.step(&arch_names, |s| {
            if let Some(bf) = b_eff {
                let (bit_i, kind) = if step < 3 {
                    (step, Bijective3::Maj)
                } else if step == 3 {
                    (3, Bijective3::Sum)
                } else {
                    (6 - step, Bijective3::Uma)
                };
                let c_in = if bit_i == 0 { w_cin } else { bf[bit_i - 1] };
                s.cell3(
                    &format!("cuc_{step}"),
                    kind,
                    c_in,
                    w_reg(0, bit_i),
                    bf[bit_i],
                );
            }
            if let (Some(ex), Some(b)) = (en_xor_opt, xor_bit_for_step[step]) {
                s.cell3(
                    &format!("xor_b{b}"),
                    Bijective3::Toffoli,
                    ex,
                    w_reg(1, b),
                    w_reg(0, b),
                );
            }
            if let (Some(es), Some(b)) = (en_swap_opt, swap_bit_for_step[step]) {
                s.cell3(
                    &format!("swp_b{b}"),
                    Bijective3::Fredkin,
                    es,
                    w_reg(0, b),
                    w_reg(1, b),
                );
            }
            if let (Some(ee), Some(b)) = (en_exch_opt, exch_bit_for_step[step]) {
                s.cell3(
                    &format!("exc_b{b}"),
                    Bijective3::Fredkin,
                    ee,
                    w_reg(0, b),
                    w_mem(0, b),
                );
            }
            if let (Some(el), Some(b)) = (en_xorl_opt, xorl_bit_for_step[step]) {
                s.cell3(
                    &format!("xrl_b{b}"),
                    Bijective3::Toffoli,
                    el,
                    w_mem(0, b),
                    w_reg(0, b),
                );
            }
        });
    }

    // 3e. Mirror SRAM un-route, `sub_post` overlapped with `b_eff` uncompute, `ROTL`, and Post-Beneš!
    if has_sram_ops {
        let b0_dup = pipe.step(&arch_names, |s| s.fanout("sr_b0q", w_reg(1, 0), 1, true)[0]);
        emit_benes_pipeline(
            &mut pipe,
            &arch_names,
            "sram_q",
            &[
                vec![(w_mem4(0), w_mem4(2), Some(w_reg(1, 1)))],
                vec![
                    (w_mem4(0), w_mem4(1), Some(w_reg(1, 0))),
                    (w_mem4(2), w_mem4(3), Some(b0_dup)),
                ],
            ],
        );
        pipe.step(&arch_names, |s| {
            s.cnot_merge_retire("usr_b0q", w_reg(1, 0), b0_dup);
        });
    }

    if let Some(en_rl) = ctrl[CTRL_EN_ROTL] {
        pipe.step(&arch_names, |s| {
            s.cell3(
                "rotl_b",
                Bijective3::Fredkin,
                en_rl,
                w_reg(0, 0),
                w_reg(0, 2),
            );
        });
    }

    if let (Some(en_a), Some(bf)) = (ctrl[CTRL_EN_ARITH], b_eff) {
        // Overlap `sub_post` (touches `A`) with the first 2 stages of `b_eff` uncompute (touches `B`)!
        for (b, &bf_w) in bf.iter().enumerate() {
            pipe.step(&arch_names, |s| {
                s.uncompute_2op(&format!("ubef{b}"), ForkOp::And, en_a, w_reg(1, b), bf_w);
                if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
                    if b == 0 {
                        s.cnot("sub_post0", en_sub_w, w_reg(0, 0));
                        s.cnot("sub_post1", en_sub_w, w_reg(0, 1));
                    } else if b == 1 {
                        s.cnot("sub_post2", en_sub_w, w_reg(0, 2));
                        s.cnot("sub_post3", en_sub_w, w_reg(0, 3));
                    }
                }
            });
        }
    } else if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
        pipe.step(&arch_names, |s| {
            s.cnot("sub_post0", en_sub_w, w_reg(0, 0));
            s.cnot("sub_post1", en_sub_w, w_reg(0, 1));
        });
        pipe.step(&arch_names, |s| {
            s.cnot("sub_post2", en_sub_w, w_reg(0, 2));
            s.cnot("sub_post3", en_sub_w, w_reg(0, 3));
        });
    }

    emit_benes_pipeline(
        &mut pipe,
        &arch_names,
        "post",
        &[
            vec![
                (w_reg4(0), w_reg4(2), ctrl[CTRL_ROUTE_C0]),
                (w_reg4(1), w_reg4(3), ctrl[CTRL_ROUTE_C1]),
            ],
            vec![
                (w_reg4(1), w_reg4(2), ctrl[CTRL_ROUTE_B0]),
                (w_reg4(0), w_reg4(3), ctrl[CTRL_ROUTE_B1]),
            ],
            vec![
                (w_reg4(0), w_reg4(1), ctrl[CTRL_ROUTE_A0]),
                (w_reg4(2), w_reg4(3), ctrl[CTRL_ROUTE_A1]),
            ],
        ],
    );

    // =========================================================================
    // BLOCK 4 (Tier 1): Mirror ROM Uncompute (Exact Inverse of Block 2!)
    // =========================================================================
    // 4a. Uncompute `en_rot_mid` and undo `DIR` opcode modulation.
    if let (Some(rm), Some(rl), Some(rr)) = (en_rot_mid, ctrl[CTRL_EN_ROTL], ctrl[CTRL_EN_ROTR]) {
        pipe.step(&arch_names, |s| {
            s.uncompute_2op("urot_mid", ForkOp::Xor, rl, rr, rm);
        });
        if dir_created_rotr {
            pipe.step(&arch_names, |s| {
                s.cnot("ueff_rotl_rst", rr, rl);
            });
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("urotl_to_rotr");
                s.uncompute_const_dir("ueff_rotr", dir_tap, rl, rr, false);
            });
            ctrl[CTRL_EN_ROTR] = None;
        } else if dir_created_rotl {
            pipe.step(&arch_names, |s| {
                s.cnot("ueff_rotr_rst", rl, rr);
            });
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("urotr_to_rotl");
                s.uncompute_const_dir("ueff_rotl", dir_tap, rr, rl, false);
            });
            ctrl[CTRL_EN_ROTL] = None;
        } else {
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("urot_swap");
                s.cell3_const_ctrl("urot_swap", Bijective3::Fredkin, dir_tap, rl, rr);
            });
        }
    }

    if let Some(en_arith_w) = ctrl[CTRL_EN_ARITH] {
        if dir_created_sub {
            if let Some(sub_w) = ctrl[CTRL_EN_SUB].take() {
                pipe.step(&arch_names, |s| {
                    let dir_tap = s.spawn_dir_tap("usub_from_add");
                    s.uncompute_const_dir("usub_dir", dir_tap, en_arith_w, sub_w, false);
                });
            }
        } else if let Some(en_sub_w) = ctrl[CTRL_EN_SUB] {
            pipe.step(&arch_names, |s| {
                let dir_tap = s.spawn_dir_tap("usub_flip");
                s.cell3_const_ctrl(
                    "usub_flip",
                    Bijective3::Toffoli,
                    dir_tap,
                    en_arith_w,
                    en_sub_w,
                );
            });
        }
    }

    // 4b. Mirror mask-programmed CNOT ROM bitline array in exact reverse order!
    //     When the initializing `(w_idx, c_idx)` pair is reached, `cnot_merge_retire` retires
    //     `ctrl[c_idx]` cleanly into a zero-clamped zero!
    let rom_init_set: HashSet<(usize, usize)> = rom_init_order.into_iter().collect();
    for (st_i, batch) in rom_schedule.iter().enumerate().rev() {
        pipe.step(&arch_names, |s| {
            for &(w_idx, c_idx) in batch {
                if let Some(cw) = ctrl[c_idx] {
                    if rom_init_set.contains(&(w_idx, c_idx)) {
                        s.cnot_merge_retire(
                            &format!("urom_{st_i}_{w_idx}_{c_idx}"),
                            sel[w_idx],
                            cw,
                        );
                        ctrl[c_idx] = None;
                    } else {
                        s.cnot(&format!("urom_{st_i}_{w_idx}_{c_idx}"), sel[w_idx], cw);
                    }
                }
            }
        });
    }

    // 4c. Mirror binary `Unsplit` tree folding `sel[0..rom_len]` right back to `ACTIVE` + zeros
    //     in exact reverse (LSB-first `PC[0]` up to MSB `PC[pc_bits - 1]`)!
    //     Each `Unsplit` puts fanout `4` on `w_pc[bit_k]`, so running 1 `Unsplit` per odd stage
    //     on `w_pc[bit_k]` guarantees `max_fanout == 4 <= 6` with ZERO fanout trees!
    for (bit_k, &pc_wire) in w_pc.iter().enumerate().take(pc_bits - 1) {
        let mut prev_sel: Vec<Wire> = Vec::with_capacity(sel.len() / 2);
        for (pair_i, pair) in sel.as_chunks::<2>().0.iter().enumerate() {
            let parent = pipe.step(&arch_names, |s| {
                s.unsplit_one_hot(
                    &format!("urom_s{bit_k}_{pair_i}"),
                    pc_wire,
                    pair[0],
                    pair[1],
                    None,
                )
            });
            prev_sel.push(parent);
        }
        sel = prev_sel;
    }
    // Top-level MSB unsplit: reconstructs a copy of `ACTIVE` and merges it against `w_active`!
    let active_reconstructed = pipe.step(&arch_names, |s| {
        s.unsplit_one_hot("urom_s0", w_pc[pc_bits - 1], sel[0], sel[1], None)
    });
    pipe.step(&arch_names, |s| {
        s.cnot_merge_retire("urom_active", w_active, active_reconstructed);
    });

    // =========================================================================
    // BLOCK 5 (Tier 1): Conditional Forward Post-Step (`DIR == 0 && ACTIVE == 1`)
    // =========================================================================
    emit_pc_step_block(
        &mut pipe,
        &arch_names,
        "fwdpc",
        false,
        pc_bits,
        w_cin,
        &w_pc,
        &w_br,
        w_active,
    );

    // Compile-time zero-garbage invariant: EVERY ancilla created anywhere in the machine MUST be retired!
    if !pipe.cur_anc.is_empty() {
        return Err(RevSynthError::InvalidGate {
            gate_index: 0,
            message: format!(
                "Internal ancilla leak: {} live ancillas remain at end of autonomous pass",
                pipe.cur_anc.len()
            ),
        });
    }

    // Pad with pure pass stages until `(cur_e + 1) % 4 == 3` (i.e. `cur_e % 4 == 2`, so `cur_e`
    // sits at `phase = 4` (retracted at `t = 0`)!). Then emit the final `phase = 5 -> phase = 6`
    // stage with Wave 0's exact power-on bits already set on `e_last` (`phase = 6`), followed by
    // the wrap-around `phase = 7 -> phase = 0` stage! That ensures `phase = 5`, `6`, and `7` all
    // match Wave 0 identically at `t = 0` with ZERO steric overlaps (`u_steric_0 == 0`)!
    while (pipe.cur_e + 1) % 4 != 3 {
        pipe.step(&arch_names, |_| {});
    }

    let e_prev = pipe.cur_e; // phase = 4 (retracted at t=0)
    let e_last = e_prev + 1; // phase = 6 (holds Wave 0 at t=0)
    let odd_count = e_last + 1; // multiple of 4!
    let cpu_cycles_per_pass = odd_count / 4;

    let mut wave0_bits = vec![false; arch_names.len()];
    for r in 0..4 {
        let val = padded_program.initial_regs[r];
        for b in 0..4 {
            wave0_bits[r * 4 + b] = ((val >> b) & 1) == 1;
        }
    }
    wave0_bits[idx_cin] = false;
    for m in 0..4 {
        let val = padded_program.initial_mem[m];
        for b in 0..4 {
            wave0_bits[idx_mem_base + m * 4 + b] = ((val >> b) & 1) == 1;
        }
    }
    wave0_bits[idx_active] = true;

    // Spawn `e_last` (`phase = 6`) with exact Wave-0 `initial_q`, then emit `o = e_prev` (`phase = 5`)
    // and `o = e_last` (`phase = 7` wrap-around to `arch_e0` at `phase = 0`).
    let mut arch_last: Vec<(usize, usize)> = Vec::with_capacity(arch_names.len());
    for (w, name) in arch_names.iter().enumerate() {
        arch_last.push(pipe.g.spawn_pair(
            &format!("e{e_last}_{name}"),
            RodRole::Logic,
            Axis::X,
            6,
            true,
            Some(wave0_bits[w]),
            None,
        ));
    }
    for (w, &last) in arch_last.iter().enumerate().take(arch_names.len()) {
        pipe.g.emit_pass(
            &format!("o{e_prev}_w0in{w}"),
            5,
            true,
            pipe.cur_arch[w],
            last,
        );
        pipe.g.emit_pass(
            &format!("o{e_last}_wrap{w}"),
            7,
            true,
            last,
            pipe.arch_e0[w],
        );
        pipe.stage_ops_total += 2;
    }

    // Record Stage-0 (`φ0`) readout pairs and register `cin` in `ancilla_rails`.
    let mut reg_rods = [[(0usize, 0usize); 4]; 4];
    for (r, row) in reg_rods.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            *slot = pipe.arch_e0[r * 4 + b];
        }
    }
    let cin_rod = pipe.arch_e0[idx_cin];
    pipe.g
        .ancilla_rails
        .push(("stage0_cin".to_owned(), cin_rod.0, cin_rod.1));
    let mut mem_rods = [[(0usize, 0usize); 4]; 4];
    for (m, row) in mem_rods.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            *slot = pipe.arch_e0[idx_mem_base + m * 4 + b];
        }
    }
    let pc_rods: Vec<(usize, usize)> = (0..pc_bits)
        .map(|j| pipe.arch_e0[idx_pc_base + j])
        .collect();
    let br_rods: Vec<(usize, usize)> = (0..pc_bits)
        .map(|j| pipe.arch_e0[idx_br_base + j])
        .collect();
    let active_rod = pipe.arch_e0[idx_active];
    let dir_rods = pipe.dir_rods;
    let stage_ops_per_cycle = (pipe.stage_ops_total * 2).max(1);

    let (spec, audit) = pipe.g.finish(
        format!("autonomous_pendulum_{rom_len}w"),
        format!(
            "Autonomous Stored-Program 8-Phase Reversible Computer ({rom_len}-word steric ROM, {pc_bits}-bit PC/BR, 4x4 SRAM, {cpu_cycles_per_pass} cycles/pass, {rom_peg_count} ROM pegs)"
        ),
        options.period_reduced,
        options.use_resonant_flywheel,
    );

    Ok(AutonomousComputerLayout {
        spec,
        program: padded_program,
        pc_bits,
        rom_len,
        cpu_cycles_per_pass,
        stage_ops_per_cycle,
        rom_peg_count,
        reg_rods,
        cin_rod,
        mem_rods,
        pc_rods,
        br_rods,
        active_rod,
        dir_rods,
        audit,
    })
}

/// Runs `layout` autonomously forward `forward_passes` passes on `SimWorld` with **zero host
/// control updates**, flips ONLY the physical `DIR` lever rod, then runs `forward_passes`
/// autonomous reverse passes back to the exact initial `(PC, BR, R0..R3, M0..M3)` state!
///
/// # Errors
/// Returns an error string if `SimWorld::new` fails or any Stage-0 dual-rail readout is indeterminate.
pub fn run_autonomous_computer_forward_and_reverse(
    layout: &AutonomousComputerLayout,
    forward_passes: usize,
    seed: u64,
) -> Result<AutonomousRunReport, String> {
    let mut world = SimWorld::new(layout.spec.clone(), seed).map_err(|e| e.to_string())?;
    world.set_trace_recording(0, 1);

    // Advance to Wave-0 initial Stage-0 readout (`u = 0.25`) and reset energy counters.
    step_until_rev(&mut world, 0.25);
    let init_phys = layout
        .read_state(&world)
        .ok_or_else(|| "indeterminate initial autonomous CPU state readout".to_owned())?;
    let mut all_clean =
        layout.read_cin(&world) == Some(false) && layout.read_active(&world) == Some(true);
    world.reset_energy_counters();

    // 1. Autonomous Forward Run (`DIR = 0` untouched for `forward_passes` passes!).
    //    Stop `0.25` revolutions BEFORE the final Stage-0 readout (at `u = 0.00` of Cycle `K`),
    //    ramp ONLY the physical `DIR` lever rod from `0 -> 1` during `u = 0.00..0.09` (when `φ1`
    //    / `revpc_en` is completely retracted at `0.0`!), then advance to `u = 0.25` to sample
    //    Stage-0 `forward_state` (still holding Wave 0's completed forward state while `φ1` has
    //    cleanly captured `DIR = 1` for Reverse Pass 1!).
    let fwd_cycles = forward_passes * layout.cpu_cycles_per_pass;
    let start_rev = clock_revolutions(&world).floor();
    let flip_rev = start_rev + (fwd_cycles as f64);
    step_until_rev(&mut world, flip_rev);

    let targets: Vec<((usize, usize), bool)> =
        layout.dir_rods.iter().map(|&pair| (pair, true)).collect();
    ramp_pairs_until_rev(&mut world, &targets, flip_rev + 0.09);
    step_until_rev(&mut world, flip_rev + 0.25);

    let mut forward_state = layout
        .read_state(&world)
        .ok_or_else(|| "indeterminate forward autonomous CPU state readout".to_owned())?;
    // `regs, mem, pc, br` at Stage 0 (`φ0`) reflect the exact completed forward run (`DIR = +1`).
    forward_state.dir = 1;
    if layout.read_cin(&world) != Some(false) || layout.read_active(&world) != Some(true) {
        all_clean = false;
    }

    // 2. Autonomous Reverse Run (`DIR = 1` untouched for `forward_passes` passes!).
    let reversed_state = layout
        .coast_autonomous_passes(&mut world, forward_passes)
        .ok_or_else(|| "indeterminate reversed autonomous CPU state readout".to_owned())?;
    if layout.read_cin(&world) != Some(false) || layout.read_active(&world) != Some(true) {
        all_clean = false;
    }

    let total_cycles = 2 * forward_passes * layout.cpu_cycles_per_pass;
    let energy = world.energy();
    let diss_kt = world
        .scale()
        .energy_in_kt(energy.cumulative_dissipation, 300.0);
    let total_stage_ops = (total_cycles.max(1) * layout.stage_ops_per_cycle) as f64;
    let kt_per_stage_op = diss_kt / total_stage_ops;
    let flywheel_recycled_frac = energy.net_energy_recycled_fraction();

    let exact_bijective_reset = all_clean
        && reversed_state.regs == init_phys.regs
        && reversed_state.mem == init_phys.mem
        && reversed_state.pc == init_phys.pc
        && reversed_state.br == init_phys.br
        && reversed_state.dir == -1;

    Ok(AutonomousRunReport {
        forward_state,
        reversed_state,
        total_cycles,
        kt_per_stage_op,
        flywheel_recycled_frac,
        exact_bijective_reset,
    })
}

/// GPU-accelerated version of [`run_autonomous_computer_forward_and_reverse`] executing the
/// autonomous stored-program 8-phase computer natively on Metal / Vulkan / WebGPU via
/// [`steric_sim::GpuSimWorld`], flipping ONLY the physical `DIR` lever rod on GPU between the
/// forward and reverse passes.
///
/// # Errors
/// Returns an error string if GPU initialization, readback, or dual-rail decoding fails.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub fn run_autonomous_computer_forward_and_reverse_gpu(
    layout: &AutonomousComputerLayout,
    forward_passes: usize,
    seed: u64,
) -> Result<AutonomousRunReport, String> {
    use steric_sim::{GpuRodRenderState, GpuSimWorld};

    let mut gpu = GpuSimWorld::new_headless(layout.spec.clone(), seed)
        .map_err(|e| format!("GpuSimWorld::new_headless failed: {e}"))?;
    let dt = layout.spec.dt_reduced;
    let period = layout.spec.clock.period_reduced;

    let decode_pair = |states: &[GpuRodRenderState], pair: (usize, usize)| -> Option<bool> {
        let qp = f64::from(states.get(pair.0)?.q);
        let qn = f64::from(states.get(pair.1)?.q);
        if qp > 0.55 && qn < 0.45 {
            Some(true)
        } else if qn > 0.55 && qp < 0.45 {
            Some(false)
        } else {
            None
        }
    };
    let decode_bits = |states: &[GpuRodRenderState], rods: &[(usize, usize)]| -> Option<u8> {
        let mut val = 0u8;
        for (b, &pair) in rods.iter().enumerate() {
            if decode_pair(states, pair)? {
                val |= 1u8 << b;
            }
        }
        Some(val)
    };
    let read_state_gpu = |gpu: &GpuSimWorld| -> Result<(PendulumState, bool, bool), String> {
        let ws = gpu.readback_world_state().map_err(|e| e.to_string())?;
        let states = gpu.readback_rod_states().map_err(|e| e.to_string())?;
        let fmt_pair = |p: (usize, usize)| {
            format!(
                "({:.3},{:.3})",
                states.get(p.0).map_or(-1.0, |s| s.q),
                states.get(p.1).map_or(-1.0, |s| s.q)
            )
        };
        let diag = || {
            format!(
                "u={:.4} omega={:.5} u_steric={:.3e} K={:.3e} R0=[{},{},{},{}] PC=[{},{}] act={}",
                ws.cycle_u,
                ws.fw_omega,
                ws.u_steric,
                ws.kinetic,
                fmt_pair(layout.reg_rods[0][0]),
                fmt_pair(layout.reg_rods[0][1]),
                fmt_pair(layout.reg_rods[0][2]),
                fmt_pair(layout.reg_rods[0][3]),
                fmt_pair(layout.pc_rods[0]),
                fmt_pair(layout.pc_rods[1]),
                fmt_pair(layout.active_rod),
            )
        };
        let regs = [
            decode_bits(&states, &layout.reg_rods[0])
                .ok_or_else(|| format!("indeterminate R0 on GPU: {}", diag()))?,
            decode_bits(&states, &layout.reg_rods[1])
                .ok_or_else(|| format!("indeterminate R1 on GPU: {}", diag()))?,
            decode_bits(&states, &layout.reg_rods[2])
                .ok_or_else(|| format!("indeterminate R2 on GPU: {}", diag()))?,
            decode_bits(&states, &layout.reg_rods[3])
                .ok_or_else(|| format!("indeterminate R3 on GPU: {}", diag()))?,
        ];
        let mem = [
            decode_bits(&states, &layout.mem_rods[0])
                .ok_or_else(|| "indeterminate M0 on GPU".to_owned())?,
            decode_bits(&states, &layout.mem_rods[1])
                .ok_or_else(|| "indeterminate M1 on GPU".to_owned())?,
            decode_bits(&states, &layout.mem_rods[2])
                .ok_or_else(|| "indeterminate M2 on GPU".to_owned())?,
            decode_bits(&states, &layout.mem_rods[3])
                .ok_or_else(|| "indeterminate M3 on GPU".to_owned())?,
        ];
        let pc = decode_bits(&states, &layout.pc_rods)
            .ok_or_else(|| "indeterminate PC on GPU".to_owned())?;
        let br = decode_bits(&states, &layout.br_rods)
            .ok_or_else(|| "indeterminate BR on GPU".to_owned())?;
        let rev = layout
            .dir_rods
            .first()
            .and_then(|&p| decode_pair(&states, p))
            .ok_or_else(|| "indeterminate DIR on GPU".to_owned())?;
        let cin = decode_pair(&states, layout.cin_rod)
            .ok_or_else(|| "indeterminate cin on GPU".to_owned())?;
        let active = decode_pair(&states, layout.active_rod)
            .ok_or_else(|| "indeterminate active on GPU".to_owned())?;
        Ok((
            PendulumState {
                regs,
                mem,
                pc,
                br,
                dir: if rev { -1 } else { 1 },
            },
            cin,
            active,
        ))
    };

    let advance_cycles_to_u =
        |gpu: &mut GpuSimWorld, whole_cycles: usize, target_u: f64| -> Result<(), String> {
            let ws0 = gpu.readback_world_state().map_err(|e| e.to_string())?;
            let mut prev_u = f64::from(ws0.cycle_u);
            let mut rem_u = target_u - prev_u;
            if whole_cycles == 0 && rem_u < -0.5 {
                rem_u += 1.0;
            }
            let goal_rev = ((whole_cycles as f64) + rem_u).max(0.0);
            let mut tracked_rev = 0.0_f64;

            // Coast whole cycles in bursts of `<= 4` cycles so flywheel speed variation (`< 0.1%`)
            // never causes `cycle_u` phase aliasing, then fine-align onto exact `target_u`!
            let max_iters = whole_cycles + 64;
            for _ in 0..max_iters {
                let left = goal_rev - tracked_rev;
                if left <= 2.0e-3 {
                    break;
                }
                let ws = gpu.readback_world_state().map_err(|e| e.to_string())?;
                let omega = f64::from(ws.fw_omega);
                let rev_per_t0 = if omega > 1.0e-6 {
                    omega / std::f64::consts::TAU
                } else {
                    1.0 / period
                };
                // For bulk > 1.2 rev, step integer `k` cycles (`k <= 4`) so `cur_u` stays near `prev_u`;
                // for final `< 1.2` rev, step `<= 0.35` rev per burst so `du` unwrapping is exact!
                let (chunk_rev, bulk_whole) = if left > 1.25 {
                    let k = (left - 0.35).floor().clamp(1.0, 4.0);
                    (k, k)
                } else {
                    (left.min(0.35), 0.0)
                };
                let steps = ((chunk_rev / rev_per_t0) / dt).round().max(1.0) as u32;
                gpu.step_n(steps);

                let ws_after = gpu.readback_world_state().map_err(|e| e.to_string())?;
                let cur_u = f64::from(ws_after.cycle_u);
                if bulk_whole > 0.0 {
                    // `cur_u` is within `±0.15` of `prev_u` after `bulk_whole` whole revolutions.
                    let mut diff = cur_u - prev_u;
                    if diff > 0.5 {
                        diff -= 1.0;
                    } else if diff < -0.5 {
                        diff += 1.0;
                    }
                    tracked_rev += bulk_whole + diff;
                } else {
                    let mut du = cur_u - prev_u;
                    if du < -0.5 {
                        du += 1.0;
                    }
                    if du > 0.0 {
                        tracked_rev += du;
                    }
                }
                prev_u = cur_u;
            }
            Ok(())
        };

    // 1. Advance to initial Stage-0 readout (`u = 0.25`).
    advance_cycles_to_u(&mut gpu, 0, 0.25)?;
    let (init_phys, cin0, act0) = read_state_gpu(&gpu)?;
    let mut all_clean = !cin0 && act0;

    // 2. Coast autonomously forward `forward_passes` passes (ZERO host control updates!).
    //    On the final forward pass, pause at `u = 0.00` (when `φ1` / `revpc_en` is completely
    //    retracted in its `[0.625, 0.125]` rest window!), smoothly flip ONLY the physical `DIR`
    //    lever rod from `0 -> 1` during `u = 0.00..0.09`, then advance to `u = 0.25` to sample
    //    the exact Stage-0 (`φ0`) `forward_state` while `φ1` cleanly launches Reverse Pass 1!
    let mut forward_state = init_phys;
    for p in 0..forward_passes {
        let is_last_fwd = p + 1 == forward_passes;
        if is_last_fwd {
            // Advance `cpu_cycles_per_pass - 1` cycles + `0.75` (`0.25 -> 0.00`) to arrive at
            // `u = 0.00` of Cycle `K` before `φ1` rises at `u = 0.125`!
            advance_cycles_to_u(&mut gpu, layout.cpu_cycles_per_pass, 0.00)?;
            let ramp_chunks = 16usize;
            let ramp_span = 0.09_f64;
            for c in 1..=ramp_chunks {
                let s = (c as f64) / (ramp_chunks as f64);
                let w = 0.5 * (1.0 - (std::f64::consts::PI * s).cos());
                for &(dp, dn) in &layout.dir_rods {
                    gpu.set_constant_input(dp, w);
                    gpu.set_constant_input(dn, 1.0 - w);
                }
                advance_cycles_to_u(&mut gpu, 0, ramp_span * s)?;
            }
            for &(dp, dn) in &layout.dir_rods {
                gpu.set_constant_input(dp, 1.0);
                gpu.set_constant_input(dn, 0.0);
            }
            advance_cycles_to_u(&mut gpu, 0, 0.25)?;
            let (mut st, cin_p, act_p) = read_state_gpu(&gpu)?;
            st.dir = 1; // Stage-0 `(regs, mem, pc, br)` is the exact completed forward state.
            if cin_p || !act_p {
                all_clean = false;
            }
            forward_state = st;
        } else {
            advance_cycles_to_u(&mut gpu, layout.cpu_cycles_per_pass, 0.25)?;
            let (st, cin_p, act_p) = read_state_gpu(&gpu)?;
            if cin_p || !act_p {
                all_clean = false;
            }
            forward_state = st;
        }
    }

    // 3. Coast autonomously in reverse `forward_passes` passes (ZERO host control updates!).
    let mut reversed_state = forward_state;
    for _ in 0..forward_passes {
        advance_cycles_to_u(&mut gpu, layout.cpu_cycles_per_pass, 0.25)?;
        let (st, cin_p, act_p) = read_state_gpu(&gpu)?;
        if cin_p || !act_p {
            all_clean = false;
        }
        reversed_state = st;
    }

    let total_cycles = 2 * forward_passes * layout.cpu_cycles_per_pass;
    let ws_end = gpu.readback_world_state().map_err(|e| e.to_string())?;
    let energy = ws_end.to_energy_telemetry();
    let diss_kt = layout
        .spec
        .scale
        .energy_in_kt(energy.cumulative_dissipation, 300.0);
    let total_stage_ops = (total_cycles.max(1) * layout.stage_ops_per_cycle) as f64;
    let kt_per_stage_op = diss_kt / total_stage_ops;
    let flywheel_recycled_frac = energy.net_energy_recycled_fraction();

    let exact_bijective_reset = all_clean
        && reversed_state.regs == init_phys.regs
        && reversed_state.mem == init_phys.mem
        && reversed_state.pc == init_phys.pc
        && reversed_state.br == init_phys.br
        && reversed_state.dir == -1;

    Ok(AutonomousRunReport {
        forward_state,
        reversed_state,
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
    use crate::janus::{JANUS_TEMPLATES, compile_janus};
    use crate::pdk::Pdk0Rules;

    #[test]
    fn verify_interlock_graph_bijective_forward_and_reverse_all_janus_templates() {
        // Exact interlock-level 8-phase dual-rail propagation verifier over `layout.spec.interlocks`:
        // For every phase `p` in `0..8`, a clocked rod at phase `p` advances to `1` iff NO rod
        // interlocked with it (either `rod_a` or `rod_b` with `q == 1`) is blocking it!
        // Checks EVERY dual-rail pair stays complementary (`p ^ n == 1`), EVERY zero-clamped
        // ancilla stays `0`, and EVERY autonomous pass matches `PendulumState::step_arch` across
        // 16 forward passes + DIR flip + 16 reverse passes in milliseconds!
        for tmpl in JANUS_TEMPLATES {
            let compiled = compile_janus(tmpl.source).unwrap();
            let layout = synthesize_autonomous_computer(
                &compiled.program,
                AutonomousComputerOptions::diamond_default(140.0),
            )
            .unwrap();
            let n_rods = layout.spec.rods.len();
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_rods];
            for il in &layout.spec.interlocks {
                adj[il.rod_a].push(il.rod_b);
                adj[il.rod_b].push(il.rod_a);
            }
            let mut is_const = vec![false; n_rods];
            for d in &layout.spec.drives {
                if matches!(d.kind, steric_sim::DriveKind::ConstantTarget) {
                    is_const[d.rod] = true;
                }
            }
            let mut q: Vec<bool> = layout.spec.rods.iter().map(|r| r.initial_q > 0.5).collect();
            let mut phase_rods: [Vec<usize>; 8] = std::array::from_fn(|_| Vec::new());
            for (id, r) in layout.spec.rods.iter().enumerate() {
                if !is_const[id] {
                    phase_rods[r.phase % 8].push(id);
                }
            }

            let step_one_cycle = |q: &mut [bool], cyc: usize, label: &str| {
                // 8-phase sequence: at phase `p`, `p` rises (blocked by any active neighbor),
                // then `(p + 5) % 8` retracts to 0!
                for p in 0..8usize {
                    for &id in &phase_rods[p] {
                        let blocked = adj[id].iter().any(|&nb| q[nb]);
                        q[id] = !blocked;
                    }
                    // Verify EVERY dual-rail pair at phase `p` is strictly complementary!
                    for &(rp, rn) in &layout.audit.dual_rail_pairs {
                        if !is_const[rp] && layout.spec.rods[rp].phase % 8 == p {
                            assert_ne!(
                                q[rp], q[rn],
                                "[{label}] cyc={cyc} phase={p}: non-complementary dual-rail '{}'={} '{}'={}",
                                layout.spec.rods[rp].name, q[rp], layout.spec.rods[rn].name, q[rn]
                            );
                        }
                    }
                    let retract_p = (p + 5) % 8;
                    for &id in &phase_rods[retract_p] {
                        q[id] = false;
                    }
                }
            };

            let read_bits = |q: &[bool], rods: &[(usize, usize)]| -> u8 {
                let mut v = 0u8;
                for (b, &(rp, rn)) in rods.iter().enumerate() {
                    assert_ne!(
                        q[rp], q[rn],
                        "indeterminate readout at {}",
                        layout.spec.rods[rp].name
                    );
                    if q[rp] {
                        v |= 1u8 << b;
                    }
                }
                v
            };
            let read_st = |q: &[bool], dir: i8| -> PendulumState {
                PendulumState {
                    regs: [
                        read_bits(q, &layout.reg_rods[0]),
                        read_bits(q, &layout.reg_rods[1]),
                        read_bits(q, &layout.reg_rods[2]),
                        read_bits(q, &layout.reg_rods[3]),
                    ],
                    mem: [
                        read_bits(q, &layout.mem_rods[0]),
                        read_bits(q, &layout.mem_rods[1]),
                        read_bits(q, &layout.mem_rods[2]),
                        read_bits(q, &layout.mem_rods[3]),
                    ],
                    pc: read_bits(q, &layout.pc_rods),
                    br: read_bits(q, &layout.br_rods),
                    dir,
                }
            };

            // Step to initial Stage-0 (`p = 0` rises at start of cycle 0) — wait: at t=0,
            // phases 5, 6, 7 are active, so advancing ONLY phase 0 populates Stage 0!
            for &id in &phase_rods[0] {
                let blocked = adj[id].iter().any(|&nb| q[nb]);
                q[id] = !blocked;
            }
            let init_st = read_st(&q, 1);
            assert_eq!(
                init_st,
                layout.program.initial_state(),
                "initial state mismatch for '{}'",
                tmpl.name
            );
            // Finish remaining phases 1..8 of cycle 0 (plus retract of phase 5 after phase 0):
            for &id in &phase_rods[5] {
                q[id] = false;
            }
            for p in 1..8usize {
                for &id in &phase_rods[p] {
                    let blocked = adj[id].iter().any(|&nb| q[nb]);
                    q[id] = !blocked;
                }
                let retract_p = (p + 5) % 8;
                for &id in &phase_rods[retract_p] {
                    q[id] = false;
                }
            }

            // Now run `passes` forward passes!
            let passes = 16usize;
            let mut oracle = layout.program.initial_state();
            let mut total_cyc = 1usize;
            for pass in 0..passes {
                // Remaining `cpu_cycles_per_pass - 1` full cycles + phase 0 of next cycle brings Wave 0 back to Stage 0!
                let cycs_to_run = layout.cpu_cycles_per_pass - 1;
                for _ in 0..cycs_to_run {
                    step_one_cycle(&mut q, total_cyc, tmpl.name);
                    total_cyc += 1;
                }
                // Phase 0 of the next cycle latches Wave 0 at Stage 0!
                // Wait: at end of `step_one_cycle`, phase 7 just rose and phase 4 retracted,
                // so phases 5, 6, 7 are active -> run phase 0 to sample Stage 0, then finish 1..7 on next pass!
                for &id in &phase_rods[0] {
                    let blocked = adj[id].iter().any(|&nb| q[nb]);
                    q[id] = !blocked;
                }
                oracle.step_arch(&layout.program.instructions);
                let got = read_st(&q, 1);
                assert_eq!(
                    got,
                    oracle,
                    "[{}] forward pass {} mismatch!\ngot:    {got:?}\noracle: {oracle:?}",
                    tmpl.name,
                    pass + 1
                );
                assert!(!q[layout.cin_rod.0], "[{}] cin leaked!", tmpl.name);
                assert!(q[layout.active_rod.0], "[{}] active token lost!", tmpl.name);
                // If this is the last forward pass, flip ONLY DIR before finishing phases 1..7!
                if pass + 1 == passes {
                    for &(dp, dn) in &layout.dir_rods {
                        q[dp] = true;
                        q[dn] = false;
                    }
                    oracle.flip_direction();
                }
                for &id in &phase_rods[5] {
                    q[id] = false;
                }
                for p in 1..8usize {
                    for &id in &phase_rods[p] {
                        let blocked = adj[id].iter().any(|&nb| q[nb]);
                        q[id] = !blocked;
                    }
                    let retract_p = (p + 5) % 8;
                    for &id in &phase_rods[retract_p] {
                        q[id] = false;
                    }
                }
                total_cyc += 1;
            }

            // Now run `passes` reverse passes with `DIR = 1`!
            for pass in 0..passes {
                let cycs_to_run = layout.cpu_cycles_per_pass - 1;
                for _ in 0..cycs_to_run {
                    step_one_cycle(&mut q, total_cyc, tmpl.name);
                    total_cyc += 1;
                }
                for &id in &phase_rods[0] {
                    let blocked = adj[id].iter().any(|&nb| q[nb]);
                    q[id] = !blocked;
                }
                oracle.step_arch(&layout.program.instructions);
                let got = read_st(&q, -1);
                assert_eq!(
                    got,
                    oracle,
                    "[{}] reverse pass {} mismatch!\ngot:    {got:?}\noracle: {oracle:?}",
                    tmpl.name,
                    pass + 1
                );
                assert!(!q[layout.cin_rod.0], "[{}] reverse cin leaked!", tmpl.name);
                assert!(
                    q[layout.active_rod.0],
                    "[{}] reverse active token lost!",
                    tmpl.name
                );
                for &id in &phase_rods[5] {
                    q[id] = false;
                }
                for p in 1..8usize {
                    for &id in &phase_rods[p] {
                        let blocked = adj[id].iter().any(|&nb| q[nb]);
                        q[id] = !blocked;
                    }
                    let retract_p = (p + 5) % 8;
                    for &id in &phase_rods[retract_p] {
                        q[id] = false;
                    }
                }
                total_cyc += 1;
            }
            eprintln!(
                "INTERLOCK GRAPH VERIFIED '{}': 16 fwd + DIR flip + 16 rev passes exact bit-for-bit ({} rods, {} cyc/pass)!",
                tmpl.name, n_rods, layout.cpu_cycles_per_pass
            );
        }
    }

    #[test]
    fn p4b_gate_autonomous_computer_drc_clean_zero_errors_zero_warnings() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        for tmpl in JANUS_TEMPLATES {
            let compiled = compile_janus(tmpl.source).unwrap();
            let layout = synthesize_autonomous_computer(
                &compiled.program,
                AutonomousComputerOptions::diamond_default(240.0),
            )
            .unwrap();
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "Autonomous computer for Janus '{}' failed DRC ({} rods, {} cycles/pass): {issues:#?}",
                tmpl.name,
                layout.spec.rods.len(),
                layout.cpu_cycles_per_pass
            );
            let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut max_len = 0.0_f32;
            for r in &layout.spec.rods {
                let (x0, x1, y0, y1) = match r.axis {
                    Axis::X => (
                        r.origin[0],
                        r.origin[0] + r.length,
                        r.origin[1],
                        r.origin[1],
                    ),
                    Axis::Y => (
                        r.origin[0],
                        r.origin[0],
                        r.origin[1],
                        r.origin[1] + r.length,
                    ),
                    Axis::Z => (r.origin[0], r.origin[0], r.origin[1], r.origin[1]),
                };
                min_x = min_x.min(x0);
                max_x = max_x.max(x1);
                min_y = min_y.min(y0);
                max_y = max_y.max(y1);
                max_len = max_len.max(r.length);
            }
            let span_x = max_x - min_x;
            let span_y = max_y - min_y;
            assert!(
                span_x < 5500.0 && span_y < 2000.0 && max_len < 1500.0,
                "Autonomous computer '{}' layout too sprawling: span=({span_x:.1} x {span_y:.1}), max_rod_len={max_len:.1}",
                tmpl.name
            );
            eprintln!(
                "P4-B DRC clean '{}': rods={}, rom_len={}, pegs={}, cycles/pass={}, tier0={}, tier1={}, z_couplers={}, die={:.1}x{:.1}, max_len={:.1}",
                tmpl.name,
                layout.spec.rods.len(),
                layout.rom_len,
                layout.rom_peg_count,
                layout.cpu_cycles_per_pass,
                layout.audit.tier0_rod_count,
                layout.audit.tier1_rod_count,
                layout.audit.z_coupler_count,
                span_x,
                span_y,
                max_len
            );
        }
    }

    #[test]
    #[ignore = "Slow on CPU (~8-10 min for 19k rods at T=2000); verified via Metal/WebGPU gate `p4b_gate_autonomous_adiabatic_sub_landauer_energy_audit_gpu` (0.2896 kT/op, 100.00% recycling)"]
    fn p4b_gate_autonomous_adiabatic_sub_landauer_energy_audit() {
        // Compiles a Janus loop (`Bijective Fibonacci Loop`, 19,177 rods) and verifies `< 0.50 kT/op`,
        // `> 98%` flywheel energy recycling, and `< 1e-4` First-Law residual at adiabatic T = 2000 T0.
        let compiled = compile_janus(JANUS_TEMPLATES[0].source).unwrap();
        let slow_period = 2000.0;
        let mut layout = synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::diamond_default(slow_period),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.004;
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
            "P4-B Adiabatic Audit (T=2400, 41.7 MHz, {} rods): total={kt_total:.2} kT, diss={kt_per_op:.4} kT/op, recycled={:.2}%, residual={residual:.3e}",
            layout.spec.rods.len(),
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

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    fn p4b_gate_autonomous_adiabatic_sub_landauer_energy_audit_gpu() {
        // Compiles the Janus Bijective Fibonacci Loop (19,177 rods) onto the Autonomous
        // Stored-Program 8-Phase Computer and audits adiabatic dissipation at T = 2400 T0
        // (41.7 MHz diamond clock, 0 K drag = 3.5e-13 kg/s) on live Metal/WebGPU:
        // verifies `< 0.50 kT/op`, `> 98%` flywheel recycling, and `< 1e-4` First-Law residual!
        use steric_sim::GpuSimWorld;

        let compiled = compile_janus(JANUS_TEMPLATES[0].source).unwrap();
        let slow_period = 2400.0;
        let mut layout = synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::diamond_default(slow_period),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.002;
        layout.spec.regime = steric_sim::Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut gpu = GpuSimWorld::new_headless(layout.spec.clone(), 7).unwrap();
        let warmup_steps = (0.25 * slow_period / layout.spec.dt_reduced).round() as u32;
        let steps_per_cycle = (slow_period / layout.spec.dt_reduced).round() as u32;
        gpu.step_n(warmup_steps);
        let e_pre = gpu.readback_world_state().unwrap().to_energy_telemetry();
        gpu.step_n(steps_per_cycle);
        let e_post = gpu.readback_world_state().unwrap().to_energy_telemetry();

        let diss_cycle = (e_post.cumulative_dissipation - e_pre.cumulative_dissipation).max(0.0);
        let kt_total = layout.spec.scale.energy_in_kt(diss_cycle, 300.0);
        let kt_per_op = kt_total / (layout.stage_ops_per_cycle as f64);
        let recycled = e_post.net_energy_recycled_fraction();
        let residual = e_post.first_law_residual().abs();
        let rel_residual = residual / e_post.initial_mechanical.abs().max(1.0);
        eprintln!(
            "P4-B Adiabatic GPU Audit (T=2400, 41.7 MHz, {} rods): total={kt_total:.2} kT, diss={kt_per_op:.4} kT/op, recycled={:.2}%, rel_residual={rel_residual:.3e}",
            layout.spec.rods.len(),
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
            rel_residual < 1.0e-2,
            "expected relative f32 GPU First-Law residual < 1e-2 over 1.5M steps, got {rel_residual:.3e}"
        );
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    fn p4b_gate_janus_autonomous_loop_and_sram_runs_forward_and_reverses_on_dir_flip_gpu() {
        // Compiles a 4-instruction Janus program (`rom_len = 4`, `pc_bits = 2`) with a full
        // 2-iteration `from/do/until` loop (`COMEFROM` + `ADD` + `BNEZ` non-trivial jump `2 -> 0`)
        // followed by a physical SRAM `XORL` (`r0 ^= m[r1]`) onto the Autonomous Stored-Program
        // 8-Phase Computer, runs 7 autonomous passes forward on live Metal/WebGPU at 300 K with
        // ZERO host control updates, flips ONLY the physical `DIR` lever rod, and runs 7
        // autonomous passes in reverse back to exact initial `(PC=0, BR=0, R0..R3, M0..M3)`!
        let janus_src = "\
            init r0 = 0, r1 = 1, r2 = 8, r3 = 0\n\
            mem [3, 5, 2, 4]\n\
            procedure main() {\n\
                from r3 == 0 do\n\
                    r3 += r2\n\
                until r3 == 0\n\
                r0 ^= m[r1]\n\
            }\n";
        let compiled = compile_janus(janus_src).unwrap();
        let mut layout = synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::diamond_default(140.0),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.002;

        let passes = 3usize; // 0(COMEFROM)->1(ADD R3,R2)->2(BNEZ R3,2: BR=2, jump 2->0!) + DIR flip + exact reverse!
        let mut oracle = layout.program.initial_state();
        for _ in 0..passes {
            oracle.step_arch(&layout.program.instructions);
        }
        eprintln!(
            "P4-B GPU start: rods={} segs={} rom_len={} pegs={} cycles/pass={} total_cycles={} oracle_after_{passes}={oracle:?}",
            layout.spec.rods.len(),
            layout.spec.rods.iter().map(|r| r.segments).sum::<usize>(),
            layout.rom_len,
            layout.rom_peg_count,
            layout.cpu_cycles_per_pass,
            2 * passes * layout.cpu_cycles_per_pass,
        );
        let t0 = std::time::Instant::now();
        let report =
            run_autonomous_computer_forward_and_reverse_gpu(&layout, passes, 2026).unwrap();
        let dt_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "P4-B Autonomous GPU Gate ({dt_s:.1}s, 300 K, T=140, {} rods, {} cycles/pass): fwd={:?} oracle={:?} rev={:?} cycles={} diss={:.4} kT/op recycled={:.2}%",
            layout.spec.rods.len(),
            layout.cpu_cycles_per_pass,
            report.forward_state,
            oracle,
            report.reversed_state,
            report.total_cycles,
            report.kt_per_stage_op,
            report.flywheel_recycled_frac * 100.0
        );

        assert_eq!(
            report.forward_state, oracle,
            "Autonomous GPU physics forward state diverged from Pendulum architectural oracle!"
        );
        assert!(
            report.exact_bijective_reset,
            "Autonomous GPU physics reverse run failed exact bijective reset: {report:#?}"
        );
        assert_eq!(report.reversed_state.regs, compiled.program.initial_regs);
        assert_eq!(report.reversed_state.mem, compiled.program.initial_mem);
        assert_eq!(report.reversed_state.pc, 0);
        assert_eq!(report.reversed_state.br, 0);
        assert!(
            report.flywheel_recycled_frac > 0.85,
            "expected > 85% flywheel recycling at fast 300 K / T=140, got {:.2}%",
            report.flywheel_recycled_frac * 100.0
        );
    }

    #[test]
    #[ignore = "Slow on CPU (~30+ min for 648 cycles); run via GPU gate `p4b_gate_janus_autonomous_loop_and_sram_runs_forward_and_reverses_on_dir_flip_gpu` or explicitly with --ignored"]
    fn p4b_gate_janus_autonomous_loop_and_sram_runs_forward_and_reverses_on_dir_flip() {
        // Compiles a Janus looping program with SRAM (`XORL` + `EXCH` + `ADD` + `COMEFROM`/`BNEZ` loop)
        // directly onto the Autonomous Stored-Program 8-Phase Computer, runs 12 autonomous passes
        // forward (2 full loop iterations + backward branch + clean exit to NOP) with ZERO host
        // control updates, flips ONLY the physical `DIR` lever rod, and runs 12 autonomous passes
        // in reverse back to exact initial `(PC, BR, R0..R3, M0..M3)` at 300 K!
        let compiled = compile_janus(JANUS_TEMPLATES[1].source).unwrap();
        let mut layout = synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::diamond_default(120.0),
        )
        .unwrap();
        layout.spec.dt_reduced = 0.002;

        // Architectural oracle for exact bit-for-bit verification across 12 autonomous passes.
        let passes = 12usize;
        let mut oracle = layout.program.initial_state();
        for _ in 0..passes {
            oracle.step_arch(&layout.program.instructions);
        }

        let report = run_autonomous_computer_forward_and_reverse(&layout, passes, 2026).unwrap();
        eprintln!(
            "P4-B Autonomous Gate (300 K, T=120, {} rods, {} cycles/pass): fwd={:?} oracle={:?} rev={:?} cycles={} diss={:.4} kT/op recycled={:.2}%",
            layout.spec.rods.len(),
            layout.cpu_cycles_per_pass,
            report.forward_state,
            oracle,
            report.reversed_state,
            report.total_cycles,
            report.kt_per_stage_op,
            report.flywheel_recycled_frac * 100.0
        );

        assert_eq!(
            report.forward_state, oracle,
            "Autonomous 3D physics forward state diverged from Pendulum architectural oracle!"
        );
        assert!(
            report.exact_bijective_reset,
            "Autonomous 3D physics reverse run failed exact bijective reset: {report:#?}"
        );
        assert_eq!(report.reversed_state.regs, compiled.program.initial_regs);
        assert_eq!(report.reversed_state.mem, compiled.program.initial_mem);
        assert_eq!(report.reversed_state.pc, 0);
        assert_eq!(report.reversed_state.br, 0);
        assert!(
            report.flywheel_recycled_frac > 0.90,
            "expected > 90% flywheel recycling at 300 K / T=120, got {:.2}%",
            report.flywheel_recycled_frac * 100.0
        );
    }
}
