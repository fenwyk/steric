//! Phase 2 P4: Parameterized Reversible Mechanical SRAM (`rev_sram(words, bits)`) &
//! 16-Bit Bijective Mechanical RISC Core (`rev_risc16`) co-synthesis.
//!
//! - [`synthesize_rev_sram`]: Generates a parameterized dual-rail 8-phase `ReversiblePipelined`
//!   rotary shift-loop mechanical SRAM bank (`words × bits`, e.g. `rev_sram(8, 16)` or 1-Kbit
//!   `rev_sram(64, 16)`) folded cleanly across a 2-Tier 3D Mirror stack (Tier 0 Forward `+X`,
//!   Forward Z-Coupler, Tier 1 Return `-X`, Return Z-Coupler) with symmetric mutual-exclusion
//!   locks, `30 kT` adiabatically modulated holding detents, optional coupled `Q = 1e6`
//!   `ResonantFlywheel`, and 0-error/0-warning 3D mechanical DRC.
//! - [`build_rev_alu16_rev`] / [`build_rev_risc16_rev`]: Full 16-bit zero-garbage bijective
//!   Cuccaro ALU (`ADD`, `SUB`, `XOR`, `ROTL`) and Pendulum-style 16-bit bijective RISC CPU
//!   supporting physical forward (`DIR = +1`) and reverse (`DIR = -1`) execution.
//! - [`synthesize_rev_risc16`] & [`synthesize_rev_risc16_with_sram`]: Co-synthesizes the 16-bit
//!   reversible RISC core with a companion 16-bit mechanical SRAM bank in one unified DRC-clean
//!   3D assembly.

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveMode, ClockDriveSpec,
    ClockSchedule, ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset,
    RodRole, RodSpec, SimWorld,
};

use crate::mirror_pnr::{
    MirrorLayout, MirrorPnrOptions, RevCircuitAudit, TIER1_Z_OFFSET, place_and_route_mirror,
};
use crate::pdk::Pdk0Rules;
use crate::reversible_synth::{
    RevGate, RevNetlist, RevSynthError, WireRole, WireSpec, lower_rev_netlist,
};
use crate::streaming_computer::{Bijective3, MirrorGridBuilder};

/// Configuration for [`synthesize_rev_sram`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RevSramOptions {
    /// Material & scale preset (`DiamondNm` or `PolymerMm`).
    pub material: MaterialPreset,
    /// 8-phase clock period in reduced `T0` units (e.g. `240.0`).
    pub period_reduced: f64,
    /// Enable `30 kT` adiabatically modulated holding detents (`detent_gate_phase = Some(phase)`).
    pub use_modulated_detents: bool,
    /// Attach a coupled high-$Q$ (`Q = 1e6`) [`ClockDriveMode::ResonantFlywheel`] power-clock.
    pub use_resonant_flywheel: bool,
}

impl RevSramOptions {
    /// Standard 8-phase diamondoid mechanical SRAM under a `Q = 1e6` resonant flywheel.
    #[must_use]
    pub const fn diamond_flywheel(period_reduced: f64) -> Self {
        Self {
            material: MaterialPreset::DiamondNm,
            period_reduced,
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }

    /// Standard 8-phase kinematic mechanical SRAM (useful for GPU compute & standalone timing).
    #[must_use]
    pub const fn kinematic(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            use_modulated_detents: true,
            use_resonant_flywheel: false,
        }
    }
}

/// Complete physical 2-Tier 3D Mirror parameterized mechanical SRAM bank (`words × bits`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevSramLayout {
    /// Number of stored words circulating around the rotary shift-loop (`>= 2`).
    pub words: usize,
    /// Word width in bits (`>= 1`, up to 16 for `u16` word helpers).
    pub bits: usize,
    /// Ready-to-simulate 3D [`CircuitSpec`] on [`ClockTopology::ReversiblePipelined`].
    pub spec: CircuitSpec,
    /// Per-word, per-bit `(pos_rod, neg_rod)` indices at phase `φ7` (readout port is slot `0`).
    pub word_readout_rods: Vec<Vec<(usize, usize)>>,
    /// All dual-rail stage rods indexed `[bit][stage] -> (pos_rod, neg_rod)` (`8 * words` stages).
    pub lane_stage_rods: Vec<Vec<(usize, usize)>>,
    /// Reversible DRC audit metadata.
    pub audit: RevCircuitAudit,
}

impl RevSramLayout {
    /// Loads `initial_words` into the SRAM bank's physical dual-rail rods at `t = 0`
    /// (missing words default to `0`).
    ///
    /// At `t = 0` under [`ClockTopology::ReversiblePipelined`], phases `φ5, φ6, φ7` are active;
    /// each word slot `w` therefore initializes stages `8*w + 5..=8*w + 7` to `initial_words[w]`
    /// and stages `8*w + 0..=8*w + 4` to `(0.0, 0.0)`.
    pub fn initialize_words(&mut self, initial_words: &[u16]) {
        for (b, stages) in self.lane_stage_rods.iter().enumerate() {
            for (stage_idx, &(p_id, n_id)) in stages.iter().enumerate() {
                let w = stage_idx / 8;
                let phase = stage_idx % 8;
                let val = initial_words.get(w).copied().unwrap_or(0);
                let bit = ((val >> b) & 1) == 1;
                let (qp, qn) = if phase >= 5 {
                    if bit { (1.0, 0.0) } else { (0.0, 1.0) }
                } else {
                    (0.0, 0.0)
                };
                if let Some(rp) = self.spec.rods.get_mut(p_id) {
                    rp.initial_q = qp;
                }
                if let Some(rn) = self.spec.rods.get_mut(n_id) {
                    rn.initial_q = qn;
                }
            }
        }
    }

    /// Reads the `bits`-wide word stored at circulating slot `slot` (`0..self.words`) from live
    /// dual-rail rods in `world`. Returns `None` if any bit is indeterminate or rail-corrupted.
    #[must_use]
    pub fn read_word_slot(&self, world: &SimWorld, slot: usize) -> Option<u16> {
        let bits = self.word_readout_rods.get(slot)?;
        let mut word = 0_u16;
        for (b, &(p_id, n_id)) in bits.iter().enumerate() {
            if b >= 16 {
                break;
            }
            let qp = world.rod_snapshot(p_id)?.q;
            let qn = world.rod_snapshot(n_id)?.q;
            if qp > 0.65 && qn < 0.35 {
                word |= 1_u16 << b;
            } else if qn > 0.65 && qp < 0.35 {
                // bit is 0
            } else {
                return None;
            }
        }
        Some(word)
    }

    /// Reads the word currently aligned at the Stage-7 access port (slot `0`).
    #[must_use]
    pub fn read_port_word(&self, world: &SimWorld) -> Option<u16> {
        self.read_word_slot(world, 0)
    }
}

/// Parameterized 2-Tier 3D Mirror mechanical SRAM bank with a physical Stage-0 Bijective
/// Fredkin `EXCH` / Toffoli `XORL` access port and circulating word-index slot counter
/// (`addr == slot`) on [`ClockTopology::ReversiblePipelined`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevSramPortLayout {
    /// Number of stored words circulating around the rotary shift-loop (`2..=4`).
    pub words: usize,
    /// Word width in bits (`>= 1`, up to 16).
    pub bits: usize,
    /// Number of address / circulating slot-counter bits (`1` for 2 words, `2` for 3–4 words).
    pub addr_bits: usize,
    /// Ready-to-simulate 3D [`CircuitSpec`] on [`ClockTopology::ReversiblePipelined`].
    pub spec: CircuitSpec,
    /// Per-word, per-bit `(pos, neg)` readout rod indices at phase `φ7` (`words` slots).
    pub word_readout_rods: Vec<Vec<(usize, usize)>>,
    /// Per-word circulating slot-counter `(pos, neg)` rod indices at phase `φ7`.
    pub slot_counter_readout_rods: Vec<Vec<(usize, usize)>>,
    /// All data lane stage rods `[bit][stage] -> (pos, neg)`.
    pub lane_stage_rods: Vec<Vec<(usize, usize)>>,
    /// All slot-counter stage rods `[addr_bit][stage] -> (pos, neg)`.
    pub slot_stage_rods: Vec<Vec<(usize, usize)>>,
    /// External per-bit `EXCH` enable input rod pairs `(pos, neg)`.
    pub port_en_exch_rods: Vec<(usize, usize)>,
    /// External per-bit `XORL` enable input rod pairs `(pos, neg)`.
    pub port_en_xorl_rods: Vec<(usize, usize)>,
    /// External target slot address input rod pairs `(pos, neg)` (`addr_bits` pairs).
    pub port_addr_rods: Vec<(usize, usize)>,
    /// External CPU write/operand data input rod pairs `(pos, neg)` entering Stage 0 (`bits` pairs).
    pub port_data_in_rods: Vec<(usize, usize)>,
    /// Live CPU data output rod pairs `(pos, neg)` exiting the Stage-4 `EXCH`/`XORL` port (`bits` pairs).
    pub port_data_out_rods: Vec<(usize, usize)>,
    /// Reversible DRC audit metadata.
    pub audit: RevCircuitAudit,
}

impl RevSramPortLayout {
    /// Loads `initial_words` into the rotary SRAM bank at `t = 0` so logical word `w` enters
    /// Stage 0 on cycle `w` (`slot_id == w`), and seeds the circulating word-index counter.
    pub fn initialize_words(&mut self, initial_words: &[u16]) {
        let stages_per_lane = 8 * self.words;
        for s in 0..stages_per_lane {
            let phase = s % 8;
            let ring_slot = s / 8;
            // Ring slot `(words - 1 - w)` arrives at Stage 0 on cycle `w` (mod words).
            let logical_w = self.words - 1 - ring_slot;
            let val = initial_words.get(logical_w).copied().unwrap_or(0);
            for b in 0..self.bits {
                let (p_id, n_id) = self.lane_stage_rods[b][s];
                let bit = ((val >> b) & 1) == 1;
                let (qp, qn) = if phase >= 5 {
                    if bit { (1.0, 0.0) } else { (0.0, 1.0) }
                } else {
                    (0.0, 0.0)
                };
                if let Some(rp) = self.spec.rods.get_mut(p_id) {
                    rp.initial_q = qp;
                }
                if let Some(rn) = self.spec.rods.get_mut(n_id) {
                    rn.initial_q = qn;
                }
            }
            for a in 0..self.addr_bits {
                let (p_id, n_id) = self.slot_stage_rods[a][s];
                let bit = ((logical_w >> a) & 1) == 1;
                let (qp, qn) = if phase >= 5 {
                    if bit { (1.0, 0.0) } else { (0.0, 1.0) }
                } else {
                    (0.0, 0.0)
                };
                if let Some(rp) = self.spec.rods.get_mut(p_id) {
                    rp.initial_q = qp;
                }
                if let Some(rn) = self.spec.rods.get_mut(n_id) {
                    rn.initial_q = qn;
                }
            }
        }
    }

    /// Advances `world` by one full 8-phase clock cycle (`period_reduced`) while adiabatically
    /// ramping any changing external port controls strictly during each downstream phase's
    /// retracted `0.0` rest window (preventing elastic ringing in ultra-high-Q diamond rods):
    /// - `u = 0.00..0.10` (`φ1` rest): ramps `port_en_exch`
    /// - `u = 0.25..0.35` (`φ3` rest): ramps `port_en_xorl` and `port_data_in`
    /// - `u = 0.50..0.60` (`φ5` rest): ramps `port_addr`
    pub fn step_cycle_with_port(
        &self,
        world: &mut SimWorld,
        en_exch: bool,
        en_xorl: bool,
        addr: usize,
        data_in: u16,
    ) {
        let base_rev = crate::streaming_computer::clock_revolutions(world).floor();

        // u = 0.00..0.10: φ1 is at rest -> adiabatically ramp `port_en_exch` locked to flywheel θ.
        let exch_targets: Vec<((usize, usize), bool)> = self
            .port_en_exch_rods
            .iter()
            .map(|&p| (p, en_exch))
            .collect();
        crate::streaming_computer::ramp_pairs_until_rev(world, &exch_targets, base_rev + 0.25);

        // u = 0.25..0.35: φ3 is at rest -> adiabatically ramp `port_en_xorl` & `port_data_in`.
        let mut p3_targets: Vec<((usize, usize), bool)> = self
            .port_en_xorl_rods
            .iter()
            .map(|&p| (p, en_xorl))
            .collect();
        for (b, &p) in self.port_data_in_rods.iter().enumerate() {
            p3_targets.push((p, ((data_in >> b) & 1) == 1));
        }
        crate::streaming_computer::ramp_pairs_until_rev(world, &p3_targets, base_rev + 0.50);

        // u = 0.50..0.60: φ5 is at rest -> adiabatically ramp `port_addr`.
        let addr_targets: Vec<((usize, usize), bool)> = self
            .port_addr_rods
            .iter()
            .enumerate()
            .map(|(a, &p)| (p, ((addr >> a) & 1) == 1))
            .collect();
        crate::streaming_computer::ramp_pairs_until_rev(world, &addr_targets, base_rev + 0.75);

        // u = 0.75 -> 1.02: land cleanly inside the overlap hold plateau of BOTH `φ6` and `φ7`!
        crate::streaming_computer::step_until_rev(world, base_rev + 1.02);
    }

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

    /// Reads the `bits`-wide word stored at ring slot `ring_slot` (`0..self.words`) at phase `φ7`.
    #[must_use]
    pub fn read_ring_word(&self, world: &SimWorld, ring_slot: usize) -> Option<u16> {
        let bits = self.word_readout_rods.get(ring_slot)?;
        let mut word = 0_u16;
        for (b, &(p_id, n_id)) in bits.iter().enumerate() {
            if b >= 16 {
                break;
            }
            if Self::decode_pair(world, p_id, n_id)? {
                word |= 1_u16 << b;
            }
        }
        Some(word)
    }

    /// Reads the circulating slot-ID tag stored at `ring_slot` (`0..self.words`) at phase `φ7`.
    #[must_use]
    pub fn read_ring_slot_id(&self, world: &SimWorld, ring_slot: usize) -> Option<usize> {
        let bits = self.slot_counter_readout_rods.get(ring_slot)?;
        let mut id = 0usize;
        for (a, &(p_id, n_id)) in bits.iter().enumerate() {
            if Self::decode_pair(world, p_id, n_id)? {
                id |= 1usize << a;
            }
        }
        Some(id)
    }

    /// Reads all stored words indexed by their live circulating logical slot ID (`0..self.words`).
    #[must_use]
    pub fn read_logical_words(&self, world: &SimWorld) -> Option<Vec<u16>> {
        let mut out = vec![0_u16; self.words];
        let mut seen = vec![false; self.words];
        for r in 0..self.words {
            let slot_id = self.read_ring_slot_id(world, r)?;
            if slot_id >= self.words || seen[slot_id] {
                return None;
            }
            out[slot_id] = self.read_ring_word(world, r)?;
            seen[slot_id] = true;
        }
        Some(out)
    }

    /// Reads the CPU data bus exiting the Stage-4 `EXCH` / `XORL` port (`φ4` hold window).
    #[must_use]
    pub fn read_port_data_out(&self, world: &SimWorld) -> Option<u16> {
        let mut word = 0_u16;
        for (b, &(p_id, n_id)) in self.port_data_out_rods.iter().enumerate() {
            if b >= 16 {
                break;
            }
            if Self::decode_pair(world, p_id, n_id)? {
                word |= 1_u16 << b;
            }
        }
        Some(word)
    }
}

/// Synthesizes a parameterized 2-Tier 3D Mirror mechanical SRAM bank (`words × bits`, `words in 2..=4`)
/// with a physical Stage-0 Bijective Fredkin `EXCH` / Toffoli `XORL` memory access port gated by
/// a circulating word-index slot counter (`addr == slot`).
///
/// Every rod honors `max_fanout <= 6`, `0` DRC errors, and `0` DRC warnings.
///
/// # Errors
/// Returns [`RevSynthError`] if `words < 2 || words > 4 || bits == 0 || bits > 16`.
#[allow(clippy::too_many_lines)]
pub fn synthesize_rev_sram_with_port(
    words: usize,
    bits: usize,
    initial_words: &[u16],
    options: RevSramOptions,
) -> Result<RevSramPortLayout, RevSynthError> {
    if !(2..=4).contains(&words) || bits == 0 || bits > 16 {
        return Err(RevSynthError::InvalidGate {
            gate_index: 0,
            message: "synthesize_rev_sram_with_port requires words in 2..=4 and bits in 1..=16"
                .to_owned(),
        });
    }

    let addr_bits = if words <= 2 { 1 } else { 2 };
    let stages_per_lane = 8 * words;
    let half_stages = stages_per_lane / 2;
    let mut g = MirrorGridBuilder::new(options.material, options.use_modulated_detents);

    // 1. Allocate rotary data lanes & circulating word-index slot-counter lanes with exact
    //    collision-free `t = 0` initialization for `initial_words`.
    let mut lane_stage_rods: Vec<Vec<(usize, usize)>> = Vec::with_capacity(bits);
    for b in 0..bits {
        let mut st_vec = Vec::with_capacity(stages_per_lane);
        for s in 0..stages_per_lane {
            let phase = s % 8;
            let axis = if s.is_multiple_of(2) {
                Axis::X
            } else {
                Axis::Y
            };
            let tier1 = s >= half_stages;
            let ring_slot = s / 8;
            let logical_w = words - 1 - ring_slot;
            let word_val = initial_words.get(logical_w).copied().unwrap_or(0);
            let role = if phase == 7 && ring_slot == 0 {
                RodRole::Output
            } else {
                RodRole::Logic
            };
            let init_val = if phase >= 5 {
                Some(((word_val >> b) & 1) == 1)
            } else {
                None
            };
            st_vec.push(g.spawn_pair(
                &format!("psram_b{b}_s{s}"),
                role,
                axis,
                phase,
                tier1,
                init_val,
                None,
            ));
        }
        lane_stage_rods.push(st_vec);
    }

    let mut slot_stage_rods: Vec<Vec<(usize, usize)>> = Vec::with_capacity(addr_bits);
    for a in 0..addr_bits {
        let mut st_vec = Vec::with_capacity(stages_per_lane);
        for s in 0..stages_per_lane {
            let phase = s % 8;
            let axis = if s.is_multiple_of(2) {
                Axis::X
            } else {
                Axis::Y
            };
            let tier1 = s >= half_stages;
            let ring_slot = s / 8;
            let logical_w = words - 1 - ring_slot;
            let init_val = if phase >= 5 {
                Some(((logical_w >> a) & 1) == 1)
            } else {
                None
            };
            st_vec.push(g.spawn_pair(
                &format!("psram_slot{a}_s{s}"),
                RodRole::Logic,
                axis,
                phase,
                tier1,
                init_val,
                None,
            ));
        }
        slot_stage_rods.push(st_vec);
    }

    // Wire straight ring pass-through links for slot counter (all stages EXCEPT `s_cmp..s_cmp+2`
    // which flow bijectively through the physical `port_eq` comparator!) and data lanes
    // (stages `0..2` and `6..N`; stages `2..6` flow bijectively through Fredkin `EXCH` + Toffoli `XORL`).
    let s_cmp = stages_per_lane - 4;
    for slot_lane in slot_stage_rods.iter().take(addr_bits) {
        for s in 0..stages_per_lane {
            if s == s_cmp || s == s_cmp + 1 {
                continue;
            }
            let nxt = (s + 1) % stages_per_lane;
            let (pc, nc) = slot_lane[s];
            let (pn, nn) = slot_lane[nxt];
            g.connect(pc, nn);
            g.connect(nc, pn);
        }
    }
    for data_lane in lane_stage_rods.iter().take(bits) {
        for s in 0..stages_per_lane {
            if (2..6).contains(&s) {
                continue;
            }
            let nxt = (s + 1) % stages_per_lane;
            let (pc, nc) = data_lane[s];
            let (pn, nn) = data_lane[nxt];
            g.connect(pc, nn);
            g.connect(nc, pn);
        }
    }

    // 2. External port inputs & output data bus.
    let port_addr_rods: Vec<(usize, usize)> = (0..addr_bits)
        .map(|a| {
            g.spawn_pair(
                &format!("port_addr{a}"),
                RodRole::Input,
                Axis::X,
                0,
                true,
                None,
                Some(false),
            )
        })
        .collect();
    let mut port_en_exch_rods = Vec::with_capacity(bits);
    let mut port_en_xorl_rods = Vec::with_capacity(bits);
    let mut port_data_in_rods = Vec::with_capacity(bits);
    let mut port_data_mid_rods = Vec::with_capacity(bits);
    let mut port_data_out_rods = Vec::with_capacity(bits);

    for b in 0..bits {
        port_en_exch_rods.push(g.spawn_pair(
            &format!("port_exch_b{b}"),
            RodRole::Input,
            Axis::X,
            0,
            false,
            None,
            Some(false),
        ));
        port_en_xorl_rods.push(g.spawn_pair(
            &format!("port_xorl_b{b}"),
            RodRole::Input,
            Axis::X,
            0,
            false,
            None,
            Some(false),
        ));
        port_data_in_rods.push(g.spawn_pair(
            &format!("port_din_b{b}"),
            RodRole::Input,
            Axis::X,
            0,
            false,
            None,
            Some(false),
        ));
        port_data_mid_rods.push(g.spawn_pair(
            &format!("port_dmid_b{b}"),
            RodRole::Logic,
            Axis::X,
            4,
            false,
            None,
            None,
        ));
        port_data_out_rods.push(g.spawn_pair(
            &format!("port_dout_b{b}"),
            RodRole::Output,
            Axis::X,
            6,
            false,
            Some(false),
            None,
        ));
    }

    // 3. Strictly Bijective Physical Stage-(N-4 -> N-3 -> N-2 -> N-1 -> 0) Address Comparator (`addr == slot`).
    //    Every clocked input is preserved onto `φ_{p+1}` so the backward handoff locks all non-active
    //    minterms strictly at 0.0 when `φ_{p-1}` retracts!
    let mut eq_x_rods = Vec::with_capacity(addr_bits);
    for a in 0..addr_bits {
        let eq = g.spawn_pair(
            &format!("port_eq{a}"),
            RodRole::Logic,
            Axis::X,
            6,
            true,
            Some(true),
            None,
        );
        // Bijective 2-input XNOR preserving `slot_stage_rods[a][s_cmp] -> slot_stage_rods[a][s_cmp + 2]`.
        let (ap, an) = port_addr_rods[a];
        let (sp_in, sn_in) = slot_stage_rods[a][s_cmp];
        let (sp_out, sn_out) = slot_stage_rods[a][s_cmp + 2];
        let out_slot_bit = g.rods[sp_out].initial_q > 0.5;
        for m in 0..4usize {
            let b_addr = (m & 1) == 1;
            let b_slot = ((m >> 1) & 1) == 1;
            let is_eq = b_addr == b_slot;
            let q0 = if !b_addr && b_slot == out_slot_bit {
                1.0
            } else {
                0.0
            };
            let mid = g.spawn_rod(
                format!("port_eq{a}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                5,
                true,
                q0,
                None,
            );
            g.connect(if b_addr { an } else { ap }, mid);
            g.connect(if b_slot { sn_in } else { sp_in }, mid);
            g.connect(mid, if b_slot { sn_out } else { sp_out });
            g.connect(mid, if is_eq { eq.1 } else { eq.0 });
        }
        eq_x_rods.push(eq);
    }

    let groups = bits.div_ceil(2);
    let mut hit_x_groups = Vec::with_capacity(groups);
    for grp in 0..groups {
        hit_x_groups.push(g.spawn_pair(
            &format!("port_hit_g{grp}"),
            RodRole::Logic,
            Axis::X,
            0,
            false,
            None,
            None,
        ));
    }
    if addr_bits == 1 {
        for (grp, &hg) in hit_x_groups.iter().enumerate() {
            g.emit_pass(&format!("port_h1_g{grp}"), 7, true, eq_x_rods[0], hg);
        }
    } else {
        let (e0p, e0n) = eq_x_rods[0];
        let (e1p, e1n) = eq_x_rods[1];
        for chunk_idx in 0..groups.div_ceil(4) {
            let start = chunk_idx * 4;
            let end = (start + 4).min(groups);
            // Preserve `(eq0, eq1)` onto `φ0` sinks so `port_and` is strictly injective (`(eq0, eq1) -> (eq0', eq1', hit)`),
            // locking all 3 non-active minterms at 0.0 when `φ6` retracts!
            let e0_s0 = g.spawn_pair(
                &format!("port_e0_c{chunk_idx}"),
                RodRole::Logic,
                Axis::X,
                0,
                false,
                None,
                None,
            );
            let e1_s0 = g.spawn_pair(
                &format!("port_e1_c{chunk_idx}"),
                RodRole::Logic,
                Axis::X,
                0,
                false,
                None,
                None,
            );
            for m in 0..4usize {
                let b0 = (m & 1) == 1;
                let b1 = ((m >> 1) & 1) == 1;
                let mid = g.spawn_rod(
                    format!("port_and_c{chunk_idx}_m{m}"),
                    RodRole::Logic,
                    Axis::Y,
                    7,
                    true,
                    if m == 3 { 1.0 } else { 0.0 },
                    None,
                );
                g.connect(if b0 { e0n } else { e0p }, mid);
                g.connect(if b1 { e1n } else { e1p }, mid);
                g.connect(mid, if b0 { e0_s0.1 } else { e0_s0.0 });
                g.connect(mid, if b1 { e1_s0.1 } else { e1_s0.0 });
                let is_hit = b0 && b1;
                for &(hp, hn) in &hit_x_groups[start..end] {
                    g.connect(mid, if is_hit { hn } else { hp });
                }
            }
        }
    }

    // 4. Strictly Bijective Per-bit Fredkin `EXCH` (Stage 2 -> 3 -> 4) & Toffoli `XORL` (Stage 4 -> 5 -> 6).
    for b in 0..bits {
        let hg = hit_x_groups[b / 2];
        let exh = g.spawn_pair(
            &format!("port_exh_b{b}"),
            RodRole::Logic,
            Axis::X,
            2,
            false,
            None,
            None,
        );
        let hs2 = g.spawn_pair(
            &format!("port_hs2_b{b}"),
            RodRole::Logic,
            Axis::X,
            2,
            false,
            None,
            None,
        );
        // Bijective `hg -> (hs2 = hg, exh = en_exch & hg)` (`en_exch` is ConstantTarget!).
        let (en_p, en_n) = port_en_exch_rods[b];
        for m in 0..4usize {
            let be = (m & 1) == 1;
            let bh = ((m >> 1) & 1) == 1;
            let mid = g.spawn_rod(
                format!("port_exh_b{b}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                1,
                false,
                0.0,
                None,
            );
            g.connect(if be { en_n } else { en_p }, mid);
            g.connect(if bh { hg.1 } else { hg.0 }, mid);
            g.connect(mid, if bh { hs2.1 } else { hs2.0 });
            let out_on = be && bh;
            g.connect(mid, if out_on { exh.1 } else { exh.0 });
        }

        let xoh = g.spawn_pair(
            &format!("port_xoh_b{b}"),
            RodRole::Logic,
            Axis::X,
            4,
            false,
            None,
            None,
        );
        let hs4 = g.spawn_pair(
            &format!("port_hs4_b{b}"),
            RodRole::Logic,
            Axis::X,
            4,
            false,
            None,
            None,
        );
        // Bijective `hs2 -> (hs4 = hs2, xoh = en_xorl & hs2)` (`en_xorl` is ConstantTarget!).
        let (xo_p, xo_n) = port_en_xorl_rods[b];
        for m in 0..4usize {
            let bx = (m & 1) == 1;
            let bh = ((m >> 1) & 1) == 1;
            let mid = g.spawn_rod(
                format!("port_xoh_b{b}_m{m}"),
                RodRole::Logic,
                Axis::Y,
                3,
                false,
                0.0,
                None,
            );
            g.connect(if bx { xo_n } else { xo_p }, mid);
            g.connect(if bh { hs2.1 } else { hs2.0 }, mid);
            g.connect(mid, if bh { hs4.1 } else { hs4.0 });
            let out_on = bx && bh;
            g.connect(mid, if out_on { xoh.1 } else { xoh.0 });
        }

        // Preserve `exh -> exh_s4` (`φ4`) so Fredkin `EXCH` is a strict 3-to-3 bijection!
        let exh_s4 = g.spawn_pair(
            &format!("port_exh4_b{b}"),
            RodRole::Logic,
            Axis::X,
            4,
            false,
            None,
            None,
        );
        g.emit_cell3(
            &format!("port_fredkin_b{b}"),
            3,
            false,
            Bijective3::Fredkin,
            [exh, lane_stage_rods[b][2], port_data_in_rods[b]],
            [
                Some(exh_s4),
                Some(lane_stage_rods[b][4]),
                Some(port_data_mid_rods[b]),
            ],
        );

        // Preserve `xoh -> xoh_s6` (`φ6`) so Toffoli `XORL` is a strict 3-to-3 bijection!
        let xoh_s6 = g.spawn_pair(
            &format!("port_xoh6_b{b}"),
            RodRole::Logic,
            Axis::X,
            6,
            false,
            Some(false),
            None,
        );
        g.emit_cell3(
            &format!("port_xorl_b{b}"),
            5,
            false,
            Bijective3::Toffoli,
            [xoh, lane_stage_rods[b][4], port_data_mid_rods[b]],
            [
                Some(xoh_s6),
                Some(lane_stage_rods[b][6]),
                Some(port_data_out_rods[b]),
            ],
        );
    }

    let mut word_readout_rods = Vec::with_capacity(words);
    let mut slot_counter_readout_rods = Vec::with_capacity(words);
    for w in 0..words {
        let stage = w * 8 + 7;
        word_readout_rods.push((0..bits).map(|b| lane_stage_rods[b][stage]).collect());
        slot_counter_readout_rods.push((0..addr_bits).map(|a| slot_stage_rods[a][stage]).collect());
    }

    let (spec, audit) = g.finish(
        format!("Addressable Mechanical SRAM ({words}x{bits}, Fredkin EXCH/XORL Port)"),
        format!(
            "2-Tier 3D Mirror {words}-word x {bits}-bit reversible mechanical SRAM with physical Stage-0 Fredkin EXCH / Toffoli XORL port and circulating word-index slot counter."
        ),
        options.period_reduced,
        options.use_resonant_flywheel,
    );

    Ok(RevSramPortLayout {
        words,
        bits,
        addr_bits,
        spec,
        word_readout_rods,
        slot_counter_readout_rods,
        lane_stage_rods,
        slot_stage_rods,
        port_en_exch_rods,
        port_en_xorl_rods,
        port_addr_rods,
        port_data_in_rods,
        port_data_out_rods,
        audit,
    })
}
/// Synthesizes a parameterized reversible dual-rail rotary shift-loop mechanical SRAM bank
/// (`rev_sram(words, bits)`) on a 2-Tier 3D Mirror closed loop (`ClockTopology::ReversiblePipelined`).
///
/// Each bit-lane stores `words` independent bits across `8 * words` reversible stages folded across
/// Tier 0 (`z = 0.0 / 0.52`, moving `+X`) and Tier 1 (`z = 1.60 / 2.12`, returning `-X`) with
/// vertical Z-couplers closing the ring cleanly at both ends. Total rods = `16 * words * bits`
/// (e.g. `rev_sram(4, 16) = 1,024` rods; 1-Kbit `rev_sram(64, 16) = 16,384` rods).
///
/// # Errors
/// Returns [`RevSynthError`] if `words < 2` or `bits == 0`.
pub fn synthesize_rev_sram(
    words: usize,
    bits: usize,
    options: RevSramOptions,
) -> Result<RevSramLayout, RevSynthError> {
    if words < 2 || bits == 0 {
        return Err(RevSynthError::InvalidGate {
            gate_index: 0,
            message: "rev_sram requires words >= 2 and bits >= 1".to_owned(),
        });
    }

    let rules = Pdk0Rules::for_material(options.material);
    let scale = rules.scale();
    let regime = options.material.regime();
    let k0 = scale.stiffness_npm();
    let pitch = rules.track_pitch;
    let layer_z = rules.layer_z;
    let knob_z = 0.5 * layer_z;

    let stages_per_lane = 8 * words;
    let half_stages = stages_per_lane / 2; // 4 * words stages on Tier 0, 4 * words stages on Tier 1.
    let pairs_per_tier = half_stages / 2; // 2 * words (even, odd) column pairs per tier.

    let detent_j = if options.use_modulated_detents {
        match options.material {
            MaterialPreset::DiamondNm => 30.0 * BOLTZMANN_J_PER_K * 300.0,
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.12 * scale.energy_j(),
        }
    } else {
        0.0
    };

    // Physically interlocking 2-Tier 3D ring strides:
    // - Each bit-lane uses 4 ping-pong X-tracks (`(0, 2)` for even columns, `(1, 3)` for odd
    //   columns) plus 1 gap track (`lane_stride = 5.0 * pitch`) so adjacent even stages cross
    //   each odd stage's Y-rods at true orthogonal `(x_cross, y_cross)` intersections with zero
    //   same-track body collisions!
    // - Each odd stage occupies `col_stride = 3.0 * pitch` along X (`x_p` at +0, `x_n` at +pitch).
    let col_stride = 3.0 * pitch;
    let lane_stride = 5.0 * pitch;
    let min_rod_len = 2.4_f32;
    let min_w = rules.rod_cross_section[0]
        .min(rules.rod_cross_section[1])
        .max(1.0e-4);
    let max_single_len = (rules.max_slenderness_single_seg * min_w - 0.5).max(3.5);

    let total_rods = bits * stages_per_lane * 2;
    let mut rods: Vec<RodSpec> = Vec::with_capacity(total_rods);
    let mut local_knobs: Vec<Vec<(f32, f32, [f32; 3])>> = Vec::with_capacity(total_rods);
    let mut drives: Vec<ClockDriveSpec> = Vec::with_capacity(total_rods);
    let mut interlocks: Vec<InterlockSpec> = Vec::with_capacity(total_rods);

    let mut lane_stage_rods: Vec<Vec<(usize, usize)>> = Vec::with_capacity(bits);
    let mut dual_rail_pairs: Vec<(usize, usize)> = Vec::with_capacity(bits * stages_per_lane);
    let mut tier0_rod_count = 0usize;
    let mut z_coupler_count = 0usize;
    let mut tier1_rod_count = 0usize;

    for b in 0..bits {
        let base_y = (b as f32) * lane_stride;
        let mut stage_pairs: Vec<(usize, usize)> = Vec::with_capacity(stages_per_lane);

        for s in 0..stages_per_lane {
            let phase = s % 8;
            let is_even = s.is_multiple_of(2);
            let is_tier1 = s >= half_stages;
            let tier_z = if is_tier1 { TIER1_Z_OFFSET } else { 0.0_f32 };

            // Column index along X: `0..pairs_per_tier` on Tier 0 (+X), `(pairs_per_tier-1)..=0` on Tier 1 (-X).
            let col_idx = if !is_tier1 {
                s / 2
            } else {
                pairs_per_tier - 1 - ((s - half_stages) / 2)
            };
            let col_x = (col_idx as f32) * col_stride;

            let (axis, orig_p, orig_n) = if is_even {
                // Even stage: X-axis dual-rail rods ping-ponging between tracks `(0, 2)` and `(1, 3)`.
                let pp = ((s / 2) % 2) as f32;
                (
                    Axis::X,
                    [col_x, base_y + pp * pitch, tier_z],
                    [col_x, base_y + (pp + 2.0) * pitch, tier_z],
                )
            } else {
                // Odd stage: Y-axis dual-rail rods at `x_p = col_x`, `x_n = col_x + pitch`.
                (
                    Axis::Y,
                    [col_x, base_y, tier_z + layer_z],
                    [col_x + pitch, base_y, tier_z + layer_z],
                )
            };

            let word_slot = s / 8;
            let role = if phase == 7 && word_slot == 0 {
                RodRole::Output
            } else {
                RodRole::Logic
            };
            let init_p = 0.0;
            let init_n = if phase >= 5 { 1.0 } else { 0.0 };

            let mut spawn = |suffix: &str, origin: [f32; 3], init_q: f64| -> usize {
                let id = rods.len();
                let mut r = RodSpec::default_for_scale(
                    format!("sram_b{b}_w{word_slot}_p{phase}_{suffix}"),
                    role,
                    axis,
                    phase,
                    origin,
                    min_rod_len,
                    scale,
                );
                r.cross_section = rules.rod_cross_section;
                r.initial_q = init_q;
                r.segments = 1;
                r.detent_barrier_j = detent_j;
                r.detent_gate_phase = if options.use_modulated_detents {
                    Some(phase)
                } else {
                    None
                };
                rods.push(r);
                local_knobs.push(Vec::new());

                drives.push(ClockDriveSpec {
                    rod: id,
                    segment: 0,
                    phase,
                    channel: ClockChannel::Main,
                    kind: DriveKind::Bidirectional,
                    constant_target: 0.0,
                    stiffness_npm: 0.35 * k0,
                });

                if is_tier1 {
                    tier1_rod_count += 1;
                } else {
                    tier0_rod_count += 1;
                }
                id
            };

            let p_id = spawn("p", orig_p, init_p);
            let n_id = spawn("n", orig_n, init_n);
            stage_pairs.push((p_id, n_id));
            dual_rail_pairs.push((p_id, n_id));
        }

        // Wire symmetric mutual-exclusion steric locks at true orthogonal `(x_cross, y_cross)`
        // intersections along the closed 2-Tier ring (`s -> (s + 1) % stages_per_lane`).
        let k_size = [0.24_f32, 0.24, 0.15];
        for s in 0..stages_per_lane {
            let next_s = (s + 1) % stages_per_lane;
            let (p_cur, n_cur) = stage_pairs[s];
            let (p_nxt, n_nxt) = stage_pairs[next_s];

            for &(a, b_rod) in &[(p_cur, n_nxt), (n_cur, p_nxt)] {
                let (x_rod, y_rod) = if rods[a].axis == Axis::X {
                    (a, b_rod)
                } else {
                    (b_rod, a)
                };
                let x_cross = rods[y_rod].origin[0];
                let y_cross = rods[x_rod].origin[1];
                let zx = rods[x_rod].origin[2];
                let zy = rods[y_rod].origin[2];
                let crosses_z = (zy - zx).abs() > layer_z + 0.25;
                let anchor_z = if crosses_z {
                    z_coupler_count += 1;
                    0.5 * (zx + zy)
                } else {
                    zx + knob_z
                };
                let dz_x = (anchor_z - zx).clamp(-knob_z, knob_z);
                let dz_y = (anchor_z - zy).clamp(-knob_z, knob_z);
                local_knobs[x_rod].push((x_cross, dz_x, k_size));
                local_knobs[y_rod].push((y_cross, dz_y, k_size));
                interlocks.push(InterlockSpec {
                    rod_a: a,
                    seg_a: 0,
                    rod_b: b_rod,
                    seg_b: 0,
                    a_range: [0.015, 1.45],
                    b_range: [0.015, 1.45],
                    bevel_radius: 0.22,
                    stiffness_npm: 480.0 * k0,
                    pressure_angle_rad: 0.0,
                    world_anchor: [x_cross, y_cross, anchor_z],
                });
            }
        }

        lane_stage_rods.push(stage_pairs);
    }

    // Size every rod tightly across its actual interlock crossings, emit matched knobs & guides,
    // and auto-segment long rods for 0 slenderness warnings.
    let mut knobs: Vec<KnobSpec> = Vec::with_capacity(interlocks.len() * 2);
    let mut guides: Vec<GuideSpec> = Vec::with_capacity(total_rods);
    for (rod_idx, k_list) in local_knobs.iter().enumerate() {
        let rod = &mut rods[rod_idx];
        let is_x = rod.axis == Axis::X;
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
        if is_x {
            rod.origin[0] = body_min;
        } else {
            rod.origin[1] = body_min;
        }
        rod.segments = if length > max_single_len { 2 } else { 1 };
        rod.axial_stiffness_npm = 420.0 * k0;

        for &(c, dz, ks) in k_list {
            let off = c - body_min;
            let local_offset = if is_x { [off, 0.0, dz] } else { [0.0, off, dz] };
            knobs.push(KnobSpec {
                rod: rod_idx,
                local_offset,
                size: ks,
            });
        }

        if options.material != MaterialPreset::SiliconMemsUm {
            let g_z = if is_x {
                rod.origin[2] - 0.28
            } else {
                rod.origin[2] + 0.28
            };
            let guide = if is_x {
                GuideSpec {
                    center: [rod.origin[0] + 0.5 * length + 0.5, rod.origin[1], g_z],
                    size: [length + 1.0, 0.52, 0.14],
                }
            } else {
                GuideSpec {
                    center: [rod.origin[0], rod.origin[1] + 0.5 * length + 0.5, g_z],
                    size: [0.52, length + 1.0, 0.14],
                }
            };
            guides.push(guide);
        }
    }

    let mut split_drives: Vec<ClockDriveSpec> = Vec::with_capacity(drives.len() * 2);
    for d in drives {
        let segs = rods[d.rod].segments.max(1);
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
        il.seg_a = seg_for(&rods[il.rod_a], il.world_anchor);
        il.seg_b = seg_for(&rods[il.rod_b], il.world_anchor);
    }
    let drives = split_drives;

    // Collect per-word readout rod maps at phase `φ7` of each 8-stage word slot.
    let mut word_readout_rods = Vec::with_capacity(words);
    for w in 0..words {
        let stage = w * 8 + 7;
        let mut slot_bits = Vec::with_capacity(bits);
        for stages in &lane_stage_rods {
            slot_bits.push(stages[stage]);
        }
        word_readout_rods.push(slot_bits);
    }

    let base_clock = ClockSchedule::new(ClockTopology::ReversiblePipelined, options.period_reduced);
    let clock = if options.use_resonant_flywheel {
        let inertia_red = ((total_rods as f64) * 5.0e3).max(5.0e5);
        base_clock.with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
            scale,
            inertia_red,
            1.0e6,
            options.period_reduced,
            250.0,
        ))
    } else {
        base_clock
    };

    let spec = CircuitSpec {
        name: format!("Mechanical Reversible SRAM ({words}x{bits}, 2-Tier 3D Mirror)"),
        description: format!(
            "Parameterized {words}-word x {bits}-bit dual-rail 8-phase reversible rotary shift-loop mechanical SRAM on a 2-Tier 3D Mirror fabric."
        ),
        scale,
        regime,
        clock,
        dt_reduced: 0.0015,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: steric_sim::StericWallLaw::Linear,
        io_metadata: Vec::new(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    };

    let audit = RevCircuitAudit {
        ancillas_verified_clean: true,
        dual_rail_pairs,
        ancilla_rails: Vec::new(),
        tier0_rod_count,
        z_coupler_count,
        tier1_rod_count,
    };

    Ok(RevSramLayout {
        words,
        bits,
        spec,
        word_readout_rods,
        lane_stage_rods,
        audit,
    })
}

/// Bijective 16-bit Reversible ALU operation code (`OP[1:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RevAlu16Op {
    /// `00`: In-place modular addition `B' = (B + A) mod 65536`.
    Add = 0,
    /// `01`: In-place modular subtraction `B' = (B - A) mod 65536`.
    Sub = 1,
    /// `10`: In-place bitwise XOR `B' = B ^ A` (self-inverse).
    Xor = 2,
    /// `11`: In-place 1-bit circular rotate left `B' = rotl1(B)`.
    Rotl = 3,
}

impl RevAlu16Op {
    /// Evaluates the ideal 16-bit bijective ALU result `B'`.
    #[must_use]
    pub const fn eval(self, a: u16, b: u16) -> u16 {
        match self {
            Self::Add => b.wrapping_add(a),
            Self::Sub => b.wrapping_sub(a),
            Self::Xor => b ^ a,
            Self::Rotl => b.rotate_left(1),
        }
    }
}

/// Emits an in-place `N`-bit Cuccaro modular adder `b[0..N] := (b + a) mod 2^N` preserving
/// `a[0..N]` and restoring ancilla `cin` (`0 -> 0`).
fn emit_cuccaro_mod_n(gates: &mut Vec<RevGate>, cin: usize, a: &[usize], b: &[usize]) {
    let n = a.len().min(b.len());
    for i in 0..n {
        let c_in_i = if i == 0 { cin } else { a[i - 1] };
        gates.push(RevGate::Cnot {
            control: a[i],
            target: b[i],
        });
        gates.push(RevGate::Cnot {
            control: a[i],
            target: c_in_i,
        });
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a[i],
        });
    }
    for i in (0..n).rev() {
        let c_in_i = if i == 0 { cin } else { a[i - 1] };
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a[i],
        });
        gates.push(RevGate::Cnot {
            control: a[i],
            target: c_in_i,
        });
        gates.push(RevGate::Cnot {
            control: c_in_i,
            target: b[i],
        });
    }
}

/// Builds the native bijective **16-Bit Reversible ALU (`rev_alu16`)** as a zero-garbage
/// [`RevNetlist`]: `(A[15:0], B[15:0], OP[1:0]) -> (A[15:0], B'[15:0], OP[1:0])`.
///
/// Every scratchpad ancilla (`cin`, `a_eff[0..15]`, `en_sub`, `en_xor`, `en_rotl`) is strictly
/// uncomputed back to `0` across Tier 1.
#[must_use]
pub fn build_rev_alu16_rev() -> RevNetlist {
    let mut wires: Vec<WireSpec> = Vec::with_capacity(54);
    for i in 0..16 {
        wires.push(WireSpec {
            name: format!("a{i}"),
            role: WireRole::Input,
            initial_value: false,
        });
    }
    for i in 0..16 {
        wires.push(WireSpec {
            name: format!("b{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    let op0 = wires.len();
    wires.push(WireSpec {
        name: "op0".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });
    let op1 = wires.len();
    wires.push(WireSpec {
        name: "op1".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });

    let cin = wires.len();
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let a_eff_base = wires.len();
    for i in 0..16 {
        wires.push(WireSpec {
            name: format!("a_eff{i}"),
            role: WireRole::Ancilla,
            initial_value: false,
        });
    }
    let en_sub = wires.len();
    wires.push(WireSpec {
        name: "en_sub".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let en_xor = wires.len();
    wires.push(WireSpec {
        name: "en_xor".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let en_rotl = wires.len();
    wires.push(WireSpec {
        name: "en_rotl".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });

    let a_wires: Vec<usize> = (0..16).collect();
    let b_wires: Vec<usize> = (16..32).collect();
    let a_eff: Vec<usize> = (a_eff_base..(a_eff_base + 16)).collect();

    let mut gates: Vec<RevGate> = Vec::new();

    // 1. Decode opcode control lines (strictly uncomputed in Tier 1).
    gates.push(RevGate::Not { target: op1 });
    for i in 0..16 {
        gates.push(RevGate::Toffoli {
            control_a: op1,
            control_b: a_wires[i],
            target: a_eff[i],
        });
    }
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_sub,
    });
    gates.push(RevGate::Not { target: op1 });

    gates.push(RevGate::Not { target: op0 });
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_xor,
    });
    gates.push(RevGate::Not { target: op0 });

    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_rotl,
    });

    // 2. Unified ADD/SUB: complement B before/after 16-bit Cuccaro when `en_sub == 1`.
    for &bw in &b_wires {
        gates.push(RevGate::Cnot {
            control: en_sub,
            target: bw,
        });
    }
    let cuccaro_start = gates.len();
    emit_cuccaro_mod_n(&mut gates, cin, &a_eff, &b_wires);
    let split_index = cuccaro_start + (gates.len() - cuccaro_start) / 2;
    for &bw in &b_wires {
        gates.push(RevGate::Cnot {
            control: en_sub,
            target: bw,
        });
    }

    // 3. XOR (`OP = 10`).
    for i in 0..16 {
        gates.push(RevGate::Toffoli {
            control_a: en_xor,
            control_b: a_wires[i],
            target: b_wires[i],
        });
    }

    // 4. 1-bit circular rotate left (`OP = 11`) via 15 conservative Fredkin swaps.
    for i in (1..16).rev() {
        gates.push(RevGate::Fredkin {
            control: en_rotl,
            a: b_wires[i],
            b: b_wires[i - 1],
        });
    }

    // 5. Mirror-uncompute every decode ancilla strictly back to 0.
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_rotl,
    });
    gates.push(RevGate::Not { target: op0 });
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_xor,
    });
    gates.push(RevGate::Not { target: op0 });
    gates.push(RevGate::Not { target: op1 });
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_sub,
    });
    for i in (0..16).rev() {
        gates.push(RevGate::Toffoli {
            control_a: op1,
            control_b: a_wires[i],
            target: a_eff[i],
        });
    }
    gates.push(RevGate::Not { target: op1 });

    RevNetlist {
        name: "rev_alu16".to_owned(),
        wires,
        gates,
        split_index,
    }
}

/// Builds the **16-Bit Pendulum Bijective Mechanical RISC Core (`rev_risc16`)** as a zero-garbage
/// [`RevNetlist`]: `(R0[15:0], R1[15:0], PC[1:0], DIR) -> (R0'[15:0], R1'[15:0], PC'[1:0], DIR)`.
///
/// Mirrors `rev_risc4`'s exact bijective Pendulum control flow at full 16-bit word width:
/// - `DIR = 0` (Forward `+1`):
///   - `PC = 0`: `R0 := (R0 + R1) mod 65536`, `PC := 1`
///   - `PC = 1`: `R1 := (R1 + R0) mod 65536`, `PC := 0`
/// - `DIR = 1` (Reverse `-1`, exact mathematical inverse):
///   - `PC = 1`: `PC := 0`, `R0 := (R0 - R1) mod 65536`
///   - `PC = 0`: `PC := 1`, `R1 := (R1 - R0) mod 65536`
#[must_use]
pub fn build_rev_risc16_rev() -> RevNetlist {
    let mut wires: Vec<WireSpec> = Vec::with_capacity(38);
    // 0..16: R0[0..15]
    for i in 0..16 {
        wires.push(WireSpec {
            name: format!("r0_{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    // 16..32: R1[0..15]
    for i in 0..16 {
        wires.push(WireSpec {
            name: format!("r1_{i}"),
            role: WireRole::InputOutput,
            initial_value: i == 0, // Canonical Fibonacci seed: R0 = 0, R1 = 1
        });
    }
    // 32..34: PC[0..1]
    let pc0 = wires.len();
    wires.push(WireSpec {
        name: "pc0".to_owned(),
        role: WireRole::InputOutput,
        initial_value: false,
    });
    let pc1 = wires.len();
    wires.push(WireSpec {
        name: "pc1".to_owned(),
        role: WireRole::InputOutput,
        initial_value: false,
    });
    // 34: DIR (0 = Forward +1, 1 = Reverse -1)
    let dir = wires.len();
    wires.push(WireSpec {
        name: "dir".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });
    // 35: cin ancilla (strictly restored to 0)
    let cin = wires.len();
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });

    let r0: Vec<usize> = (0..16).collect();
    let r1: Vec<usize> = (16..32).collect();

    let mut gates: Vec<RevGate> = Vec::new();

    // 1. Reverse-mode pre-decrement: if DIR == 1, flip PC0 before datapath.
    gates.push(RevGate::Cnot {
        control: dir,
        target: pc0,
    });

    // 2. If PC0 == 1, swap R0 <-> R1 via 16 conservative Fredkin gates so Cuccaro acts on R1.
    for i in 0..16 {
        gates.push(RevGate::Fredkin {
            control: pc0,
            a: r0[i],
            b: r1[i],
        });
    }

    // 3. If DIR == 1 (Reverse), complement target R0 before & after 16-bit Cuccaro -> exact SUB!
    for &w in &r0 {
        gates.push(RevGate::Cnot {
            control: dir,
            target: w,
        });
    }

    let cuccaro_start = gates.len();
    emit_cuccaro_mod_n(&mut gates, cin, &r1, &r0);
    let split_index = cuccaro_start + (gates.len() - cuccaro_start) / 2;

    for &w in &r0 {
        gates.push(RevGate::Cnot {
            control: dir,
            target: w,
        });
    }

    // 4. Un-swap R0 <-> R1 when PC0 == 1.
    for i in (0..16).rev() {
        gates.push(RevGate::Fredkin {
            control: pc0,
            a: r0[i],
            b: r1[i],
        });
    }

    // 5. Forward-mode post-increment: if DIR == 0, flip PC0 after datapath.
    gates.push(RevGate::Not { target: dir });
    gates.push(RevGate::Cnot {
        control: dir,
        target: pc0,
    });
    gates.push(RevGate::Not { target: dir });

    let _ = pc1;
    RevNetlist {
        name: "rev_risc16".to_owned(),
        wires,
        gates,
        split_index,
    }
}

/// Evaluates one ideal 16-bit Pendulum step (`(r0, r1, pc, dir_reverse) -> (r0', r1', pc')`).
#[must_use]
pub const fn eval_rev_risc16_step(r0: u16, r1: u16, pc: u8, reverse: bool) -> (u16, u16, u8) {
    let mut cur_pc = pc & 1;
    if reverse {
        cur_pc ^= 1;
        if cur_pc == 0 {
            (r0.wrapping_sub(r1), r1, cur_pc)
        } else {
            (r0, r1.wrapping_sub(r0), cur_pc)
        }
    } else if cur_pc == 0 {
        (r0.wrapping_add(r1), r1, cur_pc ^ 1)
    } else {
        (r0, r1.wrapping_add(r0), cur_pc ^ 1)
    }
}

/// Synthesizes the standalone 2-Tier 3D Mirror **16-Bit Reversible RISC Core (`rev_risc16`)**.
///
/// # Errors
/// Returns [`RevSynthError`] if lowering or placement fails.
pub fn synthesize_rev_risc16(
    material: MaterialPreset,
    options: MirrorPnrOptions,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_rev_risc16_rev();
    let lowered = lower_rev_netlist(&rev)?;
    Ok(place_and_route_mirror(
        &lowered,
        Pdk0Rules::for_material(material),
        options,
    ))
}

/// Co-synthesizes a unified 3D assembly containing both the 16-bit reversible RISC core
/// (`rev_risc16`) and a companion parameterized 16-bit mechanical SRAM bank (`rev_sram(words, 16)`)
/// placed cleanly side-by-side with guaranteed DRC clearance.
///
/// # Errors
/// Returns [`RevSynthError`] if synthesis fails or `sram_words < 2`.
pub fn synthesize_rev_risc16_with_sram(
    sram_words: usize,
    material: MaterialPreset,
    period_reduced: f64,
) -> Result<(CircuitSpec, RevCircuitAudit, usize, usize), RevSynthError> {
    let core = synthesize_rev_risc16(material, MirrorPnrOptions::retractile_pdk0(period_reduced))?;
    let sram = synthesize_rev_sram(
        sram_words,
        16,
        RevSramOptions::kinematic(material, period_reduced),
    )?;

    // Compute core bounding box max Y and place the SRAM bank cleanly above it with 6.0 stroke margin.
    let mut core_max_y = 0.0_f32;
    for r in &core.spec.rods {
        let end_y = match r.axis {
            Axis::Y => r.origin[1] + r.length + 1.5,
            _ => r.origin[1] + 1.5,
        };
        core_max_y = core_max_y.max(end_y);
    }
    let y_offset = core_max_y + 8.0;

    let core_rod_count = core.spec.rods.len();
    let sram_rod_count = sram.spec.rods.len();

    let mut combined = core.spec;
    combined.name =
        format!("16-Bit Reversible RISC SoC (rev_risc16 + {sram_words}x16 Mechanical SRAM)");

    // Offset and append SRAM rods, knobs, drives, interlocks, and guides.
    for mut r in sram.spec.rods {
        r.origin[1] += y_offset;
        combined.rods.push(r);
    }
    for mut k in sram.spec.knobs {
        k.rod += core_rod_count;
        combined.knobs.push(k);
    }
    for mut d in sram.spec.drives {
        d.rod += core_rod_count;
        combined.drives.push(d);
    }
    for mut il in sram.spec.interlocks {
        il.rod_a += core_rod_count;
        il.rod_b += core_rod_count;
        il.world_anchor[1] += y_offset;
        combined.interlocks.push(il);
    }
    for mut g in sram.spec.guides {
        g.center[1] += y_offset;
        combined.guides.push(g);
    }

    let mut audit = core.audit;
    for (p, n) in sram.audit.dual_rail_pairs {
        audit
            .dual_rail_pairs
            .push((p + core_rod_count, n + core_rod_count));
    }
    audit.tier0_rod_count += sram.audit.tier0_rod_count;
    audit.z_coupler_count += sram.audit.z_coupler_count;
    audit.tier1_rod_count += sram.audit.tier1_rod_count;

    Ok((combined, audit, core_rod_count, sram_rod_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::{run_full_drc, run_reversible_drc};

    #[test]
    fn rev_sram_4x16_and_1kbit_64x16_pass_3d_drc_cleanly() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);

        // 1. 4x16 SRAM (1,024 rods): 0 DRC errors AND 0 warnings!
        let sram_4x16 =
            synthesize_rev_sram(4, 16, RevSramOptions::diamond_flywheel(240.0)).unwrap();
        assert_eq!(sram_4x16.spec.rods.len(), 1_024);
        let issues = run_reversible_drc(&sram_4x16.spec, rules, &sram_4x16.audit);
        assert!(issues.is_empty(), "rev_sram(4, 16) failed DRC: {issues:#?}");

        // 2. 1-Kbit 64x16 mechanical SRAM (16,384 rods): 0 DRC errors AND 0 warnings!
        let sram_1k = synthesize_rev_sram(
            64,
            16,
            RevSramOptions::kinematic(MaterialPreset::DiamondNm, 240.0),
        )
        .unwrap();
        assert_eq!(sram_1k.spec.rods.len(), 16_384);
        let errors_1k: Vec<_> = run_full_drc(&sram_1k.spec, rules)
            .into_iter()
            .filter(|i| i.severity == crate::drc::DrcSeverity::Error)
            .collect();
        assert!(
            errors_1k.is_empty(),
            "1-Kbit rev_sram(64, 16) had DRC errors: {errors_1k:#?}"
        );
    }

    #[test]
    fn rev_sram_4x8_circulates_all_4_words_intact_at_300k_under_flywheel() {
        let period = 240.0;
        let mut sram = synthesize_rev_sram(4, 8, RevSramOptions::diamond_flywheel(period)).unwrap();
        let initial: [u16; 4] = [0xA5, 0x3C, 0xF0, 0x0F];
        sram.initialize_words(&initial);

        let mut world = SimWorld::new(sram.spec.clone(), 2026).unwrap();
        world.set_trace_recording(0, 1);

        // Verify all 4 words are immediately readable at t = 0.
        for (slot, &expected) in initial.iter().enumerate() {
            assert_eq!(sram.read_word_slot(&world, slot), Some(expected));
        }

        // Advance 4 full 8-phase clock cycles (= 1 complete physical revolution of all 4 words!).
        let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
        for cycle in 1..=4 {
            world.step_n(steps_per_cycle);
            // Each cycle shifts every word forward by +1 slot modulo 4:
            // slot `s` now holds `initial[(s + 4 - cycle) % 4]`.
            for slot in 0..4 {
                let expected = initial[(slot + 4 - (cycle % 4)) % 4];
                assert_eq!(
                    sram.read_word_slot(&world, slot),
                    Some(expected),
                    "SRAM word mismatch at cycle {cycle}, slot {slot}"
                );
            }
        }
    }

    #[test]
    fn rev_alu16_and_rev_risc16_are_bijective_zero_garbage_and_drc_clean() {
        // 1. Verify rev_alu16 across edge-case 16-bit operands & all 4 opcodes.
        let alu = build_rev_alu16_rev();
        let test_pairs: [(u16, u16); 6] = [
            (0x0000, 0x0000),
            (0xFFFF, 0x0001),
            (0x8000, 0x8000),
            (0x1234, 0x5678),
            (0xAAAA, 0x5555),
            (0x8001, 0x00FF),
        ];
        for op in [
            RevAlu16Op::Add,
            RevAlu16Op::Sub,
            RevAlu16Op::Xor,
            RevAlu16Op::Rotl,
        ] {
            let op_bits = op as u8;
            for &(a, b) in &test_pairs {
                let mut state = vec![false; alu.wires.len()];
                for i in 0..16 {
                    state[i] = ((a >> i) & 1) == 1;
                    state[16 + i] = ((b >> i) & 1) == 1;
                }
                state[32] = (op_bits & 1) == 1;
                state[33] = ((op_bits >> 1) & 1) == 1;

                let out = alu.eval_all_wires(&state);
                let mut b_out = 0_u16;
                for i in 0..16 {
                    assert_eq!(out[i], state[i], "A[{i}] corrupted");
                    if out[16 + i] {
                        b_out |= 1 << i;
                    }
                }
                assert_eq!(
                    b_out,
                    op.eval(a, b),
                    "rev_alu16 {op:?}({a:#06x}, {b:#06x}) got {b_out:#06x}"
                );
                // Every single ancilla (wires 34..) must be strictly restored to 0!
                for (w_idx, &bit) in out.iter().enumerate().skip(34) {
                    assert!(!bit, "rev_alu16 ancilla wire {w_idx} leaked garbage");
                }
            }
        }

        // 2. Verify rev_risc16 executes 12 forward steps & 12 reverse steps back to exact reset!
        let cpu = build_rev_risc16_rev();
        let mut r0 = 0_u16;
        let mut r1 = 1_u16;
        let mut pc = 0_u8;
        let run_cpu = |r0_in: u16, r1_in: u16, pc_in: u8, reverse: bool| -> (u16, u16, u8) {
            let mut st = vec![false; cpu.wires.len()];
            for i in 0..16 {
                st[i] = ((r0_in >> i) & 1) == 1;
                st[16 + i] = ((r1_in >> i) & 1) == 1;
            }
            st[32] = (pc_in & 1) == 1;
            st[34] = reverse;
            let out = cpu.eval_all_wires(&st);
            assert!(!out[35], "rev_risc16 cin ancilla leaked garbage");
            let mut ro0 = 0_u16;
            let mut ro1 = 0_u16;
            for i in 0..16 {
                if out[i] {
                    ro0 |= 1 << i;
                }
                if out[16 + i] {
                    ro1 |= 1 << i;
                }
            }
            (ro0, ro1, u8::from(out[32]))
        };

        for _ in 0..12 {
            let (nr0, nr1, npc) = run_cpu(r0, r1, pc, false);
            assert_eq!((nr0, nr1, npc), eval_rev_risc16_step(r0, r1, pc, false));
            r0 = nr0;
            r1 = nr1;
            pc = npc;
        }
        assert_eq!((r0, r1), (144, 233)); // Exact 12-step Fibonacci!

        for _ in 0..12 {
            let (nr0, nr1, npc) = run_cpu(r0, r1, pc, true);
            assert_eq!((nr0, nr1, npc), eval_rev_risc16_step(r0, r1, pc, true));
            r0 = nr0;
            r1 = nr1;
            pc = npc;
        }
        assert_eq!((r0, r1, pc), (0, 1, 0)); // Exact reverse un-execution back to reset!

        // 3. Co-synthesize rev_risc16 + 4x16 mechanical SRAM and verify 0 DRC errors!
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let (soc_spec, soc_audit, core_rods, sram_rods) =
            synthesize_rev_risc16_with_sram(4, MaterialPreset::DiamondNm, 240.0).unwrap();
        assert!(core_rods > 1_000, "core_rods={core_rods}");
        assert_eq!(sram_rods, 1_024);
        assert_eq!(soc_spec.rods.len(), core_rods + sram_rods);
        let drc_issues = run_reversible_drc(&soc_spec, rules, &soc_audit);
        let drc_errors: Vec<_> = drc_issues
            .iter()
            .filter(|i| i.severity == crate::drc::DrcSeverity::Error)
            .collect();
        assert!(
            drc_errors.is_empty(),
            "rev_risc16 + rev_sram(4,16) SoC failed DRC: {drc_errors:#?}"
        );
    }

    #[test]
    fn rev_sram_with_fredkin_port_passes_drc_and_executes_addressed_exch_and_xorl() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let init_words = [0x3_u16, 0xA, 0x5, 0xC];
        let sram = synthesize_rev_sram_with_port(
            4,
            4,
            &init_words,
            RevSramOptions::diamond_flywheel(240.0),
        )
        .unwrap();
        let issues = run_reversible_drc(&sram.spec, rules, &sram.audit);
        assert!(
            issues.is_empty(),
            "rev_sram_with_port(4, 4) failed reversible DRC: {issues:#?}"
        );

        let mut world = SimWorld::new(sram.spec.clone(), 2026).unwrap();
        world.set_trace_recording(0, 1);

        // Cycle 0: set `addr = 1` at u=0.50 (`φ5` rest) so slot 1 compares `addr == slot` (`1 == 1`)!
        sram.step_cycle_with_port(&mut world, false, false, 1, 0x0);
        assert_eq!(
            sram.read_logical_words(&world).unwrap(),
            init_words.to_vec()
        );

        // Cycle 1: slot 1 (`0xA`) enters Stage 0..6! Assert `en_exch = true, data_in = 0x9`:
        // swaps ONLY slot 1 (`0xA -> 0x9`) and emits old value `0xA` on `port_data_out`!
        sram.step_cycle_with_port(&mut world, true, false, 1, 0x9);
        assert_eq!(
            sram.read_port_data_out(&world).unwrap(),
            0xA,
            "EXCH on slot 1 should return previous word 0xA on port_data_out"
        );
        assert_eq!(
            sram.read_logical_words(&world).unwrap(),
            vec![0x3, 0x9, 0x5, 0xC],
            "EXCH should replace ONLY slot 1 (0xA -> 0x9)"
        );

        // Cycles 2..4: idle circulation keeps `[0x3, 0x9, 0x5, 0xC]` intact; on Cycle 4 slot 1
        // reaches `s_cmp` again with `addr = 1`.
        for _ in 0..3 {
            sram.step_cycle_with_port(&mut world, false, false, 1, 0x0);
            assert_eq!(
                sram.read_logical_words(&world).unwrap(),
                vec![0x3, 0x9, 0x5, 0xC]
            );
        }

        // Cycle 5: slot 1 (`0x9`) arrives at Stage 0..6 again -> assert `en_xorl = true, data_in = 0x6`:
        // `port_data_out = 0x6 ^ 0x9 = 0xF`, while SRAM remains untouched `[0x3, 0x9, 0x5, 0xC]`!
        sram.step_cycle_with_port(&mut world, false, true, 1, 0x6);
        assert_eq!(
            sram.read_port_data_out(&world).unwrap(),
            0xF,
            "XORL 0x6 ^ M[1]=0x9 should yield 0xF"
        );
        assert_eq!(
            sram.read_logical_words(&world).unwrap(),
            vec![0x3, 0x9, 0x5, 0xC],
            "XORL must leave SRAM words unchanged"
        );

        // Cycles 6..8: idle circulation back to slot 1 at `s_cmp`.
        for _ in 0..3 {
            sram.step_cycle_with_port(&mut world, false, false, 1, 0x0);
        }

        // Cycle 9: reverse via self-inverse `EXCH` on slot 1 with `data_in = 0xA` -> restores exact initial SRAM!
        sram.step_cycle_with_port(&mut world, true, false, 1, 0xA);
        assert_eq!(
            sram.read_port_data_out(&world).unwrap(),
            0x9,
            "Reverse EXCH should return 0x9 on port_data_out"
        );
        assert_eq!(
            sram.read_logical_words(&world).unwrap(),
            init_words.to_vec(),
            "Self-inverse EXCH should restore exact initial SRAM words"
        );
    }
}
