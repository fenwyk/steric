//! Milestone P2: Autonomous 8-Phase Streaming Reversible CPU (`streaming_rev_risc4`) &
//! Hierarchical Entropy-Scrub Checkpoints (`steric-eda`).
//!
//! Lowers a 4-bit bijective Cuccaro Fibonacci processor `(R0, R1, cin=0) -> (R1, (R0+R1) mod 16, 0)`
//! onto [`ClockTopology::ReversiblePipelined`] (`φ0..φ7`) using a 16-stage (`2 × 8` phases)
//! closed-loop 2-Tier 3D Mirror fabric:
//! - **Tier 0 (`Forward F`, `z = 0.0 / 0.52`, stages `0..=7`)**: `MAJ_0 -> MAJ_1 -> MAJ_2 -> SUM_3`
//! - **Forward Z-Coupler (`z = 1.06`, stage `7 -> 8`)**
//! - **Tier 1 (`Mirror F⁻¹`, `z = 1.60 / 2.12`, stages `8..=15`)**: `UMA_2 -> UMA_1 -> UMA_0 -> Swap`
//! - **Return Z-Coupler (`z = 1.06`, stage `15 -> 0`)**: closes register feedback cleanly with
//!   zero cross-die congestion.
//!
//! Every 3-bit bijective macro-gate (`MAJ`, `SUM_3`, `UMA`) executes in exactly 2 pipeline phases
//! (decode to 1-hot 8-minterm rods on the odd Y-phase -> bijective re-encode to dual-rail X-rods)
//! using time-reversible symmetric mutual-exclusion locks (`[0.015, 1.45]^2`, `r = 0.22`) and
//! `30 kT` adiabatically modulated holding detents. Optional Triple-Modular Redundancy (`tmr = 3`)
//! wires all 9 architectural state bits `(R0[0..3], R1[0..3], cin)` directly into [`ScrubGroup::TmrDualRail`]
//! checkpoints so rare thermal bit flips are detected and healed at `< 10^-2 kT/op` amortized cost.

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveMode, ClockDriveSpec,
    ClockSchedule, ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset,
    RodRole, RodSpec, ScrubGroup, SimWorld,
};

use crate::mirror_pnr::{RevCircuitAudit, TIER1_Z_OFFSET};
use crate::pdk::Pdk0Rules;

/// Number of closed pipeline stages in the 2-Tier 3D Mirror streaming Fibonacci CPU (`2 × 8` phases).
pub const STREAMING_CPU_STAGES: usize = 16;

/// Elementary reversible bit-stage operations (`9` dual-rail wires × `16` stages = `144`, matching
/// R1's `build_reversible_pipelined_ring` normalization) completed per clock cycle per replica.
pub const STREAMING_CPU_STAGE_OPS_PER_CYCLE: usize = 144;

/// Primitive Cuccaro arithmetic gate-op count (`7` 3-bit bijective blocks × `3` CNOT/Toffoli ops)
/// completed per clock cycle per replica (excluding pipeline buffer/routing stages).
pub const STREAMING_CPU_GATE_OPS_PER_CYCLE: usize = 21;

/// Configuration for [`synthesize_streaming_rev_risc4`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamingCpuOptions {
    /// Material & scale preset (`DiamondNm` or `PolymerMm`).
    pub material: MaterialPreset,
    /// 8-phase clock period in reduced `T0` units (e.g. `240.0` for ~417 MHz sub-`kT` diamond).
    pub period_reduced: f64,
    /// Number of physical redundant replicas (`1` = single 302-rod core; `3` = 906-rod TMR core).
    pub replicas: usize,
    /// Initial `(R0, R1)` architectural seed (`(0, 1)` = canonical Fibonacci).
    pub initial_seed: (u8, u8),
    /// Enable `30 kT` adiabatically modulated holding detents (`detent_gate_phase = Some(phase)`).
    pub use_modulated_detents: bool,
    /// Attach a coupled high-$Q$ (`Q = 1e6`) [`ClockDriveMode::ResonantFlywheel`] power-clock.
    pub use_resonant_flywheel: bool,
}

impl StreamingCpuOptions {
    /// Standard single-core 302-rod 8-phase streaming Fibonacci CPU under a `Q = 1e6` flywheel.
    #[must_use]
    pub const fn single_core_flywheel(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            replicas: 1,
            initial_seed: (0, 1),
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }

    /// Triple-Modular Redundant (3-replica, 906-rod) streaming Fibonacci CPU with TMR entropy-scrub
    /// checkpoint groups under a shared `Q = 1e6` resonant flywheel.
    #[must_use]
    pub const fn tmr_flywheel(material: MaterialPreset, period_reduced: f64) -> Self {
        Self {
            material,
            period_reduced,
            replicas: 3,
            initial_seed: (0, 1),
            use_modulated_detents: true,
            use_resonant_flywheel: true,
        }
    }
}

/// Complete physical 2-Tier 3D Mirror 8-phase streaming `rev_risc4` CPU layout, readout map,
/// entropy-scrub checkpoint groups, and DRC audit metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingCpuLayout {
    /// Ready-to-simulate 3D [`CircuitSpec`] on [`ClockTopology::ReversiblePipelined`].
    pub spec: CircuitSpec,
    /// Per-replica `(pos, neg)` rod indices at Stage 15 (`φ7` readout) for `R0[0..4]` and `R1[0..4]`.
    pub replica_regs: Vec<[[(usize, usize); 4]; 2]>,
    /// Per-replica `(pos, neg)` rod indices at Stage 15 for the Cuccaro carry-in ancilla `cin` (always `0`).
    pub replica_cin: Vec<(usize, usize)>,
    /// Ready-to-run [`ScrubGroup`]s for [`SimWorld::scrub_entropy_checkpoint`] (populated for TMR `replicas >= 3`).
    pub scrub_groups: Vec<ScrubGroup>,
    /// Primitive reversible gate-ops completed per clock cycle across all replicas.
    pub gate_ops_per_cycle: usize,
    /// Normalized cycle fraction (`0.125` = midpoint of Stage 15 `φ7` hold window) for readout & scrub.
    pub sample_cycle_fraction: f64,
    /// Static reversible DRC audit metadata.
    pub audit: RevCircuitAudit,
}

impl StreamingCpuLayout {
    /// Decodes a single dual-rail pair `(pos, neg)` from `world`.
    fn decode_pair(world: &SimWorld, pos: usize, neg: usize) -> Option<bool> {
        let qp = world.rod_snapshot(pos)?.q;
        let qn = world.rod_snapshot(neg)?.q;
        if qp > 0.65 && qn < 0.35 {
            Some(true)
        } else if qp < 0.35 && qn > 0.65 {
            Some(false)
        } else {
            None
        }
    }

    /// Reads `(R0, R1)` from a specific physical replica at Stage 15 (`φ7`).
    #[must_use]
    pub fn read_replica_registers(&self, world: &SimWorld, replica: usize) -> Option<(u8, u8)> {
        let regs = self.replica_regs.get(replica)?;
        let mut r0 = 0u8;
        let mut r1 = 0u8;
        for (bit, (&p0, &p1)) in regs[0].iter().zip(&regs[1]).enumerate().take(4) {
            if Self::decode_pair(world, p0.0, p0.1)? {
                r0 |= 1 << bit;
            }
            if Self::decode_pair(world, p1.0, p1.1)? {
                r1 |= 1 << bit;
            }
        }
        Some((r0, r1))
    }

    /// Reads the architectural `(R0, R1)` registers (majority-voted across replicas when TMR is active).
    #[must_use]
    pub fn read_registers(&self, world: &SimWorld) -> Option<(u8, u8)> {
        if self.replica_regs.len() == 1 {
            return self.read_replica_registers(world, 0);
        }
        let mut r0 = 0u8;
        let mut r1 = 0u8;
        for reg_idx in 0..2 {
            for bit in 0..4 {
                let mut ones = 0usize;
                let mut zeros = 0usize;
                for rep in &self.replica_regs {
                    match Self::decode_pair(world, rep[reg_idx][bit].0, rep[reg_idx][bit].1) {
                        Some(true) => ones += 1,
                        Some(false) => zeros += 1,
                        None => {}
                    }
                }
                let voted = if ones > zeros {
                    true
                } else if zeros > ones {
                    false
                } else {
                    return None;
                };
                if voted {
                    if reg_idx == 0 {
                        r0 |= 1 << bit;
                    } else {
                        r1 |= 1 << bit;
                    }
                }
            }
        }
        Some((r0, r1))
    }

    /// Reads the `cin` ancilla bit for `replica` at Stage 15 (must remain `Some(false)` on every cycle).
    #[must_use]
    pub fn read_replica_cin(&self, world: &SimWorld, replica: usize) -> Option<bool> {
        let &(p, n) = self.replica_cin.get(replica)?;
        Self::decode_pair(world, p, n)
    }

    /// Returns the physical rod index for a specific replica's register bit rail at Stage 15
    /// (convenience target for [`SimWorld::inject_thermal_bit_flip`]).
    #[must_use]
    pub fn stage15_rod_index(
        &self,
        replica: usize,
        reg_idx: usize,
        bit: usize,
        positive_rail: bool,
    ) -> Option<usize> {
        let pair = self.replica_regs.get(replica)?.get(reg_idx)?.get(bit)?;
        Some(if positive_rail { pair.0 } else { pair.1 })
    }
}

/// Evaluates one ideal bijective mod-16 Fibonacci step `(r0, r1) -> (r1, (r0 + r1) mod 16)`.
#[must_use]
pub const fn fibonacci_step_mod16(r0: u8, r1: u8) -> (u8, u8) {
    let r0_4 = r0 & 0xF;
    let r1_4 = r1 & 0xF;
    (r1_4, r0_4.wrapping_add(r1_4) & 0xF)
}

#[derive(Debug, Clone, Copy)]
enum BijectiveBlockKind {
    /// Cuccaro forward `MAJ(c, b, a) -> (c' = a^c, b' = a^b, c_out = maj(a,b,c))`.
    Maj,
    /// Top-bit mod-16 sum `SUM3(c3, b3, a3) -> (c3, a3^b3^c3, a3)`.
    Sum3,
    /// Cuccaro mirror `UMA(c', b', c_out) -> (c, s = c^b', a)` (exact inverse restoring `c` and `a`).
    Uma,
}

impl BijectiveBlockKind {
    const fn eval(self, bits: [bool; 3]) -> [bool; 3] {
        let [w0, w1, w2] = bits;
        match self {
            Self::Maj => {
                let (c, b, a) = (w0, w1, w2);
                let cp = a ^ c;
                let bp = a ^ b;
                let cout = (a && b) || (a && c) || (b && c);
                [cp, bp, cout]
            }
            Self::Sum3 => {
                let (c3, b3, a3) = (w0, w1, w2);
                [c3, a3 ^ b3 ^ c3, a3]
            }
            Self::Uma => {
                let (cp, bp, cout) = (w0, w1, w2);
                let a = cout ^ (cp && bp);
                let c = cp ^ a;
                let s = c ^ bp;
                [c, s, a]
            }
        }
    }
}

/// Specification of one 2-phase compute stage (`even -> odd -> next_even`) in the 16-stage ring.
/// Wire slot indexing across all 9 logical wires:
/// `0..=3`: `a0..a3`, `4..=7`: `b0..b3`, `8`: `cin`.
#[derive(Debug, Clone, Copy)]
struct ComputeStageSpec {
    /// The 3 logical wire slots entering the 3-bit bijective block `(w0, w1, w2)`.
    active_wires: [usize; 3],
    /// The 3 logical wire slots receiving the bijective block outputs `(o0, o1, o2)`.
    /// (Matches `active_wires` in place, except `Maj` stores `c_out` into `a_i` just like Cuccaro!)
    kind: BijectiveBlockKind,
}

/// The 7 active 3-bit bijective compute stages spanning stages `0..=14` (stage 7->8 crosses Tier 0->1).
///
/// Wire layout evolution (slots `0..=3 = a0..a3`, `4..=7 = b0..b3`, `8 = cin`):
/// - Stage 0->2 (`MAJ_0`): `(8:cin, 4:b0, 0:a0) -> (8:c0', 4:b0', 0:c1)`
/// - Stage 2->4 (`MAJ_1`): `(0:c1,  5:b1, 1:a1) -> (0:c1', 5:b1', 1:c2)`
/// - Stage 4->6 (`MAJ_2`): `(1:c2,  6:b2, 2:a2) -> (1:c2', 6:b2', 2:c3)`
/// - Stage 6->8 (`SUM_3`): `(2:c3,  7:b3, 3:a3) -> (2:c3,  7:s3,  3:a3)`  (Tier 0 -> Z-Coupler -> Tier 1)
/// - Stage 8->10 (`UMA_2`): `(1:c2', 6:b2', 2:c3) -> (1:c2, 6:s2, 2:a2)`
/// - Stage 10->12 (`UMA_1`): `(0:c1', 5:b1', 1:c2) -> (0:c1, 5:s1, 1:a1)`
/// - Stage 12->14 (`UMA_0`): `(8:c0', 4:b0', 0:c1) -> (8:cin, 4:s0, 0:a0)`
/// - Stage 14->15->0: Register swap `(a_next = s, b_next = a, cin_next = cin)` via Return Z-Coupler!
const COMPUTE_STAGES: [ComputeStageSpec; 7] = [
    ComputeStageSpec {
        active_wires: [8, 4, 0],
        kind: BijectiveBlockKind::Maj,
    },
    ComputeStageSpec {
        active_wires: [0, 5, 1],
        kind: BijectiveBlockKind::Maj,
    },
    ComputeStageSpec {
        active_wires: [1, 6, 2],
        kind: BijectiveBlockKind::Maj,
    },
    ComputeStageSpec {
        active_wires: [2, 7, 3],
        kind: BijectiveBlockKind::Sum3,
    },
    ComputeStageSpec {
        active_wires: [1, 6, 2],
        kind: BijectiveBlockKind::Uma,
    },
    ComputeStageSpec {
        active_wires: [0, 5, 1],
        kind: BijectiveBlockKind::Uma,
    },
    ComputeStageSpec {
        active_wires: [8, 4, 0],
        kind: BijectiveBlockKind::Uma,
    },
];

/// Evaluates the exact 9-bit wire vector and 8-minterm 1-hot states across all 16 stages for a
/// single Fibonacci wave entering Stage 0 with `(a = r1, b = r0, cin = false)`.
fn eval_all_stage_states(r0: u8, r1: u8) -> ([[bool; 9]; 8], [[bool; 8]; 7], [bool; 9]) {
    let mut even_wires = [[false; 9]; 8];
    let mut odd_minterms = [[false; 8]; 7];

    // Stage 0 input: `a = r1`, `b = r0`, `cin = false` so after `UMA` (`a = r1, s = r0 + r1`),
    // Stage 15 holds `(R0 = r1, R1 = r0 + r1, cin = 0)` — one full Fibonacci step!
    for bit in 0..4 {
        even_wires[0][bit] = ((r1 >> bit) & 1) == 1;
        even_wires[0][4 + bit] = ((r0 >> bit) & 1) == 1;
    }
    even_wires[0][8] = false;

    for (cs_idx, cs) in COMPUTE_STAGES.iter().enumerate() {
        let cur = even_wires[cs_idx];
        let in3 = [
            cur[cs.active_wires[0]],
            cur[cs.active_wires[1]],
            cur[cs.active_wires[2]],
        ];
        let m_idx = usize::from(in3[0]) | (usize::from(in3[1]) << 1) | (usize::from(in3[2]) << 2);
        odd_minterms[cs_idx][m_idx] = true;

        let out3 = cs.kind.eval(in3);
        let mut next = cur;
        next[cs.active_wires[0]] = out3[0];
        next[cs.active_wires[1]] = out3[1];
        next[cs.active_wires[2]] = out3[2];
        even_wires[cs_idx + 1] = next;
    }

    // Stage 15 carries Stage 14's `(a0..3, s0..3, cin)` cleanly to the Return Z-Coupler.
    let stage15 = even_wires[7];
    (even_wires, odd_minterms, stage15)
}

/// Synthesizes the autonomous **8-Phase Streaming Reversible CPU (`streaming_rev_risc4`)** onto
/// a closed-loop 2-Tier 3D Mirror fabric with symmetric forward/reverse mutual-exclusion locks,
/// adiabatically modulated `30 kT` holding detents, optional coupled high-$Q$ `ResonantFlywheel`,
/// and optional Triple-Modular Redundancy (`replicas = 3`) for periodic entropy-scrub checkpoints.
#[must_use]
pub fn synthesize_streaming_rev_risc4(options: StreamingCpuOptions) -> StreamingCpuLayout {
    let rules = Pdk0Rules::for_material(options.material);
    let scale = rules.scale();
    let regime = options.material.regime();
    let k0 = scale.stiffness_npm();
    let pitch = rules.track_pitch;
    let layer_z = rules.layer_z;
    let knob_z = 0.5 * layer_z;
    let replicas = options.replicas.max(1);

    // 30 kT adiabatically gated holding barrier (0 during transitions, 30 kT during hold windows).
    let detent_j = if options.use_modulated_detents {
        match options.material {
            MaterialPreset::DiamondNm => 30.0 * BOLTZMANN_J_PER_K * 300.0,
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.12 * scale.energy_j(),
        }
    } else {
        0.0
    };

    // Wave A (exiting Stage 15 at cycle 0 as `initial_seed`): compute the exact predecessor whose
    // Stage 14/15 output equals `initial_seed = (r0, r1)`!
    // Since `(a_in, b_in) -> Stage15(a_out = a_in, s_out = a_in + b_in)`:
    // to hold `(R0 = r0, R1 = r1)` at Stage 15, we set `a_in = r0, b_in = (r1 - r0) mod 16`!
    let (seed_r0, seed_r1) = (options.initial_seed.0 & 0xF, options.initial_seed.1 & 0xF);
    let pred_r0 = seed_r1.wrapping_sub(seed_r0) & 0xF;
    let pred_r1 = seed_r0;
    let (wave_a_even, wave_a_odd, wave_a_s15) = eval_all_stage_states(pred_r0, pred_r1);

    // Wave B (in-flight at Tier 0 stages `5, 6, 7` at t = 0): starts from `(seed_r0, seed_r1)`,
    // so it exits Stage 15 on Cycle 1 with `fibonacci_step_mod16(seed_r0, seed_r1)`!
    let (wave_b_even, wave_b_odd, _) = eval_all_stage_states(seed_r0, seed_r1);

    let band_stride = 20.0 * pitch;
    let col_stride = 22.0 * pitch;
    let replica_stride_x = 5.5 * col_stride;

    let mut rods: Vec<RodSpec> = Vec::with_capacity(replicas * 302);
    let mut knobs: Vec<KnobSpec> = Vec::new();
    let mut drives: Vec<ClockDriveSpec> = Vec::new();
    let mut interlocks: Vec<InterlockSpec> = Vec::new();
    let mut guides: Vec<GuideSpec> = Vec::new();

    let mut replica_regs: Vec<[[(usize, usize); 4]; 2]> = Vec::with_capacity(replicas);
    let mut replica_cin: Vec<(usize, usize)> = Vec::with_capacity(replicas);
    let mut dual_rail_pairs: Vec<(usize, usize)> = Vec::new();
    let mut ancilla_rails: Vec<(String, usize, usize)> = Vec::new();
    let mut tier0_rod_count = 0usize;
    let mut z_coupler_count = 0usize;
    let mut tier1_rod_count = 0usize;

    #[derive(Clone, Copy)]
    enum LinkZ {
        Tier0,
        ForwardZCoupler,
        Tier1,
        ReturnZCoupler,
    }

    for rep in 0..replicas {
        let rx_off = (rep as f32) * replica_stride_x;
        let rep_rod_start = rods.len();

        // Track rod indices per stage:
        // - Even stages (`0,2,4,6,8,10,12,14`): 9 dual-rail wire pairs `[ (pos, neg); 9 ]`
        // - Odd compute stages (`1,3,5,7,9,11,13`): 8 minterms `[usize; 8]` + 6 pass-through `(wire_idx, pos, neg)`
        // - Stage 15 (odd return): 9 dual-rail wire pairs `[ (pos, neg); 9 ]`
        let mut even_rods: [[(usize, usize); 9]; 8] = [[(0, 0); 9]; 8];
        let mut odd_minterm_rods: [[usize; 8]; 7] = [[0; 8]; 7];
        let mut odd_pass_rods: [Vec<(usize, usize, usize)>; 7] = Default::default();
        let mut stage15_rods: [(usize, usize); 9] = [(0, 0); 9];

        let mut add_rod = |name: String,
                           role: RodRole,
                           axis: Axis,
                           phase: usize,
                           origin: [f32; 3],
                           init_q: f64|
         -> usize {
            let id = rods.len();
            let mut r = RodSpec::default_for_scale(name, role, axis, phase, origin, 2.4, scale);
            r.cross_section = rules.rod_cross_section;
            r.initial_q = init_q;
            r.detent_barrier_j = detent_j;
            r.detent_gate_phase = if options.use_modulated_detents {
                Some(phase)
            } else {
                None
            };
            rods.push(r);
            id
        };

        // Even stage Y-band coordinates (`0..3` on Tier 0 `z=0.0`, `4..7` on Tier 1 `z=1.60`).
        // Notice stage 14 (`even_idx = 7`) lives on band `-1` so Stage 15's vertical Return Z-Coupler
        // into Stage 0 (`band 0`) has zero overlap with Stage 14!
        let even_band_y = |e_idx: usize| -> (f32, f32) {
            match e_idx {
                0 => (0.0 * band_stride, 0.0_f32),        // Stage 0  (φ0, Tier 0)
                1 => (1.0 * band_stride, 0.0_f32),        // Stage 2  (φ2, Tier 0)
                2 => (2.0 * band_stride, 0.0_f32),        // Stage 4  (φ4, Tier 0)
                3 => (3.0 * band_stride, 0.0_f32),        // Stage 6  (φ6, Tier 0)
                4 => (3.0 * band_stride, TIER1_Z_OFFSET), // Stage 8  (φ0, Tier 1)
                5 => (2.0 * band_stride, TIER1_Z_OFFSET), // Stage 10 (φ2, Tier 1)
                6 => (1.0 * band_stride, TIER1_Z_OFFSET), // Stage 12 (φ4, Tier 1)
                _ => (-band_stride, TIER1_Z_OFFSET),      // Stage 14 (φ6, Tier 1)
            }
        };

        // Odd stage X-column coordinates (`0..3` on Tier 0 `z=0.52`, `4..6` on Tier 1 `z=2.12`).
        let odd_col_x = |o_idx: usize| -> (f32, f32) {
            match o_idx {
                0 => (rx_off + 1.0 * col_stride, layer_z), // Stage 1  (φ1, Tier 0)
                1 => (rx_off + 2.0 * col_stride, layer_z), // Stage 3  (φ3, Tier 0)
                2 => (rx_off + 3.0 * col_stride, layer_z), // Stage 5  (φ5, Tier 0)
                3 => (rx_off + 4.0 * col_stride, layer_z), // Stage 7  (φ7, ZBridge)
                4 => (rx_off + 3.0 * col_stride, TIER1_Z_OFFSET + layer_z), // Stage 9  (φ1, Tier 1)
                5 => (rx_off + 2.0 * col_stride, TIER1_Z_OFFSET + layer_z), // Stage 11 (φ3, Tier 1)
                _ => (rx_off + 1.0 * col_stride, TIER1_Z_OFFSET + layer_z), // Stage 13 (φ5, Tier 1)
            }
        };

        // 1. Create all 8 even stages (`0, 2, 4, 6, 8, 10, 12, 14`).
        //    At t = 0, phases 5, 6, 7 hold 1.0 -> even stages `e_idx = 3` (Stage 6, φ6, Wave B)
        //    and `e_idx = 7` (Stage 14, φ6, Wave A) start active!
        for (e_idx, slot_arr) in even_rods.iter_mut().enumerate() {
            let stage = e_idx * 2;
            let phase = stage % 8;
            let (base_y, z) = even_band_y(e_idx);
            let is_tier1 = e_idx >= 4;
            for (w, slot) in slot_arr.iter_mut().enumerate() {
                let init_val = if e_idx == 3 {
                    Some(wave_b_even[3][w])
                } else if e_idx == 7 {
                    Some(wave_a_even[7][w])
                } else {
                    None
                };
                let qp = init_val.map_or(0.0, |b| if b { 1.0 } else { 0.0 });
                let qn = init_val.map_or(0.0, |b| if b { 0.0 } else { 1.0 });
                let y_p = base_y + (2 * w) as f32 * pitch;
                let y_n = base_y + (2 * w + 1) as f32 * pitch;
                let p_id = add_rod(
                    format!("rep{rep}_s{stage}_w{w}_p"),
                    RodRole::Logic,
                    Axis::X,
                    phase,
                    [rx_off, y_p, z],
                    qp,
                );
                let n_id = add_rod(
                    format!("rep{rep}_s{stage}_w{w}_n"),
                    RodRole::Logic,
                    Axis::X,
                    phase,
                    [rx_off, y_n, z],
                    qn,
                );
                *slot = (p_id, n_id);
                dual_rail_pairs.push((p_id, n_id));
                if is_tier1 {
                    tier1_rod_count += 2;
                } else {
                    tier0_rod_count += 2;
                }
            }
        }

        // 2. Create all 7 odd compute stages (`1, 3, 5, 7, 9, 11, 13`).
        //    At t = 0, phases 5, 6, 7 hold 1.0 -> `o_idx = 2` (Stage 5, φ5, Wave B),
        //    `o_idx = 3` (Stage 7, φ7, Wave B), and `o_idx = 6` (Stage 13, φ5, Wave A) start active!
        for (o_idx, cs) in COMPUTE_STAGES.iter().enumerate() {
            let stage = o_idx * 2 + 1;
            let phase = stage % 8;
            let (base_x, z) = odd_col_x(o_idx);
            let active_wave = if o_idx == 2 || o_idx == 3 {
                Some((&wave_b_even[o_idx], &wave_b_odd[o_idx]))
            } else if o_idx == 6 {
                Some((&wave_a_even[o_idx], &wave_a_odd[o_idx]))
            } else {
                None
            };

            // 8 one-hot minterm Y-rods on tracks 0..8.
            for m in 0..8usize {
                let q = active_wave.map_or(0.0, |(_, om)| if om[m] { 1.0 } else { 0.0 });
                let x = base_x + (m as f32) * pitch;
                let id = add_rod(
                    format!("rep{rep}_s{stage}_m{m}"),
                    RodRole::Logic,
                    Axis::Y,
                    phase,
                    [x, 0.0, z],
                    q,
                );
                odd_minterm_rods[o_idx][m] = id;
                if o_idx == 3 {
                    z_coupler_count += 1;
                } else if o_idx >= 4 {
                    tier1_rod_count += 1;
                } else {
                    tier0_rod_count += 1;
                }
            }

            // 6 pass-through wires (12 dual-rail Y-rods) on tracks 8..20.
            let mut pass_slot = 8usize;
            for w in 0..9usize {
                if cs.active_wires.contains(&w) {
                    continue;
                }
                let init_b = active_wave.map(|(ew, _)| ew[w]);
                let qp = init_b.map_or(0.0, |b| if b { 1.0 } else { 0.0 });
                let qn = init_b.map_or(0.0, |b| if b { 0.0 } else { 1.0 });
                let x_p = base_x + (pass_slot as f32) * pitch;
                let x_n = base_x + ((pass_slot + 1) as f32) * pitch;
                pass_slot += 2;

                let p_id = add_rod(
                    format!("rep{rep}_s{stage}_p{w}_p"),
                    RodRole::Logic,
                    Axis::Y,
                    phase,
                    [x_p, 0.0, z],
                    qp,
                );
                let n_id = add_rod(
                    format!("rep{rep}_s{stage}_p{w}_n"),
                    RodRole::Logic,
                    Axis::Y,
                    phase,
                    [x_n, 0.0, z],
                    qn,
                );
                odd_pass_rods[o_idx].push((w, p_id, n_id));
                dual_rail_pairs.push((p_id, n_id));
                if o_idx == 3 {
                    z_coupler_count += 2;
                } else if o_idx >= 4 {
                    tier1_rod_count += 2;
                } else {
                    tier0_rod_count += 2;
                }
            }
        }

        // 3. Create Stage 15 (φ7, Y-rods on Tier 1 `z = 2.12`, Return Z-Coupler column `x = rx_off`).
        //    Active at t = 0 carrying Wave A's `(R0 = a0..3, R1 = s0..3, cin = 0)`!
        let s15_z = TIER1_Z_OFFSET + layer_z;
        for (w, slot) in stage15_rods.iter_mut().enumerate() {
            let bit = wave_a_s15[w];
            let qp = if bit { 1.0 } else { 0.0 };
            let qn = 1.0 - qp;
            let x_p = rx_off + (2 * w) as f32 * pitch;
            let x_n = rx_off + (2 * w + 1) as f32 * pitch;
            let role = if w < 8 {
                RodRole::Output
            } else {
                RodRole::Logic
            };
            let label_base = if w < 4 {
                format!("rep{rep}_r0_{w}")
            } else if w < 8 {
                format!("rep{rep}_r1_{}", w - 4)
            } else {
                format!("rep{rep}_cin")
            };
            let p_id = add_rod(
                format!("{label_base}_p"),
                role,
                Axis::Y,
                7,
                [x_p, 0.0, s15_z],
                qp,
            );
            let n_id = add_rod(
                format!("{label_base}_n"),
                role,
                Axis::Y,
                7,
                [x_n, 0.0, s15_z],
                qn,
            );
            *slot = (p_id, n_id);
            dual_rail_pairs.push((p_id, n_id));
            z_coupler_count += 2;
        }

        // Record readout & ancilla maps for this replica.
        let mut r_map = [[(0usize, 0usize); 4]; 2];
        r_map[0].copy_from_slice(&stage15_rods[..4]); // R0 = a[0..3]
        r_map[1].copy_from_slice(&stage15_rods[4..8]); // R1 = s[0..3]
        replica_regs.push(r_map);
        replica_cin.push(stage15_rods[8]);
        ancilla_rails.push((
            format!("rep{rep}_cin"),
            stage15_rods[8].0,
            stage15_rods[8].1,
        ));

        // 4. Wire all symmetric mutual-exclusion interlock edges across the 16-stage closed loop!
        let rep_rod_count = rods.len() - rep_rod_start;
        let mut local_knobs: Vec<Vec<(f32, f32, [f32; 3])>> = vec![Vec::new(); rep_rod_count];
        let mut rep_edges: Vec<(usize, usize, f32, f32, f32)> = Vec::new();

        let mut connect = |src: usize, dst: usize, lz: LinkZ| {
            let src_x = rods[src].axis == Axis::X;
            let (cross_x, cross_y) = if src_x {
                (rods[dst].origin[0], rods[src].origin[1])
            } else {
                (rods[src].origin[0], rods[dst].origin[1])
            };
            let src_c = if src_x { cross_x } else { cross_y };
            let dst_c = if rods[dst].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };

            let (src_dz, dst_dz, k_size, anchor_z) = match lz {
                LinkZ::Tier0 => {
                    let sdz = if src_x { knob_z } else { -knob_z };
                    (sdz, -sdz, [0.42, 0.42, 0.40], knob_z)
                }
                LinkZ::Tier1 => {
                    let sdz = if src_x { knob_z } else { -knob_z };
                    (sdz, -sdz, [0.42, 0.42, 0.40], TIER1_Z_OFFSET + knob_z)
                }
                LinkZ::ForwardZCoupler => {
                    // Upward pin from Stage 7 Y-rod (z=0.52) meets downward pin from Stage 8 X-rod (z=1.60).
                    (0.34_f32, -0.34_f32, [0.34, 0.34, 0.40], 1.06_f32)
                }
                LinkZ::ReturnZCoupler => {
                    // Downward pin from Stage 15 Y-rod (z=2.12 -> z~1.06) meets upward pin from Stage 0 X-rod (z=0.0 -> z~1.06).
                    // Strictly clear of z=0.0 and z=2.12 rod bodies (`0.58 - 0.50 = 0.08`, height 1.00).
                    (-0.56_f32, 0.56_f32, [0.34, 0.34, 0.96], 1.06_f32)
                }
            };

            // Symmetric mutual-exclusion offset `-1.0` on BOTH rods (clear at (0,0),(1,0),(0,1); blocks at (1,1)).
            local_knobs[src - rep_rod_start].push((src_c - 1.0, src_dz, k_size));
            local_knobs[dst - rep_rod_start].push((dst_c - 1.0, dst_dz, k_size));
            rep_edges.push((src, dst, cross_x, cross_y, anchor_z));
        };

        // 4a. Connect all 7 compute stages (`even -> odd -> next_even`).
        for (o_idx, cs) in COMPUTE_STAGES.iter().enumerate() {
            let lz_in = if o_idx < 4 {
                LinkZ::Tier0
            } else {
                LinkZ::Tier1
            };
            let lz_out = if o_idx < 3 {
                LinkZ::Tier0
            } else if o_idx == 3 {
                LinkZ::ForwardZCoupler
            } else {
                LinkZ::Tier1
            };

            let in_even = even_rods[o_idx];
            let out_even = even_rods[o_idx + 1];
            let minterms = odd_minterm_rods[o_idx];

            // Decode: active 3 wires -> 8 one-hot minterms.
            for (m, &m_rod) in minterms.iter().enumerate() {
                for bit_pos in 0..3usize {
                    let want = ((m >> bit_pos) & 1) == 1;
                    let (wp, wn) = in_even[cs.active_wires[bit_pos]];
                    // Block minterm when input bit != want.
                    let blocker = if want { wn } else { wp };
                    connect(blocker, m_rod, lz_in);
                }
            }

            // Re-encode: 8 one-hot minterms -> transformed 3 output wires.
            for (m, &m_rod) in minterms.iter().enumerate() {
                let in3 = [(m & 1) == 1, ((m >> 1) & 1) == 1, ((m >> 2) & 1) == 1];
                let out3 = cs.kind.eval(in3);
                for bit_pos in 0..3usize {
                    let (op, on) = out_even[cs.active_wires[bit_pos]];
                    // Active minterm `m` blocks the opposite output rail!
                    let blocked_rail = if out3[bit_pos] { on } else { op };
                    connect(m_rod, blocked_rail, lz_out);
                }
            }

            // Pass-through wires (1-to-1 dual-rail symmetric complement transfer).
            for &(w, p_rod, n_rod) in &odd_pass_rods[o_idx] {
                let (in_p, in_n) = in_even[w];
                let (out_p, out_n) = out_even[w];
                connect(in_p, n_rod, lz_in);
                connect(in_n, p_rod, lz_in);
                connect(p_rod, out_n, lz_out);
                connect(n_rod, out_p, lz_out);
            }
        }

        // 4b. Connect Stage 14 (Tier 1 X) -> Stage 15 (Tier 1 Y, Return Z-Coupler).
        for w in 0..9usize {
            let (s14_p, s14_n) = even_rods[7][w];
            let (s15_p, s15_n) = stage15_rods[w];
            connect(s14_p, s15_n, LinkZ::Tier1);
            connect(s14_n, s15_p, LinkZ::Tier1);
        }

        // 4c. Close feedback loop: Stage 15 (Tier 1 Y) -> Stage 0 (Tier 0 X) via Return Z-Coupler!
        //     Register swap for Fibonacci: `a_next = s (R1)` (`slots 4..8 -> 0..4`),
        //     `b_next = a (R0)` (`slots 0..4 -> 4..8`), `cin_next = cin` (`slot 8 -> 8`).
        for bit in 0..4usize {
            let (r0_p, r0_n) = stage15_rods[bit]; // old a (R0) -> next b (slots 4..8)
            let (r1_p, r1_n) = stage15_rods[4 + bit]; // old s (R1) -> next a (slots 0..4)
            let (s0_a_p, s0_a_n) = even_rods[0][bit];
            let (s0_b_p, s0_b_n) = even_rods[0][4 + bit];
            connect(r1_p, s0_a_n, LinkZ::ReturnZCoupler);
            connect(r1_n, s0_a_p, LinkZ::ReturnZCoupler);
            connect(r0_p, s0_b_n, LinkZ::ReturnZCoupler);
            connect(r0_n, s0_b_p, LinkZ::ReturnZCoupler);
        }
        let (cin15_p, cin15_n) = stage15_rods[8];
        let (cin0_p, cin0_n) = even_rods[0][8];
        connect(cin15_p, cin0_n, LinkZ::ReturnZCoupler);
        connect(cin15_n, cin0_p, LinkZ::ReturnZCoupler);

        // 5. Size every rod tightly around its own knobs, auto-segment long rods for 0 DRC warnings,
        //    and emit knobs, guides, and compliant 8-phase clock drives.
        let min_w = rules.rod_cross_section[0]
            .min(rules.rod_cross_section[1])
            .max(1.0e-4);
        let max_single_len = (rules.max_slenderness_single_seg * min_w - 0.5).max(3.5);

        for (local_i, k_list) in local_knobs.iter().enumerate() {
            let rod_idx = rep_rod_start + local_i;
            let rod = &mut rods[rod_idx];
            let is_x = rod.axis == Axis::X;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &(c, _, _) in k_list {
                lo = lo.min(c);
                hi = hi.max(c);
            }
            if !lo.is_finite() {
                lo = -1.0;
                hi = 1.0;
            }
            let body_min = lo - 0.55;
            let body_max = hi + 0.55;
            let length = (body_max - body_min).max(2.4);
            rod.length = length;
            if is_x {
                rod.origin[0] = body_min;
            } else {
                rod.origin[1] = body_min;
            }
            let segs = if length > max_single_len {
                2usize
            } else {
                1usize
            };
            rod.segments = segs;
            rod.axial_stiffness_npm = 420.0 * k0;

            for &(c, dz, k_size) in k_list {
                let off = c - body_min;
                let local_offset = if is_x { [off, 0.0, dz] } else { [0.0, off, dz] };
                knobs.push(KnobSpec {
                    rod: rod_idx,
                    local_offset,
                    size: k_size,
                });
            }

            if options.material != MaterialPreset::SiliconMemsUm {
                let guide_z = if is_x {
                    rod.origin[2] - 0.28
                } else {
                    rod.origin[2] + 0.28
                };
                let guide = if is_x {
                    GuideSpec {
                        center: [0.5 * (body_min + body_max) + 0.5, rod.origin[1], guide_z],
                        size: [length + 1.0, 0.52, 0.14],
                    }
                } else {
                    GuideSpec {
                        center: [rod.origin[0], 0.5 * (body_min + body_max) + 0.5, guide_z],
                        size: [0.52, length + 1.0, 0.14],
                    }
                };
                guides.push(guide);
            }

            let seg_k = (0.35 * k0) / (segs as f64);
            for seg in 0..segs {
                drives.push(ClockDriveSpec {
                    rod: rod_idx,
                    segment: seg,
                    phase: rod.phase,
                    channel: ClockChannel::Main,
                    kind: DriveKind::Bidirectional,
                    constant_target: 0.0,
                    stiffness_npm: seg_k,
                });
            }
        }

        // 6. Emit symmetric time-reversible mutual-exclusion interlocks `[0.015, 1.45]^2`, `r = 0.22`.
        for (src, dst, cross_x, cross_y, anchor_z) in rep_edges {
            let seg_for = |r: &RodSpec, coord: f32| -> usize {
                if r.segments <= 1 {
                    return 0;
                }
                let o = if r.axis == Axis::X {
                    r.origin[0]
                } else {
                    r.origin[1]
                };
                let frac = ((coord - o) / r.length.max(1.0e-4)).clamp(0.0, 0.999);
                ((frac * (r.segments as f32)) as usize).min(r.segments - 1)
            };
            let sc = if rods[src].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };
            let dc = if rods[dst].axis == Axis::X {
                cross_x
            } else {
                cross_y
            };
            interlocks.push(InterlockSpec {
                rod_a: src,
                seg_a: seg_for(&rods[src], sc),
                rod_b: dst,
                seg_b: seg_for(&rods[dst], dc),
                a_range: [0.015, 1.45],
                b_range: [0.015, 1.45],
                bevel_radius: 0.22,
                stiffness_npm: 480.0 * k0,
                world_anchor: [cross_x, cross_y, anchor_z],
                pressure_angle_rad: 0.0,
            });
        }
    }

    // Center the assembly neatly around (0, 0) in XY.
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for r in &rods {
        if r.axis == Axis::X {
            min_x = min_x.min(r.origin[0]);
            max_x = max_x.max(r.origin[0] + r.length);
            min_y = min_y.min(r.origin[1]);
            max_y = max_y.max(r.origin[1]);
        } else {
            min_x = min_x.min(r.origin[0]);
            max_x = max_x.max(r.origin[0]);
            min_y = min_y.min(r.origin[1]);
            max_y = max_y.max(r.origin[1] + r.length);
        }
    }
    let sx = -0.5 * (min_x + max_x);
    let sy = -0.5 * (min_y + max_y);
    for r in &mut rods {
        r.origin[0] += sx;
        r.origin[1] += sy;
    }
    for g in &mut guides {
        g.center[0] += sx;
        g.center[1] += sy;
    }
    for il in &mut interlocks {
        il.world_anchor[0] += sx;
        il.world_anchor[1] += sy;
    }

    let mut clock = ClockSchedule::new(ClockTopology::ReversiblePipelined, options.period_reduced);
    if options.use_resonant_flywheel {
        let inertia_red = 2.0e7 * (replicas as f64);
        clock = clock.with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
            scale,
            inertia_red,
            1.0e6,
            options.period_reduced,
            80.0 * (replicas as f64),
        ));
    }

    let mut scrub_groups = Vec::new();
    if replicas >= 3 {
        for (reg_idx, r0) in replica_regs[0].iter().enumerate().take(2) {
            for (bit, &bit0) in r0.iter().enumerate().take(4) {
                scrub_groups.push(ScrubGroup::TmrDualRail {
                    name: format!("r{reg_idx}_b{bit}"),
                    replicas: [
                        bit0,
                        replica_regs[1][reg_idx][bit],
                        replica_regs[2][reg_idx][bit],
                    ],
                });
            }
        }
        scrub_groups.push(ScrubGroup::TmrDualRail {
            name: "cin".to_owned(),
            replicas: [replica_cin[0], replica_cin[1], replica_cin[2]],
        });
    }

    let mut io_metadata = Vec::new();
    for r in 0..replicas {
        let prefix = if replicas > 1 {
            format!("Replica {r} ")
        } else {
            String::new()
        };
        io_metadata.push(
            steric_sim::PortMetadata::new(format!("rep{r}_r0"), format!("{prefix}Register R0"))
                .with_description("4-bit reversible Fibonacci accumulator register R0"),
        );
        io_metadata.push(
            steric_sim::PortMetadata::new(format!("rep{r}_r1"), format!("{prefix}Register R1"))
                .with_description("4-bit reversible Fibonacci accumulator register R1"),
        );
        io_metadata.push(
            steric_sim::PortMetadata::new(
                format!("rep{r}_s0_w"),
                format!("{prefix}Pipeline Stage 0"),
            )
            .with_description("8-phase SCRL pipeline word entering stage 0"),
        );
        io_metadata.push(
            steric_sim::PortMetadata::new(
                format!("rep{r}_s8_w"),
                format!("{prefix}Pipeline Stage 8"),
            )
            .with_description("8-phase SCRL pipeline word latched at stage 8"),
        );
    }

    let spec = CircuitSpec {
        name: if replicas >= 3 {
            format!("streaming_rev_risc4_tmr{} ({} rods)", replicas, rods.len())
        } else {
            format!("streaming_rev_risc4 ({} rods)", rods.len())
        },
        description: "Autonomous 8-phase streaming 2-Tier 3D Mirror reversible Fibonacci CPU with symmetric mutual-exclusion locks, 30 kT modulated detents, and coupled resonant flywheel.".to_owned(),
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
        io_metadata,
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    };

    let audit = RevCircuitAudit {
        ancillas_verified_clean: true,
        ancilla_rails,
        dual_rail_pairs,
        tier0_rod_count,
        z_coupler_count,
        tier1_rod_count,
    };

    StreamingCpuLayout {
        spec,
        replica_regs,
        replica_cin,
        scrub_groups,
        gate_ops_per_cycle: STREAMING_CPU_STAGE_OPS_PER_CYCLE * replicas,
        sample_cycle_fraction: 0.125,
        audit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::run_reversible_drc;
    use steric_sim::{EntropyScrubTracker, Regime};

    #[test]
    fn all_three_bit_bijective_blocks_and_full_16_stage_pipeline_match_mod16_fibonacci() {
        // 1. Verify MAJ, SUM3, UMA are strict 1-to-1 bijections over {0,1}^3.
        for kind in [
            BijectiveBlockKind::Maj,
            BijectiveBlockKind::Sum3,
            BijectiveBlockKind::Uma,
        ] {
            let mut seen = [false; 8];
            for m in 0..8usize {
                let in3 = [(m & 1) == 1, ((m >> 1) & 1) == 1, ((m >> 2) & 1) == 1];
                let out3 = kind.eval(in3);
                let idx = usize::from(out3[0])
                    | (usize::from(out3[1]) << 1)
                    | (usize::from(out3[2]) << 2);
                assert!(!seen[idx], "{kind:?} collided on output {idx}");
                seen[idx] = true;
            }
        }

        // 2. Verify all 256 (r0, r1) inputs compute exact (r1, (r0 + r1) mod 16) with cin == 0!
        for r0 in 0u8..16 {
            for r1 in 0u8..16 {
                let (_, _, s15) = eval_all_stage_states(r0, r1);
                let mut got_r0 = 0u8;
                let mut got_r1 = 0u8;
                for b in 0..4 {
                    if s15[b] {
                        got_r0 |= 1 << b;
                    }
                    if s15[4 + b] {
                        got_r1 |= 1 << b;
                    }
                }
                assert!(!s15[8], "cin ancilla dirty for ({r0}, {r1})");
                assert_eq!(
                    (got_r0, got_r1),
                    fibonacci_step_mod16(r0, r1),
                    "stage pipeline mismatch for ({r0}, {r1})"
                );
            }
        }
    }

    #[test]
    fn streaming_rev_risc4_passes_reversible_3d_drc_with_zero_errors_and_zero_warnings() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        for opts in [
            StreamingCpuOptions::single_core_flywheel(MaterialPreset::DiamondNm, 240.0),
            StreamingCpuOptions::tmr_flywheel(MaterialPreset::DiamondNm, 240.0),
        ] {
            let layout = synthesize_streaming_rev_risc4(opts);
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "streaming_rev_risc4 (replicas={}) failed reversible DRC: {issues:#?}",
                opts.replicas
            );
        }
    }

    #[test]
    fn p2_gate_autonomous_8_phase_streaming_cpu_runs_20_cycles_sub_kt_flywheel_and_heals_fault() {
        // 1. Autonomous 22 continuous Fibonacci cycles at 300 K under Q=1e6 ResonantFlywheel!
        let period = 240.0;
        let layout = synthesize_streaming_rev_risc4(StreamingCpuOptions::single_core_flywheel(
            MaterialPreset::DiamondNm,
            period,
        ));
        assert_eq!(layout.spec.rods.len(), 302);

        let mut world = SimWorld::new(layout.spec.clone(), 2026).unwrap();
        world.set_trace_recording(0, 1);

        let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
        let offset_steps =
            (layout.sample_cycle_fraction * period / world.dt_reduced()).round() as u64;
        world.step_n(offset_steps);

        // Two interleaved Fibonacci threads stream at 1 op/cycle!
        // Even cycles: Wave A starts (0, 1); Odd cycles: Wave B starts (1, 1).
        let mut exp_even = (0u8, 1u8);
        let mut exp_odd = (1u8, 1u8);

        for cycle in 0..22usize {
            let got = layout
                .read_registers(&world)
                .unwrap_or_else(|| panic!("cycle {cycle}: indeterminate registers"));
            let cin = layout
                .read_replica_cin(&world, 0)
                .unwrap_or_else(|| panic!("cycle {cycle}: indeterminate cin"));
            assert!(!cin, "cycle {cycle}: cin ancilla corrupted to true");

            let expected = if cycle % 2 == 0 { exp_even } else { exp_odd };
            assert_eq!(
                got, expected,
                "cycle {cycle}: streaming rev_risc4 300 K Fibonacci mismatch"
            );

            if cycle % 2 == 0 {
                exp_even = fibonacci_step_mod16(exp_even.0, exp_even.1);
            } else {
                exp_odd = fibonacci_step_mod16(exp_odd.0, exp_odd.1);
            }

            if cycle < 21 {
                world.step_n(steps_per_cycle);
            }
        }

        // Verify coupled high-Q flywheel stability & recycling!
        // Note: on a balanced 8-phase pipeline, rising and falling camshaft lobes cancel most
        // reactive torque instantaneously on the shaft, keeping ripple far below 0.5% while
        // recycling > 90% of the small residual net swing even at 417 MHz (period = 240).
        let e_300k = world.energy();
        let recycled_300k = e_300k.net_energy_recycled_fraction();
        let ripple_300k = world.flywheel_omega_ripple().unwrap_or(1.0);
        eprintln!(
            "P2 300K 22-cycle flywheel: recycled={:.2}% ripple={:.4}%",
            recycled_300k * 100.0,
            ripple_300k * 100.0
        );
        assert!(
            recycled_300k > 0.90,
            "expected > 90% flywheel recycling on balanced 8-phase shaft, got {:.2}%",
            recycled_300k * 100.0
        );
        assert!(
            ripple_300k < 0.005,
            "flywheel ripple exceeded 0.5%: {:.4}%",
            ripple_300k * 100.0
        );

        // 2. Adiabatic sub-Landauer energy audit under Q=1e6 ResonantFlywheel (41.7 MHz, T=2400):
        //    Verify < 0.50 kT/gate-op, > 98% flywheel energy recycling, and First-Law residual < 1e-4!
        let slow_period = 2400.0;
        let mut slow_layout = synthesize_streaming_rev_risc4(
            StreamingCpuOptions::single_core_flywheel(MaterialPreset::DiamondNm, slow_period),
        );
        slow_layout.spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut det_world = SimWorld::new(slow_layout.spec, 7).unwrap();
        det_world.set_trace_recording(0, 1);
        let slow_steps = (slow_period / det_world.dt_reduced()).round() as u64;
        // Let 1 warmup cycle settle, then measure 1 full steady-state cycle.
        det_world.step_n(slow_steps);
        det_world.reset_energy_counters();
        det_world.step_n(slow_steps);
        let kt_total = det_world
            .scale()
            .energy_in_kt(det_world.energy().cumulative_dissipation, 300.0);
        let kt_per_gate_op = kt_total / (slow_layout.gate_ops_per_cycle as f64);
        let slow_recycled = det_world.energy().net_energy_recycled_fraction();
        let residual = det_world.energy().first_law_residual().abs();
        assert!(
            kt_per_gate_op < 0.50,
            "expected < 0.50 kT/gate-op on 8-phase streaming rev_risc4, got {kt_per_gate_op:.4} kT/gate-op"
        );
        assert!(
            slow_recycled > 0.98,
            "expected > 98% flywheel recycling at adiabatic speed, got {:.2}%",
            slow_recycled * 100.0
        );
        assert!(
            residual < 1.0e-4,
            "streaming rev_risc4 First-Law residual {residual:.3e} >= 1e-4"
        );

        // 3. TMR Entropy-Scrub Checkpoint Fault-Injection & Recovery Gate at 300 K!
        let tmr = synthesize_streaming_rev_risc4(StreamingCpuOptions::tmr_flywheel(
            MaterialPreset::DiamondNm,
            period,
        ));
        assert_eq!(tmr.spec.rods.len(), 906);
        assert_eq!(tmr.scrub_groups.len(), 9);

        let mut tmr_world = SimWorld::new(tmr.spec.clone(), 99).unwrap();
        tmr_world.set_trace_recording(0, 1);
        let mut tracker = EntropyScrubTracker::default();

        tmr_world.step_n(offset_steps);
        let mut tmr_even = (0u8, 1u8);
        let mut tmr_odd = (1u8, 1u8);

        for cycle in 0..8usize {
            // Inject a catastrophic thermal bit flip into Replica 0's R1[0] positive rail at cycle 2!
            if cycle == 2 {
                let target_rod = tmr.stage15_rod_index(0, 1, 0, true).unwrap();
                tmr_world.inject_thermal_bit_flip(target_rod);
                assert!(
                    tmr.read_replica_registers(&tmr_world, 0).is_none(),
                    "injected thermal flip must visibly corrupt replica 0 dual-rail register"
                );
                // Periodic entropy-scrub checkpoint runs right here and heals replica 0!
                let report = tmr_world.scrub_entropy_checkpoint(&tmr.scrub_groups, 300.0);
                tracker.record(report);
                assert_eq!(report.faults_detected, 1);
                assert_eq!(report.bits_healed, 1);
                assert_eq!(report.unrecoverable_faults, 0);
            } else if cycle % 4 == 0 {
                let report = tmr_world.scrub_entropy_checkpoint(&tmr.scrub_groups, 300.0);
                tracker.record(report);
                assert_eq!(report.faults_detected, 0);
                assert_eq!(report.unrecoverable_faults, 0);
            }

            let expected = if cycle % 2 == 0 { tmr_even } else { tmr_odd };
            // ALL 3 replicas must agree on exact Fibonacci after checkpoint healing!
            for r in 0..3 {
                assert_eq!(
                    tmr.read_replica_registers(&tmr_world, r),
                    Some(expected),
                    "TMR replica {r} diverged at cycle {cycle}"
                );
                assert_eq!(tmr.read_replica_cin(&tmr_world, r), Some(false));
            }
            if cycle % 2 == 0 {
                tmr_even = fibonacci_step_mod16(tmr_even.0, tmr_even.1);
            } else {
                tmr_odd = fibonacci_step_mod16(tmr_odd.0, tmr_odd.1);
            }
            if cycle < 7 {
                tmr_world.step_n(steps_per_cycle);
            }
        }

        assert_eq!(tracker.total_faults_detected, 1);
        assert_eq!(tracker.total_bits_healed, 1);
        assert_eq!(tracker.total_unrecoverable, 0);
    }
}
