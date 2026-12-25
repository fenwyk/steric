//! Hierarchical Entropy-Scrub / Cooling Checkpoints for large-scale reversible nanomechanical
//! computing (`REVERSIBLE_COMPUTING_PLAN.md §5`, Phase 2 P2).
//!
//! At $10^4\text{–}10^6$ rods running for billions of cycles at $300\text{ K}$, even an
//! exponentially rare Brownian barrier escape ($p_{\text{err}} \sim e^{-\Delta E / k_B T}$) will
//! eventually corrupt a rod and break downstream uncomputation.
//!
//! This module implements periodic majority-vote (TMR) and dual-rail parity scrub checkpoints:
//! every $M$ cycles, a mechanical cooling clamp inspects monitored bit groups, detects single-rail
//! or single-replica thermal bit flips, restores corrupted rods to their exact majority/parity
//! state, clears jam contacts, and accounts honestly for the Landauer syndrome-erasure floor
//! ($\approx k_B T \ln 2$ per syndrome bit) amortized over $M$ reversible cycles
//! ($\Delta Q_{\text{avg}} \ll 10^{-3}\,k_B T/\text{op}$).

use serde::{Deserialize, Serialize};

use crate::reversible::LANDAUER_LIMIT_KT;
use crate::solver::SimWorld;
use crate::units::BOLTZMANN_J_PER_K;

/// A monitored reversible register/bit group protected by an entropy-scrub cooling checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScrubGroup {
    /// Triple-Modular Redundant (TMR) dual-rail bit: 3 independent physical `(pos, neg)` rod pairs
    /// encoding the same logical bit. Tolerates both broken dual-rail pairs (`(0,0)` / `(1,1)`)
    /// and a complete dual-rail inversion (`(1,0) -> (0,1)`) on any single replica.
    TmrDualRail {
        /// Human-readable group name (e.g. `"r0_b0"`).
        name: String,
        /// Three `(pos_rod, neg_rod)` replica pairs.
        replicas: [(usize, usize); 3],
    },
    /// Dual-rail word protected by an even-parity dual-rail bit (`parity = XOR(bits)`).
    /// Detects any single-rail thermal escape (`(0,0)`, `(1,1)`, or indeterminate) across all data
    /// and parity bits and reconstructs the exact bit value from the remaining valid rails.
    DualRailParity {
        /// Human-readable group name (e.g. `"reg_bank_parity"`).
        name: String,
        /// Data bit `(pos_rod, neg_rod)` pairs.
        bits: Vec<(usize, usize)>,
        /// Even-parity `(pos_rod, neg_rod)` pair (`XOR` of all `bits`).
        parity: (usize, usize),
    },
}

/// Configuration for periodic hierarchical entropy-scrub checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EntropyScrubConfig {
    /// Number of reversible clock cycles between cooling checkpoints (`M >= 1`).
    pub interval_cycles: u64,
    /// Thermal bath temperature in Kelvin for Landauer syndrome-erasure accounting (default `300.0`).
    pub temp_k: f64,
}

impl Default for EntropyScrubConfig {
    fn default() -> Self {
        Self {
            interval_cycles: 4,
            temp_k: 300.0,
        }
    }
}

/// Diagnostic and thermodynamic telemetry returned by a single entropy-scrub checkpoint pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ScrubReport {
    /// Total logical bits audited in this checkpoint pass.
    pub checked_bits: usize,
    /// Number of bit/replica faults detected (broken dual-rail complement or TMR disagreement).
    pub faults_detected: usize,
    /// Number of logical bits successfully healed back to valid dual-rail complement.
    pub bits_healed: usize,
    /// Number of individual physical rods restored by the cooling clamp.
    pub rods_restored: usize,
    /// Number of unrecoverable multi-fault groups (must be `0` under single-fault injection).
    pub unrecoverable_faults: usize,
    /// Landauer syndrome-erasure cooling floor (`kT ln 2` per syndrome bit) in units of `kT`.
    pub landauer_syndrome_kt: f64,
    /// Excess mechanical strain/kinetic energy absorbed from jammed rods in units of `kT`.
    pub strain_dumped_kt: f64,
    /// Total thermal dissipation dumped into the bath by this checkpoint in units of `kT`.
    pub total_scrub_kt: f64,
}

/// Running accumulator tracking entropy-scrub checkpoints across multi-cycle simulations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EntropyScrubTracker {
    /// Total number of checkpoint passes executed.
    pub checkpoints_run: u64,
    /// Cumulative thermal faults detected across all checkpoints.
    pub total_faults_detected: u64,
    /// Cumulative logical bits healed across all checkpoints.
    pub total_bits_healed: u64,
    /// Cumulative physical rods restored across all checkpoints.
    pub total_rods_restored: u64,
    /// Cumulative unrecoverable multi-fault events.
    pub total_unrecoverable: u64,
    /// Cumulative Landauer syndrome-erasure + strain-cooling dissipation in `kT`.
    pub total_scrub_kt: f64,
}

impl EntropyScrubTracker {
    /// Records a [`ScrubReport`] into the running totals.
    pub fn record(&mut self, report: ScrubReport) {
        self.checkpoints_run = self.checkpoints_run.saturating_add(1);
        self.total_faults_detected = self
            .total_faults_detected
            .saturating_add(report.faults_detected as u64);
        self.total_bits_healed = self
            .total_bits_healed
            .saturating_add(report.bits_healed as u64);
        self.total_rods_restored = self
            .total_rods_restored
            .saturating_add(report.rods_restored as u64);
        self.total_unrecoverable = self
            .total_unrecoverable
            .saturating_add(report.unrecoverable_faults as u64);
        self.total_scrub_kt += report.total_scrub_kt;
    }

    /// Amortized checkpoint cooling dissipation in `kT / gate-op` over `total_gate_ops`.
    #[must_use]
    pub fn amortized_kt_per_op(&self, total_gate_ops: u64) -> f64 {
        if total_gate_ops == 0 {
            0.0
        } else {
            self.total_scrub_kt / (total_gate_ops as f64)
        }
    }
}

/// Decodes a single dual-rail pair `(pos, neg)` from `world` (`Some(true)` for `(1,0)`,
/// `Some(false)` for `(0,1)`, `None` if broken/corrupted).
fn decode_dual_rail_pair(world: &SimWorld, pos: usize, neg: usize) -> Option<bool> {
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

/// Computes planned `(rod_idx, target_q)` restorations and fault counts for a set of
/// [`ScrubGroup`]s against the current physical state of `world`.
pub(crate) fn evaluate_scrub_plan(
    world: &SimWorld,
    groups: &[ScrubGroup],
) -> (Vec<(usize, f64)>, usize, usize, usize, usize) {
    let mut restorations: Vec<(usize, f64)> = Vec::new();
    let mut checked_bits = 0usize;
    let mut faults_detected = 0usize;
    let mut bits_healed = 0usize;
    let mut unrecoverable = 0usize;

    let queue_pair = |rest: &mut Vec<(usize, f64)>, pos: usize, neg: usize, bit_val: bool| {
        let tgt_p = if bit_val { 1.0 } else { 0.0 };
        let tgt_n = 1.0 - tgt_p;
        if let Some(sp) = world.rod_snapshot(pos)
            && (sp.q - tgt_p).abs() > 0.12
        {
            rest.push((pos, tgt_p));
        }
        if let Some(sn) = world.rod_snapshot(neg)
            && (sn.q - tgt_n).abs() > 0.12
        {
            rest.push((neg, tgt_n));
        }
    };

    for group in groups {
        match group {
            ScrubGroup::TmrDualRail { replicas, .. } => {
                checked_bits += 1;
                let decoded: [Option<bool>; 3] = [
                    decode_dual_rail_pair(world, replicas[0].0, replicas[0].1),
                    decode_dual_rail_pair(world, replicas[1].0, replicas[1].1),
                    decode_dual_rail_pair(world, replicas[2].0, replicas[2].1),
                ];
                let ones = decoded.iter().filter(|&&d| d == Some(true)).count();
                let zeros = decoded.iter().filter(|&&d| d == Some(false)).count();
                let majority = if ones >= 2 {
                    Some(true)
                } else if zeros >= 2 {
                    Some(false)
                } else if ones == 1 && zeros == 0 {
                    Some(true)
                } else if zeros == 1 && ones == 0 {
                    Some(false)
                } else {
                    None
                };

                let Some(true_bit) = majority else {
                    faults_detected += 1;
                    unrecoverable += 1;
                    continue;
                };

                let mut group_had_fault = false;
                for (r_idx, &(pos, neg)) in replicas.iter().enumerate() {
                    if decoded[r_idx] != Some(true_bit) {
                        group_had_fault = true;
                        queue_pair(&mut restorations, pos, neg, true_bit);
                    }
                }
                if group_had_fault {
                    faults_detected += 1;
                    bits_healed += 1;
                }
            }
            ScrubGroup::DualRailParity { bits, parity, .. } => {
                checked_bits += bits.len();
                let mut decoded_bits: Vec<Option<bool>> = Vec::with_capacity(bits.len());
                let mut broken_data: Vec<usize> = Vec::new();
                for (i, &(pos, neg)) in bits.iter().enumerate() {
                    let d = decode_dual_rail_pair(world, pos, neg);
                    if d.is_none() {
                        broken_data.push(i);
                    }
                    decoded_bits.push(d);
                }
                let decoded_par = decode_dual_rail_pair(world, parity.0, parity.1);
                let broken_count = broken_data.len() + usize::from(decoded_par.is_none());

                if broken_count == 0 {
                    // All dual rails intact; check XOR parity consistency.
                    let xor_data = decoded_bits
                        .iter()
                        .fold(false, |acc, d| acc ^ d.unwrap_or(false));
                    if let Some(p_val) = decoded_par
                        && xor_data != p_val
                    {
                        // Single silent inversion (parity mismatch without dual-rail break).
                        faults_detected += 1;
                        unrecoverable += 1;
                    }
                } else if broken_count == 1 {
                    faults_detected += 1;
                    if let Some(&bad_idx) = broken_data.first() {
                        if let Some(p_val) = decoded_par {
                            let mut reconstructed = p_val;
                            for (i, d) in decoded_bits.iter().enumerate() {
                                if i != bad_idx {
                                    reconstructed ^= d.unwrap_or(false);
                                }
                            }
                            let (pos, neg) = bits[bad_idx];
                            queue_pair(&mut restorations, pos, neg, reconstructed);
                            bits_healed += 1;
                        } else {
                            unrecoverable += 1;
                        }
                    } else {
                        // Parity bit itself broke; reconstruct parity from intact data bits.
                        let xor_data = decoded_bits
                            .iter()
                            .fold(false, |acc, d| acc ^ d.unwrap_or(false));
                        queue_pair(&mut restorations, parity.0, parity.1, xor_data);
                        bits_healed += 1;
                    }
                } else {
                    faults_detected += broken_count;
                    unrecoverable += 1;
                }
            }
        }
    }

    (
        restorations,
        checked_bits,
        faults_detected,
        bits_healed,
        unrecoverable,
    )
}

/// Converts a `kT` quantity at `temp_k` into reduced energy units `E / E0`.
pub(crate) fn kt_to_reduced(world: &SimWorld, kt: f64, temp_k: f64) -> f64 {
    let kt_j = BOLTZMANN_J_PER_K * temp_k.max(1.0);
    (kt * kt_j) / world.scale().energy_j().max(1.0e-30)
}

/// Computes the Landauer syndrome-erasure floor in `kT` for `group_count` checked syndrome groups
/// plus `bits_healed` fault-reset erasures (`>= 1` syndrome bit per group).
#[must_use]
pub fn syndrome_landauer_kt(group_count: usize, bits_healed: usize) -> f64 {
    ((group_count + bits_healed) as f64) * LANDAUER_LIMIT_KT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdk0::MaterialPreset;
    use crate::reversible::build_reversible_pipelined_ring;

    #[test]
    fn tmr_entropy_scrub_detects_and_heals_injected_thermal_bit_flip_on_8_phase_ring() {
        // 3 identical TMR replicas of a 1-bit 8-phase reversible Möbius ring (lanes 0, 1, 2).
        let period = 240.0;
        let spec = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &[true, true, true],
            period,
            true,
        );
        let mut world = SimWorld::new(spec, 2026).unwrap();
        world.set_trace_recording(0, 1);

        // Advance to stage 0 hold midpoint (u = 0.25 of cycle 0).
        let hold_steps = (0.25 * period / world.dt_reduced()).round() as u64;
        world.step_n(hold_steps);

        // Stage 0 dual rails across the 3 TMR lanes: (0,1), (16,17), (32,33).
        let groups = [ScrubGroup::TmrDualRail {
            name: "tmr_bit0".to_owned(),
            replicas: [(0, 1), (16, 17), (32, 33)],
        }];

        // Clean pass before fault: 0 faults, 0 rods restored.
        let clean = world.scrub_entropy_checkpoint(&groups, 300.0);
        assert_eq!(clean.faults_detected, 0);
        assert_eq!(clean.rods_restored, 0);
        assert_eq!(clean.unrecoverable_faults, 0);

        // Inject a catastrophic thermal bit flip on lane 0 stage 0 positive rail (rod 0)!
        world.inject_thermal_bit_flip(0);
        let max_pen_fault = world
            .active_contacts()
            .iter()
            .map(|c| c.penetration)
            .fold(0.0_f64, f64::max);
        assert!(
            max_pen_fault > 0.25,
            "injected bit flip should cause deep steric jam penetration, got {max_pen_fault:.4}"
        );

        // Run TMR entropy-scrub checkpoint: MUST detect fault, heal rod 0, clear deep jam, and
        // re-close First-Law residual!
        let healed = world.scrub_entropy_checkpoint(&groups, 300.0);
        assert_eq!(healed.faults_detected, 1);
        assert_eq!(healed.bits_healed, 1);
        assert_eq!(healed.rods_restored, 1);
        assert_eq!(healed.unrecoverable_faults, 0);
        assert!(healed.total_scrub_kt >= LANDAUER_LIMIT_KT);
        let max_pen_after = world
            .active_contacts()
            .iter()
            .map(|c| c.penetration)
            .fold(0.0_f64, f64::max);
        assert!(
            max_pen_after < 0.02,
            "steric jam penetration should clear after entropy-scrub heal, got {max_pen_after:.4}"
        );
        assert!(
            world.energy().first_law_residual().abs() < 1.0e-4,
            "First-Law residual should stay closed after scrub: {:.3e}",
            world.energy().first_law_residual()
        );

        // Continue running 2 full cycles and verify all 3 replicas stay perfectly synchronized!
        let two_cycles = (2.0 * period / world.dt_reduced()).round() as u64;
        world.step_n(two_cycles);
        for &(p, n) in &[(0usize, 1usize), (16, 17), (32, 33)] {
            assert_eq!(
                decode_dual_rail_pair(&world, p, n),
                Some(false),
                "replica ({p},{n}) lost sync after TMR heal"
            );
        }
    }

    #[test]
    fn dual_rail_parity_scrub_reconstructs_corrupted_data_bit() {
        // 4 lanes: 3 data bits (1, 0, 1) + 1 even-parity bit (1 ^ 0 ^ 1 = 0).
        let period = 240.0;
        let spec = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &[true, false, true, false],
            period,
            true,
        );
        let mut world = SimWorld::new(spec, 77).unwrap();
        world.set_trace_recording(0, 1);

        let hold_steps = (0.25 * period / world.dt_reduced()).round() as u64;
        world.step_n(hold_steps);

        // At stage 0 after 1 Möbius inversion: bits are (0, 1, 0) and parity is (1); XOR = 1!
        let groups = [ScrubGroup::DualRailParity {
            name: "word3_parity".to_owned(),
            bits: vec![(0, 1), (16, 17), (32, 33)],
            parity: (48, 49),
        }];

        // Corrupt data bit 1's positive rail (rod 16).
        world.inject_thermal_bit_flip(16);
        let rep = world.scrub_entropy_checkpoint(&groups, 300.0);
        assert_eq!(rep.faults_detected, 1);
        assert_eq!(rep.bits_healed, 1);
        assert_eq!(rep.rods_restored, 1);
        assert_eq!(rep.unrecoverable_faults, 0);
        assert_eq!(decode_dual_rail_pair(&world, 16, 17), Some(true));
    }
}
