//! Smooth multi-phase mechanical power-clock schedules.
//!
//! Supports both:
//! - [`ClockTopology::Retractile`]: Bennett/Drexler reversible cascades where phases ramp up in
//!   order `0..N-1`, hold, and retract in reverse order `N-1..0` for sub-`kT` adiabatic operation.
//! - [`ClockTopology::FourPhasePipelined`]: 4-phase overlapping push-comb and reset-comb pulses
//!   with 18-degree guard bands between adjacent phases for continuous streaming pipelines and
//!   shift registers with active mechanical restoration.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// High-level multi-phase clocking strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockTopology {
    /// Reversible retractile cascade: phases ramp up `0 -> N-1`, hold, and retract `N-1 -> 0`.
    Retractile {
        /// Number of sequential logic phases (`>= 1`).
        num_phases: usize,
    },
    /// 4-phase streaming pipeline with separate push-comb and reset-comb pulses per phase.
    FourPhasePipelined,
}

/// Which clock sub-channel drives a rod segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockChannel {
    /// Bidirectional / main phase waveform `c_p(t) in [0, 1]`.
    Main,
    /// One-sided forward evaluate/push comb `push_p(t) in [0, 1]` (pipelined mode).
    Push,
    /// One-sided backward reset comb `reset_p(t) in [0, 1]` (pipelined mode).
    Reset,
}

/// Complete multi-phase clock configuration in reduced time units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClockSchedule {
    /// Clocking topology.
    pub topology: ClockTopology,
    /// Full clock cycle period in reduced time units (`T0`).
    pub period_reduced: f64,
}

impl ClockSchedule {
    /// Creates a new clock schedule.
    #[must_use]
    pub fn new(topology: ClockTopology, period_reduced: f64) -> Self {
        Self {
            topology,
            period_reduced: period_reduced.max(1.0e-6),
        }
    }

    /// Number of distinct phases in this schedule.
    #[must_use]
    pub const fn num_phases(&self) -> usize {
        match self.topology {
            ClockTopology::Retractile { num_phases } => num_phases,
            ClockTopology::FourPhasePipelined => 4,
        }
    }

    /// Normalized cycle progress `u in [0.0, 1.0)` at reduced time `t`.
    #[must_use]
    pub fn cycle_fraction(&self, t: f64) -> f64 {
        let f = (t / self.period_reduced).rem_euclid(1.0);
        if f >= 1.0 { 0.0 } else { f }
    }

    /// Clock phase angle in degrees `[0.0, 360.0)` at reduced time `t`.
    #[must_use]
    pub fn phase_degrees(&self, t: f64) -> f64 {
        self.cycle_fraction(t) * 360.0
    }

    /// Evaluates the normalized waveform `c(t) in [0.0, 1.0]` for `(phase, channel)`.
    #[must_use]
    pub fn value(&self, phase: usize, channel: ClockChannel, t: f64) -> f64 {
        let u = self.cycle_fraction(t);
        match self.topology {
            ClockTopology::Retractile { num_phases } => {
                let n = num_phases.max(1);
                let p = phase.min(n - 1);
                // Divide [0, 1) into 2*n + 2 equal slots:
                // - slots 0..n: phase p rises in slot p
                // - slot n: all phases hold high
                // - slots n+1..2n+1: phase p falls in slot (2*n - p)
                // - slot 2n+1: all phases rest low
                let total_slots = (2 * n + 2) as f64;
                let s = u * total_slots;
                let rise_start = p as f64;
                let rise_end = rise_start + 1.0;
                let fall_start = (2 * n - p) as f64;
                let fall_end = fall_start + 1.0;
                match channel {
                    ClockChannel::Main | ClockChannel::Push => {
                        raised_cosine_trapezoid(s, rise_start, rise_end, fall_start, fall_end)
                    }
                    ClockChannel::Reset => {
                        // In retractile mode, reset is the inverse fall pulse.
                        if s >= fall_start && s <= fall_end {
                            raised_cosine_pulse((s - fall_start) / (fall_end - fall_start))
                        } else {
                            0.0
                        }
                    }
                }
            }
            ClockTopology::FourPhasePipelined => {
                let p = phase % 4;
                let u_local = (u - 0.25 * (p as f64)).rem_euclid(1.0);
                match channel {
                    // Push comb evaluates during [0.00, 0.24]: rises 0->1 over [0.00, 0.12],
                    // retracts 1->0 over [0.12, 0.24]. Predecessor (p-1) sits in its undisturbed
                    // detent window [0.25, 0.49] the entire time.
                    ClockChannel::Push => {
                        if (0.0..0.24).contains(&u_local) {
                            raised_cosine_pulse(u_local / 0.24)
                        } else {
                            0.0
                        }
                    }
                    // Reset comb retracts rod 1->0 during [0.52, 0.76]: successor (p+1) finished
                    // evaluating at local 0.49, leaving a clean guard band before reset starts.
                    ClockChannel::Reset => {
                        if (0.52..0.76).contains(&u_local) {
                            raised_cosine_pulse((u_local - 0.52) / 0.24)
                        } else {
                            0.0
                        }
                    }
                    // Main envelope (for visual phase indicator or bidirectional clock combs):
                    // rises [0.00, 0.18], holds [0.18, 0.50], falls [0.50, 0.68].
                    ClockChannel::Main => raised_cosine_trapezoid(u_local, 0.0, 0.18, 0.50, 0.68),
                }
            }
        }
    }
}

/// Smooth $C^1$ raised-cosine trapezoid in `[0, 1]`.
#[must_use]
fn raised_cosine_trapezoid(
    x: f64,
    rise_start: f64,
    rise_end: f64,
    fall_start: f64,
    fall_end: f64,
) -> f64 {
    if x <= rise_start || x >= fall_end {
        0.0
    } else if x < rise_end {
        let s = (x - rise_start) / (rise_end - rise_start);
        0.5 * (1.0 - (PI * s).cos())
    } else if x <= fall_start {
        1.0
    } else {
        let s = (x - fall_start) / (fall_end - fall_start);
        0.5 * (1.0 + (PI * s).cos())
    }
}

/// Smooth $C^1$ raised-cosine pulse `0 -> 1 -> 0` on `s in [0, 1]`.
#[must_use]
fn raised_cosine_pulse(s: f64) -> f64 {
    if !(0.0..=1.0).contains(&s) {
        0.0
    } else {
        0.5 * (1.0 - (2.0 * PI * s).cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retractile_order_holds_and_retracts_in_reverse() {
        let clk = ClockSchedule::new(ClockTopology::Retractile { num_phases: 2 }, 10.0);
        // Total slots = 6. Phase 0 rises [0,1], holds [1,4], falls [4,5].
        // Phase 1 rises [1,2], holds [2,3], falls [3,4].
        assert!(clk.value(0, ClockChannel::Main, 0.0) < 1e-12);
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 1.5 / 6.0) - 1.0).abs() < 1e-12);
        // At slot 2.5 both are high.
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 2.5 / 6.0) - 1.0).abs() < 1e-12);
        assert!((clk.value(1, ClockChannel::Main, 10.0 * 2.5 / 6.0) - 1.0).abs() < 1e-12);
        // At slot 4.0 phase 1 has retracted while phase 0 is still high.
        assert!((clk.value(0, ClockChannel::Main, 10.0 * 4.0 / 6.0) - 1.0).abs() < 1e-12);
        assert!(clk.value(1, ClockChannel::Main, 10.0 * 4.0 / 6.0) < 1e-12);
    }

    #[test]
    fn four_phase_push_and_reset_have_clean_guard_bands() {
        let clk = ClockSchedule::new(ClockTopology::FourPhasePipelined, 1.0);
        // Verify that whenever phase (p+1) push is active, phase p push AND reset are zero.
        for i in 0..1000 {
            let t = i as f64 / 1000.0;
            for p in 0..4 {
                let next_p = (p + 1) % 4;
                if clk.value(next_p, ClockChannel::Push, t) > 0.0 {
                    assert_eq!(
                        clk.value(p, ClockChannel::Push, t),
                        0.0,
                        "phase {p} push overlaps phase {next_p} push at t={t}"
                    );
                    assert_eq!(
                        clk.value(p, ClockChannel::Reset, t),
                        0.0,
                        "phase {p} reset overlaps phase {next_p} push at t={t}"
                    );
                }
            }
        }
    }
}
