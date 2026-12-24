//! `steric-eda`: Mechanical netlist IR, DRC, and (M2-M3) Yosys synthesis + 3D Place & Route.

use serde::{Deserialize, Serialize};
use steric_sim::{CircuitSpec, RodRole};

/// Severity of a mechanical Design Rule Check finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrcSeverity {
    /// Non-fatal margin advisory.
    Warning,
    /// Violation that will cause geometric interference, buckling, or timing failure.
    Error,
}

/// Single mechanical DRC diagnostic item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrcIssue {
    /// Severity level.
    pub severity: DrcSeverity,
    /// Short rule identifier (e.g. `"clear-interlock"`, `"phase-guard"`).
    pub rule: String,
    /// Human-readable description of the finding.
    pub message: String,
}

/// Runs baseline mechanical DRC checks over a [`CircuitSpec`].
#[must_use]
pub fn run_basic_drc(spec: &CircuitSpec) -> Vec<DrcIssue> {
    let mut issues = Vec::new();

    for (idx, rod) in spec.rods.iter().enumerate() {
        if rod.length <= 0.0 {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "rod-length".to_owned(),
                message: format!("rod #{idx} ('{}') has non-positive length", rod.name),
            });
        }
        // Euler buckling heuristic warning for slender single-segment rods (L/w > 25).
        let min_w = rod.cross_section[0].min(rod.cross_section[1]).max(1.0e-4);
        let slenderness = rod.length / min_w;
        if slenderness > 25.0 && rod.segments == 1 && rod.role != RodRole::ClockBar {
            issues.push(DrcIssue {
                severity: DrcSeverity::Warning,
                rule: "slender-rod".to_owned(),
                message: format!(
                    "rod '{}' has L/w = {:.1} with 1 segment; consider axial discretization",
                    rod.name, slenderness
                ),
            });
        }
    }

    for (idx, il) in spec.interlocks.iter().enumerate() {
        if il.rod_a == il.rod_b {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "self-interlock".to_owned(),
                message: format!("interlock #{idx} locks rod {} against itself", il.rod_a),
            });
        }
        if il.a_range[0] >= il.a_range[1] || il.b_range[0] >= il.b_range[1] {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "degenerate-interlock".to_owned(),
                message: format!("interlock #{idx} has empty forbidden interval"),
            });
        }
    }

    issues
}
