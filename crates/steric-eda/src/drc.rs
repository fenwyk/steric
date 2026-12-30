//! Mechanical Design Rule Checking (DRC) and physical layout statistics for `PDK-0`.
//!
//! Verifies:
//! - Swept 3D AABB rod-body clearance across full `[0, 1]` stroke
//! - Swept 3D AABB unplanned knob-vs-knob interference between non-interlocked rods
//! - Euler slenderness / buckling heuristics
//! - Fan-out force budget
//! - Clock-topology reset safety (rejecting non-inverting locks in forward-reset pipelines)

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use steric_sim::{Axis, CircuitSpec, ClockTopology, MotionKind, Regime, RodRole};

use crate::gdsii::{GdsiiExportOptions, Pdk2ProcessStack, audit_pdk2_2d_overlaps};
use crate::mirror_pnr::RevCircuitAudit;
use crate::pdk::{Pdk0Rules, Pdk2MemsRules};

/// Per-phase dual-rail load symmetry audit report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualRailBalanceReport {
    /// Number of clock phases audited.
    pub num_phases: usize,
    /// Active non-input rod count per clock phase.
    pub rods_per_phase: Vec<usize>,
    /// Number of verified complementary `(pos, neg)` dual-rail pairs.
    pub dual_rail_pair_count: usize,
    /// Number of unpaired active rods whose phase contains an odd rod count.
    pub unbalanced_phase_count: usize,
    /// Maximum load imbalance (odd-parity rod residual) across all phases (`0` = perfectly paired).
    pub max_phase_imbalance: usize,
}

/// Audits dual-rail phase balance across all clock phases of a reversible [`CircuitSpec`].
#[must_use]
pub fn audit_dual_rail_balance(
    spec: &CircuitSpec,
    audit: &RevCircuitAudit,
) -> DualRailBalanceReport {
    let num_phases = spec.clock.num_phases().max(1);
    let mut rods_per_phase = vec![0usize; num_phases];
    for r in &spec.rods {
        if matches!(r.role, RodRole::Input | RodRole::ClockBar) {
            continue;
        }
        let p = r.phase % num_phases;
        rods_per_phase[p] += 1;
    }

    let mut unbalanced_phase_count = 0usize;
    let mut max_phase_imbalance = 0usize;
    for &count in &rods_per_phase {
        let rem = count % 2;
        if rem != 0 {
            unbalanced_phase_count += 1;
            max_phase_imbalance = max_phase_imbalance.max(rem);
        }
    }

    DualRailBalanceReport {
        num_phases,
        rods_per_phase,
        dual_rail_pair_count: audit.dual_rail_pairs.len(),
        unbalanced_phase_count,
        max_phase_imbalance,
    }
}

/// Runs the full reversible mechanical DRC suite:
/// - All 4-layer swept-AABB 3D body, knob, Z-coupler pin, and `PDK-1` crank clearance checks
/// - Static Uncompute Balance Check (verifies every ancilla wire is uncomputed with zero orphaned garbage)
/// - Dual-Rail Load Symmetry Audit across all clock phases
#[must_use]
pub fn run_reversible_drc(
    spec: &CircuitSpec,
    rules: Pdk0Rules,
    audit: &RevCircuitAudit,
) -> Vec<DrcIssue> {
    let mut issues = run_full_drc(spec, rules);

    // 1. Static Uncompute Balance Check: reject orphaned ancilla garbage statically before simulation!
    if !audit.ancillas_verified_clean {
        issues.push(DrcIssue {
            severity: DrcSeverity::Error,
            rule: "unbalanced-ancilla".to_owned(),
            message: "reversible netlist leaves one or more ancilla wires un-uncomputed (orphaned garbage)".to_owned(),
        });
    }
    for (name, pos_rod, neg_rod) in &audit.ancilla_rails {
        let Some(rp) = spec.rods.get(*pos_rod) else {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "missing-ancilla-rod".to_owned(),
                message: format!("ancilla '{name}' positive rail rod #{pos_rod} missing"),
            });
            continue;
        };
        let Some(rn) = spec.rods.get(*neg_rod) else {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "missing-ancilla-rod".to_owned(),
                message: format!("ancilla '{name}' negative rail rod #{neg_rod} missing"),
            });
            continue;
        };
        if rp.phase != rn.phase {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "ancilla-phase-skew".to_owned(),
                message: format!(
                    "ancilla '{name}' dual rails have mismatched phases ({} vs {})",
                    rp.phase, rn.phase
                ),
            });
        }
    }

    // 2. Dual-Rail Load Symmetry Audit across all clock phases.
    let balance = audit_dual_rail_balance(spec, audit);
    if balance.unbalanced_phase_count > 0 {
        issues.push(DrcIssue {
            severity: DrcSeverity::Warning,
            rule: "dual-rail-imbalance".to_owned(),
            message: format!(
                "{} of {} clock phases have unpaired single-rail rod count (max imbalance {})",
                balance.unbalanced_phase_count, balance.num_phases, balance.max_phase_imbalance
            ),
        });
    }

    // 3. Z-coupler & knob-vs-non-interlocked-rod-body swept clearance check.
    let mut interlocked_pairs: HashSet<(usize, usize)> = HashSet::new();
    for il in &spec.interlocks {
        interlocked_pairs.insert((il.rod_a.min(il.rod_b), il.rod_a.max(il.rod_b)));
    }
    let rod_aabbs: Vec<Aabb> = spec.rods.iter().map(swept_rod_aabb).collect();
    for k in &spec.knobs {
        let Some(owner) = spec.rods.get(k.rod) else {
            continue;
        };
        let kbox = swept_knob_aabb(owner, k.local_offset, k.size);
        for (rb, &rbox) in rod_aabbs.iter().enumerate() {
            if rb == k.rod {
                continue;
            }
            let pair = (k.rod.min(rb), k.rod.max(rb));
            if interlocked_pairs.contains(&pair) {
                continue;
            }
            if aabb_violates_clearance(kbox, rbox, 0.02) {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "knob-rod-collision".to_owned(),
                    message: format!(
                        "knob/Z-coupler on '{}' clips non-interlocked rod body '{}'",
                        owner.name, spec.rods[rb].name
                    ),
                });
            }
        }
    }

    issues
}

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
    /// Short rule identifier (e.g. `"swept-body-collision"`, `"fanout-budget"`).
    pub rule: String,
    /// Human-readable description of the finding.
    pub message: String,
}

/// Summary physical metrics for a synthesized or hand-built [`CircuitSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayoutStats {
    /// Total moving rods.
    pub rod_count: usize,
    /// Total mechanical knobs / stop lugs.
    pub knob_count: usize,
    /// Total 2-body steric interlocks.
    pub interlock_count: usize,
    /// Total axial lumped degrees of freedom.
    pub total_segments: usize,
    /// Number of clock phases.
    pub num_phases: usize,
    /// Maximum rod length in stroke units.
    pub max_rod_length_stroke: f32,
    /// Maximum fan-out (interlocks driven by any single rod).
    pub max_fanout: usize,
    /// Bounding box extents `[dx, dy, dz]` in stroke units.
    pub bbox_stroke: [f32; 3],
    /// Bounding volume in SI cubic meters.
    pub volume_m3: f64,
    /// Total moving mass in SI kilograms.
    pub total_mass_kg: f64,
}

/// Computes physical area/volume, mass, DOF, and fan-out metrics for a [`CircuitSpec`].
#[must_use]
pub fn compute_layout_stats(spec: &CircuitSpec) -> LayoutStats {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut total_segments = 0usize;
    let mut max_len = 0.0_f32;
    let mut total_mass_kg = 0.0_f64;

    for r in &spec.rods {
        total_segments += r.segments;
        max_len = max_len.max(r.length);
        total_mass_kg += r.mass_kg;
        let (lo, hi) = swept_rod_aabb(r);
        for ax in 0..3 {
            min_p[ax] = min_p[ax].min(lo[ax]);
            max_p[ax] = max_p[ax].max(hi[ax]);
        }
        for (clo, chi) in swept_crank_aabbs(r) {
            for ax in 0..3 {
                min_p[ax] = min_p[ax].min(clo[ax]);
                max_p[ax] = max_p[ax].max(chi[ax]);
            }
        }
    }

    let bbox_stroke = if min_p[0].is_finite() {
        [
            max_p[0] - min_p[0],
            max_p[1] - min_p[1],
            max_p[2] - min_p[2],
        ]
    } else {
        [0.0; 3]
    };

    let l0 = spec.scale.length_m;
    let volume_m3 =
        (bbox_stroke[0] as f64 * l0) * (bbox_stroke[1] as f64 * l0) * (bbox_stroke[2] as f64 * l0);

    let mut fanout = vec![0usize; spec.rods.len()];
    for il in &spec.interlocks {
        if let Some(c) = fanout.get_mut(il.rod_a) {
            *c += 1;
        }
    }
    let max_fanout = fanout.into_iter().max().unwrap_or(0);

    LayoutStats {
        rod_count: spec.rods.len(),
        knob_count: spec.knobs.len(),
        interlock_count: spec.interlocks.len(),
        total_segments,
        num_phases: spec.clock.num_phases(),
        max_rod_length_stroke: max_len,
        max_fanout,
        bbox_stroke,
        volume_m3,
        total_mass_kg,
    }
}

/// Runs full mechanical DRC (3D swept clearance, unplanned knob collisions, slenderness, fan-out,
/// and clock-reset safety) against `rules`.
#[must_use]
pub fn run_full_drc(spec: &CircuitSpec, rules: Pdk0Rules) -> Vec<DrcIssue> {
    let mut issues = Vec::new();

    // 1. Per-rod structural & buckling rules.
    for (idx, rod) in spec.rods.iter().enumerate() {
        if rod.length <= 0.0 {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "rod-length".to_owned(),
                message: format!("rod #{idx} ('{}') has non-positive length", rod.name),
            });
        }
        let min_w = rod.cross_section[0].min(rod.cross_section[1]).max(1.0e-4);
        let slenderness = rod.length / min_w;
        if slenderness > rules.max_slenderness_single_seg
            && rod.segments == 1
            && rod.role != RodRole::ClockBar
        {
            issues.push(DrcIssue {
                severity: DrcSeverity::Warning,
                rule: "slender-rod".to_owned(),
                message: format!(
                    "rod '{}' has L/w = {:.1} with 1 segment; discretize into axial segments",
                    rod.name, slenderness
                ),
            });
        }
    }

    // 2. Interlock structural & clock-reset-safety checks.
    let mut interlocked_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut fanout = vec![0usize; spec.rods.len()];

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
        if spec.clock.topology == ClockTopology::FourPhasePipelined && il.a_range[0] < 0.0 {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "pipelined-reset-collision".to_owned(),
                message: format!(
                    "interlock #{idx} uses non-inverting BlockOnZero lock (a_range[0]={:.2}) in FourPhasePipelined mode; use Retractile or inverting locks",
                    il.a_range[0]
                ),
            });
        }
        let pair = (il.rod_a.min(il.rod_b), il.rod_a.max(il.rod_b));
        interlocked_pairs.insert(pair);
        if let Some(c) = fanout.get_mut(il.rod_a) {
            *c += 1;
        }
    }

    for (rod_idx, &fo) in fanout.iter().enumerate() {
        if fo > rules.max_fanout
            && let Some(r) = spec.rods.get(rod_idx)
        {
            issues.push(DrcIssue {
                severity: DrcSeverity::Warning,
                rule: "fanout-budget".to_owned(),
                message: format!(
                    "rod '{}' drives {fo} downstream locks (recommended max {})",
                    r.name, rules.max_fanout
                ),
            });
        }
    }

    // 3. Swept 3D AABB collision check across ALL rod body pairs over q in [0, 1].
    let rod_aabbs: Vec<Aabb> = spec.rods.iter().map(swept_rod_aabb).collect();
    let clearance = rules.min_body_clearance;
    for i in 0..rod_aabbs.len() {
        for j in (i + 1)..rod_aabbs.len() {
            if aabb_violates_clearance(rod_aabbs[i], rod_aabbs[j], clearance) {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "swept-body-collision".to_owned(),
                    message: format!(
                        "rods '{}' and '{}' violate {:.2}-stroke body clearance across [0, 1] travel",
                        spec.rods[i].name, spec.rods[j].name, clearance
                    ),
                });
            }
        }
    }

    // 4. Swept 3D AABB check for unplanned knob-vs-knob collisions between non-interlocked rods.
    let knob_aabbs: Vec<(usize, Aabb)> = spec
        .knobs
        .iter()
        .filter_map(|k| {
            let rod = spec.rods.get(k.rod)?;
            Some((k.rod, swept_knob_aabb(rod, k.local_offset, k.size)))
        })
        .collect();

    for i in 0..knob_aabbs.len() {
        for j in (i + 1)..knob_aabbs.len() {
            let (ra, box_a) = knob_aabbs[i];
            let (rb, box_b) = knob_aabbs[j];
            if ra == rb {
                continue;
            }
            let pair = (ra.min(rb), ra.max(rb));
            if interlocked_pairs.contains(&pair) {
                continue;
            }
            if aabb_violates_clearance(box_a, box_b, 0.02) {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "unplanned-knob-collision".to_owned(),
                    message: format!(
                        "knobs on non-interlocked rods '{}' and '{}' overlap in swept travel",
                        spec.rods[ra].name, spec.rods[rb].name
                    ),
                });
            }
        }
    }

    // 5. Swept 3D AABB clearance check for PDK-1 parallel-crank arms (crank-vs-crank & crank-vs-bar).
    let mut crank_aabbs: Vec<(usize, usize, Aabb)> = Vec::new();
    for (rod_idx, rod) in spec.rods.iter().enumerate() {
        for (arm_idx, aabb) in swept_crank_aabbs(rod).into_iter().enumerate() {
            crank_aabbs.push((rod_idx, arm_idx, aabb));
        }
    }
    for i in 0..crank_aabbs.len() {
        let (ra, aa, box_a) = crank_aabbs[i];
        for (rb, ab, box_b) in crank_aabbs.iter().copied().skip(i + 1) {
            if aabb_violates_clearance(box_a, box_b, clearance) {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "crank-arm-collision".to_owned(),
                    message: format!(
                        "crank arm #{aa} on '{}' collides with crank arm #{ab} on '{}' across [0, 1] sweep",
                        spec.rods[ra].name, spec.rods[rb].name
                    ),
                });
            }
        }
        for (rb, &rod_box) in rod_aabbs.iter().enumerate() {
            if aabb_violates_clearance(box_a, rod_box, clearance) {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "crank-bar-collision".to_owned(),
                    message: format!(
                        "crank arm #{aa} on '{}' collides with rod body '{}'",
                        spec.rods[ra].name, spec.rods[rb].name
                    ),
                });
            }
        }
    }

    issues
}

/// Runs the `PDK-2` monolithic SOI silicon MEMS flexure DRC suite:
/// - All base 3D swept-AABB clearances tightened to the physical DRIE `min_etch_release_clearance_um`
/// - Enforces [`Regime::MemsFlexure`] (zero sliding Coulomb friction)
/// - Enforces lithographic flexure beam width and aspect ratio (`L_b / w`) bounds
/// - Rejects sliding-contact guide sleeves (`forbid_sliding_guides`) and loose rotary pin joints
///   (`forbid_rotary_pins`)
/// - Warns when any monolithic shuttle exceeds `max_shuttle_length_um` (release stiction / bow risk)
#[must_use]
pub fn run_pdk2_mems_drc(spec: &CircuitSpec, rules: Pdk2MemsRules) -> Vec<DrcIssue> {
    let mut base_rules = rules.base;
    let l0_um = (spec.scale.length_m * 1.0e6) as f32;
    if l0_um > 1.0e-6 {
        let etch_stroke = rules.min_etch_release_clearance_um / l0_um;
        base_rules.min_body_clearance = base_rules.min_body_clearance.max(etch_stroke);
    }

    let mut issues = run_full_drc(spec, base_rules);

    // 1. Require monolithic compliant flexure physics (no sliding Coulomb friction).
    match spec.regime {
        Regime::MemsFlexure {
            flexure_stiffness_npm,
            flexure_beam_width_um,
            flexure_beam_length_um,
            ..
        } => {
            if flexure_stiffness_npm <= 0.0 || !flexure_stiffness_npm.is_finite() {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "mems-flexure-stiffness".to_owned(),
                    message: format!(
                        "PDK-2 flexure stiffness must be finite and > 0 N/m (got {flexure_stiffness_npm})"
                    ),
                });
            }
            if (flexure_beam_width_um as f32) < rules.min_flexure_beam_width_um {
                issues.push(DrcIssue {
                    severity: DrcSeverity::Error,
                    rule: "mems-flexure-width".to_owned(),
                    message: format!(
                        "flexure beam width {:.3} um is below minimum lithographic feature {:.3} um",
                        flexure_beam_width_um, rules.min_flexure_beam_width_um
                    ),
                });
            }
            if flexure_beam_width_um > 0.0 {
                let ar = (flexure_beam_length_um / flexure_beam_width_um) as f32;
                if ar < rules.min_flexure_aspect_ratio || ar > rules.max_flexure_aspect_ratio {
                    issues.push(DrcIssue {
                        severity: DrcSeverity::Error,
                        rule: "mems-flexure-aspect-ratio".to_owned(),
                        message: format!(
                            "flexure aspect ratio L/w = {ar:.1} outside allowed [{:.1}, {:.1}]",
                            rules.min_flexure_aspect_ratio, rules.max_flexure_aspect_ratio
                        ),
                    });
                }
            }
        }
        other => {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "mems-regime-required".to_owned(),
                message: format!(
                    "PDK-2 silicon MEMS requires Regime::MemsFlexure (zero sliding friction), found {other:?}"
                ),
            });
        }
    }

    // 2. Enforce zero sliding-contact guide sleeves.
    if rules.forbid_sliding_guides && !spec.guides.is_empty() {
        issues.push(DrcIssue {
            severity: DrcSeverity::Error,
            rule: "mems-sliding-guide-forbidden".to_owned(),
            message: format!(
                "PDK-2 monolithic flexures forbid sliding guide channels (found {} guides)",
                spec.guides.len()
            ),
        });
    }

    // 3. Enforce monolithic planar linear flexures (forbid loose 3D rotary/crank pins) & shuttle span.
    for (idx, rod) in spec.rods.iter().enumerate() {
        if rules.forbid_rotary_pins && !matches!(rod.motion, MotionKind::Linear(_)) {
            issues.push(DrcIssue {
                severity: DrcSeverity::Error,
                rule: "mems-rotary-pin-forbidden".to_owned(),
                message: format!(
                    "rod #{idx} ('{}') uses {:?}; PDK-2 monolithic SOI DRIE requires Linear flexure suspension",
                    rod.name, rod.motion
                ),
            });
        }
        let len_um = rod.length * l0_um;
        if len_um > rules.max_shuttle_length_um {
            issues.push(DrcIssue {
                severity: DrcSeverity::Warning,
                rule: "mems-shuttle-stiction-length".to_owned(),
                message: format!(
                    "shuttle '{}' length {:.1} um exceeds {:.1} um release-stiction limit",
                    rod.name, len_um, rules.max_shuttle_length_um
                ),
            });
        }
    }

    issues
}

/// Runs `PDK-2` MEMS DRC plus real 2D inter-polygon mask overlap checks for a specific foundry
/// [`Pdk2ProcessStack`] (`MultiPolySurface`, `PolyMumps`, or `PlanarSoi`).
#[must_use]
pub fn run_pdk2_mems_drc_for_stack(
    spec: &CircuitSpec,
    rules: Pdk2MemsRules,
    stack: Pdk2ProcessStack,
) -> Vec<DrcIssue> {
    let mut issues = run_pdk2_mems_drc(spec, rules);
    let mut opts = GdsiiExportOptions::for_stack(spec, stack);
    if stack != Pdk2ProcessStack::PolyMumps {
        opts.rules = rules;
    }
    let overlap = audit_pdk2_2d_overlaps(spec, &opts);
    if overlap.planar_xy_crossovers > 0 {
        issues.push(DrcIssue {
            severity: DrcSeverity::Error,
            rule: "mems-planar-soi-crossover".to_owned(),
            message: format!(
                "{} X/Y shuttle crossovers share Layer 1/0 on Planar SOI (would weld shuttles together; switch to Multi-Poly Surface stack)",
                overlap.planar_xy_crossovers
            ),
        });
    }
    if overlap.same_layer_shuttle_overlaps > 0 {
        issues.push(DrcIssue {
            severity: DrcSeverity::Error,
            rule: "mems-same-layer-short".to_owned(),
            message: format!(
                "{} same-layer structural shuttle overlaps detected in 2D mask projection",
                overlap.same_layer_shuttle_overlaps
            ),
        });
    }
    if overlap.flexure_comb_overlaps > 0 {
        issues.push(DrcIssue {
            severity: DrcSeverity::Warning,
            rule: "mems-2d-flexure-comb-overlap".to_owned(),
            message: format!(
                "{} drawn folded-beam flexure or comb-drive footprints overlap neighboring shuttles in 2D",
                overlap.flexure_comb_overlaps
            ),
        });
    }
    issues
}

type Aabb = ([f32; 3], [f32; 3]);

fn swept_crank_aabbs(r: &steric_sim::RodSpec) -> Vec<Aabb> {
    let MotionKind::ParallelCrank {
        pivots,
        crank_radius,
        angle_start_rad,
        angle_sweep_rad,
    } = r.motion
    else {
        return Vec::new();
    };
    let hw = 0.11_f32;
    let hh = 0.08_f32;
    let mut out = Vec::with_capacity(2);
    for pivot in pivots {
        let mut min_x = pivot[0];
        let mut max_x = pivot[0];
        let mut min_y = pivot[1];
        let mut max_y = pivot[1];
        for q in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let theta = angle_start_rad + q * angle_sweep_rad;
            let (s, c) = theta.sin_cos();
            let tx = pivot[0] + crank_radius * c;
            let ty = pivot[1] + crank_radius * s;
            min_x = min_x.min(tx);
            max_x = max_x.max(tx);
            min_y = min_y.min(ty);
            max_y = max_y.max(ty);
        }
        out.push((
            [min_x - hw, min_y - hw, pivot[2] - hh],
            [max_x + hw, max_y + hw, pivot[2] + hh],
        ));
    }
    out
}

fn parallel_crank_shift_bounds(
    crank_radius: f32,
    angle_start_rad: f32,
    angle_sweep_rad: f32,
) -> ([f32; 2], [f32; 2]) {
    let (s0, c0) = angle_start_rad.sin_cos();
    let mut min_dx = 0.0_f32;
    let mut max_dx = 0.0_f32;
    let mut min_dy = 0.0_f32;
    let mut max_dy = 0.0_f32;
    for q in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        let (s1, c1) = (angle_start_rad + q * angle_sweep_rad).sin_cos();
        let dx = crank_radius * (c1 - c0);
        let dy = crank_radius * (s1 - s0);
        min_dx = min_dx.min(dx);
        max_dx = max_dx.max(dx);
        min_dy = min_dy.min(dy);
        max_dy = max_dy.max(dy);
    }
    ([min_dx, min_dy], [max_dx, max_dy])
}

fn swept_rod_aabb(r: &steric_sim::RodSpec) -> Aabb {
    let hw = 0.5 * r.cross_section[0];
    let hh = 0.5 * r.cross_section[1];
    match r.motion {
        MotionKind::Linear(axis) => match axis {
            Axis::X => (
                [r.origin[0], r.origin[1] - hw, r.origin[2] - hh],
                [
                    r.origin[0] + r.length + 1.0,
                    r.origin[1] + hw,
                    r.origin[2] + hh,
                ],
            ),
            Axis::Y => (
                [r.origin[0] - hw, r.origin[1], r.origin[2] - hh],
                [
                    r.origin[0] + hw,
                    r.origin[1] + r.length + 1.0,
                    r.origin[2] + hh,
                ],
            ),
            Axis::Z => (
                [r.origin[0] - hw, r.origin[1] - hh, r.origin[2]],
                [
                    r.origin[0] + hw,
                    r.origin[1] + hh,
                    r.origin[2] + r.length + 1.0,
                ],
            ),
        },
        MotionKind::Rotary {
            pivot,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let x0 = r.origin[0];
            let x1 = r.origin[0] + r.length;
            let y0 = r.origin[1] - hw;
            let y1 = r.origin[1] + hw;
            let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for q in [0.0_f32, 0.5, 1.0] {
                let theta = angle_start_rad + q * angle_sweep_rad;
                let (s, c) = theta.sin_cos();
                for [cx, cy] in corners {
                    let rx = cx - pivot[0];
                    let ry = cy - pivot[1];
                    let wx = pivot[0] + c * rx - s * ry;
                    let wy = pivot[1] + s * rx + c * ry;
                    min_x = min_x.min(wx);
                    max_x = max_x.max(wx);
                    min_y = min_y.min(wy);
                    max_y = max_y.max(wy);
                }
            }
            (
                [min_x, min_y, r.origin[2] - hh],
                [max_x, max_y, r.origin[2] + hh],
            )
        }
        MotionKind::ParallelCrank {
            crank_radius,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let (dmin, dmax) =
                parallel_crank_shift_bounds(crank_radius, angle_start_rad, angle_sweep_rad);
            let (lo, hi) = match r.axis {
                Axis::X => (
                    [r.origin[0], r.origin[1] - hw, r.origin[2] - hh],
                    [r.origin[0] + r.length, r.origin[1] + hw, r.origin[2] + hh],
                ),
                Axis::Y => (
                    [r.origin[0] - hw, r.origin[1], r.origin[2] - hh],
                    [r.origin[0] + hw, r.origin[1] + r.length, r.origin[2] + hh],
                ),
                Axis::Z => (
                    [r.origin[0] - hw, r.origin[1] - hh, r.origin[2]],
                    [r.origin[0] + hw, r.origin[1] + hh, r.origin[2] + r.length],
                ),
            };
            (
                [lo[0] + dmin[0], lo[1] + dmin[1], lo[2]],
                [hi[0] + dmax[0], hi[1] + dmax[1], hi[2]],
            )
        }
    }
}

fn swept_knob_aabb(
    r: &steric_sim::RodSpec,
    local_offset: [f32; 3],
    size: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let cx = r.origin[0] + local_offset[0];
    let cy = r.origin[1] + local_offset[1];
    let cz = r.origin[2] + local_offset[2];
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];

    match r.motion {
        MotionKind::Linear(axis) => {
            let lo = [cx - hx, cy - hy, cz - hz];
            let mut hi = [cx + hx, cy + hy, cz + hz];
            match axis {
                Axis::X => hi[0] += 1.0,
                Axis::Y => hi[1] += 1.0,
                Axis::Z => hi[2] += 1.0,
            }
            (lo, hi)
        }
        MotionKind::Rotary {
            pivot,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let rx = cx - pivot[0];
            let ry = cy - pivot[1];
            for q in [0.0_f32, 0.5, 1.0] {
                let theta = angle_start_rad + q * angle_sweep_rad;
                let (s, c) = theta.sin_cos();
                let wx = pivot[0] + c * rx - s * ry;
                let wy = pivot[1] + s * rx + c * ry;
                min_x = min_x.min(wx - hx);
                max_x = max_x.max(wx + hx);
                min_y = min_y.min(wy - hy);
                max_y = max_y.max(wy + hy);
            }
            ([min_x, min_y, cz - hz], [max_x, max_y, cz + hz])
        }
        MotionKind::ParallelCrank {
            crank_radius,
            angle_start_rad,
            angle_sweep_rad,
            ..
        } => {
            let (dmin, dmax) =
                parallel_crank_shift_bounds(crank_radius, angle_start_rad, angle_sweep_rad);
            (
                [cx - hx + dmin[0], cy - hy + dmin[1], cz - hz],
                [cx + hx + dmax[0], cy + hy + dmax[1], cz + hz],
            )
        }
    }
}

fn aabb_violates_clearance(
    a: ([f32; 3], [f32; 3]),
    b: ([f32; 3], [f32; 3]),
    clearance: f32,
) -> bool {
    let pad = 0.5 * clearance;
    for ax in 0..3 {
        if a.1[ax] + pad <= b.0[ax] - pad || b.1[ax] + pad <= a.0[ax] - pad {
            return false;
        }
    }
    true
}
