//! Smooth 2D rounded-rectangle steric exclusion potential and analytic force gradients.
//!
//! A steric interlock between two rods `A` and `B` defines a forbidden rectangle
//! `[a_lo, a_hi] x [b_lo, b_hi]` in `(q_a, q_b)` configuration space with bevel radius `r_c`.
//! Penetration `p > 0` into the forbidden box yields a $C^1$-smooth repulsive force obeying
//! Newton's third law, supporting both linear Hookean (`F = k1 * p`) and conservative cubic
//! anharmonic (`F = k1 * p + k3 * p^3`) contact walls calibrated to atomistic MD/MLIP PMFs.

use serde::{Deserialize, Serialize};

/// Repulsive force-displacement law applied on steric interlock penetration `p > 0` (in strokes).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum StericWallLaw {
    /// Pure Hookean linear contact wall: `F(p) = k1 * p`, `U(p) = 0.5 * k1 * p^2`.
    #[default]
    Linear,
    /// Conservative cubic anharmonic contact wall capturing upward Pauli/LJ steric curvature:
    /// `F(p) = k1 * (p + beta * p^3)`, `U(p) = k1 * (0.5 * p^2 + 0.25 * beta * p^4)`,
    /// where `beta = (k3_npm3 * L0^2) / k1_npm` is the dimensionless cubic ratio per `stroke^2`.
    AnharmonicCubic {
        /// Dimensionless cubic stiffness ratio `beta = (k3 * L0^2) / k1 >= 0.0` (per `stroke^2`).
        cubic_ratio_per_stroke2: f64,
    },
}

impl StericWallLaw {
    /// Returns the dimensionless cubic anharmonic ratio `beta >= 0.0` (`0.0` for [`Self::Linear`]).
    #[must_use]
    pub fn cubic_ratio(self) -> f64 {
        match self {
            Self::Linear => 0.0,
            Self::AnharmonicCubic {
                cubic_ratio_per_stroke2,
            } => cubic_ratio_per_stroke2.max(0.0),
        }
    }

    /// Constructs a [`StericWallLaw`] from SI linear `k1` (`N/m`) and cubic `k3` (`N/m^3`) at `scale`.
    #[must_use]
    pub fn from_si_stiffness(k1_npm: f64, k3_npm3: f64, scale: crate::units::UnitScale) -> Self {
        if k1_npm > 0.0 && k3_npm3 > 0.0 && k1_npm.is_finite() && k3_npm3.is_finite() {
            let beta = (k3_npm3 * scale.length_m * scale.length_m) / k1_npm;
            if beta > 1.0e-9 && beta.is_finite() {
                return Self::AnharmonicCubic {
                    cubic_ratio_per_stroke2: beta,
                };
            }
        }
        Self::Linear
    }
}

/// Result of evaluating a 2-body steric interlock at `(q_a, q_b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StericContact {
    /// Repulsive steric potential energy in reduced units (`>= 0`).
    pub energy: f64,
    /// Conservative steric force on rod `A` in reduced units.
    pub force_a: f64,
    /// Conservative steric force on rod `B` in reduced units.
    pub force_b: f64,
    /// Penetration depth in stroke units (`> 0` when in contact).
    pub penetration: f64,
    /// Outward contact normal `(nx, ny)` in `(q_a, q_b)` space (unit vector when `penetration > 0`).
    pub normal: [f64; 2],
}

impl StericContact {
    /// Zero contact (rods clear each other).
    pub const NONE: Self = Self {
        energy: 0.0,
        force_a: 0.0,
        force_b: 0.0,
        penetration: 0.0,
        normal: [0.0, 0.0],
    };
}

/// Evaluates the rounded-rectangle linear steric potential and forces at `(q_a, q_b)`.
///
/// The forbidden region is `[a_range[0], a_range[1]] x [b_range[0], b_range[1]]`, with inner
/// corners rounded by `bevel_radius` (clamped safely to half the shorter box extent).
#[must_use]
pub fn eval_steric_box(
    q_a: f64,
    q_b: f64,
    a_range: [f64; 2],
    b_range: [f64; 2],
    bevel_radius: f64,
    stiffness: f64,
) -> StericContact {
    eval_steric_box_with_cubic(q_a, q_b, a_range, b_range, bevel_radius, stiffness, 0.0)
}

/// Evaluates the rounded-rectangle steric potential with optional cubic anharmonic stiffening:
/// `F(p) = stiffness * p + cubic_stiffness * p^3`, `U(p) = 0.5 * stiffness * p^2 + 0.25 * cubic_stiffness * p^4`.
#[must_use]
pub fn eval_steric_box_with_cubic(
    q_a: f64,
    q_b: f64,
    a_range: [f64; 2],
    b_range: [f64; 2],
    bevel_radius: f64,
    stiffness: f64,
    cubic_stiffness: f64,
) -> StericContact {
    let c_a = 0.5 * (a_range[0] + a_range[1]);
    let c_b = 0.5 * (b_range[0] + b_range[1]);
    let h_a = 0.5 * (a_range[1] - a_range[0]).abs();
    let h_b = 0.5 * (b_range[1] - b_range[0]).abs();

    if h_a <= 0.0 || h_b <= 0.0 || (stiffness <= 0.0 && cubic_stiffness <= 0.0) {
        return StericContact::NONE;
    }

    let r = bevel_radius.clamp(0.0, h_a.min(h_b) * 0.99);
    let dx = q_a - c_a;
    let dy = q_b - c_b;
    let sx = if dx >= 0.0 { 1.0 } else { -1.0 };
    let sy = if dy >= 0.0 { 1.0 } else { -1.0 };

    // Inner (unrounded) half-extents.
    let bx = (h_a - r).max(0.0);
    let by = (h_b - r).max(0.0);

    let px = dx.abs() - bx;
    let py = dy.abs() - by;

    let (sdf, nx, ny) = if px > 0.0 && py > 0.0 {
        // Corner Voronoi region: smooth circular arc of radius r.
        let dist = px.hypot(py);
        let sdf = dist - r;
        if dist > 1.0e-12 {
            (sdf, sx * (px / dist), sy * (py / dist))
        } else {
            (
                sdf,
                sx * std::f64::consts::FRAC_1_SQRT_2,
                sy * std::f64::consts::FRAC_1_SQRT_2,
            )
        }
    } else if px > py {
        // Nearest boundary is a vertical face (blocks along A).
        (px - r, sx, 0.0)
    } else {
        // Nearest boundary is a horizontal face (blocks along B).
        (py - r, 0.0, sy)
    };

    if sdf >= 0.0 {
        return StericContact::NONE;
    }

    let pen = -sdf;
    let pen2 = pen * pen;
    let k1 = stiffness.max(0.0);
    let k3 = cubic_stiffness.max(0.0);
    let energy = 0.5 * k1 * pen2 + 0.25 * k3 * pen2 * pen2;
    let f_mag = k1 * pen + k3 * pen2 * pen;
    StericContact {
        energy,
        force_a: f_mag * nx,
        force_b: f_mag * ny,
        penetration: pen,
        normal: [nx, ny],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_box_has_zero_force() {
        let c = eval_steric_box(0.0, 0.5, [0.45, 1.2], [0.25, 1.2], 0.05, 50.0);
        assert_eq!(c.penetration, 0.0);
        assert_eq!(c.energy, 0.0);
        assert_eq!(c.force_a, 0.0);
        assert_eq!(c.force_b, 0.0);
    }

    #[test]
    fn analytic_force_matches_finite_difference_gradient() {
        let a_range = [0.45, 1.25];
        let b_range = [0.25, 1.25];
        let r = 0.08;
        let k = 80.0;
        let eps = 1.0e-6;

        // Test interior face-A, face-B, and rounded corner regions.
        let samples = [
            (0.48, 0.70), // near A face
            (0.90, 0.28), // near B face
            (0.49, 0.29), // inside rounded corner region
        ];

        for (qa, qb) in samples {
            let c = eval_steric_box(qa, qb, a_range, b_range, r, k);
            assert!(c.penetration > 0.0, "expected penetration at ({qa}, {qb})");

            let ea_p = eval_steric_box(qa + eps, qb, a_range, b_range, r, k).energy;
            let ea_m = eval_steric_box(qa - eps, qb, a_range, b_range, r, k).energy;
            let eb_p = eval_steric_box(qa, qb + eps, a_range, b_range, r, k).energy;
            let eb_m = eval_steric_box(qa, qb - eps, a_range, b_range, r, k).energy;

            let fa_num = -(ea_p - ea_m) / (2.0 * eps);
            let fb_num = -(eb_p - eb_m) / (2.0 * eps);

            assert!(
                (c.force_a - fa_num).abs() < 1.0e-4,
                "force_a mismatch at ({qa}, {qb}): analytic={} numeric={}",
                c.force_a,
                fa_num
            );
            assert!(
                (c.force_b - fb_num).abs() < 1.0e-4,
                "force_b mismatch at ({qa}, {qb}): analytic={} numeric={}",
                c.force_b,
                fb_num
            );
        }
    }

    #[test]
    fn anharmonic_cubic_force_matches_finite_difference_gradient() {
        let a_range = [0.45, 1.25];
        let b_range = [0.25, 1.25];
        let r = 0.08;
        let k1 = 65.0;
        let k3 = 1800.0;
        let eps = 1.0e-6;

        for (qa, qb) in [(0.52, 0.70), (0.90, 0.34), (0.51, 0.31)] {
            let c = eval_steric_box_with_cubic(qa, qb, a_range, b_range, r, k1, k3);
            assert!(c.penetration > 0.0);
            let ea_p = eval_steric_box_with_cubic(qa + eps, qb, a_range, b_range, r, k1, k3).energy;
            let ea_m = eval_steric_box_with_cubic(qa - eps, qb, a_range, b_range, r, k1, k3).energy;
            let eb_p = eval_steric_box_with_cubic(qa, qb + eps, a_range, b_range, r, k1, k3).energy;
            let eb_m = eval_steric_box_with_cubic(qa, qb - eps, a_range, b_range, r, k1, k3).energy;
            let fa_num = -(ea_p - ea_m) / (2.0 * eps);
            let fb_num = -(eb_p - eb_m) / (2.0 * eps);
            assert!((c.force_a - fa_num).abs() < 1.0e-4);
            assert!((c.force_b - fb_num).abs() < 1.0e-4);
        }
    }
}
