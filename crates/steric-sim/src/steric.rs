//! Smooth 2D rounded-rectangle steric exclusion potential and analytic force gradients.
//!
//! A steric interlock between two rods `A` and `B` defines a forbidden rectangle
//! `[a_lo, a_hi] x [b_lo, b_hi]` in `(q_a, q_b)` configuration space with bevel radius `r_c`.
//! Penetration into the forbidden box yields a $C^1$-smooth repulsive force obeying Newton's
//! third law, plus the exact contact normal for macro Coulomb friction and stress visualization.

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

/// Evaluates the rounded-rectangle steric potential and forces at `(q_a, q_b)`.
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
    let c_a = 0.5 * (a_range[0] + a_range[1]);
    let c_b = 0.5 * (b_range[0] + b_range[1]);
    let h_a = 0.5 * (a_range[1] - a_range[0]).abs();
    let h_b = 0.5 * (b_range[1] - b_range[0]).abs();

    if h_a <= 0.0 || h_b <= 0.0 || stiffness <= 0.0 {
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
    let energy = 0.5 * stiffness * pen * pen;
    let f_mag = stiffness * pen;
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
}
