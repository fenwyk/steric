//! Formal `PDK-0` mechanical standard-cell rules, footprints, and technology limits.

use serde::{Deserialize, Serialize};
use steric_sim::{MaterialPreset, UnitScale};

/// Design rules and physical technology parameters for a `PDK-0` rectilinear sliding-rod fabric.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pdk0Rules {
    /// Material & scale preset (`DiamondNm` or `PolymerMm`).
    pub material: MaterialPreset,
    /// Center-to-center track pitch between parallel rods in stroke units (`>= 2.2`).
    pub track_pitch: f32,
    /// Layer separation in Z between X-rod plane (`z = 0.0`) and Y-rod plane (`z = layer_z`).
    pub layer_z: f32,
    /// Standard rod cross-section `[width, height]` in stroke units.
    pub rod_cross_section: [f32; 2],
    /// Maximum unsegmented rod length before auto-discretizing into elastic axial segments.
    pub max_single_segment_len: f32,
    /// Maximum recommended Euler slenderness `L / min(w, h)` for a single rigid segment.
    pub max_slenderness_single_seg: f32,
    /// Maximum safe fan-out (downstream interlocks driven by one rod) before force-budget warning.
    pub max_fanout: usize,
    /// Minimum required clearance between non-interlocked rod bodies across full `[0, 1]` stroke.
    pub min_body_clearance: f32,
}

impl Pdk0Rules {
    /// Default `PDK-0` rules for the requested [`MaterialPreset`].
    #[must_use]
    pub const fn for_material(material: MaterialPreset) -> Self {
        Self {
            material,
            track_pitch: 2.4,
            layer_z: 0.52,
            rod_cross_section: [0.32, 0.32],
            max_single_segment_len: 4.5,
            max_slenderness_single_seg: 25.0,
            max_fanout: 6,
            min_body_clearance: 0.12,
        }
    }

    /// Underlying SI-to-reduced [`UnitScale`].
    #[must_use]
    pub const fn scale(self) -> UnitScale {
        self.material.unit_scale()
    }
}
