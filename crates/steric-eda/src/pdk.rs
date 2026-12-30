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

/// Design rules and lithographic constraints for `PDK-2` monolithic SOI silicon MEMS flexure logic.
///
/// Enforces single-crystal `<110>` SOI DRIE manufacturability:
/// - Monolithic compliant folded-beam flexures (`w >= 0.25 um`, aspect ratio `15 <= L/w <= 120`)
/// - Zero sliding-contact bearings or loose rotary pins (`MotionKind::Linear` shuttles only)
/// - HF-vapor etch-release trench clearance (`>= 0.40 um`) and anti-stiction shuttle length cap
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pdk2MemsRules {
    /// Underlying geometric `PDK-0` pitch/layer/swept-AABB rules for `MaterialPreset::SiliconMemsUm`.
    pub base: Pdk0Rules,
    /// Minimum DRIE / deep-UV lithographic flexure beam width in micrometers (`>= 0.25 um`).
    pub min_flexure_beam_width_um: f32,
    /// Minimum flexure aspect ratio `L_b / w` ensuring peak bending strain stays well below Si fracture.
    pub min_flexure_aspect_ratio: f32,
    /// Maximum flexure aspect ratio `L_b / w` guarding against lateral buckling and release stiction.
    pub max_flexure_aspect_ratio: f32,
    /// Minimum DRIE etch-release clearance between adjacent non-interlocked shuttles in micrometers.
    pub min_etch_release_clearance_um: f32,
    /// Maximum recommended monolithic shuttle span in micrometers before out-of-plane bow/stiction warning.
    pub max_shuttle_length_um: f32,
    /// Require zero sliding-contact guide sleeves (`spec.guides.is_empty()`).
    pub forbid_sliding_guides: bool,
    /// Require monolithic planar linear flexures (forbid loose 3D rotary/crank pin joints).
    pub forbid_rotary_pins: bool,
}

impl Pdk2MemsRules {
    /// Default `PDK-2` `<110>` SOI silicon MEMS rules (`2.0 um` stroke, `0.25 um` min flexure,
    /// `0.35 um` HF-vapor etch-release clearance, zero sliding contacts).
    #[must_use]
    pub const fn soi_2um() -> Self {
        let mut base = Pdk0Rules::for_material(MaterialPreset::SiliconMemsUm);
        // 0.175 strokes * 2.0 um = 0.35 um DRIE / sacrificial-oxide etch-release clearance
        // (cleanly validates the 0.40 um nominal interlayer gap while catching tighter clearances).
        base.min_body_clearance = 0.175;
        Self {
            base,
            min_flexure_beam_width_um: 0.25,
            min_flexure_aspect_ratio: 15.0,
            max_flexure_aspect_ratio: 120.0,
            min_etch_release_clearance_um: 0.35,
            max_shuttle_length_um: 240.0,
            forbid_sliding_guides: true,
            forbid_rotary_pins: true,
        }
    }

    /// Public MEMSCAP PolyMUMPs Rev 14 surface-micromachining design rules (`2.0 um` min POLY1/POLY2
    /// line width and spacing, `4.0 um` anchor/via cuts, `3.0 um` Au/Cr metal traces).
    #[must_use]
    pub const fn polymumps_2um() -> Self {
        let mut base = Pdk0Rules::for_material(MaterialPreset::SiliconMemsUm);
        base.min_body_clearance = 0.125;
        Self {
            base,
            min_flexure_beam_width_um: 2.0,
            min_flexure_aspect_ratio: 6.0,
            max_flexure_aspect_ratio: 120.0,
            min_etch_release_clearance_um: 2.0,
            max_shuttle_length_um: 2400.0,
            forbid_sliding_guides: true,
            forbid_rotary_pins: true,
        }
    }

    /// Underlying SI-to-reduced [`UnitScale`] (`UnitScale::silicon_mems_um()`).
    #[must_use]
    pub const fn scale(self) -> UnitScale {
        self.base.scale()
    }
}
