//! Pure-Rust binary GDSII (`.gds`, Stream Format v6.0) and multi-layer SVG lithographic mask
//! exporter + binary parser/validator for `PDK-2` monolithic SOI silicon MEMS flexure logic.
//!
//! Emits a dedicated 5-layer foundry mask stack matching [`Pdk2MemsRules::soi_2um()`]:
//! - **Layer 1/0 (`DEVICE_SI`)**: Device silicon shuttles, rods, steric interlock knobs, and Z posts
//! - **Layer 2/0 (`FLEXURES`)**: Drawn folded-beam compliant flexure suspensions anchored at rod ends
//! - **Layer 3/0 (`COMB_DRIVES`)**: Interdigitated electrostatic comb-drive stator & rotor fingers
//! - **Layer 4/0 (`RELEASE_VIAS`)**: Sacrificial oxide release etch windows and anchor/interlayer vias
//! - **Layer 5/0 (`BOND_PADS`)**: Wire-bond pads and perimeter die seal-ring frame
//!
//! All coordinates are written in **1 nm database units** (`1e-9 m`, `1e-3 um` user units) with
//! standards-compliant big-endian Excess-64 `REAL8` floating-point encoding and closed 5-point
//! `BOUNDARY` polygons.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use serde::{Deserialize, Serialize};
use steric_sim::{Axis, CircuitSpec, DriveKind};
use thiserror::Error;

use crate::pdk::Pdk2MemsRules;

/// Lithographic process stack targeted by `PDK-2` GDSII & SVG mask export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pdk2ProcessStack {
    /// Multi-Poly Surface Micromachining (PolyMUMPs / SUMMiT-V style): separates X shuttles on
    /// `POLY1 (1/0)` from Y shuttles on `POLY2 (6/0)` with sacrificial `OXIDE (4/0)` and routes
    /// electrical clock buses on `METAL (7/0)`.
    #[default]
    MultiPolySurface,
    /// Single-layer monolithic `<110>` SOI DRIE (`1/0` only): forbids any 2D X/Y rod crossover
    /// (overlapping X and Y shuttles would physically weld together in a single etch layer).
    PlanarSoi,
}

impl Pdk2ProcessStack {
    /// Short plain-language display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MultiPolySurface => "Multi-Poly Surface (POLY1/POLY2/METAL)",
            Self::PlanarSoi => "Planar Single-Layer SOI (Zero-Crossover)",
        }
    }
}

/// GDSII Stream Format v6.0 header version constant (`600` = `0x0258`).
pub const GDSII_VERSION_6: i16 = 600;
/// Database unit size in meters (`1 nm = 1e-9 m`).
pub const GDSII_DB_UNIT_M: f64 = 1.0e-9;
/// Database unit size in user units (`1 nm / 1 um = 1e-3`).
pub const GDSII_USER_UNIT_IN_DB: f64 = 1.0e-3;
/// Default GDSII datatype for all `PDK-2` mask layers.
pub const DATATYPE_DEFAULT: i16 = 0;

/// Layer 1/0: SOI Device Silicon (rods, steric interlock knobs, shuttle bodies).
pub const LAYER_DEVICE_SI: i16 = 1;
/// Layer 2/0: Folded-Beam Compliant Flexures anchored at rod ends.
pub const LAYER_FLEXURES: i16 = 2;
/// Layer 3/0: Electrostatic Comb-Drive Fingers (interdigitated stator & rotor teeth).
pub const LAYER_COMB_DRIVES: i16 = 3;
/// Layer 4/0: Sacrificial Oxide Release Windows & Anchor Vias.
pub const LAYER_RELEASE_VIAS: i16 = 4;
/// Layer 5/0: Anchor Bond Pads & Perimeter Die Seal-Ring Frame.
pub const LAYER_BOND_PADS: i16 = 5;
/// Layer 6/0: Upper Structural Polysilicon (`POLY2`) for Y-axis shuttles & upper knobs
/// in [`Pdk2ProcessStack::MultiPolySurface`].
pub const LAYER_POLY2: i16 = 6;
/// Layer 7/0: `Au/Cr` Metal Electrical Clock-Phase Distribution Bus Traces.
pub const LAYER_METAL_BUS: i16 = 7;

/// All five baseline `PDK-2` mask layer IDs in lithographic stack order.
pub const PDK2_ALL_LAYERS: [i16; 5] = [
    LAYER_DEVICE_SI,
    LAYER_FLEXURES,
    LAYER_COMB_DRIVES,
    LAYER_RELEASE_VIAS,
    LAYER_BOND_PADS,
];

/// Complete 7-layer `PDK-2` Multi-Poly Surface Micromachining stack (`POLY1`, `POLY2`,
/// `FLEXURES`, `COMB_DRIVES`, `OXIDE/VIAS`, `METAL_BUS`, `BOND_PADS`).
pub const PDK2_MULTIPOLY_LAYERS: [i16; 7] = [
    LAYER_DEVICE_SI,
    LAYER_POLY2,
    LAYER_FLEXURES,
    LAYER_COMB_DRIVES,
    LAYER_RELEASE_VIAS,
    LAYER_METAL_BUS,
    LAYER_BOND_PADS,
];

// GDSII Stream Format v6.0 record opcodes (`(record_type << 8) | data_type`).
const REC_HEADER: u16 = 0x0002;
const REC_BGNLIB: u16 = 0x0102;
const REC_LIBNAME: u16 = 0x0206;
const REC_UNITS: u16 = 0x0305;
const REC_ENDLIB: u16 = 0x0400;
const REC_BGNSTR: u16 = 0x0502;
const REC_STRNAME: u16 = 0x0606;
const REC_ENDSTR: u16 = 0x0700;
const REC_BOUNDARY: u16 = 0x0800;
const REC_LAYER: u16 = 0x0D02;
const REC_DATATYPE: u16 = 0x0E02;
const REC_XY: u16 = 0x1003;
const REC_ENDEL: u16 = 0x1100;

/// Deterministic tapeout timestamp `[2026-01-01 00:00:00]` for reproducible binary GDSII streams.
const GDS_FIXED_TIMESTAMP: [i16; 12] = [2026, 1, 1, 0, 0, 0, 2026, 1, 1, 0, 0, 0];

/// Configuration for `PDK-2` Silicon MEMS GDSII and multi-layer SVG mask export.
#[derive(Debug, Clone, PartialEq)]
pub struct GdsiiExportOptions {
    /// Governing `PDK-2` lithographic & release-clearance design rules.
    pub rules: Pdk2MemsRules,
    /// Target MEMS foundry process stack (`MultiPolySurface` vs. `PlanarSoi`).
    pub stack: Pdk2ProcessStack,
    /// Micrometers per reduced stroke unit (`2.0 um` for `UnitScale::silicon_mems_um()`).
    pub um_per_stroke: f64,
    /// Drawn folded-beam compliant flexure width in micrometers (`>= rules.min_flexure_beam_width_um`).
    pub flexure_beam_width_um: f64,
    /// Drawn folded-beam flexure arm span perpendicular to rod axis in micrometers.
    pub flexure_arm_span_um: f64,
    /// Electrostatic comb-drive finger width in micrometers (`>= rules.min_flexure_beam_width_um`).
    pub comb_finger_width_um: f64,
    /// Electrostatic comb-drive finger-to-finger air gap in micrometers (`>= rules.min_etch_release_clearance_um`).
    pub comb_finger_gap_um: f64,
    /// Electrostatic comb-drive finger overlap length in micrometers.
    pub comb_finger_length_um: f64,
    /// Number of interdigitated comb-drive rotor fingers per driven rod.
    pub comb_finger_pairs: usize,
    /// Emit Layer 5/0 perimeter seal-ring frame and perimeter wire-bond pads.
    pub include_die_frame: bool,
    /// Optional custom GDSII library name (defaults to sanitized `STERIC_<NAME>`).
    pub library_name: Option<String>,
    /// Optional custom GDSII top-cell structure name (defaults to sanitized circuit name).
    pub cell_name: Option<String>,
}

impl Default for GdsiiExportOptions {
    fn default() -> Self {
        let rules = Pdk2MemsRules::soi_2um();
        Self {
            rules,
            stack: Pdk2ProcessStack::MultiPolySurface,
            um_per_stroke: 2.0,
            flexure_beam_width_um: 0.28,
            flexure_arm_span_um: 3.6,
            comb_finger_width_um: 0.30,
            comb_finger_gap_um: 0.40,
            comb_finger_length_um: 1.60,
            comb_finger_pairs: 4,
            include_die_frame: true,
            library_name: None,
            cell_name: None,
        }
    }
}

impl GdsiiExportOptions {
    /// Derives `PDK-2` GDSII export options from a [`CircuitSpec`], preserving its MEMS scale
    /// and flexure beam width when in the micrometer regime and falling back to `PDK-2` SOI
    /// `2.0 um/stroke` defaults for nanometer or millimeter specs.
    #[must_use]
    pub fn for_spec(spec: &CircuitSpec) -> Self {
        let mut opts = Self::default();
        let spec_um = spec.scale.length_m * 1.0e6;
        if (0.2..=100.0).contains(&spec_um) {
            opts.um_per_stroke = spec_um;
        }
        if let steric_sim::Regime::MemsFlexure {
            flexure_beam_width_um,
            ..
        } = spec.regime
        {
            let min_w = f64::from(opts.rules.min_flexure_beam_width_um);
            opts.flexure_beam_width_um = flexure_beam_width_um.max(min_w);
        }
        opts
    }
}

/// Errors returned when parsing or structurally validating a binary GDSII stream.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GdsiiError {
    /// Input stream ended before a complete record header or payload could be read.
    #[error("unexpected EOF at byte offset {offset} (needed {needed} bytes, had {remaining})")]
    UnexpectedEof {
        /// Byte offset where truncation occurred.
        offset: usize,
        /// Number of bytes required by the record header.
        needed: usize,
        /// Remaining bytes in buffer.
        remaining: usize,
    },
    /// Record header declared an invalid length (`< 4` or odd).
    #[error("invalid GDSII record length {length} at byte offset {offset}")]
    InvalidRecordLength {
        /// Byte offset of the malformed record.
        offset: usize,
        /// Declared 16-bit record byte length.
        length: usize,
    },
    /// Structural record ordering violation (missing `HEADER`, `BGNLIB`, `UNITS`, `ENDSTR`, etc.).
    #[error("GDSII structural error at record #{record_index}: {message}")]
    StructuralError {
        /// Zero-based record index.
        record_index: usize,
        /// Human-readable description of the framing violation.
        message: String,
    },
    /// Malformed payload inside a specific record (`UNITS`, `LAYER`, `XY`, etc.).
    #[error("invalid payload in GDSII record 0x{opcode:04X} at offset {offset}: {message}")]
    InvalidPayload {
        /// Big-endian 16-bit `(record_type << 8) | data_type` opcode.
        opcode: u16,
        /// Byte offset of the record.
        offset: usize,
        /// Human-readable description of the payload error.
        message: String,
    },
}

/// Per-layer polygon count and total area summary from a parsed GDSII stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdsiiLayerStats {
    /// GDSII layer number (`1..=5`).
    pub layer: i16,
    /// Number of `BOUNDARY` polygons emitted on this layer.
    pub polygon_count: usize,
    /// Total positive area of all polygons on this layer in square micrometers (`um^2`).
    pub total_area_um2: f64,
    /// Minimum axis-aligned feature dimension (`min(dx, dy)`) observed on this layer in micrometers.
    pub min_feature_width_um: f64,
}

/// Structural, geometric, and `PDK-2` DRC audit produced by [`parse_and_validate_gdsii`].
#[derive(Debug, Clone, PartialEq)]
pub struct GdsiiAudit {
    /// GDSII stream version decoded from `HEADER` (`600` for v6.0).
    pub gds_version: i16,
    /// Decoded `LIBNAME` string.
    pub library_name: String,
    /// Decoded primary `STRNAME` cell name.
    pub cell_name: String,
    /// Decoded database unit size in user units (`1e-3` for 1 nm DB / 1 um user unit).
    pub user_unit_in_db: f64,
    /// Decoded database unit size in meters (`1e-9` for 1 nm DB unit).
    pub db_unit_m: f64,
    /// Total binary stream size in bytes.
    pub byte_len: usize,
    /// Total GDSII records parsed from the stream.
    pub record_count: usize,
    /// Total `BOUNDARY` polygons parsed across all structures and layers.
    pub polygon_count: usize,
    /// Number of polygons whose first and last `XY` vertex did not match (must be `0`).
    pub unclosed_polygons: usize,
    /// Number of polygons with zero or non-finite area (must be `0`).
    pub zero_area_polygons: usize,
    /// Number of polygons with `min(dx, dy) < rules.min_flexure_beam_width_um` (must be `0`).
    pub min_width_violations: usize,
    /// Smallest polygon feature dimension across the entire layout in micrometers.
    pub min_feature_width_um: f64,
    /// Overall bounding box `[min_x_um, min_y_um, max_x_um, max_y_um]` in micrometers.
    pub bbox_um: [f64; 4],
    /// Per-layer polygon count, area, and minimum feature width table.
    pub layers: BTreeMap<i16, GdsiiLayerStats>,
}

impl GdsiiAudit {
    /// Overall die width (`max_x - min_x`) in micrometers.
    #[must_use]
    pub fn die_width_um(&self) -> f64 {
        (self.bbox_um[2] - self.bbox_um[0]).max(0.0)
    }

    /// Overall die height (`max_y - min_y`) in micrometers.
    #[must_use]
    pub fn die_height_um(&self) -> f64 {
        (self.bbox_um[3] - self.bbox_um[1]).max(0.0)
    }

    /// Returns `true` when all five `PDK-2` layers (`1..=5`) contain at least one polygon.
    #[must_use]
    pub fn has_all_pdk2_layers(&self) -> bool {
        PDK2_ALL_LAYERS
            .iter()
            .all(|layer| self.layers.get(layer).is_some_and(|s| s.polygon_count > 0))
    }

    /// Returns `true` when the parsed binary GDSII passes structural framing, closed-polygon,
    /// positive-area, 5-layer coverage, and [`Pdk2MemsRules`] minimum feature width checks.
    #[must_use]
    pub fn passes_pdk2_rules(&self, rules: Pdk2MemsRules) -> bool {
        self.gds_version == GDSII_VERSION_6
            && self.polygon_count > 0
            && self.unclosed_polygons == 0
            && self.zero_area_polygons == 0
            && self.min_width_violations == 0
            && self.has_all_pdk2_layers()
            && self.min_feature_width_um.is_finite()
            && self.min_feature_width_um + 1.0e-6 >= f64::from(rules.min_flexure_beam_width_um)
            && (self.db_unit_m - GDSII_DB_UNIT_M).abs() <= 1.0e-15
            && (self.user_unit_in_db - GDSII_USER_UNIT_IN_DB).abs() <= 1.0e-12
    }
}

/// 2D inter-polygon overlap & planar-crossover DRC audit for a drawn `PDK-2` mask layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pdk2OverlapAudit {
    /// Process stack audited.
    pub stack: Pdk2ProcessStack,
    /// Count of 2D XY crossings between X and Y shuttles placed on the same structural silicon layer
    /// (`0` on `MultiPolySurface`; `> 0` on `PlanarSoi` whenever perpendicular rods cross).
    pub planar_xy_crossovers: usize,
    /// Count of same-layer 2D overlaps between distinct rods' structural shuttle bodies.
    pub same_layer_shuttle_overlaps: usize,
    /// Count of 2D overlaps between a rod's flexure/comb polygons and another rod's polygons.
    pub flexure_comb_overlaps: usize,
    /// Total electrical clock-bus metal traces emitted (`LAYER_METAL_BUS`).
    pub metal_bus_traces: usize,
    /// Concise human-readable sample findings (capped to keep UI/reports readable).
    pub sample_findings: Vec<String>,
}

impl Pdk2OverlapAudit {
    /// Returns `true` when zero planar crossovers and zero same-layer shuttle shorts exist.
    #[must_use]
    pub const fn has_no_structural_shorts(&self) -> bool {
        self.planar_xy_crossovers == 0 && self.same_layer_shuttle_overlaps == 0
    }
}

/// Audits real 2D XY inter-polygon overlaps across the drawn `PDK-2` mask layers.
#[must_use]
pub fn audit_pdk2_2d_overlaps(spec: &CircuitSpec, opts: &GdsiiExportOptions) -> Pdk2OverlapAudit {
    let plan = Pdk2MaskPlan::build(spec, opts);
    let mut planar_xy_crossovers = 0usize;
    let mut same_layer_shuttle_overlaps = 0usize;
    let mut flexure_comb_overlaps = 0usize;
    let mut sample_findings = Vec::new();
    let metal_bus_traces = plan
        .rects
        .iter()
        .filter(|r| r.layer == LAYER_METAL_BUS)
        .count();

    let owned: Vec<&MaskRect> = plan
        .rects
        .iter()
        .filter(|r| {
            r.owner_rod.is_some()
                && matches!(
                    r.layer,
                    LAYER_DEVICE_SI | LAYER_POLY2 | LAYER_FLEXURES | LAYER_COMB_DRIVES
                )
        })
        .take(2_500)
        .collect();

    let mut seen_shuttle_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut seen_act_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    for i in 0..owned.len() {
        let a = owned[i];
        let Some(ra) = a.owner_rod else { continue };
        for b in owned.iter().skip(i + 1) {
            let Some(rb) = b.owner_rod else { continue };
            if ra == rb {
                continue;
            }
            if !rects_overlap_strict_2d(a, b, 1.0e-4) {
                continue;
            }
            let pair = (ra.min(rb), ra.max(rb));
            let a_struct = matches!(a.layer, LAYER_DEVICE_SI | LAYER_POLY2);
            let b_struct = matches!(b.layer, LAYER_DEVICE_SI | LAYER_POLY2);

            if a_struct && b_struct && a.layer == b.layer {
                if seen_shuttle_pairs.insert(pair) {
                    let ax_a = spec.rods.get(ra).map(|r| r.axis);
                    let ax_b = spec.rods.get(rb).map(|r| r.axis);
                    let is_xy_cross = matches!(
                        (ax_a, ax_b),
                        (Some(Axis::X), Some(Axis::Y)) | (Some(Axis::Y), Some(Axis::X))
                    );
                    if is_xy_cross {
                        planar_xy_crossovers += 1;
                        if sample_findings.len() < 8 {
                            sample_findings.push(format!(
                                "Planar SOI crossover weld on layer {}/0 between '{}' and '{}'",
                                a.layer, spec.rods[ra].name, spec.rods[rb].name
                            ));
                        }
                    } else {
                        same_layer_shuttle_overlaps += 1;
                        if sample_findings.len() < 8 {
                            sample_findings.push(format!(
                                "Same-layer structural overlap on {}/0 between '{}' and '{}'",
                                a.layer, spec.rods[ra].name, spec.rods[rb].name
                            ));
                        }
                    }
                }
            } else if (matches!(a.layer, LAYER_FLEXURES | LAYER_COMB_DRIVES)
                || matches!(b.layer, LAYER_FLEXURES | LAYER_COMB_DRIVES))
                && seen_act_pairs.insert(pair)
            {
                flexure_comb_overlaps += 1;
                if sample_findings.len() < 8 {
                    sample_findings.push(format!(
                        "2D flexure/comb overlap between '{}' and '{}'",
                        spec.rods[ra].name, spec.rods[rb].name
                    ));
                }
            }
        }
    }

    Pdk2OverlapAudit {
        stack: opts.stack,
        planar_xy_crossovers,
        same_layer_shuttle_overlaps,
        flexure_comb_overlaps,
        metal_bus_traces,
        sample_findings,
    }
}

fn rects_overlap_strict_2d(a: &MaskRect, b: &MaskRect, eps: f64) -> bool {
    a.x0_um + eps < b.x1_um
        && b.x0_um + eps < a.x1_um
        && a.y0_um + eps < b.y1_um
        && b.y0_um + eps < a.y1_um
}

/// Axis-aligned lithographic mask rectangle in micrometers on a specific `(layer, datatype)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MaskRect {
    layer: i16,
    datatype: i16,
    x0_um: f64,
    y0_um: f64,
    x1_um: f64,
    y1_um: f64,
    owner_rod: Option<usize>,
}

/// Intermediate 5-layer `PDK-2` mask geometry shared identically between binary GDSII and SVG export.
struct Pdk2MaskPlan {
    library_name: String,
    cell_name: String,
    rects: Vec<MaskRect>,
    bbox_um: [f64; 4],
}

impl Pdk2MaskPlan {
    fn build(spec: &CircuitSpec, opts: &GdsiiExportOptions) -> Self {
        let um = opts.um_per_stroke.max(0.1);
        let min_w = f64::from(opts.rules.min_flexure_beam_width_um).max(0.25);
        let min_gap = f64::from(opts.rules.min_etch_release_clearance_um).max(0.35);

        let flex_w = opts.flexure_beam_width_um.max(min_w);
        let flex_gap = min_gap.max(0.40);
        let flex_arm_span = opts.flexure_arm_span_um.max(2.0);
        let comb_w = opts.comb_finger_width_um.max(min_w);
        let comb_gap = opts.comb_finger_gap_um.max(min_gap);
        let comb_len = opts.comb_finger_length_um.max(0.8);
        let comb_pairs = opts.comb_finger_pairs.clamp(2, 8);

        let mut rects: Vec<MaskRect> = Vec::with_capacity(spec.rods.len() * 24 + 64);

        let push_rect_owned = |rects: &mut Vec<MaskRect>,
                               layer: i16,
                               owner_rod: Option<usize>,
                               x0: f64,
                               y0: f64,
                               x1: f64,
                               y1: f64| {
            let (lo_x, hi_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
            let (lo_y, hi_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
            let cx = 0.5 * (lo_x + hi_x);
            let cy = 0.5 * (lo_y + hi_y);
            let half_w = (0.5 * (hi_x - lo_x)).max(0.5 * min_w);
            let half_h = (0.5 * (hi_y - lo_y)).max(0.5 * min_w);
            rects.push(MaskRect {
                layer,
                datatype: DATATYPE_DEFAULT,
                x0_um: cx - half_w,
                y0_um: cy - half_h,
                x1_um: cx + half_w,
                y1_um: cy + half_h,
                owner_rod,
            });
        };
        let push_rect =
            |rects: &mut Vec<MaskRect>, layer: i16, x0: f64, y0: f64, x1: f64, y1: f64| {
                push_rect_owned(rects, layer, None, x0, y0, x1, y1);
            };
        let y_struct_layer = match opts.stack {
            Pdk2ProcessStack::MultiPolySurface => LAYER_POLY2,
            Pdk2ProcessStack::PlanarSoi => LAYER_DEVICE_SI,
        };

        // Track driven rods for Layer 3/0 electrostatic comb-drive placement.
        let mut driven_rods: BTreeSet<usize> = BTreeSet::new();
        for d in &spec.drives {
            if d.kind != DriveKind::ConstantTarget {
                driven_rods.insert(d.rod);
            }
        }
        if driven_rods.is_empty() {
            for (idx, r) in spec.rods.iter().enumerate() {
                if matches!(r.axis, Axis::X | Axis::Y) {
                    driven_rods.insert(idx);
                }
            }
        }

        // Layer 1/0: Device Silicon rods + steric interlock knobs.
        for (idx, rod) in spec.rods.iter().enumerate() {
            let ox = f64::from(rod.origin[0]) * um;
            let oy = f64::from(rod.origin[1]) * um;
            let len = (f64::from(rod.length) * um).max(min_w);
            let w0 = (f64::from(rod.cross_section[0]) * um).max(min_w);
            let w1 = (f64::from(rod.cross_section[1]) * um).max(min_w);

            match rod.axis {
                Axis::X => {
                    let x0 = ox;
                    let x1 = ox + len;
                    let y0 = oy - 0.5 * w0;
                    let y1 = oy + 0.5 * w0;
                    push_rect_owned(&mut rects, LAYER_DEVICE_SI, Some(idx), x0, y0, x1, y1);

                    // Layer 4/0: Sacrificial oxide release window framing suspended X shuttle.
                    let rel_pad = min_gap.max(0.45);
                    push_rect(
                        &mut rects,
                        LAYER_RELEASE_VIAS,
                        x0 - rel_pad,
                        y0 - rel_pad,
                        x1 + rel_pad,
                        y1 + rel_pad,
                    );

                    // Layer 2/0: Folded-beam compliant flexures anchored at both ends of X shuttle.
                    let truss_w = (flex_w * 1.35).max(0.38);
                    let anchor_sz = (flex_w * 2.4).max(0.68);
                    let end_inset = (0.5 * flex_w).min(0.25 * len);
                    for &(end_x, dir_x) in &[(x0 + end_inset, -1.0_f64), (x1 - end_inset, 1.0_f64)]
                    {
                        for side in [-1.0_f64, 1.0_f64] {
                            let y_start = oy + side * 0.5 * w0;
                            let y_far = y_start + side * flex_arm_span;
                            // Inner flexure leg connected to shuttle body.
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                end_x - 0.5 * flex_w,
                                y_start,
                                end_x + 0.5 * flex_w,
                                y_far,
                            );
                            // Outer return flexure leg spaced by >= min_etch_release_clearance_um.
                            let outer_x = end_x + dir_x * (flex_w + flex_gap);
                            // Folded-beam end truss joining inner and outer legs.
                            let truss_x0 = (end_x - 0.5 * flex_w).min(outer_x - 0.5 * flex_w);
                            let truss_x1 = (end_x + 0.5 * flex_w).max(outer_x + 0.5 * flex_w);
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                truss_x0,
                                y_far - 0.5 * truss_w,
                                truss_x1,
                                y_far + 0.5 * truss_w,
                            );
                            let y_anchor = y_start + side * (flex_gap + 0.5 * anchor_sz);
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                outer_x - 0.5 * flex_w,
                                y_anchor,
                                outer_x + 0.5 * flex_w,
                                y_far,
                            );
                            // Grounded silicon flexure anchor stub + oxide anchor via.
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                outer_x - 0.5 * anchor_sz,
                                y_anchor - 0.5 * anchor_sz,
                                outer_x + 0.5 * anchor_sz,
                                y_anchor + 0.5 * anchor_sz,
                            );
                            push_rect(
                                &mut rects,
                                LAYER_RELEASE_VIAS,
                                outer_x - 0.35 * anchor_sz,
                                y_anchor - 0.35 * anchor_sz,
                                outer_x + 0.35 * anchor_sz,
                                y_anchor + 0.35 * anchor_sz,
                            );
                        }
                    }

                    // Layer 3/0: Electrostatic comb-drive actuator on driven X rods.
                    if driven_rods.contains(&idx) {
                        let pitch = 2.0 * (comb_w + comb_gap);
                        let spine_t = (comb_w * 1.4).max(0.42);
                        let half_span = 0.5 * (comb_pairs as f64) * pitch;
                        let rotor_spine_x = x0 - (flex_w + flex_gap + spine_t);
                        // Drive stem connecting shuttle -X end to rotor comb spine.
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            rotor_spine_x,
                            oy - 0.5 * comb_w,
                            x0,
                            oy + 0.5 * comb_w,
                        );
                        // Rotor comb spine.
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            rotor_spine_x - spine_t,
                            oy - half_span - comb_w,
                            rotor_spine_x,
                            oy + half_span + comb_w,
                        );
                        // Interdigitated rotor fingers extending -X.
                        let finger_x1 = rotor_spine_x - spine_t;
                        let finger_x0 = finger_x1 - comb_len;
                        for f in 0..comb_pairs {
                            let fy = oy - half_span + (f as f64 + 0.5) * pitch;
                            push_rect(
                                &mut rects,
                                LAYER_COMB_DRIVES,
                                finger_x0,
                                fy - 0.5 * comb_w,
                                finger_x1,
                                fy + 0.5 * comb_w,
                            );
                        }
                        // Interdigitated stator fingers offset by `comb_w + comb_gap` + stator spine.
                        let stator_finger_x1 = finger_x1 - comb_gap;
                        let stator_finger_x0 = stator_finger_x1 - comb_len;
                        let stator_spine_x1 = stator_finger_x0;
                        let stator_spine_x0 = stator_spine_x1 - spine_t * 1.25;
                        for f in 0..=comb_pairs {
                            let fy = oy - half_span + (f as f64) * pitch;
                            push_rect(
                                &mut rects,
                                LAYER_COMB_DRIVES,
                                stator_finger_x0,
                                fy - 0.5 * comb_w,
                                stator_finger_x1,
                                fy + 0.5 * comb_w,
                            );
                        }
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            stator_spine_x0,
                            oy - half_span - comb_w,
                            stator_spine_x1,
                            oy + half_span + comb_w,
                        );
                        // Stator oxide anchor via.
                        push_rect(
                            &mut rects,
                            LAYER_RELEASE_VIAS,
                            stator_spine_x0 + 0.08,
                            oy - 0.6 * half_span,
                            stator_spine_x1 - 0.08,
                            oy + 0.6 * half_span,
                        );
                    }
                }
                Axis::Y => {
                    let x0 = ox - 0.5 * w0;
                    let x1 = ox + 0.5 * w0;
                    let y0 = oy;
                    let y1 = oy + len;
                    push_rect_owned(&mut rects, y_struct_layer, Some(idx), x0, y0, x1, y1);

                    // Layer 4/0: Sacrificial oxide release window framing suspended Y shuttle.
                    let rel_pad = min_gap.max(0.45);
                    push_rect(
                        &mut rects,
                        LAYER_RELEASE_VIAS,
                        x0 - rel_pad,
                        y0 - rel_pad,
                        x1 + rel_pad,
                        y1 + rel_pad,
                    );

                    // Layer 2/0: Folded-beam compliant flexures anchored at both ends of Y shuttle.
                    let truss_w = (flex_w * 1.35).max(0.38);
                    let anchor_sz = (flex_w * 2.4).max(0.68);
                    let end_inset = (0.5 * flex_w).min(0.25 * len);
                    for &(end_y, dir_y) in &[(y0 + end_inset, -1.0_f64), (y1 - end_inset, 1.0_f64)]
                    {
                        for side in [-1.0_f64, 1.0_f64] {
                            let x_start = ox + side * 0.5 * w0;
                            let x_far = x_start + side * flex_arm_span;
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                x_start,
                                end_y - 0.5 * flex_w,
                                x_far,
                                end_y + 0.5 * flex_w,
                            );
                            let outer_y = end_y + dir_y * (flex_w + flex_gap);
                            let truss_y0 = (end_y - 0.5 * flex_w).min(outer_y - 0.5 * flex_w);
                            let truss_y1 = (end_y + 0.5 * flex_w).max(outer_y + 0.5 * flex_w);
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                x_far - 0.5 * truss_w,
                                truss_y0,
                                x_far + 0.5 * truss_w,
                                truss_y1,
                            );
                            let x_anchor = x_start + side * (flex_gap + 0.5 * anchor_sz);
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                x_anchor,
                                outer_y - 0.5 * flex_w,
                                x_far,
                                outer_y + 0.5 * flex_w,
                            );
                            push_rect(
                                &mut rects,
                                LAYER_FLEXURES,
                                x_anchor - 0.5 * anchor_sz,
                                outer_y - 0.5 * anchor_sz,
                                x_anchor + 0.5 * anchor_sz,
                                outer_y + 0.5 * anchor_sz,
                            );
                            push_rect(
                                &mut rects,
                                LAYER_RELEASE_VIAS,
                                x_anchor - 0.35 * anchor_sz,
                                outer_y - 0.35 * anchor_sz,
                                x_anchor + 0.35 * anchor_sz,
                                outer_y + 0.35 * anchor_sz,
                            );
                        }
                    }

                    // Layer 3/0: Electrostatic comb-drive actuator on driven Y rods.
                    if driven_rods.contains(&idx) {
                        let pitch = 2.0 * (comb_w + comb_gap);
                        let spine_t = (comb_w * 1.4).max(0.42);
                        let half_span = 0.5 * (comb_pairs as f64) * pitch;
                        let rotor_spine_y = y0 - (flex_w + flex_gap + spine_t);
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            ox - 0.5 * comb_w,
                            rotor_spine_y,
                            ox + 0.5 * comb_w,
                            y0,
                        );
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            ox - half_span - comb_w,
                            rotor_spine_y - spine_t,
                            ox + half_span + comb_w,
                            rotor_spine_y,
                        );
                        let finger_y1 = rotor_spine_y - spine_t;
                        let finger_y0 = finger_y1 - comb_len;
                        for f in 0..comb_pairs {
                            let fx = ox - half_span + (f as f64 + 0.5) * pitch;
                            push_rect(
                                &mut rects,
                                LAYER_COMB_DRIVES,
                                fx - 0.5 * comb_w,
                                finger_y0,
                                fx + 0.5 * comb_w,
                                finger_y1,
                            );
                        }
                        let stator_finger_y1 = finger_y1 - comb_gap;
                        let stator_finger_y0 = stator_finger_y1 - comb_len;
                        let stator_spine_y1 = stator_finger_y0;
                        let stator_spine_y0 = stator_spine_y1 - spine_t * 1.25;
                        for f in 0..=comb_pairs {
                            let fx = ox - half_span + (f as f64) * pitch;
                            push_rect(
                                &mut rects,
                                LAYER_COMB_DRIVES,
                                fx - 0.5 * comb_w,
                                stator_finger_y0,
                                fx + 0.5 * comb_w,
                                stator_finger_y1,
                            );
                        }
                        push_rect(
                            &mut rects,
                            LAYER_COMB_DRIVES,
                            ox - half_span - comb_w,
                            stator_spine_y0,
                            ox + half_span + comb_w,
                            stator_spine_y1,
                        );
                        push_rect(
                            &mut rects,
                            LAYER_RELEASE_VIAS,
                            ox - 0.6 * half_span,
                            stator_spine_y0 + 0.08,
                            ox + 0.6 * half_span,
                            stator_spine_y1 - 0.08,
                        );
                    }
                }
                Axis::Z => {
                    // Vertical 2-tier Z-coupler post: silicon pillar + interlayer oxide via.
                    push_rect(
                        &mut rects,
                        LAYER_DEVICE_SI,
                        ox - 0.5 * w0,
                        oy - 0.5 * w1,
                        ox + 0.5 * w0,
                        oy + 0.5 * w1,
                    );
                    let via_h = (0.4 * w0).max(0.5 * min_w);
                    push_rect(
                        &mut rects,
                        LAYER_RELEASE_VIAS,
                        ox - via_h,
                        oy - via_h,
                        ox + via_h,
                        oy + via_h,
                    );
                }
            }
        }

        // Layer 1/0 (POLY1) / Layer 6/0 (POLY2): Steric interlock knobs attached to each rod.
        for knob in &spec.knobs {
            let Some(rod) = spec.rods.get(knob.rod) else {
                continue;
            };
            let cx = f64::from(rod.origin[0] + knob.local_offset[0]) * um;
            let cy = f64::from(rod.origin[1] + knob.local_offset[1]) * um;
            let kx = (f64::from(knob.size[0]) * um).max(min_w);
            let ky = (f64::from(knob.size[1]) * um).max(min_w);
            let k_layer = if rod.axis == Axis::Y {
                y_struct_layer
            } else {
                LAYER_DEVICE_SI
            };
            push_rect_owned(
                &mut rects,
                k_layer,
                Some(knob.rod),
                cx - 0.5 * kx,
                cy - 0.5 * ky,
                cx + 0.5 * kx,
                cy + 0.5 * ky,
            );
        }

        // Compute active core bounds before emitting Layer 5/0 bond pads & perimeter die frame.
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for r in &rects {
            min_x = min_x.min(r.x0_um);
            min_y = min_y.min(r.y0_um);
            max_x = max_x.max(r.x1_um);
            max_y = max_y.max(r.y1_um);
        }
        if !min_x.is_finite() {
            min_x = -10.0;
            min_y = -10.0;
            max_x = 10.0;
            max_y = 10.0;
        }

        // Layer 5/0: Anchor Bond Pads & Perimeter Die Seal-Ring Frame.
        if opts.include_die_frame {
            let span = (max_x - min_x).max(max_y - min_y).max(20.0);
            let pad_sz = (span * 0.08).clamp(5.0, 24.0);
            let ring_w = (pad_sz * 0.28).clamp(1.6, 5.0);
            let margin = pad_sz + ring_w + 4.0;

            let dx0 = min_x - margin;
            let dy0 = min_y - margin;
            let dx1 = max_x + margin;
            let dy1 = max_y + margin;

            // 4-sided perimeter die seal ring.
            push_rect(&mut rects, LAYER_BOND_PADS, dx0, dy0, dx1, dy0 + ring_w);
            push_rect(&mut rects, LAYER_BOND_PADS, dx0, dy1 - ring_w, dx1, dy1);
            push_rect(
                &mut rects,
                LAYER_BOND_PADS,
                dx0,
                dy0 + ring_w,
                dx0 + ring_w,
                dy1 - ring_w,
            );
            push_rect(
                &mut rects,
                LAYER_BOND_PADS,
                dx1 - ring_w,
                dy0 + ring_w,
                dx1,
                dy1 - ring_w,
            );

            // 4 corner substrate / ground bond pads inside the seal ring.
            let p_in = ring_w + 1.5;
            let corners = [
                (dx0 + p_in, dy0 + p_in),
                (dx1 - p_in - pad_sz, dy0 + p_in),
                (dx0 + p_in, dy1 - p_in - pad_sz),
                (dx1 - p_in - pad_sz, dy1 - p_in - pad_sz),
            ];
            for (px, py) in corners {
                push_rect(
                    &mut rects,
                    LAYER_BOND_PADS,
                    px,
                    py,
                    px + pad_sz,
                    py + pad_sz,
                );
            }

            // Clock-phase drive bond pads evenly spaced along the bottom (-Y) perimeter edge.
            let num_phases = spec.clock.num_phases().clamp(1, 8);
            let avail_x0 = dx0 + p_in + pad_sz + 2.0;
            let avail_x1 = dx1 - p_in - pad_sz - 2.0;
            if avail_x1 - avail_x0 >= pad_sz {
                let count =
                    num_phases.min(((avail_x1 - avail_x0) / (pad_sz + 1.5)).floor() as usize);
                if count > 0 {
                    let step = (avail_x1 - avail_x0) / (count as f64);
                    for p in 0..count {
                        let cx = avail_x0 + (p as f64 + 0.5) * step;
                        push_rect(
                            &mut rects,
                            LAYER_BOND_PADS,
                            cx - 0.5 * pad_sz,
                            dy0 + p_in,
                            cx + 0.5 * pad_sz,
                            dy0 + p_in + pad_sz,
                        );
                        // Layer 7/0: Metal clock-phase distribution bus trace from pad into core margin.
                        if opts.stack == Pdk2ProcessStack::MultiPolySurface {
                            let bus_w = (min_w * 2.4).max(0.75);
                            let bus_y0 = dy0 + p_in + pad_sz;
                            let bus_y1 =
                                (min_y - 1.2 - (p as f64) * (bus_w + 0.5)).max(bus_y0 + bus_w);
                            push_rect(
                                &mut rects,
                                LAYER_METAL_BUS,
                                cx - 0.5 * bus_w,
                                bus_y0,
                                cx + 0.5 * bus_w,
                                bus_y1,
                            );
                            let man_x0 = (min_x - 1.0).min(cx - 0.5 * bus_w);
                            let man_x1 = (max_x + 1.0).max(cx + 0.5 * bus_w);
                            push_rect(
                                &mut rects,
                                LAYER_METAL_BUS,
                                man_x0,
                                bus_y1 - bus_w,
                                man_x1,
                                bus_y1,
                            );
                        }
                    }
                }
            }

            min_x = dx0;
            min_y = dy0;
            max_x = dx1;
            max_y = dy1;
        }

        let cell_name = sanitize_gds_ident(
            opts.cell_name.as_deref().unwrap_or(&spec.name),
            "STERIC_TOP",
        );
        let library_name = sanitize_gds_ident(
            opts.library_name
                .as_deref()
                .unwrap_or(&format!("STERIC_{cell_name}")),
            "STERIC_PDK2",
        );

        Self {
            library_name,
            cell_name,
            rects,
            bbox_um: [min_x, min_y, max_x, max_y],
        }
    }
}

/// Encodes an IEEE-754 `f64` into an 8-byte big-endian GDSII Excess-64 base-16 `REAL8`.
#[must_use]
pub fn encode_gds_real8(val: f64) -> [u8; 8] {
    if !val.is_finite() || val == 0.0 {
        return [0u8; 8];
    }
    let neg = val.is_sign_negative();
    let mut abs_v = val.abs();
    let mut exp16: i32 = 0;

    while abs_v >= 1.0 {
        abs_v /= 16.0;
        exp16 += 1;
    }
    while abs_v < 0.0625 {
        abs_v *= 16.0;
        exp16 -= 1;
    }

    if exp16 < -64 {
        return [0u8; 8];
    }

    let scale_56 = (1_u64 << 56) as f64;
    let mut mant = (abs_v * scale_56).round() as u64;
    if mant >= (1_u64 << 56) {
        mant >>= 4;
        exp16 += 1;
    }
    if exp16 > 63 {
        exp16 = 63;
        mant = (1_u64 << 56) - 1;
    }

    let biased_exp = (exp16 + 64) as u8;
    let mut out = [0u8; 8];
    out[0] = if neg { 0x80 | biased_exp } else { biased_exp };
    let m_be = mant.to_be_bytes();
    out[1..8].copy_from_slice(&m_be[1..8]);
    out
}

/// Decodes an 8-byte big-endian GDSII Excess-64 base-16 `REAL8` into an IEEE-754 `f64`.
#[must_use]
pub fn decode_gds_real8(bytes: [u8; 8]) -> f64 {
    if bytes == [0u8; 8] {
        return 0.0;
    }
    let neg = (bytes[0] & 0x80) != 0;
    let exp16 = i32::from(bytes[0] & 0x7F) - 64;
    let mut m_be = [0u8; 8];
    m_be[1..8].copy_from_slice(&bytes[1..8]);
    let mant = u64::from_be_bytes(m_be) as f64 / ((1_u64 << 56) as f64);
    let val = mant * 16.0_f64.powi(exp16);
    if neg { -val } else { val }
}

/// Exports a [`CircuitSpec`] as a standards-compliant binary GDSII v6.0 stream (`.gds`)
/// targeting the `PDK-2` 5-layer SOI silicon MEMS mask stack (`1 nm` DB unit / `1e-3 um` user unit).
#[must_use]
pub fn export_pdk2_gdsii(spec: &CircuitSpec, opts: GdsiiExportOptions) -> Vec<u8> {
    let plan = Pdk2MaskPlan::build(spec, &opts);
    let mut buf = Vec::with_capacity(plan.rects.len() * 72 + 256);

    // HEADER (v6.0 = 600)
    write_record_i16(&mut buf, REC_HEADER, &[GDSII_VERSION_6]);
    // BGNLIB (12 x i16 timestamp)
    write_record_i16(&mut buf, REC_BGNLIB, &GDS_FIXED_TIMESTAMP);
    // LIBNAME
    write_record_ascii(&mut buf, REC_LIBNAME, &plan.library_name);
    // UNITS (1e-3 user units per DB unit, 1e-9 meters per DB unit)
    let mut units_payload = [0u8; 16];
    units_payload[0..8].copy_from_slice(&encode_gds_real8(GDSII_USER_UNIT_IN_DB));
    units_payload[8..16].copy_from_slice(&encode_gds_real8(GDSII_DB_UNIT_M));
    write_record_raw(&mut buf, REC_UNITS, &units_payload);

    // BGNSTR + STRNAME
    write_record_i16(&mut buf, REC_BGNSTR, &GDS_FIXED_TIMESTAMP);
    write_record_ascii(&mut buf, REC_STRNAME, &plan.cell_name);

    // Emit each mask rectangle as a closed 5-point BOUNDARY in integer nanometers.
    for rect in &plan.rects {
        let x0 = um_to_db_nm(rect.x0_um);
        let y0 = um_to_db_nm(rect.y0_um);
        let x1 = um_to_db_nm(rect.x1_um);
        let y1 = um_to_db_nm(rect.y1_um);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        write_record_empty(&mut buf, REC_BOUNDARY);
        write_record_i16(&mut buf, REC_LAYER, &[rect.layer]);
        write_record_i16(&mut buf, REC_DATATYPE, &[rect.datatype]);
        let xy = [x0, y0, x1, y0, x1, y1, x0, y1, x0, y0];
        write_record_i32(&mut buf, REC_XY, &xy);
        write_record_empty(&mut buf, REC_ENDEL);
    }

    // ENDSTR + ENDLIB
    write_record_empty(&mut buf, REC_ENDSTR);
    write_record_empty(&mut buf, REC_ENDLIB);
    buf
}

/// Parses a binary GDSII stream from raw bytes, validates record framing, structural hierarchy,
/// `UNITS` scaling, closed positive-area polygons, layer coverage, and [`Pdk2MemsRules`]
/// minimum feature widths, returning a [`GdsiiAudit`].
///
/// # Errors
/// Returns [`GdsiiError`] if the byte stream is truncated, contains invalid record lengths,
/// violates GDSII v6.0 structural ordering, or has malformed record payloads.
pub fn parse_and_validate_gdsii(
    bytes: &[u8],
    rules: Pdk2MemsRules,
) -> Result<GdsiiAudit, GdsiiError> {
    let mut offset = 0usize;
    let mut record_count = 0usize;

    let mut gds_version: Option<i16> = None;
    let mut in_lib = false;
    let mut saw_endlib = false;
    let mut in_struct = false;
    let mut in_boundary = false;
    let mut library_name: Option<String> = None;
    let mut cell_name: Option<String> = None;
    let mut units: Option<(f64, f64)> = None;

    let mut cur_layer: Option<i16> = None;
    let mut cur_datatype: Option<i16> = None;
    let mut cur_xy: Option<Vec<(i32, i32)>> = None;

    let mut polygon_count = 0usize;
    let mut unclosed_polygons = 0usize;
    let mut zero_area_polygons = 0usize;
    let mut min_width_violations = 0usize;
    let mut min_feature_width_um = f64::INFINITY;
    let mut bbox_um = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut layers: BTreeMap<i16, GdsiiLayerStats> = BTreeMap::new();

    let min_rule_um = f64::from(rules.min_flexure_beam_width_um);

    while offset < bytes.len() {
        if saw_endlib {
            return Err(GdsiiError::StructuralError {
                record_index: record_count,
                message: format!(
                    "unexpected trailing bytes ({}) after ENDLIB",
                    bytes.len() - offset
                ),
            });
        }
        if bytes.len() - offset < 4 {
            return Err(GdsiiError::UnexpectedEof {
                offset,
                needed: 4,
                remaining: bytes.len() - offset,
            });
        }
        let rec_len = usize::from(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]));
        let opcode = u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]);
        if rec_len < 4 || rec_len % 2 != 0 {
            return Err(GdsiiError::InvalidRecordLength {
                offset,
                length: rec_len,
            });
        }
        if bytes.len() - offset < rec_len {
            return Err(GdsiiError::UnexpectedEof {
                offset,
                needed: rec_len,
                remaining: bytes.len() - offset,
            });
        }
        let payload = &bytes[offset + 4..offset + rec_len];

        match opcode {
            REC_HEADER => {
                if record_count != 0 {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "HEADER must be the first record in stream".to_owned(),
                    });
                }
                if payload.len() != 2 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!("expected 2 bytes for HEADER, got {}", payload.len()),
                    });
                }
                gds_version = Some(i16::from_be_bytes([payload[0], payload[1]]));
            }
            REC_BGNLIB => {
                if gds_version.is_none() || in_lib {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "BGNLIB must follow HEADER once".to_owned(),
                    });
                }
                if payload.len() != 24 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!("expected 24 bytes for BGNLIB, got {}", payload.len()),
                    });
                }
                in_lib = true;
            }
            REC_LIBNAME => {
                if !in_lib {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "LIBNAME outside BGNLIB".to_owned(),
                    });
                }
                library_name = Some(decode_gds_ascii(payload));
            }
            REC_UNITS => {
                if !in_lib {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "UNITS outside BGNLIB".to_owned(),
                    });
                }
                if payload.len() != 16 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!("expected 16 bytes for UNITS, got {}", payload.len()),
                    });
                }
                let mut u0 = [0u8; 8];
                let mut u1 = [0u8; 8];
                u0.copy_from_slice(&payload[0..8]);
                u1.copy_from_slice(&payload[8..16]);
                let user_in_db = decode_gds_real8(u0);
                let db_m = decode_gds_real8(u1);
                if !user_in_db.is_finite() || user_in_db <= 0.0 || !db_m.is_finite() || db_m <= 0.0
                {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!("non-positive or non-finite UNITS ({user_in_db}, {db_m})"),
                    });
                }
                units = Some((user_in_db, db_m));
            }
            REC_BGNSTR => {
                if !in_lib || in_struct {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "BGNSTR must appear inside library and not nested".to_owned(),
                    });
                }
                if payload.len() != 24 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!("expected 24 bytes for BGNSTR, got {}", payload.len()),
                    });
                }
                in_struct = true;
            }
            REC_STRNAME => {
                if !in_struct {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "STRNAME outside BGNSTR".to_owned(),
                    });
                }
                if cell_name.is_none() {
                    cell_name = Some(decode_gds_ascii(payload));
                }
            }
            REC_BOUNDARY => {
                if !in_struct || in_boundary {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "BOUNDARY must appear inside BGNSTR and not nested".to_owned(),
                    });
                }
                if !payload.is_empty() {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: "BOUNDARY must have empty payload".to_owned(),
                    });
                }
                in_boundary = true;
                cur_layer = None;
                cur_datatype = None;
                cur_xy = None;
            }
            REC_LAYER => {
                if !in_boundary || payload.len() != 2 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: "LAYER requires active BOUNDARY and 2-byte payload".to_owned(),
                    });
                }
                cur_layer = Some(i16::from_be_bytes([payload[0], payload[1]]));
            }
            REC_DATATYPE => {
                if !in_boundary || payload.len() != 2 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: "DATATYPE requires active BOUNDARY and 2-byte payload".to_owned(),
                    });
                }
                cur_datatype = Some(i16::from_be_bytes([payload[0], payload[1]]));
            }
            REC_XY => {
                if !in_boundary || payload.len() < 32 || payload.len() % 8 != 0 {
                    return Err(GdsiiError::InvalidPayload {
                        opcode,
                        offset,
                        message: format!(
                            "XY requires active BOUNDARY and >= 4 i32 coordinate pairs (got {} bytes)",
                            payload.len()
                        ),
                    });
                }
                let mut pts = Vec::with_capacity(payload.len() / 8);
                let (chunks, _) = payload.as_chunks::<8>();
                for chunk in chunks {
                    let x = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let y = i32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    pts.push((x, y));
                }
                cur_xy = Some(pts);
            }
            REC_ENDEL => {
                if !in_boundary {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "ENDEL without matching BOUNDARY".to_owned(),
                    });
                }
                let layer = cur_layer.ok_or_else(|| GdsiiError::StructuralError {
                    record_index: record_count,
                    message: "BOUNDARY closed without LAYER".to_owned(),
                })?;
                if cur_datatype.is_none() {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "BOUNDARY closed without DATATYPE".to_owned(),
                    });
                }
                let pts = cur_xy.take().ok_or_else(|| GdsiiError::StructuralError {
                    record_index: record_count,
                    message: "BOUNDARY closed without XY".to_owned(),
                })?;
                let (_, db_m) = units.ok_or_else(|| GdsiiError::StructuralError {
                    record_index: record_count,
                    message: "BOUNDARY encountered before UNITS".to_owned(),
                })?;
                let db_um = db_m * 1.0e6;

                polygon_count += 1;
                if pts.first() != pts.last() {
                    unclosed_polygons += 1;
                }

                // Shoelace area in um^2 and polygon bounding extents in um.
                let mut signed_area2 = 0.0_f64;
                let mut px_min = f64::INFINITY;
                let mut py_min = f64::INFINITY;
                let mut px_max = f64::NEG_INFINITY;
                let mut py_max = f64::NEG_INFINITY;
                for win in pts.windows(2) {
                    let (x0, y0) = (f64::from(win[0].0) * db_um, f64::from(win[0].1) * db_um);
                    let (x1, y1) = (f64::from(win[1].0) * db_um, f64::from(win[1].1) * db_um);
                    signed_area2 += x0 * y1 - x1 * y0;
                    px_min = px_min.min(x0).min(x1);
                    py_min = py_min.min(y0).min(y1);
                    px_max = px_max.max(x0).max(x1);
                    py_max = py_max.max(y0).max(y1);
                }
                let area_um2 = 0.5 * signed_area2.abs();
                if !area_um2.is_finite() || area_um2 <= 0.0 {
                    zero_area_polygons += 1;
                }
                let dx_um = (px_max - px_min).max(0.0);
                let dy_um = (py_max - py_min).max(0.0);
                let feature_w = dx_um.min(dy_um);
                if feature_w + 1.0e-6 < min_rule_um {
                    min_width_violations += 1;
                }
                min_feature_width_um = min_feature_width_um.min(feature_w);
                bbox_um[0] = bbox_um[0].min(px_min);
                bbox_um[1] = bbox_um[1].min(py_min);
                bbox_um[2] = bbox_um[2].max(px_max);
                bbox_um[3] = bbox_um[3].max(py_max);

                let entry = layers.entry(layer).or_insert(GdsiiLayerStats {
                    layer,
                    polygon_count: 0,
                    total_area_um2: 0.0,
                    min_feature_width_um: f64::INFINITY,
                });
                entry.polygon_count += 1;
                entry.total_area_um2 += area_um2;
                entry.min_feature_width_um = entry.min_feature_width_um.min(feature_w);

                in_boundary = false;
            }
            REC_ENDSTR => {
                if !in_struct || in_boundary {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "ENDSTR without matching open BGNSTR or unclosed element"
                            .to_owned(),
                    });
                }
                in_struct = false;
            }
            REC_ENDLIB => {
                if !in_lib || in_struct || in_boundary {
                    return Err(GdsiiError::StructuralError {
                        record_index: record_count,
                        message: "ENDLIB encountered with unclosed structure or element".to_owned(),
                    });
                }
                in_lib = false;
                saw_endlib = true;
            }
            _ => {
                // Unknown/optional standard GDSII record; framing was already verified.
            }
        }

        offset += rec_len;
        record_count += 1;
    }

    if !saw_endlib {
        return Err(GdsiiError::StructuralError {
            record_index: record_count,
            message: "stream ended without ENDLIB".to_owned(),
        });
    }
    let version = gds_version.ok_or_else(|| GdsiiError::StructuralError {
        record_index: 0,
        message: "missing HEADER record".to_owned(),
    })?;
    let (user_unit_in_db, db_unit_m) = units.ok_or_else(|| GdsiiError::StructuralError {
        record_index: record_count,
        message: "missing UNITS record".to_owned(),
    })?;
    if !bbox_um[0].is_finite() {
        bbox_um = [0.0; 4];
        min_feature_width_um = 0.0;
    }

    Ok(GdsiiAudit {
        gds_version: version,
        library_name: library_name.unwrap_or_default(),
        cell_name: cell_name.unwrap_or_default(),
        user_unit_in_db,
        db_unit_m,
        byte_len: bytes.len(),
        record_count,
        polygon_count,
        unclosed_polygons,
        zero_area_polygons,
        min_width_violations,
        min_feature_width_um,
        bbox_um,
        layers,
    })
}

/// Exports a color-coded multi-layer SVG lithographic mask inspection plot for the `PDK-2` SOI
/// silicon MEMS stack, including die dimensions, 5-layer mask legend, and calibrated `um` scale bar.
#[must_use]
pub fn export_pdk2_svg_masks(spec: &CircuitSpec, opts: GdsiiExportOptions) -> String {
    let plan = Pdk2MaskPlan::build(spec, &opts);
    let [min_x, min_y, max_x, max_y] = plan.bbox_um;
    let die_w = (max_x - min_x).max(1.0);
    let die_h = (max_y - min_y).max(1.0);

    // Canvas layout in SVG pixels: crisp 1080px wide frame with right-hand legend panel.
    let svg_w = 1080.0_f64;
    let legend_w = 260.0_f64;
    let pad = 28.0_f64;
    let header_h = 44.0_f64;
    let plot_w = svg_w - legend_w - 3.0 * pad;
    let plot_h = (plot_w * (die_h / die_w)).clamp(360.0, 680.0);
    let svg_h = header_h + plot_h + 2.0 * pad + 26.0;

    let scale = (plot_w / die_w).min(plot_h / die_h);
    let draw_w = die_w * scale;
    let draw_h = die_h * scale;
    let ox = pad + 0.5 * (plot_w - draw_w);
    let oy = header_h + pad + 0.5 * (plot_h - draw_h);

    let map_x = |x_um: f64| ox + (x_um - min_x) * scale;
    let map_y = |y_um: f64| oy + (max_y - y_um) * scale;

    // Layer styling metadata: (layer_id, group_id, label, fill, stroke, opacity).
    let layer_styles: [(i16, &str, &str, &str, &str, f64); 7] = [
        (
            LAYER_RELEASE_VIAS,
            "layer-4-release-vias",
            "4/0 Sacrificial Oxide / Vias",
            "#5B6B82",
            "#8CA0BC",
            0.22,
        ),
        (
            LAYER_BOND_PADS,
            "layer-5-bond-pads",
            "5/0 Bond Pads & Die Frame",
            "#D99B38",
            "#F5C062",
            0.42,
        ),
        (
            LAYER_COMB_DRIVES,
            "layer-3-comb-drives",
            "3/0 Comb-Drive Fingers",
            "#D95E54",
            "#F68B82",
            0.78,
        ),
        (
            LAYER_FLEXURES,
            "layer-2-flexures",
            "2/0 Folded-Beam Flexures",
            "#4A9EF5",
            "#82BEFF",
            0.84,
        ),
        (
            LAYER_DEVICE_SI,
            "layer-1-device-silicon",
            if opts.stack == Pdk2ProcessStack::MultiPolySurface {
                "1/0 POLY1 Lower Shuttles"
            } else {
                "1/0 SOI Device Silicon"
            },
            "#38C6D4",
            "#8BE8F2",
            0.86,
        ),
        (
            LAYER_POLY2,
            "layer-6-poly2-upper",
            "6/0 POLY2 Upper Shuttles",
            "#9A72F2",
            "#C5ADFF",
            0.82,
        ),
        (
            LAYER_METAL_BUS,
            "layer-7-metal-clock-bus",
            "7/0 Metal Clock Bus",
            "#F2C94C",
            "#FFE58F",
            0.72,
        ),
    ];

    let mut counts: BTreeMap<i16, usize> = BTreeMap::new();
    for r in &plan.rects {
        *counts.entry(r.layer).or_insert(0) += 1;
    }

    let mut svg = String::with_capacity(plan.rects.len() * 110 + 4096);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w:.0} {svg_h:.0}" width="{svg_w:.0}" height="{svg_h:.0}">
  <title>steric PDK-2 SOI Silicon MEMS Masks — {title}</title>
  <desc>5-layer PDK-2 SOI MEMS lithographic mask set ({die_w:.2} x {die_h:.2} um, {total} polygons)</desc>
  <style>
    .bg {{ fill: #0B0F14; }}
    .panel {{ fill: #121821; stroke: #273242; stroke-width: 1; }}
    .title {{ fill: #E6EDF5; font: 600 15px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .meta {{ fill: #8B9BB0; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .legend-lbl {{ fill: #D4DFEC; font: 500 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .legend-cnt {{ fill: #8B9BB0; font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .scale-lbl {{ fill: #E6EDF5; font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; }}
  </style>
  <rect class="bg" x="0" y="0" width="{svg_w:.0}" height="{svg_h:.0}"/>
  <text class="title" x="{pad:.1}" y="26">PDK-2 SOI Silicon MEMS Lithographic Masks — {title}</text>
  <text class="meta" x="{pad:.1}" y="42">Die: {die_w:.2} × {die_h:.2} µm  |  Min beam ≥ {min_b:.2} µm  |  Release gap ≥ {min_g:.2} µm  |  {total} polygons</text>
  <rect class="panel" x="{px:.1}" y="{py:.1}" width="{plot_w:.1}" height="{plot_h:.1}" rx="4"/>"##,
        title = escape_xml(&spec.name),
        total = plan.rects.len(),
        min_b = opts.rules.min_flexure_beam_width_um,
        min_g = opts.rules.min_etch_release_clearance_um,
        px = pad,
        py = header_h + 10.0,
    );

    // Render each mask layer in clean bottom-to-top painter's order.
    for &(layer_id, group_id, _lbl, fill, stroke, opacity) in &layer_styles {
        let _ = writeln!(
            svg,
            r#"  <g id="{group_id}" fill="{fill}" fill-opacity="{opacity:.2}" stroke="{stroke}" stroke-width="0.6">"#
        );
        for r in plan.rects.iter().filter(|r| r.layer == layer_id) {
            let rx = map_x(r.x0_um);
            let ry = map_y(r.y1_um);
            let rw = ((r.x1_um - r.x0_um) * scale).max(0.4);
            let rh = ((r.y1_um - r.y0_um) * scale).max(0.4);
            let _ = writeln!(
                svg,
                r#"    <rect x="{rx:.2}" y="{ry:.2}" width="{rw:.2}" height="{rh:.2}"/>"#
            );
        }
        let _ = writeln!(svg, "  </g>");
    }

    // Calibrated micrometer scale bar at bottom-left of plot panel.
    let target_bar_um = choose_scale_bar_um(die_w * 0.22);
    let bar_px = (target_bar_um * scale).clamp(36.0, plot_w * 0.45);
    let bar_x = pad + 14.0;
    let bar_y = header_h + 10.0 + plot_h + 18.0;
    let _ = writeln!(
        svg,
        r##"  <g id="scale-bar">
    <line x1="{bar_x:.1}" y1="{bar_y:.1}" x2="{bar_x2:.1}" y2="{bar_y:.1}" stroke="#E6EDF5" stroke-width="2.5"/>
    <line x1="{bar_x:.1}" y1="{t0:.1}" x2="{bar_x:.1}" y2="{t1:.1}" stroke="#E6EDF5" stroke-width="1.5"/>
    <line x1="{bar_x2:.1}" y1="{t0:.1}" x2="{bar_x2:.1}" y2="{t1:.1}" stroke="#E6EDF5" stroke-width="1.5"/>
    <text class="scale-lbl" x="{lbl_x:.1}" y="{lbl_y:.1}">{target_bar_um:.0} µm</text>
  </g>"##,
        bar_x2 = bar_x + bar_px,
        t0 = bar_y - 4.0,
        t1 = bar_y + 4.0,
        lbl_x = bar_x + bar_px + 8.0,
        lbl_y = bar_y + 4.0,
    );

    // Right-hand foundry mask legend panel.
    let leg_x = svg_w - legend_w - pad;
    let leg_y = header_h + 10.0;
    let leg_h = if opts.stack == Pdk2ProcessStack::MultiPolySurface {
        316.0_f64
    } else {
        248.0_f64
    };
    let _ = writeln!(
        svg,
        r##"  <g id="mask-legend">
    <rect class="panel" x="{leg_x:.1}" y="{leg_y:.1}" width="{legend_w:.1}" height="{leg_h:.1}" rx="4"/>
    <text class="title" x="{tx:.1}" y="{ty:.1}">PDK-2 Mask Stack</text>"##,
        tx = leg_x + 14.0,
        ty = leg_y + 26.0,
    );

    let legend_order: &[i16] = if opts.stack == Pdk2ProcessStack::MultiPolySurface {
        &PDK2_MULTIPOLY_LAYERS
    } else {
        &PDK2_ALL_LAYERS
    };
    for (idx, &layer_id) in legend_order.iter().enumerate() {
        if let Some(&(_, _, lbl, fill, stroke, opacity)) =
            layer_styles.iter().find(|s| s.0 == layer_id)
        {
            let row_y = leg_y + 50.0 + (idx as f64) * 34.0;
            let count = counts.get(&layer_id).copied().unwrap_or(0);
            let _ = writeln!(
                svg,
                r#"    <rect x="{sx:.1}" y="{sy:.1}" width="14" height="14" rx="2" fill="{fill}" fill-opacity="{opacity:.2}" stroke="{stroke}" stroke-width="1"/>
    <text class="legend-lbl" x="{lx:.1}" y="{ly:.1}">{lbl}</text>
    <text class="legend-cnt" x="{lx:.1}" y="{cy:.1}">{count} polygons</text>"#,
                sx = leg_x + 14.0,
                sy = row_y - 10.0,
                lx = leg_x + 36.0,
                ly = row_y,
                cy = row_y + 13.0,
            );
        }
    }
    let _ = writeln!(
        svg,
        r#"    <text class="meta" x="{fx:.1}" y="{fy:.1}">DB unit: 1 nm (GDSII v6.0)</text>
  </g>
</svg>"#,
        fx = leg_x + 14.0,
        fy = leg_y + leg_h - 14.0,
    );

    svg
}

fn choose_scale_bar_um(target: f64) -> f64 {
    const STEPS: [f64; 10] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0];
    for &s in &STEPS {
        if s >= target {
            return s;
        }
    }
    1000.0
}

fn um_to_db_nm(val_um: f64) -> i32 {
    let nm = (val_um * 1000.0).round();
    nm.clamp(f64::from(i32::MIN + 1), f64::from(i32::MAX - 1)) as i32
}

fn sanitize_gds_ident(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if cleaned.is_empty() {
        fallback.to_owned()
    } else {
        cleaned
    }
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

fn write_record_empty(buf: &mut Vec<u8>, opcode: u16) {
    buf.extend_from_slice(&4_u16.to_be_bytes());
    buf.extend_from_slice(&opcode.to_be_bytes());
}

fn write_record_raw(buf: &mut Vec<u8>, opcode: u16, payload: &[u8]) {
    let pad = payload.len() % 2;
    let total_len = (4 + payload.len() + pad) as u16;
    buf.extend_from_slice(&total_len.to_be_bytes());
    buf.extend_from_slice(&opcode.to_be_bytes());
    buf.extend_from_slice(payload);
    if pad == 1 {
        buf.push(0);
    }
}

fn write_record_ascii(buf: &mut Vec<u8>, opcode: u16, text: &str) {
    write_record_raw(buf, opcode, text.as_bytes());
}

fn write_record_i16(buf: &mut Vec<u8>, opcode: u16, values: &[i16]) {
    let total_len = (4 + values.len() * 2) as u16;
    buf.extend_from_slice(&total_len.to_be_bytes());
    buf.extend_from_slice(&opcode.to_be_bytes());
    for &v in values {
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

fn write_record_i32(buf: &mut Vec<u8>, opcode: u16, values: &[i32]) {
    let total_len = (4 + values.len() * 4) as u16;
    buf.extend_from_slice(&total_len.to_be_bytes());
    buf.extend_from_slice(&opcode.to_be_bytes());
    for &v in values {
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

fn decode_gds_ascii(payload: &[u8]) -> String {
    let end = payload
        .iter()
        .rposition(|&b| b != 0)
        .map_or(0, |last| last + 1);
    String::from_utf8_lossy(&payload[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MirrorPnrOptions, build_cuccaro_adder_rev, lower_rev_netlist, place_and_route_mirror,
        run_pdk2_mems_drc,
    };
    use steric_sim::MaterialPreset;
    use steric_sim::pdk0::build_shift_register_4bit;

    #[test]
    fn real8_excess64_roundtrip_matches_gdsii_spec_vectors() {
        // Exact GDSII spec check vector: 1.0 == 0x4110_0000_0000_0000
        assert_eq!(
            encode_gds_real8(1.0),
            [0x41, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
        );
        assert_eq!(encode_gds_real8(0.0), [0u8; 8]);
        assert_eq!(
            encode_gds_real8(-1.0),
            [0xC1, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
        );

        for &val in &[
            0.0, 1.0, -1.0, 1.0e-3, 1.0e-6, 1.0e-9, 2.5e-12, 0.25, 12345.6789, -42.125,
        ] {
            let encoded = encode_gds_real8(val);
            let decoded = decode_gds_real8(encoded);
            if val == 0.0 {
                assert_eq!(decoded, 0.0);
            } else {
                let rel_err = (decoded - val).abs() / val.abs();
                assert!(
                    rel_err < 1.0e-14,
                    "REAL8 round-trip error for {val}: got {decoded} (rel={rel_err:.3e})"
                );
            }
        }
    }

    #[test]
    fn pdk2_cuccaro1_gdsii_roundtrip_and_svg_masks_pass_all_rules() {
        let rules = Pdk2MemsRules::soi_2um();
        let rev = build_cuccaro_adder_rev(1);
        let graph = lower_rev_netlist(&rev).expect("lower cuccaro1");
        let layout = place_and_route_mirror(
            &graph,
            rules.base,
            MirrorPnrOptions::retractile_pdk0(1_200.0),
        );
        let drc = run_pdk2_mems_drc(&layout.spec, rules);
        assert!(drc.is_empty(), "cuccaro1 PDK-2 DRC issues: {drc:#?}");

        let opts = GdsiiExportOptions::for_spec(&layout.spec);
        let gds = export_pdk2_gdsii(&layout.spec, opts.clone());
        let audit = parse_and_validate_gdsii(&gds, rules).expect("valid GDSII stream");

        assert!(
            audit.passes_pdk2_rules(rules),
            "cuccaro1 GDSII failed PDK-2 audit: {audit:#?}"
        );
        assert_eq!(audit.gds_version, GDSII_VERSION_6);
        assert_eq!(audit.unclosed_polygons, 0);
        assert_eq!(audit.zero_area_polygons, 0);
        assert_eq!(audit.min_width_violations, 0);
        assert!(audit.has_all_pdk2_layers());
        assert!(audit.die_width_um() > 20.0 && audit.die_height_um() > 20.0);
        assert!(
            audit.min_feature_width_um >= f64::from(rules.min_flexure_beam_width_um) - 1.0e-6,
            "min feature width {:.4} um < {:.4} um",
            audit.min_feature_width_um,
            rules.min_flexure_beam_width_um
        );

        let svg = export_pdk2_svg_masks(&layout.spec, opts);
        assert!(svg.starts_with("<?xml version=\"1.0\""));
        assert!(svg.contains("id=\"layer-1-device-silicon\""));
        assert!(svg.contains("id=\"layer-2-flexures\""));
        assert!(svg.contains("id=\"layer-3-comb-drives\""));
        assert!(svg.contains("id=\"layer-4-release-vias\""));
        assert!(svg.contains("id=\"layer-5-bond-pads\""));
        assert!(svg.contains("id=\"scale-bar\""));
        assert!(svg.contains("id=\"mask-legend\""));
        assert!(svg.contains("µm"));
    }

    #[test]
    fn pdk2_shift_register_gdsii_roundtrip_and_svg_masks_pass_all_rules() {
        let rules = Pdk2MemsRules::soi_2um();
        let sr = build_shift_register_4bit(
            MaterialPreset::SiliconMemsUm,
            [true, false, true, true],
            200.0,
            0.0,
        );
        let drc = run_pdk2_mems_drc(&sr, rules);
        assert!(drc.is_empty(), "shift register PDK-2 DRC issues: {drc:#?}");

        let opts = GdsiiExportOptions::for_spec(&sr);
        let gds = export_pdk2_gdsii(&sr, opts.clone());
        let audit = parse_and_validate_gdsii(&gds, rules).expect("valid GDSII stream");

        assert!(
            audit.passes_pdk2_rules(rules),
            "shift register GDSII failed PDK-2 audit: {audit:#?}"
        );
        assert!(audit.has_all_pdk2_layers());
        for layer in PDK2_ALL_LAYERS {
            let st = audit
                .layers
                .get(&layer)
                .expect("expected all 5 PDK-2 layers");
            assert!(st.polygon_count > 0);
            assert!(st.total_area_um2 > 0.0);
        }

        let svg = export_pdk2_svg_masks(&sr, opts);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("PDK-2 Mask Stack"));
        assert!(svg.contains("µm"));
    }

    #[test]
    fn gdsii_parser_rejects_truncated_and_corrupted_streams() {
        let rules = Pdk2MemsRules::soi_2um();
        let sr = build_shift_register_4bit(
            MaterialPreset::SiliconMemsUm,
            [true, false, false, true],
            200.0,
            0.0,
        );
        let gds = export_pdk2_gdsii(&sr, GdsiiExportOptions::for_spec(&sr));

        // Truncated stream must error cleanly.
        assert!(parse_and_validate_gdsii(&gds[..gds.len() - 6], rules).is_err());
        // Trailing bytes after ENDLIB must error cleanly.
        let mut with_trailing = gds;
        with_trailing.extend_from_slice(&[0x00, 0x04, 0x04, 0x00]);
        assert!(parse_and_validate_gdsii(&with_trailing, rules).is_err());
    }

    #[test]
    fn pdk2_multipoly_separates_xy_layers_while_planar_soi_flags_crossovers() {
        let rules = Pdk2MemsRules::soi_2um();
        let sr = build_shift_register_4bit(
            MaterialPreset::SiliconMemsUm,
            [true, false, true, false],
            200.0,
            0.0,
        );

        let multi_opts = GdsiiExportOptions {
            stack: Pdk2ProcessStack::MultiPolySurface,
            ..GdsiiExportOptions::for_spec(&sr)
        };
        let multi_audit = audit_pdk2_2d_overlaps(&sr, &multi_opts);
        assert_eq!(
            multi_audit.planar_xy_crossovers, 0,
            "Multi-Poly Surface stack must separate X (POLY1) and Y (POLY2) with zero planar crossovers"
        );
        assert!(
            multi_audit.metal_bus_traces > 0,
            "Multi-Poly stack must route Metal clock bus traces on Layer 7/0"
        );
        let multi_gds = export_pdk2_gdsii(&sr, multi_opts.clone());
        let parsed = parse_and_validate_gdsii(&multi_gds, rules).expect("valid multi-poly GDSII");
        assert!(parsed.layers.contains_key(&LAYER_POLY2));
        assert!(parsed.layers.contains_key(&LAYER_METAL_BUS));

        let soi_opts = GdsiiExportOptions {
            stack: Pdk2ProcessStack::PlanarSoi,
            ..GdsiiExportOptions::for_spec(&sr)
        };
        let soi_audit = audit_pdk2_2d_overlaps(&sr, &soi_opts);
        assert!(
            soi_audit.planar_xy_crossovers > 0,
            "Planar single-layer SOI must honestly flag perpendicular X/Y rod crossovers"
        );
        let soi_drc = crate::run_pdk2_mems_drc_for_stack(&sr, rules, Pdk2ProcessStack::PlanarSoi);
        assert!(
            soi_drc
                .iter()
                .any(|i| i.rule == "mems-planar-soi-crossover"),
            "Expected mems-planar-soi-crossover DRC finding on PlanarSoi stack"
        );
    }
}
