//! Watertight ASCII STL mesh export for 3D printing (`polymer-mm`) and CAD inspection.
//!
//! Supports `PDK-0` linear sliding rods (with slotted `U`-channel guide rails) and `PDK-1`
//! Merkle rotary linkages (with true oriented crank arms, watertight polygonal cylindrical pivot
//! and wrist pins, snap-fit perimeter carrier frames, and a 4-phase side camshaft clock driver).

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;
use std::fmt::Write;

use steric_sim::{
    Axis, CamFollowerSpec, CircuitSpec, ClockChannel, ClockSchedule, MotionKind, RodRole,
};

/// Configuration for printable 3D macro assembly STL export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StlExportOptions {
    /// Millimeters per reduced stroke unit (`3.0` for 1:1 `polymer-mm` printing).
    pub mm_per_stroke: f32,
    /// Include slotted guide channels (`PDK-0`) or pivot anchor bosses (`PDK-1`).
    pub include_guides: bool,
    /// Include bottom carrier plate, corner standoff pillars, and perimeter retaining rails.
    pub include_carrier_frame: bool,
    /// Include side camshaft, eccentric cam lobes, offset hand-crank arm + handle, and clock-bus bars.
    pub include_camshaft_clock: bool,
    /// Print-tolerance channel clearance in millimeters (default `0.25` mm for FDM/resin).
    pub clearance_mm: f32,
    /// Radial facet count for cylindrical pins, standoffs, and camshafts (default `16`).
    pub cylinder_sides: usize,
    /// 45° bottom elephant-foot compensation chamfer in millimeters applied to `z = 0` build-plate
    /// footprints on `--split-plates` parts so first-layer FDM squish never binds sliding rods
    /// (default `0.30` mm; set `0.0` to disable).
    pub elephant_foot_chamfer_mm: f32,
    /// Emit a companion `plate_clearance_coupon.stl` (`0.15 / 0.25 / 0.35 mm` rod-clearance gauge
    /// block + matching test slider) alongside `--split-plates` kits (default `true`).
    pub include_clearance_coupon: bool,
    /// Emboss raised 3D relief pin labels (`A`, `B`, `OUT`, `BASE`, `CAP`) onto printable rods
    /// and frame rails in `--split-plates` kits (default `true`).
    pub emboss_pin_labels: bool,
}

impl Default for StlExportOptions {
    fn default() -> Self {
        Self {
            mm_per_stroke: 3.0,
            include_guides: true,
            include_carrier_frame: true,
            include_camshaft_clock: true,
            clearance_mm: 0.25,
            cylinder_sides: 16,
            elephant_foot_chamfer_mm: 0.30,
            include_clearance_coupon: true,
            emboss_pin_labels: true,
        }
    }
}

/// One numbered step in an auto-generated desktop 3D-print mechanical assembly guide.
#[derive(Debug, Clone, PartialEq)]
pub struct AssemblyGuideStep {
    /// 1-based step index (`1..=5`).
    pub step_number: usize,
    /// Short plain-language step title.
    pub title: String,
    /// Which printable STL plate(s) are used in this step.
    pub plate_name: String,
    /// Concise part summary (counts, embossed pin tags, or clock phase count).
    pub parts_summary: String,
    /// Step-by-step hands-on bench assembly instructions.
    pub instructions: String,
    /// Recommended 3D viewport `explode_factor` (`0.0..=1.0`) when highlighting this step.
    pub recommended_explode: f32,
}

/// Builds a 5-step numbered physical assembly guide tailored to `spec` and `opts`.
#[must_use]
pub fn build_assembly_guide(spec: &CircuitSpec, opts: StlExportOptions) -> Vec<AssemblyGuideStep> {
    let x_rods = spec.rods.iter().filter(|r| r.axis == Axis::X).count();
    let y_rods = spec.rods.iter().filter(|r| r.axis == Axis::Y).count();
    let z_rods = spec.rods.iter().filter(|r| r.axis == Axis::Z).count();
    let has_rotary = spec
        .rods
        .iter()
        .any(|r| !matches!(r.motion, MotionKind::Linear(_)));
    let phases = spec.clock.num_phases().max(1);

    let io_tags: Vec<String> = spec
        .rods
        .iter()
        .filter(|r| matches!(r.role, RodRole::Input | RodRole::Output))
        .take(6)
        .map(|r| short_pin_tag(&r.name))
        .collect();
    let io_summary = if io_tags.is_empty() {
        "All sliding rods".to_owned()
    } else {
        format!("Embossed tags: {}", io_tags.join(", "))
    };

    vec![
        AssemblyGuideStep {
            step_number: 1,
            title: "Base Frame & Guide Channels".to_owned(),
            plate_name: "plate_frame.stl · plate_clearance_coupon.stl".to_owned(),
            parts_summary: format!(
                "1 base frame (BASE) · 4 alignment dowels · {:.2} mm clearance",
                opts.clearance_mm
            ),
            instructions: format!(
                "Place the BASE perimeter frame flat on your workbench with the 4 corner snap-fit dowels pointing up. Test one spare rod from plate_rods.stl in the guide slots to confirm smooth zero-bind glide at {:.2} mm clearance.",
                opts.clearance_mm
            ),
            recommended_explode: 0.0,
        },
        AssemblyGuideStep {
            step_number: 2,
            title: "Seat Lower X-Axis Rods".to_owned(),
            plate_name: "plate_rods.stl".to_owned(),
            parts_summary: format!("{x_rods} X-axis rods · {io_summary}"),
            instructions: "Drop each X-axis rod into its lower horizontal channel with interlock knobs facing +Z (upward) and embossed input/output labels readable from above. Slide each rod end-to-end once to clear any stray print wisps.".to_owned(),
            recommended_explode: 0.35,
        },
        AssemblyGuideStep {
            step_number: 3,
            title: if has_rotary {
                "Upper Y-Axis Rods & Rotary Linkages".to_owned()
            } else {
                "Upper Y-Axis Rods & Steric Interlocks".to_owned()
            },
            plate_name: if has_rotary {
                "plate_rods.stl · plate_cranks_pins.stl".to_owned()
            } else {
                "plate_rods.stl".to_owned()
            },
            parts_summary: format!(
                "{y_rods} Y-axis rods · {z_rods} Z couplers · {} interlocks",
                spec.interlocks.len()
            ),
            instructions: if has_rotary {
                "Seat the upper Y-axis rods across the lower tier, insert cylindrical pivot pins into anchor bosses, and snap the swinging 4-bar crank arms over the wrist pins.".to_owned()
            } else {
                "Seat the upper Y-axis cross-rods into their perpendicular guide channels so opposing steric knobs clear when inputs are 0 and block cleanly when inputs are 1.".to_owned()
            },
            recommended_explode: 0.65,
        },
        AssemblyGuideStep {
            step_number: 4,
            title: "Install Side Camshaft & Hand Crank".to_owned(),
            plate_name: "plate_camshaft.stl".to_owned(),
            parts_summary: format!("{phases}-phase keyed camshaft · eccentric lobes · hand crank"),
            instructions: format!(
                "Thread the {phases}-phase eccentric cam lobes onto the keyed axle in ascending φ0..φ{} order, drop the shaft into the -X bearing cradles, and press-fit the offset hand crank onto the outer journal.",
                phases.saturating_sub(1)
            ),
            recommended_explode: 0.85,
        },
        AssemblyGuideStep {
            step_number: 5,
            title: "Snap Top Cap & Hand-Crank Bench Test".to_owned(),
            plate_name: "plate_frame.stl (CAP)".to_owned(),
            parts_summary: format!("1 top retaining cap (CAP) · {} total rods", spec.rods.len()),
            instructions: "Align the CAP frame collars over the 4 tapered corner dowels and press down evenly until seated. Turn the hand crank 360° slowly while toggling embossed input rods to verify smooth, jam-free truth-table operation.".to_owned(),
            recommended_explode: 1.0,
        },
    ]
}

/// Formats a markdown desktop-fab assembly manual (`ASSEMBLY_GUIDE.md`) suitable for inclusion
/// in Engineering Review & Print Packages.
#[must_use]
pub fn format_assembly_guide_md(spec: &CircuitSpec, opts: StlExportOptions) -> String {
    let mut md = String::with_capacity(2048);
    let _ = writeln!(md, "# {} — Desktop 3D-Print Assembly Guide\n", spec.name);
    let _ = writeln!(
        md,
        "- **Scale:** {:.1} mm / stroke · **Channel clearance:** {:.2} mm · **Elephant-foot chamfer:** {:.2} mm",
        opts.mm_per_stroke, opts.clearance_mm, opts.elephant_foot_chamfer_mm
    );
    let _ = writeln!(
        md,
        "- **Parts:** {} rods · {} interlocks · {}-phase clock · **Embossed pin labels:** {}\n",
        spec.rods.len(),
        spec.interlocks.len(),
        spec.clock.num_phases().max(1),
        if opts.emboss_pin_labels {
            "Enabled"
        } else {
            "Off"
        }
    );
    let _ = writeln!(md, "## Pre-Print 30-Second Calibration Checklist\n");
    let _ = writeln!(
        md,
        "1. Print `plate_clearance_coupon.stl` first (~15 min, 0.20 mm layer height, no supports)."
    );
    let _ = writeln!(
        md,
        "2. Test the slider in the `0.15 / 0.25 / 0.35 mm` gauge channels and note the tightest smooth-gliding slot."
    );
    let _ = writeln!(
        md,
        "3. Tilt the coupon until the slider breaks free (~14°–22° for PLA) and enter both values in the Steric Fab Calibration Wizard to confirm Jam Margin.\n"
    );
    let _ = writeln!(md, "## Step-by-Step Mechanical Assembly\n");
    for step in build_assembly_guide(spec, opts) {
        let _ = writeln!(md, "### Step {}: {}\n", step.step_number, step.title);
        let _ = writeln!(md, "- **Plate:** `{}`", step.plate_name);
        let _ = writeln!(md, "- **Parts:** {}", step.parts_summary);
        let _ = writeln!(md, "- **Instructions:** {}\n", step.instructions);
    }
    md
}

/// Watertight manifold and bounding-box verification report for an exported ASCII STL plate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StlMeshAudit {
    /// Total triangles parsed from the ASCII STL.
    pub triangle_count: usize,
    /// Minimum XYZ coordinates in millimeters.
    pub min_mm: [f32; 3],
    /// Maximum XYZ coordinates in millimeters.
    pub max_mm: [f32; 3],
    /// Count of directed half-edges missing an oppositely oriented partner (must be `0`).
    pub open_edges: usize,
    /// Count of directed half-edges appearing more than once with the same orientation (must be `0`).
    pub non_manifold_edges: usize,
    /// Count of zero-area or non-finite triangles (must be `0`).
    pub degenerate_triangles: usize,
}

impl StlMeshAudit {
    /// Returns true when the mesh is non-empty, watertight, manifold, and has finite geometry.
    #[must_use]
    pub fn is_watertight_manifold(self) -> bool {
        self.triangle_count > 0
            && self.open_edges == 0
            && self.non_manifold_edges == 0
            && self.degenerate_triangles == 0
            && self.min_mm.iter().all(|v| v.is_finite())
            && self.max_mm.iter().all(|v| v.is_finite())
    }

    /// Bounding-box dimensions `[dx, dy, dz]` in millimeters.
    #[must_use]
    pub fn extents_mm(self) -> [f32; 3] {
        [
            self.max_mm[0] - self.min_mm[0],
            self.max_mm[1] - self.min_mm[1],
            self.max_mm[2] - self.min_mm[2],
        ]
    }
}

/// Parses an ASCII STL string and verifies watertight 2-manifold topology and millimeter bounds.
#[must_use]
pub fn audit_ascii_stl_mesh(stl: &str) -> StlMeshAudit {
    let mut triangle_count = 0usize;
    let mut degenerate_triangles = 0usize;
    let mut min_mm = [f32::INFINITY; 3];
    let mut max_mm = [f32::NEG_INFINITY; 3];
    let mut half_edges: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
    let mut tri_verts: Vec<[f32; 3]> = Vec::with_capacity(3);

    let quant = |p: [f32; 3]| -> [i64; 3] {
        [
            (f64::from(p[0]) * 1.0e4).round() as i64,
            (f64::from(p[1]) * 1.0e4).round() as i64,
            (f64::from(p[2]) * 1.0e4).round() as i64,
        ]
    };

    for raw in stl.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("vertex ") {
            let mut it = rest.split_whitespace();
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                && let (Ok(x), Ok(y), Ok(z)) =
                    (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
            {
                let p = [x, y, z];
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    for ax in 0..3 {
                        min_mm[ax] = min_mm[ax].min(p[ax]);
                        max_mm[ax] = max_mm[ax].max(p[ax]);
                    }
                }
                tri_verts.push(p);
                if tri_verts.len() == 3 {
                    triangle_count += 1;
                    let (a, b, c) = (tri_verts[0], tri_verts[1], tri_verts[2]);
                    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let cr = [
                        ab[1] * ac[2] - ab[2] * ac[1],
                        ab[2] * ac[0] - ab[0] * ac[2],
                        ab[0] * ac[1] - ab[1] * ac[0],
                    ];
                    let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
                    let qa = quant(a);
                    let qb = quant(b);
                    let qc = quant(c);
                    if !area2.is_finite() || area2 < 1.0e-6 || qa == qb || qb == qc || qc == qa {
                        degenerate_triangles += 1;
                    } else {
                        *half_edges.entry((qa, qb)).or_insert(0) += 1;
                        *half_edges.entry((qb, qc)).or_insert(0) += 1;
                        *half_edges.entry((qc, qa)).or_insert(0) += 1;
                    }
                    tri_verts.clear();
                }
            }
        }
    }

    let mut open_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    for (&(u, v), &count) in &half_edges {
        let opp = half_edges.get(&(v, u)).copied().unwrap_or(0);
        if count != opp {
            open_edges += count.abs_diff(opp);
        }
        if count > 1 {
            non_manifold_edges += count - 1;
        }
    }

    StlMeshAudit {
        triangle_count,
        min_mm,
        max_mm,
        open_edges,
        non_manifold_edges,
        degenerate_triangles,
    }
}

/// Exports a [`CircuitSpec`] as a watertight ASCII STL mesh scaled into millimeters using
/// backwards-compatible defaults (includes printable carrier frame & camshaft when `include_guides`).
#[must_use]
pub fn export_ascii_stl(
    spec: &CircuitSpec,
    rod_q: Option<&[f64]>,
    mm_per_stroke: f32,
    include_guides: bool,
) -> String {
    export_printable_assembly_stl(
        spec,
        rod_q,
        StlExportOptions {
            mm_per_stroke,
            include_guides,
            include_carrier_frame: include_guides,
            include_camshaft_clock: include_guides,
            ..StlExportOptions::default()
        },
    )
}

/// Exports a complete 3D-printable mechanical assembly as a watertight ASCII STL mesh.
#[must_use]
pub fn export_printable_assembly_stl(
    spec: &CircuitSpec,
    rod_q: Option<&[f64]>,
    opts: StlExportOptions,
) -> String {
    let s = opts.mm_per_stroke.max(0.01);
    let sides = opts.cylinder_sides.clamp(8, 64);
    let clearance_stroke = (opts.clearance_mm / s).clamp(0.0, 0.35);

    let mut out = String::with_capacity(spec.rods.len() * 4096);
    let _ = writeln!(out, "solid {}", sanitize_stl_name(&spec.name));

    // Track assembly bounds in stroke units for frame & camshaft placement.
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    let mut expand_bounds = |p: [f32; 3], half: [f32; 3]| {
        for ax in 0..3 {
            min_b[ax] = min_b[ax].min(p[ax] - half[ax]);
            max_b[ax] = max_b[ax].max(p[ax] + half[ax]);
        }
    };

    // 1. Moving rods, oriented rotary links, 4-bar crank arms, and cylindrical pivot/wrist pins.
    for (idx, r) in spec.rods.iter().enumerate() {
        let q = rod_q
            .and_then(|arr| arr.get(idx).copied())
            .unwrap_or(r.initial_q) as f32;
        let (base_center, size) = match r.axis {
            Axis::X => (
                [r.origin[0] + 0.5 * r.length, r.origin[1], r.origin[2]],
                [r.length, r.cross_section[0], r.cross_section[1]],
            ),
            Axis::Y => (
                [r.origin[0], r.origin[1] + 0.5 * r.length, r.origin[2]],
                [r.cross_section[0], r.length, r.cross_section[1]],
            ),
            Axis::Z => (
                [r.origin[0], r.origin[1], r.origin[2] + 0.5 * r.length],
                [r.cross_section[0], r.cross_section[1], r.length],
            ),
        };

        match r.motion {
            MotionKind::Linear(_) => {
                let center = r.motion.transform_point(base_center, q);
                write_box_stl(&mut out, scale3(center, s), scale3(size, s));
                expand_bounds(
                    center,
                    [0.5 * size[0] + 0.5, 0.5 * size[1] + 0.5, 0.5 * size[2]],
                );
            }
            MotionKind::Rotary {
                pivot,
                angle_start_rad,
                angle_sweep_rad,
                ..
            } => {
                let theta = angle_start_rad + q * angle_sweep_rad;
                let center = r.motion.transform_point(base_center, q);
                write_oriented_box_z_stl(&mut out, scale3(center, s), scale3(size, s), theta);
                // Cylindrical rotary pivot pin through the joint.
                write_cylinder_z_stl(
                    &mut out,
                    scale3([pivot[0], pivot[1], 0.24], s),
                    0.17 * s,
                    1.18 * s,
                    sides,
                );
                let pad = 0.55 * r.length;
                expand_bounds(pivot, [pad, pad, 0.65]);
            }
            MotionKind::ParallelCrank {
                pivots,
                crank_radius,
                angle_start_rad,
                angle_sweep_rad,
            } => {
                let center = r.motion.transform_point(base_center, q);
                write_box_stl(&mut out, scale3(center, s), scale3(size, s));
                expand_bounds(
                    center,
                    [0.5 * size[0] + 0.5, 0.5 * size[1] + 0.5, 0.5 * size[2]],
                );

                let theta = angle_start_rad + q * angle_sweep_rad;
                let (st, ct) = theta.sin_cos();
                let bar_z = r.origin[2];

                for pv in pivots {
                    // True oriented crank arm connecting base pivot `pv` to moving wrist tip.
                    let arm_mid = [
                        pv[0] + 0.5 * crank_radius * ct,
                        pv[1] + 0.5 * crank_radius * st,
                        pv[2],
                    ];
                    write_oriented_box_z_stl(
                        &mut out,
                        scale3(arm_mid, s),
                        scale3([crank_radius, 0.20, 0.16], s),
                        theta,
                    );
                    // Cylindrical base titanium/PLA pivot pin.
                    let pin_z = if pv[2] < bar_z {
                        pv[2] - 0.10
                    } else {
                        pv[2] + 0.10
                    };
                    write_cylinder_z_stl(
                        &mut out,
                        scale3([pv[0], pv[1], pin_z], s),
                        0.13 * s,
                        0.42 * s,
                        sides,
                    );
                    // Cylindrical moving wrist pin coupling crank tip vertically into coupler bar.
                    let tip_x = pv[0] + crank_radius * ct;
                    let tip_y = pv[1] + crank_radius * st;
                    let wrist_z = 0.5 * (bar_z + pv[2]);
                    let wrist_h = (bar_z - pv[2]).abs() + 0.16;
                    write_cylinder_z_stl(
                        &mut out,
                        scale3([tip_x, tip_y, wrist_z], s),
                        0.11 * s,
                        wrist_h * s,
                        sides,
                    );
                    expand_bounds(pv, [crank_radius + 0.3, crank_radius + 0.3, 0.35]);
                }
            }
        }
    }

    // 2. Steric interlock knobs & stop lugs.
    for k in &spec.knobs {
        let Some(r) = spec.rods.get(k.rod) else {
            continue;
        };
        let q = rod_q
            .and_then(|arr| arr.get(k.rod).copied())
            .unwrap_or(r.initial_q) as f32;
        let base_center = [
            r.origin[0] + k.local_offset[0],
            r.origin[1] + k.local_offset[1],
            r.origin[2] + k.local_offset[2],
        ];
        let center = r.motion.transform_point(base_center, q);
        match r.motion {
            MotionKind::Rotary {
                angle_start_rad,
                angle_sweep_rad,
                ..
            } => {
                let theta = angle_start_rad + q * angle_sweep_rad;
                write_oriented_box_z_stl(&mut out, scale3(center, s), scale3(k.size, s), theta);
            }
            _ => {
                write_box_stl(&mut out, scale3(center, s), scale3(k.size, s));
            }
        }
    }

    // 3. Slotted U-channel guide tracks (PDK-0) or pivot carrier bosses (PDK-1).
    if opts.include_guides {
        let is_rotary_design = spec
            .rods
            .iter()
            .any(|r| !matches!(r.motion, MotionKind::Linear(_)));
        if is_rotary_design {
            for g in &spec.guides {
                write_box_stl(&mut out, scale3(g.center, s), scale3(g.size, s));
                expand_bounds(
                    g.center,
                    [0.5 * g.size[0], 0.5 * g.size[1], 0.5 * g.size[2]],
                );
            }
        } else {
            // Printable U-profile slotted channels with explicit FDM/resin clearance around each rod.
            for r in &spec.rods {
                let wall_t = 0.16_f32;
                let floor_t = 0.14_f32;
                let half_gap = 0.5 * r.cross_section[0] + clearance_stroke;
                let wall_h = r.cross_section[1] + floor_t;
                let sign_z = if r.origin[2] <= 0.25 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let floor_z = r.origin[2]
                    + sign_z * (0.5 * r.cross_section[1] + clearance_stroke + 0.5 * floor_t);
                let wall_z = r.origin[2] + sign_z * (0.5 * floor_t);
                match r.axis {
                    Axis::X => {
                        let cx = r.origin[0] + 0.5 * (r.length + 1.0);
                        let span_x = r.length + 1.0;
                        let total_w = 2.0 * (half_gap + wall_t);
                        write_box_stl(
                            &mut out,
                            scale3([cx, r.origin[1], floor_z], s),
                            scale3([span_x, total_w, floor_t], s),
                        );
                        for side in [-1.0_f32, 1.0] {
                            let wy = r.origin[1] + side * (half_gap + 0.5 * wall_t);
                            write_box_stl(
                                &mut out,
                                scale3([cx, wy, wall_z], s),
                                scale3([span_x, wall_t, wall_h], s),
                            );
                        }
                        expand_bounds(
                            [cx, r.origin[1], floor_z],
                            [0.5 * span_x, 0.5 * total_w, 0.2],
                        );
                    }
                    Axis::Y => {
                        let cy = r.origin[1] + 0.5 * (r.length + 1.0);
                        let span_y = r.length + 1.0;
                        let total_w = 2.0 * (half_gap + wall_t);
                        write_box_stl(
                            &mut out,
                            scale3([r.origin[0], cy, floor_z], s),
                            scale3([total_w, span_y, floor_t], s),
                        );
                        for side in [-1.0_f32, 1.0] {
                            let wx = r.origin[0] + side * (half_gap + 0.5 * wall_t);
                            write_box_stl(
                                &mut out,
                                scale3([wx, cy, wall_z], s),
                                scale3([wall_t, span_y, wall_h], s),
                            );
                        }
                        expand_bounds(
                            [r.origin[0], cy, floor_z],
                            [0.5 * total_w, 0.5 * span_y, 0.2],
                        );
                    }
                    Axis::Z => {}
                }
            }
        }
    }

    if !min_b[0].is_finite() {
        min_b = [-2.0, -2.0, -0.5];
        max_b = [2.0, 2.0, 1.0];
    }

    // 4. Snap-fit macro perimeter carrier frame (baseplate + 4 corner standoffs + top rails).
    if opts.include_carrier_frame {
        let margin = 1.1_f32;
        let fx0 = min_b[0] - margin;
        let fx1 = max_b[0] + margin;
        let fy0 = min_b[1] - margin;
        let fy1 = max_b[1] + margin;
        let fcx = 0.5 * (fx0 + fx1);
        let fcy = 0.5 * (fy0 + fy1);
        let fw = fx1 - fx0;
        let fh = fy1 - fy0;
        let plate_t = 0.36_f32;
        let z_bot = min_b[2] - 0.36;
        let z_top = max_b[2] + 0.36;

        // Open-window perimeter base frame (4 bars around perimeter for printability & visibility).
        let rail_w = 0.85_f32;
        write_box_stl(
            &mut out,
            scale3([fcx, fy0 + 0.5 * rail_w, z_bot], s),
            scale3([fw, rail_w, plate_t], s),
        );
        write_box_stl(
            &mut out,
            scale3([fcx, fy1 - 0.5 * rail_w, z_bot], s),
            scale3([fw, rail_w, plate_t], s),
        );
        write_box_stl(
            &mut out,
            scale3([fx0 + 0.5 * rail_w, fcy, z_bot], s),
            scale3([rail_w, fh, plate_t], s),
        );
        write_box_stl(
            &mut out,
            scale3([fx1 - 0.5 * rail_w, fcy, z_bot], s),
            scale3([rail_w, fh, plate_t], s),
        );

        // Top snap-fit retaining side rails (left & right).
        write_box_stl(
            &mut out,
            scale3([fx0 + 0.5 * rail_w, fcy, z_top], s),
            scale3([rail_w, fh, plate_t], s),
        );
        write_box_stl(
            &mut out,
            scale3([fx1 - 0.5 * rail_w, fcy, z_top], s),
            scale3([rail_w, fh, plate_t], s),
        );

        // Four cylindrical corner standoff pillars spanning `z_bot..z_top`.
        let post_h = (z_top - z_bot) + plate_t;
        let post_z = 0.5 * (z_bot + z_top);
        let corners = [
            [fx0 + 0.42, fy0 + 0.42],
            [fx1 - 0.42, fy0 + 0.42],
            [fx0 + 0.42, fy1 - 0.42],
            [fx1 - 0.42, fy1 - 0.42],
        ];
        for [px, py] in corners {
            write_cylinder_z_stl(
                &mut out,
                scale3([px, py, post_z], s),
                0.34 * s,
                post_h * s,
                sides,
            );
        }

        // 5. 4-Phase side camshaft clock driver with eccentric phase cams + hand-crank boss.
        if opts.include_camshaft_clock {
            let num_phases = spec.clock.num_phases().clamp(1, 8);
            let shaft_x = fx0 - 0.95;
            let shaft_z = 0.5 * (min_b[2] + max_b[2]);
            let shaft_len = fh + 1.8;

            // Main camshaft cylinder running along Y beside the carrier frame.
            write_cylinder_y_stl(
                &mut out,
                scale3([shaft_x, fcy, shaft_z], s),
                0.24 * s,
                shaft_len * s,
                sides,
            );
            // Hand-crank knob boss at the -Y shaft end for manual tabletop cycling.
            write_cylinder_y_stl(
                &mut out,
                scale3([shaft_x, fy0 - 1.05, shaft_z], s),
                0.55 * s,
                0.55 * s,
                8,
            );

            // Eccentric cam lobes & clock-bus bars phased evenly around 360 degrees.
            for p in 0..num_phases {
                let frac = (p as f32 + 0.5) / (num_phases as f32);
                let cam_y = fy0 + 1.0 + frac * (fh - 2.0).max(1.0);
                let phase_angle = (p as f32) * TAU / (num_phases as f32);
                let ecc = 0.22_f32;
                let cam_x = shaft_x + ecc * phase_angle.cos();
                let cam_z = shaft_z + ecc * phase_angle.sin();
                write_cylinder_y_stl(
                    &mut out,
                    scale3([cam_x, cam_y, cam_z], s),
                    0.46 * s,
                    0.34 * s,
                    sides,
                );
                // Follower bus bar bridging from the eccentric cam lobe into the carrier rail.
                write_box_stl(
                    &mut out,
                    scale3([0.5 * (shaft_x + fx0 + 0.5), cam_y, cam_z], s),
                    scale3([(fx0 - shaft_x) + 0.6, 0.28, 0.22], s),
                );
            }
        }
    }

    let _ = writeln!(out, "endsolid {}", sanitize_stl_name(&spec.name));
    out
}

/// Exports a standalone `0.15 / 0.25 / 0.35 mm` FDM/resin rod-clearance calibration coupon
/// (`plate_clearance_coupon.stl`) laid flat on `z = 0.0 mm` with elephant-foot bottom chamfers,
/// tactile 1/2/3-pip clearance index markers, and a companion `45 mm` test slider rod ready for
/// both fit verification and incline-plane friction calibration (`steric-calibrate --incline`).
#[must_use]
pub fn export_clearance_coupon_stl(opts: StlExportOptions) -> String {
    let s = opts.mm_per_stroke.max(0.01);
    let chamfer = opts.elephant_foot_chamfer_mm.max(0.0);
    let rod_w = (0.45 * s).max(1.2);
    let rod_h = (0.38 * s).max(1.0);
    let wall_t = 2.0_f32;
    let floor_t = 2.0_f32;
    let bay_len = 36.0_f32;
    let clearances = [0.15_f32, 0.25, 0.35];

    let mut out = String::with_capacity(16_384);
    let _ = writeln!(out, "solid steric_clearance_coupon_015_025_035mm");

    // Compute total Y width of the 3-bay coupon block so all 3 channels share one rigid baseplate.
    let mut bay_widths = [0.0_f32; 3];
    let mut total_w = wall_t;
    for (i, &clr) in clearances.iter().enumerate() {
        let slot_w = rod_w + 2.0 * clr;
        bay_widths[i] = slot_w;
        total_w += slot_w + wall_t;
    }

    // 1. Rigid baseplate with 45° elephant-foot bottom chamfer on `z = 0`.
    write_chamfered_box_stl(
        &mut out,
        [0.5 * bay_len, 0.5 * total_w, 0.5 * floor_t],
        [bay_len, total_w, floor_t],
        chamfer,
    );

    // 2. Four longitudinal channel divider walls forming the 0.15 / 0.25 / 0.35 mm bays, embedded
    //    0.20 mm into the baseplate for clean slicer boolean union with zero coplanar edges.
    let wall_h = rod_h + 1.2;
    let wall_embed = 0.20_f32;
    let wall_cz = floor_t - wall_embed + 0.5 * (wall_h + wall_embed);
    let mut cur_y = 0.0_f32;
    for (wall_i, &bay_w) in bay_widths.iter().enumerate() {
        write_box_stl(
            &mut out,
            [0.5 * bay_len, cur_y + 0.5 * wall_t, wall_cz],
            [bay_len, wall_t, wall_h + wall_embed],
        );
        // Tactile embossed index pips on the top of each bay's left wall (`1 pip = 0.15 mm`,
        // `2 pips = 0.25 mm`, `3 pips = 0.35 mm`) so clearance is readable right off the bed.
        let pip_count = wall_i + 1;
        let pip_d = 1.2_f32;
        let pip_h = 0.8_f32;
        let pip_embed = 0.15_f32;
        for pip_k in 0..pip_count {
            let px = 4.0 + (pip_k as f32) * 2.4;
            write_box_stl(
                &mut out,
                [
                    px,
                    cur_y + 0.5 * wall_t,
                    floor_t + wall_h - pip_embed + 0.5 * (pip_h + pip_embed),
                ],
                [pip_d, pip_d, pip_h + pip_embed],
            );
        }
        cur_y += wall_t + bay_w;
    }
    // Closing outer wall on the +Y edge of the 0.35 mm bay.
    write_box_stl(
        &mut out,
        [0.5 * bay_len, cur_y + 0.5 * wall_t, wall_cz],
        [bay_len, wall_t, wall_h + wall_embed],
    );

    // 3. Companion test slider rod (`45 mm` long + ergonomic finger grip lug) printed beside the
    //    coupon block at `z = 0` with bottom elephant-foot chamfer.
    let slider_len = 45.0_f32;
    let slider_y = total_w + 5.0 + 0.5 * rod_w;
    write_chamfered_box_stl(
        &mut out,
        [0.5 * slider_len, slider_y, 0.5 * rod_h],
        [slider_len, rod_w, rod_h],
        chamfer,
    );
    // Raised finger grip tab at the +X end of the test slider (wider base footprint + moderate
    // height for rock-solid bed adhesion without brim, embedded 0.15 mm for clean union).
    let tab_len = 7.0_f32;
    let tab_w = (rod_w * 2.2).max(3.0);
    let tab_h = rod_h + 1.4;
    let tab_embed = 0.15_f32;
    write_chamfered_box_stl(
        &mut out,
        [slider_len - 0.5 * tab_len, slider_y, 0.5 * rod_h],
        [tab_len, tab_w, rod_h],
        chamfer,
    );
    write_box_stl(
        &mut out,
        [
            slider_len - 0.5 * tab_len,
            slider_y,
            rod_h - tab_embed + 0.5 * (tab_h + tab_embed),
        ],
        [tab_len, tab_w, tab_h + tab_embed],
    );

    let _ = writeln!(out, "endsolid steric_clearance_coupon_015_025_035mm");
    out
}

/// Compact Bill-of-Materials footprint entry for one flat-bed split STL plate.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitPlateSummary {
    /// Output STL filename (e.g. `"plate_frame.stl"`).
    pub filename: String,
    /// Plain-language human-readable label for UI BOM cards.
    pub label: String,
    /// Plate X-width in millimeters.
    pub width_mm: f32,
    /// Plate Y-depth in millimeters.
    pub depth_mm: f32,
    /// Plate Z-height in millimeters.
    pub height_mm: f32,
    /// Number of discrete parts placed on this plate.
    pub part_count: usize,
    /// True when both `width_mm` and `depth_mm` fit within a standard `220 x 220 mm` FDM bed.
    pub fits_220mm_bed: bool,
}

/// Fast analytical Bill-of-Materials footprint summary matching [`export_split_plates_stl`]
/// without allocating full ASCII STL text (safe to call interactively in `steric-app`).
#[must_use]
pub fn compute_split_plate_bom(
    spec: &CircuitSpec,
    opts: StlExportOptions,
) -> Vec<SplitPlateSummary> {
    let s = opts.mm_per_stroke.max(0.01);
    let bed_gap_mm = 3.0_f32;
    let mut out = Vec::with_capacity(5);

    // 1. `plate_frame.stl`
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for r in &spec.rods {
        let half = match r.axis {
            Axis::X => [0.5 * r.length + 0.8, 0.5 * r.cross_section[0] + 0.5, 0.6],
            Axis::Y => [0.5 * r.cross_section[0] + 0.5, 0.5 * r.length + 0.8, 0.6],
            Axis::Z => [0.6, 0.6, 0.5 * r.length + 0.8],
        };
        let c = [
            r.origin[0]
                + if r.axis == Axis::X {
                    0.5 * r.length
                } else {
                    0.0
                },
            r.origin[1]
                + if r.axis == Axis::Y {
                    0.5 * r.length
                } else {
                    0.0
                },
            r.origin[2],
        ];
        for ax in 0..3 {
            min_b[ax] = min_b[ax].min(c[ax] - half[ax]);
            max_b[ax] = max_b[ax].max(c[ax] + half[ax]);
        }
    }
    if !min_b[0].is_finite() {
        min_b = [-2.0, -2.0, -0.5];
        max_b = [2.0, 2.0, 1.0];
    }
    let margin = 1.1_f32;
    let fw = (max_b[0] - min_b[0]) + 2.0 * margin;
    let fh = (max_b[1] - min_b[1]) + 2.0 * margin;
    let plate_t = 0.36_f32;
    let post_h = (max_b[2] - min_b[2]) + 0.72 + plate_t + 0.42;
    let (frame_w_mm, frame_d_mm) = if fw > fh {
        ((fw + 0.9) * s, (2.0 * fh + 2.5) * s)
    } else {
        ((2.0 * fw + 2.5 + 0.9) * s, fh * s)
    };
    let frame_h_mm = post_h * s;
    out.push(SplitPlateSummary {
        filename: "plate_frame.stl".to_owned(),
        label: "Carrier Frame & Cap".to_owned(),
        width_mm: frame_w_mm,
        depth_mm: frame_d_mm,
        height_mm: frame_h_mm,
        part_count: 2 + spec.guides.len().max(4),
        fits_220mm_bed: frame_w_mm <= 220.0 && frame_d_mm <= 220.0,
    });

    // 2. `plate_rods.stl` (exact 2D shelf packer matching `export_split_plates_stl`)
    let max_rod_bed_w = 200.0_f32;
    let mut cur_x_mm = 0.0_f32;
    let mut cur_y_mm = 0.0_f32;
    let mut row_h_mm = 0.0_f32;
    let mut max_x_mm = 0.0_f32;
    let mut max_z_mm = 0.0_f32;
    for r in &spec.rods {
        let len_mm = r.length * s;
        let w_mm = r.cross_section[0] * s;
        let h_mm = r.cross_section[1] * s;
        if cur_x_mm > 0.0 && cur_x_mm + len_mm > max_rod_bed_w {
            cur_x_mm = 0.0;
            cur_y_mm += row_h_mm + bed_gap_mm;
            row_h_mm = 0.0;
        }
        max_x_mm = max_x_mm.max(cur_x_mm + len_mm);
        let rod_lat = w_mm.max(0.5 * s);
        cur_x_mm += len_mm + bed_gap_mm;
        row_h_mm = row_h_mm.max(rod_lat);
        max_z_mm = max_z_mm.max(h_mm + 0.45 * s);
    }
    let rods_w_mm = max_x_mm.max(10.0);
    let rods_d_mm = (cur_y_mm + row_h_mm).max(10.0);
    out.push(SplitPlateSummary {
        filename: "plate_rods.stl".to_owned(),
        label: "Logic Rods & Knobs".to_owned(),
        width_mm: rods_w_mm,
        depth_mm: rods_d_mm,
        height_mm: max_z_mm.max(1.5),
        part_count: spec.rods.len(),
        fits_220mm_bed: rods_w_mm <= 220.0 && rods_d_mm <= 220.0,
    });

    // 3. `plate_camshaft.stl` (matched shaped raised-cosine dwell cams + desmodromic follower forks)
    let num_phases = spec.clock.num_phases().clamp(1, 8);
    let cam_spec = spec
        .clock
        .train_mode
        .cam_spec()
        .unwrap_or_else(CamFollowerSpec::polymer_pla_default);
    let shaft_r = (0.28 * s).max(1.2);
    let shaft_len = ((fh + 2.2) * s).max(24.0);
    let hub_r = (0.60 * s).max(2.6);
    let arm_throw = (3.4 * s).max(14.0);
    let grip_h = (2.6 * s).max(11.0);
    let cam_base_r = (cam_spec.base_radius_strokes as f32 * 0.50 * s).max(2.2);
    let cam_lift_mm = (0.50 * s).max(1.2);
    let cam_outer_r = cam_base_r + cam_lift_mm;
    let cam_backlash_mm = (cam_spec.backlash_strokes as f32 * s).max(opts.clearance_mm);
    let yoke_span_x =
        (2.0 * cam_outer_r + cam_backlash_mm + (0.64 * s).max(2.8)).max(2.0 * cam_outer_r);
    let cell_w = yoke_span_x + bed_gap_mm;
    let cam_w_mm =
        2.0 * shaft_r + bed_gap_mm + 2.0 * hub_r + bed_gap_mm + (num_phases as f32) * cell_w;
    let cam_d_mm = shaft_len
        .max(2.0 * hub_r + arm_throw)
        .max(2.0 * cam_outer_r + bed_gap_mm + (2.0 * cam_outer_r + 1.2 * s));
    out.push(SplitPlateSummary {
        filename: "plate_camshaft.stl".to_owned(),
        label: "Shaped Dwell Camshaft & Yokes".to_owned(),
        width_mm: cam_w_mm,
        depth_mm: cam_d_mm,
        height_mm: grip_h,
        part_count: 2 + num_phases * 2,
        fits_220mm_bed: cam_w_mm <= 220.0 && cam_d_mm <= 220.0,
    });

    // 4. `plate_clearance_coupon.stl`
    if opts.include_clearance_coupon {
        let coupon_w_mm = 62.0_f32;
        let coupon_d_mm = 30.0_f32;
        let coupon_h_mm = 6.2_f32;
        out.push(SplitPlateSummary {
            filename: "plate_clearance_coupon.stl".to_owned(),
            label: "Clearance Gauge Coupon".to_owned(),
            width_mm: coupon_w_mm,
            depth_mm: coupon_d_mm,
            height_mm: coupon_h_mm,
            part_count: 2,
            fits_220mm_bed: true,
        });
    }

    out
}

/// Exports a [`CircuitSpec`] split into separate ready-to-slice 3D-print build plates laid flat
/// on `z = 0.0 mm` with elephant-foot bottom chamfers and zero overhanging knobs or fused clearances:
/// - `plate_frame.stl`: open-window bottom carrier frame, slotted U-channel guides, camshaft journal
///   cradles, stepped snap-fit alignment dowels, and matching top retaining cap frame
/// - `plate_rods.stl`: every moving rod / coupler bar (bottom-chamfered) + interlock knobs pointing `+Z`
/// - `plate_cranks_pins.stl` (`PDK-1` only): swinging crank arms + cylindrical pivot & wrist pins
/// - `plate_camshaft.stl`: keyed multi-phase camshaft, offset hand-crank arm + finger handle,
///   phase-offset eccentric cam lobes, and follower bus bars
/// - `plate_clearance_coupon.stl` (when `opts.include_clearance_coupon`): `0.15 / 0.25 / 0.35 mm`
///   rod-clearance calibration gauge block + companion test slider rod
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn export_split_plates_stl(
    spec: &CircuitSpec,
    opts: StlExportOptions,
) -> BTreeMap<String, String> {
    let s = opts.mm_per_stroke.max(0.01);
    let sides = opts.cylinder_sides.clamp(8, 64);
    let chamfer = opts.elephant_foot_chamfer_mm.max(0.0);
    let bed_gap_mm = 3.0_f32;
    let mut plates = BTreeMap::new();

    // --- Plate 1: Moving rods / coupler bars + attached knobs pointing strictly +Z (support-free!) ---
    let mut rods_stl = String::with_capacity(spec.rods.len() * 2048);
    let rods_solid = format!("{}_plate_rods", sanitize_stl_name(&spec.name));
    let _ = writeln!(rods_stl, "solid {rods_solid}");

    // Pack rods onto a compact 2D build-plate shelf (<= 200 mm wide where possible) so desktop
    // kits like `cuccaro1` fit on standard 220x220 mm FDM print beds without wasted column space.
    let max_rod_bed_w = 200.0_f32;
    let mut cur_x_mm = 0.0_f32;
    let mut cur_y_mm = 0.0_f32;
    let mut row_h_mm = 0.0_f32;
    for (idx, r) in spec.rods.iter().enumerate() {
        let len_mm = r.length * s;
        let w_mm = r.cross_section[0] * s;
        let h_mm = r.cross_section[1] * s;
        // Add an integrated flat-on-bed end label/pull tab on Input/Output rods so embossed
        // pin tags print at >= 0.45 mm stroke width (resolvable by a standard 0.4 mm FDM nozzle).
        let is_io_labeled =
            opts.emboss_pin_labels && matches!(r.role, RodRole::Input | RodRole::Output);
        let io_tab_tag = if is_io_labeled {
            Some(short_pin_tag(&r.name))
        } else {
            None
        };
        let (io_tab_len, io_tab_w) = if let Some(ref tag) = io_tab_tag {
            let cols = (tag.len().max(1) * 4 - 1) as f32;
            let pitch = 0.50_f32;
            let tlen = (cols * pitch + 1.4).max(3.6);
            let tw = (5.0 * pitch + 0.9).max(w_mm).max(3.4);
            (tlen, tw)
        } else {
            (0.0_f32, w_mm)
        };
        let total_rod_len_mm = len_mm + io_tab_len;
        if cur_x_mm > 0.0 && cur_x_mm + total_rod_len_mm > max_rod_bed_w {
            cur_x_mm = 0.0;
            cur_y_mm += row_h_mm + bed_gap_mm;
            row_h_mm = 0.0;
        }
        let bar_y_center = cur_y_mm + 0.5 * io_tab_w.max(w_mm);
        let bar_center = [cur_x_mm + 0.5 * len_mm, bar_y_center, 0.5 * h_mm];
        write_chamfered_box_stl(&mut rods_stl, bar_center, [len_mm, w_mm, h_mm], chamfer);

        // Attach all interlock knobs belonging to this rod, flipping -Z knobs to +Z so every rod
        // prints flat on its smooth back with zero overhangs!
        let mut rod_lat_extent = io_tab_w.max(w_mm).max(0.5 * s);
        for k in spec.knobs.iter().filter(|k| k.rod == idx) {
            let axial_stroke = match r.axis {
                Axis::X => k.local_offset[0],
                Axis::Y => k.local_offset[1],
                Axis::Z => k.local_offset[2],
            };
            let lateral_stroke = match r.axis {
                Axis::X => k.local_offset[1],
                Axis::Y => k.local_offset[0],
                Axis::Z => k.local_offset[0],
            };
            let kw = k.size[0] * s;
            let kd = k.size[1] * s;
            let kh = k.size[2] * s;
            let (k_ax_size, k_lat_size) = match r.axis {
                Axis::Y => (kd, kw),
                _ => (kw, kd),
            };
            let knob_z_mm = h_mm + 0.5 * kh - 0.15 * h_mm;
            let kc = [
                cur_x_mm + axial_stroke * s,
                bar_y_center + lateral_stroke * s,
                knob_z_mm,
            ];
            write_box_stl(&mut rods_stl, kc, [k_ax_size, k_lat_size, kh]);
            rod_lat_extent = rod_lat_extent
                .max((bar_y_center - cur_y_mm) + lateral_stroke.abs() * s + 0.5 * k_lat_size);
        }

        // Emboss raised 3D pin tag onto the dedicated Input/Output end tab (`>= 0.45 mm` strokes).
        if let Some(tag) = io_tab_tag {
            let embed = 0.20_f32;
            let tab_cx = cur_x_mm + len_mm - embed + 0.5 * (io_tab_len + embed);
            write_chamfered_box_stl(
                &mut rods_stl,
                [tab_cx, bar_y_center, 0.5 * h_mm],
                [io_tab_len + embed, io_tab_w, h_mm],
                chamfer,
            );
            write_embossed_text_stl(
                &mut rods_stl,
                &tag,
                cur_x_mm + len_mm + 0.5 * io_tab_len,
                bar_y_center,
                h_mm,
                io_tab_len - 0.8,
                io_tab_w - 0.6,
                0.50,
            );
        }

        cur_x_mm += total_rod_len_mm + bed_gap_mm;
        row_h_mm = row_h_mm.max(rod_lat_extent);
    }
    let _ = writeln!(rods_stl, "endsolid {rods_solid}");
    plates.insert("plate_rods.stl".to_owned(), rods_stl);

    // --- Plate 2: PDK-1 crank arms + cylindrical pivot & wrist pins laid flat on z = 0 ---
    let has_rotary = spec
        .rods
        .iter()
        .any(|r| !matches!(r.motion, MotionKind::Linear(_)));
    if has_rotary {
        let mut cranks_stl = String::with_capacity(spec.rods.len() * 2048);
        let cranks_solid = format!("{}_plate_cranks_pins", sanitize_stl_name(&spec.name));
        let _ = writeln!(cranks_stl, "solid {cranks_solid}");

        let mut x_mm = 0.0_f32;
        let mut y_mm = 0.0_f32;
        let max_row_w = 180.0_f32;
        let mut row_h = 0.0_f32;

        for r in &spec.rods {
            match r.motion {
                MotionKind::Rotary { .. } => {
                    let rad = 0.17 * s;
                    let h = 1.18 * s;
                    let cell = 2.0 * rad + bed_gap_mm;
                    if x_mm + cell > max_row_w {
                        x_mm = 0.0;
                        y_mm += row_h + bed_gap_mm;
                        row_h = 0.0;
                    }
                    write_chamfered_cylinder_z_stl(
                        &mut cranks_stl,
                        [x_mm + rad, y_mm + rad, 0.5 * h],
                        rad,
                        h,
                        sides,
                        chamfer * 0.5,
                        chamfer * 0.5,
                    );
                    x_mm += cell;
                    row_h = row_h.max(2.0 * rad);
                }
                MotionKind::ParallelCrank {
                    pivots,
                    crank_radius,
                    ..
                } => {
                    let arm_l = crank_radius * s;
                    let arm_w = 0.22 * s;
                    let arm_h = 0.16 * s;
                    let bar_z = r.origin[2];
                    for pv in pivots {
                        // Crank arm laid flat on z = 0 with bottom elephant-foot chamfer.
                        if x_mm + arm_l > max_row_w {
                            x_mm = 0.0;
                            y_mm += row_h + bed_gap_mm;
                            row_h = 0.0;
                        }
                        write_chamfered_box_stl(
                            &mut cranks_stl,
                            [x_mm + 0.5 * arm_l, y_mm + 0.5 * arm_w, 0.5 * arm_h],
                            [arm_l, arm_w, arm_h],
                            chamfer * 0.5,
                        );
                        x_mm += arm_l + bed_gap_mm;
                        row_h = row_h.max(arm_w);

                        // Base pivot pin + wrist pin standing upright on z = 0 with lead-in chamfers.
                        let pins = [
                            (0.13 * s, 0.42 * s),
                            (0.11 * s, ((bar_z - pv[2]).abs() + 0.16) * s),
                        ];
                        for (rad, h) in pins {
                            let d = 2.0 * rad;
                            if x_mm + d > max_row_w {
                                x_mm = 0.0;
                                y_mm += row_h + bed_gap_mm;
                                row_h = 0.0;
                            }
                            write_chamfered_cylinder_z_stl(
                                &mut cranks_stl,
                                [x_mm + rad, y_mm + rad, 0.5 * h],
                                rad,
                                h,
                                sides,
                                chamfer * 0.4,
                                chamfer * 0.4,
                            );
                            x_mm += d + bed_gap_mm;
                            row_h = row_h.max(d);
                        }
                    }
                }
                MotionKind::Linear(_) => {}
            }
        }
        let _ = writeln!(cranks_stl, "endsolid {cranks_solid}");
        plates.insert("plate_cranks_pins.stl".to_owned(), cranks_stl);
    }

    // --- Plate 3: Bottom carrier frame + snap-fit alignment dowels + top cap frame seated at z = 0 ---
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for r in &spec.rods {
        let half = match r.axis {
            Axis::X => [0.5 * r.length + 0.8, 0.5 * r.cross_section[0] + 0.5, 0.6],
            Axis::Y => [0.5 * r.cross_section[0] + 0.5, 0.5 * r.length + 0.8, 0.6],
            Axis::Z => [0.6, 0.6, 0.5 * r.length + 0.8],
        };
        let c = [
            r.origin[0]
                + if r.axis == Axis::X {
                    0.5 * r.length
                } else {
                    0.0
                },
            r.origin[1]
                + if r.axis == Axis::Y {
                    0.5 * r.length
                } else {
                    0.0
                },
            r.origin[2],
        ];
        for ax in 0..3 {
            min_b[ax] = min_b[ax].min(c[ax] - half[ax]);
            max_b[ax] = max_b[ax].max(c[ax] + half[ax]);
        }
    }
    if !min_b[0].is_finite() {
        min_b = [-2.0, -2.0, -0.5];
        max_b = [2.0, 2.0, 1.0];
    }

    let margin = 1.1_f32;
    let fx0 = min_b[0] - margin;
    let fx1 = max_b[0] + margin;
    let fy0 = min_b[1] - margin;
    let fy1 = max_b[1] + margin;
    let fcx = 0.5 * (fx0 + fx1);
    let fcy = 0.5 * (fy0 + fy1);
    let fw = fx1 - fx0;
    let fh = fy1 - fy0;
    let plate_t = 0.36_f32;
    let z_bot = min_b[2] - 0.36;
    let z_top = max_b[2] + 0.36;
    let z_shift = -(z_bot - 0.5 * plate_t);

    let mut frame_stl = String::with_capacity(12_288);
    let frame_solid = format!("{}_plate_frame", sanitize_stl_name(&spec.name));
    let _ = writeln!(frame_stl, "solid {frame_solid}");

    let rail_w = 1.15_f32;
    let zb = z_bot + z_shift;
    let zt = z_top + z_shift;
    let base_top_z_mm = plate_t * s;
    // Solid flat bottom carrier slab seated cleanly on `z = 0` with 45° elephant-foot bottom
    // chamfer so every internal guide channel fuses directly into the base with zero floating
    // geometry, zero bridges, and rock-solid FDM bed adhesion.
    write_chamfered_box_stl(
        &mut frame_stl,
        scale3([fcx, fcy, zb], s),
        scale3([fw, fh, plate_t], s),
        chamfer,
    );

    // Side camshaft bearing journal cradles on the `-X` perimeter edge (front & rear ends).
    let cradle_w = 0.85 * s;
    let cradle_t = 0.55 * s;
    let cradle_h = (zt - zb + plate_t) * s;
    for cy_pos in [fy0 + 0.65, fy1 - 0.65] {
        write_chamfered_box_stl(
            &mut frame_stl,
            [(fx0 - 0.45) * s, cy_pos * s, 0.5 * cradle_h],
            [cradle_w, cradle_t, cradle_h],
            chamfer,
        );
    }

    // Four corner standoffs + stepped snap-fit housing alignment dowels with tapered lead-in tips!
    let post_h = (zt - zb) + plate_t;
    let dowel_h = 0.42 * s;
    let dowel_r = (0.20 * s - 0.5 * opts.clearance_mm).max(0.45);
    let corner_pts = [
        [fx0 + 0.42, fy0 + 0.42],
        [fx1 - 0.42, fy0 + 0.42],
        [fx0 + 0.42, fy1 - 0.42],
        [fx1 - 0.42, fy1 - 0.42],
    ];
    for [px, py] in corner_pts {
        write_chamfered_cylinder_z_stl(
            &mut frame_stl,
            [px * s, py * s, 0.5 * post_h * s],
            0.34 * s,
            post_h * s,
            sides,
            chamfer,
            0.0,
        );
        // Stepped snap-fit alignment dowel rising cleanly from the top of each corner standoff
        // (embedded 0.15 mm into standoff for clean slicer union).
        write_chamfered_cylinder_z_stl(
            &mut frame_stl,
            [px * s, py * s, post_h * s - 0.15 + 0.5 * (dowel_h + 0.15)],
            dowel_r,
            dowel_h + 0.15,
            sides,
            0.0,
            0.35 * dowel_r,
        );
    }

    // Matching solid top snap-fit retaining cap deck laid flat beside the bottom base on `z = 0`,
    // carrying upper-axis guide walls cleanly upright on `z = cap_t` (zero floating overhangs!).
    let (cap_offset_x, cap_offset_y) = if fw > fh {
        (0.0_f32, (fh + 2.5) * s)
    } else {
        ((fw + 2.5) * s, 0.0_f32)
    };
    let cap_t = plate_t * s;
    write_chamfered_box_stl(
        &mut frame_stl,
        [cap_offset_x + fcx * s, cap_offset_y + fcy * s, 0.5 * cap_t],
        [fw * s, fh * s, cap_t],
        chamfer,
    );
    // Corner snap-fit locating collars on the top cap frame (mate cleanly around the 4 dowels).
    for [px, py] in corner_pts {
        write_chamfered_cylinder_z_stl(
            &mut frame_stl,
            [
                cap_offset_x + px * s,
                cap_offset_y + py * s,
                cap_t - 0.15 + 0.5 * (0.44 * s + 0.15),
            ],
            0.34 * s,
            0.44 * s + 0.15,
            sides,
            0.0,
            chamfer * 0.5,
        );
    }

    // Emboss raised orientation labels (`BASE` / `CAP`) onto front carrier margins (`>= 0.45 mm`
    // stroke width so standard 0.4 mm FDM nozzles resolve every character cleanly).
    if opts.emboss_pin_labels {
        let rail_y = (fy0 + 0.5 * rail_w) * s;
        let max_rail_txt_w = (fw * s * 0.55).clamp(8.0, 18.0);
        let max_rail_txt_h = (rail_w * s * 0.80).clamp(2.5, 3.2);
        write_embossed_text_stl(
            &mut frame_stl,
            "BASE",
            fcx * s,
            rail_y,
            base_top_z_mm,
            max_rail_txt_w,
            max_rail_txt_h,
            0.50,
        );
        write_embossed_text_stl(
            &mut frame_stl,
            "CAP",
            cap_offset_x + fcx * s,
            cap_offset_y + rail_y,
            cap_t,
            max_rail_txt_w,
            max_rail_txt_h,
            0.50,
        );
    }

    // Grounded guide walls / anchor pads seated directly onto the solid BASE (X-axis rods) and
    // inverted-on-assembly CAP deck (Y-axis rods) so 100% of frame geometry prints flat on z = 0
    // with zero floating parts, zero unsupported bridges, and >= 0.6 mm printable wall thickness.
    if has_rotary {
        for g in &spec.guides {
            let pad_h = (g.size[2] * s).max(1.0);
            let embed = 0.15_f32;
            write_box_stl(
                &mut frame_stl,
                [
                    g.center[0] * s,
                    g.center[1] * s,
                    base_top_z_mm - embed + 0.5 * (pad_h + embed),
                ],
                [
                    (g.size[0] * s).max(0.8),
                    (g.size[1] * s).max(0.8),
                    pad_h + embed,
                ],
            );
        }
    } else {
        let wall_embed_mm = 0.15_f32;
        // Group and merge overlapping or touching XY guide-wall spans per rail coordinate so
        // 2-Tier Mirror stacks and collinear rods emit continuous, 100% watertight walls with
        // zero duplicate or coincident end faces.
        let mut x_rails: BTreeMap<i32, Vec<(f32, f32, f32, f32)>> = BTreeMap::new();
        let mut y_rails: BTreeMap<i32, Vec<(f32, f32, f32, f32)>> = BTreeMap::new();
        for r in &spec.rods {
            let wall_t_mm = (0.24 * s).max(0.80);
            let half_gap_mm = 0.5 * r.cross_section[0] * s + opts.clearance_mm;
            let wall_h_mm = (r.cross_section[1] * s).max(0.80);
            let span_mm = (r.length + 1.0) * s;
            match r.axis {
                Axis::X => {
                    let cx_mm = (r.origin[0] + 0.5 * (r.length + 1.0)) * s;
                    let cy_mm = r.origin[1] * s;
                    let lo = cx_mm - 0.5 * span_mm;
                    let hi = cx_mm + 0.5 * span_mm;
                    for side in [-1.0_f32, 1.0] {
                        let wy = cy_mm + side * (half_gap_mm + 0.5 * wall_t_mm);
                        x_rails
                            .entry((wy * 100.0).round() as i32)
                            .or_default()
                            .push((lo, hi, wall_t_mm, wall_h_mm));
                    }
                }
                Axis::Y => {
                    // Seat Y-axis guide channels onto the flat CAP deck (mirrors cleanly onto
                    // BASE when the cap is flipped onto the 4 alignment dowels).
                    let cx_mm = cap_offset_x + r.origin[0] * s;
                    let cy_mm = cap_offset_y + (r.origin[1] + 0.5 * (r.length + 1.0)) * s;
                    let lo = cy_mm - 0.5 * span_mm;
                    let hi = cy_mm + 0.5 * span_mm;
                    for side in [-1.0_f32, 1.0] {
                        let wx = cx_mm + side * (half_gap_mm + 0.5 * wall_t_mm);
                        y_rails
                            .entry((wx * 100.0).round() as i32)
                            .or_default()
                            .push((lo, hi, wall_t_mm, wall_h_mm));
                    }
                }
                Axis::Z => {}
            }
        }
        let merge_spans = |mut spans: Vec<(f32, f32, f32, f32)>| -> Vec<(f32, f32, f32, f32)> {
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut merged: Vec<(f32, f32, f32, f32)> = Vec::new();
            for (lo, hi, wt, wh) in spans {
                if let Some(last) = merged.last_mut()
                    && lo <= last.1 + 0.05
                {
                    last.1 = last.1.max(hi);
                    last.2 = last.2.max(wt);
                    last.3 = last.3.max(wh);
                    continue;
                }
                merged.push((lo, hi, wt, wh));
            }
            merged
        };
        for (wy_q, spans) in x_rails {
            let wy = wy_q as f32 / 100.0;
            for (lo, hi, wall_t_mm, wall_h_mm) in merge_spans(spans) {
                let wall_z_base = base_top_z_mm - wall_embed_mm + 0.5 * (wall_h_mm + wall_embed_mm);
                write_box_stl(
                    &mut frame_stl,
                    [0.5 * (lo + hi), wy, wall_z_base],
                    [hi - lo, wall_t_mm, wall_h_mm + wall_embed_mm],
                );
            }
        }
        for (wx_q, spans) in y_rails {
            let wx = wx_q as f32 / 100.0;
            for (lo, hi, wall_t_mm, wall_h_mm) in merge_spans(spans) {
                let wall_z_cap = cap_t - wall_embed_mm + 0.5 * (wall_h_mm + wall_embed_mm);
                write_box_stl(
                    &mut frame_stl,
                    [wx, 0.5 * (lo + hi), wall_z_cap],
                    [wall_t_mm, hi - lo, wall_h_mm + wall_embed_mm],
                );
            }
        }
    }
    let _ = writeln!(frame_stl, "endsolid {frame_solid}");
    plates.insert("plate_frame.stl".to_owned(), frame_stl);

    // --- Plate 4: Keyed camshaft, offset hand-crank arm + finger handle, eccentric cams & bars ---
    let mut cam_stl = String::with_capacity(8192);
    let cam_solid = format!("{}_plate_camshaft", sanitize_stl_name(&spec.name));
    let _ = writeln!(cam_stl, "solid {cam_solid}");

    let num_phases = spec.clock.num_phases().clamp(1, 8);
    let shaft_r = (0.28 * s).max(1.2);
    let shaft_len = ((fh + 2.2) * s).max(24.0);
    // Octagonal keyed drive shaft laid flat on a horizontal facet along Y on `z = 0`
    // (half-step phase rotation ensures a true flat bottom facet rather than a knife edge).
    let oct_flat_z = shaft_r * (std::f32::consts::PI / 8.0).cos() + 1.0e-4;
    write_flat_cylinder_y_stl(
        &mut cam_stl,
        [shaft_r, 0.5 * shaft_len, oct_flat_z],
        shaft_r,
        shaft_len,
        8,
    );

    // Ergonomic offset Hand-Crank Arm + Hub Boss + Upright Knurled Finger Handle laid flat on `z = 0`!
    let crank_x0 = 2.0 * shaft_r + bed_gap_mm;
    let hub_r = (0.60 * s).max(2.6);
    let arm_throw = (3.4 * s).max(14.0);
    let arm_w = (0.75 * s).max(3.2);
    let arm_h = (0.45 * s).max(2.2);
    // Crank hub boss (octagonal drive socket exterior).
    write_chamfered_cylinder_z_stl(
        &mut cam_stl,
        [crank_x0 + hub_r, hub_r, 0.5 * (arm_h + 1.8)],
        hub_r,
        arm_h + 1.8,
        8,
        chamfer,
        chamfer * 0.5,
    );
    // Radial crank throw arm bridging hub to finger handle.
    write_chamfered_box_stl(
        &mut cam_stl,
        [crank_x0 + hub_r, hub_r + 0.5 * arm_throw, 0.5 * arm_h],
        [arm_w, arm_throw, arm_h],
        chamfer,
    );
    // Upright ergonomic finger-grip handle knob at the tip of the crank arm.
    let grip_r = (0.52 * s).max(2.4);
    let grip_h = (2.6 * s).max(11.0);
    write_chamfered_cylinder_z_stl(
        &mut cam_stl,
        [crank_x0 + hub_r, hub_r + arm_throw, 0.5 * grip_h],
        grip_r,
        grip_h,
        12,
        chamfer,
        0.45 * grip_r,
    );

    // Phase-matched shaped raised-cosine dwell-cam lobes (driven by `CamFollowerSpec` base radius
    // & live `ClockSchedule` lift curve) + matching backlash-cleared desmodromic Scotch-yoke forks.
    let cam_spec = spec
        .clock
        .train_mode
        .cam_spec()
        .unwrap_or_else(CamFollowerSpec::polymer_pla_default);
    let cam_base_r = (cam_spec.base_radius_strokes as f32 * 0.50 * s).max(2.2);
    let cam_lift_mm = (0.50 * s).max(1.2);
    let cam_outer_r = cam_base_r + cam_lift_mm;
    let cam_h = (0.40 * s).max(2.0);
    let cam_backlash_mm = (cam_spec.backlash_strokes as f32 * s).max(opts.clearance_mm);
    let cheek_t = (0.32 * s).max(1.4);
    let yoke_h = (0.34 * s).max(1.6);
    let yoke_slot_w = 2.0 * cam_outer_r + cam_backlash_mm;
    let yoke_outer_w = yoke_slot_w + 2.0 * cheek_t;
    let yoke_cheek_len = (2.0 * cam_outer_r + 0.8 * s).max(6.0);
    let cell_w = yoke_outer_w.max(2.0 * cam_outer_r);
    let cam_profile_samples = sides.max(48);

    let mut cx_mm = crank_x0 + 2.0 * hub_r + bed_gap_mm;
    for p in 0..num_phases {
        let phase_angle = (p as f32) * TAU / (num_phases as f32);
        let cx = cx_mm + 0.5 * cell_w;
        // True closed 2-manifold shaped raised-cosine dwell cam lobe grounded at z = 0.
        write_shaped_dwell_cam_z_stl(
            &mut cam_stl,
            [cx, cam_outer_r, 0.5 * cam_h],
            &spec.clock,
            p,
            cam_base_r,
            cam_lift_mm,
            cam_h,
            cam_profile_samples,
            chamfer,
        );
        // Keyed octagonal drive boss aligned to exact camshaft axis + phase-index notch lug.
        let boss_r = (0.42 * cam_base_r).max(1.2);
        write_chamfered_cylinder_z_stl(
            &mut cam_stl,
            [cx, cam_outer_r, cam_h - 0.15 + 0.5 * (0.55 * cam_h + 0.15)],
            boss_r,
            0.55 * cam_h + 0.15,
            8,
            0.0,
            chamfer * 0.4,
        );
        let index_r = (0.18 * cam_base_r).max(0.65);
        let index_off = (0.55 * cam_base_r)
            .min(cam_base_r - index_r - 0.25)
            .max(0.2);
        write_chamfered_cylinder_z_stl(
            &mut cam_stl,
            [
                cx + index_off * phase_angle.cos(),
                cam_outer_r + index_off * phase_angle.sin(),
                cam_h - 0.12 + 0.5 * (0.35 * cam_h + 0.12),
            ],
            index_r,
            0.35 * cam_h + 0.12,
            8,
            0.0,
            0.0,
        );
        // Companion desmodromic Scotch-yoke follower fork sized to `2 * R_outer + backlash_mm`
        // laid flat on `z = 0` with bottom elephant-foot chamfer.
        let yoke_y0 = 2.0 * cam_outer_r + bed_gap_mm;
        // Base bridge crossbar joining the two follower cheeks.
        write_chamfered_box_stl(
            &mut cam_stl,
            [cx, yoke_y0 + 0.5 * cheek_t, 0.5 * yoke_h],
            [yoke_outer_w, cheek_t, yoke_h],
            chamfer,
        );
        // Left & right captive follower cheeks straddling the shaped dwell-cam lobe.
        let cheek_dx = 0.5 * (yoke_slot_w + cheek_t);
        for sign in [-1.0_f32, 1.0_f32] {
            write_chamfered_box_stl(
                &mut cam_stl,
                [
                    cx + sign * cheek_dx,
                    yoke_y0 + cheek_t - 0.15 + 0.5 * yoke_cheek_len,
                    0.5 * yoke_h,
                ],
                [cheek_t, yoke_cheek_len, yoke_h],
                chamfer,
            );
        }
        cx_mm += cell_w + bed_gap_mm;
    }
    let _ = writeln!(cam_stl, "endsolid {cam_solid}");
    plates.insert("plate_camshaft.stl".to_owned(), cam_stl);

    // --- Plate 5: Companion `0.15 / 0.25 / 0.35 mm` rod-clearance calibration coupon ---
    if opts.include_clearance_coupon {
        plates.insert(
            "plate_clearance_coupon.stl".to_owned(),
            export_clearance_coupon_stl(opts),
        );
    }

    plates
}

fn short_pin_tag(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .take(4)
        .collect();
    if cleaned.is_empty() {
        "IO".to_owned()
    } else {
        cleaned
    }
}

/// Compact 3×5 bitmap font (row 0 = top, bit 2 = left column, bit 0 = right column).
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b110, 0b101, 0b101, 0b101, 0b101],
        'O' | '0' => [0b010, 0b101, 0b101, 0b101, 0b010],
        'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
        'Q' => [0b010, 0b101, 0b101, 0b111, 0b011],
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b110, 0b001, 0b010, 0b100, 0b111],
        '3' => [0b110, 0b001, 0b010, 0b001, 0b110],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b110, 0b001, 0b110],
        '6' => [0b011, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b110],
        _ => [0b000, 0b000, 0b111, 0b000, 0b000],
    }
}

/// Emits watertight 2-manifold raised 3D relief text onto a horizontal `+Z` surface at `base_z_mm`.
/// Enforces a `0.45 mm` minimum printable pixel width for standard `0.4 mm` FDM nozzles while
/// keeping a `6%` cell inset so adjacent pixels never share non-manifold coincident edges.
#[allow(clippy::too_many_arguments)]
fn write_embossed_text_stl(
    out: &mut String,
    text: &str,
    center_x_mm: f32,
    center_y_mm: f32,
    base_z_mm: f32,
    max_len_mm: f32,
    max_h_mm: f32,
    relief_h_mm: f32,
) {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.is_empty() || max_len_mm <= 0.8 || max_h_mm <= 0.8 || relief_h_mm <= 0.05 {
        return;
    }
    let total_cols = chars.len() * 4 - 1;
    let pitch = (max_len_mm / total_cols as f32).min(max_h_mm / 5.0);
    if pitch < 0.46 {
        return;
    }
    let pix = (pitch * 0.94).max(0.45);
    let embed = 0.12_f32.min(base_z_mm * 0.4);
    let total_z = relief_h_mm + embed;
    let z_center = base_z_mm - embed + 0.5 * total_z;
    let total_w = total_cols as f32 * pitch;
    let total_h = 5.0 * pitch;
    let x0 = center_x_mm - 0.5 * total_w;
    let y0 = center_y_mm - 0.5 * total_h;

    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph_3x5(ch);
        let col_base = ci * 4;
        for (ri, &bits) in rows.iter().enumerate() {
            let py = y0 + (4 - ri) as f32 * pitch + 0.5 * pitch;
            for col in 0..3 {
                if (bits & (1 << (2 - col))) != 0 {
                    let px = x0 + (col_base + col) as f32 * pitch + 0.5 * pitch;
                    write_box_stl(out, [px, py, z_center], [pix, pix, total_z]);
                }
            }
        }
    }
}

fn sanitize_stl_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn write_box_stl(out: &mut String, center: [f32; 3], size: [f32; 3]) {
    write_oriented_box_z_stl(out, center, size, 0.0);
}

fn write_chamfered_box_stl(
    out: &mut String,
    center: [f32; 3],
    size: [f32; 3],
    bottom_chamfer_mm: f32,
) {
    let c = bottom_chamfer_mm.clamp(
        0.0,
        (0.15 * size[0]).min(0.15 * size[1]).min(0.25 * size[2]),
    );
    if c < 0.02 {
        write_box_stl(out, center, size);
        return;
    }
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let bx = hx - c;
    let by = hy - c;
    let z0 = center[2] - 0.5 * size[2];
    let zm = z0 + c;
    let z1 = center[2] + 0.5 * size[2];

    let ring = |rx: f32, ry: f32, z: f32| -> [[f32; 3]; 4] {
        [
            [center[0] - rx, center[1] - ry, z],
            [center[0] + rx, center[1] - ry, z],
            [center[0] + rx, center[1] + ry, z],
            [center[0] - rx, center[1] + ry, z],
        ]
    };
    let b = ring(bx, by, z0);
    let m = ring(hx, hy, zm);
    let t = ring(hx, hy, z1);

    // Bottom cap (-Z) and top cap (+Z).
    write_tri(out, [0.0, 0.0, -1.0], b[0], b[3], b[2]);
    write_tri(out, [0.0, 0.0, -1.0], b[0], b[2], b[1]);
    write_tri(out, [0.0, 0.0, 1.0], t[0], t[1], t[2]);
    write_tri(out, [0.0, 0.0, 1.0], t[0], t[2], t[3]);

    // 45° bottom elephant-foot chamfer skirt (`b -> m`) and vertical walls (`m -> t`).
    for i in 0..4usize {
        let j = (i + 1) % 4;
        let cn = tri_normal(b[i], b[j], m[j]);
        write_tri(out, cn, b[i], b[j], m[j]);
        write_tri(out, cn, b[i], m[j], m[i]);

        let wn = tri_normal(m[i], m[j], t[j]);
        write_tri(out, wn, m[i], m[j], t[j]);
        write_tri(out, wn, m[i], t[j], t[i]);
    }
}

fn write_chamfered_cylinder_z_stl(
    out: &mut String,
    center: [f32; 3],
    radius: f32,
    height: f32,
    sides: usize,
    bottom_chamfer_mm: f32,
    top_chamfer_mm: f32,
) {
    let cb = bottom_chamfer_mm.clamp(0.0, (0.45 * radius).min(0.40 * height));
    let ct = top_chamfer_mm.clamp(0.0, (0.45 * radius).min(0.40 * height));
    if cb < 0.02 && ct < 0.02 {
        write_cylinder_z_stl(out, center, radius, height, sides);
        return;
    }

    let z0 = center[2] - 0.5 * height;
    let z1 = center[2] + 0.5 * height;
    let mut rings: Vec<(f32, f32)> = Vec::with_capacity(4);
    if cb >= 0.02 {
        rings.push((z0, (radius - cb).max(0.2 * radius)));
        rings.push((z0 + cb, radius));
    } else {
        rings.push((z0, radius));
    }
    if ct >= 0.02 {
        if z1 - ct > rings.last().map_or(z0, |r| r.0) + 1.0e-3 {
            rings.push((z1 - ct, radius));
        }
        rings.push((z1, (radius - ct).max(0.2 * radius)));
    } else {
        rings.push((z1, radius));
    }

    let bot_c = [center[0], center[1], z0];
    let top_c = [center[0], center[1], z1];
    let mut ring_pts: Vec<Vec<[f32; 3]>> = Vec::with_capacity(rings.len());
    for &(z, r) in &rings {
        let mut pts = Vec::with_capacity(sides);
        for i in 0..sides {
            let a = (i as f32) * TAU / (sides as f32);
            let (sa, ca) = a.sin_cos();
            pts.push([center[0] + r * ca, center[1] + r * sa, z]);
        }
        ring_pts.push(pts);
    }

    let first = &ring_pts[0];
    let last = &ring_pts[ring_pts.len() - 1];
    for i in 0..sides {
        let j = (i + 1) % sides;
        write_tri(out, [0.0, 0.0, -1.0], bot_c, first[j], first[i]);
        write_tri(out, [0.0, 0.0, 1.0], top_c, last[i], last[j]);
    }
    for w in ring_pts.windows(2) {
        let lo = &w[0];
        let hi = &w[1];
        for i in 0..sides {
            let j = (i + 1) % sides;
            let n = tri_normal(lo[i], lo[j], hi[j]);
            write_tri(out, n, lo[i], lo[j], hi[j]);
            write_tri(out, n, lo[i], hi[j], hi[i]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_shaped_dwell_cam_z_stl(
    out: &mut String,
    center: [f32; 3],
    clock: &ClockSchedule,
    phase: usize,
    base_radius_mm: f32,
    lift_mm: f32,
    height_mm: f32,
    samples: usize,
    bottom_chamfer_mm: f32,
) {
    let n = samples.max(24);
    let cb = bottom_chamfer_mm.clamp(0.0, (0.35 * base_radius_mm).min(0.40 * height_mm));
    let z0 = center[2] - 0.5 * height_mm;
    let z1 = center[2] + 0.5 * height_mm;

    let mut radii = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64) / (n as f64);
        let lift = clock
            .value_and_deriv_at_cycle_fraction(phase, ClockChannel::Main, u)
            .0
            .clamp(0.0, 1.0) as f32;
        radii.push(base_radius_mm + lift * lift_mm);
    }

    let z_levels: Vec<(f32, f32)> = if cb >= 0.02 {
        vec![(z0, -cb), (z0 + cb, 0.0), (z1, 0.0)]
    } else {
        vec![(z0, 0.0), (z1, 0.0)]
    };

    let mut ring_pts: Vec<Vec<[f32; 3]>> = Vec::with_capacity(z_levels.len());
    for &(z, dr) in &z_levels {
        let mut pts = Vec::with_capacity(n);
        for (i, &r_base) in radii.iter().enumerate() {
            let a = (i as f32) * TAU / (n as f32);
            let (sa, ca) = a.sin_cos();
            let r = (r_base + dr).max(0.25 * base_radius_mm);
            pts.push([center[0] + r * ca, center[1] + r * sa, z]);
        }
        ring_pts.push(pts);
    }

    let bot_c = [center[0], center[1], z0];
    let top_c = [center[0], center[1], z1];
    let first = &ring_pts[0];
    let last = &ring_pts[ring_pts.len() - 1];
    for i in 0..n {
        let j = (i + 1) % n;
        write_tri(out, [0.0, 0.0, -1.0], bot_c, first[j], first[i]);
        write_tri(out, [0.0, 0.0, 1.0], top_c, last[i], last[j]);
    }
    for w in ring_pts.windows(2) {
        let lo = &w[0];
        let hi = &w[1];
        for i in 0..n {
            let j = (i + 1) % n;
            let n_tri = tri_normal(lo[i], lo[j], hi[j]);
            write_tri(out, n_tri, lo[i], lo[j], hi[j]);
            write_tri(out, n_tri, lo[i], hi[j], hi[i]);
        }
    }
}

fn tri_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cr = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
    if len > 1.0e-9 {
        [cr[0] / len, cr[1] / len, cr[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn write_oriented_box_z_stl(out: &mut String, center: [f32; 3], size: [f32; 3], angle_z: f32) {
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let (sa, ca) = angle_z.sin_cos();

    let xform_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        [
            center[0] + ca * lx - sa * ly,
            center[1] + sa * lx + ca * ly,
            center[2] + lz,
        ]
    };
    let xform_n =
        |nx: f32, ny: f32, nz: f32| -> [f32; 3] { [ca * nx - sa * ny, sa * nx + ca * ny, nz] };

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, hy, -hz],
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [-hx, hy, -hz],
                [hx, hy, -hz],
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
            ],
        ),
    ];

    for (n, q) in faces {
        let wn = xform_n(n[0], n[1], n[2]);
        let p0 = xform_pt(q[0][0], q[0][1], q[0][2]);
        let p1 = xform_pt(q[1][0], q[1][1], q[1][2]);
        let p2 = xform_pt(q[2][0], q[2][1], q[2][2]);
        let p3 = xform_pt(q[3][0], q[3][1], q[3][2]);
        write_tri(out, wn, p0, p1, p2);
        write_tri(out, wn, p0, p2, p3);
    }
}

fn write_cylinder_z_stl(
    out: &mut String,
    center: [f32; 3],
    radius: f32,
    height: f32,
    sides: usize,
) {
    let hz = 0.5 * height;
    let z0 = center[2] - hz;
    let z1 = center[2] + hz;
    let top_c = [center[0], center[1], z1];
    let bot_c = [center[0], center[1], z0];

    for i in 0..sides {
        let a0 = (i as f32) * TAU / (sides as f32);
        let a1 = ((i + 1) as f32) * TAU / (sides as f32);
        let am = 0.5 * (a0 + a1);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let (sm, cm) = am.sin_cos();

        let b0 = [center[0] + radius * c0, center[1] + radius * s0, z0];
        let b1 = [center[0] + radius * c1, center[1] + radius * s1, z0];
        let t0 = [center[0] + radius * c0, center[1] + radius * s0, z1];
        let t1 = [center[0] + radius * c1, center[1] + radius * s1, z1];

        let side_n = [cm, sm, 0.0];
        write_tri(out, side_n, b0, b1, t1);
        write_tri(out, side_n, b0, t1, t0);
        write_tri(out, [0.0, 0.0, 1.0], top_c, t0, t1);
        write_tri(out, [0.0, 0.0, -1.0], bot_c, b1, b0);
    }
}

fn write_flat_cylinder_y_stl(
    out: &mut String,
    center: [f32; 3],
    radius: f32,
    length: f32,
    sides: usize,
) {
    let hy = 0.5 * length;
    let y0 = center[1] - hy;
    let y1 = center[1] + hy;
    let end_p = [center[0], y1, center[2]];
    let end_m = [center[0], y0, center[2]];
    let half_step = 0.5 * TAU / (sides as f32);

    for i in 0..sides {
        let a0 = (i as f32) * TAU / (sides as f32) + half_step;
        let a1 = ((i + 1) as f32) * TAU / (sides as f32) + half_step;
        let am = 0.5 * (a0 + a1);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let (sm, cm) = am.sin_cos();

        let b0 = [center[0] + radius * c0, y0, center[2] + radius * s0];
        let b1 = [center[0] + radius * c1, y0, center[2] + radius * s1];
        let t0 = [center[0] + radius * c0, y1, center[2] + radius * s0];
        let t1 = [center[0] + radius * c1, y1, center[2] + radius * s1];

        let side_n = [cm, 0.0, sm];
        write_tri(out, side_n, b0, t1, b1);
        write_tri(out, side_n, b0, t0, t1);
        write_tri(out, [0.0, 1.0, 0.0], end_p, t1, t0);
        write_tri(out, [0.0, -1.0, 0.0], end_m, b0, b1);
    }
}

fn write_cylinder_y_stl(
    out: &mut String,
    center: [f32; 3],
    radius: f32,
    length: f32,
    sides: usize,
) {
    let hy = 0.5 * length;
    let y0 = center[1] - hy;
    let y1 = center[1] + hy;
    let end_p = [center[0], y1, center[2]];
    let end_m = [center[0], y0, center[2]];

    for i in 0..sides {
        let a0 = (i as f32) * TAU / (sides as f32);
        let a1 = ((i + 1) as f32) * TAU / (sides as f32);
        let am = 0.5 * (a0 + a1);
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let (sm, cm) = am.sin_cos();

        let b0 = [center[0] + radius * c0, y0, center[2] + radius * s0];
        let b1 = [center[0] + radius * c1, y0, center[2] + radius * s1];
        let t0 = [center[0] + radius * c0, y1, center[2] + radius * s0];
        let t1 = [center[0] + radius * c1, y1, center[2] + radius * s1];

        let side_n = [cm, 0.0, sm];
        write_tri(out, side_n, b0, t1, b1);
        write_tri(out, side_n, b0, t0, t1);
        write_tri(out, [0.0, 1.0, 0.0], end_p, t1, t0);
        write_tri(out, [0.0, -1.0, 0.0], end_m, b0, b1);
    }
}

fn write_tri(out: &mut String, n: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
    let _ = writeln!(out, "  facet normal {:.6} {:.6} {:.6}", n[0], n[1], n[2]);
    let _ = writeln!(out, "    outer loop");
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", a[0], a[1], a[2]);
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", b[0], b[1], b[2]);
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", c[0], c[1], c[2]);
    let _ = writeln!(out, "    endloop");
    let _ = writeln!(out, "  endfacet");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mirror_pnr::{MirrorPnrOptions, place_and_route_mirror};
    use crate::pdk::Pdk0Rules;
    use crate::reversible_synth::{build_cuccaro_adder_rev, lower_rev_netlist};
    use steric_sim::{MaterialPreset, build_reversible_fredkin_gate};

    #[test]
    fn clearance_coupon_is_watertight_manifold_and_grounded_on_build_plate() {
        let opts = StlExportOptions::default();
        let stl = export_clearance_coupon_stl(opts);
        let audit = audit_ascii_stl_mesh(&stl);
        assert!(
            audit.is_watertight_manifold(),
            "clearance coupon failed watertight manifold audit: {audit:#?}"
        );
        assert!(
            audit.min_mm[2] >= -1.0e-3 && audit.min_mm[2] <= 1.0e-3,
            "coupon must sit flat on z = 0, got min_z = {}",
            audit.min_mm[2]
        );
        let ext = audit.extents_mm();
        assert!(ext[0] >= 44.0 && ext[0] <= 50.0, "coupon X={}", ext[0]);
        assert!(ext[1] >= 18.0 && ext[1] <= 45.0, "coupon Y={}", ext[1]);
        assert!(ext[2] >= 3.0 && ext[2] <= 15.0, "coupon Z={}", ext[2]);
    }

    #[test]
    fn p3c_gate_desktop_fab_split_plates_for_rev_fredkin_and_cuccaro1_are_watertight_manifolds() {
        let opts = StlExportOptions::default();
        let fredkin =
            build_reversible_fredkin_gate(MaterialPreset::PolymerMm, [true, true, false], 300.0);
        let cuccaro_graph = lower_rev_netlist(&build_cuccaro_adder_rev(1)).unwrap();
        let cuccaro1 = place_and_route_mirror(
            &cuccaro_graph,
            Pdk0Rules::for_material(MaterialPreset::PolymerMm),
            MirrorPnrOptions::retractile_pdk0(1_200.0),
        )
        .spec;

        for (label, spec) in [("rev_fredkin", &fredkin), ("cuccaro1", &cuccaro1)] {
            let plates = export_split_plates_stl(spec, opts);
            for required in [
                "plate_frame.stl",
                "plate_rods.stl",
                "plate_camshaft.stl",
                "plate_clearance_coupon.stl",
            ] {
                assert!(
                    plates.contains_key(required),
                    "{label}: missing Desktop Fab plate '{required}'"
                );
            }
            for (name, stl) in &plates {
                let audit = audit_ascii_stl_mesh(stl);
                assert!(
                    audit.is_watertight_manifold(),
                    "{label}/{name} failed watertight manifold audit: {audit:#?}"
                );
                assert!(
                    audit.min_mm[2] >= -1.0e-3,
                    "{label}/{name} extends below build plate z = 0: min_z = {}",
                    audit.min_mm[2]
                );
                let ext = audit.extents_mm();
                assert!(
                    ext[0] > 5.0 && ext[1] > 5.0 && ext[2] > 1.0,
                    "{label}/{name} degenerate bounding box: {ext:?}"
                );
                assert!(
                    ext[0] <= 220.0 && ext[1] <= 220.0,
                    "{label}/{name} exceeds standard 220x220 mm desktop FDM print bed: {ext:?}"
                );
            }

            // Confirm elephant-foot bottom chamfers actually emit chamfer skirts vs chamfer = 0.0.
            let unchamfered = export_split_plates_stl(
                spec,
                StlExportOptions {
                    elephant_foot_chamfer_mm: 0.0,
                    ..opts
                },
            );
            let a_chamf = audit_ascii_stl_mesh(&plates["plate_rods.stl"]);
            let a_plain = audit_ascii_stl_mesh(&unchamfered["plate_rods.stl"]);
            assert!(
                a_chamf.triangle_count > a_plain.triangle_count,
                "{label}: expected elephant-foot chamfer triangles ({}) > unchamfered ({})",
                a_chamf.triangle_count,
                a_plain.triangle_count
            );

            // Confirm embossed pin & frame labels emit watertight manifold relief geometry.
            let unembossed = export_split_plates_stl(
                spec,
                StlExportOptions {
                    emboss_pin_labels: false,
                    ..opts
                },
            );
            let a_emb_frame = audit_ascii_stl_mesh(&plates["plate_frame.stl"]);
            let a_raw_frame = audit_ascii_stl_mesh(&unembossed["plate_frame.stl"]);
            assert!(
                a_emb_frame.is_watertight_manifold()
                    && a_emb_frame.triangle_count > a_raw_frame.triangle_count,
                "{label}: embossed plate_frame.stl should be watertight with more triangles ({} > {})",
                a_emb_frame.triangle_count,
                a_raw_frame.triangle_count
            );
        }
    }

    #[test]
    fn assembly_guide_generates_five_steps_and_markdown_manual() {
        let fredkin =
            build_reversible_fredkin_gate(MaterialPreset::PolymerMm, [true, true, false], 300.0);
        let opts = StlExportOptions::default();
        let steps = build_assembly_guide(&fredkin, opts);
        assert_eq!(steps.len(), 5);
        assert_eq!(steps[0].step_number, 1);
        assert_eq!(steps[4].step_number, 5);
        let md = format_assembly_guide_md(&fredkin, opts);
        assert!(md.contains("Desktop 3D-Print Assembly Guide"));
        assert!(md.contains("Step 1:"));
        assert!(md.contains("Step 5:"));
        assert!(md.contains("plate_clearance_coupon.stl"));
    }

    #[test]
    fn m4_shaped_dwell_cam_stl_is_watertight_and_tracks_cam_spec_radius_and_backlash() {
        use steric_sim::{
            CamFollowerSpec, ClockTrainPhysicsMode, MaterialPreset, PresetCircuit,
            build_preset_circuit,
        };

        let mut small_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let mut small_cam = CamFollowerSpec::polymer_pla_default();
        small_cam.base_radius_strokes = 0.80;
        small_cam.backlash_strokes = 0.04;
        small_spec.clock = small_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(small_cam));

        let mut large_spec = small_spec.clone();
        let mut large_cam = small_cam;
        large_cam.base_radius_strokes = 2.60;
        large_cam.backlash_strokes = 0.14;
        large_spec.clock = large_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(large_cam));

        let opts = StlExportOptions::default();
        let small_plates = export_split_plates_stl(&small_spec, opts);
        let large_plates = export_split_plates_stl(&large_spec, opts);

        let a_small = audit_ascii_stl_mesh(&small_plates["plate_camshaft.stl"]);
        let a_large = audit_ascii_stl_mesh(&large_plates["plate_camshaft.stl"]);
        assert!(
            a_small.is_watertight_manifold(),
            "small shaped dwell-cam plate_camshaft.stl not watertight: {a_small:?}"
        );
        assert!(
            a_large.is_watertight_manifold(),
            "large shaped dwell-cam plate_camshaft.stl not watertight: {a_large:?}"
        );
        assert!(a_small.min_mm[2].abs() < 0.05 && a_large.min_mm[2].abs() < 0.05);
        assert!(
            a_small.triangle_count >= 1000 && a_large.triangle_count >= 1000,
            "shaped dwell-cam plate should emit high-resolution lobe + yoke geometry: small={} large={}",
            a_small.triangle_count,
            a_large.triangle_count
        );
        assert!(
            a_large.max_mm[0] > a_small.max_mm[0] + 10.0,
            "enlarged CamFollowerSpec base_radius + backlash must widen exported shaped dwell-cam plate: small=({:.1}x{:.1}) large=({:.1}x{:.1})",
            a_small.max_mm[0],
            a_small.max_mm[1],
            a_large.max_mm[0],
            a_large.max_mm[1]
        );
    }
}
