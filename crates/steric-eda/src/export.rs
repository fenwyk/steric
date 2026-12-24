//! Watertight ASCII STL mesh export for 3D printing (`polymer-mm`) and CAD inspection.
//!
//! Supports `PDK-0` linear sliding rods (with slotted `U`-channel guide rails) and `PDK-1`
//! Merkle rotary linkages (with true oriented crank arms, watertight polygonal cylindrical pivot
//! and wrist pins, snap-fit perimeter carrier frames, and a 4-phase side camshaft clock driver).

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::fmt::Write;

use steric_sim::{Axis, CircuitSpec, MotionKind};

/// Configuration for printable 3D macro assembly STL export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StlExportOptions {
    /// Millimeters per reduced stroke unit (`3.0` for 1:1 `polymer-mm` printing).
    pub mm_per_stroke: f32,
    /// Include slotted guide channels (`PDK-0`) or pivot anchor bosses (`PDK-1`).
    pub include_guides: bool,
    /// Include bottom carrier plate, corner standoff pillars, and perimeter retaining rails.
    pub include_carrier_frame: bool,
    /// Include 4-phase side camshaft, eccentric cam lobes, hand-crank boss, and clock-bus bars.
    pub include_camshaft_clock: bool,
    /// Print-tolerance channel clearance in millimeters (default `0.25` mm for FDM/resin).
    pub clearance_mm: f32,
    /// Radial facet count for cylindrical pins, standoffs, and camshafts (default `16`).
    pub cylinder_sides: usize,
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
        }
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
            let num_phases = spec.clock.num_phases().clamp(1, 6);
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

/// Exports a [`CircuitSpec`] split into separate ready-to-slice 3D-print build plates laid flat
/// on `z = 0.0 mm` with zero overhanging knobs or fused clearances:
/// - `plate_frame.stl`: open-window carrier frame, corner standoffs, retaining rails & guides
/// - `plate_rods.stl`: every moving rod / coupler bar + attached interlock knobs pointing `+Z`
/// - `plate_cranks_pins.stl` (`PDK-1` only): swinging crank arms + cylindrical pivot & wrist pins
/// - `plate_camshaft.stl`: 4-phase drive shaft, hand-crank boss, eccentric cams & follower bars
#[must_use]
pub fn export_split_plates_stl(
    spec: &CircuitSpec,
    opts: StlExportOptions,
) -> BTreeMap<String, String> {
    let s = opts.mm_per_stroke.max(0.01);
    let sides = opts.cylinder_sides.clamp(8, 64);
    let clearance_stroke = (opts.clearance_mm / s).clamp(0.0, 0.35);
    let bed_gap_mm = 2.5_f32;
    let mut plates = BTreeMap::new();

    // --- Plate 1: Moving rods / coupler bars + attached knobs pointing strictly +Z (support-free!) ---
    let mut rods_stl = String::with_capacity(spec.rods.len() * 2048);
    let rods_solid = format!("{}_plate_rods", sanitize_stl_name(&spec.name));
    let _ = writeln!(rods_stl, "solid {rods_solid}");

    let mut cur_y_mm = 0.0_f32;
    for (idx, r) in spec.rods.iter().enumerate() {
        let len_mm = r.length * s;
        let w_mm = r.cross_section[0] * s;
        let h_mm = r.cross_section[1] * s;
        let bar_center = [0.5 * len_mm, cur_y_mm + 0.5 * w_mm, 0.5 * h_mm];
        write_box_stl(&mut rods_stl, bar_center, [len_mm, w_mm, h_mm]);

        // Attach all interlock knobs belonging to this rod, flipping -Z knobs to +Z so every rod
        // prints flat on its smooth back with zero overhangs!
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
                axial_stroke * s,
                cur_y_mm + 0.5 * w_mm + lateral_stroke * s,
                knob_z_mm,
            ];
            write_box_stl(&mut rods_stl, kc, [k_ax_size, k_lat_size, kh]);
        }

        cur_y_mm += w_mm.max(0.5 * s) + bed_gap_mm;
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
                    write_cylinder_z_stl(
                        &mut cranks_stl,
                        [x_mm + rad, y_mm + rad, 0.5 * h],
                        rad,
                        h,
                        sides,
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
                        // Crank arm laid flat on z = 0.
                        if x_mm + arm_l > max_row_w {
                            x_mm = 0.0;
                            y_mm += row_h + bed_gap_mm;
                            row_h = 0.0;
                        }
                        write_box_stl(
                            &mut cranks_stl,
                            [x_mm + 0.5 * arm_l, y_mm + 0.5 * arm_w, 0.5 * arm_h],
                            [arm_l, arm_w, arm_h],
                        );
                        x_mm += arm_l + bed_gap_mm;
                        row_h = row_h.max(arm_w);

                        // Base pivot pin + wrist pin standing upright on z = 0.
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
                            write_cylinder_z_stl(
                                &mut cranks_stl,
                                [x_mm + rad, y_mm + rad, 0.5 * h],
                                rad,
                                h,
                                sides,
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

    // --- Plate 3: Perimeter carrier frame, standoffs & slotted U-channel guides seated at z = 0 ---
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

    let mut frame_stl = String::with_capacity(8192);
    let frame_solid = format!("{}_plate_frame", sanitize_stl_name(&spec.name));
    let _ = writeln!(frame_stl, "solid {frame_solid}");

    let rail_w = 0.85_f32;
    let zb = z_bot + z_shift;
    let zt = z_top + z_shift;
    write_box_stl(
        &mut frame_stl,
        scale3([fcx, fy0 + 0.5 * rail_w, zb], s),
        scale3([fw, rail_w, plate_t], s),
    );
    write_box_stl(
        &mut frame_stl,
        scale3([fcx, fy1 - 0.5 * rail_w, zb], s),
        scale3([fw, rail_w, plate_t], s),
    );
    write_box_stl(
        &mut frame_stl,
        scale3([fx0 + 0.5 * rail_w, fcy, zb], s),
        scale3([rail_w, fh, plate_t], s),
    );
    write_box_stl(
        &mut frame_stl,
        scale3([fx1 - 0.5 * rail_w, fcy, zb], s),
        scale3([rail_w, fh, plate_t], s),
    );

    // Corner standoff posts rising cleanly from z = 0.
    let post_h = (zt - zb) + plate_t;
    let post_z = 0.5 * (zb + zt);
    for [px, py] in [
        [fx0 + 0.42, fy0 + 0.42],
        [fx1 - 0.42, fy0 + 0.42],
        [fx0 + 0.42, fy1 - 0.42],
        [fx1 - 0.42, fy1 - 0.42],
    ] {
        write_cylinder_z_stl(
            &mut frame_stl,
            scale3([px, py, post_z], s),
            0.34 * s,
            post_h * s,
            sides,
        );
    }

    // Slotted guide floors / anchor pads seated onto the frame coordinate system.
    if has_rotary {
        for g in &spec.guides {
            let gz = (g.center[2] + z_shift).max(0.5 * g.size[2]);
            write_box_stl(
                &mut frame_stl,
                scale3([g.center[0], g.center[1], gz], s),
                scale3(g.size, s),
            );
        }
    } else {
        for r in &spec.rods {
            let wall_t = 0.16_f32;
            let floor_t = 0.14_f32;
            let half_gap = 0.5 * r.cross_section[0] + clearance_stroke;
            let total_w = 2.0 * (half_gap + wall_t);
            let fz = (r.origin[2] + z_shift - 0.5 * r.cross_section[1] - clearance_stroke)
                .max(0.5 * floor_t);
            match r.axis {
                Axis::X => {
                    let cx = r.origin[0] + 0.5 * (r.length + 1.0);
                    write_box_stl(
                        &mut frame_stl,
                        scale3([cx, r.origin[1], fz], s),
                        scale3([r.length + 1.0, total_w, floor_t], s),
                    );
                }
                Axis::Y => {
                    let cy = r.origin[1] + 0.5 * (r.length + 1.0);
                    write_box_stl(
                        &mut frame_stl,
                        scale3([r.origin[0], cy, fz], s),
                        scale3([total_w, r.length + 1.0, floor_t], s),
                    );
                }
                Axis::Z => {}
            }
        }
    }
    let _ = writeln!(frame_stl, "endsolid {frame_solid}");
    plates.insert("plate_frame.stl".to_owned(), frame_stl);

    // --- Plate 4: 4-Phase camshaft, eccentric cam lobes, hand-crank & clock-bus bars on z = 0 ---
    let mut cam_stl = String::with_capacity(4096);
    let cam_solid = format!("{}_plate_camshaft", sanitize_stl_name(&spec.name));
    let _ = writeln!(cam_stl, "solid {cam_solid}");

    let num_phases = spec.clock.num_phases().clamp(1, 6);
    let shaft_r = 0.24 * s;
    let shaft_len = (fh + 1.8) * s;
    write_cylinder_y_stl(
        &mut cam_stl,
        [shaft_r, 0.5 * shaft_len, shaft_r],
        shaft_r,
        shaft_len,
        sides,
    );

    let crank_r = 0.55 * s;
    write_cylinder_z_stl(
        &mut cam_stl,
        [2.0 * shaft_r + bed_gap_mm + crank_r, crank_r, 0.5 * crank_r],
        crank_r,
        crank_r,
        8,
    );

    let cam_r = 0.46 * s;
    let cam_h = 0.34 * s;
    let mut cx_mm = 2.0 * shaft_r + 2.0 * crank_r + 2.0 * bed_gap_mm;
    for _p in 0..num_phases {
        write_cylinder_z_stl(
            &mut cam_stl,
            [cx_mm + cam_r, cam_r, 0.5 * cam_h],
            cam_r,
            cam_h,
            sides,
        );
        write_box_stl(
            &mut cam_stl,
            [cx_mm + cam_r, 2.0 * cam_r + bed_gap_mm + 0.75 * s, 0.11 * s],
            [0.28 * s, 1.5 * s, 0.22 * s],
        );
        cx_mm += 2.0 * cam_r + bed_gap_mm;
    }
    let _ = writeln!(cam_stl, "endsolid {cam_solid}");
    plates.insert("plate_camshaft.stl".to_owned(), cam_stl);

    plates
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
