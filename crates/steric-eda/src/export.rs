//! Watertight ASCII STL mesh export for 3D printing and CAD inspection.

use std::fmt::Write;

use steric_sim::{Axis, CircuitSpec, MotionKind};

/// Exports a [`CircuitSpec`] as a watertight ASCII STL mesh scaled into millimeters.
///
/// - For `polymer-mm` (`L0 = 3.0 mm`), `mm_per_stroke = spec.scale.length_m * 1000.0` (`3.0 mm`)
///   produces a direct 1:1 3D-printable model.
/// - For nanoscale designs, pass an explicit visual scale (e.g. `mm_per_stroke = 5.0`) to inspect
///   or print a scaled-up tabletop demonstrator.
#[must_use]
pub fn export_ascii_stl(
    spec: &CircuitSpec,
    rod_q: Option<&[f64]>,
    mm_per_stroke: f32,
    include_guides: bool,
) -> String {
    let s = mm_per_stroke.max(0.01);
    let mut out = String::with_capacity(spec.rods.len() * 2048);
    let _ = writeln!(out, "solid {}", sanitize_stl_name(&spec.name));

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
        let center = r.motion.transform_point(base_center, q);
        write_box_stl(&mut out, scale3(center, s), scale3(size, s));

        if let MotionKind::ParallelCrank {
            pivots,
            crank_radius,
            angle_start_rad,
            angle_sweep_rad,
        } = r.motion
        {
            let theta = angle_start_rad + q * angle_sweep_rad;
            let (st, ct) = theta.sin_cos();
            for p in pivots {
                // Export base pivot post and crank arm bounding prism.
                write_box_stl(&mut out, scale3(p, s), scale3([0.28, 0.28, 0.44], s));
                let mid = [
                    p[0] + 0.5 * crank_radius * ct,
                    p[1] + 0.5 * crank_radius * st,
                    p[2],
                ];
                let arm_size = [
                    (crank_radius * ct.abs()).max(0.22),
                    (crank_radius * st.abs()).max(0.22),
                    0.16,
                ];
                write_box_stl(&mut out, scale3(mid, s), scale3(arm_size, s));
            }
        }
    }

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
        write_box_stl(&mut out, scale3(center, s), scale3(k.size, s));
    }

    if include_guides {
        for g in &spec.guides {
            write_box_stl(&mut out, scale3(g.center, s), scale3(g.size, s));
        }
    }

    let _ = writeln!(out, "endsolid {}", sanitize_stl_name(&spec.name));
    out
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
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let x0 = center[0] - hx;
    let x1 = center[0] + hx;
    let y0 = center[1] - hy;
    let y1 = center[1] + hy;
    let z0 = center[2] - hz;
    let z1 = center[2] + hz;

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        ),
        (
            [0.0, 0.0, -1.0],
            [[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]],
        ),
    ];

    for (n, q) in faces {
        write_tri(out, n, q[0], q[1], q[2]);
        write_tri(out, n, q[0], q[2], q[3]);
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
