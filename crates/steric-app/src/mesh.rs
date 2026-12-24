//! Procedural CAD primitive meshes (chamfered unit box & contact octahedron).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Single static mesh vertex with position and faceted CAD normal.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    /// Local vertex position in `[-0.5, +0.5]^3`.
    pub pos: [f32; 3],
    /// Outward unit normal.
    pub normal: [f32; 3],
}

/// Indexed triangle mesh ready for GPU upload.
#[derive(Debug, Clone)]
pub struct MeshData {
    /// Interleaved vertices.
    pub vertices: Vec<MeshVertex>,
    /// Triangle index list.
    pub indices: Vec<u16>,
}

/// Builds a faceted chamfered unit cube in `[-0.5, +0.5]^3` with bevel width `b` (`0.0 < b < 0.24`).
///
/// Uses crisp flat normals on all 6 main faces, 12 edge chamfers, and 8 corner facets so
/// specular highlights trace every rod edge cleanly in dense 3D assemblies.
#[must_use]
pub fn build_chamfered_box(bevel: f32) -> MeshData {
    let b = bevel.clamp(0.02, 0.22);
    let h = 0.5_f32;
    let i = h - b;

    let mut vertices = Vec::with_capacity(144);
    let mut indices = Vec::with_capacity(240);

    let mut push_tri = |a: Vec3, b_pt: Vec3, c: Vec3| {
        let n = (b_pt - a).cross(c - a).normalize_or_zero();
        let base = vertices.len() as u16;
        vertices.push(MeshVertex {
            pos: a.to_array(),
            normal: n.to_array(),
        });
        vertices.push(MeshVertex {
            pos: b_pt.to_array(),
            normal: n.to_array(),
        });
        vertices.push(MeshVertex {
            pos: c.to_array(),
            normal: n.to_array(),
        });
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    let mut push_quad = |a: Vec3, b_pt: Vec3, c: Vec3, d: Vec3| {
        push_tri(a, b_pt, c);
        push_tri(a, c, d);
    };

    // Helper: face corner on one of the 6 recessed main faces.
    // +X face
    push_quad(
        Vec3::new(h, -i, -i),
        Vec3::new(h, i, -i),
        Vec3::new(h, i, i),
        Vec3::new(h, -i, i),
    );
    // -X face
    push_quad(
        Vec3::new(-h, i, -i),
        Vec3::new(-h, -i, -i),
        Vec3::new(-h, -i, i),
        Vec3::new(-h, i, i),
    );
    // +Y face
    push_quad(
        Vec3::new(i, h, -i),
        Vec3::new(-i, h, -i),
        Vec3::new(-i, h, i),
        Vec3::new(i, h, i),
    );
    // -Y face
    push_quad(
        Vec3::new(-i, -h, -i),
        Vec3::new(i, -h, -i),
        Vec3::new(i, -h, i),
        Vec3::new(-i, -h, i),
    );
    // +Z face
    push_quad(
        Vec3::new(-i, -i, h),
        Vec3::new(i, -i, h),
        Vec3::new(i, i, h),
        Vec3::new(-i, i, h),
    );
    // -Z face
    push_quad(
        Vec3::new(-i, i, -h),
        Vec3::new(i, i, -h),
        Vec3::new(i, -i, -h),
        Vec3::new(-i, -i, -h),
    );

    // 4 edge chamfers parallel to X (between +/-Y and +/-Z faces).
    for (sy, sz) in [(1.0_f32, 1.0_f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let p_y0 = Vec3::new(-i, sy * h, sz * i);
        let p_y1 = Vec3::new(i, sy * h, sz * i);
        let p_z0 = Vec3::new(-i, sy * i, sz * h);
        let p_z1 = Vec3::new(i, sy * i, sz * h);
        let desired_n = Vec3::new(0.0, sy, sz);
        let n = (p_y1 - p_y0).cross(p_z1 - p_y0);
        if n.dot(desired_n) >= 0.0 {
            push_quad(p_y0, p_y1, p_z1, p_z0);
        } else {
            push_quad(p_y0, p_z0, p_z1, p_y1);
        }
    }

    // 4 edge chamfers parallel to Y (between +/-X and +/-Z faces).
    for (sx, sz) in [(1.0_f32, 1.0_f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let p_x0 = Vec3::new(sx * h, -i, sz * i);
        let p_x1 = Vec3::new(sx * h, i, sz * i);
        let p_z0 = Vec3::new(sx * i, -i, sz * h);
        let p_z1 = Vec3::new(sx * i, i, sz * h);
        let desired_n = Vec3::new(sx, 0.0, sz);
        let n = (p_x1 - p_x0).cross(p_z1 - p_x0);
        if n.dot(desired_n) >= 0.0 {
            push_quad(p_x0, p_x1, p_z1, p_z0);
        } else {
            push_quad(p_x0, p_z0, p_z1, p_x1);
        }
    }

    // 4 edge chamfers parallel to Z (between +/-X and +/-Y faces).
    for (sx, sy) in [(1.0_f32, 1.0_f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let p_x0 = Vec3::new(sx * h, sy * i, -i);
        let p_x1 = Vec3::new(sx * h, sy * i, i);
        let p_y0 = Vec3::new(sx * i, sy * h, -i);
        let p_y1 = Vec3::new(sx * i, sy * h, i);
        let desired_n = Vec3::new(sx, sy, 0.0);
        let n = (p_x1 - p_x0).cross(p_y1 - p_x0);
        if n.dot(desired_n) >= 0.0 {
            push_quad(p_x0, p_x1, p_y1, p_y0);
        } else {
            push_quad(p_x0, p_y0, p_y1, p_x1);
        }
    }

    // 8 corner triangular facets.
    for sx in [-1.0_f32, 1.0] {
        for sy in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                let px = Vec3::new(sx * h, sy * i, sz * i);
                let py = Vec3::new(sx * i, sy * h, sz * i);
                let pz = Vec3::new(sx * i, sy * i, sz * h);
                let desired_n = Vec3::new(sx, sy, sz);
                if (py - px).cross(pz - px).dot(desired_n) >= 0.0 {
                    push_tri(px, py, pz);
                } else {
                    push_tri(px, pz, py);
                }
            }
        }
    }

    MeshData { vertices, indices }
}

/// Builds a faceted unit octahedron for active steric contact force glyphs.
#[must_use]
pub fn build_octahedron() -> MeshData {
    let pts = [
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(-0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(0.0, 0.0, -0.5),
    ];
    let tris = [
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(24);
    for (ia, ib, ic) in tris {
        let a = pts[ia];
        let b = pts[ib];
        let c = pts[ic];
        let n = (b - a).cross(c - a).normalize_or_zero();
        let base = vertices.len() as u16;
        for p in [a, b, c] {
            vertices.push(MeshVertex {
                pos: p.to_array(),
                normal: n.to_array(),
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    MeshData { vertices, indices }
}

/// Builds a faceted unit cylinder aligned along Z (`radius = 0.5`, `z in [-0.5, +0.5]`)
/// for `PDK-1` rotary pivot pins.
#[must_use]
pub fn build_cylinder(sides: usize) -> MeshData {
    let n = sides.max(8);
    let mut vertices = Vec::with_capacity(n * 12);
    let mut indices = Vec::with_capacity(n * 12);

    let mut push_tri = |a: Vec3, b: Vec3, c: Vec3, normal: Vec3| {
        let base = vertices.len() as u16;
        for p in [a, b, c] {
            vertices.push(MeshVertex {
                pos: p.to_array(),
                normal: normal.to_array(),
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    let top_c = Vec3::new(0.0, 0.0, 0.5);
    let bot_c = Vec3::new(0.0, 0.0, -0.5);

    for i in 0..n {
        let a0 = (i as f32) * std::f32::consts::TAU / (n as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (n as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        let t0 = Vec3::new(0.5 * c0, 0.5 * s0, 0.5);
        let t1 = Vec3::new(0.5 * c1, 0.5 * s1, 0.5);
        let b0 = Vec3::new(0.5 * c0, 0.5 * s0, -0.5);
        let b1 = Vec3::new(0.5 * c1, 0.5 * s1, -0.5);

        let side_n = Vec3::new(c0 + c1, s0 + s1, 0.0).normalize_or_zero();
        push_tri(b0, b1, t1, side_n);
        push_tri(b0, t1, t0, side_n);
        push_tri(top_c, t0, t1, Vec3::Z);
        push_tri(bot_c, b1, b0, Vec3::NEG_Z);
    }

    MeshData { vertices, indices }
}
