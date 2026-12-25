//! Procedural CAD primitive meshes (chamfered unit box, contact octahedron, pivot/camshaft
//! cylinders, and machined hollow flywheel rim).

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

/// Builds a lightweight 24-vertex / 12-triangle faceted unit box in `[-0.5, +0.5]^3` for
/// high-density 100k+ rod GPU compute fabrics (keeping 60 fps instanced throughput).
#[must_use]
pub fn build_simple_box() -> MeshData {
    let h = 0.5_f32;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-h, h, -h], [-h, -h, -h], [-h, -h, h], [-h, h, h]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[h, h, -h], [-h, h, -h], [-h, h, h], [h, h, h]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
        ),
        (
            [0.0, 0.0, -1.0],
            [[-h, h, -h], [h, h, -h], [h, -h, -h], [-h, -h, -h]],
        ),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, quad) in faces {
        let base = vertices.len() as u16;
        for pos in quad {
            vertices.push(MeshVertex { pos, normal: n });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData { vertices, indices }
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

/// Helper: pushes one outward-facing triangle with consistent CCW winding along `desired_n`.
fn push_oriented_tri(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u16>,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    desired_n: Vec3,
) {
    let raw_n = (b - a).cross(c - a);
    let (v1, v2, geom_n) = if raw_n.dot(desired_n) >= 0.0 {
        (b, c, raw_n)
    } else {
        (c, b, -raw_n)
    };
    let n = geom_n
        .try_normalize()
        .or_else(|| desired_n.try_normalize())
        .unwrap_or(Vec3::Y);
    let base = vertices.len() as u16;
    for p in [a, v1, v2] {
        vertices.push(MeshVertex {
            pos: p.to_array(),
            normal: n.to_array(),
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

/// Helper: pushes an outward-facing faceted quad split into two triangles.
fn push_oriented_quad(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u16>,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    desired_n: Vec3,
) {
    push_oriented_tri(vertices, indices, a, b, c, desired_n);
    push_oriented_tri(vertices, indices, a, c, d, desired_n);
}

/// Builds a beveled unit cylinder aligned along the Y axis (`radius = 0.5` in XZ,
/// `y in [-0.5, +0.5]`) for horizontal camshaft axles, hubs, bearing collars, and eccentric
/// phase cam lobes.
#[must_use]
pub fn build_cylinder_y(sides: usize) -> MeshData {
    let n = sides.clamp(8, 64);
    let r_out = 0.5_f32;
    let bevel = 0.06_f32;
    let r_cap = r_out - bevel;
    let y_out = 0.5_f32;
    let y_in = y_out - bevel;

    let mut vertices = Vec::with_capacity(n * 24);
    let mut indices = Vec::with_capacity(n * 24);

    let pos_c = Vec3::new(0.0, y_out, 0.0);
    let neg_c = Vec3::new(0.0, -y_out, 0.0);

    for i in 0..n {
        let a0 = (i as f32) * std::f32::consts::TAU / (n as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (n as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let mid_r = Vec3::new(c0 + c1, 0.0, s0 + s1).normalize_or_zero();

        let p_pos_in0 = Vec3::new(r_out * c0, y_in, r_out * s0);
        let p_pos_in1 = Vec3::new(r_out * c1, y_in, r_out * s1);
        let p_neg_in0 = Vec3::new(r_out * c0, -y_in, r_out * s0);
        let p_neg_in1 = Vec3::new(r_out * c1, -y_in, r_out * s1);

        let p_pos_cap0 = Vec3::new(r_cap * c0, y_out, r_cap * s0);
        let p_pos_cap1 = Vec3::new(r_cap * c1, y_out, r_cap * s1);
        let p_neg_cap0 = Vec3::new(r_cap * c0, -y_out, r_cap * s0);
        let p_neg_cap1 = Vec3::new(r_cap * c1, -y_out, r_cap * s1);

        // Outer cylindrical side wall
        push_oriented_quad(
            &mut vertices,
            &mut indices,
            p_neg_in0,
            p_neg_in1,
            p_pos_in1,
            p_pos_in0,
            mid_r,
        );
        // +Y end chamfer
        push_oriented_quad(
            &mut vertices,
            &mut indices,
            p_pos_in0,
            p_pos_in1,
            p_pos_cap1,
            p_pos_cap0,
            (mid_r + Vec3::Y).normalize_or_zero(),
        );
        // -Y end chamfer
        push_oriented_quad(
            &mut vertices,
            &mut indices,
            p_neg_cap0,
            p_neg_cap1,
            p_neg_in1,
            p_neg_in0,
            (mid_r + Vec3::NEG_Y).normalize_or_zero(),
        );
        // +Y and -Y flat end caps
        push_oriented_tri(
            &mut vertices,
            &mut indices,
            pos_c,
            p_pos_cap0,
            p_pos_cap1,
            Vec3::Y,
        );
        push_oriented_tri(
            &mut vertices,
            &mut indices,
            neg_c,
            p_neg_cap1,
            p_neg_cap0,
            Vec3::NEG_Y,
        );
    }

    MeshData { vertices, indices }
}

/// Builds a chamfered hollow annular flywheel rim aligned along the Y axis (`outer_radius = 0.5`,
/// `inner_radius = 0.5 * inner_ratio.clamp(0.30, 0.90)`, `y in [-0.5, +0.5]`).
///
/// Uses an 8-facet beveled cross-section revolved around Y so outer rim chamfers, inner bore
/// edges, and front/back faces catch sharp CAD specular highlights while remaining visually
/// hollow between radial spokes.
#[must_use]
pub fn build_flywheel_rim_y(sides: usize, inner_ratio: f32) -> MeshData {
    let n = sides.clamp(12, 64);
    let r_out = 0.5_f32;
    let r_in = 0.5_f32 * inner_ratio.clamp(0.30, 0.90);
    let bevel = ((r_out - r_in) * 0.18).min(0.045);
    let r_out_b = r_out - bevel;
    let r_in_b = r_in + bevel;
    let y_out = 0.5_f32;
    let y_in = y_out - bevel;

    // Closed 8-vertex chamfered rectangular profile in (r, y) ordered CCW so `(dy, -dr)`
    // always points outward from the solid metal ring.
    let profile: [(f32, f32); 8] = [
        (r_out, -y_in),
        (r_out, y_in),
        (r_out_b, y_out),
        (r_in_b, y_out),
        (r_in, y_in),
        (r_in, -y_in),
        (r_in_b, -y_out),
        (r_out_b, -y_out),
    ];

    let mut vertices = Vec::with_capacity(n * 48);
    let mut indices = Vec::with_capacity(n * 48);

    for i in 0..n {
        let a0 = (i as f32) * std::f32::consts::TAU / (n as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (n as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let mid_r = Vec3::new(c0 + c1, 0.0, s0 + s1).normalize_or_zero();

        for seg in 0..profile.len() {
            let (r0, y0) = profile[seg];
            let (r1, y1) = profile[(seg + 1) % profile.len()];
            let dr = r1 - r0;
            let dy = y1 - y0;
            let desired_n = Vec3::new(mid_r.x * dy, -dr, mid_r.z * dy).normalize_or_zero();

            let p00 = Vec3::new(r0 * c0, y0, r0 * s0);
            let p01 = Vec3::new(r0 * c1, y0, r0 * s1);
            let p11 = Vec3::new(r1 * c1, y1, r1 * s1);
            let p10 = Vec3::new(r1 * c0, y1, r1 * s0);

            push_oriented_quad(&mut vertices, &mut indices, p00, p01, p11, p10, desired_n);
        }
    }

    MeshData { vertices, indices }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_mesh(name: &str, mesh: &MeshData) {
        assert!(
            !mesh.vertices.is_empty(),
            "{name}: vertices must be non-empty"
        );
        assert!(
            !mesh.indices.is_empty(),
            "{name}: indices must be non-empty"
        );
        assert_eq!(
            mesh.indices.len() % 3,
            0,
            "{name}: index count must be divisible by 3"
        );
        for (vi, v) in mesh.vertices.iter().enumerate() {
            let p = Vec3::from_array(v.pos);
            let n = Vec3::from_array(v.normal);
            assert!(p.is_finite(), "{name}: non-finite vertex pos at {vi}");
            assert!(n.is_finite(), "{name}: non-finite vertex normal at {vi}");
            assert!(
                (n.length() - 1.0).abs() < 1.0e-3,
                "{name}: non-unit normal at {vi}: len={}",
                n.length()
            );
            assert!(
                p.x.abs() <= 0.5001 && p.y.abs() <= 0.5001 && p.z.abs() <= 0.5001,
                "{name}: vertex {vi} outside [-0.5, 0.5]^3: {p:?}"
            );
        }
        for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let i0 = usize::from(tri[0]);
            let i1 = usize::from(tri[1]);
            let i2 = usize::from(tri[2]);
            assert!(
                i0 < mesh.vertices.len() && i1 < mesh.vertices.len() && i2 < mesh.vertices.len(),
                "{name}: triangle {ti} has out-of-bounds index"
            );
            let a = Vec3::from_array(mesh.vertices[i0].pos);
            let b = Vec3::from_array(mesh.vertices[i1].pos);
            let c = Vec3::from_array(mesh.vertices[i2].pos);
            let cross = (b - a).cross(c - a);
            assert!(cross.length() > 1.0e-7, "{name}: degenerate triangle {ti}");
            let n_v = Vec3::from_array(mesh.vertices[i0].normal);
            assert!(
                cross.dot(n_v) > 0.0,
                "{name}: triangle {ti} winding disagrees with outward normal"
            );
        }
    }

    #[test]
    fn procedural_cad_meshes_have_valid_triangles_and_unit_outward_normals() {
        assert_valid_mesh("chamfered_box", &build_chamfered_box(0.08));
        assert_valid_mesh("octahedron", &build_octahedron());
        assert_valid_mesh("cylinder_z", &build_cylinder(18));
        assert_valid_mesh("cylinder_y", &build_cylinder_y(24));
        assert_valid_mesh("flywheel_rim_y", &build_flywheel_rim_y(36, 0.76));
    }

    #[test]
    fn flywheel_rim_mesh_is_genuinely_hollow_around_y_axis() {
        let inner_ratio = 0.76_f32;
        let rim = build_flywheel_rim_y(32, inner_ratio);
        let expected_min_r = 0.5 * inner_ratio - 1.0e-4;
        for (vi, v) in rim.vertices.iter().enumerate() {
            let r = v.pos[0].hypot(v.pos[2]);
            assert!(
                r >= expected_min_r,
                "rim vertex {vi} intrudes inside hollow bore: r={r:.4} < {expected_min_r:.4}"
            );
            assert!(
                r <= 0.5001,
                "rim vertex {vi} exceeds outer radius 0.5: r={r:.4}"
            );
        }
    }
}
