//! Orbit / pan / zoom CAD camera in reduced stroke-grid coordinates.

use glam::{Mat4, Vec3};
use steric_sim::CircuitSpec;

/// Turntable-style engineering CAD camera.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    /// Look-at target in stroke-grid units.
    pub target: Vec3,
    /// Horizontal azimuth angle around world Z (radians).
    pub yaw: f32,
    /// Elevation angle above the XY plane (radians, clamped to avoid gimbal flip).
    pub pitch: f32,
    /// Distance from `target` in stroke-grid units.
    pub distance: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 0.25),
            yaw: -0.68,
            pitch: 0.72,
            distance: 18.0,
            fov_y: 40.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    /// Frames a [`CircuitSpec`]'s bounding box cleanly with an isometric-like CAD angle.
    #[must_use]
    pub fn frame_circuit(spec: &CircuitSpec) -> Self {
        let (min_b, max_b) = circuit_bounds(spec);
        let center = 0.5 * (min_b + max_b);
        let radius = (0.5 * (max_b - min_b)).length().max(2.0);
        let fov_y = 40.0_f32.to_radians();
        let distance = (radius / (0.5 * fov_y).sin() * 0.88).clamp(3.2, 2400.0);
        Self {
            target: center,
            yaw: -0.68,
            pitch: 0.72,
            distance,
            fov_y,
        }
    }

    /// World-space eye position (Z-up engineering convention).
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        self.target + Vec3::new(cp * cy, cp * sy, sp) * self.distance
    }

    /// Combined view-projection matrix (right-handed, Z-up, wgpu `[0, 1]` depth range).
    #[must_use]
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye();
        let view = Mat4::look_at_rh(eye, self.target, Vec3::Z);
        let far = (self.distance * 4.5).max(500.0);
        let near = (self.distance * 0.002).clamp(0.05, 2.0);
        let proj = Mat4::perspective_rh(self.fov_y, aspect.max(0.05), near, far);
        proj * view
    }

    /// Orbits around `target` by screen pixel deltas.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0075;
        self.pitch = (self.pitch + dy * 0.0075).clamp(-1.48, 1.48);
    }

    /// Pans `target` in the camera's local right/up plane.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let world_per_px =
            2.0 * self.distance * (0.5 * self.fov_y).tan() / viewport_height.max(1.0);
        self.target += (-right * dx + up * dy) * world_per_px;
    }

    /// Multiplicative zoom clamped to comfortable bounds.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(1.8, 3200.0);
    }

    /// Smoothly repositions the camera to inspect the overhead Stewart Platform hexapod and the
    /// input rod lugs beneath its diamondoid pusher stylus at an elevated 3/4 CAD angle.
    pub fn frame_hexapod(&mut self, tip_pos: Vec3, base_z: f32, base_radius: f32) {
        let mid_z = 0.40 * (tip_pos.z + base_z);
        self.target = Vec3::new(tip_pos.x, tip_pos.y, mid_z);
        self.yaw = -0.78;
        self.pitch = 0.28;
        let span = base_radius.max(3.0) * 2.6;
        self.distance = (span / (0.5 * self.fov_y).sin() * 0.85).clamp(7.0, 380.0);
    }

    /// Repositions the camera to frame any coupled external mechanism at a clean 3/4 CAD angle.
    pub fn frame_point(&mut self, center: Vec3, span: f32) {
        self.target = center;
        self.yaw = -0.72;
        self.pitch = 0.46;
        let r = span.max(4.0);
        self.distance = (r / (0.5 * self.fov_y).sin() * 0.82).clamp(6.0, 480.0);
    }
}

/// Computes the world-space `(min, max)` bounding box of a [`CircuitSpec`].
#[must_use]
pub fn circuit_bounds(spec: &CircuitSpec) -> (Vec3, Vec3) {
    let mut min_b = Vec3::splat(f32::INFINITY);
    let mut max_b = Vec3::splat(f32::NEG_INFINITY);

    for rod in &spec.rods {
        match rod.motion {
            steric_sim::MotionKind::Linear(_) => {
                let o = Vec3::from_array(rod.origin);
                let dir = Vec3::from_array(rod.axis.unit_vec());
                let p0 = o - Vec3::splat(0.4);
                let p1 = o + dir * (rod.length + 1.0) + Vec3::splat(0.4);
                min_b = min_b.min(p0).min(p1);
                max_b = max_b.max(p0).max(p1);
            }
            steric_sim::MotionKind::Rotary { pivot, .. } => {
                let p = Vec3::from_array(pivot);
                let r = 0.55 * rod.length + 0.5;
                min_b = min_b.min(p - Vec3::new(r, r, 0.6));
                max_b = max_b.max(p + Vec3::new(r, r, 0.6));
            }
            steric_sim::MotionKind::ParallelCrank {
                pivots,
                crank_radius,
                ..
            } => {
                let o = Vec3::from_array(rod.origin);
                let dir = Vec3::from_array(rod.axis.unit_vec());
                let p0 = o - Vec3::splat(0.6);
                let p1 = o + dir * (rod.length + 1.0) + Vec3::splat(0.6);
                min_b = min_b.min(p0).min(p1);
                max_b = max_b.max(p0).max(p1);
                for pv in pivots {
                    let v = Vec3::from_array(pv);
                    let pad = Vec3::new(crank_radius + 0.3, crank_radius + 0.3, 0.5);
                    min_b = min_b.min(v - pad);
                    max_b = max_b.max(v + pad);
                }
            }
        }
    }
    for guide in &spec.guides {
        let c = Vec3::from_array(guide.center);
        let h = 0.5 * Vec3::from_array(guide.size);
        min_b = min_b.min(c - h);
        max_b = max_b.max(c + h);
    }

    if !min_b.x.is_finite() {
        return (Vec3::splat(-3.0), Vec3::splat(3.0));
    }
    (min_b, max_b)
}
