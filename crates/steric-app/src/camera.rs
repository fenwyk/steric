//! Orbit / pan / zoom CAD camera in reduced stroke-grid coordinates.

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use steric_sim::{Axis, CircuitSpec, MotionKind};

/// Named standard orthographic-style camera viewing angles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    /// Isometric 3/4 CAD angle.
    Iso,
    /// Top-down XY plan view (ideal for inspecting layout routing and MEMS masks).
    Top,
    /// Front XZ elevation view (ideal for inspecting 2-tier 3D mirror separation).
    Front,
    /// Side YZ elevation view (ideal for inspecting camshaft and flywheel alignment).
    Side,
}

impl CameraPreset {
    /// Short plain-language button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Iso => "Iso",
            Self::Top => "Top (XY)",
            Self::Front => "Front (XZ)",
            Self::Side => "Side (YZ)",
        }
    }
}

/// Serializable named camera bookmark stored inside `.steric` project bundles and live sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraBookmark {
    /// User-visible bookmark label.
    pub name: String,
    /// Look-at target in stroke-grid coordinates.
    pub target: [f32; 3],
    /// Horizontal azimuth angle (radians).
    pub yaw: f32,
    /// Elevation angle above XY plane (radians).
    pub pitch: f32,
    /// Orbit distance in stroke-grid units.
    pub distance: f32,
}

/// Named architectural subsystem bounding region inside a large circuit for 1-click navigation.
#[derive(Debug, Clone)]
pub struct CircuitBlockRegion {
    /// Short plain-language chip label (e.g. `"ROM Fetch"`, `"Datapath & ALU"`, `"SRAM"`).
    pub label: String,
    /// Descriptive tooltip shown on hover.
    pub tooltip: String,
    /// World-space bounding center of the subsystem.
    pub center: Vec3,
    /// World-space bounding diameter of the subsystem.
    pub span: f32,
    /// Suggested azimuth angle (radians).
    pub yaw: f32,
    /// Suggested elevation angle (radians).
    pub pitch: f32,
}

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
    /// Bounding radius of the loaded circuit (governs dynamic far plane & max zoom-out distance).
    pub scene_radius: f32,
    /// Circuit Z-extent `[min_z, max_z]` anchoring ground-plane pan and cursor zoom to the circuit slab.
    pub scene_z_bounds: [f32; 2],
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 0.25),
            yaw: -0.68,
            pitch: 0.72,
            distance: 18.0,
            fov_y: 40.0_f32.to_radians(),
            scene_radius: 40.0,
            scene_z_bounds: [-0.5, 2.5],
        }
    }
}

impl OrbitCamera {
    /// Closest allowed orbit distance in stroke-grid units (frames a single rod/knob up close).
    pub const MIN_DISTANCE: f32 = 0.45;

    /// Maximum allowed orbit distance scaled dynamically to the loaded circuit's bounding radius.
    #[must_use]
    pub fn max_distance(&self) -> f32 {
        (self.scene_radius * 4.5).max(3200.0)
    }

    /// Z-coordinate clamped to the loaded circuit slab so ground-plane pan and cursor zoom never
    /// drift into empty space above or below flat circuits.
    #[must_use]
    pub fn surface_z(&self) -> f32 {
        self.target
            .z
            .clamp(self.scene_z_bounds[0], self.scene_z_bounds[1])
    }

    /// Updates [`Self::scene_radius`] and [`Self::scene_z_bounds`] from a circuit's `(min, max)`
    /// bounds without moving the camera.
    pub fn set_scene_bounds(&mut self, min_b: Vec3, max_b: Vec3) {
        self.scene_radius = (0.5 * (max_b - min_b)).length().max(2.0);
        self.scene_z_bounds = [min_b.z, max_b.z.max(min_b.z + 0.5)];
    }

    /// Visible vertical span at `target` in stroke-grid units.
    #[must_use]
    pub fn visible_vertical_span(&self) -> f32 {
        2.0 * self.distance * (0.5 * self.fov_y).tan()
    }

    /// Frames a [`CircuitSpec`]'s bounding box cleanly with an isometric-like CAD angle.
    #[must_use]
    pub fn frame_circuit(spec: &CircuitSpec) -> Self {
        let (min_b, max_b) = circuit_bounds(spec);
        let center = 0.5 * (min_b + max_b);
        let radius = (0.5 * (max_b - min_b)).length().max(2.0);
        let fov_y = 40.0_f32.to_radians();
        let max_dist = (radius * 4.5).max(3200.0);
        let distance = (radius / (0.5 * fov_y).sin() * 0.88).clamp(3.2, max_dist);
        Self {
            target: center,
            yaw: -0.68,
            pitch: 0.72,
            distance,
            fov_y,
            scene_radius: radius,
            scene_z_bounds: [min_b.z, max_b.z.max(min_b.z + 0.5)],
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
        let far = (self.distance * 4.5 + self.scene_radius * 2.5).max(500.0);
        let near = (self.distance * 0.008).clamp(0.01, (far * 0.001).max(0.5));
        let proj = Mat4::perspective_rh(self.fov_y, aspect.max(0.05), near, far);
        proj * view
    }

    /// Orbits around `target` by screen pixel deltas.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0075;
        self.pitch = (self.pitch + dy * 0.0075).clamp(-1.48, 1.48);
    }

    /// Pans `target` in the camera's local right/up plane while keeping `target.z` bounded to the
    /// circuit's Z slab so vertical pans never fling the orbit pivot into empty space.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let world_per_px =
            2.0 * self.distance * (0.5 * self.fov_y).tan() / viewport_height.max(1.0);
        self.target += (-right * dx + up * dy) * world_per_px;
        let z_pad = 4.0;
        self.target.z = self.target.z.clamp(
            self.scene_z_bounds[0] - z_pad,
            self.scene_z_bounds[1] + z_pad,
        );
    }

    /// Direct 1:1 ground-plane grab pan: drags the horizontal circuit plane `z = surface_z()`
    /// directly under the pointer (`prev_hit -> cur_hit`) so `target.z` stays anchored to the
    /// circuit across tilted Iso/Top views.
    pub fn pan_on_plane(&mut self, prev_hit: Vec3, cur_hit: Vec3) -> bool {
        let delta = prev_hit - cur_hit;
        let max_step = self.distance.max(self.scene_radius) * 2.0;
        if !delta.is_finite() || delta.length_squared() > max_step * max_step {
            return false;
        }
        self.target.x += delta.x;
        self.target.y += delta.y;
        self.target.z = self.surface_z();
        true
    }

    /// Multiplicative zoom clamped to dynamic circuit-aware bounds. When already at
    /// [`Self::MIN_DISTANCE`] and still zooming in (`factor < 1.0`), smoothly dollies `target`
    /// forward along the view direction (keeping `target.z` inside the circuit slab) so low-angle
    /// elevation views never feel stuck against an invisible wall.
    pub fn zoom(&mut self, factor: f32) {
        let next = self.distance * factor;
        if factor < 1.0 && self.distance <= Self::MIN_DISTANCE * 1.05 {
            let forward = (self.target - self.eye()).normalize_or_zero();
            let step = (1.0 - factor).clamp(0.01, 0.3) * 6.0;
            self.target += forward * step;
            self.target.z = self.surface_z();
            self.distance = Self::MIN_DISTANCE;
        } else {
            self.distance = next.clamp(Self::MIN_DISTANCE, self.max_distance());
        }
    }

    /// Cursor-anchored multiplicative zoom: keeps `world_anchor` (on the circuit surface plane)
    /// visually stationary under the pointer while zooming all the way down to individual rods.
    pub fn zoom_toward(&mut self, world_anchor: Vec3, factor: f32) {
        let old_d = self.distance.max(1.0e-3);
        let max_d = self.max_distance();
        let new_d = (old_d * factor).clamp(Self::MIN_DISTANCE, max_d);
        let ratio = new_d / old_d;
        let offset = world_anchor - self.target;
        let max_anchor_dist = self.scene_radius.max(old_d) * 3.0;
        if offset.length_squared() <= max_anchor_dist * max_anchor_dist {
            self.target = world_anchor + (self.target - world_anchor) * ratio;
        }
        self.target.z = self.surface_z();
        self.distance = new_d;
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

    /// Repositions the camera to frame any coupled mechanism or region at a clean 3/4 CAD angle.
    pub fn frame_point(&mut self, center: Vec3, span: f32) {
        self.target = center;
        self.yaw = -0.72;
        self.pitch = 0.46;
        let r = span.max(4.0);
        self.distance = (r / (0.5 * self.fov_y).sin() * 0.82).clamp(6.0, self.max_distance());
    }

    /// Frames a named architectural subsystem [`CircuitBlockRegion`].
    pub fn frame_region(&mut self, region: &CircuitBlockRegion) {
        self.target = region.center;
        self.yaw = region.yaw;
        self.pitch = region.pitch.clamp(-1.48, 1.48);
        let radius = (0.5 * region.span).max(4.0);
        self.distance = (radius / (0.5 * self.fov_y).sin() * 0.92).clamp(8.0, self.max_distance());
    }

    /// Applies one of the 4 standard CAD viewpoints while framing `spec` cleanly.
    pub fn apply_preset(&mut self, preset: CameraPreset, spec: &CircuitSpec) {
        let framed = Self::frame_circuit(spec);
        self.target = framed.target;
        self.distance = framed.distance;
        self.scene_radius = framed.scene_radius;
        self.scene_z_bounds = framed.scene_z_bounds;
        match preset {
            CameraPreset::Iso => {
                self.yaw = -0.68;
                self.pitch = 0.72;
            }
            CameraPreset::Top => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 1.46;
            }
            CameraPreset::Front => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.08;
            }
            CameraPreset::Side => {
                self.yaw = 0.0;
                self.pitch = 0.08;
            }
        }
    }

    /// Frames a specific rod by index inside `spec`.
    pub fn frame_rod(&mut self, spec: &CircuitSpec, rod_idx: usize) -> bool {
        let Some((center, span)) = rod_world_center_and_span(spec, rod_idx) else {
            return false;
        };
        self.frame_point(center, span);
        true
    }

    /// Captures the current camera pose as a named [`CameraBookmark`].
    #[must_use]
    pub fn to_bookmark(self, name: impl Into<String>) -> CameraBookmark {
        CameraBookmark {
            name: name.into(),
            target: self.target.to_array(),
            yaw: self.yaw,
            pitch: self.pitch,
            distance: self.distance,
        }
    }

    /// Restores a previously saved [`CameraBookmark`].
    pub fn apply_bookmark(&mut self, bookmark: &CameraBookmark) {
        self.target = Vec3::from_array(bookmark.target);
        self.yaw = bookmark.yaw;
        self.pitch = bookmark.pitch.clamp(-1.48, 1.48);
        self.distance = bookmark
            .distance
            .clamp(Self::MIN_DISTANCE, self.max_distance());
    }
}

/// Returns the rest-pose world-space center and bounding span for a single rod.
#[must_use]
pub fn rod_world_center_and_span(spec: &CircuitSpec, rod_idx: usize) -> Option<(Vec3, f32)> {
    let rod = spec.rods.get(rod_idx)?;
    match rod.motion {
        MotionKind::Rotary { pivot, .. } => {
            let p = Vec3::from_array(pivot);
            Some((p, (rod.length * 1.4).max(3.5)))
        }
        MotionKind::Linear(_) | MotionKind::ParallelCrank { .. } => {
            let center = match rod.axis {
                Axis::X => Vec3::new(
                    rod.origin[0] + 0.5 * rod.length,
                    rod.origin[1],
                    rod.origin[2],
                ),
                Axis::Y => Vec3::new(
                    rod.origin[0],
                    rod.origin[1] + 0.5 * rod.length,
                    rod.origin[2],
                ),
                Axis::Z => Vec3::new(
                    rod.origin[0],
                    rod.origin[1],
                    rod.origin[2] + 0.5 * rod.length,
                ),
            };
            Some((center, (rod.length * 1.35).max(3.5)))
        }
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

/// Computes architectural subsystem jump regions for large circuits (`>= 1,000` rods) so users can
/// navigate directly to functional blocks (e.g., Reverse PC, ROM Fetch, Datapath, SRAM, Mirror ROM,
/// Forward PC on the Autonomous Janus CPU) in one click.
#[must_use]
pub fn compute_circuit_blocks(spec: &CircuitSpec) -> Vec<CircuitBlockRegion> {
    if spec.rods.len() < 1_000 {
        return Vec::new();
    }

    type BlockRule = (&'static str, &'static str, fn(&steric_sim::RodSpec) -> bool);

    let collect_region = |label: &str,
                          tooltip: &str,
                          yaw: f32,
                          pitch: f32,
                          pred: fn(&steric_sim::RodSpec) -> bool|
     -> Option<CircuitBlockRegion> {
        let mut min_b = Vec3::splat(f32::INFINITY);
        let mut max_b = Vec3::splat(f32::NEG_INFINITY);
        let mut count = 0usize;
        for rod in &spec.rods {
            if !pred(rod) {
                continue;
            }
            count += 1;
            let o = Vec3::from_array(rod.origin);
            let dir = Vec3::from_array(rod.axis.unit_vec());
            let p0 = o - Vec3::splat(0.4);
            let p1 = o + dir * (rod.length + 1.0) + Vec3::splat(0.4);
            min_b = min_b.min(p0).min(p1);
            max_b = max_b.max(p0).max(p1);
        }
        if count < 4 || !min_b.x.is_finite() {
            return None;
        }
        let center = 0.5 * (min_b + max_b);
        let span = (max_b - min_b).length().max(12.0);
        Some(CircuitBlockRegion {
            label: label.to_owned(),
            tooltip: tooltip.to_owned(),
            center,
            span,
            yaw,
            pitch,
        })
    };

    let has_janus = spec.rods.iter().any(|r| r.name.contains("revpc"))
        && spec.rods.iter().any(|r| r.name.contains("fwdpc"));
    if has_janus {
        let specs: [BlockRule; 6] = [
            (
                "Rev PC",
                "Block 1 (Tier 0): Conditional reverse program counter pre-step",
                |r| r.name.contains("revpc"),
            ),
            (
                "ROM",
                "Block 2 (Tier 0): Mask-programmed steric instruction ROM fetch",
                |r| r.name.contains("rom_") && !r.name.contains("urom"),
            ),
            (
                "ALU",
                "Block 3 (Tier 0 → Tier 1): 4-bit bijective datapath, Cuccaro ALU, and branch unit",
                |r| {
                    r.name.contains("cuc_")
                        || r.name.contains("abr")
                        || r.name.contains("br_nz")
                        || r.name.contains("xor_b")
                        || r.name.contains("swp_b")
                        || r.name.contains("rotl_")
                        || r.name.contains("rotr_")
                },
            ),
            (
                "SRAM",
                "Block 3: 4×4 bijective mechanical SRAM bank (Fredkin EXCH / Toffoli XORL)",
                |r| {
                    r.name.contains("sram_") || r.name.contains("exc_b") || r.name.contains("xrl_b")
                },
            ),
            (
                "Mirror",
                "Block 4 (Tier 1): Exact mirror ROM uncompute returning ancillas to zero",
                |r| r.name.contains("urom"),
            ),
            (
                "Fwd PC",
                "Block 5 (Tier 1): Conditional forward program counter post-step and wrap",
                |r| r.name.contains("fwdpc") || r.name.contains("_wrap"),
            ),
        ];
        return specs
            .into_iter()
            .filter_map(|(lbl, tip, pred)| collect_region(lbl, tip, -0.68, 0.78, pred))
            .collect();
    }

    let has_sram_port = spec.rods.iter().any(|r| r.name.contains("psram_"));
    if has_sram_port {
        let specs: [BlockRule; 3] = [
            (
                "Tier 0 Ring",
                "Lower forward shift-loop stages on Tier 0",
                |r| r.name.contains("psram_") && r.origin[2] < 1.0,
            ),
            (
                "Tier 1 Mirror",
                "Upper folded return shift-loop stages on Tier 1",
                |r| r.name.contains("psram_") && r.origin[2] >= 1.0,
            ),
            (
                "Port",
                "Addressed Fredkin exchange and Toffoli XOR-load access port",
                |r| r.name.contains("port_"),
            ),
        ];
        return specs
            .into_iter()
            .filter_map(|(lbl, tip, pred)| collect_region(lbl, tip, -0.68, 0.78, pred))
            .collect();
    }

    let has_streaming_sram = spec.rods.iter().any(|r| r.name.contains("sram"))
        && spec.rods.iter().any(|r| r.name.starts_with("r0_"));
    if has_streaming_sram {
        let specs: [BlockRule; 2] = [
            (
                "CPU Pipeline",
                "Streaming 8-phase reversible register datapath",
                |r| r.name.starts_with("r0_") && !r.name.contains("sram"),
            ),
            (
                "SRAM Bank",
                "Coupled circulating mechanical SRAM loops",
                |r| r.name.contains("sram"),
            ),
        ];
        return specs
            .into_iter()
            .filter_map(|(lbl, tip, pred)| collect_region(lbl, tip, -0.68, 0.78, pred))
            .collect();
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_eda::{
        AutonomousComputerOptions, JANUS_TEMPLATES, compile_janus, synthesize_autonomous_computer,
    };

    #[test]
    fn zoom_toward_keeps_anchor_proportional_and_respects_dynamic_bounds() {
        let mut cam = OrbitCamera {
            target: Vec3::new(100.0, 50.0, 0.5),
            distance: 500.0,
            scene_radius: 2000.0,
            ..OrbitCamera::default()
        };
        assert!(cam.max_distance() >= 9000.0);
        let anchor = Vec3::new(300.0, 150.0, 0.5);
        cam.zoom_toward(anchor, 0.5);
        assert!((cam.distance - 250.0).abs() < 1e-3);
        assert!((cam.target - Vec3::new(200.0, 100.0, 0.5)).length() < 1e-3);

        // Zooming out scales dynamically past legacy 3200.0 cap for large fabrics.
        cam.zoom(20.0);
        assert!(cam.distance > 3200.0);
        assert!(cam.distance <= cam.max_distance());

        // Zooming in reaches individual-rod close-up (`MIN_DISTANCE = 0.45`) and keeps target Z
        // anchored inside the circuit slab even after steep tilted pans.
        cam.target.z = 350.0;
        cam.zoom_toward(Vec3::new(100.0, 50.0, 1.0), 0.00001);
        assert!((cam.distance - OrbitCamera::MIN_DISTANCE).abs() < 1e-4);
        assert!(
            cam.target.z >= cam.scene_z_bounds[0] && cam.target.z <= cam.scene_z_bounds[1],
            "target.z drifted outside circuit slab: {}",
            cam.target.z
        );
    }

    #[test]
    fn autonomous_janus_cpu_detects_all_architectural_jump_blocks() {
        let compiled = compile_janus(JANUS_TEMPLATES[0].source).expect("compile janus");
        let layout = synthesize_autonomous_computer(
            &compiled.program,
            AutonomousComputerOptions::diamond_default(240.0),
        )
        .expect("synthesize autonomous janus");
        let blocks = compute_circuit_blocks(&layout.spec);
        let labels: Vec<&str> = blocks.iter().map(|b| b.label.as_str()).collect();
        assert!(labels.contains(&"Rev PC"), "missing Rev PC: {labels:?}");
        assert!(labels.contains(&"ROM"), "missing ROM: {labels:?}");
        assert!(labels.contains(&"ALU"), "missing ALU: {labels:?}");
        assert!(labels.contains(&"Mirror"), "missing Mirror: {labels:?}");
        assert!(labels.contains(&"Fwd PC"), "missing Fwd PC: {labels:?}");

        // Template 1 (`SRAM Array Loop Accumulator`) exercises SRAM ops and exposes the SRAM block.
        let sram_prog = compile_janus(JANUS_TEMPLATES[1].source).expect("compile sram janus");
        let sram_layout = synthesize_autonomous_computer(
            &sram_prog.program,
            AutonomousComputerOptions::diamond_default(240.0),
        )
        .expect("synthesize sram janus");
        let sram_blocks = compute_circuit_blocks(&sram_layout.spec);
        let sram_labels: Vec<&str> = sram_blocks.iter().map(|b| b.label.as_str()).collect();
        assert!(
            sram_labels.contains(&"SRAM"),
            "missing SRAM: {sram_labels:?}"
        );
    }
}
