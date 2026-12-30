//! WGSL GPU compute physics backend (`100k-1M+` rods) with coupled `ResonantFlywheel` dynamics
//! and deterministic parallel workgroup tree reductions for `steric-sim` (Phase 2 P4 + Phase 3 P3-A).
//!
//! Uploads static CSR interlock adjacency, per-segment drive lists, and rod parameters once per
//! circuit load, then runs autonomous B-A1-O-A2-B Langevin + zero-scatter CSR steric SDF +
//! coupled flywheel integration entirely on GPU (`@workgroup_size(256)` with 2D dispatch). A final
//! render-state pass writes directly into the shared [`GpuRodRenderState`] storage buffer consumed
//! by `steric-app`'s CAD vertex shader, while an optional double-buffered non-blocking async
//! telemetry channel streams the 96-byte [`GpuWorldState`] + selected rod state back to UI widgets
//! at 60 fps with zero stalls.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::clock::{
    CamFollowerSpec, CamWedgeDiagnostic, ClockChannel, ClockDriveMode, ClockSchedule,
    ClockTopology, ClockTrainDiagnostics, ClockTrainPhysicsMode,
};
use crate::model::{CircuitSpec, DriveKind, MotionKind, Regime};
use crate::solver::{EnergyTelemetry, SimError, SimWorld};

/// WGSL compute shader source (`physics.wgsl`).
pub const PHYSICS_WGSL: &str = include_str!("physics.wgsl");

/// Maximum workgroups per X dimension in WebGPU (`65535 * 256 = 16,776,960` threads per row).
const MAX_WORKGROUPS_X: u32 = 65_535;
/// Compute workgroup size matching `@workgroup_size(256, 1, 1)` in `physics.wgsl`.
const WORKGROUP_SIZE: u32 = 256;

/// Async staging slot states for lock-free non-blocking GPU telemetry readback.
const SLOT_IDLE: u8 = 0;
const SLOT_PENDING: u8 = 1;
const SLOT_READY: u8 = 2;
const SLOT_ERROR: u8 = 3;

/// Errors returned by [`GpuSimWorld`].
#[derive(Debug, Error)]
pub enum GpuSimError {
    /// Underlying circuit validation failed.
    #[error("circuit validation failed: {0}")]
    Sim(#[from] SimError),
    /// No compatible GPU adapter was available on this host.
    #[error("no compatible WebGPU/Metal/Vulkan adapter available")]
    NoAdapter,
    /// GPU device creation failed.
    #[error("GPU device request failed: {0}")]
    RequestDevice(String),
    /// GPU buffer mapping / readback failed.
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// Shared 32-byte per-rod GPU render state (`@binding(1)` in `steric-app/src/shaders.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRodRenderState {
    /// Mean rod displacement `q` in stroke units.
    pub q: f32,
    /// Peak steric contact force magnitude in reduced units.
    pub steric_force: f32,
    /// Instantaneous dissipation rate in reduced `E0 / T0`.
    pub diss_rate: f32,
    /// Rotary/parallel-crank start angle (radians).
    pub angle_start: f32,
    /// Rotary pivot X (or `crank_radius` for parallel-crank rods).
    pub pivot_x: f32,
    /// Rotary pivot Y.
    pub pivot_y: f32,
    /// Rotary pivot Z.
    pub pivot_z: f32,
    /// Rotary angle sweep (radians; `0.0` for linear rods).
    pub angle_sweep: f32,
}

/// GPU-resident dynamic world, coupled flywheel, Level-2 clock-train diagnostics, and First-Law
/// energy telemetry (208 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuWorldState {
    /// Reduced simulation time `t`.
    pub time_red: f32,
    /// Normalized clock cycle fraction `u in [0, 1)`.
    pub cycle_u: f32,
    /// Flywheel / camshaft angle `theta` in `[0, 2*pi)` radians.
    pub fw_theta: f32,
    /// Instantaneous flywheel angular velocity `omega` in reduced `rad / T0`.
    pub fw_omega: f32,
    /// Instantaneous conservative reaction torque `tau_load` in reduced `E0 / rad`.
    pub fw_tau_cons: f32,
    /// Minimum observed flywheel angular velocity since start.
    pub fw_omega_min: f32,
    /// Maximum observed flywheel angular velocity since start.
    pub fw_omega_max: f32,
    /// Flywheel rotational kinetic energy `0.5 * I * omega^2`.
    pub fw_kinetic: f32,
    /// Total rod kinetic energy `K`.
    pub kinetic: f32,
    /// Axial elastic potential energy.
    pub u_axial: f32,
    /// Bistable/modulated detent potential energy.
    pub u_detent: f32,
    /// Travel hard-stop potential energy.
    pub u_stop: f32,
    /// Compliant clock/input spring potential energy.
    pub u_clock: f32,
    /// 2-body steric repulsion potential energy.
    pub u_steric: f32,
    /// Cumulative kinematic clock work injected since `t = 0`.
    pub cum_clock_work: f32,
    /// Cumulative rod heat dissipated to the bath since `t = 0`.
    pub cum_dissipation: f32,
    /// Cumulative flywheel bearing $Q$-factor heat loss since `t = 0`.
    pub fw_bearing_loss: f32,
    /// Cumulative external flywheel replenishment drive work since `t = 0`.
    pub ext_drive_work: f32,
    /// Cumulative elastic/kinetic energy delivered from the flywheel into clock springs.
    pub fw_energy_injected: f32,
    /// Cumulative elastic/kinetic energy recycled back into the flywheel.
    pub fw_energy_returned: f32,
    /// Initial mechanical energy at `t = 0` for First-Law residual checks.
    pub initial_mechanical: f32,
    /// Exact count of currently active steric contacts (`penetration > 0`).
    pub active_contacts: u32,
    /// Total GPU BAOAB integration steps executed.
    pub step_count: u32,
    /// Exact 32-bit fixed-point phase in `[0, 1)` (`2^32` ticks = 1 cycle).
    pub phase_u32: u32,
    /// Sub-tick fractional phase residual for 56-bit fast-math-proof accumulation.
    pub sub_tick_err: f32,
    /// Kinetic energy of physical Level-2 lumped clock bars (`0.0` in `IdealSpring` mode).
    pub clock_bar_kinetic: f32,
    /// Cam-to-follower contact & return-spring potential energy (`0.0` in `IdealSpring` mode).
    pub u_cam: f32,
    /// Cumulative cam-follower & guideway friction dissipation (`0.0` in `IdealSpring` mode).
    pub clock_train_dissipation: f32,
    /// Instantaneous maximum clock bar lag `max_b |b - s(theta)|` in stroke units.
    pub max_clock_skew_strokes: f32,
    /// Peak observed clock bar lag across the run in stroke units.
    pub peak_clock_skew_strokes: f32,
    /// Peak cam pressure angle `alpha` observed in degrees.
    pub peak_pressure_angle_deg: f32,
    /// Peak dimensionless wedging ratio `mu_s * tan(alpha)` observed (`>= 1.0` self-locks).
    pub peak_mu_tan_alpha: f32,
    /// Peak normal cam-to-follower contact force observed in reduced units.
    pub peak_contact_force: f32,
    /// Count of substeps where at least one active cam follower wedged.
    pub wedge_steps: u32,
    /// Bitmask of clock phases that experienced wedging.
    pub wedged_phase_mask: u32,
    /// Packed `(phase | (channel << 16))` of worst wedge event, or `u32::MAX` if none.
    pub worst_wedge_phase_ch: u32,
    /// Camshaft angle (deg) of worst wedge event.
    pub worst_wedge_angle_deg: f32,
    /// Pressure angle (deg) of worst wedge event.
    pub worst_wedge_alpha_deg: f32,
    /// Dimensionless `mu_s * tan(alpha)` of worst wedge event.
    pub worst_wedge_mu_tan_a: f32,
    /// Peak normal contact force of worst wedge event.
    pub worst_wedge_force: f32,
    /// Peak reaction torque of worst wedge event.
    pub worst_wedge_torque: f32,
    /// Live physical clock-bus rail displacements for phases `0..8` (stroke units).
    pub phase_bar_q: [f32; 8],
    /// High-precision deviation `fw_omega - fw_target_omega` (avoids f32 ULP underflow on `I >= 1e6`).
    pub fw_omega_dev: f32,
    /// Padding to 16-byte alignment.
    pub _pad1: u32,
    /// Padding to 16-byte alignment.
    pub _pad2: u32,
}

impl GpuWorldState {
    /// Converts this GPU telemetry snapshot into a standard [`EnergyTelemetry`] struct.
    #[must_use]
    pub fn to_energy_telemetry(self) -> EnergyTelemetry {
        EnergyTelemetry {
            kinetic: f64::from(self.kinetic),
            u_axial: f64::from(self.u_axial),
            u_detent: f64::from(self.u_detent),
            u_stop: f64::from(self.u_stop),
            u_clock: f64::from(self.u_clock),
            u_steric: f64::from(self.u_steric),
            cumulative_clock_work: f64::from(self.cum_clock_work),
            cumulative_dissipation: f64::from(self.cum_dissipation),
            initial_mechanical: f64::from(self.initial_mechanical),
            flywheel_kinetic: f64::from(self.fw_kinetic),
            flywheel_bearing_loss: f64::from(self.fw_bearing_loss),
            external_drive_work: f64::from(self.ext_drive_work),
            flywheel_energy_injected: f64::from(self.fw_energy_injected),
            flywheel_energy_returned: f64::from(self.fw_energy_returned),
            entropy_scrub_dissipation: 0.0,
            actuator_kinetic: 0.0,
            u_actuator: 0.0,
            clock_bar_kinetic: f64::from(self.clock_bar_kinetic),
            u_cam: f64::from(self.u_cam),
            clock_train_dissipation: f64::from(self.clock_train_dissipation),
            max_clock_skew_strokes: f64::from(self.max_clock_skew_strokes),
        }
    }

    /// Converts the GPU clock-train counters into a standard [`ClockTrainDiagnostics`] struct.
    #[must_use]
    pub fn to_clock_train_diagnostics(self, active: bool) -> ClockTrainDiagnostics {
        if !active {
            return ClockTrainDiagnostics::default();
        }
        let worst_wedge = if self.worst_wedge_phase_ch != u32::MAX {
            let phase = (self.worst_wedge_phase_ch & 0xffff) as usize;
            let channel = match (self.worst_wedge_phase_ch >> 16) & 0xffff {
                1 => ClockChannel::Push,
                2 => ClockChannel::Reset,
                3 => ClockChannel::DetentGate,
                _ => ClockChannel::Main,
            };
            Some(CamWedgeDiagnostic {
                phase,
                channel,
                angle_deg: f64::from(self.worst_wedge_angle_deg),
                pressure_angle_deg: f64::from(self.worst_wedge_alpha_deg),
                mu_tan_alpha: f64::from(self.worst_wedge_mu_tan_a),
                peak_contact_force: f64::from(self.worst_wedge_force),
                peak_torque: f64::from(self.worst_wedge_torque),
            })
        } else {
            None
        };
        ClockTrainDiagnostics {
            active: true,
            max_skew_strokes: f64::from(self.max_clock_skew_strokes),
            peak_skew_strokes: f64::from(self.peak_clock_skew_strokes),
            peak_pressure_angle_deg: f64::from(self.peak_pressure_angle_deg),
            peak_mu_tan_alpha: f64::from(self.peak_mu_tan_alpha),
            peak_contact_force: f64::from(self.peak_contact_force),
            wedge_steps: u64::from(self.wedge_steps),
            wedged_phase_mask: self.wedged_phase_mask,
            worst_wedge,
            axial_skew_strokes: 0.0,
            peak_axial_skew_strokes: 0.0,
            bus_segments: 1,
            acoustic_transit_ratio: 0.0,
        }
    }

    /// Live physical clock-bus rail displacements for phases `0..8` (stroke units).
    #[must_use]
    pub const fn phase_bar_displacements(self) -> [f32; 8] {
        self.phase_bar_q
    }

    /// Current clock phase angle in degrees `[0, 360)`.
    #[must_use]
    pub fn phase_degrees(self) -> f64 {
        f64::from(self.cycle_u).rem_euclid(1.0) * 360.0
    }

    /// Returns `(theta, omega, omega_min, omega_max)` for resonant flywheel telemetry.
    #[must_use]
    pub fn flywheel_tuple(self) -> (f64, f64, f64, f64) {
        (
            f64::from(self.fw_theta),
            f64::from(self.fw_omega),
            f64::from(self.fw_omega_min),
            f64::from(self.fw_omega_max),
        )
    }

    /// Fractional angular-velocity ripple `(omega_max - omega_min) / |target_omega|`.
    #[must_use]
    pub fn flywheel_omega_ripple(self, target_omega: f64) -> f64 {
        let denom = target_omega.abs().max(1.0e-12);
        let span = (f64::from(self.fw_omega_max) - f64::from(self.fw_omega_min)).max(0.0);
        if span.is_finite() { span / denom } else { 0.0 }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct SimParams {
    seg_count: u32,
    rod_count: u32,
    num_workgroups: u32,
    clock_topology: u32,
    num_phases: u32,
    is_flywheel: u32,
    temp_enabled: u32,
    base_seed: u32,
    dt: f32,
    half_dt: f32,
    inv_period: f32,
    du_ticks: f32,
    fw_inertia_red: f32,
    fw_inv_inertia: f32,
    fw_c_damp: f32,
    fw_kp: f32,
    fw_target_omega: f32,
    fw_torque_limit: f32,
    flexure_k_red: f32,
    flexure_rest_q: f32,
    cam_enabled: u32,
    bar_count: u32,
    cam_desmodromic: u32,
    cam_is_conservative: u32,
    cam_base_radius: f32,
    cam_half_backlash: f32,
    cam_mu_static: f32,
    cam_mu_kinetic: f32,
    cam_visc_c: f32,
    fw_one_minus_c_damp: f32,
    _cam_pad1: u32,
    _cam_pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuSegParams {
    inv_mass: f32,
    mass: f32,
    ou_c: f32,
    ou_sigma: f32,
    detent_barrier: f32,
    travel_min: f32,
    travel_max: f32,
    stop_k: f32,
    axial_k_prev: f32,
    axial_k_next: f32,
    rod_idx: u32,
    detent_gate_phase: u32,
    drive_offset: u32,
    drive_count: u32,
    csr_offset: u32,
    csr_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuSegState {
    q: f32,
    v: f32,
    f_cons: f32,
    steric_force: f32,
    diss_step: f32,
    rng_state: u32,
    batch_diss: f32,
    batch_clk_work: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuCsrInterlock {
    /// Bits `0..31`: `other_seg` index; bit `31`: `is_rod_a` flag (`1 << 31`).
    other_seg_flag: u32,
    /// Dimensionless reduced cubic anharmonic wall stiffness `k3_red = k1_red * beta` (`0.0` = linear).
    cubic_stiffness: f32,
    bevel_radius: f32,
    stiffness: f32,
    a_lo: f32,
    a_hi: f32,
    b_lo: f32,
    b_hi: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuSegDrive {
    flags: u32,
    const_goal: f32,
    stiffness: f32,
    bar_idx: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuClockBar {
    phase: u32,
    channel: u32,
    stuck: u32,
    wedged: u32,
    q: f32,
    v: f32,
    f_cons: f32,
    mass: f32,
    inv_mass: f32,
    k_cam: f32,
    k_ret: f32,
    f_cam_normal: f32,
    tan_alpha: f32,
    cam_r_eff: f32,
    ds_dtheta: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuRodMeta {
    seg_start: u32,
    seg_count: u32,
    angle_start: f32,
    angle_sweep: f32,
    pivot_x: f32,
    pivot_y: f32,
    pivot_z: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct WorkgroupPartial {
    a: [f32; 4],
    b: [f32; 4],
    bar_f0: [f32; 4],
    bar_f1: [f32; 4],
    bar_f2: [f32; 4],
    bar_f3: [f32; 4],
}

/// Non-blocking double-buffered async telemetry + selected-rod readback slot.
///
/// Packs `GpuWorldState` (offset 0) and optional `GpuRodRenderState` (offset 128) into a single
/// 160-byte staging buffer so only one `map_async` / `unmap` is issued per frame (immune to
/// multi-buffer callback reordering on both Metal and WebGPU).
struct AsyncTelemetrySlot {
    staging: wgpu::Buffer,
    state: Arc<AtomicU8>,
    selected_rod: Option<usize>,
}

/// WGSL GPU compute simulator executing autonomous BAOAB + zero-scatter CSR steric physics +
/// coupled `ResonantFlywheel` dynamics + parallel energy reductions on `wgpu 31`.
pub struct GpuSimWorld {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    spec: CircuitSpec,
    clock: ClockSchedule,
    is_flywheel: bool,
    cam_enabled: bool,
    clock_train_substeps: u32,
    bar_defs: Vec<(usize, ClockChannel, f64)>,
    sim_params: SimParams,
    dt: f64,
    dt_eff: f64,
    time: f64,
    step_count: u64,
    seg_count: u32,
    rod_count: u32,
    csr_len: usize,

    part1_pipeline: wgpu::ComputePipeline,
    part1_fast_pipeline: wgpu::ComputePipeline,
    clock_fast_pipeline: wgpu::ComputePipeline,
    finalize1_pipeline: wgpu::ComputePipeline,
    part2_pipeline: wgpu::ComputePipeline,
    part2_fast_pipeline: wgpu::ComputePipeline,
    finalize2_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,

    #[cfg(not(target_arch = "wasm32"))]
    seg_state_buf: wgpu::Buffer,
    sim_params_buf: wgpu::Buffer,
    clock_bars_buf: wgpu::Buffer,
    drives_buf: wgpu::Buffer,
    rod_const_drive_indices: Vec<Vec<usize>>,
    world_state_buf: wgpu::Buffer,
    rod_render_buf: wgpu::Buffer,

    // Lock-free double-buffered async readback for live 60 fps UI telemetry (native + wasm32).
    async_slots: [AsyncTelemetrySlot; 2],
    next_slot: usize,
    latest_world_state: GpuWorldState,
    latest_selected_rod: Option<(usize, GpuRodRenderState)>,
}

impl GpuSimWorld {
    /// Creates a headless GPU compute world using the host's default WebGPU/Metal/Vulkan adapter.
    ///
    /// # Errors
    /// Returns [`GpuSimError::NoAdapter`] if no GPU adapter is available, or [`GpuSimError::Sim`]
    /// if the circuit specification fails validation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless(spec: CircuitSpec, seed: u64) -> Result<Self, GpuSimError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .map_err(|_| GpuSimError::NoAdapter)?;

        let required_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("steric_gpu_sim_device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|err| GpuSimError::RequestDevice(err.to_string()))?;

        Self::from_device(Arc::new(device), Arc::new(queue), spec, seed)
    }

    /// Creates a GPU compute world on an existing shared `wgpu::Device` & `wgpu::Queue`
    /// (zero-copy integration with `steric-app`'s `StericRenderer`).
    ///
    /// # Errors
    /// Returns [`GpuSimError::Sim`] if `spec` fails physical validation.
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        spec: CircuitSpec,
        seed: u64,
    ) -> Result<Self, GpuSimError> {
        // Validate & compile exact initial forces, energies, and flywheel reaction torque
        // via the f64 reference model so GPU step 0 starts bit-consistent with `SimWorld`.
        let mut cpu_init = SimWorld::new(spec.clone(), seed)?;
        cpu_init.set_trace_recording(0, 1);

        let scale = spec.scale;
        let dt = spec.dt_reduced;
        let clock_train_substeps = cpu_init.clock_train_substeps().max(1);
        let dt_eff = dt / f64::from(clock_train_substeps);
        let rod_count = spec.rods.len();

        let mut rod_meta_vec: Vec<GpuRodMeta> = Vec::with_capacity(rod_count);
        let mut seg_params_vec: Vec<GpuSegParams> = Vec::new();
        let mut seg_start_per_rod: Vec<usize> = Vec::with_capacity(rod_count);

        let (temp_enabled, drag_red, kt_red, flexure_k_red, flexure_rest_q, cam_is_conservative) =
            match spec.regime {
                Regime::Nanoscale { temp_k, drag_kgps } => (
                    temp_k > 0.0,
                    scale.damping_to_reduced(drag_kgps).max(0.0),
                    if temp_k > 0.0 {
                        scale.kt_reduced(temp_k)
                    } else {
                        0.0
                    },
                    0.0,
                    0.5,
                    drag_kgps <= 0.0 && temp_k <= 0.0,
                ),
                Regime::MemsFlexure {
                    temp_k,
                    squeeze_drag_kgps,
                    flexure_stiffness_npm,
                    flexure_rest_stroke,
                    ..
                } => (
                    temp_k > 0.0,
                    scale.damping_to_reduced(squeeze_drag_kgps).max(0.0),
                    if temp_k > 0.0 {
                        scale.kt_reduced(temp_k)
                    } else {
                        0.0
                    },
                    scale.stiffness_to_reduced(flexure_stiffness_npm).max(0.0),
                    flexure_rest_stroke,
                    squeeze_drag_kgps <= 0.0 && temp_k <= 0.0,
                ),
                Regime::Macro {
                    viscous_drag_kgps, ..
                } => (
                    false,
                    scale.damping_to_reduced(viscous_drag_kgps).max(0.0),
                    0.0,
                    0.0,
                    0.5,
                    false,
                ),
            };

        for (rod_idx, r) in spec.rods.iter().enumerate() {
            let seg_start = seg_params_vec.len();
            seg_start_per_rod.push(seg_start);
            let n_seg = r.segments.max(1);
            let m_seg = scale.mass_to_reduced(r.mass_kg) / (n_seg as f64);
            let inv_m_seg = 1.0 / m_seg;
            let axial_k_seg = if n_seg > 1 {
                scale.stiffness_to_reduced(r.axial_stiffness_npm) * ((n_seg - 1) as f64)
            } else {
                0.0
            };
            let detent_seg = scale.energy_to_reduced(r.detent_barrier_j) / (n_seg as f64);
            let stop_k = scale.stiffness_to_reduced(r.stop_stiffness_npm);
            let gate_phase = r.detent_gate_phase.map_or(u32::MAX, |p| p as u32);

            let gamma_seg = drag_red / (n_seg as f64);
            let ou_c = if drag_red > 0.0 {
                (-gamma_seg * dt_eff / m_seg).exp()
            } else {
                1.0
            };
            let ou_sigma = if drag_red > 0.0 && kt_red > 0.0 {
                ((1.0 - ou_c * ou_c).max(0.0) * kt_red / m_seg).sqrt()
            } else {
                0.0
            };

            let (angle_start, angle_sweep, pivot) = match r.motion {
                MotionKind::Linear(_) => (0.0_f32, 0.0_f32, [0.0_f32; 3]),
                MotionKind::Rotary {
                    pivot,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => (angle_start_rad, angle_sweep_rad, pivot),
                MotionKind::ParallelCrank {
                    crank_radius,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => (angle_start_rad, angle_sweep_rad, [crank_radius, 0.0, 0.0]),
            };

            rod_meta_vec.push(GpuRodMeta {
                seg_start: seg_start as u32,
                seg_count: n_seg as u32,
                angle_start,
                angle_sweep,
                pivot_x: pivot[0],
                pivot_y: pivot[1],
                pivot_z: pivot[2],
                _pad: 0.0,
            });

            for s in 0..n_seg {
                seg_params_vec.push(GpuSegParams {
                    inv_mass: inv_m_seg as f32,
                    mass: m_seg as f32,
                    ou_c: ou_c as f32,
                    ou_sigma: ou_sigma as f32,
                    detent_barrier: detent_seg as f32,
                    travel_min: r.travel_limits[0] as f32,
                    travel_max: r.travel_limits[1] as f32,
                    stop_k: stop_k as f32,
                    axial_k_prev: if s > 0 { axial_k_seg as f32 } else { 0.0 },
                    axial_k_next: if s + 1 < n_seg {
                        axial_k_seg as f32
                    } else {
                        0.0
                    },
                    rod_idx: rod_idx as u32,
                    detent_gate_phase: gate_phase,
                    drive_offset: 0,
                    drive_count: 0,
                    csr_offset: 0,
                    csr_count: 0,
                });
            }
        }

        let total_segs = seg_params_vec.len();

        // Build CSR-sorted per-segment clock drives.
        let mut drv_counts = vec![0usize; total_segs];
        for d in &spec.drives {
            let seg = seg_start_per_rod[d.rod] + d.segment;
            drv_counts[seg] += 1;
        }
        let mut drv_offsets = vec![0usize; total_segs + 1];
        for i in 0..total_segs {
            drv_offsets[i + 1] = drv_offsets[i] + drv_counts[i];
            seg_params_vec[i].drive_offset = drv_offsets[i] as u32;
            seg_params_vec[i].drive_count = drv_counts[i] as u32;
        }
        let mut seg_drives_vec = vec![GpuSegDrive::default(); drv_offsets[total_segs].max(1)];
        let mut rod_const_drive_indices: Vec<Vec<usize>> = vec![Vec::new(); rod_count];
        let mut bar_defs: Vec<(usize, ClockChannel, f64)> = Vec::new();
        let mut drv_cursor = drv_offsets[..total_segs].to_vec();
        for d in &spec.drives {
            let seg = seg_start_per_rod[d.rod] + d.segment;
            let pos = drv_cursor[seg];
            let ch_bits: u32 = match d.channel {
                ClockChannel::Main => 0,
                ClockChannel::Push => 1,
                ClockChannel::Reset => 2,
                ClockChannel::DetentGate => 3,
            };
            let kind_bits: u32 = match d.kind {
                DriveKind::Bidirectional => 0,
                DriveKind::PushForward => 1,
                DriveKind::ResetBackward => 2,
                DriveKind::ConstantTarget => {
                    rod_const_drive_indices[d.rod].push(pos);
                    3
                }
            };
            let k_red = scale.stiffness_to_reduced(d.stiffness_npm);
            let bar_idx = if matches!(d.kind, DriveKind::ConstantTarget)
                || matches!(d.channel, ClockChannel::DetentGate)
            {
                u32::MAX
            } else if let Some(existing) = bar_defs
                .iter()
                .position(|&(p, ch, _)| p == d.phase && ch == d.channel)
            {
                bar_defs[existing].2 += k_red.max(0.0);
                existing as u32
            } else if bar_defs.len() < CamFollowerSpec::MAX_GPU_CLOCK_BARS {
                bar_defs.push((d.phase, d.channel, k_red.max(0.0)));
                (bar_defs.len() - 1) as u32
            } else {
                u32::MAX
            };
            let flags = ((d.phase as u32) & 0xffff) | (ch_bits << 16) | (kind_bits << 20);
            seg_drives_vec[pos] = GpuSegDrive {
                flags,
                const_goal: d.constant_target as f32,
                stiffness: k_red as f32,
                bar_idx,
            };
            drv_cursor[seg] += 1;
        }

        // Build zero-scatter CSR steric interlock adjacency list.
        let mut csr_counts = vec![0usize; total_segs];
        for il in &spec.interlocks {
            let sa = seg_start_per_rod[il.rod_a] + il.seg_a;
            let sb = seg_start_per_rod[il.rod_b] + il.seg_b;
            csr_counts[sa] += 1;
            csr_counts[sb] += 1;
        }
        let mut csr_offsets = vec![0usize; total_segs + 1];
        for i in 0..total_segs {
            csr_offsets[i + 1] = csr_offsets[i] + csr_counts[i];
            seg_params_vec[i].csr_offset = csr_offsets[i] as u32;
            seg_params_vec[i].csr_count = csr_counts[i] as u32;
        }
        let csr_len = csr_offsets[total_segs];
        let mut csr_vec = vec![GpuCsrInterlock::default(); csr_len.max(1)];
        let mut csr_cursor = csr_offsets[..total_segs].to_vec();
        let cubic_ratio = spec.steric_wall_law.cubic_ratio();
        for il in &spec.interlocks {
            let sa = seg_start_per_rod[il.rod_a] + il.seg_a;
            let sb = seg_start_per_rod[il.rod_b] + il.seg_b;
            let k_red = scale.stiffness_to_reduced(il.stiffness_npm);
            let k3_red = (k_red * cubic_ratio) as f32;
            let k_red_f32 = k_red as f32;
            let pa = csr_cursor[sa];
            csr_vec[pa] = GpuCsrInterlock {
                other_seg_flag: (sb as u32) | (1_u32 << 31),
                cubic_stiffness: k3_red,
                bevel_radius: il.bevel_radius as f32,
                stiffness: k_red_f32,
                a_lo: il.a_range[0] as f32,
                a_hi: il.a_range[1] as f32,
                b_lo: il.b_range[0] as f32,
                b_hi: il.b_range[1] as f32,
            };
            csr_cursor[sa] += 1;

            let pb = csr_cursor[sb];
            csr_vec[pb] = GpuCsrInterlock {
                other_seg_flag: sa as u32,
                cubic_stiffness: k3_red,
                bevel_radius: il.bevel_radius as f32,
                stiffness: k_red_f32,
                a_lo: il.a_range[0] as f32,
                a_hi: il.a_range[1] as f32,
                b_lo: il.b_range[0] as f32,
                b_hi: il.b_range[1] as f32,
            };
            csr_cursor[sb] += 1;
        }

        // Seed initial segment states `(q, v, f_cons)` from the validated CPU initial state.
        let init_q = cpu_init.segment_displacements();
        let init_v = cpu_init.segment_velocities();
        let init_f = cpu_init.segment_forces();
        let mut seg_states_vec = Vec::with_capacity(total_segs.max(1));
        for i in 0..total_segs {
            let rng_state = ((seed as u32).wrapping_mul(747_796_405))
                ^ ((i as u32).wrapping_mul(2_891_336_453).wrapping_add(1));
            seg_states_vec.push(GpuSegState {
                q: init_q.get(i).copied().unwrap_or(0.0) as f32,
                v: init_v.get(i).copied().unwrap_or(0.0) as f32,
                f_cons: init_f.get(i).copied().unwrap_or(0.0) as f32,
                steric_force: 0.0,
                diss_step: 0.0,
                rng_state,
                batch_diss: 0.0,
                batch_clk_work: 0.0,
            });
        }
        if seg_states_vec.is_empty() {
            seg_states_vec.push(GpuSegState::default());
        }
        if seg_params_vec.is_empty() {
            seg_params_vec.push(GpuSegParams::default());
        }

        let mut init_render_vec = Vec::with_capacity(rod_count.max(1));
        for (i, meta) in rod_meta_vec.iter().enumerate() {
            let snap_q = cpu_init.rod_snapshot(i).map_or(0.0, |s| s.q as f32);
            init_render_vec.push(GpuRodRenderState {
                q: snap_q,
                steric_force: 0.0,
                diss_rate: 0.0,
                angle_start: meta.angle_start,
                pivot_x: meta.pivot_x,
                pivot_y: meta.pivot_y,
                pivot_z: meta.pivot_z,
                angle_sweep: meta.angle_sweep,
            });
        }
        if rod_meta_vec.is_empty() {
            rod_meta_vec.push(GpuRodMeta::default());
            init_render_vec.push(GpuRodRenderState::default());
        }

        // Compile static SimParams and initial GpuWorldState (including coupled ResonantFlywheel).
        let (clock_topology, num_phases) = match spec.clock.topology {
            ClockTopology::Retractile { num_phases } => (0_u32, num_phases.max(1) as u32),
            ClockTopology::FourPhasePipelined => (1_u32, 4_u32),
            ClockTopology::ReversiblePipelined => (2_u32, 8_u32),
        };

        let (
            is_flywheel,
            fw_inertia_red,
            fw_inv_inertia,
            fw_c_damp,
            fw_one_minus_c_damp,
            fw_kp,
            fw_target_omega,
            fw_torque_limit,
        ) = match spec.clock.drive_mode {
            ClockDriveMode::Kinematic => (
                false, 0.0_f64, 0.0_f64, 1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64,
            ),
            ClockDriveMode::ResonantFlywheel {
                inertia_kg_m2,
                quality_factor,
                target_omega,
                drive_torque_limit,
            } => {
                let i_unit = scale.mass_kg * scale.length_m * scale.length_m;
                let i_red = (inertia_kg_m2 / i_unit).max(1.0e-6);
                let inv_i = 1.0 / i_red;
                let q_eff = quality_factor.max(1.0);
                let gamma_fw = i_red * target_omega.abs() / q_eff;
                let decay_arg = -gamma_fw * dt_eff * inv_i;
                let c_fw = decay_arg.exp();
                let one_minus_c = -decay_arg.exp_m1();
                let kp = 0.02 * i_red * target_omega.abs();
                (
                    true,
                    i_red,
                    inv_i,
                    c_fw,
                    one_minus_c,
                    kp,
                    target_omega,
                    drive_torque_limit,
                )
            }
        };

        let (cam_enabled, active_cam_spec) = match spec.clock.train_mode {
            ClockTrainPhysicsMode::PhysicalCamLumped(cam)
                if !bar_defs.is_empty()
                    && bar_defs.len() <= CamFollowerSpec::MAX_GPU_CLOCK_BARS =>
            {
                (true, cam)
            }
            _ => (false, CamFollowerSpec::diamond_default()),
        };

        let mut clock_bars_vec = [GpuClockBar::default(); CamFollowerSpec::MAX_GPU_CLOCK_BARS];
        if cam_enabled {
            let init_bars = cpu_init.clock_bar_init_states();
            for (bi, b) in init_bars
                .iter()
                .take(CamFollowerSpec::MAX_GPU_CLOCK_BARS)
                .enumerate()
            {
                let k_ret = if active_cam_spec.desmodromic {
                    0.0
                } else {
                    0.08 * b.k_cam.max(0.1)
                };
                clock_bars_vec[bi] = GpuClockBar {
                    phase: b.phase as u32,
                    channel: channel_to_u32(b.channel),
                    stuck: 0,
                    wedged: 0,
                    q: b.q as f32,
                    v: b.v as f32,
                    f_cons: b.f_cons as f32,
                    mass: b.mass as f32,
                    inv_mass: b.inv_mass as f32,
                    k_cam: b.k_cam as f32,
                    k_ret: k_ret as f32,
                    f_cam_normal: b.f_cam_normal as f32,
                    tan_alpha: b.tan_alpha as f32,
                    cam_r_eff: b.cam_r_eff as f32,
                    ds_dtheta: b.ds_dtheta as f32,
                    _pad: 0.0,
                };
            }
        } else {
            populate_clock_bars_at_u(
                &mut clock_bars_vec,
                &bar_defs,
                &spec.clock,
                active_cam_spec,
                0.0,
            );
        }

        let total_wg = (total_segs as u32).div_ceil(WORKGROUP_SIZE).max(1);
        let sim_params = SimParams {
            seg_count: total_segs as u32,
            rod_count: rod_count as u32,
            num_workgroups: total_wg,
            clock_topology,
            num_phases,
            is_flywheel: u32::from(is_flywheel),
            temp_enabled: u32::from(temp_enabled),
            base_seed: seed as u32,
            dt: dt_eff as f32,
            half_dt: (0.5 * dt_eff) as f32,
            inv_period: (1.0 / spec.clock.period_reduced.max(1.0e-6)) as f32,
            du_ticks: ((dt_eff / spec.clock.period_reduced.max(1.0e-6)) * 4_294_967_296.0) as f32,
            fw_inertia_red: fw_inertia_red as f32,
            fw_inv_inertia: fw_inv_inertia as f32,
            fw_c_damp: fw_c_damp as f32,
            fw_kp: fw_kp as f32,
            fw_target_omega: fw_target_omega as f32,
            fw_torque_limit: fw_torque_limit as f32,
            flexure_k_red: flexure_k_red as f32,
            flexure_rest_q: flexure_rest_q as f32,
            cam_enabled: u32::from(cam_enabled),
            bar_count: bar_defs.len().min(CamFollowerSpec::MAX_GPU_CLOCK_BARS) as u32,
            cam_desmodromic: u32::from(active_cam_spec.desmodromic),
            cam_is_conservative: u32::from(cam_is_conservative),
            cam_base_radius: active_cam_spec.base_radius_strokes.max(0.05) as f32,
            cam_half_backlash: (0.5 * active_cam_spec.backlash_strokes.max(0.0)) as f32,
            cam_mu_static: active_cam_spec.cam_mu_static.max(0.0) as f32,
            cam_mu_kinetic: active_cam_spec.cam_mu_kinetic.max(0.0) as f32,
            cam_visc_c: if cam_is_conservative {
                1.0
            } else {
                (-0.05 * dt_eff).exp() as f32
            },
            fw_one_minus_c_damp: fw_one_minus_c_damp as f32,
            _cam_pad1: 0,
            _cam_pad2: 0,
        };

        let init_e = cpu_init.energy();
        let init_phase_bars = cpu_init.clock_bar_displacements().unwrap_or([0.0; 8]);
        let (fw_theta0, fw_omega0) = cpu_init.flywheel_state().unwrap_or((0.0, 0.0));
        let init_world = GpuWorldState {
            time_red: 0.0,
            cycle_u: 0.0,
            fw_theta: fw_theta0 as f32,
            fw_omega: fw_omega0 as f32,
            fw_tau_cons: cpu_init.flywheel_torque_reduced() as f32,
            fw_omega_min: fw_omega0 as f32,
            fw_omega_max: fw_omega0 as f32,
            fw_kinetic: init_e.flywheel_kinetic as f32,
            kinetic: init_e.kinetic as f32,
            u_axial: init_e.u_axial as f32,
            u_detent: init_e.u_detent as f32,
            u_stop: init_e.u_stop as f32,
            u_clock: init_e.u_clock as f32,
            u_steric: init_e.u_steric as f32,
            cum_clock_work: 0.0,
            cum_dissipation: 0.0,
            fw_bearing_loss: 0.0,
            ext_drive_work: 0.0,
            fw_energy_injected: 0.0,
            fw_energy_returned: 0.0,
            initial_mechanical: init_e.initial_mechanical as f32,
            active_contacts: cpu_init.active_contacts().len() as u32,
            step_count: 0,
            phase_u32: 0,
            sub_tick_err: 0.0,
            clock_bar_kinetic: init_e.clock_bar_kinetic as f32,
            u_cam: init_e.u_cam as f32,
            clock_train_dissipation: 0.0,
            max_clock_skew_strokes: init_e.max_clock_skew_strokes as f32,
            peak_clock_skew_strokes: init_e.max_clock_skew_strokes as f32,
            peak_pressure_angle_deg: 0.0,
            peak_mu_tan_alpha: 0.0,
            peak_contact_force: 0.0,
            wedge_steps: 0,
            wedged_phase_mask: 0,
            worst_wedge_phase_ch: u32::MAX,
            worst_wedge_angle_deg: 0.0,
            worst_wedge_alpha_deg: 0.0,
            worst_wedge_mu_tan_a: 0.0,
            worst_wedge_force: 0.0,
            worst_wedge_torque: 0.0,
            phase_bar_q: init_phase_bars,
            fw_omega_dev: (fw_omega0 - fw_target_omega) as f32,
            _pad1: 0,
            _pad2: 0,
        };

        // Allocate GPU buffers.
        let make_ro_buf = |label: &str, data: &[u8]| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: data.len().max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, data);
            buf
        };

        let sim_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_sim_params"),
            size: std::mem::size_of::<SimParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&sim_params_buf, 0, bytemuck::bytes_of(&sim_params));

        let seg_params_buf = make_ro_buf(
            "steric_gpu_seg_params",
            bytemuck::cast_slice(&seg_params_vec),
        );
        let csr_buf = make_ro_buf("steric_gpu_csr_interlocks", bytemuck::cast_slice(&csr_vec));
        let drives_buf = make_ro_buf(
            "steric_gpu_seg_drives",
            bytemuck::cast_slice(&seg_drives_vec),
        );
        let rod_meta_buf = make_ro_buf("steric_gpu_rod_meta", bytemuck::cast_slice(&rod_meta_vec));

        let seg_state_bytes = bytemuck::cast_slice(&seg_states_vec);
        let seg_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_seg_states"),
            size: seg_state_bytes.len().max(32) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&seg_state_buf, 0, seg_state_bytes);

        let world_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_world_state"),
            size: std::mem::size_of::<GpuWorldState>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&world_state_buf, 0, bytemuck::bytes_of(&init_world));

        let rod_render_bytes = bytemuck::cast_slice(&init_render_vec);
        let rod_render_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_rod_render_states"),
            size: rod_render_bytes.len().max(32) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&rod_render_buf, 0, rod_render_bytes);

        let wg_partials_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_wg_partials"),
            size: (total_wg as usize * std::mem::size_of::<WorkgroupPartial>()).max(96) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let clock_bars_bytes = bytemuck::cast_slice(&clock_bars_vec);
        let clock_bars_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_clock_bars"),
            size: clock_bars_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&clock_bars_buf, 0, clock_bars_bytes);

        // Compile WGSL compute pipelines.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("steric_gpu_physics_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PHYSICS_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("steric_gpu_physics_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<SimParams>() as u64
                        ),
                    },
                    count: None,
                },
                ro_storage_entry(1),
                rw_storage_entry(2),
                ro_storage_entry(3),
                ro_storage_entry(4),
                rw_storage_entry(5),
                ro_storage_entry(6),
                rw_storage_entry(7),
                rw_storage_entry(8),
                rw_storage_entry(9),
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("steric_gpu_physics_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sim_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: seg_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: seg_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: csr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: drives_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: world_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: rod_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: rod_render_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wg_partials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: clock_bars_buf.as_entire_binding(),
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("steric_gpu_physics_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_cp = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let part1_pipeline = make_cp("steric_gpu_baoab_part1", "step_baoab_part1");
        let part1_fast_pipeline = make_cp("steric_gpu_baoab_part1_fast", "step_baoab_part1_fast");
        let clock_fast_pipeline = make_cp("steric_gpu_clock_fast", "advance_kinematic_clock_fast");
        let finalize1_pipeline = make_cp("steric_gpu_finalize_part1", "finalize_part1");
        let part2_pipeline = make_cp("steric_gpu_baoab_part2", "step_baoab_part2");
        let part2_fast_pipeline = make_cp("steric_gpu_baoab_part2_fast", "step_baoab_part2_fast");
        let finalize2_pipeline = make_cp("steric_gpu_finalize_part2", "finalize_part2");
        let render_pipeline = make_cp("steric_gpu_update_rod_render", "update_rod_render_states");

        let staging_bytes = (std::mem::size_of::<GpuWorldState>()
            + std::mem::size_of::<GpuRodRenderState>()) as u64;
        let make_slot = |idx: usize| AsyncTelemetrySlot {
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "steric_gpu_telem_slot_0"
                } else {
                    "steric_gpu_telem_slot_1"
                }),
                size: staging_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(SLOT_IDLE)),
            selected_rod: None,
        };

        let async_slots = [make_slot(0), make_slot(1)];
        let clock = spec.clock;
        let first_rod_state = init_render_vec.first().copied();
        Ok(Self {
            device,
            queue,
            spec,
            clock,
            is_flywheel,
            cam_enabled,
            clock_train_substeps,
            bar_defs,
            sim_params,
            dt,
            dt_eff,
            time: 0.0,
            step_count: 0,
            seg_count: total_segs as u32,
            rod_count: rod_count as u32,
            csr_len,
            part1_pipeline,
            part1_fast_pipeline,
            clock_fast_pipeline,
            finalize1_pipeline,
            part2_pipeline,
            part2_fast_pipeline,
            finalize2_pipeline,
            render_pipeline,
            bind_group,
            #[cfg(not(target_arch = "wasm32"))]
            seg_state_buf,
            sim_params_buf,
            clock_bars_buf,
            drives_buf,
            rod_const_drive_indices,
            world_state_buf,
            rod_render_buf,
            async_slots,
            next_slot: 0,
            latest_world_state: init_world,
            latest_selected_rod: first_rod_state.map(|s| (0, s)),
        })
    }

    /// Underlying circuit specification.
    #[must_use]
    pub const fn spec(&self) -> &CircuitSpec {
        &self.spec
    }

    /// Returns `true` when coupled finite-inertia `ResonantFlywheel` dynamics are running on GPU.
    #[must_use]
    pub const fn is_resonant_flywheel(&self) -> bool {
        self.is_flywheel
    }

    /// Returns `true` when Level-2 physical cam-follower clock-train physics is running on GPU.
    #[must_use]
    pub const fn is_physical_clock_train(&self) -> bool {
        self.cam_enabled
    }

    /// Latest live Level-2 clock-train diagnostics from GPU telemetry.
    #[must_use]
    pub fn clock_train_diagnostics(&self) -> ClockTrainDiagnostics {
        self.latest_world_state
            .to_clock_train_diagnostics(self.cam_enabled)
    }

    /// Live physical clock-bus rail displacements `0..8` from GPU telemetry when Level-2 cam mode
    /// is active, or `None` in `IdealSpring` mode.
    #[must_use]
    pub const fn clock_bar_displacements(&self) -> Option<[f32; 8]> {
        if self.cam_enabled {
            Some(self.latest_world_state.phase_bar_q)
        } else {
            None
        }
    }

    /// Updates the opt-in Level-2 clock-train physics mode live on GPU without rebuilding rod or
    /// CSR buffers (instant 60 fps toggling and slider dragging on 10k-100k+ rod circuits).
    ///
    /// Returns `false` if the requested cam specification requires a higher CFL substep factor
    /// than currently compiled into the GPU thermostat/flywheel cache (caller should rebuild
    /// `GpuSimWorld` in that rare case).
    pub fn set_clock_train_mode(&mut self, mode: ClockTrainPhysicsMode) -> bool {
        self.clock.train_mode = mode;
        self.spec.clock.train_mode = mode;

        match mode {
            ClockTrainPhysicsMode::IdealSpring
            | ClockTrainPhysicsMode::PhysicalCamElastic { .. } => {
                self.cam_enabled = false;
                self.sim_params.cam_enabled = 0;
                self.queue.write_buffer(
                    &self.sim_params_buf,
                    0,
                    bytemuck::bytes_of(&self.sim_params),
                );
                self.reset_gpu_clock_train_diagnostics();
                true
            }
            ClockTrainPhysicsMode::PhysicalCamLumped(cam) => {
                if self.bar_defs.is_empty()
                    || self.bar_defs.len() > CamFollowerSpec::MAX_GPU_CLOCK_BARS
                {
                    self.cam_enabled = false;
                    self.sim_params.cam_enabled = 0;
                    self.queue.write_buffer(
                        &self.sim_params_buf,
                        0,
                        bytemuck::bytes_of(&self.sim_params),
                    );
                    return false;
                }
                let max_omega_cam = self
                    .bar_defs
                    .iter()
                    .map(|&(_, _, sum_k)| {
                        let (m, k) = cam.effective_bar_mass_and_stiffness(sum_k);
                        (k / m).sqrt()
                    })
                    .fold(0.0_f64, f64::max);
                let needed_substeps = if max_omega_cam * self.dt > 0.20 {
                    ((max_omega_cam * self.dt) / 0.18).ceil().clamp(1.0, 16.0) as u32
                } else {
                    1
                };
                if needed_substeps != self.clock_train_substeps {
                    return false;
                }

                let was_enabled = self.cam_enabled;
                self.cam_enabled = true;
                self.sim_params.cam_enabled = 1;
                self.sim_params.bar_count = self.bar_defs.len() as u32;
                self.sim_params.cam_desmodromic = u32::from(cam.desmodromic);
                self.sim_params.cam_base_radius = cam.base_radius_strokes.max(0.05) as f32;
                self.sim_params.cam_half_backlash = (0.5 * cam.backlash_strokes.max(0.0)) as f32;
                self.sim_params.cam_mu_static = cam.cam_mu_static.max(0.0) as f32;
                self.sim_params.cam_mu_kinetic = cam.cam_mu_kinetic.max(0.0) as f32;
                self.queue.write_buffer(
                    &self.sim_params_buf,
                    0,
                    bytemuck::bytes_of(&self.sim_params),
                );

                if !was_enabled {
                    let u_now = f64::from(self.latest_world_state.cycle_u).rem_euclid(1.0);
                    let mut bars = [GpuClockBar::default(); CamFollowerSpec::MAX_GPU_CLOCK_BARS];
                    populate_clock_bars_at_u(&mut bars, &self.bar_defs, &self.clock, cam, u_now);
                    self.queue
                        .write_buffer(&self.clock_bars_buf, 0, bytemuck::cast_slice(&bars));
                }
                self.reset_gpu_clock_train_diagnostics();
                true
            }
        }
    }

    fn reset_gpu_clock_train_diagnostics(&mut self) {
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct DiagReset {
            peak_clock_skew_strokes: f32,
            peak_pressure_angle_deg: f32,
            peak_mu_tan_alpha: f32,
            peak_contact_force: f32,
            wedge_steps: u32,
            wedged_phase_mask: u32,
            worst_wedge_phase_ch: u32,
            worst_wedge_angle_deg: f32,
            worst_wedge_alpha_deg: f32,
            worst_wedge_mu_tan_a: f32,
            worst_wedge_force: f32,
            worst_wedge_torque: f32,
        }
        let reset = DiagReset {
            peak_clock_skew_strokes: 0.0,
            peak_pressure_angle_deg: 0.0,
            peak_mu_tan_alpha: 0.0,
            peak_contact_force: 0.0,
            wedge_steps: 0,
            wedged_phase_mask: 0,
            worst_wedge_phase_ch: u32::MAX,
            worst_wedge_angle_deg: 0.0,
            worst_wedge_alpha_deg: 0.0,
            worst_wedge_mu_tan_a: 0.0,
            worst_wedge_force: 0.0,
            worst_wedge_torque: 0.0,
        };
        let offset = std::mem::offset_of!(GpuWorldState, peak_clock_skew_strokes) as u64;
        self.queue
            .write_buffer(&self.world_state_buf, offset, bytemuck::bytes_of(&reset));
        self.latest_world_state.peak_clock_skew_strokes = 0.0;
        self.latest_world_state.peak_pressure_angle_deg = 0.0;
        self.latest_world_state.peak_mu_tan_alpha = 0.0;
        self.latest_world_state.peak_contact_force = 0.0;
        self.latest_world_state.wedge_steps = 0;
        self.latest_world_state.wedged_phase_mask = 0;
        self.latest_world_state.worst_wedge_phase_ch = u32::MAX;
    }

    /// Current reduced simulation time `t`.
    #[must_use]
    pub const fn time_reduced(&self) -> f64 {
        self.time
    }

    /// Integration timestep `dt` in reduced `T0` units.
    #[must_use]
    pub const fn dt_reduced(&self) -> f64 {
        self.dt
    }

    /// Total GPU integration steps executed.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Number of physical segments simulated on GPU.
    #[must_use]
    pub const fn segment_count(&self) -> u32 {
        self.seg_count
    }

    /// Number of rods simulated on GPU.
    #[must_use]
    pub const fn rod_count(&self) -> u32 {
        self.rod_count
    }

    /// Number of static CSR interlock entries uploaded to GPU.
    #[must_use]
    pub const fn csr_adjacency_len(&self) -> usize {
        self.csr_len
    }

    /// Current clock phase angle in degrees `[0, 360)` (uses live GPU flywheel phase when active).
    #[must_use]
    pub fn current_phase_degrees(&self) -> f64 {
        if self.is_flywheel {
            self.latest_world_state.phase_degrees()
        } else {
            self.clock.cycle_fraction(self.time) * 360.0
        }
    }

    /// Latest non-blocking GPU world telemetry snapshot (updated asynchronously via
    /// [`Self::poll_async_telemetry`] and [`Self::encode_async_telemetry_copy`]).
    #[must_use]
    pub const fn latest_world_state(&self) -> GpuWorldState {
        self.latest_world_state
    }

    /// Latest non-blocking GPU state for the selected rod, if available.
    #[must_use]
    pub const fn latest_selected_rod(&self) -> Option<(usize, GpuRodRenderState)> {
        self.latest_selected_rod
    }

    /// Shared GPU storage buffer containing per-rod [`GpuRodRenderState`] structs.
    #[must_use]
    pub const fn rod_render_buffer(&self) -> &wgpu::Buffer {
        &self.rod_render_buf
    }

    /// Updates all `ConstantTarget` clock drives attached to `rod_id` directly in GPU storage
    /// memory (e.g. flipping the physical `DIR` lever live on GPU without rebuilding buffers).
    pub fn set_constant_input(&mut self, rod_id: usize, target: f64) {
        let Some(indices) = self.rod_const_drive_indices.get(rod_id) else {
            return;
        };
        let goal_f32 = target as f32;
        let stride = std::mem::size_of::<GpuSegDrive>() as u64;
        for &pos in indices {
            let offset = (pos as u64) * stride + 4;
            self.queue
                .write_buffer(&self.drives_buf, offset, bytemuck::bytes_of(&goal_f32));
        }
    }

    /// Advances the GPU simulation by `steps` autonomous BAOAB integration steps.
    pub fn step_n(&mut self, mut steps: u32) {
        let mut submits = 0u32;
        while steps > 0 {
            let chunk = steps.min(1024);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("steric_gpu_sim_encoder"),
                });
            self.encode_batch(&mut encoder, chunk);
            self.queue.submit(Some(encoder.finish()));
            submits += 1;
            if submits.is_multiple_of(8) {
                let _ = self.device.poll(wgpu::PollType::Poll);
            }
            steps -= chunk;
        }
    }

    /// Encodes `steps` autonomous BAOAB + reduction + flywheel substeps plus a single final
    /// `update_rod_render_states` dispatch inside ONE `wgpu::ComputePass` with zero CPU stalls.
    ///
    /// For kinematic circuits (`!is_flywheel`), intermediate substeps (`0..steps-1`) use the
    /// barrier-free fast path (`step_baoab_part1_fast` -> `advance_kinematic_clock_fast` ->
    /// `step_baoab_part2_fast`), folding per-segment dissipation & clock work into a single final
    /// parallel tree reduction on step `steps - 1`.
    pub fn encode_batch(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if steps == 0 || self.seg_count == 0 {
            return;
        }

        let (seg_gx, seg_gy) = dispatch_2d(self.seg_count);
        let (rod_gx, rod_gy) = dispatch_2d(self.rod_count);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("steric_gpu_batch_pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);

        let total_substeps = steps.saturating_mul(self.clock_train_substeps);
        for step_idx in 0..total_substeps {
            let need_full_reduce =
                self.is_flywheel || self.cam_enabled || step_idx + 1 == total_substeps;
            if need_full_reduce {
                pass.set_pipeline(&self.part1_pipeline);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);

                pass.set_pipeline(&self.finalize1_pipeline);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.part2_pipeline);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);

                pass.set_pipeline(&self.finalize2_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            } else {
                pass.set_pipeline(&self.part1_fast_pipeline);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);

                pass.set_pipeline(&self.clock_fast_pipeline);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.part2_fast_pipeline);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);
            }
            self.time += self.dt_eff;
            self.step_count += 1;
        }

        pass.set_pipeline(&self.render_pipeline);
        pass.dispatch_workgroups(rod_gx, rod_gy, 1);
    }

    /// Non-blocking poll of any completed async telemetry staging slot (zero GPU stalls).
    ///
    /// Call once per UI frame before [`Self::encode_async_telemetry_copy`].
    pub fn poll_async_telemetry(&mut self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let world_len = std::mem::size_of::<GpuWorldState>();
        let rod_len = std::mem::size_of::<GpuRodRenderState>();
        for slot in &mut self.async_slots {
            let st = slot.state.load(Ordering::Acquire);
            if st == SLOT_READY {
                if let Ok(view) = slot.staging.slice(..).get_mapped_range()
                    && view.len() >= world_len + rod_len
                {
                    let parsed_world: &[GpuWorldState] = bytemuck::cast_slice(&view[..world_len]);
                    self.latest_world_state = parsed_world[0];
                    if let Some(rod_idx) = slot.selected_rod {
                        let parsed_rod: &[GpuRodRenderState] =
                            bytemuck::cast_slice(&view[world_len..world_len + rod_len]);
                        self.latest_selected_rod = Some((rod_idx, parsed_rod[0]));
                    }
                }
                slot.staging.unmap();
                slot.state.store(SLOT_IDLE, Ordering::Release);
            } else if st == SLOT_ERROR {
                slot.state.store(SLOT_IDLE, Ordering::Release);
            }
        }
    }

    /// Encodes a tiny 160-byte copy (`GpuWorldState` + optional selected `GpuRodRenderState`) into
    /// an idle async staging slot inside `encoder`. Call [`Self::request_async_telemetry_maps`]
    /// right after submitting `encoder`.
    ///
    /// Returns the slot index if a copy was scheduled (used by [`Self::request_async_telemetry_maps`]).
    pub fn encode_async_telemetry_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        selected_rod: Option<usize>,
    ) -> Option<usize> {
        let idx = self.next_slot;
        let slot = &mut self.async_slots[idx];
        if slot.state.load(Ordering::Acquire) != SLOT_IDLE {
            return None;
        }
        let world_bytes = std::mem::size_of::<GpuWorldState>() as u64;
        let clamped_rod = selected_rod.filter(|&r| (r as u32) < self.rod_count);
        slot.selected_rod = clamped_rod;
        encoder.copy_buffer_to_buffer(&self.world_state_buf, 0, &slot.staging, 0, world_bytes);
        if let Some(r) = clamped_rod {
            let stride = std::mem::size_of::<GpuRodRenderState>() as u64;
            encoder.copy_buffer_to_buffer(
                &self.rod_render_buf,
                (r as u64) * stride,
                &slot.staging,
                world_bytes,
                stride,
            );
        }
        self.next_slot = (idx + 1) % self.async_slots.len();
        Some(idx)
    }

    /// Kicks off non-blocking `map_async` on a slot scheduled by [`Self::encode_async_telemetry_copy`]
    /// immediately after `queue.submit(...)`.
    pub fn request_async_telemetry_maps(&self, slot_idx: usize) {
        let Some(slot) = self.async_slots.get(slot_idx) else {
            return;
        };
        slot.state.store(SLOT_PENDING, Ordering::Release);
        let flag = Arc::clone(&slot.state);
        slot.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                flag.store(
                    if res.is_ok() { SLOT_READY } else { SLOT_ERROR },
                    Ordering::Release,
                );
            });
    }

    /// Reads back the full [`GpuWorldState`] telemetry & coupled flywheel snapshot synchronously.
    ///
    /// # Errors
    /// Returns [`GpuSimError::Readback`] if staging buffer mapping fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_world_state(&self) -> Result<GpuWorldState, GpuSimError> {
        let byte_len = std::mem::size_of::<GpuWorldState>() as u64;
        let bytes = self.readback_buffer_bytes(&self.world_state_buf, byte_len)?;
        let states: &[GpuWorldState] = bytemuck::cast_slice(&bytes);
        Ok(states[0])
    }

    /// Reads back all per-rod [`GpuRodRenderState`] structs from GPU to CPU.
    ///
    /// # Errors
    /// Returns [`GpuSimError::Readback`] if staging buffer mapping fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_rod_states(&self) -> Result<Vec<GpuRodRenderState>, GpuSimError> {
        let count = self.rod_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (count * std::mem::size_of::<GpuRodRenderState>()) as u64;
        let bytes = self.readback_buffer_bytes(&self.rod_render_buf, byte_len)?;
        let states: &[GpuRodRenderState] = bytemuck::cast_slice(&bytes);
        Ok(states[..count].to_vec())
    }

    /// Reads back `(q, v)` for every segment from GPU to CPU (used for exact `f64` oracle checks).
    ///
    /// # Errors
    /// Returns [`GpuSimError::Readback`] if staging buffer mapping fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_segment_qv(&self) -> Result<Vec<(f32, f32)>, GpuSimError> {
        let count = self.seg_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (count * std::mem::size_of::<GpuSegState>()) as u64;
        let bytes = self.readback_buffer_bytes(&self.seg_state_buf, byte_len)?;
        let states: &[GpuSegState] = bytemuck::cast_slice(&bytes);
        Ok(states[..count].iter().map(|s| (s.q, s.v)).collect())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_buffer_bytes(
        &self,
        src: &wgpu::Buffer,
        byte_len: u64,
    ) -> Result<Vec<u8>, GpuSimError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_readback_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_gpu_readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(GpuSimError::Readback(format!("{err:?}"))),
            Err(err) => return Err(GpuSimError::Readback(err.to_string())),
        }
        let data = slice
            .get_mapped_range()
            .map_err(|err| GpuSimError::Readback(format!("{err:?}")))?
            .to_vec();
        staging.unmap();
        Ok(data)
    }
}

fn channel_to_u32(ch: ClockChannel) -> u32 {
    match ch {
        ClockChannel::Main => 0,
        ClockChannel::Push => 1,
        ClockChannel::Reset => 2,
        ClockChannel::DetentGate => 3,
    }
}

fn populate_clock_bars_at_u(
    out: &mut [GpuClockBar; CamFollowerSpec::MAX_GPU_CLOCK_BARS],
    bar_defs: &[(usize, ClockChannel, f64)],
    clock: &ClockSchedule,
    cam: CamFollowerSpec,
    u_now: f64,
) {
    let r0 = cam.base_radius_strokes.max(0.05);
    let inv_tau = 1.0 / std::f64::consts::TAU;
    for (bi, &(phase, channel, sum_k)) in bar_defs
        .iter()
        .take(CamFollowerSpec::MAX_GPU_CLOCK_BARS)
        .enumerate()
    {
        let (s0, du) = clock.value_and_deriv_at_cycle_fraction(phase, channel, u_now);
        let ds = du * inv_tau;
        let (mass, k_cam) = cam.effective_bar_mass_and_stiffness(sum_k);
        let k_ret = if cam.desmodromic {
            0.0
        } else {
            0.08 * k_cam.max(0.1)
        };
        let r_eff = (r0 + s0).max(0.05);
        out[bi] = GpuClockBar {
            phase: phase as u32,
            channel: channel_to_u32(channel),
            stuck: 0,
            wedged: 0,
            q: s0 as f32,
            v: 0.0,
            f_cons: 0.0,
            mass: mass as f32,
            inv_mass: (1.0 / mass) as f32,
            k_cam: k_cam as f32,
            k_ret: k_ret as f32,
            f_cam_normal: 0.0,
            tan_alpha: (ds.abs() / r_eff) as f32,
            cam_r_eff: r_eff as f32,
            ds_dtheta: ds as f32,
            _pad: 0.0,
        };
    }
}

fn dispatch_2d(items: u32) -> (u32, u32) {
    let groups = items.div_ceil(WORKGROUP_SIZE).max(1);
    if groups <= MAX_WORKGROUPS_X {
        (groups, 1)
    } else {
        (MAX_WORKGROUPS_X, groups.div_ceil(MAX_WORKGROUPS_X))
    }
}

fn ro_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn rw_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdk0::{MaterialPreset, PresetCircuit, build_preset_circuit};
    use crate::reversible::build_reversible_pipelined_ring;

    #[test]
    fn wgsl_physics_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(PHYSICS_WGSL).unwrap_or_else(|err| {
            panic!(
                "WGSL parse error in physics.wgsl:\n{}",
                err.emit_to_string(PHYSICS_WGSL)
            );
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        if let Err(err) = validator.validate(&module) {
            panic!(
                "WGSL validation error in physics.wgsl:\n{}",
                err.emit_to_string(PHYSICS_WGSL)
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_compute_matches_cpu_f64_oracle_for_kinematic_and_coupled_flywheel() {
        // 1. Kinematic circuits (Retractile, MemsFlexure, FourPhasePipelined, ReversiblePipelined).
        // Each tuple: `(spec, has_high_q_steric_chatter)`.
        let mut specs = vec![
            (
                build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::DiamondNm),
                false,
            ),
            (
                build_preset_circuit(
                    PresetCircuit::AdiabaticInverter,
                    MaterialPreset::SiliconMemsUm,
                ),
                false,
            ),
            (
                build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm),
                false,
            ),
            (
                build_reversible_pipelined_ring(
                    MaterialPreset::DiamondNm,
                    &[true, false, true, true],
                    240.0,
                    true,
                ),
                true,
            ),
        ];

        // 2. Coupled Q = 1e6 ResonantFlywheel on 8-phase ReversiblePipelined ring!
        let mut fw_ring = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &[true, false, true, true, false, true],
            240.0,
            true,
        );
        fw_ring.clock = fw_ring
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                fw_ring.scale,
                1.0e6,
                1.0e6,
                240.0,
                200.0,
            ));
        specs.push((fw_ring, true));

        // Deterministic T = 0 K oracle comparison (preserve each circuit's own damping, zero noise).
        for (spec, _) in &mut specs {
            match &mut spec.regime {
                Regime::Nanoscale { temp_k, .. } | Regime::MemsFlexure { temp_k, .. } => {
                    *temp_k = 0.0;
                }
                Regime::Macro { .. } => {}
            }
        }

        let mut first_gpu = match GpuSimWorld::new_headless(specs[0].0.clone(), 2026) {
            Ok(w) => Some(w),
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };

        for (idx, (spec, has_high_q_steric_chatter)) in specs.into_iter().enumerate() {
            let steps = (spec.clock.period_reduced / spec.dt_reduced).round() as u32;
            let mut cpu = SimWorld::new(spec.clone(), 2026).unwrap();
            cpu.set_trace_recording(0, 1);
            let mut gpu = if let Some(w) = first_gpu.take() {
                w
            } else {
                GpuSimWorld::new_headless(spec.clone(), 2026).unwrap()
            };

            // Stage A: pre-impact short-horizon trajectory check (verifies exact f32/f64 shader,
            // force, flexure, and clock parity before high-Q wall-chatter phase decorrelation).
            let early_steps = steps.min(2_000);
            cpu.step_n(u64::from(early_steps));
            gpu.step_n(early_steps);
            let early_gpu = gpu.readback_segment_qv().unwrap();
            let early_cpu = cpu.segment_displacements();
            let early_max_dq = early_gpu
                .iter()
                .zip(early_cpu.iter())
                .map(|(&(gq, _), &cq)| (f64::from(gq) - cq).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                early_max_dq < 5.0e-5,
                "circuit {idx} ({}) early ({early_steps}-step) GPU vs f64 CPU max_dq = {early_max_dq:.6e} >= 5e-5",
                spec.name
            );

            // Stage B: complete the full clock cycle.
            let rem_steps = steps - early_steps;
            cpu.step_n(u64::from(rem_steps));
            gpu.step_n(rem_steps);

            let gpu_qv = gpu.readback_segment_qv().unwrap();
            let cpu_q = cpu.segment_displacements();
            let cpu_v = cpu.segment_velocities();
            assert_eq!(gpu_qv.len(), cpu_q.len());

            let mut max_dq = 0.0_f64;
            let mut max_dv = 0.0_f64;
            for (i, &(gq, gv)) in gpu_qv.iter().enumerate() {
                assert!(
                    gq.is_finite() && gv.is_finite(),
                    "non-finite GPU state at seg {i}"
                );
                let gq64 = f64::from(gq);
                let cq64 = cpu_q[i];
                assert_eq!(
                    gq64 > 0.5,
                    cq64 > 0.5,
                    "circuit {idx} ({}) logic mismatch at seg {i}: gpu={gq64:.6} cpu={cq64:.6}",
                    spec.name
                );
                max_dq = max_dq.max((gq64 - cq64).abs());
                max_dv = max_dv.max((f64::from(gv) - cpu_v[i]).abs());
            }
            // High-Q steric-impact rings (k_wall / k_clk = 1371 over 160k steps) exhibit
            // Lyapunov phase drift on ~0.010-stroke wall-chatter ringdown across GPU FMA
            // rounding modes (Metal vs Vulkan/Lavapipe), bounded by 2 * A_chatter ~ 0.020.
            let dq_tol = if has_high_q_steric_chatter {
                2.5e-2
            } else {
                1.0e-4
            };
            assert!(
                max_dq < dq_tol,
                "circuit {idx} ({}) GPU vs f64 CPU max_dq = {max_dq:.6} >= {dq_tol:.1e} (max_dv={max_dv:.6})",
                spec.name
            );

            // Verify GPU parallel tree-reduction telemetry & coupled flywheel state match CPU oracle!
            let gpu_ws = gpu.readback_world_state().unwrap();
            let gpu_e = gpu_ws.to_energy_telemetry();
            let cpu_e = cpu.energy();
            assert_eq!(gpu_ws.step_count, steps);
            let diss_rel_err = (gpu_e.cumulative_dissipation - cpu_e.cumulative_dissipation).abs()
                / cpu_e.cumulative_dissipation.abs().max(1.0e-4);
            assert!(
                diss_rel_err < 2.0e-2,
                "circuit {idx} ({}) GPU vs CPU dissipation mismatch: gpu={:.6} cpu={:.6} (rel={diss_rel_err:.3e})",
                spec.name,
                gpu_e.cumulative_dissipation,
                cpu_e.cumulative_dissipation
            );
            assert!(
                gpu_e.first_law_residual().abs() < 5.0e-2,
                "circuit {idx} GPU First-Law residual too large: {}",
                gpu_e.first_law_residual()
            );

            if let Some((_, cpu_omega)) = cpu.flywheel_state() {
                let (_, gpu_omega, _, _) = gpu_ws.flywheel_tuple();
                let rel_omega_err = (gpu_omega - cpu_omega).abs() / cpu_omega.abs().max(1e-9);
                assert!(
                    rel_omega_err < 1.0e-4,
                    "coupled GPU flywheel omega mismatch: gpu={gpu_omega:.6} cpu={cpu_omega:.6} rel={rel_omega_err:.3e}"
                );
                let gpu_rec = gpu_e.net_energy_recycled_fraction();
                let cpu_rec = cpu_e.net_energy_recycled_fraction();
                assert!(
                    gpu_rec > 0.90 && (gpu_rec - cpu_rec).abs() < 0.02,
                    "coupled GPU flywheel recycling mismatch: gpu={gpu_rec:.4} cpu={cpu_rec:.4}"
                );
                eprintln!(
                    "GPU coupled ResonantFlywheel [{}]: {steps} steps, early_dq={early_max_dq:.3e}, max_dq={max_dq:.3e}, rel_domega={rel_omega_err:.3e}, recycled={:.2}% (cpu {:.2}%), contacts={}, residual={:.3e}",
                    spec.name,
                    gpu_rec * 100.0,
                    cpu_rec * 100.0,
                    gpu_ws.active_contacts,
                    gpu_e.first_law_residual()
                );
            } else {
                eprintln!(
                    "GPU vs f64 CPU oracle [{}]: {steps} steps, early_dq={early_max_dq:.3e}, max_dq={max_dq:.3e}, contacts={}, diss={:.4} (cpu {:.4}), residual={:.3e}",
                    spec.name,
                    gpu_ws.active_contacts,
                    gpu_e.cumulative_dissipation,
                    cpu_e.cumulative_dissipation,
                    gpu_e.first_law_residual()
                );
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn p3a_gate_1m_rod_coupled_flywheel_fabric_simulates_on_gpu() {
        // 62,500 parallel 8-stage dual-rail reversible lanes = 1,000,000 rods, 1,000,000 steric
        // interlocks (2,000,000 CSR adjacency entries), driven by a coupled Q = 1e6 ResonantFlywheel!
        let lanes: Vec<bool> = (0..62_500).map(|i| (i % 3) != 0).collect();
        let mut spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, 48.0, true);
        spec.dt_reduced = 0.004;
        spec.clock = spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                spec.scale, 1.0e10, 1.0e6, 48.0, 2.0e6,
            ));
        assert_eq!(spec.rods.len(), 1_000_000);
        assert_eq!(spec.interlocks.len(), 1_000_000);

        let mut gpu = match GpuSimWorld::new_headless(spec, 2026) {
            Ok(w) => w,
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };
        assert_eq!(gpu.rod_count(), 1_000_000);
        assert_eq!(gpu.csr_adjacency_len(), 2_000_000);
        assert!(gpu.is_resonant_flywheel());

        // 250 steps at dt=0.004, period=48 -> u = 0.021 (well into active φ0 steric contact rise!)
        let t0 = std::time::Instant::now();
        gpu.step_n(250);
        let ws = gpu.readback_world_state().unwrap();
        let elapsed = t0.elapsed();

        let states = gpu.readback_rod_states().unwrap();
        assert_eq!(states.len(), 1_000_000);

        let mut active_high = 0usize;
        for (i, st) in states.iter().enumerate() {
            assert!(
                st.q.is_finite() && st.q > -0.35 && st.q < 1.35,
                "1M-rod GPU state out of bounds at rod {i}: q={}",
                st.q
            );
            if st.q > 0.75 {
                active_high += 1;
            }
        }
        assert!(
            active_high > 100_000,
            "expected live dual-rail logic waves across 1M rods, got active_high={active_high}"
        );
        assert!(ws.fw_omega.is_finite() && ws.fw_omega > 0.0);
        assert!(
            ws.active_contacts > 10_000,
            "expected >10k active steric contacts across 1M rods during φ0 rise, got {}",
            ws.active_contacts
        );
        eprintln!(
            "P3-A 1,000,000-rod coupled flywheel GPU compute: 250 steps in {:.3}s ({:.1} M rod-steps/s), active_high={active_high}, contacts={}, omega={:.5} rad/T0",
            elapsed.as_secs_f64(),
            (1_000_000.0 * 250.0) / elapsed.as_secs_f64() / 1.0e6,
            ws.active_contacts,
            ws.fw_omega
        );
    }

    #[test]
    fn p4a_gate_anharmonic_cubic_wall_gpu_matches_cpu_f64_oracle() {
        use crate::calibrate::CalibratedMaterial;
        use crate::pdk0::build_adiabatic_inverter;

        let airebo = CalibratedMaterial::diamond_100_airebo_300k().unwrap();
        let mut spec = build_adiabatic_inverter(MaterialPreset::DiamondNm, true, 60.0);
        airebo.apply_to_circuit(&mut spec);
        // Zero thermal noise so GPU f32 and CPU f64 trajectories compare deterministically.
        if let Regime::Nanoscale { temp_k, .. } = &mut spec.regime {
            *temp_k = 0.0;
        }
        assert!(matches!(
            spec.steric_wall_law,
            crate::steric::StericWallLaw::AnharmonicCubic { .. }
        ));

        let mut cpu = SimWorld::new(spec.clone(), 2026).unwrap();
        cpu.set_trace_recording(0, 1);

        let mut gpu = match GpuSimWorld::new_headless(spec, 2026) {
            Ok(w) => w,
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };

        // Run to mid-cycle peak steric contact (u = 0.50 -> 10,000 steps at dt=0.003).
        let steps = (30.0 / cpu.dt_reduced()).round() as u64;
        cpu.step_n(steps);
        gpu.step_n(steps as u32);

        let gpu_states = gpu.readback_rod_states().unwrap();
        let gpu_ws = gpu.readback_world_state().unwrap();
        let mut max_dq = 0.0_f64;
        for (i, gs) in gpu_states.iter().enumerate() {
            let cq = cpu.rod_snapshot(i).unwrap().q;
            max_dq = max_dq.max((f64::from(gs.q) - cq).abs());
        }
        let cpu_u_steric = cpu.energy().u_steric;
        let gpu_u_steric = f64::from(gpu_ws.u_steric);
        assert!(
            cpu_u_steric > 1.0e-3,
            "expected active anharmonic steric contact at u=0.50, got u_steric={cpu_u_steric}"
        );
        assert!(
            max_dq < 5.0e-3,
            "AnharmonicCubic GPU vs CPU oracle max_dq={max_dq:.4e} >= 5e-3"
        );
        let rel_u = (gpu_u_steric - cpu_u_steric).abs() / cpu_u_steric.max(1.0e-6);
        assert!(
            rel_u < 5.0e-3,
            "AnharmonicCubic GPU vs CPU u_steric mismatch: gpu={gpu_u_steric:.5} cpu={cpu_u_steric:.5}"
        );
        eprintln!(
            "P4-A AnharmonicCubic GPU vs CPU oracle: max_dq={max_dq:.3e} stroke, gpu_u_steric={gpu_u_steric:.5}, cpu_u_steric={cpu_u_steric:.5} (rel={rel_u:.3e})"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn m2_gate_physical_cam_gpu_matches_cpu_f64_oracle_kinematic_flywheel_and_wedging() {
        // Case A: Kinematic 4-phase ShiftRegister4Bit with PhysicalCamLumped (Diamond + backlash).
        let mut kin_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        if let Regime::Nanoscale { temp_k, .. } = &mut kin_spec.regime {
            *temp_k = 0.0;
        }
        let mut cam_kin = CamFollowerSpec::diamond_default();
        cam_kin.backlash_strokes = 0.04;
        kin_spec.clock = kin_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(cam_kin));

        let mut gpu_kin = match GpuSimWorld::new_headless(kin_spec.clone(), 2026) {
            Ok(w) => w,
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };
        assert!(gpu_kin.is_physical_clock_train());

        let mut cpu_kin = SimWorld::new(kin_spec.clone(), 2026).unwrap();
        cpu_kin.set_trace_recording(0, 1);
        let kin_steps = (kin_spec.clock.period_reduced / kin_spec.dt_reduced).round() as u32;

        // Mid-push snapshot (`u = 0.12`): phase 0 Push cam is actively loaded against its follower
        // (outside the backlash deadband), so GPU and CPU bar coordinates must match tightly!
        let mid_steps = (kin_steps as f64 * 0.12).round() as u32;
        cpu_kin.step_n(u64::from(mid_steps));
        gpu_kin.step_n(mid_steps);
        let mid_cpu_bars = cpu_kin.clock_bar_displacements().unwrap();
        let mid_gpu_bars = gpu_kin
            .readback_world_state()
            .unwrap()
            .phase_bar_displacements();
        for p in 0..4 {
            assert!(
                (f64::from(mid_gpu_bars[p]) - f64::from(mid_cpu_bars[p])).abs() < 5.0e-3,
                "M2 active-push phase {p} bar mismatch: gpu={} cpu={}",
                mid_gpu_bars[p],
                mid_cpu_bars[p]
            );
        }

        // Complete the full cycle (`u = 1.0`, 50,000 steps).
        let rem_steps = kin_steps - mid_steps;
        cpu_kin.step_n(u64::from(rem_steps));
        gpu_kin.step_n(rem_steps);

        let gpu_qv = gpu_kin.readback_segment_qv().unwrap();
        let cpu_q = cpu_kin.segment_displacements();
        let mut max_dq = 0.0_f64;
        for (i, &(gq, _)) in gpu_qv.iter().enumerate() {
            assert_eq!(
                f64::from(gq) > 0.5,
                cpu_q[i] > 0.5,
                "M2 kinematic PhysicalCam logic mismatch at seg {i}: gpu={gq} cpu={}",
                cpu_q[i]
            );
            max_dq = max_dq.max((f64::from(gq) - cpu_q[i]).abs());
        }
        // At `u = 1.0`, idle Reset bars coast freely inside `[-half_gap, +half_gap]`; when an idle
        // Reset bar rests near `+half_gap` (`+0.02`), its unilateral spring (`q > 1 - b_reset`)
        // gently nudges a latched `q = 1` rod inside its detent well by up to `~half_gap`.
        let max_dq_tol = 0.5 * cam_kin.backlash_strokes + 5.0e-3;
        assert!(
            max_dq < max_dq_tol,
            "M2 kinematic PhysicalCam GPU vs CPU max_dq={max_dq:.4e} >= {max_dq_tol:.4e}"
        );
        let gpu_ws = gpu_kin.readback_world_state().unwrap();
        let gpu_e = gpu_ws.to_energy_telemetry();
        let cpu_e = cpu_kin.energy();
        let gpu_diag = gpu_ws.to_clock_train_diagnostics(true);
        let cpu_diag = cpu_kin.clock_train_diagnostics();
        let cam_diss_rel = (gpu_e.clock_train_dissipation - cpu_e.clock_train_dissipation).abs()
            / cpu_e.clock_train_dissipation.abs().max(1.0e-3);
        assert!(
            cam_diss_rel < 5.0e-2,
            "M2 kinematic cam_train_dissipation mismatch: gpu={:.5} cpu={:.5} (rel={cam_diss_rel:.3e})",
            gpu_e.clock_train_dissipation,
            cpu_e.clock_train_dissipation
        );
        assert_eq!(gpu_diag.wedge_steps, 0);
        assert!(
            (gpu_diag.peak_skew_strokes - cpu_diag.peak_skew_strokes).abs() < 1.0e-2,
            "M2 peak skew mismatch: gpu={:.4} cpu={:.4}",
            gpu_diag.peak_skew_strokes,
            cpu_diag.peak_skew_strokes
        );
        // At `u = 1.0`, idle bars coast freely inside the `[-half_gap, +half_gap]` backlash deadband,
        // so both CPU and GPU bars remain bounded within the deadband width (`backlash_strokes`).
        let cpu_bars = cpu_kin.clock_bar_displacements().unwrap();
        let gpu_bars = gpu_ws.phase_bar_displacements();
        for p in 0..4 {
            assert!(
                (f64::from(gpu_bars[p]) - f64::from(cpu_bars[p])).abs()
                    <= cam_kin.backlash_strokes + 1.0e-3,
                "M2 end-of-cycle phase {p} bar outside deadband tolerance: gpu={} cpu={}",
                gpu_bars[p],
                cpu_bars[p]
            );
        }
        eprintln!(
            "M2 GPU PhysicalCam (kinematic): {kin_steps} steps, max_dq={max_dq:.3e}, cam_diss={:.4} (cpu {:.4}), peak_skew={:.4} (cpu {:.4}), residual={:.3e}",
            gpu_e.clock_train_dissipation,
            cpu_e.clock_train_dissipation,
            gpu_diag.peak_skew_strokes,
            cpu_diag.peak_skew_strokes,
            gpu_e.first_law_residual()
        );

        // Case B: Coupled ResonantFlywheel + PhysicalCamLumped on 8-phase ReversiblePipelined ring.
        let mut fw_spec = build_reversible_pipelined_ring(
            MaterialPreset::DiamondNm,
            &[true, false, true, true, false, true],
            240.0,
            true,
        );
        if let Regime::Nanoscale { temp_k, .. } = &mut fw_spec.regime {
            *temp_k = 0.0;
        }
        let cam_fw = CamFollowerSpec::diamond_default();
        fw_spec.clock = fw_spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                fw_spec.scale,
                1.0e6,
                1.0e6,
                240.0,
                200.0,
            ))
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(cam_fw));

        let mut cpu_fw = SimWorld::new(fw_spec.clone(), 2026).unwrap();
        cpu_fw.set_trace_recording(0, 1);
        let mut gpu_fw = GpuSimWorld::new_headless(fw_spec.clone(), 2026).unwrap();
        let fw_steps = (fw_spec.clock.period_reduced / fw_spec.dt_reduced).round() as u32;
        cpu_fw.step_n(u64::from(fw_steps));
        gpu_fw.step_n(fw_steps);

        let gpu_fw_ws = gpu_fw.readback_world_state().unwrap();
        let gpu_fw_e = gpu_fw_ws.to_energy_telemetry();
        let cpu_fw_e = cpu_fw.energy();
        let (_, cpu_omega) = cpu_fw.flywheel_state().unwrap();
        let (_, gpu_omega, _, _) = gpu_fw_ws.flywheel_tuple();
        let rel_omega = (gpu_omega - cpu_omega).abs() / cpu_omega.abs().max(1e-9);
        assert!(
            rel_omega < 1.0e-3,
            "M2 coupled flywheel + PhysicalCam omega mismatch: gpu={gpu_omega:.6} cpu={cpu_omega:.6} (rel={rel_omega:.3e})"
        );
        let fw_cam_rel = (gpu_fw_e.clock_train_dissipation - cpu_fw_e.clock_train_dissipation)
            .abs()
            / cpu_fw_e.clock_train_dissipation.abs().max(1.0e-2);
        assert!(
            fw_cam_rel < 5.0e-2,
            "M2 coupled flywheel cam_train_dissipation mismatch: gpu={:.5} cpu={:.5} (rel={fw_cam_rel:.3e})",
            gpu_fw_e.clock_train_dissipation,
            cpu_fw_e.clock_train_dissipation
        );
        eprintln!(
            "M2 GPU PhysicalCam (coupled flywheel): {fw_steps} steps, rel_domega={rel_omega:.3e}, cam_diss={:.4} (cpu {:.4}), recycled={:.2}%, residual={:.3e}",
            gpu_fw_e.clock_train_dissipation,
            cpu_fw_e.clock_train_dissipation,
            gpu_fw_e.net_energy_recycled_fraction() * 100.0,
            gpu_fw_e.first_law_residual()
        );

        // Case C: Steep low-R0 Polymer cam self-locks & flags wedging on GPU while R0=2.50 runs cleanly.
        let mut wedge_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::PolymerMm);
        let mut steep_cam = CamFollowerSpec::polymer_pla_default();
        steep_cam.base_radius_strokes = 0.22;
        wedge_spec.clock = wedge_spec
            .clock
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(steep_cam));
        let mut gpu_wedge = GpuSimWorld::new_headless(wedge_spec.clone(), 2026).unwrap();
        let w_steps = (wedge_spec.clock.period_reduced / wedge_spec.dt_reduced).round() as u32;
        gpu_wedge.step_n(w_steps);
        let w_diag = gpu_wedge
            .readback_world_state()
            .unwrap()
            .to_clock_train_diagnostics(true);
        assert!(
            w_diag.wedge_steps > 0 && w_diag.worst_wedge.is_some() && w_diag.wedged_phase_mask != 0,
            "expected steep R0=0.22 Polymer cam to wedge on GPU, got {w_diag:?}"
        );

        // Case D: Live zero-rebuild `set_clock_train_mode` upgrade from IdealSpring -> safe PhysicalCam -> IdealSpring.
        let mut safe_cam = CamFollowerSpec::polymer_pla_default();
        safe_cam.base_radius_strokes = 2.50;
        assert!(gpu_wedge.set_clock_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(safe_cam)));
        gpu_wedge.step_n(w_steps / 2);
        let safe_diag = gpu_wedge
            .readback_world_state()
            .unwrap()
            .to_clock_train_diagnostics(true);
        assert_eq!(
            safe_diag.wedge_steps, 0,
            "expected live R0=2.50 cam update to clear wedging, got {safe_diag:?}"
        );
        assert!(gpu_wedge.set_clock_train_mode(ClockTrainPhysicsMode::IdealSpring));
        assert!(!gpu_wedge.is_physical_clock_train());

        // Case E: High-speed (`|bar.v| > 0.9`, `speed / v_reg > 45`) multi-workgroup (`wg = 16`,
        // `scale > 1.0`) PhysicalCam + Flywheel parity against the f64 CPU oracle. Guards against
        // fast-math `tanh(x)` overflow (`exp(2x)` -> NaN on Apple Metal for `x > 44.36`), which
        // previously zeroed bar velocity mid-swing and inflated cam dissipation by 4.7x.
        let hs_lanes: Vec<bool> = (0..256).map(|i| (i % 3) != 0).collect();
        let mut hs_spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &hs_lanes, 48.0, true);
        if let Regime::Nanoscale { temp_k, .. } = &mut hs_spec.regime {
            *temp_k = 0.0;
        }
        hs_spec.dt_reduced = 0.004;
        hs_spec.clock = hs_spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                hs_spec.scale,
                1.0e9,
                1.0e6,
                48.0,
                2.0e5,
            ))
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(
                CamFollowerSpec::diamond_default(),
            ));
        let mut cpu_hs = SimWorld::new(hs_spec.clone(), 2026).unwrap();
        cpu_hs.set_trace_recording(0, 1);
        cpu_hs.step_n(500);
        let mut gpu_hs = GpuSimWorld::new_headless(hs_spec, 2026).unwrap();
        gpu_hs.step_n(500);

        let hs_ws = gpu_hs.readback_world_state().unwrap();
        let hs_gpu_diag = hs_ws.to_clock_train_diagnostics(true);
        let hs_cpu_diag = cpu_hs.clock_train_diagnostics();
        let hs_cpu_bars = cpu_hs.clock_bar_displacements().unwrap();
        let hs_gpu_bars = hs_ws.phase_bar_displacements();
        for p in 0..8 {
            assert!(
                (f64::from(hs_gpu_bars[p]) - f64::from(hs_cpu_bars[p])).abs() < 1.0e-3,
                "M2 high-speed bar {p} mismatch: gpu={} cpu={}",
                hs_gpu_bars[p],
                hs_cpu_bars[p]
            );
        }
        assert!(
            (hs_gpu_diag.peak_skew_strokes - hs_cpu_diag.peak_skew_strokes).abs() < 1.0e-3,
            "M2 high-speed peak_skew mismatch: gpu={:.6} cpu={:.6}",
            hs_gpu_diag.peak_skew_strokes,
            hs_cpu_diag.peak_skew_strokes
        );
        let hs_cpu_diss = cpu_hs.energy().clock_train_dissipation;
        let hs_gpu_diss = f64::from(hs_ws.clock_train_dissipation);
        let hs_diss_rel = (hs_gpu_diss - hs_cpu_diss).abs() / hs_cpu_diss.abs().max(1.0e-3);
        assert!(
            hs_diss_rel < 5.0e-3,
            "M2 high-speed cam_train_dissipation mismatch: gpu={hs_gpu_diss:.5} cpu={hs_cpu_diss:.5} (rel={hs_diss_rel:.3e})"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn m2_gate_100k_rod_physical_cam_gpu_fabric_throughput_and_stability() {
        // 6,400 parallel 8-stage dual-rail reversible lanes = 102,400 rods, 102,400 interlocks,
        // driven by coupled Q = 1e6 ResonantFlywheel + Level-2 PhysicalCamLumped on GPU!
        let lanes: Vec<bool> = (0..6_400).map(|i| (i % 3) != 0).collect();
        let mut spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, 48.0, true);
        spec.dt_reduced = 0.004;
        spec.clock = spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                spec.scale, 1.0e9, 1.0e6, 48.0, 2.0e5,
            ))
            .with_train_mode(ClockTrainPhysicsMode::PhysicalCamLumped(
                CamFollowerSpec::diamond_default(),
            ));
        assert_eq!(spec.rods.len(), 102_400);

        let mut gpu = match GpuSimWorld::new_headless(spec, 2026) {
            Ok(w) => w,
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };
        assert!(gpu.is_resonant_flywheel());
        assert!(gpu.is_physical_clock_train());

        // 500 steps at dt=0.004, period=48 -> u = 0.0417 (well past backlash deadband and squarely
        // into active φ0 steric interlock contact across all 6,400 dual-rail lanes).
        let t0 = std::time::Instant::now();
        gpu.step_n(500);
        let ws = gpu.readback_world_state().unwrap();
        let elapsed = t0.elapsed();
        let states = gpu.readback_rod_states().unwrap();
        assert_eq!(states.len(), 102_400);

        for (i, st) in states.iter().enumerate() {
            assert!(
                st.q.is_finite() && st.q > -0.35 && st.q < 1.35,
                "100k PhysicalCam GPU rod {i} out of bounds: q={}",
                st.q
            );
        }
        let diag = ws.to_clock_train_diagnostics(true);
        assert!(ws.fw_omega.is_finite() && ws.fw_omega > 0.0);
        assert!(
            ws.active_contacts > 1_000,
            "contacts={}",
            ws.active_contacts
        );
        // True f64 CPU oracle gives cam_diss ~= 87.6 (4.7x lower than the old Metal tanh-NaN bug).
        assert!(
            ws.clock_train_dissipation.is_finite()
                && ws.clock_train_dissipation > 10.0
                && ws.clock_train_dissipation < 200.0,
            "unexpected cam-train friction on 100k fabric: {}",
            ws.clock_train_dissipation
        );
        assert_eq!(diag.wedge_steps, 0);
        // With `k_cam / sum_k = 3.0` on a 50%-blocked dual-rail fabric initialized at unloaded
        // `b(0) = 1.0`, analytical undamped step-response overshoot is `~0.2625` strokes (matching
        // both the f64 CPU oracle and Vulkan/Metal GPU).
        assert!(
            diag.peak_skew_strokes.is_finite()
                && diag.peak_skew_strokes > 0.05
                && diag.peak_skew_strokes < 0.30,
            "unexpected clock bar skew on 100k fabric: {}",
            diag.peak_skew_strokes
        );
        eprintln!(
            "M2 102,400-rod PhysicalCam + Flywheel GPU compute: 500 steps in {:.3}s ({:.1} M rod-steps/s), contacts={}, peak_skew={:.4}, cam_diss={:.3e}, omega={:.5}",
            elapsed.as_secs_f64(),
            (102_400.0 * 500.0) / elapsed.as_secs_f64() / 1.0e6,
            ws.active_contacts,
            diag.peak_skew_strokes,
            ws.clock_train_dissipation,
            ws.fw_omega
        );
    }
}
