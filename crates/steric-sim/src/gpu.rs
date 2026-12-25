//! WGSL GPU compute physics backend (`100k-1M+` rods) for `steric-sim` (Phase 2 P4).
//!
//! Uploads static CSR interlock adjacency, per-segment drive lists, and rod parameters once per
//! circuit load, then runs B-A1-O-A2-B Langevin + zero-scatter CSR steric SDF gather in `wgpu 31`
//! compute shaders (`@workgroup_size(256)`). A final lightweight compute pass writes directly into
//! the shared [`GpuRodRenderState`] storage buffer consumed by `steric-app`'s CAD vertex shader —
//! eliminating per-frame CPU→GPU rod state uploads completely.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::clock::{ClockChannel, ClockSchedule};
use crate::model::{CircuitSpec, DriveKind, MotionKind, Regime};
use crate::solver::{SimError, SimWorld};

/// WGSL compute shader source (`physics.wgsl`).
pub const PHYSICS_WGSL: &str = include_str!("physics.wgsl");

/// Maximum substeps encoded in one dynamic-offset GPU batch (auto-chunked if larger).
const MAX_BATCH_STEPS: usize = 64;
/// WebGPU minimum uniform buffer dynamic offset alignment in bytes.
const UNIFORM_STRIDE: usize = 256;
/// Maximum workgroups per X dimension in WebGPU (`65535 * 256 = 16,776,960` threads per row).
const MAX_WORKGROUPS_X: u32 = 65_535;
/// Compute workgroup size matching `@workgroup_size(256, 1, 1)` in `physics.wgsl`.
const WORKGROUP_SIZE: u32 = 256;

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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct SimUniforms {
    seg_count: u32,
    rod_count: u32,
    dt: f32,
    half_dt: f32,
    temp_enabled: u32,
    step_seed: u32,
    step_idx: u32,
    max_phases: u32,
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
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuCsrInterlock {
    other_seg: u32,
    is_rod_a: u32,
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
    meta: u32,
    const_goal: f32,
    stiffness: f32,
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

/// WGSL GPU compute simulator executing BAOAB + zero-scatter CSR steric physics directly on a
/// `wgpu 31` device (shared with `steric-app` or standalone headless).
pub struct GpuSimWorld {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    spec: CircuitSpec,
    clock: ClockSchedule,
    dt: f64,
    time: f64,
    step_count: u64,
    seed: u64,
    temp_enabled: bool,
    seg_count: u32,
    rod_count: u32,
    csr_len: usize,

    part1_pipeline: wgpu::ComputePipeline,
    part2_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,

    uniform_ring_buf: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    seg_state_buf: wgpu::Buffer,
    clock_buf: wgpu::Buffer,
    rod_render_buf: wgpu::Buffer,

    uniform_scratch: Vec<u8>,
    clock_scratch: Vec<[f32; 4]>,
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
    /// (zero-copy integration with `steric-app`'s `CadRenderer`).
    ///
    /// # Errors
    /// Returns [`GpuSimError::Sim`] if `spec` fails physical validation.
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        spec: CircuitSpec,
        seed: u64,
    ) -> Result<Self, GpuSimError> {
        // Validate & compile initial conservative forces via the f64 reference model so GPU
        // step 0 starts at exact bit-consistent initial forces.
        let mut cpu_init = SimWorld::new(spec.clone(), seed)?;
        cpu_init.set_trace_recording(0, 1);

        let scale = spec.scale;
        let dt = spec.dt_reduced;
        let rod_count = spec.rods.len();

        // 1. Compile segments, rod metadata, and per-segment parameters.
        let mut rod_meta_vec: Vec<GpuRodMeta> = Vec::with_capacity(rod_count);
        let mut seg_params_vec: Vec<GpuSegParams> = Vec::new();
        let mut seg_start_per_rod: Vec<usize> = Vec::with_capacity(rod_count);

        let (temp_enabled, drag_red, kt_red) = match spec.regime {
            Regime::Nanoscale { temp_k, drag_kgps } => (
                temp_k > 0.0,
                scale.damping_to_reduced(drag_kgps).max(0.0),
                if temp_k > 0.0 {
                    scale.kt_reduced(temp_k)
                } else {
                    0.0
                },
            ),
            Regime::Macro {
                viscous_drag_kgps, ..
            } => (
                false,
                scale.damping_to_reduced(viscous_drag_kgps).max(0.0),
                0.0,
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
                (-gamma_seg * dt / m_seg).exp()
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

        // 2. Build CSR-sorted per-segment clock drives.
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
                DriveKind::ConstantTarget => 3,
            };
            let meta = ((d.phase as u32) & 0xffff) | (ch_bits << 16) | (kind_bits << 20);
            seg_drives_vec[pos] = GpuSegDrive {
                meta,
                const_goal: d.constant_target as f32,
                stiffness: scale.stiffness_to_reduced(d.stiffness_npm) as f32,
                _pad: 0.0,
            };
            drv_cursor[seg] += 1;
        }

        // 3. Build zero-scatter CSR steric interlock adjacency list.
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
        for il in &spec.interlocks {
            let sa = seg_start_per_rod[il.rod_a] + il.seg_a;
            let sb = seg_start_per_rod[il.rod_b] + il.seg_b;
            let k_red = scale.stiffness_to_reduced(il.stiffness_npm) as f32;
            let pa = csr_cursor[sa];
            csr_vec[pa] = GpuCsrInterlock {
                other_seg: sb as u32,
                is_rod_a: 1,
                bevel_radius: il.bevel_radius as f32,
                stiffness: k_red,
                a_lo: il.a_range[0] as f32,
                a_hi: il.a_range[1] as f32,
                b_lo: il.b_range[0] as f32,
                b_hi: il.b_range[1] as f32,
            };
            csr_cursor[sa] += 1;

            let pb = csr_cursor[sb];
            csr_vec[pb] = GpuCsrInterlock {
                other_seg: sa as u32,
                is_rod_a: 0,
                bevel_radius: il.bevel_radius as f32,
                stiffness: k_red,
                a_lo: il.a_range[0] as f32,
                a_hi: il.a_range[1] as f32,
                b_lo: il.b_range[0] as f32,
                b_hi: il.b_range[1] as f32,
            };
            csr_cursor[sb] += 1;
        }

        // 4. Seed initial segment states `(q, v, f_cons)` from the validated CPU initial state.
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
                _pad0: 0,
                _pad1: 0,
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

        // 5. Allocate GPU buffers.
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

        let uniform_ring_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_uniform_ring"),
            size: (MAX_BATCH_STEPS * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let clock_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_gpu_clock_table"),
            size: (MAX_BATCH_STEPS * 64 * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 6. Compile WGSL compute pipelines.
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
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<SimUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                ro_storage_entry(1),
                rw_storage_entry(2),
                ro_storage_entry(3),
                ro_storage_entry(4),
                ro_storage_entry(5),
                ro_storage_entry(6),
                rw_storage_entry(7),
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("steric_gpu_physics_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_ring_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<SimUniforms>() as u64),
                    }),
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
                    resource: clock_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: rod_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: rod_render_buf.as_entire_binding(),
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
        let part2_pipeline = make_cp("steric_gpu_baoab_part2", "step_baoab_part2");
        let render_pipeline = make_cp("steric_gpu_update_rod_render", "update_rod_render_states");

        let clock = spec.clock;
        Ok(Self {
            device,
            queue,
            spec,
            clock,
            dt,
            time: 0.0,
            step_count: 0,
            seed,
            temp_enabled,
            seg_count: total_segs as u32,
            rod_count: rod_count as u32,
            csr_len,
            part1_pipeline,
            part2_pipeline,
            render_pipeline,
            bind_group,
            uniform_ring_buf,
            #[cfg(not(target_arch = "wasm32"))]
            seg_state_buf,
            clock_buf,
            rod_render_buf,
            uniform_scratch: vec![0_u8; MAX_BATCH_STEPS * UNIFORM_STRIDE],
            clock_scratch: vec![[0.0_f32; 4]; MAX_BATCH_STEPS * 64],
        })
    }

    /// Underlying circuit specification.
    #[must_use]
    pub const fn spec(&self) -> &CircuitSpec {
        &self.spec
    }

    /// Current reduced simulation time `t`.
    #[must_use]
    pub const fn time_reduced(&self) -> f64 {
        self.time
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

    /// Current clock phase angle in degrees `[0, 360)`.
    #[must_use]
    pub fn current_phase_degrees(&self) -> f64 {
        self.clock.cycle_fraction(self.time) * 360.0
    }

    /// Shared GPU storage buffer containing per-rod [`GpuRodRenderState`] structs.
    ///
    /// Bind directly into `steric-app`'s CAD vertex shader (`@group(0) @binding(1)`) for
    /// zero-copy GPU simulation + 3D rendering with zero CPU→GPU upload per frame.
    #[must_use]
    pub const fn rod_render_buffer(&self) -> &wgpu::Buffer {
        &self.rod_render_buf
    }

    /// Advances the GPU simulation by `steps` BAOAB integration steps (auto-chunked into batches
    /// of up to 64 substeps per submission).
    pub fn step_n(&mut self, mut steps: u32) {
        while steps > 0 {
            let chunk = steps.min(MAX_BATCH_STEPS as u32);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("steric_gpu_sim_encoder"),
                });
            self.encode_batch(&mut encoder, chunk);
            self.queue.submit(Some(encoder.finish()));
            steps -= chunk;
        }
    }

    /// Encodes up to `64` BAOAB compute substeps + a single final `update_rod_render_states` pass
    /// into an existing `CommandEncoder` (allowing zero-stall compute→render chaining in `steric-app`).
    pub fn encode_batch(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        let count = (steps as usize).min(MAX_BATCH_STEPS);
        if count == 0 || self.seg_count == 0 {
            return;
        }

        let np = self.clock.num_phases().min(64);
        for s in 0..count {
            let t_next = self.time + self.dt;
            let u_next = self.clock.cycle_fraction(t_next);
            let row_base = s * 64;
            for p in 0..np {
                let v0 = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::Main, u_next)
                    .0 as f32;
                let v1 = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::Push, u_next)
                    .0 as f32;
                let v2 = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::Reset, u_next)
                    .0 as f32;
                let v3 = self
                    .clock
                    .value_and_deriv_at_cycle_fraction(p, ClockChannel::DetentGate, u_next)
                    .0 as f32;
                self.clock_scratch[row_base + p] = [v0, v1, v2, v3];
            }

            let step_seed = ((self.seed as u32).wrapping_mul(1_664_525))
                ^ ((self.step_count as u32).wrapping_mul(22_695_477));
            let uni = SimUniforms {
                seg_count: self.seg_count,
                rod_count: self.rod_count,
                dt: self.dt as f32,
                half_dt: (0.5 * self.dt) as f32,
                temp_enabled: u32::from(self.temp_enabled),
                step_seed,
                step_idx: s as u32,
                max_phases: np as u32,
            };
            let bytes = bytemuck::bytes_of(&uni);
            let off = s * UNIFORM_STRIDE;
            self.uniform_scratch[off..(off + bytes.len())].copy_from_slice(bytes);

            self.time = t_next;
            self.step_count += 1;
        }

        self.queue.write_buffer(
            &self.uniform_ring_buf,
            0,
            &self.uniform_scratch[..(count * UNIFORM_STRIDE)],
        );
        self.queue.write_buffer(
            &self.clock_buf,
            0,
            bytemuck::cast_slice(&self.clock_scratch[..(count * 64)]),
        );

        let (seg_gx, seg_gy) = dispatch_2d(self.seg_count);
        let (rod_gx, rod_gy) = dispatch_2d(self.rod_count);

        for s in 0..count {
            let dyn_off = (s * UNIFORM_STRIDE) as u32;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("steric_gpu_baoab_part1_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.part1_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[dyn_off]);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("steric_gpu_baoab_part2_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.part2_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[dyn_off]);
                pass.dispatch_workgroups(seg_gx, seg_gy, 1);
            }
        }

        let last_off = ((count - 1) * UNIFORM_STRIDE) as u32;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("steric_gpu_rod_render_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[last_off]);
            pass.dispatch_workgroups(rod_gx, rod_gy, 1);
        }
    }

    /// Reads back all per-rod [`GpuRodRenderState`] structs from GPU to CPU (for verification,
    /// benchmarks, and headless telemetry; not used in the hot render loop).
    ///
    /// # Errors
    /// Returns [`GpuSimError::Readback`] if the staging buffer mapping fails.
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
    /// Returns [`GpuSimError::Readback`] if the staging buffer mapping fails.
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
    fn gpu_compute_matches_cpu_f64_oracle_across_full_clock_cycle() {
        let mut specs = vec![
            build_preset_circuit(PresetCircuit::AdiabaticInverter, MaterialPreset::DiamondNm),
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm),
            build_reversible_pipelined_ring(
                MaterialPreset::DiamondNm,
                &[true, false, true, true],
                240.0,
                true,
            ),
        ];

        // Deterministic T = 0 K oracle comparison (preserve each circuit's own damping, zero thermal noise).
        for spec in &mut specs {
            if let Regime::Nanoscale { temp_k, .. } = &mut spec.regime {
                *temp_k = 0.0;
            }
        }

        // Probe adapter once so headless CI runners without a GPU skip gracefully instead of failing.
        let mut first_gpu = match GpuSimWorld::new_headless(specs[0].clone(), 2026) {
            Ok(w) => Some(w),
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };

        for (idx, spec) in specs.into_iter().enumerate() {
            let steps = (spec.clock.period_reduced / spec.dt_reduced).round() as u32;
            let mut cpu = SimWorld::new(spec.clone(), 2026).unwrap();
            cpu.set_trace_recording(0, 1);
            let mut gpu = if let Some(w) = first_gpu.take() {
                w
            } else {
                GpuSimWorld::new_headless(spec.clone(), 2026).unwrap()
            };

            cpu.step_n(u64::from(steps));
            gpu.step_n(steps);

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
                max_dq = max_dq.max((f64::from(gq) - cpu_q[i]).abs());
                max_dv = max_dv.max((f64::from(gv) - cpu_v[i]).abs());
            }
            assert!(
                max_dq < 5.0e-3,
                "circuit {idx} ({}) GPU vs f64 CPU max_dq = {max_dq:.6} >= 5e-3 (max_dv={max_dv:.6})",
                spec.name
            );
            eprintln!(
                "GPU vs f64 CPU oracle [{}]: {steps} steps, max_dq = {max_dq:.3e} stroke, max_dv = {max_dv:.3e}",
                spec.name
            );

            // Also verify shared `GpuRodRenderState` reduction matches `SimWorld::rod_snapshot`.
            let rod_states = gpu.readback_rod_states().unwrap();
            assert_eq!(rod_states.len(), spec.rods.len());
            for (r, rs) in rod_states.iter().enumerate() {
                let snap = cpu.rod_snapshot(r).unwrap();
                assert!(
                    (f64::from(rs.q) - snap.q).abs() < 5.0e-3,
                    "rod {r} render q mismatch: gpu={} cpu={}",
                    rs.q,
                    snap.q
                );
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn p4_gate_100k_rod_reversible_fabric_simulates_on_gpu() {
        // 6,250 parallel 8-stage dual-rail reversible lanes = 100,000 rods, 100,000 steric interlocks!
        let lanes: Vec<bool> = (0..6_250).map(|i| (i % 3) != 0).collect();
        let spec = build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, 240.0, true);
        assert_eq!(spec.rods.len(), 100_000);
        assert_eq!(spec.interlocks.len(), 100_000);

        let mut gpu = match GpuSimWorld::new_headless(spec, 2026) {
            Ok(w) => w,
            Err(GpuSimError::NoAdapter) => return,
            Err(err) => panic!("unexpected GPU init error: {err}"),
        };
        assert_eq!(gpu.rod_count(), 100_000);
        assert_eq!(gpu.csr_adjacency_len(), 200_000);

        let t0 = std::time::Instant::now();
        gpu.step_n(200);
        let states = gpu.readback_rod_states().unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(states.len(), 100_000);

        // Verify all 100,000 rods remain strictly finite and well within physical stroke bounds.
        let mut active_high = 0usize;
        for (i, st) in states.iter().enumerate() {
            assert!(
                st.q.is_finite() && st.q > -0.25 && st.q < 1.25,
                "rod {i} out of bounds: q={}",
                st.q
            );
            if st.q > 0.75 {
                active_high += 1;
            }
        }
        assert!(
            active_high > 10_000,
            "expected live dual-rail logic waves across 100k rods, got active_high={active_high}"
        );
        eprintln!(
            "P4 100k-rod GPU compute: 200 steps in {:.3}s ({:.1} M rod-steps/s), active_high={active_high}",
            elapsed.as_secs_f64(),
            (100_000.0 * 200.0) / elapsed.as_secs_f64() / 1.0e6
        );
    }
}
