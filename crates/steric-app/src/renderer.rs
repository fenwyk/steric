//! Custom instanced `wgpu 31` 3D CAD renderer for `steric-app`.
//!
//! Renders chamfered rods, moving knobs, cutaway guide rails, and active steric contact glyphs
//! into a shared-device `foreign_viewport` texture with zero CPU readback, plus an on-demand
//! `R32Uint` GPU ID-picking pass.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use steric_sim::{Axis, CircuitSpec, MotionKind, RodRole, SimWorld, TraceFrame};

use crate::camera::{OrbitCamera, circuit_bounds};
use crate::mesh::{MeshData, MeshVertex, build_chamfered_box, build_cylinder, build_octahedron};

const SHADER_WGSL: &str = include_str!("shaders.wgsl");

/// Visualization color mapping mode for the 3D CAD viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// Logic level (cool slate `0` -> emerald `1`, amber transition, brass knobs).
    Logic = 0,
    /// Multi-phase clock domain palette (`phi0..phi3`).
    Phase = 1,
    /// Active steric contact stress heatmap.
    Stress = 2,
    /// Instantaneous dissipation rate heatmap.
    Heat = 3,
}

impl ColorMode {
    /// Converts a segmented-control index into a [`ColorMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Phase,
            2 => Self::Stress,
            3 => Self::Heat,
            _ => Self::Logic,
        }
    }
}

/// Per-frame rendering parameters passed from the UI workbench.
#[derive(Debug, Clone, Copy)]
pub struct ViewSettings {
    /// Active shading/diagnostic mode.
    pub color_mode: ColorMode,
    /// Currently selected rod index (for rim highlight).
    pub selected_rod: Option<usize>,
    /// Guide rail opacity (`0.0` = hidden, `0.24` = subtle X-ray, `0.65` = solid-ish).
    pub guide_alpha: f32,
    /// Normalized Z-slice lower bound `[0.0, 0.95]` (enables Forward vs. Mirror tier isolation).
    pub slice_z_min: f32,
    /// Normalized Z-slice upper bound `[0.05, 1.0]` across circuit Z extent.
    pub slice_z: f32,
    /// Normalized X-slice upper bound `[0.0, 1.0]` across circuit X extent.
    pub slice_x: f32,
    /// Normalized Y-slice upper bound `[0.0, 1.0]` across circuit Y extent.
    pub slice_y: f32,
    /// Dark vs. light viewport backdrop and guide tint.
    pub is_dark: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            color_mode: ColorMode::Logic,
            selected_rod: Some(0),
            guide_alpha: 0.22,
            slice_z_min: 0.0,
            slice_z: 1.0,
            slice_x: 1.0,
            slice_y: 1.0,
            is_dark: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    params: [f32; 4],
    light_dir: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RodGpuState {
    q: f32,
    steric_force: f32,
    diss_rate: f32,
    angle_start: f32,
    pivot_x: f32,
    pivot_y: f32,
    pivot_z: f32,
    angle_sweep: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BoxInstance {
    base_center: [f32; 3],
    size: [f32; 3],
    meta: u32,
    rod_id: u32,
    extra: f32,
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, data: &MeshData) -> Self {
        let vb_bytes = bytemuck::cast_slice(&data.vertices);
        let ib_bytes = bytemuck::cast_slice(&data.indices);

        let vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: vb_bytes.len().max(4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&vb, 0, vb_bytes);

        let ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: ib_bytes.len().max(4) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ib, 0, ib_bytes);

        Self {
            vb,
            ib,
            index_count: data.indices.len() as u32,
        }
    }
}

/// Shared-device `wgpu 31` renderer producing a `foreign_viewport` texture for `lumina-ui`.
pub struct StericRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    color_format: wgpu::TextureFormat,

    width: u32,
    height: u32,
    _color_tex: wgpu::Texture,
    color_view: Arc<wgpu::TextureView>,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    #[cfg(not(target_arch = "wasm32"))]
    pick_tex: wgpu::Texture,
    #[cfg(not(target_arch = "wasm32"))]
    pick_view: wgpu::TextureView,
    #[cfg(not(target_arch = "wasm32"))]
    pick_readback: wgpu::Buffer,

    cad_pipeline: wgpu::RenderPipeline,
    guide_pipeline: wgpu::RenderPipeline,
    contact_pipeline: wgpu::RenderPipeline,
    #[cfg(not(target_arch = "wasm32"))]
    pick_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,

    uniform_buf: wgpu::Buffer,
    rod_state_buf: wgpu::Buffer,
    rod_state_cap: usize,

    box_mesh: GpuMesh,
    cyl_mesh: GpuMesh,
    octa_mesh: GpuMesh,

    opaque_instances: wgpu::Buffer,
    opaque_count: u32,
    pin_instances: wgpu::Buffer,
    pin_count: u32,
    guide_instances: wgpu::Buffer,
    guide_count: u32,
    contact_instances: wgpu::Buffer,
    contact_cap: usize,
    contact_count: u32,
    rod_states_scratch: Vec<RodGpuState>,
    contact_scratch: Vec<BoxInstance>,

    bounds_min: Vec3,
    bounds_max: Vec3,

    /// Interactive CAD orbit camera.
    pub camera: OrbitCamera,
}

impl StericRenderer {
    /// Creates a new renderer bound to `lumina-ui`'s shared `wgpu::Device` and `Queue`.
    #[must_use]
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
        spec: &CircuitSpec,
    ) -> Self {
        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let width = width.max(1);
        let height = height.max(1);

        let (color_tex, color_view) = alloc_color_target(&device, width, height, color_format);
        let (depth_tex, depth_view) = alloc_depth_target(&device, width, height);
        #[cfg(not(target_arch = "wasm32"))]
        let (pick_tex, pick_view) = alloc_pick_target(&device, width, height);

        #[cfg(not(target_arch = "wasm32"))]
        let pick_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_pick_readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("steric_cad_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("steric_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("steric_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let vertex_layouts = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<MeshVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    },
                ],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<BoxInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 24,
                        shader_location: 4,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 28,
                        shader_location: 5,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 32,
                        shader_location: 6,
                    },
                ],
            }),
        ];

        let make_depth = |write: bool| {
            Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(write),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };

        let cad_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("steric_cad_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_layouts,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cad"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: make_depth(true),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let guide_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("steric_guide_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_layouts,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_guide"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: make_depth(false),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let contact_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("steric_contact_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_layouts,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_contact"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: make_depth(false),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        #[cfg(not(target_arch = "wasm32"))]
        let pick_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("steric_pick_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_layouts,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_pick"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: make_depth(true),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let rod_state_cap = spec.rods.len().max(64);
        let rod_state_buf = create_rod_state_buf(&device, rod_state_cap);
        let bind_group =
            create_bind_group(&device, &bind_group_layout, &uniform_buf, &rod_state_buf);

        let box_mesh =
            GpuMesh::upload(&device, &queue, "chamfered_box", &build_chamfered_box(0.08));
        let cyl_mesh = GpuMesh::upload(&device, &queue, "pivot_cyl", &build_cylinder(18));
        let octa_mesh = GpuMesh::upload(&device, &queue, "contact_octa", &build_octahedron());

        let contact_cap = 128;
        let contact_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_contacts"),
            size: (contact_cap * std::mem::size_of::<BoxInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_inst"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_guide = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_guide"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_pin = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_pin"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut renderer = Self {
            device,
            queue,
            color_format,
            width,
            height,
            _color_tex: color_tex,
            color_view,
            _depth_tex: depth_tex,
            depth_view,
            #[cfg(not(target_arch = "wasm32"))]
            pick_tex,
            #[cfg(not(target_arch = "wasm32"))]
            pick_view,
            #[cfg(not(target_arch = "wasm32"))]
            pick_readback,
            cad_pipeline,
            guide_pipeline,
            contact_pipeline,
            #[cfg(not(target_arch = "wasm32"))]
            pick_pipeline,
            bind_group_layout,
            bind_group,
            uniform_buf,
            rod_state_buf,
            rod_state_cap,
            box_mesh,
            cyl_mesh,
            octa_mesh,
            opaque_instances: dummy_buf,
            opaque_count: 0,
            pin_instances: dummy_pin,
            pin_count: 0,
            guide_instances: dummy_guide,
            guide_count: 0,
            contact_instances,
            contact_cap,
            contact_count: 0,
            rod_states_scratch: Vec::with_capacity(64),
            contact_scratch: Vec::with_capacity(64),
            bounds_min: Vec3::splat(-4.0),
            bounds_max: Vec3::splat(4.0),
            camera: OrbitCamera::frame_circuit(spec),
        };
        renderer.load_circuit(spec, true);
        renderer
    }

    /// Returns the `Arc<wgpu::TextureView>` registered with `lumina-ui`'s `foreign_viewport`.
    #[must_use]
    pub fn color_view(&self) -> Arc<wgpu::TextureView> {
        Arc::clone(&self.color_view)
    }

    /// Reallocates offscreen color, depth, and picking textures on viewport resize.
    pub fn resize(&mut self, width: u32, height: u32) -> Arc<wgpu::TextureView> {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return Arc::clone(&self.color_view);
        }
        let (ct, cv) = alloc_color_target(&self.device, w, h, self.color_format);
        let (dt, dv) = alloc_depth_target(&self.device, w, h);
        #[cfg(not(target_arch = "wasm32"))]
        let (pt, pv) = alloc_pick_target(&self.device, w, h);
        self._color_tex = ct;
        self.color_view = Arc::clone(&cv);
        self._depth_tex = dt;
        self.depth_view = dv;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pick_tex = pt;
            self.pick_view = pv;
        }
        self.width = w;
        self.height = h;
        cv
    }

    /// Uploads static geometry instances for a new [`CircuitSpec`].
    pub fn load_circuit(&mut self, spec: &CircuitSpec, reset_camera: bool) {
        let (bmin, bmax) = circuit_bounds(spec);
        self.bounds_min = bmin;
        self.bounds_max = bmax;
        if reset_camera {
            self.camera = OrbitCamera::frame_circuit(spec);
        }

        if spec.rods.len() > self.rod_state_cap {
            self.rod_state_cap = spec.rods.len().next_power_of_two().max(64);
            self.rod_state_buf = create_rod_state_buf(&self.device, self.rod_state_cap);
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.rod_state_buf,
            );
        }

        let mut opaque = Vec::with_capacity(spec.rods.len() + spec.knobs.len());

        for (rod_idx, rod) in spec.rods.iter().enumerate() {
            let axis_bits = match rod.axis {
                Axis::X => 0_u32,
                Axis::Y => 1_u32,
                Axis::Z => 2_u32,
            };
            let motion_bits = match rod.motion {
                MotionKind::Linear(_) => 0_u32,
                MotionKind::Rotary { .. } => 1_u32,
                MotionKind::ParallelCrank { .. } => 2_u32,
            };
            let role_bits = match rod.role {
                RodRole::Input => 0_u32,
                RodRole::Logic => 1_u32,
                RodRole::Output => 2_u32,
                RodRole::ClockBar => 3_u32,
            };
            let phase_bits = (rod.phase as u32) & 15;
            let meta = axis_bits | (role_bits << 8) | (phase_bits << 12) | (motion_bits << 16);

            let (center, size) = match rod.axis {
                Axis::X => (
                    [
                        rod.origin[0] + 0.5 * rod.length,
                        rod.origin[1],
                        rod.origin[2],
                    ],
                    [rod.length, rod.cross_section[0], rod.cross_section[1]],
                ),
                Axis::Y => (
                    [
                        rod.origin[0],
                        rod.origin[1] + 0.5 * rod.length,
                        rod.origin[2],
                    ],
                    [rod.cross_section[0], rod.length, rod.cross_section[1]],
                ),
                Axis::Z => (
                    [
                        rod.origin[0],
                        rod.origin[1],
                        rod.origin[2] + 0.5 * rod.length,
                    ],
                    [rod.cross_section[0], rod.cross_section[1], rod.length],
                ),
            };

            opaque.push(BoxInstance {
                base_center: center,
                size,
                meta,
                rod_id: rod_idx as u32,
                extra: 0.0,
            });
        }

        for knob in &spec.knobs {
            let Some(rod) = spec.rods.get(knob.rod) else {
                continue;
            };
            let axis_bits = match rod.axis {
                Axis::X => 0_u32,
                Axis::Y => 1_u32,
                Axis::Z => 2_u32,
            };
            let role_bits = match rod.role {
                RodRole::Input => 0_u32,
                RodRole::Logic => 1_u32,
                RodRole::Output => 2_u32,
                RodRole::ClockBar => 3_u32,
            };
            let motion_bits = match rod.motion {
                MotionKind::Linear(_) => 0_u32,
                MotionKind::Rotary { .. } => 1_u32,
                MotionKind::ParallelCrank { .. } => 2_u32,
            };
            let phase_bits = (rod.phase as u32) & 15;
            // kind = 1 (Knob)
            let meta =
                axis_bits | (1 << 4) | (role_bits << 8) | (phase_bits << 12) | (motion_bits << 16);
            let center = [
                rod.origin[0] + knob.local_offset[0],
                rod.origin[1] + knob.local_offset[1],
                rod.origin[2] + knob.local_offset[2],
            ];
            opaque.push(BoxInstance {
                base_center: center,
                size: knob.size,
                meta,
                rod_id: knob.rod as u32,
                extra: 0.0,
            });
        }

        let mut pins = Vec::new();
        for (rod_idx, rod) in spec.rods.iter().enumerate() {
            let phase_bits = (rod.phase as u32) & 15;
            match rod.motion {
                MotionKind::Linear(_) => {}
                MotionKind::Rotary { pivot, .. } => {
                    pins.push(BoxInstance {
                        base_center: [pivot[0], pivot[1], 0.24],
                        size: [0.34, 0.34, 1.18],
                        meta: 3 | (4 << 4), // axis=Static, kind=PivotPin
                        rod_id: rod_idx as u32,
                        extra: 0.0,
                    });
                }
                MotionKind::ParallelCrank {
                    pivots,
                    crank_radius,
                    angle_start_rad,
                    ..
                } => {
                    let (s0, c0) = angle_start_rad.sin_cos();
                    let bar_z = rod.origin[2];
                    for pv in pivots {
                        // Swinging 4-bar crank arm anchored at fixed pivot `pv`.
                        opaque.push(BoxInstance {
                            base_center: pv,
                            size: [crank_radius, 0.18, 0.14],
                            meta: 3 | (5 << 4) | (phase_bits << 12) | (2 << 16),
                            rod_id: rod_idx as u32,
                            extra: 0.0,
                        });
                        // Fixed base titanium pivot pin anchored to the carrier pad.
                        let pin_z = if pv[2] < bar_z {
                            pv[2] - 0.08
                        } else {
                            pv[2] + 0.08
                        };
                        pins.push(BoxInstance {
                            base_center: [pv[0], pv[1], pin_z],
                            size: [0.24, 0.24, 0.34],
                            meta: 3 | (4 << 4), // static PivotPin
                            rod_id: rod_idx as u32,
                            extra: 0.0,
                        });
                        // Moving wrist pin coupling the crank arm tip vertically into the coupler bar.
                        let wrist_x = pv[0] + crank_radius * c0;
                        let wrist_y = pv[1] + crank_radius * s0;
                        let wrist_z = 0.5 * (bar_z + pv[2]);
                        let wrist_h = (bar_z - pv[2]).abs() + 0.14;
                        pins.push(BoxInstance {
                            base_center: [wrist_x, wrist_y, wrist_z],
                            size: [0.20, 0.20, wrist_h],
                            meta: 3 | (6 << 4) | (phase_bits << 12) | (2 << 16),
                            rod_id: rod_idx as u32,
                            extra: 0.0,
                        });
                    }
                }
            }
        }

        let mut guides = Vec::with_capacity(spec.guides.len());
        for g in &spec.guides {
            guides.push(BoxInstance {
                base_center: g.center,
                size: g.size,
                meta: 3 | (2 << 4), // axis=Static, kind=Guide
                rod_id: u32::MAX,
                extra: 0.0,
            });
        }

        self.opaque_count = opaque.len() as u32;
        self.opaque_instances =
            upload_instances(&self.device, &self.queue, "steric_opaque", &opaque);
        self.pin_count = pins.len() as u32;
        self.pin_instances = upload_instances(&self.device, &self.queue, "steric_pins", &pins);
        self.guide_count = guides.len() as u32;
        self.guide_instances =
            upload_instances(&self.device, &self.queue, "steric_guides", &guides);
    }

    fn upload_dynamic_state(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
    ) {
        let rod_count = world.spec().rods.len();
        self.rod_states_scratch.clear();
        self.rod_states_scratch.reserve(rod_count);
        for (i, rod) in world.spec().rods.iter().enumerate() {
            let (angle_start, pivot, angle_sweep) = match rod.motion {
                MotionKind::Linear(_) => (0.0, [0.0; 3], 0.0),
                MotionKind::Rotary {
                    pivot,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => (angle_start_rad, pivot, angle_sweep_rad),
                MotionKind::ParallelCrank {
                    crank_radius,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => (angle_start_rad, [crank_radius, 0.0, 0.0], angle_sweep_rad),
            };
            let (q, steric_force, diss_rate) = if let Some(tf) = scrub_frame {
                (
                    tf.rod_q.get(i).copied().unwrap_or(0.0),
                    tf.rod_steric_force.get(i).copied().unwrap_or(0.0),
                    tf.rod_diss_rate.get(i).copied().unwrap_or(0.0).abs(),
                )
            } else if let Some(snap) = world.rod_snapshot(i) {
                (
                    snap.q as f32,
                    snap.steric_force as f32,
                    snap.dissipation_rate.abs() as f32,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            self.rod_states_scratch.push(RodGpuState {
                q,
                steric_force,
                diss_rate,
                angle_start,
                pivot_x: pivot[0],
                pivot_y: pivot[1],
                pivot_z: pivot[2],
                angle_sweep,
            });
        }
        if !self.rod_states_scratch.is_empty() {
            self.queue.write_buffer(
                &self.rod_state_buf,
                0,
                bytemuck::cast_slice(&self.rod_states_scratch),
            );
        }

        // Dynamic active steric contact glyphs (live or scrubbed historical frame).
        let contacts =
            scrub_frame.map_or_else(|| world.active_contacts(), |tf| tf.contacts.as_slice());
        self.contact_scratch.clear();
        self.contact_scratch.reserve(contacts.len());
        for c in contacts {
            let s = (0.28 + (c.force_magnitude as f32 * 0.015).min(0.28)).clamp(0.26, 0.56);
            self.contact_scratch.push(BoxInstance {
                base_center: c.world_anchor,
                size: [s, s, s],
                meta: 3 | (3 << 4), // axis=Static, kind=Contact
                rod_id: u32::MAX,
                extra: c.force_magnitude as f32,
            });
        }
        if self.contact_scratch.len() > self.contact_cap {
            self.contact_cap = self.contact_scratch.len().next_power_of_two();
            self.contact_instances = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("steric_contacts"),
                size: (self.contact_cap * std::mem::size_of::<BoxInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        self.contact_count = self.contact_scratch.len() as u32;
        if !self.contact_scratch.is_empty() {
            self.queue.write_buffer(
                &self.contact_instances,
                0,
                bytemuck::cast_slice(&self.contact_scratch),
            );
        }

        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let vp = self.camera.view_proj(aspect);
        let eye = self.camera.eye();

        // Compute world clip bounds from normalized [0, 1] slice sliders (tight Z bounds when
        // isolating 2-Tier 3D Mirror decks, generous padding when showing the full stack).
        let (clip_min, clip_max) = compute_clip_bounds(self.bounds_min, self.bounds_max, settings);

        let uniforms = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            clip_min: [clip_min.x, clip_min.y, clip_min.z, 0.0],
            clip_max: [clip_max.x, clip_max.y, clip_max.z, 0.0],
            params: [
                (settings.color_mode as u32) as f32,
                settings.selected_rod.map_or(0.0, |i| (i + 1) as f32),
                settings.guide_alpha,
                if settings.is_dark { 1.0 } else { 0.0 },
            ],
            light_dir: [0.55, -0.42, 0.72, 0.0],
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Renders one 3D frame (live or scrubbed historical trace) into `self.color_view`.
    #[must_use]
    pub fn render_frame(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
    ) -> wgpu::CommandBuffer {
        self.upload_dynamic_state(world, scrub_frame, settings);

        let bg = if settings.is_dark {
            wgpu::Color {
                r: 0.022,
                g: 0.026,
                b: 0.036,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.84,
                g: 0.86,
                b: 0.89,
                a: 1.0,
            }
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_cad_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("steric_cad_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bg),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_bind_group(0, &self.bind_group, &[]);

            if self.opaque_count > 0 {
                pass.set_pipeline(&self.cad_pipeline);
                pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                pass.set_vertex_buffer(1, self.opaque_instances.slice(..));
                pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.opaque_count);
            }

            if self.pin_count > 0 {
                pass.set_pipeline(&self.cad_pipeline);
                pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                pass.set_vertex_buffer(1, self.pin_instances.slice(..));
                pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.pin_count);
            }

            if self.guide_count > 0 && settings.guide_alpha > 0.01 {
                pass.set_pipeline(&self.guide_pipeline);
                pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                pass.set_vertex_buffer(1, self.guide_instances.slice(..));
                pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.guide_count);
            }

            if self.contact_count > 0 {
                pass.set_pipeline(&self.contact_pipeline);
                pass.set_vertex_buffer(0, self.octa_mesh.vb.slice(..));
                pass.set_vertex_buffer(1, self.contact_instances.slice(..));
                pass.set_index_buffer(self.octa_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..self.octa_mesh.index_count, 0, 0..self.contact_count);
            }
        }

        encoder.finish()
    }

    /// Picks the rod at normalized viewport coordinates `uv in [0, 1]^2`.
    ///
    /// Uses an on-demand `R32Uint` GPU ID-picking pass on native targets and exact analytical
    /// CPU ray-OBB intersection on `wasm32` (zero synchronous WebGPU map stalls).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn pick_rod_at_uv(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
        u: f32,
        v: f32,
    ) -> Option<usize> {
        if self.opaque_count == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let px = ((u.clamp(0.0, 1.0) * (self.width as f32)) as u32).min(self.width - 1);
        let py = ((v.clamp(0.0, 1.0) * (self.height as f32)) as u32).min(self.height - 1);

        self.upload_dynamic_state(world, scrub_frame, settings);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_pick_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("steric_pick_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.pick_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.pick_pipeline);
            pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
            pass.set_vertex_buffer(1, self.opaque_instances.slice(..));
            pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.opaque_count);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pick_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.pick_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = self.pick_readback.slice(0..4);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        match rx.recv() {
            Ok(Ok(())) => {
                let raw = if let Ok(data) = slice.get_mapped_range() {
                    let mut bytes = [0u8; 4];
                    if data.len() >= 4 {
                        bytes.copy_from_slice(&data[0..4]);
                    }
                    u32::from_le_bytes(bytes)
                } else {
                    0
                };
                self.pick_readback.unmap();
                if raw > 0 {
                    Some((raw - 1) as usize)
                } else {
                    None
                }
            }
            _ => {
                self.pick_readback.unmap();
                None
            }
        }
    }

    /// Analytical ray-OBB rod picking at normalized viewport coordinates `uv in [0, 1]^2` for
    /// `wasm32` WebGPU where synchronous GPU buffer mapping is unsupported on the UI thread.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub fn pick_rod_at_uv(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
        u: f32,
        v: f32,
    ) -> Option<usize> {
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        ray_pick_circuit(
            world,
            scrub_frame,
            &self.camera,
            aspect,
            self.bounds_min,
            self.bounds_max,
            settings,
            u,
            v,
        )
    }
}

/// Computes world-space clip bounds matching [`StericRenderer::upload_dynamic_state`].
fn compute_clip_bounds(bounds_min: Vec3, bounds_max: Vec3, settings: ViewSettings) -> (Vec3, Vec3) {
    let pad = Vec3::splat(1.5);
    let lo = bounds_min - pad;
    let hi = bounds_max + pad;
    let z_min_f = settings.slice_z_min.clamp(0.0, 0.92);
    let z_max_f = settings.slice_z.clamp((z_min_f + 0.06).min(1.0), 1.0);
    let (clip_z_lo, clip_z_hi) = if z_min_f <= 0.001 && z_max_f >= 0.999 {
        (lo.z, hi.z)
    } else {
        let z0 = bounds_min.z - 0.15;
        let z1 = bounds_max.z + 0.15;
        (z0 + (z1 - z0) * z_min_f, z0 + (z1 - z0) * z_max_f)
    };
    let clip_min = Vec3::new(lo.x, lo.y, clip_z_lo);
    let clip_max = Vec3::new(
        lo.x + (hi.x - lo.x) * settings.slice_x.clamp(0.05, 1.0),
        lo.y + (hi.y - lo.y) * settings.slice_y.clamp(0.05, 1.0),
        clip_z_hi,
    );
    (clip_min, clip_max)
}

/// Pure-CPU analytical ray-OBB rod picking matching `shaders.wgsl` kinematics and cutaway slices.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn ray_pick_circuit(
    world: &SimWorld,
    scrub_frame: Option<&TraceFrame>,
    camera: &OrbitCamera,
    aspect: f32,
    bounds_min: Vec3,
    bounds_max: Vec3,
    settings: ViewSettings,
    u: f32,
    v: f32,
) -> Option<usize> {
    let inv_vp = camera.view_proj(aspect).inverse();
    let ndc_x = u.clamp(0.0, 1.0) * 2.0 - 1.0;
    let ndc_y = 1.0 - v.clamp(0.0, 1.0) * 2.0;

    let near_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let far_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    if near_h.w.abs() < 1.0e-7 || far_h.w.abs() < 1.0e-7 {
        return None;
    }
    let ray_origin = near_h.truncate() / near_h.w;
    let ray_end = far_h.truncate() / far_h.w;
    let ray_dir = (ray_end - ray_origin).normalize_or_zero();
    if ray_dir.length_squared() < 1.0e-8 {
        return None;
    }

    let (clip_min, clip_max) = compute_clip_bounds(bounds_min, bounds_max, settings);
    let spec = world.spec();

    let mut best_t = f32::INFINITY;
    let mut best_rod: Option<usize> = None;

    let mut test_box =
        |rod_idx: usize, base_center: Vec3, size: Vec3, motion: &MotionKind, axis: Axis, q: f32| {
            let half = 0.5 * size;
            let (local_o, local_d) = match *motion {
                MotionKind::Linear(_) => {
                    let disp = Vec3::from_array(axis.unit_vec()) * q;
                    (ray_origin - (base_center + disp), ray_dir)
                }
                MotionKind::ParallelCrank {
                    crank_radius,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => {
                    let theta0 = angle_start_rad;
                    let theta1 = angle_start_rad + q * angle_sweep_rad;
                    let dx = crank_radius * (theta1.cos() - theta0.cos());
                    let dy = crank_radius * (theta1.sin() - theta0.sin());
                    (ray_origin - (base_center + Vec3::new(dx, dy, 0.0)), ray_dir)
                }
                MotionKind::Rotary {
                    pivot,
                    angle_start_rad,
                    angle_sweep_rad,
                    ..
                } => {
                    let theta = angle_start_rad + q * angle_sweep_rad;
                    let (s, c) = (-theta).sin_cos();
                    let pv = Vec3::from_array(pivot);
                    let ro = ray_origin - pv;
                    let ro_rot = Vec3::new(c * ro.x - s * ro.y, s * ro.x + c * ro.y, ro.z);
                    let rd_rot = Vec3::new(
                        c * ray_dir.x - s * ray_dir.y,
                        s * ray_dir.x + c * ray_dir.y,
                        ray_dir.z,
                    );
                    (ro_rot + pv - base_center, rd_rot)
                }
            };

            if let Some(t) = ray_aabb_hit(local_o, local_d, half)
                && t < best_t
            {
                let hit_w = ray_origin + ray_dir * t;
                if hit_w.x >= clip_min.x
                    && hit_w.y >= clip_min.y
                    && hit_w.z >= clip_min.z
                    && hit_w.x <= clip_max.x
                    && hit_w.y <= clip_max.y
                    && hit_w.z <= clip_max.z
                {
                    best_t = t;
                    best_rod = Some(rod_idx);
                }
            }
        };

    for (rod_idx, rod) in spec.rods.iter().enumerate() {
        let q = if let Some(tf) = scrub_frame {
            tf.rod_q.get(rod_idx).copied().unwrap_or(0.0)
        } else {
            world.rod_snapshot(rod_idx).map_or(0.0, |s| s.q as f32)
        };
        let (center, size) = match rod.axis {
            Axis::X => (
                Vec3::new(
                    rod.origin[0] + 0.5 * rod.length,
                    rod.origin[1],
                    rod.origin[2],
                ),
                Vec3::new(rod.length, rod.cross_section[0], rod.cross_section[1]),
            ),
            Axis::Y => (
                Vec3::new(
                    rod.origin[0],
                    rod.origin[1] + 0.5 * rod.length,
                    rod.origin[2],
                ),
                Vec3::new(rod.cross_section[0], rod.length, rod.cross_section[1]),
            ),
            Axis::Z => (
                Vec3::new(
                    rod.origin[0],
                    rod.origin[1],
                    rod.origin[2] + 0.5 * rod.length,
                ),
                Vec3::new(rod.cross_section[0], rod.cross_section[1], rod.length),
            ),
        };
        test_box(rod_idx, center, size, &rod.motion, rod.axis, q);
    }

    for knob in &spec.knobs {
        let Some(rod) = spec.rods.get(knob.rod) else {
            continue;
        };
        let q = if let Some(tf) = scrub_frame {
            tf.rod_q.get(knob.rod).copied().unwrap_or(0.0)
        } else {
            world.rod_snapshot(knob.rod).map_or(0.0, |s| s.q as f32)
        };
        let center = Vec3::new(
            rod.origin[0] + knob.local_offset[0],
            rod.origin[1] + knob.local_offset[1],
            rod.origin[2] + knob.local_offset[2],
        );
        test_box(
            knob.rod,
            center,
            Vec3::from_array(knob.size),
            &rod.motion,
            rod.axis,
            q,
        );
    }

    best_rod
}

#[cfg(any(target_arch = "wasm32", test))]
fn ray_aabb_hit(origin: Vec3, dir: Vec3, half: Vec3) -> Option<f32> {
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let h = half[axis];
        if d.abs() < 1.0e-7 {
            if o < -h || o > h {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (-h - o) * inv;
            let mut t1 = (h - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_max < t_min {
                return None;
            }
        }
    }
    if t_min >= 0.0 { Some(t_min) } else { None }
}

fn alloc_color_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, Arc<wgpu::TextureView>) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("steric_color_target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = Arc::new(tex.create_view(&wgpu::TextureViewDescriptor::default()));
    (tex, view)
}

fn alloc_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("steric_depth_target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[cfg(not(target_arch = "wasm32"))]
fn alloc_pick_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("steric_pick_target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_rod_state_buf(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("steric_rod_states"),
        size: (cap.max(1) * std::mem::size_of::<RodGpuState>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    rod_state_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("steric_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: rod_state_buf.as_entire_binding(),
            },
        ],
    })
}

fn upload_instances(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    items: &[BoxInstance],
) -> wgpu::Buffer {
    let byte_len = (items.len().max(1) * std::mem::size_of::<BoxInstance>()) as u64;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !items.is_empty() {
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(items));
    }
    buf
}
