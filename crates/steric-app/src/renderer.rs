//! Custom instanced `wgpu 31` 3D CAD renderer for `steric-app`.
//!
//! Renders chamfered rods, moving knobs, cutaway guide rails, active steric contact glyphs,
//! and an animated 3D resonant flywheel + phase-offset eccentric camshaft into a shared-device
//! `foreign_viewport` texture with zero CPU readback, plus an on-demand `R32Uint` GPU
//! ID-picking pass.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat4, Quat, Vec3};
use steric_sim::{
    Axis, CircuitSpec, ClockChannel, ClockDriveMode, ClockSchedule, ClockTrainDiagnostics,
    ClockTrainPhysicsMode, DriveKind, GpuRodRenderState, GpuSimWorld, GpuWorldState,
    HexapodSnapshot, MechanismSnapshot, MotionKind, RodRole, SimWorld, TraceFrame, VisualShape,
    rod_actuator_lug_base,
};

use crate::authoring::AuthorPreview;
use crate::camera::{OrbitCamera, circuit_bounds};
use crate::mesh::{
    MeshData, MeshVertex, build_chamfered_box, build_cylinder, build_cylinder_y,
    build_flywheel_rim_y, build_octahedron, build_simple_box,
};

const SHADER_WGSL: &str = include_str!("shaders.wgsl");

/// Hardware MSAA sample count for the 3D CAD viewport and offscreen snapshot captures.
const CAD_SAMPLE_COUNT: u32 = 4;

/// Instance `kind_bits` (bits 4..7 of `BoxInstance::meta`) for the rotating hollow flywheel rim.
const KIND_FLYWHEEL_RIM: u32 = 7;
/// Instance `kind_bits` for rotating flywheel spokes, central hub boss, and camshaft axle.
const KIND_FLYWHEEL_SPOKE: u32 = 8;
/// Instance `kind_bits` for the rotating rim index notch & speed-deviation indicator.
const KIND_FLYWHEEL_NOTCH: u32 = 9;
/// Instance `kind_bits` for phase-offset rotating eccentric cam lobes.
const KIND_CAM_LOBE: u32 = 10;
/// Instance `kind_bits` for static camshaft bearing pillow blocks and journal collars.
const KIND_CAM_BEARING: u32 = 11;
/// Instance `kind_bits` for anodized titanium gantry rails, carriage, and Stewart rings.
const KIND_HEXAPOD_FRAME: u32 = 12;
/// Instance `kind_bits` for outer `(10,10)` telescoping CNT Stewart strut sleeves.
const KIND_HEXAPOD_STRUT_OUTER: u32 = 13;
/// Instance `kind_bits` for inner `(5,5)` telescoping CNT pistons and joint collars.
const KIND_HEXAPOD_STRUT_INNER: u32 = 14;
/// Instance `kind_bits` for the diamondoid pusher stylus and contact tip.
const KIND_HEXAPOD_STYLUS: u32 = 15;
/// Bit flag in `BoxInstance::meta` selecting per-transform RGBA material from `rigid_materials`.
const FLAG_CUSTOM_RIGID_MAT: u32 = 1 << 18;
/// Bit flag in `BoxInstance::meta` marking a rod/knob/pin included in active rod-neighborhood isolation.
const FLAG_ISOLATED: u32 = 1 << 22;
/// Bit shift in `BoxInstance::meta` for the 3-bit mechanical clock-transmission part tag (`0..=4`).
const CLOCK_PART_SHIFT: u32 = 23;
/// `clock_part = 1`: Scotch-yoke cam follower, drop leg, & left wrist pin.
const CLOCK_PART_YOKE: u32 = 1 << CLOCK_PART_SHIFT;
/// `clock_part = 2`: Under-die phase clock-bus rail, feeder spine, & right wrist pin.
const CLOCK_PART_BUS: u32 = 2 << CLOCK_PART_SHIFT;
/// `clock_part = 3`: Per-rod compliant spring drive tine flexing between `c_p(theta)` and `q`.
const CLOCK_PART_TINE: u32 = 3 << CLOCK_PART_SHIFT;
/// `clock_part = 4`: Articulated connecting link pinned between drop-leg wrist pin and bus wrist pin.
const CLOCK_PART_LINK: u32 = 4 << CLOCK_PART_SHIFT;
/// Bit shift in `BoxInstance::meta` for the 3-bit vertical explosion layer (`0..=5`).
const EXPLODE_LAYER_SHIFT: u32 = 19;
/// Maximum vertical separation per mechanical layer at `explode_factor = 1.0` (in stroke units).
const EXPLODE_Z_STEP_STROKES: f32 = 2.2;
/// Maximum number of rigid-body transforms uploaded per frame for articulated mechanisms.
const MAX_RIGID_TRANSFORMS: usize = 256;
/// Maximum per-frame coupled-mechanism instance buffer capacity per mesh type.
const HEXAPOD_INST_CAP: usize = 512;

/// Number of radial spokes on the resonant flywheel rotor.
const FLYWHEEL_SPOKE_COUNT: usize = 6;
/// Inner-to-outer radius ratio of the hollow machined flywheel rim mesh.
const FLYWHEEL_INNER_RATIO: f32 = 0.76;

/// Visualization color mapping mode for the 3D CAD viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMode {
    /// Logic level (cool slate `0` -> emerald `1`, amber transition, brass knobs).
    Logic = 0,
    /// Multi-phase clock domain palette (`phi0..phi3`).
    Phase = 1,
    /// Active steric contact stress heatmap.
    Stress = 2,
    /// Instantaneous dissipation rate heatmap.
    Heat = 3,
    /// Desktop 3D-print Jam Margin heatmap (`0.0` safe emerald -> `1.0` jam risk coral).
    JamMargin = 4,
}

impl ColorMode {
    /// Converts a segmented-control index into a [`ColorMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Phase,
            2 => Self::Stress,
            3 => Self::Heat,
            4 => Self::JamMargin,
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
    /// Optional theme-derived linear clear color overriding the default Lattice optical bench.
    pub clear_color: Option<wgpu::Color>,
    /// Active theme sRGB `[r, g, b]` selection rim highlight color for 3D rods.
    pub selection_accent: [f32; 3],
    /// Whether the 3D resonant flywheel & eccentric camshaft drive assembly is visible.
    pub show_flywheel: bool,
    /// Whether active steric contact octahedron markers are drawn.
    pub show_contacts: bool,
    /// Vertical Z-layer assembly explosion factor (`0.0` = assembled, `1.0` = fully exploded).
    pub explode_factor: f32,
    /// Flat Z=0 3D-printer build-plate preview layout (`plate_frame`, `plate_rods`,
    /// `plate_camshaft`, `plate_clearance_coupon`).
    pub build_plate_preview: bool,
    /// Optional clock-phase isolation filter (`Some(p)` shows only rods in clock phase `p`).
    pub isolated_phase: Option<usize>,
    /// When `true`, only rods stamped with `FLAG_ISOLATED` via [`StericRenderer::set_isolated_rods`] are shown.
    pub rod_isolation_active: bool,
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
            clear_color: None,
            selection_accent: [0.22, 0.78, 0.83],
            show_flywheel: true,
            show_contacts: true,
            explode_factor: 0.0,
            build_plate_preview: false,
            isolated_phase: None,
            rod_isolation_active: false,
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
    flywheel_pose: [f32; 4],
    flywheel_dyn: [f32; 4],
    isolation: [f32; 4],
    selection_accent: [f32; 4],
    phase_disp_lo: [f32; 4],
    phase_disp_hi: [f32; 4],
    clock_kin: [f32; 4],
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
    _msaa_color_tex: wgpu::Texture,
    msaa_color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    #[cfg(not(target_arch = "wasm32"))]
    pick_tex: wgpu::Texture,
    #[cfg(not(target_arch = "wasm32"))]
    pick_view: wgpu::TextureView,
    #[cfg(not(target_arch = "wasm32"))]
    _pick_depth_tex: wgpu::Texture,
    #[cfg(not(target_arch = "wasm32"))]
    pick_depth_view: wgpu::TextureView,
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
    rigid_transform_buf: wgpu::Buffer,
    rigid_material_buf: wgpu::Buffer,
    using_gpu_rod_binding: bool,

    box_mesh: GpuMesh,
    simple_box_mesh: GpuMesh,
    cyl_mesh: GpuMesh,
    cyl_y_mesh: GpuMesh,
    flywheel_rim_mesh: GpuMesh,
    octa_mesh: GpuMesh,
    gpu_sim: Option<GpuSimWorld>,
    gpu_omega_history: Vec<f32>,
    gpu_rod_q_history: Vec<f32>,
    gpu_last_hist_step: u32,
    jam_risk_by_rod: Vec<f32>,
    gpu_last_hist_rod: Option<usize>,

    opaque_instances: wgpu::Buffer,
    opaque_count: u32,
    opaque_instances_cpu: Vec<BoxInstance>,
    knob_instances: wgpu::Buffer,
    knob_count: u32,
    knob_instances_cpu: Vec<BoxInstance>,
    pin_instances: wgpu::Buffer,
    pin_count: u32,
    pin_instances_cpu: Vec<BoxInstance>,
    flywheel_box_instances: wgpu::Buffer,
    flywheel_box_count: u32,
    flywheel_cyl_instances: wgpu::Buffer,
    flywheel_cyl_count: u32,
    flywheel_rim_instances: wgpu::Buffer,
    flywheel_rim_count: u32,
    flywheel_shaft_center: Vec3,
    flywheel_cam_ecc: f32,
    flywheel_is_resonant: bool,
    transmission_box_instances: wgpu::Buffer,
    transmission_box_count: u32,
    transmission_cyl_instances: wgpu::Buffer,
    transmission_cyl_count: u32,
    clock_tine_instances: wgpu::Buffer,
    clock_tine_count: u32,
    clock_tine_instances_cpu: Vec<BoxInstance>,
    plate_box_instances: wgpu::Buffer,
    plate_box_count: u32,
    plate_cyl_instances: wgpu::Buffer,
    plate_cyl_count: u32,
    plate_cyl_y_instances: wgpu::Buffer,
    plate_cyl_y_count: u32,
    plate_bounds_min: Vec3,
    plate_bounds_max: Vec3,
    hexapod_box_instances: wgpu::Buffer,
    hexapod_box_count: u32,
    hexapod_cyl_instances: wgpu::Buffer,
    hexapod_cyl_count: u32,
    hexapod_cyl_y_instances: wgpu::Buffer,
    hexapod_cyl_y_count: u32,
    hexapod_rim_instances: wgpu::Buffer,
    hexapod_rim_count: u32,
    hexapod_octa_instances: wgpu::Buffer,
    hexapod_octa_count: u32,
    hexapod_xforms_scratch: Vec<[[f32; 4]; 4]>,
    hexapod_mats_scratch: Vec<[f32; 4]>,
    hexapod_box_scratch: Vec<BoxInstance>,
    hexapod_cyl_scratch: Vec<BoxInstance>,
    hexapod_cyl_y_scratch: Vec<BoxInstance>,
    hexapod_rim_scratch: Vec<BoxInstance>,
    hexapod_octa_scratch: Vec<BoxInstance>,
    guide_instances: wgpu::Buffer,
    guide_count: u32,
    contact_instances: wgpu::Buffer,
    contact_cap: usize,
    contact_count: u32,
    rod_states_scratch: Vec<RodGpuState>,
    contact_scratch: Vec<BoxInstance>,

    bounds_min: Vec3,
    bounds_max: Vec3,

    /// Live 3D authoring overlay state (grid, ghost rod, lock reticle, poke target marker).
    pub author_preview: AuthorPreview,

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
        let (msaa_color_tex, msaa_color_view) =
            alloc_msaa_color_target(&device, width, height, color_format, CAD_SAMPLE_COUNT);
        let (depth_tex, depth_view) = alloc_depth_target(&device, width, height, CAD_SAMPLE_COUNT);
        #[cfg(not(target_arch = "wasm32"))]
        let (pick_tex, pick_view) = alloc_pick_target(&device, width, height);
        #[cfg(not(target_arch = "wasm32"))]
        let (pick_depth_tex, pick_depth_view) = alloc_depth_target(&device, width, height, 1);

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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            multisample: wgpu::MultisampleState {
                count: CAD_SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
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
            multisample: wgpu::MultisampleState {
                count: CAD_SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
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
            multisample: wgpu::MultisampleState {
                count: CAD_SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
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
        let rigid_transform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_rigid_transforms"),
            size: (MAX_RIGID_TRANSFORMS * std::mem::size_of::<[[f32; 4]; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ident_xforms = vec![Mat4::IDENTITY.to_cols_array_2d(); MAX_RIGID_TRANSFORMS];
        queue.write_buffer(&rigid_transform_buf, 0, bytemuck::cast_slice(&ident_xforms));

        let rigid_material_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_rigid_materials"),
            size: (MAX_RIGID_TRANSFORMS * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_mats = vec![[0.5_f32, 0.55, 0.62, 0.0]; MAX_RIGID_TRANSFORMS];
        queue.write_buffer(&rigid_material_buf, 0, bytemuck::cast_slice(&default_mats));

        let bind_group = create_bind_group(
            &device,
            &bind_group_layout,
            &uniform_buf,
            &rod_state_buf,
            &rigid_transform_buf,
            &rigid_material_buf,
        );

        let box_mesh =
            GpuMesh::upload(&device, &queue, "chamfered_box", &build_chamfered_box(0.08));
        let simple_box_mesh =
            GpuMesh::upload(&device, &queue, "simple_box_lod", &build_simple_box());
        let cyl_mesh = GpuMesh::upload(&device, &queue, "pivot_cyl", &build_cylinder(18));
        let cyl_y_mesh = GpuMesh::upload(&device, &queue, "camshaft_cyl_y", &build_cylinder_y(24));
        let flywheel_rim_mesh = GpuMesh::upload(
            &device,
            &queue,
            "flywheel_rim_y",
            &build_flywheel_rim_y(36, FLYWHEEL_INNER_RATIO),
        );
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
        let dummy_knob = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_knob"),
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
        let dummy_fw_box = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_fw_box"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_fw_cyl = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_fw_cyl"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_fw_rim = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_fw_rim"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_tx_box = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_tx_box"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_tx_cyl = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_tx_cyl"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_tines = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_tines"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_plate_box = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_plate_box"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_plate_cyl = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_plate_cyl"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_plate_cyl_y = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_dummy_plate_cyl_y"),
            size: std::mem::size_of::<BoxInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hexapod_inst_bytes = (HEXAPOD_INST_CAP * std::mem::size_of::<BoxInstance>()) as u64;
        let hexapod_box_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_hexapod_boxes"),
            size: hexapod_inst_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hexapod_cyl_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_hexapod_cyls"),
            size: hexapod_inst_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hexapod_cyl_y_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_hexapod_cyls_y"),
            size: hexapod_inst_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hexapod_rim_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_hexapod_rims"),
            size: hexapod_inst_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hexapod_octa_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_hexapod_octas"),
            size: hexapod_inst_bytes,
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
            _msaa_color_tex: msaa_color_tex,
            msaa_color_view,
            _depth_tex: depth_tex,
            depth_view,
            #[cfg(not(target_arch = "wasm32"))]
            pick_tex,
            #[cfg(not(target_arch = "wasm32"))]
            pick_view,
            #[cfg(not(target_arch = "wasm32"))]
            _pick_depth_tex: pick_depth_tex,
            #[cfg(not(target_arch = "wasm32"))]
            pick_depth_view,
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
            rigid_transform_buf,
            rigid_material_buf,
            using_gpu_rod_binding: false,
            box_mesh,
            simple_box_mesh,
            cyl_mesh,
            cyl_y_mesh,
            flywheel_rim_mesh,
            octa_mesh,
            gpu_sim: None,
            gpu_omega_history: Vec::with_capacity(64),
            gpu_rod_q_history: Vec::with_capacity(36),
            gpu_last_hist_step: 0,
            jam_risk_by_rod: Vec::new(),
            gpu_last_hist_rod: None,
            opaque_instances: dummy_buf,
            opaque_count: 0,
            opaque_instances_cpu: Vec::new(),
            knob_instances: dummy_knob,
            knob_count: 0,
            knob_instances_cpu: Vec::new(),
            pin_instances: dummy_pin,
            pin_count: 0,
            pin_instances_cpu: Vec::new(),
            flywheel_box_instances: dummy_fw_box,
            flywheel_box_count: 0,
            flywheel_cyl_instances: dummy_fw_cyl,
            flywheel_cyl_count: 0,
            flywheel_rim_instances: dummy_fw_rim,
            flywheel_rim_count: 0,
            flywheel_shaft_center: Vec3::ZERO,
            flywheel_cam_ecc: 0.0,
            flywheel_is_resonant: false,
            transmission_box_instances: dummy_tx_box,
            transmission_box_count: 0,
            transmission_cyl_instances: dummy_tx_cyl,
            transmission_cyl_count: 0,
            clock_tine_instances: dummy_tines,
            clock_tine_count: 0,
            clock_tine_instances_cpu: Vec::new(),
            plate_box_instances: dummy_plate_box,
            plate_box_count: 0,
            plate_cyl_instances: dummy_plate_cyl,
            plate_cyl_count: 0,
            plate_cyl_y_instances: dummy_plate_cyl_y,
            plate_cyl_y_count: 0,
            plate_bounds_min: Vec3::splat(-4.0),
            plate_bounds_max: Vec3::splat(4.0),
            hexapod_box_instances,
            hexapod_box_count: 0,
            hexapod_cyl_instances,
            hexapod_cyl_count: 0,
            hexapod_cyl_y_instances,
            hexapod_cyl_y_count: 0,
            hexapod_rim_instances,
            hexapod_rim_count: 0,
            hexapod_octa_instances,
            hexapod_octa_count: 0,
            hexapod_xforms_scratch: Vec::with_capacity(MAX_RIGID_TRANSFORMS),
            hexapod_mats_scratch: Vec::with_capacity(MAX_RIGID_TRANSFORMS),
            hexapod_box_scratch: Vec::with_capacity(HEXAPOD_INST_CAP),
            hexapod_cyl_scratch: Vec::with_capacity(HEXAPOD_INST_CAP),
            hexapod_cyl_y_scratch: Vec::with_capacity(64),
            hexapod_rim_scratch: Vec::with_capacity(64),
            hexapod_octa_scratch: Vec::with_capacity(128),
            guide_instances: dummy_guide,
            guide_count: 0,
            contact_instances,
            contact_cap,
            contact_count: 0,
            rod_states_scratch: Vec::with_capacity(64),
            contact_scratch: Vec::with_capacity(64),
            bounds_min: Vec3::splat(-4.0),
            bounds_max: Vec3::splat(4.0),
            author_preview: AuthorPreview::default(),
            camera: OrbitCamera::frame_circuit(spec),
        };
        renderer.load_circuit(spec, true);
        renderer
    }

    /// Current viewport aspect ratio (`width / height`).
    #[must_use]
    pub fn viewport_aspect(&self) -> f32 {
        (self.width as f32) / (self.height.max(1) as f32)
    }

    /// Returns the `Arc<wgpu::TextureView>` registered with `lumina-ui`'s `foreign_viewport`.
    #[must_use]
    pub fn color_view(&self) -> Arc<wgpu::TextureView> {
        Arc::clone(&self.color_view)
    }

    /// Repositions the orbit camera cleanly over the flat Z=0 build-plate preview bed.
    pub fn frame_build_plate(&mut self) {
        let center = 0.5 * (self.plate_bounds_min + self.plate_bounds_max);
        let span = (self.plate_bounds_max - self.plate_bounds_min)
            .length()
            .max(8.0);
        self.camera.target = center;
        self.camera.yaw = -0.78;
        self.camera.pitch = 0.86;
        self.camera.distance = (span * 0.55 / (0.5 * self.camera.fov_y).sin()).clamp(8.0, 1200.0);
    }

    /// Reallocates offscreen color, depth, and picking textures on viewport resize.
    pub fn resize(&mut self, width: u32, height: u32) -> Arc<wgpu::TextureView> {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return Arc::clone(&self.color_view);
        }
        let (ct, cv) = alloc_color_target(&self.device, w, h, self.color_format);
        let (mt, mv) =
            alloc_msaa_color_target(&self.device, w, h, self.color_format, CAD_SAMPLE_COUNT);
        let (dt, dv) = alloc_depth_target(&self.device, w, h, CAD_SAMPLE_COUNT);
        #[cfg(not(target_arch = "wasm32"))]
        let (pt, pv) = alloc_pick_target(&self.device, w, h);
        #[cfg(not(target_arch = "wasm32"))]
        let (pdt, pdv) = alloc_depth_target(&self.device, w, h, 1);
        self._color_tex = ct;
        self.color_view = Arc::clone(&cv);
        self._msaa_color_tex = mt;
        self.msaa_color_view = mv;
        self._depth_tex = dt;
        self.depth_view = dv;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pick_tex = pt;
            self.pick_view = pv;
            self._pick_depth_tex = pdt;
            self.pick_depth_view = pdv;
        }
        self.width = w;
        self.height = h;
        cv
    }

    /// Returns `true` when the active circuit is stepped directly on the GPU via `GpuSimWorld`
    /// with zero CPU→GPU rod state upload.
    #[must_use]
    pub const fn has_gpu_sim(&self) -> bool {
        self.gpu_sim.is_some()
    }

    /// Current GPU simulation time in reduced `T0` units when GPU compute mode is active.
    #[must_use]
    pub fn gpu_time_reduced(&self) -> Option<f64> {
        self.gpu_sim
            .as_ref()
            .map(|g| f64::from(g.latest_world_state().time_red).max(g.time_reduced()))
    }

    /// Current GPU simulation phase angle in degrees `[0, 360)` when GPU compute mode is active.
    #[must_use]
    pub fn gpu_phase_degrees(&self) -> Option<f64> {
        self.gpu_sim
            .as_ref()
            .map(GpuSimWorld::current_phase_degrees)
    }

    /// Latest non-blocking GPU world telemetry + coupled flywheel state snapshot.
    #[must_use]
    pub fn gpu_world_state(&self) -> Option<GpuWorldState> {
        self.gpu_sim.as_ref().map(GpuSimWorld::latest_world_state)
    }

    /// Latest non-blocking GPU state snapshot for the currently selected rod.
    #[must_use]
    pub fn gpu_selected_rod(&self) -> Option<(usize, GpuRodRenderState)> {
        self.gpu_sim
            .as_ref()
            .and_then(GpuSimWorld::latest_selected_rod)
    }

    /// Latest non-blocking Level-2 physical clock-train diagnostics from GPU compute.
    #[must_use]
    pub fn gpu_clock_train_diagnostics(&self) -> Option<ClockTrainDiagnostics> {
        self.gpu_sim
            .as_ref()
            .map(GpuSimWorld::clock_train_diagnostics)
    }

    /// Updates the opt-in Level-2 clock-train physics mode live on the GPU compute backend
    /// without rebuilding rod buffers (falling back to a clean GPU rebuild only if CFL
    /// substepping changed).
    pub fn set_gpu_clock_train_mode(&mut self, mode: ClockTrainPhysicsMode, spec: &CircuitSpec) {
        let needs_rebuild = match self.gpu_sim.as_mut() {
            Some(gpu) => !gpu.set_clock_train_mode(mode),
            None => return,
        };
        if needs_rebuild {
            self.gpu_sim = GpuSimWorld::from_device(
                Arc::clone(&self.device),
                Arc::clone(&self.queue),
                spec.clone(),
                2026,
            )
            .ok();
            if let Some(gpu) = &self.gpu_sim {
                self.bind_group = create_bind_group(
                    &self.device,
                    &self.bind_group_layout,
                    &self.uniform_buf,
                    gpu.rod_render_buffer(),
                    &self.rigid_transform_buf,
                    &self.rigid_material_buf,
                );
                self.using_gpu_rod_binding = true;
            }
        }
    }

    /// Rolling angular-velocity trace sampled from GPU-coupled `ResonantFlywheel` telemetry.
    #[must_use]
    pub fn gpu_flywheel_omega_history(&self) -> &[f32] {
        &self.gpu_omega_history
    }

    /// Rolling displacement sparkline sampled from GPU selected-rod telemetry.
    #[must_use]
    pub fn gpu_selected_rod_history(&self) -> &[f32] {
        &self.gpu_rod_q_history
    }

    /// Polls any completed async GPU telemetry slot, dispatches `gpu_substeps` autonomous GPU
    /// physics substeps (when `> 0`), copies the compact 160-byte telemetry + selected-rod
    /// snapshot, submits to the shared queue, and initiates non-blocking `map_async`.
    pub fn step_gpu_compute(&mut self, gpu_substeps: u32, selected_rod: Option<usize>) {
        let Some(gpu) = self.gpu_sim.as_mut() else {
            return;
        };

        gpu.poll_async_telemetry();
        let ws = gpu.latest_world_state();
        if selected_rod != self.gpu_last_hist_rod {
            self.gpu_rod_q_history.clear();
            self.gpu_last_hist_rod = selected_rod;
        }
        if ws.step_count != self.gpu_last_hist_step {
            self.gpu_last_hist_step = ws.step_count;
            if gpu.is_resonant_flywheel() && ws.fw_omega.is_finite() {
                if self.gpu_omega_history.len() >= 64 {
                    self.gpu_omega_history.remove(0);
                }
                self.gpu_omega_history.push(ws.fw_omega);
            }
            if let Some((idx, rod)) = gpu.latest_selected_rod()
                && Some(idx) == selected_rod
                && rod.q.is_finite()
            {
                if self.gpu_rod_q_history.len() >= 36 {
                    self.gpu_rod_q_history.remove(0);
                }
                self.gpu_rod_q_history.push(rod.q);
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_gpu_compute_encoder"),
            });
        if gpu_substeps > 0 {
            gpu.encode_batch(&mut encoder, gpu_substeps);
        }
        let slot = gpu.encode_async_telemetry_copy(&mut encoder, selected_rod);
        if gpu_substeps > 0 || slot.is_some() {
            self.queue.submit(Some(encoder.finish()));
            if let Some(slot_idx) = slot {
                gpu.request_async_telemetry_maps(slot_idx);
            }
        }
    }

    /// Advances the GPU simulation by `degrees` of clock phase (for single-step UI controls).
    pub fn step_gpu_phase_degrees(&mut self, degrees: f64, selected_rod: Option<usize>) {
        let Some(gpu) = self.gpu_sim.as_ref() else {
            return;
        };
        let dt_target = gpu.spec().clock.period_reduced * (degrees / 360.0);
        let dt_step = gpu.dt_reduced().max(1.0e-6);
        let total = (dt_target / dt_step).round().clamp(1.0, 2048.0) as u32;
        let mut remaining = total;
        while remaining > 0 {
            let chunk = remaining.min(128);
            self.step_gpu_compute(chunk, selected_rod);
            remaining -= chunk;
        }
    }

    /// Uploads static geometry instances for a new [`CircuitSpec`].
    pub fn load_circuit(&mut self, spec: &CircuitSpec, reset_camera: bool) {
        let (bmin, bmax) = circuit_bounds(spec);
        self.bounds_min = bmin;
        self.bounds_max = bmax;
        if reset_camera {
            self.camera = OrbitCamera::frame_circuit(spec);
        } else {
            self.camera.set_scene_bounds(bmin, bmax);
        }

        self.gpu_omega_history.clear();
        self.gpu_rod_q_history.clear();
        self.gpu_last_hist_step = 0;
        self.gpu_last_hist_rod = None;

        // Automatically enable zero-copy WGSL GPU compute physics (including GPU-native coupled
        // `ResonantFlywheel` and parallel energy reductions) for large circuits (>= 1,024 rods,
        // e.g. Mechanical SRAM 8x16, 16-bit RISC, and 100k+ rod reversible fabrics).
        let want_gpu_sim = spec.rods.len() >= 1_024;
        self.gpu_sim = if want_gpu_sim {
            GpuSimWorld::from_device(
                Arc::clone(&self.device),
                Arc::clone(&self.queue),
                spec.clone(),
                2026,
            )
            .ok()
        } else {
            None
        };

        self.jam_risk_by_rod.clear();
        if let Some(gpu) = &self.gpu_sim {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                gpu.rod_render_buffer(),
                &self.rigid_transform_buf,
                &self.rigid_material_buf,
            );
            self.using_gpu_rod_binding = true;
        } else {
            if spec.rods.len() > self.rod_state_cap {
                self.rod_state_cap = spec.rods.len().next_power_of_two().max(64);
                self.rod_state_buf = create_rod_state_buf(&self.device, self.rod_state_cap);
            }
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.rod_state_buf,
                &self.rigid_transform_buf,
                &self.rigid_material_buf,
            );
            self.using_gpu_rod_binding = false;
        }

        let high_density = spec.rods.len() > 16_000;
        let mut opaque = Vec::with_capacity(spec.rods.len());
        let mut knob_insts = Vec::with_capacity(spec.knobs.len());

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
            let explode_bits = rod_explode_layer(rod) << EXPLODE_LAYER_SHIFT;
            let meta = axis_bits
                | (role_bits << 8)
                | (phase_bits << 12)
                | (motion_bits << 16)
                | explode_bits;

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

        // Always upload steric interlock knobs into a dedicated buffer so even >16k-rod CPUs
        // and wafer fabrics show physically touching brass knobs automatically when zoomed in
        // while staying zero-cost at overview distance (`camera.distance > 180.0`).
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
            let explode_bits = rod_explode_layer(rod) << EXPLODE_LAYER_SHIFT;
            // kind = 1 (Knob)
            let meta = axis_bits
                | (1 << 4)
                | (role_bits << 8)
                | (phase_bits << 12)
                | (motion_bits << 16)
                | explode_bits;
            let center = [
                rod.origin[0] + knob.local_offset[0],
                rod.origin[1] + knob.local_offset[1],
                rod.origin[2] + knob.local_offset[2],
            ];
            knob_insts.push(BoxInstance {
                base_center: center,
                size: knob.size,
                meta,
                rod_id: knob.rod as u32,
                extra: 0.0,
            });
        }

        if !high_density {
            // Emit precision top-mounted brass actuator engagement lugs on every input rod so
            // the overhead Stewart Platform hexapod's stylus visibly contacts each physical switch.
            for (rod_idx, rod) in spec.rods.iter().enumerate() {
                if rod.role != RodRole::Input {
                    continue;
                }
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
                let phase_bits = (rod.phase as u32) & 15;
                let explode_bits = rod_explode_layer(rod) << EXPLODE_LAYER_SHIFT;
                let lug_base = rod_actuator_lug_base(rod);
                let meta =
                    axis_bits | (1 << 4) | (phase_bits << 12) | (motion_bits << 16) | explode_bits;
                knob_insts.push(BoxInstance {
                    base_center: [lug_base[0] as f32, lug_base[1] as f32, lug_base[2] as f32],
                    size: [0.28, 0.28, 0.54],
                    meta,
                    rod_id: rod_idx as u32,
                    extra: 0.0,
                });
            }
        }

        let mut pins = Vec::new();
        for (rod_idx, rod) in spec.rods.iter().enumerate() {
            let phase_bits = (rod.phase as u32) & 15;
            let explode_bits = rod_explode_layer(rod) << EXPLODE_LAYER_SHIFT;
            match rod.motion {
                MotionKind::Linear(_) => {}
                MotionKind::Rotary { pivot, .. } => {
                    pins.push(BoxInstance {
                        base_center: [pivot[0], pivot[1], 0.24],
                        size: [0.34, 0.34, 1.18],
                        meta: 3 | (4 << 4) | explode_bits, // axis=Static, kind=PivotPin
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
                            meta: 3 | (5 << 4) | (phase_bits << 12) | (2 << 16) | explode_bits,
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
                            meta: 3 | (4 << 4) | explode_bits, // static PivotPin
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
                            meta: 3 | (6 << 4) | (phase_bits << 12) | (2 << 16) | explode_bits,
                            rod_id: rod_idx as u32,
                            extra: 0.0,
                        });
                    }
                }
            }
        }

        let mut guides = Vec::with_capacity(if high_density { 0 } else { spec.guides.len() });
        if !high_density {
            for g in &spec.guides {
                guides.push(BoxInstance {
                    base_center: g.center,
                    size: g.size,
                    meta: 3 | (2 << 4), // axis=Static, kind=Guide
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
            }
        }

        self.opaque_count = opaque.len() as u32;
        self.opaque_instances =
            upload_instances(&self.device, &self.queue, "steric_opaque", &opaque);
        self.opaque_instances_cpu = opaque;
        self.knob_count = knob_insts.len() as u32;
        self.knob_instances =
            upload_instances(&self.device, &self.queue, "steric_knobs", &knob_insts);
        self.knob_instances_cpu = knob_insts;
        self.pin_count = pins.len() as u32;
        self.pin_instances = upload_instances(&self.device, &self.queue, "steric_pins", &pins);
        self.pin_instances_cpu = pins;
        self.guide_count = guides.len() as u32;
        self.guide_instances =
            upload_instances(&self.device, &self.queue, "steric_guides", &guides);

        let fw_asm = build_flywheel_camshaft_assembly(spec, bmin, bmax);
        self.flywheel_shaft_center = fw_asm.shaft_center;
        self.flywheel_cam_ecc = fw_asm.cam_ecc;
        self.flywheel_is_resonant = fw_asm.is_resonant;
        self.flywheel_box_count = fw_asm.box_instances.len() as u32;
        self.flywheel_box_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_flywheel_boxes",
            &fw_asm.box_instances,
        );
        self.flywheel_cyl_count = fw_asm.cyl_instances.len() as u32;
        self.flywheel_cyl_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_flywheel_cyls",
            &fw_asm.cyl_instances,
        );
        self.flywheel_rim_count = fw_asm.rim_instances.len() as u32;
        self.flywheel_rim_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_flywheel_rims",
            &fw_asm.rim_instances,
        );

        let tx_asm = build_clock_transmission_assembly(spec, bmin, bmax, &fw_asm);
        self.transmission_box_count = tx_asm.box_instances.len() as u32;
        self.transmission_box_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_clock_tx_boxes",
            &tx_asm.box_instances,
        );
        self.transmission_cyl_count = tx_asm.cyl_instances.len() as u32;
        self.transmission_cyl_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_clock_tx_cyls",
            &tx_asm.cyl_instances,
        );
        self.clock_tine_count = tx_asm.tine_instances.len() as u32;
        self.clock_tine_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_clock_tines",
            &tx_asm.tine_instances,
        );
        self.clock_tine_instances_cpu = tx_asm.tine_instances;

        let plate_asm = build_plate_preview_assembly(spec);
        self.plate_bounds_min = plate_asm.bounds_min;
        self.plate_bounds_max = plate_asm.bounds_max;
        self.plate_box_count = plate_asm.box_instances.len() as u32;
        self.plate_box_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_plate_boxes",
            &plate_asm.box_instances,
        );
        self.plate_cyl_count = plate_asm.cyl_instances.len() as u32;
        self.plate_cyl_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_plate_cyls",
            &plate_asm.cyl_instances,
        );
        self.plate_cyl_y_count = plate_asm.cyl_y_instances.len() as u32;
        self.plate_cyl_y_instances = upload_instances(
            &self.device,
            &self.queue,
            "steric_plate_cyls_y",
            &plate_asm.cyl_y_instances,
        );
    }

    /// Stores per-rod Jam-Margin risk values (`0.0` safe .. `1.0` jam risk) rendered when
    /// [`ColorMode::JamMargin`] is active.
    pub fn set_jam_margin_risks(&mut self, risks: &[f32]) {
        self.jam_risk_by_rod.clear();
        self.jam_risk_by_rod.extend_from_slice(risks);
    }

    /// Stamps `FLAG_ISOLATED` on static rod/knob/pin instances matching `isolated` and updates
    /// GPU buffers in-place without rebuilding meshes or resetting GPU compute state.
    pub fn set_isolated_rods(&mut self, isolated: Option<&std::collections::HashSet<usize>>) {
        let update_vec = |vec: &mut [BoxInstance]| {
            for inst in vec.iter_mut() {
                if let Some(set) = isolated {
                    let is_in = inst.rod_id != u32::MAX && set.contains(&(inst.rod_id as usize));
                    if is_in {
                        inst.meta |= FLAG_ISOLATED;
                    } else {
                        inst.meta &= !FLAG_ISOLATED;
                    }
                } else {
                    inst.meta &= !FLAG_ISOLATED;
                }
            }
        };
        update_vec(&mut self.opaque_instances_cpu);
        update_vec(&mut self.knob_instances_cpu);
        update_vec(&mut self.pin_instances_cpu);
        update_vec(&mut self.clock_tine_instances_cpu);
        if !self.opaque_instances_cpu.is_empty() {
            self.queue.write_buffer(
                &self.opaque_instances,
                0,
                bytemuck::cast_slice(&self.opaque_instances_cpu),
            );
        }
        if !self.knob_instances_cpu.is_empty() {
            self.queue.write_buffer(
                &self.knob_instances,
                0,
                bytemuck::cast_slice(&self.knob_instances_cpu),
            );
        }
        if !self.pin_instances_cpu.is_empty() {
            self.queue.write_buffer(
                &self.pin_instances,
                0,
                bytemuck::cast_slice(&self.pin_instances_cpu),
            );
        }
        if !self.clock_tine_instances_cpu.is_empty() {
            self.queue.write_buffer(
                &self.clock_tine_instances,
                0,
                bytemuck::cast_slice(&self.clock_tine_instances_cpu),
            );
        }
    }

    /// Frames the 3D camera cleanly onto the resonant flywheel & eccentric camshaft drive.
    pub fn frame_flywheel(&mut self) {
        let span = ((self.bounds_max.y - self.bounds_min.y) * 0.75).clamp(6.0, 48.0);
        self.camera.frame_point(self.flywheel_shaft_center, span);
    }

    /// Renders an offscreen RGBA8 snapshot at `(width, height)` for Engineering Review Packages.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_rgba8(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
        width: u32,
        height: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let w = width.clamp(64, 2048);
        let h = height.clamp(64, 2048);
        let prev_w = self.width;
        let prev_h = self.height;
        self.width = w;
        self.height = h;

        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("steric_capture_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let (_msaa_tex, msaa_view) =
            alloc_msaa_color_target(&self.device, w, h, self.color_format, CAD_SAMPLE_COUNT);
        let (_depth, depth_view) = alloc_depth_target(&self.device, w, h, CAD_SAMPLE_COUNT);

        if self.gpu_sim.is_some() && scrub_frame.is_none() && !world.requires_cpu_solver() {
            self.upload_gpu_mode_uniforms(world, settings, true);
        } else {
            self.upload_dynamic_state(world, scrub_frame, settings, true);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_capture_encoder"),
            });
        let bg = settings
            .clear_color
            .unwrap_or_else(|| crate::theme::LatticeViewportPalette::clear_color(settings.is_dark));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("steric_capture_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    resolve_target: Some(&tex_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bg),
                        store: wgpu::StoreOp::Discard,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            if settings.build_plate_preview {
                if self.plate_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.plate_box_count);
                }
                if self.plate_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.plate_cyl_count);
                }
                if self.plate_cyl_y_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_y_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_cyl_y_instances.slice(..));
                    pass.set_index_buffer(self.cyl_y_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_y_mesh.index_count, 0, 0..self.plate_cyl_y_count);
                }
            } else {
                if self.opaque_count > 0 {
                    let mesh = if self.opaque_count > 16_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.opaque_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.opaque_count);
                }
                if self.knob_count > 0
                    && (self.knob_count <= 16_000 || self.camera.distance <= 180.0)
                {
                    let mesh = if self.knob_count > 16_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.knob_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.knob_count);
                }
                if self.pin_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.pin_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.pin_count);
                }
                if settings.show_flywheel && self.flywheel_rim_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.flywheel_rim_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_rim_instances.slice(..));
                    pass.set_index_buffer(
                        self.flywheel_rim_mesh.ib.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    pass.draw_indexed(
                        0..self.flywheel_rim_mesh.index_count,
                        0,
                        0..self.flywheel_rim_count,
                    );
                }
                if settings.show_flywheel && self.flywheel_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_y_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_y_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.cyl_y_mesh.index_count,
                        0,
                        0..self.flywheel_cyl_count,
                    );
                }
                if settings.show_flywheel && self.flywheel_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.flywheel_box_count);
                }
                if settings.show_flywheel && self.transmission_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.transmission_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.box_mesh.index_count,
                        0,
                        0..self.transmission_box_count,
                    );
                }
                if settings.show_flywheel && self.transmission_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.transmission_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.cyl_mesh.index_count,
                        0,
                        0..self.transmission_cyl_count,
                    );
                }
                if settings.show_flywheel
                    && self.clock_tine_count > 0
                    && (self.clock_tine_count <= 2_000 || self.camera.distance <= 140.0)
                {
                    let mesh = if self.clock_tine_count > 8_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.clock_tine_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.clock_tine_count);
                }
                if settings.guide_alpha > 0.01 && self.guide_count > 0 {
                    pass.set_pipeline(&self.guide_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.guide_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.guide_count);
                }
            }
        }

        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = u64::from(padded_bpr) * u64::from(h);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steric_capture_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.width = prev_w;
        self.height = prev_h;

        match rx.recv() {
            Ok(Ok(())) => {
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|e| format!("GPU snapshot map range failed: {e:?}"))?;
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                let is_bgra = matches!(
                    self.color_format,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
                );
                for row in 0..h as usize {
                    let start = row * padded_bpr as usize;
                    let row_slice = &mapped[start..start + unpadded_bpr as usize];
                    if is_bgra {
                        for px in row_slice.as_chunks::<4>().0 {
                            rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                        }
                    } else {
                        for px in row_slice.as_chunks::<4>().0 {
                            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                        }
                    }
                }
                drop(mapped);
                readback.unmap();
                Ok((w, h, rgba))
            }
            Ok(Err(e)) => Err(format!("GPU snapshot map failed: {e:?}")),
            Err(e) => Err(format!("GPU snapshot channel failed: {e}")),
        }
    }

    fn push_rigid_xform(&mut self, mat: Mat4, mat_rgba: [f32; 4]) -> Option<u32> {
        if self.hexapod_xforms_scratch.len() >= MAX_RIGID_TRANSFORMS {
            return None;
        }
        let idx = self.hexapod_xforms_scratch.len() as u32;
        self.hexapod_xforms_scratch.push(mat.to_cols_array_2d());
        self.hexapod_mats_scratch.push(mat_rgba);
        Some(idx)
    }

    fn has_author_preview(&self) -> bool {
        let p = &self.author_preview;
        p.show_grid
            || p.hover_grid_xy.is_some()
            || p.ghost_rod.is_some()
            || p.hover_crossing.is_some()
            || p.poke_marker.is_some()
    }

    fn upload_coupled_mechanisms(
        &mut self,
        world: &SimWorld,
        hex_snap: Option<&HexapodSnapshot>,
        mechs: &[MechanismSnapshot],
    ) {
        if hex_snap.is_none() && mechs.is_empty() && !self.has_author_preview() {
            self.hexapod_box_count = 0;
            self.hexapod_cyl_count = 0;
            self.hexapod_cyl_y_count = 0;
            self.hexapod_rim_count = 0;
            self.hexapod_octa_count = 0;
            return;
        }

        self.hexapod_xforms_scratch.clear();
        self.hexapod_mats_scratch.clear();
        self.hexapod_box_scratch.clear();
        self.hexapod_cyl_scratch.clear();
        self.hexapod_cyl_y_scratch.clear();
        self.hexapod_rim_scratch.clear();
        self.hexapod_octa_scratch.clear();

        if let Some(snap) = hex_snap {
            self.append_hexapod_instances(snap);
        }
        for mech in mechs {
            self.append_mechanism_instances(mech);
        }
        if self.has_author_preview() {
            self.append_author_preview_instances(world);
        }

        if !self.hexapod_xforms_scratch.is_empty() {
            let count = self.hexapod_xforms_scratch.len().min(MAX_RIGID_TRANSFORMS);
            self.queue.write_buffer(
                &self.rigid_transform_buf,
                0,
                bytemuck::cast_slice(&self.hexapod_xforms_scratch[..count]),
            );
            self.queue.write_buffer(
                &self.rigid_material_buf,
                0,
                bytemuck::cast_slice(&self.hexapod_mats_scratch[..count]),
            );
        }

        let box_n = self.hexapod_box_scratch.len().min(HEXAPOD_INST_CAP);
        self.hexapod_box_count = box_n as u32;
        if box_n > 0 {
            self.queue.write_buffer(
                &self.hexapod_box_instances,
                0,
                bytemuck::cast_slice(&self.hexapod_box_scratch[..box_n]),
            );
        }

        let cyl_n = self.hexapod_cyl_scratch.len().min(HEXAPOD_INST_CAP);
        self.hexapod_cyl_count = cyl_n as u32;
        if cyl_n > 0 {
            self.queue.write_buffer(
                &self.hexapod_cyl_instances,
                0,
                bytemuck::cast_slice(&self.hexapod_cyl_scratch[..cyl_n]),
            );
        }

        let cyl_y_n = self.hexapod_cyl_y_scratch.len().min(HEXAPOD_INST_CAP);
        self.hexapod_cyl_y_count = cyl_y_n as u32;
        if cyl_y_n > 0 {
            self.queue.write_buffer(
                &self.hexapod_cyl_y_instances,
                0,
                bytemuck::cast_slice(&self.hexapod_cyl_y_scratch[..cyl_y_n]),
            );
        }

        let rim_n = self.hexapod_rim_scratch.len().min(HEXAPOD_INST_CAP);
        self.hexapod_rim_count = rim_n as u32;
        if rim_n > 0 {
            self.queue.write_buffer(
                &self.hexapod_rim_instances,
                0,
                bytemuck::cast_slice(&self.hexapod_rim_scratch[..rim_n]),
            );
        }

        let octa_n = self.hexapod_octa_scratch.len().min(HEXAPOD_INST_CAP);
        self.hexapod_octa_count = octa_n as u32;
        if octa_n > 0 {
            self.queue.write_buffer(
                &self.hexapod_octa_instances,
                0,
                bytemuck::cast_slice(&self.hexapod_octa_scratch[..octa_n]),
            );
        }
    }

    /// Appends 3D visual feedback for Phase-1 authoring tools: snapped 2.5D grid, hovered grid
    /// crosshair, live ghost rod preview, crossing lock reticle, and tactile poke target marker.
    fn append_author_preview_instances(&mut self, world: &SimWorld) {
        let preview = self.author_preview.clone();
        let meta_custom = 3 | (KIND_HEXAPOD_FRAME << 4) | FLAG_CUSTOM_RIGID_MAT;

        if preview.show_grid {
            let gz = preview.grid_z - 0.22;
            let span = 12.0_f32;
            let line_t = 0.045_f32;
            let axis_t = 0.075_f32;
            if let Some(xf_grid) = self.push_rigid_xform(Mat4::IDENTITY, [0.24, 0.30, 0.38, 0.12]) {
                let mut v = -span;
                while v <= span + 0.01 {
                    if v.abs() > 0.1 {
                        self.hexapod_box_scratch.push(BoxInstance {
                            base_center: [0.0, v, gz],
                            size: [span * 2.0, line_t, line_t],
                            meta: meta_custom,
                            rod_id: xf_grid,
                            extra: 0.0,
                        });
                        self.hexapod_box_scratch.push(BoxInstance {
                            base_center: [v, 0.0, gz],
                            size: [line_t, span * 2.0, line_t],
                            meta: meta_custom,
                            rod_id: xf_grid,
                            extra: 0.0,
                        });
                    }
                    v += 2.0;
                }
            }
            if let Some(xf_axis) = self.push_rigid_xform(Mat4::IDENTITY, [0.30, 0.54, 0.80, 0.35]) {
                self.hexapod_box_scratch.push(BoxInstance {
                    base_center: [0.0, 0.0, gz + 0.01],
                    size: [span * 2.0, axis_t, axis_t],
                    meta: meta_custom,
                    rod_id: xf_axis,
                    extra: 0.0,
                });
                self.hexapod_box_scratch.push(BoxInstance {
                    base_center: [0.0, 0.0, gz + 0.01],
                    size: [axis_t, span * 2.0, axis_t],
                    meta: meta_custom,
                    rod_id: xf_axis,
                    extra: 0.0,
                });
            }
        }

        if let Some([hx, hy]) = preview.hover_grid_xy
            && let Some(xf_cur) = self.push_rigid_xform(Mat4::IDENTITY, [0.22, 0.84, 0.72, 0.75])
        {
            let gz = preview.grid_z;
            self.hexapod_box_scratch.push(BoxInstance {
                base_center: [hx, hy, gz],
                size: [0.70, 0.08, 0.08],
                meta: meta_custom,
                rod_id: xf_cur,
                extra: 0.0,
            });
            self.hexapod_box_scratch.push(BoxInstance {
                base_center: [hx, hy, gz],
                size: [0.08, 0.70, 0.08],
                meta: meta_custom,
                rod_id: xf_cur,
                extra: 0.0,
            });
        }

        if let Some(ghost) = preview.ghost_rod {
            let tint = match ghost.role {
                RodRole::Input => [0.28, 0.64, 0.98, 0.72],
                RodRole::Output => [0.20, 0.82, 0.64, 0.72],
                RodRole::Logic | RodRole::ClockBar => [0.92, 0.72, 0.28, 0.72],
            };
            if let Some(xf_ghost) = self.push_rigid_xform(Mat4::IDENTITY, tint) {
                let (center, size) = match ghost.axis {
                    Axis::X => (
                        [
                            ghost.origin[0] + 0.5 * ghost.length,
                            ghost.origin[1],
                            ghost.origin[2],
                        ],
                        [ghost.length, ghost.cross_section[0], ghost.cross_section[1]],
                    ),
                    Axis::Y => (
                        [
                            ghost.origin[0],
                            ghost.origin[1] + 0.5 * ghost.length,
                            ghost.origin[2],
                        ],
                        [ghost.cross_section[0], ghost.length, ghost.cross_section[1]],
                    ),
                    Axis::Z => (
                        [
                            ghost.origin[0],
                            ghost.origin[1],
                            ghost.origin[2] + 0.5 * ghost.length,
                        ],
                        [ghost.cross_section[0], ghost.cross_section[1], ghost.length],
                    ),
                };
                self.hexapod_box_scratch.push(BoxInstance {
                    base_center: center,
                    size,
                    meta: meta_custom,
                    rod_id: xf_ghost,
                    extra: 0.0,
                });
            }
        }

        if let Some(hit) = preview.hover_crossing {
            let col = if hit.existing_interlock.is_some() {
                [0.24, 0.82, 0.95, 0.88]
            } else {
                [0.96, 0.74, 0.24, 0.88]
            };
            if let Some(xf_hit) = self.push_rigid_xform(Mat4::IDENTITY, col) {
                self.hexapod_octa_scratch.push(BoxInstance {
                    base_center: [hit.world_xy[0], hit.world_xy[1], 0.26],
                    size: [0.64, 0.64, 0.72],
                    meta: meta_custom,
                    rod_id: xf_hit,
                    extra: 0.0,
                });
                self.hexapod_cyl_scratch.push(BoxInstance {
                    base_center: [hit.world_xy[0], hit.world_xy[1], 0.26],
                    size: [0.95, 0.95, 0.10],
                    meta: meta_custom,
                    rod_id: xf_hit,
                    extra: 0.0,
                });
            }
        }

        if let Some((rod_idx, target_q, blocked)) = preview.poke_marker
            && let Some(rod) = world.spec().rods.get(rod_idx)
        {
            let actual_q = world.rod_snapshot(rod_idx).map_or(0.0, |s| s.q as f32);
            let dir = Vec3::from_array(rod.axis.unit_vec());
            let base_mid = Vec3::from_array(rod.origin) + dir * (0.5 * rod.length);
            let cur_pos = base_mid + dir * actual_q;
            let tgt_pos = base_mid + dir * target_q;
            let col = if blocked {
                [0.96, 0.36, 0.34, 0.95]
            } else {
                [0.20, 0.88, 0.72, 0.85]
            };
            if let Some(xf_poke) = self.push_rigid_xform(Mat4::IDENTITY, col) {
                self.hexapod_octa_scratch.push(BoxInstance {
                    base_center: [tgt_pos.x, tgt_pos.y, tgt_pos.z + 0.42],
                    size: [0.46, 0.46, 0.56],
                    meta: meta_custom,
                    rod_id: xf_poke,
                    extra: 0.0,
                });
                let delta = tgt_pos - cur_pos;
                let dist = delta.length();
                if dist > 0.04 {
                    let mid = 0.5 * (cur_pos + tgt_pos);
                    let bar_sz = match rod.axis {
                        Axis::X => [dist, 0.10, 0.10],
                        Axis::Y => [0.10, dist, 0.10],
                        Axis::Z => [0.10, 0.10, dist],
                    };
                    self.hexapod_box_scratch.push(BoxInstance {
                        base_center: [mid.x, mid.y, mid.z + 0.42],
                        size: bar_sz,
                        meta: meta_custom,
                        rod_id: xf_poke,
                        extra: 0.0,
                    });
                }
            }
        }
    }

    fn append_hexapod_instances(&mut self, snap: &HexapodSnapshot) {
        let meta_frame = 3 | (KIND_HEXAPOD_FRAME << 4);
        let meta_outer = 3 | (KIND_HEXAPOD_STRUT_OUTER << 4);
        let meta_inner = 3 | (KIND_HEXAPOD_STRUT_INNER << 4);
        let meta_stylus = 3 | (KIND_HEXAPOD_STYLUS << 4);
        let default_mat = [0.32_f32, 0.37, 0.45, 0.0];

        let r_base = snap.base_radius.max(2.0);
        let r_plat = snap.platform_radius.max(1.4);
        let ring_thick = (r_base * 0.14).clamp(0.32, 2.2);
        let rail_w = (r_base * 0.16).clamp(0.35, 2.4);
        let rail_h = (r_base * 0.18).clamp(0.38, 2.6);

        let [rx_min, rx_max, ry_min, ry_max] = snap.rail_bounds_xy;
        let rx_mid = 0.5 * (rx_min + rx_max);
        let ry_mid = 0.5 * (ry_min + ry_max);
        let rx_len = (rx_max - rx_min).max(2.0) + rail_w * 2.0;
        let ry_len = (ry_max - ry_min).max(2.0) + rail_w * 1.4;

        let z_rail = snap.base_z + ring_thick * 0.5 + rail_h * 1.55;
        let z_bridge = z_rail - rail_h * 0.55;
        let z_floor = self.bounds_min.z - 0.6;
        let col_h = (z_rail - z_floor).max(1.0);
        let col_z_mid = 0.5 * (z_floor + z_rail);

        // Transform 0: Static overhead gantry rails + 4 corner stanchion columns.
        let Some(xf_static) = self.push_rigid_xform(Mat4::IDENTITY, default_mat) else {
            return;
        };

        for &y_rail in &[ry_min, ry_max] {
            self.hexapod_box_scratch.push(BoxInstance {
                base_center: [rx_mid, y_rail, z_rail],
                size: [rx_len, rail_w, rail_h],
                meta: meta_frame,
                rod_id: xf_static,
                extra: 0.0,
            });
        }
        for &x_col in &[rx_min, rx_max] {
            for &y_col in &[ry_min, ry_max] {
                self.hexapod_box_scratch.push(BoxInstance {
                    base_center: [x_col, y_col, col_z_mid],
                    size: [rail_w, rail_w, col_h],
                    meta: meta_frame,
                    rod_id: xf_static,
                    extra: 0.0,
                });
                self.hexapod_box_scratch.push(BoxInstance {
                    base_center: [x_col, y_col, z_floor + rail_w * 0.25],
                    size: [rail_w * 2.2, rail_w * 2.2, rail_w * 0.5],
                    meta: meta_frame,
                    rod_id: xf_static,
                    extra: 0.0,
                });
            }
        }

        // Transform 1: Moving Y-axis overhead bridge beam sliding along X.
        let Some(xf_bridge) = self.push_rigid_xform(
            Mat4::from_translation(Vec3::new(snap.gantry_xy[0], 0.0, 0.0)),
            default_mat,
        ) else {
            return;
        };
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, ry_mid, z_bridge],
            size: [rail_w * 1.25, ry_len, rail_h * 0.95],
            meta: meta_frame,
            rod_id: xf_bridge,
            extra: 0.0,
        });
        for &y_end in &[ry_min, ry_max] {
            self.hexapod_box_scratch.push(BoxInstance {
                base_center: [0.0, y_end, z_rail],
                size: [rail_w * 2.2, rail_w * 1.6, rail_h * 1.35],
                meta: meta_frame,
                rod_id: xf_bridge,
                extra: 0.0,
            });
        }

        // Transform 2: Sliding XY carriage saddle + upper Stewart base ring structure.
        let m_carriage =
            Mat4::from_translation(Vec3::new(snap.gantry_xy[0], snap.gantry_xy[1], snap.base_z));
        let Some(xf_carriage) = self.push_rigid_xform(m_carriage, default_mat) else {
            return;
        };
        let z_saddle = (z_bridge - snap.base_z).max(0.4);
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, z_saddle],
            size: [rail_w * 2.1, rail_w * 2.4, rail_h * 1.35],
            meta: meta_frame,
            rod_id: xf_carriage,
            extra: 0.0,
        });
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.5 * z_saddle],
            size: [r_base * 0.42, r_base * 0.42, z_saddle],
            meta: meta_frame,
            rod_id: xf_carriage,
            extra: 0.0,
        });
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [r_base * 1.88, ring_thick * 0.65, ring_thick * 0.62],
            meta: meta_frame,
            rod_id: xf_carriage,
            extra: 0.0,
        });
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [ring_thick * 0.65, r_base * 1.88, ring_thick * 0.62],
            meta: meta_frame,
            rod_id: xf_carriage,
            extra: 0.0,
        });

        // Transform 3: Hollow upper base ring (flywheel_rim_mesh rotated +90 deg X to lie in XY).
        let m_ring_rot = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let Some(xf_base_ring) = self.push_rigid_xform(m_carriage * m_ring_rot, default_mat) else {
            return;
        };
        self.hexapod_rim_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [2.0 * r_base * 1.06, ring_thick, 2.0 * r_base * 1.06],
            meta: meta_frame,
            rod_id: xf_base_ring,
            extra: 0.0,
        });

        // Transform 4: Lower 6-DOF moving Stewart platform + diamondoid pusher stylus.
        let plat_center = Vec3::from_array(snap.platform_center);
        let plat_rot = Mat4::from_euler(
            EulerRot::XYZ,
            snap.platform_tilt_rad[0],
            snap.platform_tilt_rad[1],
            0.0,
        );
        let m_plat = Mat4::from_translation(plat_center) * plat_rot;
        let Some(xf_plat) = self.push_rigid_xform(m_plat, default_mat) else {
            return;
        };

        // Crossed truss ribs + central collet hub.
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [r_plat * 1.86, ring_thick * 0.56, ring_thick * 0.52],
            meta: meta_frame,
            rod_id: xf_plat,
            extra: 0.0,
        });
        self.hexapod_box_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [ring_thick * 0.56, r_plat * 1.86, ring_thick * 0.52],
            meta: meta_frame,
            rod_id: xf_plat,
            extra: 0.0,
        });
        self.hexapod_cyl_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [r_plat * 0.34, r_plat * 0.34, ring_thick * 1.35],
            meta: meta_inner,
            rod_id: xf_plat,
            extra: 0.0,
        });

        // Diamondoid pusher stylus shaft + faceted contact tip (glows amber/coral under contact load).
        let contact_f = snap.contact_force_reduced;
        let stylus_len = snap.stylus_length.max(1.0);
        let shaft_d = (r_base * 0.085).clamp(0.28, 1.45);
        let tip_w = (r_base * 0.145).clamp(0.46, 2.25);
        let tip_h = (r_base * 0.22).clamp(0.62, 3.10);
        let shaft_len = (stylus_len - 0.32 * tip_h).max(0.5);
        self.hexapod_cyl_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, -0.5 * shaft_len],
            size: [shaft_d, shaft_d, shaft_len],
            meta: meta_stylus,
            rod_id: xf_plat,
            extra: contact_f,
        });
        self.hexapod_octa_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, -stylus_len],
            size: [tip_w, tip_w, tip_h],
            meta: meta_stylus,
            rod_id: xf_plat,
            extra: contact_f,
        });

        // Transform 5: Lower hollow platform ring.
        let Some(xf_plat_ring) = self.push_rigid_xform(m_plat * m_ring_rot, default_mat) else {
            return;
        };
        self.hexapod_rim_scratch.push(BoxInstance {
            base_center: [0.0, 0.0, 0.0],
            size: [2.0 * r_plat * 1.06, ring_thick * 0.86, 2.0 * r_plat * 1.06],
            meta: meta_frame,
            rod_id: xf_plat_ring,
            extra: 0.0,
        });

        // Transforms 6..12: Six exact 6-DOF telescoping CNT Stewart struts + spherical joint collars.
        let r_out = (r_base * 0.052).clamp(0.16, 1.02);
        let r_in = r_out * 0.64;
        for strut in &snap.struts {
            let b = Vec3::from_array(strut.base_anchor);
            let p = Vec3::from_array(strut.platform_anchor);
            let delta = p - b;
            let len = delta.length().max(0.05);
            let dir = delta / len;
            let q_rot = if dir.z < -0.9999 {
                Quat::from_rotation_x(std::f32::consts::PI)
            } else {
                Quat::from_rotation_arc(Vec3::Z, dir)
            };
            let Some(xf_strut) =
                self.push_rigid_xform(Mat4::from_rotation_translation(q_rot, b), default_mat)
            else {
                break;
            };

            let sleeve_len = len * 0.56;
            let piston_len = len * 0.66;
            self.hexapod_cyl_scratch.push(BoxInstance {
                base_center: [0.0, 0.0, 0.5 * sleeve_len],
                size: [2.0 * r_out, 2.0 * r_out, sleeve_len],
                meta: meta_outer,
                rod_id: xf_strut,
                extra: 0.0,
            });
            self.hexapod_cyl_scratch.push(BoxInstance {
                base_center: [0.0, 0.0, len - 0.5 * piston_len],
                size: [2.0 * r_in, 2.0 * r_in, piston_len],
                meta: meta_inner,
                rod_id: xf_strut,
                extra: 0.0,
            });
            // Upper & lower joint clevis collars.
            self.hexapod_cyl_scratch.push(BoxInstance {
                base_center: [0.0, 0.0, 0.0],
                size: [2.3 * r_out, 2.3 * r_out, 1.45 * r_out],
                meta: meta_inner,
                rod_id: xf_strut,
                extra: 0.0,
            });
            self.hexapod_cyl_scratch.push(BoxInstance {
                base_center: [0.0, 0.0, len],
                size: [2.3 * r_out, 2.3 * r_out, 1.45 * r_out],
                meta: meta_inner,
                rod_id: xf_strut,
                extra: 0.0,
            });
        }
    }

    fn append_mechanism_instances(&mut self, mech: &MechanismSnapshot) {
        let meta_frame = 3 | (KIND_HEXAPOD_FRAME << 4);
        let meta_custom = 3 | (KIND_HEXAPOD_FRAME << 4) | FLAG_CUSTOM_RIGID_MAT;
        let meta_inner = 3 | (KIND_HEXAPOD_STRUT_INNER << 4);
        let meta_outer = 3 | (KIND_HEXAPOD_STRUT_OUTER << 4);

        match mech {
            MechanismSnapshot::SortingRotor {
                mount_pos,
                axis,
                radius_stroke,
                thickness_stroke,
                pocket_count,
                theta_rad,
                clutch_engaged,
                color_rgb,
                drive_rod_pos,
                ..
            } => {
                let c = Vec3::from_array(*mount_pos);
                let r = radius_stroke.max(1.5);
                let h = thickness_stroke.max(0.6);
                let eng = clutch_engaged.clamp(0.0, 1.0);
                let axis_align = match axis {
                    Axis::Z => Mat4::IDENTITY,
                    Axis::X => Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    Axis::Y => Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                };
                let m_base = Mat4::from_translation(c) * axis_align;
                let m_spin = m_base * Mat4::from_rotation_z(*theta_rad);
                let m_ring_rot = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);

                let clutch_glow = 0.08 + 0.65 * eng;
                let collar_col = [
                    0.26 + (color_rgb[0] - 0.26) * eng,
                    0.30 + (color_rgb[1] - 0.30) * eng,
                    0.36 + (color_rgb[2] - 0.36) * eng,
                    clutch_glow,
                ];
                if let Some(xf_housing) = self.push_rigid_xform(m_base, collar_col) {
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, -h * 0.72],
                        size: [r * 1.45, r * 1.45, h * 0.44],
                        meta: meta_frame,
                        rod_id: xf_housing,
                        extra: 0.0,
                    });
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, h * 0.58],
                        size: [r * 0.42, r * 0.42, h * 0.34],
                        meta: meta_custom,
                        rod_id: xf_housing,
                        extra: 0.0,
                    });
                }

                let wheel_mat = [color_rgb[0], color_rgb[1], color_rgb[2], 0.14 + 0.42 * eng];
                if let Some(xf_ring) = self.push_rigid_xform(m_spin * m_ring_rot, wheel_mat) {
                    self.hexapod_rim_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.0],
                        size: [2.0 * r, h, 2.0 * r],
                        meta: meta_custom,
                        rod_id: xf_ring,
                        extra: 0.0,
                    });
                }

                let pocket_mat = [
                    (color_rgb[0] * 1.15).min(1.0),
                    (color_rgb[1] * 1.15).min(1.0),
                    (color_rgb[2] * 1.15).min(1.0),
                    0.20 + 0.72 * eng,
                ];
                if let Some(xf_spin) = self.push_rigid_xform(m_spin, pocket_mat) {
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.0],
                        size: [r * 0.38, r * 0.38, h * 1.18],
                        meta: meta_inner,
                        rod_id: xf_spin,
                        extra: 0.0,
                    });
                    let spoke_w = (r * 0.12).clamp(0.32, 1.4);
                    self.hexapod_box_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.0],
                        size: [r * 1.66, spoke_w, h * 0.56],
                        meta: meta_inner,
                        rod_id: xf_spin,
                        extra: 0.0,
                    });
                    self.hexapod_box_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.0],
                        size: [spoke_w, r * 1.66, h * 0.56],
                        meta: meta_inner,
                        rod_id: xf_spin,
                        extra: 0.0,
                    });

                    let n_pockets = (*pocket_count).clamp(4, 16) as usize;
                    let pocket_s = (r * 0.24).clamp(0.45, 2.4);
                    for p in 0..n_pockets {
                        let a = (p as f32) * std::f32::consts::TAU / (n_pockets as f32);
                        let (sa, ca) = a.sin_cos();
                        self.hexapod_octa_scratch.push(BoxInstance {
                            base_center: [r * 0.98 * ca, r * 0.98 * sa, 0.0],
                            size: [pocket_s, pocket_s, h * 0.78],
                            meta: meta_custom,
                            rod_id: xf_spin,
                            extra: 0.0,
                        });
                    }
                }
                if let Some(rod_p) = drive_rod_pos {
                    let rp = Vec3::from_array(*rod_p);
                    let to_rod_x = (rp.x - c.x).signum();
                    let clutch_yoke = Vec3::new(c.x + to_rod_x * r * 0.72, c.y, c.z - h * 0.50);
                    self.append_drive_linkage(rp, clutch_yoke, *color_rgb, eng);
                }
            }
            MechanismSnapshot::LinearValve {
                mount_pos,
                axis,
                stroke_length,
                housing_size,
                position_stroke,
                open_fraction,
                color_rgb,
                drive_rod_pos,
                ..
            } => {
                let c = Vec3::from_array(*mount_pos);
                let d = Vec3::from_array(axis.unit_vec());
                let dir = d * if *stroke_length < 0.0 { -1.0 } else { 1.0 };
                let hs = Vec3::from_array(*housing_size);
                let open = open_fraction.clamp(0.0, 1.0);

                if let Some(xf_house) =
                    self.push_rigid_xform(Mat4::from_translation(c), [0.30, 0.35, 0.42, 0.0])
                {
                    self.hexapod_box_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.0],
                        size: hs.to_array(),
                        meta: meta_frame,
                        rod_id: xf_house,
                        extra: 0.0,
                    });
                    let port_r = hs.z.min(hs.x).min(hs.y) * 0.42;
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, hs.z * 0.62],
                        size: [port_r * 1.4, port_r * 1.4, hs.z * 0.42],
                        meta: meta_inner,
                        rod_id: xf_house,
                        extra: 0.0,
                    });
                }

                let piston_pos = c + d * (*position_stroke);
                let piston_mat = [color_rgb[0], color_rgb[1], color_rgb[2], 0.12 + 0.68 * open];
                if let Some(xf_piston) =
                    self.push_rigid_xform(Mat4::from_translation(piston_pos), piston_mat)
                {
                    let len = stroke_length.abs().max(2.0);
                    let shaft_sz = match axis {
                        Axis::X => [len * 1.15, hs.y * 0.46, hs.z * 0.46],
                        Axis::Y => [hs.x * 0.46, len * 1.15, hs.z * 0.46],
                        Axis::Z => [hs.x * 0.46, hs.y * 0.46, len * 1.15],
                    };
                    self.hexapod_box_scratch.push(BoxInstance {
                        base_center: (dir * (0.45 * len)).to_array(),
                        size: shaft_sz,
                        meta: meta_custom,
                        rod_id: xf_piston,
                        extra: 0.0,
                    });
                    let cap_s = hs.z.max(1.2) * 0.65;
                    self.hexapod_octa_scratch.push(BoxInstance {
                        base_center: (dir * (len * 1.02)).to_array(),
                        size: [cap_s, cap_s, cap_s],
                        meta: meta_custom,
                        rod_id: xf_piston,
                        extra: 0.0,
                    });
                }
                if let Some(rod_p) = drive_rod_pos {
                    let rp = Vec3::from_array(*rod_p);
                    let to_rod_x = (rp.x - c.x).signum();
                    let inlet = Vec3::new(c.x + to_rod_x * hs.x * 0.50, c.y, c.z - hs.z * 0.15);
                    self.append_drive_linkage(rp, inlet, *color_rgb, open);
                }
            }
            MechanismSnapshot::ArticulatedArm {
                active,
                base_pos,
                shoulder_pos,
                elbow_pos,
                wrist_pos,
                tip_pos,
                turret_yaw_rad,
                color_rgb,
                drive_rod_pos,
                ..
            } => {
                let b = Vec3::from_array(*base_pos);
                let s = Vec3::from_array(*shoulder_pos);
                let e = Vec3::from_array(*elbow_pos);
                let w = Vec3::from_array(*wrist_pos);
                let t = Vec3::from_array(*tip_pos);
                let scale_ref = (s.distance(e).max(e.distance(w))).max(4.0);
                let link_d = (scale_ref * 0.13).clamp(0.45, 2.6);
                let glow = if *active { 0.68 } else { 0.10 };
                let accent_mat = [color_rgb[0], color_rgb[1], color_rgb[2], glow];

                let m_turret = Mat4::from_translation(b) * Mat4::from_rotation_z(*turret_yaw_rad);
                if let Some(xf_base) = self.push_rigid_xform(m_turret, accent_mat) {
                    let ped_h = (s.z - b.z).max(1.0);
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.25 * link_d],
                        size: [link_d * 3.4, link_d * 3.4, link_d * 0.7],
                        meta: meta_frame,
                        rod_id: xf_base,
                        extra: 0.0,
                    });
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, 0.5 * ped_h],
                        size: [link_d * 1.65, link_d * 1.65, ped_h],
                        meta: meta_outer,
                        rod_id: xf_base,
                        extra: 0.0,
                    });
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, ped_h],
                        size: [link_d * 2.1, link_d * 2.1, link_d * 1.4],
                        meta: meta_custom,
                        rod_id: xf_base,
                        extra: 0.0,
                    });
                }

                for &(p0, p1, is_upper) in &[(s, e, true), (e, w, false)] {
                    let delta = p1 - p0;
                    let len = delta.length().max(0.1);
                    let dir = delta / len;
                    let q_rot = if dir.z < -0.9999 {
                        Quat::from_rotation_x(std::f32::consts::PI)
                    } else {
                        Quat::from_rotation_arc(Vec3::Z, dir)
                    };
                    if let Some(xf_seg) = self
                        .push_rigid_xform(Mat4::from_rotation_translation(q_rot, p0), accent_mat)
                    {
                        let d_seg = if is_upper {
                            link_d * 1.1
                        } else {
                            link_d * 0.88
                        };
                        self.hexapod_cyl_scratch.push(BoxInstance {
                            base_center: [0.0, 0.0, 0.5 * len],
                            size: [d_seg, d_seg, len],
                            meta: if is_upper { meta_outer } else { meta_inner },
                            rod_id: xf_seg,
                            extra: 0.0,
                        });
                        self.hexapod_cyl_scratch.push(BoxInstance {
                            base_center: [0.0, 0.0, len],
                            size: [d_seg * 1.65, d_seg * 1.65, d_seg * 1.25],
                            meta: meta_custom,
                            rod_id: xf_seg,
                            extra: 0.0,
                        });
                    }
                }

                let m_wrist = Mat4::from_translation(w) * Mat4::from_rotation_z(*turret_yaw_rad);
                if let Some(xf_wrist) = self.push_rigid_xform(m_wrist, accent_mat) {
                    let w_len = (w.z - t.z).max(0.8);
                    self.hexapod_cyl_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, -0.5 * w_len],
                        size: [link_d * 0.65, link_d * 0.65, w_len],
                        meta: meta_custom,
                        rod_id: xf_wrist,
                        extra: 0.0,
                    });
                    self.hexapod_octa_scratch.push(BoxInstance {
                        base_center: [0.0, 0.0, -w_len],
                        size: [link_d * 1.35, link_d * 1.35, link_d * 1.6],
                        meta: meta_custom,
                        rod_id: xf_wrist,
                        extra: 0.0,
                    });
                    for &side in &[-1.0_f32, 1.0_f32] {
                        self.hexapod_box_scratch.push(BoxInstance {
                            base_center: [0.0, side * link_d * 0.72, -w_len - link_d * 0.35],
                            size: [link_d * 0.38, link_d * 0.28, link_d * 1.15],
                            meta: meta_inner,
                            rod_id: xf_wrist,
                            extra: 0.0,
                        });
                    }
                }
                if let Some(rod_p) = drive_rod_pos {
                    let rp = Vec3::from_array(*rod_p);
                    let cam = Vec3::new(b.x, b.y, b.z + 2.4);
                    self.append_drive_linkage(rp, cam, *color_rgb, if *active { 1.0 } else { 0.0 });
                }
            }
            MechanismSnapshot::CustomVisualRig {
                anchor_pos,
                anchor_euler_rad,
                primitives,
                ..
            } => {
                let m_parent = Mat4::from_translation(Vec3::from_array(*anchor_pos))
                    * Mat4::from_euler(
                        EulerRot::XYZ,
                        anchor_euler_rad[0],
                        anchor_euler_rad[1],
                        anchor_euler_rad[2],
                    );
                for prim in primitives {
                    let m_local = Mat4::from_translation(Vec3::from_array(prim.local_center))
                        * Mat4::from_euler(
                            EulerRot::XYZ,
                            prim.local_euler_rad[0],
                            prim.local_euler_rad[1],
                            prim.local_euler_rad[2],
                        );
                    let mat_rgba = [
                        prim.color_rgb[0],
                        prim.color_rgb[1],
                        prim.color_rgb[2],
                        prim.glow.clamp(0.0, 1.0),
                    ];
                    let Some(xf) = self.push_rigid_xform(m_parent * m_local, mat_rgba) else {
                        break;
                    };
                    let inst = BoxInstance {
                        base_center: [0.0; 3],
                        size: prim.size,
                        meta: meta_custom,
                        rod_id: xf,
                        extra: 0.0,
                    };
                    match prim.shape {
                        VisualShape::Box => self.hexapod_box_scratch.push(inst),
                        VisualShape::CylinderZ => self.hexapod_cyl_scratch.push(inst),
                        VisualShape::CylinderY => self.hexapod_cyl_y_scratch.push(inst),
                        VisualShape::RingY => self.hexapod_rim_scratch.push(inst),
                        VisualShape::Octahedron => self.hexapod_octa_scratch.push(inst),
                    }
                }
            }
        }
    }

    /// Renders a physical diamondoid mechanical drive linkage (lug clevis collar, Z-riser,
    /// orthogonal pushrod + bellcrank pivot pins, and target clutch/spool yoke) directly
    /// connecting a live moving output rod to its coupled external mechanism.
    fn append_drive_linkage(
        &mut self,
        rod_pos: Vec3,
        target_pos: Vec3,
        color_rgb: [f32; 3],
        active_frac: f32,
    ) {
        let act = active_frac.clamp(0.0, 1.0);
        let meta_custom = 3 | (KIND_HEXAPOD_FRAME << 4) | FLAG_CUSTOM_RIGID_MAT;
        let meta_inner = 3 | (KIND_HEXAPOD_STRUT_INNER << 4);
        let mat = [
            0.34 + (color_rgb[0] - 0.34) * (0.35 + 0.65 * act),
            0.39 + (color_rgb[1] - 0.39) * (0.35 + 0.65 * act),
            0.47 + (color_rgb[2] - 0.47) * (0.35 + 0.65 * act),
            0.06 + 0.62 * act,
        ];
        let Some(xf) = self.push_rigid_xform(Mat4::IDENTITY, mat) else {
            return;
        };

        let bar = 1.05_f32;
        let collar = 2.0_f32;
        let z_bus = (rod_pos.z + 2.2).max(target_pos.z);

        // 1. Live lug clevis collar riding on the driving output rod + short Z riser pin.
        self.hexapod_cyl_scratch.push(BoxInstance {
            base_center: [rod_pos.x, rod_pos.y, rod_pos.z + 0.35],
            size: [collar, collar, 1.4],
            meta: meta_custom,
            rod_id: xf,
            extra: 0.0,
        });
        let rise_h = (z_bus - rod_pos.z).abs().max(0.4);
        self.hexapod_cyl_scratch.push(BoxInstance {
            base_center: [rod_pos.x, rod_pos.y, 0.5 * (rod_pos.z + z_bus)],
            size: [bar * 0.9, bar * 0.9, rise_h],
            meta: meta_inner,
            rod_id: xf,
            extra: 0.0,
        });

        // 2. Orthogonal bellcrank pushrod bus: X run out of die -> bellcrank pivot -> Y run -> X into yoke.
        let elbow_x = rod_pos.x + 0.52 * (target_pos.x - rod_pos.x);
        let push_box = |scratch: &mut Vec<BoxInstance>, a: Vec3, b: Vec3| {
            let mid = 0.5 * (a + b);
            let dx = (b.x - a.x).abs();
            let dy = (b.y - a.y).abs();
            let dz = (b.z - a.z).abs();
            if dx.max(dy).max(dz) < 0.15 {
                return;
            }
            scratch.push(BoxInstance {
                base_center: mid.to_array(),
                size: [dx.max(bar), dy.max(bar), dz.max(bar * 0.85)],
                meta: meta_custom,
                rod_id: xf,
                extra: 0.0,
            });
        };

        let p0 = Vec3::new(rod_pos.x, rod_pos.y, z_bus);
        let p1 = Vec3::new(elbow_x, rod_pos.y, z_bus);
        let p2 = Vec3::new(elbow_x, target_pos.y, z_bus);
        let p3 = Vec3::new(target_pos.x, target_pos.y, z_bus);

        if (target_pos.y - rod_pos.y).abs() < 1.2 {
            push_box(&mut self.hexapod_box_scratch, p0, p3);
        } else {
            push_box(&mut self.hexapod_box_scratch, p0, p1);
            push_box(&mut self.hexapod_box_scratch, p1, p2);
            push_box(&mut self.hexapod_box_scratch, p2, p3);
            for &piv in &[p1, p2] {
                self.hexapod_cyl_scratch.push(BoxInstance {
                    base_center: piv.to_array(),
                    size: [collar * 1.15, collar * 1.15, bar * 1.7],
                    meta: meta_inner,
                    rod_id: xf,
                    extra: 0.0,
                });
            }
        }

        // 3. Drop pin & yoke collar into the mechanism's clutch fork / valve spool / turret cam.
        let drop_h = (z_bus - target_pos.z).abs();
        if drop_h > 0.25 {
            self.hexapod_cyl_scratch.push(BoxInstance {
                base_center: [target_pos.x, target_pos.y, 0.5 * (z_bus + target_pos.z)],
                size: [bar * 0.95, bar * 0.95, drop_h],
                meta: meta_inner,
                rod_id: xf,
                extra: 0.0,
            });
        }
        self.hexapod_cyl_scratch.push(BoxInstance {
            base_center: target_pos.to_array(),
            size: [collar * 1.3, collar * 1.3, bar * 1.6],
            meta: meta_custom,
            rod_id: xf,
            extra: 0.0,
        });
    }

    fn upload_dynamic_state(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
        enable_aa: bool,
    ) {
        let rod_count = world.spec().rods.len();
        if rod_count > self.rod_state_cap {
            self.rod_state_cap = rod_count.next_power_of_two().max(64);
            self.rod_state_buf = create_rod_state_buf(&self.device, self.rod_state_cap);
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.rod_state_buf,
                &self.rigid_transform_buf,
                &self.rigid_material_buf,
            );
            self.using_gpu_rod_binding = false;
        } else if self.using_gpu_rod_binding {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.rod_state_buf,
                &self.rigid_transform_buf,
                &self.rigid_material_buf,
            );
            self.using_gpu_rod_binding = false;
        }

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
            let diss_out = if settings.color_mode == ColorMode::JamMargin {
                self.jam_risk_by_rod.get(i).copied().unwrap_or(-1.0)
            } else {
                diss_rate
            };
            self.rod_states_scratch.push(RodGpuState {
                q,
                steric_force,
                diss_rate: diss_out,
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
            let explode_bits = z_explode_layer(c.world_anchor[2]) << EXPLODE_LAYER_SHIFT;
            self.contact_scratch.push(BoxInstance {
                base_center: c.world_anchor,
                size: [s, s, s],
                meta: 3 | (3 << 4) | explode_bits, // axis=Static, kind=Contact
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
        let (eff_bmin, eff_bmax) = if self.author_preview.show_grid {
            (
                self.bounds_min.min(Vec3::new(-14.0, -14.0, -2.0)),
                self.bounds_max.max(Vec3::new(14.0, 14.0, 3.0)),
            )
        } else {
            (self.bounds_min, self.bounds_max)
        };
        let (clip_min, clip_max) = compute_clip_bounds(eff_bmin, eff_bmax, settings);

        // Update animated 3D overhead XY gantry, 6-DOF Stewart hexapod, coupled external
        // nanomechanical assemblies, and active 3D authoring overlays.
        let hex_snap = scrub_frame
            .and_then(|tf| tf.hexapod.as_ref())
            .cloned()
            .or_else(|| world.hexapod_snapshot());
        let mech_snaps =
            scrub_frame.map_or_else(|| world.mechanism_snapshots(), |tf| tf.mechanisms.clone());
        self.upload_coupled_mechanisms(world, hex_snap.as_ref(), &mech_snaps);

        // Update animated 3D flywheel & camshaft rotation angle and normalized speed deviation
        // directly in uniforms (zero per-frame instance buffer reallocations).
        let (fw_theta, fw_omega_dev) = compute_flywheel_kinematics(world, scrub_frame);
        let (phase_disp_lo, phase_disp_hi) = if scrub_frame.is_none()
            && let Some(bars) = world.clock_bar_displacements()
        {
            (
                [bars[0], bars[1], bars[2], bars[3]],
                [bars[4], bars[5], bars[6], bars[7]],
            )
        } else {
            compute_phase_displacements(&world.clock(), fw_theta)
        };

        let wedged_phase_mask = compute_wedged_phase_mask(
            &world.clock(),
            world.clock_train_diagnostics().wedged_phase_mask,
            settings.color_mode == ColorMode::JamMargin,
        );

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
            flywheel_pose: [
                self.flywheel_shaft_center.x,
                self.flywheel_shaft_center.y,
                self.flywheel_shaft_center.z,
                fw_theta,
            ],
            flywheel_dyn: [
                fw_omega_dev,
                if self.flywheel_is_resonant { 1.0 } else { 0.0 },
                explode_step_strokes(settings),
                if settings.build_plate_preview {
                    1.0
                } else {
                    0.0
                },
            ],
            isolation: [
                settings.isolated_phase.map_or(-1.0, |p| p as f32),
                if settings.rod_isolation_active {
                    1.0
                } else {
                    0.0
                },
                if enable_aa {
                    2.0 * (0.5 * self.camera.fov_y).tan() / (self.height.max(1) as f32)
                } else {
                    0.0
                },
                2.4,
            ],
            selection_accent: [
                settings.selection_accent[0],
                settings.selection_accent[1],
                settings.selection_accent[2],
                1.0,
            ],
            phase_disp_lo,
            phase_disp_hi,
            clock_kin: [
                self.flywheel_cam_ecc,
                self.flywheel_shaft_center.x,
                self.flywheel_shaft_center.z,
                (wedged_phase_mask & 0x00ff_ffff) as f32,
            ],
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    fn upload_gpu_mode_uniforms(&self, world: &SimWorld, settings: ViewSettings, enable_aa: bool) {
        let Some(gpu) = self.gpu_sim.as_ref() else {
            return;
        };
        let ws = gpu.latest_world_state();
        let (fw_theta, fw_omega_dev) = match world.clock().drive_mode {
            ClockDriveMode::ResonantFlywheel { target_omega, .. } if gpu.is_resonant_flywheel() => {
                let theta = f64::from(ws.fw_theta).rem_euclid(std::f64::consts::TAU) as f32;
                let dev = ((f64::from(ws.fw_omega) - target_omega)
                    / target_omega.abs().max(1.0e-12)) as f32;
                (
                    if theta.is_finite() { theta } else { 0.0 },
                    if dev.is_finite() {
                        dev.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    },
                )
            }
            _ => (
                (gpu.current_phase_degrees().rem_euclid(360.0)).to_radians() as f32,
                0.0,
            ),
        };
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let vp = self.camera.view_proj(aspect);
        let eye = self.camera.eye();
        let (clip_min, clip_max) = compute_clip_bounds(self.bounds_min, self.bounds_max, settings);
        let (phase_disp_lo, phase_disp_hi) = if let Some(bars) = gpu.clock_bar_displacements() {
            (
                [bars[0], bars[1], bars[2], bars[3]],
                [bars[4], bars[5], bars[6], bars[7]],
            )
        } else {
            compute_phase_displacements(&world.clock(), fw_theta)
        };
        let gpu_wedged = compute_wedged_phase_mask(
            &world.clock(),
            gpu.clock_train_diagnostics().wedged_phase_mask,
            settings.color_mode == ColorMode::JamMargin,
        );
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
            flywheel_pose: [
                self.flywheel_shaft_center.x,
                self.flywheel_shaft_center.y,
                self.flywheel_shaft_center.z,
                fw_theta,
            ],
            flywheel_dyn: [
                fw_omega_dev,
                if self.flywheel_is_resonant { 1.0 } else { 0.0 },
                explode_step_strokes(settings),
                if settings.build_plate_preview {
                    1.0
                } else {
                    0.0
                },
            ],
            isolation: [
                settings.isolated_phase.map_or(-1.0, |p| p as f32),
                if settings.rod_isolation_active {
                    1.0
                } else {
                    0.0
                },
                if enable_aa {
                    2.0 * (0.5 * self.camera.fov_y).tan() / (self.height.max(1) as f32)
                } else {
                    0.0
                },
                2.4,
            ],
            selection_accent: [
                settings.selection_accent[0],
                settings.selection_accent[1],
                settings.selection_accent[2],
                1.0,
            ],
            phase_disp_lo,
            phase_disp_hi,
            clock_kin: [
                self.flywheel_cam_ecc,
                self.flywheel_shaft_center.x,
                self.flywheel_shaft_center.z,
                (gpu_wedged & 0x00ff_ffff) as f32,
            ],
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Renders one 3D frame, optionally stepping the shared zero-copy [`GpuSimWorld`] compute
    /// backend before issuing the instanced CAD render pass with zero CPU→GPU rod state upload.
    #[must_use]
    pub fn render_frame_with_gpu(
        &mut self,
        world: &SimWorld,
        scrub_frame: Option<&TraceFrame>,
        settings: ViewSettings,
        gpu_substeps: u32,
    ) -> wgpu::CommandBuffer {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("steric_cad_encoder"),
            });

        let use_gpu_zero_copy = self.gpu_sim.is_some()
            && scrub_frame.is_none()
            && !world.requires_cpu_solver()
            && settings.color_mode != ColorMode::JamMargin;
        if use_gpu_zero_copy {
            if !self.using_gpu_rod_binding
                && let Some(gpu) = &self.gpu_sim
            {
                self.bind_group = create_bind_group(
                    &self.device,
                    &self.bind_group_layout,
                    &self.uniform_buf,
                    gpu.rod_render_buffer(),
                    &self.rigid_transform_buf,
                    &self.rigid_material_buf,
                );
                self.using_gpu_rod_binding = true;
            }
            if gpu_substeps > 0 {
                self.step_gpu_compute(gpu_substeps, settings.selected_rod);
            }
            self.upload_gpu_mode_uniforms(world, settings, true);
            self.contact_count = 0;
            if self.has_author_preview() {
                self.upload_coupled_mechanisms(world, None, &[]);
            } else {
                self.hexapod_box_count = 0;
                self.hexapod_cyl_count = 0;
                self.hexapod_cyl_y_count = 0;
                self.hexapod_rim_count = 0;
                self.hexapod_octa_count = 0;
            }
        } else {
            self.upload_dynamic_state(world, scrub_frame, settings, true);
        }

        let bg = settings
            .clear_color
            .unwrap_or_else(|| crate::theme::LatticeViewportPalette::clear_color(settings.is_dark));

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("steric_cad_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_color_view,
                    resolve_target: Some(&self.color_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bg),
                        store: wgpu::StoreOp::Discard,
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

            if settings.build_plate_preview {
                if self.plate_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.plate_box_count);
                }
                if self.plate_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.plate_cyl_count);
                }
                if self.plate_cyl_y_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_y_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.plate_cyl_y_instances.slice(..));
                    pass.set_index_buffer(self.cyl_y_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_y_mesh.index_count, 0, 0..self.plate_cyl_y_count);
                }
            } else {
                if self.opaque_count > 0 {
                    let mesh = if self.opaque_count > 16_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.opaque_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.opaque_count);
                }

                if self.knob_count > 0
                    && (self.knob_count <= 16_000 || self.camera.distance <= 180.0)
                {
                    let mesh = if self.knob_count > 16_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.knob_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.knob_count);
                }

                if self.pin_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.pin_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.pin_count);
                }

                if settings.show_flywheel && self.flywheel_rim_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.flywheel_rim_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_rim_instances.slice(..));
                    pass.set_index_buffer(
                        self.flywheel_rim_mesh.ib.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    pass.draw_indexed(
                        0..self.flywheel_rim_mesh.index_count,
                        0,
                        0..self.flywheel_rim_count,
                    );
                }

                if settings.show_flywheel && self.flywheel_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_y_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_y_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.cyl_y_mesh.index_count,
                        0,
                        0..self.flywheel_cyl_count,
                    );
                }

                if settings.show_flywheel && self.flywheel_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.flywheel_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.flywheel_box_count);
                }

                if settings.show_flywheel && self.transmission_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.transmission_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.box_mesh.index_count,
                        0,
                        0..self.transmission_box_count,
                    );
                }

                if settings.show_flywheel && self.transmission_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.transmission_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.cyl_mesh.index_count,
                        0,
                        0..self.transmission_cyl_count,
                    );
                }

                if settings.show_flywheel
                    && self.clock_tine_count > 0
                    && (self.clock_tine_count <= 2_000 || self.camera.distance <= 140.0)
                {
                    let mesh = if self.clock_tine_count > 8_000 {
                        &self.simple_box_mesh
                    } else {
                        &self.box_mesh
                    };
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.clock_tine_instances.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..self.clock_tine_count);
                }

                if self.hexapod_box_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.hexapod_box_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.hexapod_box_count);
                }

                if self.hexapod_rim_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.flywheel_rim_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.hexapod_rim_instances.slice(..));
                    pass.set_index_buffer(
                        self.flywheel_rim_mesh.ib.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    pass.draw_indexed(
                        0..self.flywheel_rim_mesh.index_count,
                        0,
                        0..self.hexapod_rim_count,
                    );
                }

                if self.hexapod_cyl_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.hexapod_cyl_instances.slice(..));
                    pass.set_index_buffer(self.cyl_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cyl_mesh.index_count, 0, 0..self.hexapod_cyl_count);
                }

                if self.hexapod_cyl_y_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.cyl_y_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.hexapod_cyl_y_instances.slice(..));
                    pass.set_index_buffer(self.cyl_y_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(
                        0..self.cyl_y_mesh.index_count,
                        0,
                        0..self.hexapod_cyl_y_count,
                    );
                }

                if self.hexapod_octa_count > 0 {
                    pass.set_pipeline(&self.cad_pipeline);
                    pass.set_vertex_buffer(0, self.octa_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.hexapod_octa_instances.slice(..));
                    pass.set_index_buffer(self.octa_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.octa_mesh.index_count, 0, 0..self.hexapod_octa_count);
                }

                if self.guide_count > 0 && settings.guide_alpha > 0.01 {
                    pass.set_pipeline(&self.guide_pipeline);
                    pass.set_vertex_buffer(0, self.box_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.guide_instances.slice(..));
                    pass.set_index_buffer(self.box_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.box_mesh.index_count, 0, 0..self.guide_count);
                }

                if settings.show_contacts && self.contact_count > 0 {
                    pass.set_pipeline(&self.contact_pipeline);
                    pass.set_vertex_buffer(0, self.octa_mesh.vb.slice(..));
                    pass.set_vertex_buffer(1, self.contact_instances.slice(..));
                    pass.set_index_buffer(self.octa_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.octa_mesh.index_count, 0, 0..self.contact_count);
                }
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
        if settings.build_plate_preview
            || self.opaque_count == 0
            || self.width == 0
            || self.height == 0
        {
            return None;
        }
        let px = ((u.clamp(0.0, 1.0) * (self.width as f32)) as u32).min(self.width - 1);
        let py = ((v.clamp(0.0, 1.0) * (self.height as f32)) as u32).min(self.height - 1);

        if self.gpu_sim.is_some() && scrub_frame.is_none() && !world.requires_cpu_solver() {
            self.upload_gpu_mode_uniforms(world, settings, false);
        } else {
            self.upload_dynamic_state(world, scrub_frame, settings, false);
        }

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
                    view: &self.pick_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            let pick_mesh = if self.opaque_count > 16_000 {
                &self.simple_box_mesh
            } else {
                &self.box_mesh
            };
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.pick_pipeline);
            pass.set_vertex_buffer(0, pick_mesh.vb.slice(..));
            pass.set_vertex_buffer(1, self.opaque_instances.slice(..));
            pass.set_index_buffer(pick_mesh.ib.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..pick_mesh.index_count, 0, 0..self.opaque_count);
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
    let explode_z = explode_step_strokes(settings);
    let pad = Vec3::splat(1.5);
    let lo = Vec3::new(
        bounds_min.x - pad.x,
        bounds_min.y - pad.y,
        bounds_min.z - pad.z - 1.3 * explode_z,
    );
    let hi = Vec3::new(
        bounds_max.x + pad.x,
        bounds_max.y + pad.y,
        bounds_max.z + pad.z + 4.2 * explode_z,
    );
    let z_min_f = settings.slice_z_min.clamp(0.0, 0.92);
    let z_max_f = settings.slice_z.clamp((z_min_f + 0.06).min(1.0), 1.0);
    let (clip_z_lo, clip_z_hi) = if z_min_f <= 0.001 && z_max_f >= 0.999 {
        (lo.z, hi.z)
    } else {
        let z0 = bounds_min.z - 0.15 - 1.25 * explode_z;
        let z1 = bounds_max.z + 0.15 + 4.05 * explode_z;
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

/// Classifies a rod into its vertical Z-explosion layer (`1..=5`, with `0` reserved for guides).
#[must_use]
fn rod_explode_layer(rod: &steric_sim::RodSpec) -> u32 {
    if rod.axis == Axis::Z {
        return 3;
    }
    z_explode_layer(rod.origin[2])
}

/// Classifies a world-space Z coordinate into its vertical Z-explosion layer (`1..=5`).
#[must_use]
fn z_explode_layer(z: f32) -> u32 {
    if z < 0.26 {
        1
    } else if z < 0.90 {
        2
    } else if z < 1.35 {
        3
    } else if z < 1.86 {
        4
    } else {
        5
    }
}

/// Active vertical Z-explosion spacing in stroke units (`0.0` when assembled or in build-plate mode).
#[must_use]
fn explode_step_strokes(settings: ViewSettings) -> f32 {
    if settings.build_plate_preview {
        0.0
    } else {
        settings.explode_factor.clamp(0.0, 1.0) * EXPLODE_Z_STEP_STROKES
    }
}

/// Evaluates the exact vertical Z shift applied to a given explosion layer (`0..=5`).
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
fn explode_layer_z_offset(layer: u32, explode_z: f32) -> f32 {
    if explode_z <= 0.0001 {
        0.0
    } else if layer == 0 {
        -1.2 * explode_z
    } else if layer > 1 {
        ((layer - 1) as f32) * explode_z
    } else {
        0.0
    }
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

    if settings.build_plate_preview {
        return None;
    }
    let explode_z = explode_step_strokes(settings);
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
        if let Some(iso_phase) = settings.isolated_phase
            && rod.phase != iso_phase
        {
            continue;
        }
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
        let dz = explode_layer_z_offset(rod_explode_layer(rod), explode_z);
        test_box(
            rod_idx,
            center + Vec3::new(0.0, 0.0, dz),
            size,
            &rod.motion,
            rod.axis,
            q,
        );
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
        let dz = explode_layer_z_offset(rod_explode_layer(rod), explode_z);
        let center = Vec3::new(
            rod.origin[0] + knob.local_offset[0],
            rod.origin[1] + knob.local_offset[1],
            rod.origin[2] + knob.local_offset[2] + dz,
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

fn alloc_msaa_color_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("steric_msaa_color_target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn alloc_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("steric_depth_target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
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
    rigid_transform_buf: &wgpu::Buffer,
    rigid_material_buf: &wgpu::Buffer,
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
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rigid_transform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: rigid_material_buf.as_entire_binding(),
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

/// Static Z=0 3D-printer build-plate preview geometry arranging `plate_frame`, `plate_rods`,
/// `plate_camshaft`, and `plate_clearance_coupon` flat on a printable bed.
#[derive(Debug, Clone)]
struct BuildPlatePreviewAssembly {
    box_instances: Vec<BoxInstance>,
    cyl_instances: Vec<BoxInstance>,
    cyl_y_instances: Vec<BoxInstance>,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

/// Builds a clean 4-plate Z=0 flat build-plate preview matching `export_split_plates_stl`:
/// 1. `plate_frame`: carrier perimeter frame, corner standoffs/dowels, and matching top cap frame
/// 2. `plate_rods`: compact 2D shelf of rods laid flat on `z = 0` with knobs oriented strictly `+Z`
/// 3. `plate_camshaft`: keyed Y-aligned camshaft, hand-crank arm + handle, eccentric cam lobes, and follower bars
/// 4. `plate_clearance_coupon`: `0.15 / 0.25 / 0.35 mm` 3-slot clearance gauge block + test slider rod
#[must_use]
fn build_plate_preview_assembly(spec: &CircuitSpec) -> BuildPlatePreviewAssembly {
    let mut boxes = Vec::with_capacity(256);
    let mut cyls = Vec::with_capacity(48);
    let mut cyls_y = Vec::with_capacity(8);

    // Representative stroke-unit extents for the carrier frame.
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    let rod_cap = spec.rods.len().min(384);
    for r in &spec.rods[..rod_cap] {
        let half = match r.axis {
            Axis::X => [0.5 * r.length + 0.6, 0.5 * r.cross_section[0] + 0.4, 0.5],
            Axis::Y => [0.5 * r.cross_section[0] + 0.4, 0.5 * r.length + 0.6, 0.5],
            Axis::Z => [0.5, 0.5, 0.5 * r.length + 0.5],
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
        min_b = [-2.0, -2.0, -0.4];
        max_b = [2.0, 2.0, 0.8];
    }

    let frame_w = ((max_b[0] - min_b[0]) + 2.2).clamp(6.0, 42.0);
    let frame_h = ((max_b[1] - min_b[1]) + 2.2).clamp(6.0, 36.0);
    let plate_t = 0.36_f32;
    let rail_w = 0.85_f32;
    let post_h = ((max_b[2] - min_b[2]) + 1.08).clamp(1.2, 4.2);
    let gap = 2.6_f32;

    let meta_frame = 3 | (KIND_CAM_BEARING << 4);
    let meta_silver = 3 | (5 << 4);
    let meta_rod_base = 3; // kind=0 (Rod), axis=Static
    let meta_knob = 3 | (1 << 4);
    let meta_pin = 3 | (4 << 4);

    // --- Zone 1: `plate_frame` (bottom carrier frame + corner standoffs + top cap at x0=0, y0=0) ---
    let f_x0 = 0.0_f32;
    let f_y0 = 0.0_f32;
    let f_cx = f_x0 + 0.5 * frame_w;
    let f_cy = f_y0 + 0.5 * frame_h;
    // Bottom perimeter frame.
    boxes.push(BoxInstance {
        base_center: [f_cx, f_y0 + 0.5 * rail_w, 0.5 * plate_t],
        size: [frame_w, rail_w, plate_t],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [f_cx, f_y0 + frame_h - 0.5 * rail_w, 0.5 * plate_t],
        size: [frame_w, rail_w, plate_t],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    let inner_fh = (frame_h - 2.0 * rail_w).max(0.5);
    boxes.push(BoxInstance {
        base_center: [f_x0 + 0.5 * rail_w, f_cy, 0.5 * plate_t],
        size: [rail_w, inner_fh, plate_t],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [f_x0 + frame_w - 0.5 * rail_w, f_cy, 0.5 * plate_t],
        size: [rail_w, inner_fh, plate_t],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    // Four corner standoffs + snap-fit alignment dowels.
    for [cx, cy] in [
        [f_x0 + 0.45, f_y0 + 0.45],
        [f_x0 + frame_w - 0.45, f_y0 + 0.45],
        [f_x0 + 0.45, f_y0 + frame_h - 0.45],
        [f_x0 + frame_w - 0.45, f_y0 + frame_h - 0.45],
    ] {
        cyls.push(BoxInstance {
            base_center: [cx, cy, 0.5 * post_h],
            size: [0.68, 0.68, post_h],
            meta: meta_pin,
            rod_id: u32::MAX,
            extra: 0.0,
        });
        cyls.push(BoxInstance {
            base_center: [cx, cy, post_h + 0.21],
            size: [0.36, 0.36, 0.42],
            meta: meta_silver,
            rod_id: u32::MAX,
            extra: 0.0,
        });
    }
    // Matching top snap-fit cap frame placed beside bottom frame at `y = frame_h + 1.8`.
    let cap_y0 = f_y0 + frame_h + 1.8;
    let cap_cy = cap_y0 + 0.5 * frame_h;
    boxes.push(BoxInstance {
        base_center: [f_cx, cap_y0 + 0.5 * rail_w, 0.5 * plate_t],
        size: [frame_w, rail_w, plate_t],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [f_cx, cap_y0 + frame_h - 0.5 * rail_w, 0.5 * plate_t],
        size: [frame_w, rail_w, plate_t],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [f_x0 + 0.5 * rail_w, cap_cy, 0.5 * plate_t],
        size: [rail_w, inner_fh, plate_t],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [f_x0 + frame_w - 0.5 * rail_w, cap_cy, 0.5 * plate_t],
        size: [rail_w, inner_fh, plate_t],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    let frame_zone_w = frame_w;
    let frame_zone_h = 2.0 * frame_h + 1.8;

    // --- Zone 2: `plate_rods` (2D shelf-packed rods flat on z=0 with +Z brass knobs) ---
    let rods_x0 = frame_zone_w + gap;
    let rods_y0 = 0.0_f32;
    let max_shelf_w = frame_w.clamp(24.0, 56.0);
    let rod_gap = 0.9_f32;
    let mut rx = 0.0_f32;
    let mut ry = 0.0_f32;
    let mut row_h = 0.0_f32;
    let mut rods_max_x = 0.0_f32;
    for (idx, r) in spec.rods.iter().take(rod_cap).enumerate() {
        let len = r.length.clamp(1.0, 22.0);
        let rw = r.cross_section[0].clamp(0.24, 0.8);
        let rh = r.cross_section[1].clamp(0.24, 0.8);
        if rx > 0.0 && rx + len > max_shelf_w {
            rx = 0.0;
            ry += row_h + rod_gap;
            row_h = 0.0;
        }
        let phase_bits = (r.phase as u32) & 15;
        let role_bits = match r.role {
            RodRole::Input => 0_u32,
            RodRole::Logic => 1_u32,
            RodRole::Output => 2_u32,
            RodRole::ClockBar => 3_u32,
        };
        let rod_meta = meta_rod_base | (role_bits << 8) | (phase_bits << 12);
        boxes.push(BoxInstance {
            base_center: [rods_x0 + rx + 0.5 * len, rods_y0 + ry + 0.5 * rw, 0.5 * rh],
            size: [len, rw, rh],
            meta: rod_meta,
            rod_id: u32::MAX,
            extra: 0.0,
        });
        let mut lat = rw.max(0.5);
        for k in spec.knobs.iter().filter(|k| k.rod == idx).take(8) {
            let ax = match r.axis {
                Axis::X => k.local_offset[0],
                Axis::Y => k.local_offset[1],
                Axis::Z => k.local_offset[2],
            }
            .clamp(0.2, (len - 0.2).max(0.2));
            let kw = k.size[0].clamp(0.18, 0.8);
            let kd = k.size[1].clamp(0.18, 0.8);
            let kh = k.size[2].clamp(0.18, 0.8);
            boxes.push(BoxInstance {
                base_center: [rods_x0 + rx + ax, rods_y0 + ry + 0.5 * rw, rh + 0.42 * kh],
                size: [kw, kd, kh],
                meta: meta_knob | (phase_bits << 12),
                rod_id: u32::MAX,
                extra: 0.0,
            });
            lat = lat.max(kd);
        }
        rods_max_x = rods_max_x.max(rx + len);
        rx += len + rod_gap;
        row_h = row_h.max(lat);
    }
    let rods_zone_w = rods_max_x.max(8.0);
    let rods_zone_h = (ry + row_h).max(6.0);

    // --- Zone 3: `plate_camshaft` (keyed shaft, hand crank + handle, phase-coded eccentric cams) ---
    let top_row_h = frame_zone_h.max(rods_zone_h);
    let cam_x0 = 0.0_f32;
    let cam_y0 = top_row_h + gap;
    let num_phases = spec.clock.num_phases().clamp(1, 8);
    let shaft_r = 0.36_f32;
    let shaft_len = (frame_h + 2.2).clamp(8.0, 26.0);
    cyls_y.push(BoxInstance {
        base_center: [cam_x0 + shaft_r, cam_y0 + 0.5 * shaft_len, shaft_r],
        size: [2.0 * shaft_r, shaft_len, 2.0 * shaft_r],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    // Ergonomic hand-crank hub + throw arm + upright grip handle.
    let crank_x = cam_x0 + 2.0 * shaft_r + 1.4;
    let hub_r = 0.65_f32;
    let arm_throw = 3.8_f32;
    let arm_h = 0.50_f32;
    cyls.push(BoxInstance {
        base_center: [crank_x + hub_r, cam_y0 + hub_r, 0.5 * (arm_h + 0.45)],
        size: [2.0 * hub_r, 2.0 * hub_r, arm_h + 0.45],
        meta: meta_pin,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [
            crank_x + hub_r,
            cam_y0 + hub_r + 0.5 * arm_throw,
            0.5 * arm_h,
        ],
        size: [0.85, arm_throw, arm_h],
        meta: meta_silver,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    cyls.push(BoxInstance {
        base_center: [crank_x + hub_r, cam_y0 + hub_r + arm_throw, 1.35],
        size: [1.05, 1.05, 2.7],
        meta: meta_knob,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    // Phase-offset eccentric cam lobes + follower bars laid flat on `z = 0`.
    let cam_r = 0.58_f32;
    let cam_h = 0.48_f32;
    let mut cx = crank_x + 2.0 * hub_r + 1.4;
    for p in 0..num_phases {
        let phase_bits = (p as u32) & 15;
        let cam_meta = 3 | (KIND_CAM_LOBE << 4) | (phase_bits << 12);
        cyls.push(BoxInstance {
            base_center: [cx + cam_r, cam_y0 + cam_r, 0.5 * cam_h],
            size: [2.0 * cam_r, 2.0 * cam_r, cam_h],
            meta: cam_meta,
            rod_id: u32::MAX,
            extra: 0.0,
        });
        // Follower bus bar paired behind each cam lobe.
        boxes.push(BoxInstance {
            base_center: [cx + cam_r, cam_y0 + 2.0 * cam_r + 1.5, 0.16],
            size: [0.36, 1.8, 0.32],
            meta: meta_silver,
            rod_id: u32::MAX,
            extra: 0.0,
        });
        cx += 2.0 * cam_r + 0.9;
    }
    let cam_zone_w = (cx - cam_x0).max(10.0);
    let cam_zone_h = shaft_len.max(2.0 * hub_r + arm_throw + 1.5);

    // --- Zone 4: `plate_clearance_coupon` (0.15 / 0.25 / 0.35 mm slotted gauge + test slider) ---
    let coup_x0 = cam_zone_w + gap;
    let coup_y0 = cam_y0;
    // Baseplate + 4 slotted gauge ribs forming 3 calibrated slots (0.15 / 0.25 / 0.35 mm).
    let coup_w = 14.0_f32;
    let coup_d = 6.0_f32;
    boxes.push(BoxInstance {
        base_center: [coup_x0 + 0.5 * coup_w, coup_y0 + 0.5 * coup_d, 0.22],
        size: [coup_w, coup_d, 0.44],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    for rib in 0..4 {
        let rx_rib = coup_x0 + 1.2 + (rib as f32) * 3.8;
        boxes.push(BoxInstance {
            base_center: [rx_rib, coup_y0 + 0.5 * coup_d, 0.95],
            size: [1.3, coup_d - 0.6, 1.15],
            meta: meta_silver,
            rod_id: u32::MAX,
            extra: 0.0,
        });
    }
    // Companion test slider rod with tactile pull tab beside the coupon block.
    boxes.push(BoxInstance {
        base_center: [coup_x0 + 0.5 * coup_w, coup_y0 + coup_d + 1.6, 0.28],
        size: [12.5, 0.9, 0.56],
        meta: meta_knob,
        rod_id: u32::MAX,
        extra: 0.0,
    });
    boxes.push(BoxInstance {
        base_center: [coup_x0 + 1.4, coup_y0 + coup_d + 1.6, 0.72],
        size: [1.6, 0.9, 0.55],
        meta: meta_knob,
        rod_id: u32::MAX,
        extra: 0.0,
    });

    let total_w = (rods_x0 + rods_zone_w).max(coup_x0 + coup_w);
    let total_h = (cam_y0 + cam_zone_h).max(coup_y0 + coup_d + 2.6);

    // Thin dark-anodized build bed plate beneath z = 0 showing the flat print surface.
    let bed_pad = 2.0_f32;
    let bed_w = total_w + 2.0 * bed_pad;
    let bed_h = total_h + 2.0 * bed_pad;
    let bed_cx = 0.5 * total_w;
    let bed_cy = 0.5 * total_h;
    boxes.push(BoxInstance {
        base_center: [bed_cx, bed_cy, -0.14],
        size: [bed_w, bed_h, 0.24],
        meta: meta_frame,
        rod_id: u32::MAX,
        extra: 0.0,
    });

    BuildPlatePreviewAssembly {
        box_instances: boxes,
        cyl_instances: cyls,
        cyl_y_instances: cyls_y,
        bounds_min: Vec3::new(-bed_pad, -bed_pad, -0.3),
        bounds_max: Vec3::new(total_w + bed_pad, total_h + bed_pad, post_h.max(3.0)),
    }
}

/// Static instanced geometry for the animated 3D power-clock flywheel & eccentric camshaft.
///
/// Built once per circuit load in [`StericRenderer::load_circuit`] and animated at 60 fps solely
/// through uniform updates (`flywheel_pose` / `flywheel_dyn`) with zero per-frame GPU buffer
/// reallocations.
#[derive(Debug, Clone)]
struct FlywheelCamshaftAssembly {
    /// Chamfered box instances (flywheel spokes, rim index notch, static bearing blocks).
    box_instances: Vec<BoxInstance>,
    /// Y-aligned beveled cylinder instances (camshaft axle, flywheel hub, eccentric cam lobes,
    /// static bearing journal collars).
    cyl_instances: Vec<BoxInstance>,
    /// Hollow annular flywheel rim instances (`1` in [`ClockDriveMode::ResonantFlywheel`], `0` in
    /// [`ClockDriveMode::Kinematic`]).
    rim_instances: Vec<BoxInstance>,
    /// World-space centerline anchor `[shaft_x, shaft_y_mid, shaft_z]` of the camshaft axis.
    shaft_center: Vec3,
    /// Whether the heavy resonant flywheel rotor is present (`ClockDriveMode::ResonantFlywheel`).
    is_resonant: bool,
    /// Eccentric cam lobe cylinder radius in stroke units.
    cam_radius: f32,
    /// Eccentric cam throw (offset from shaft centerline) in stroke units.
    cam_ecc: f32,
    /// Axial cam lobe width along Y in stroke units.
    cam_width: f32,
    /// World Y coordinate of each phase cam lobe `0..lobe_count`.
    lobe_y: Vec<f32>,
}

/// Builds static 3D CAD instances for the power-clock flywheel rotor and phase-offset eccentric
/// camshaft placed along the `-X` side of `[bounds_min, bounds_max]` with guaranteed clearance.
///
/// - [`ClockDriveMode::ResonantFlywheel`]: emits a prominent machined hollow flywheel rim,
///   6 radial spokes, central hub boss, high-contrast speed-deviation index notch, main Y-aligned
///   camshaft axle, `N = num_phases.clamp(1, 8)` eccentric cam lobes offset by `2*pi * p / N`,
///   and two static bearing pillow blocks.
/// - [`ClockDriveMode::Kinematic`]: omits the heavy resonant flywheel rotor and emits the compact
///   horizontal eccentric camshaft, `N` phase-offset cam lobes, and static bearing blocks.
#[must_use]
fn build_flywheel_camshaft_assembly(
    spec: &CircuitSpec,
    bounds_min: Vec3,
    bounds_max: Vec3,
) -> FlywheelCamshaftAssembly {
    let is_resonant = matches!(
        spec.clock.drive_mode,
        ClockDriveMode::ResonantFlywheel { .. }
    );
    let lobe_count = spec.clock.num_phases().clamp(1, 8);

    let span_x = (bounds_max.x - bounds_min.x).max(2.0);
    let span_y = (bounds_max.y - bounds_min.y).max(2.0);
    let ref_span = span_x.min(span_y).max(2.5);

    let fw_radius = (ref_span * 0.14).clamp(1.15, 7.5);
    let fw_inner_radius = fw_radius * FLYWHEEL_INNER_RATIO;
    let fw_hub_radius = fw_radius * 0.25;
    let fw_rim_width = (fw_radius * 0.24).clamp(0.28, 1.8);

    let cam_scale = (fw_radius * 0.44).clamp(0.48, 2.8);
    let axle_radius = (cam_scale * 0.26).clamp(0.12, 0.72);
    let cam_radius = (cam_scale * 0.70).clamp(0.32, 1.95);
    let cam_ecc = (cam_scale * 0.34).clamp(0.15, 0.95);

    let notch_protrusion = fw_radius * 0.05;
    let notch_outer = fw_radius + notch_protrusion;
    let notch_z = (fw_radius * 0.14).clamp(0.14, 0.90);
    let bearing_half_x = (axle_radius * 2.1).max(0.26);

    let cam_max_r = cam_radius + cam_ecc;
    let max_reach_x = if is_resonant {
        notch_outer
            .hypot(0.5 * notch_z)
            .max(cam_max_r)
            .max(bearing_half_x)
    } else {
        cam_max_r.max(bearing_half_x)
    };
    let clearance_x = (fw_radius * 0.45).clamp(0.85, 3.0);

    let shaft_x = bounds_min.x - clearance_x - max_reach_x;
    let shaft_z = 0.5 * (bounds_min.z + bounds_max.z);
    let y_mid = 0.5 * (bounds_min.y + bounds_max.y);
    let max_cam_span = (fw_radius * 26.0).max(24.0);
    let cam_span_y = (span_y * 0.76).clamp(2.8, max_cam_span);

    let cam_width = if lobe_count > 1 {
        let pitch = cam_span_y / ((lobe_count - 1) as f32);
        (pitch * 0.42)
            .clamp(axle_radius * 0.75, cam_radius * 0.95)
            .min(pitch * 0.65)
    } else {
        (cam_radius * 0.75).clamp(0.24, 1.2)
    };

    let bearing_width = (axle_radius * 1.5).clamp(0.20, 0.90);
    let y_bearing_front = y_mid - 0.5 * cam_span_y - cam_width * 0.6 - bearing_width * 0.8;
    let y_bearing_rear = y_mid + 0.5 * cam_span_y + cam_width * 0.6 + bearing_width * 0.8;
    let y_fw = y_bearing_front - bearing_width * 0.75 - fw_rim_width * 0.95;

    let y_axle_start = if is_resonant {
        y_fw - fw_rim_width * 0.78
    } else {
        y_bearing_front - bearing_width * 0.75
    };
    let y_axle_end = y_bearing_rear + bearing_width * 0.75;
    let axle_len = (y_axle_end - y_axle_start).max(1.0);
    let axle_y_mid = 0.5 * (y_axle_start + y_axle_end);

    let mut box_instances = Vec::with_capacity(if is_resonant {
        FLYWHEEL_SPOKE_COUNT + 3
    } else {
        2
    });
    let mut cyl_instances = Vec::with_capacity(lobe_count + if is_resonant { 4 } else { 3 });
    let mut rim_instances = Vec::with_capacity(usize::from(is_resonant));

    // Main horizontal camshaft axle running along Y.
    cyl_instances.push(BoxInstance {
        base_center: [shaft_x, axle_y_mid, shaft_z],
        size: [2.0 * axle_radius, axle_len, 2.0 * axle_radius],
        meta: 3 | (KIND_FLYWHEEL_SPOKE << 4),
        rod_id: u32::MAX,
        extra: 0.0,
    });

    // Phase-offset eccentric cam lobes distributed evenly along the camshaft.
    let mut lobe_y = Vec::with_capacity(lobe_count);
    for p in 0..lobe_count {
        let phase_angle = (p as f32) * std::f32::consts::TAU / (lobe_count as f32);
        let y_p = if lobe_count == 1 {
            y_mid
        } else {
            y_mid - 0.5 * cam_span_y + cam_span_y * (p as f32) / ((lobe_count - 1) as f32)
        };
        lobe_y.push(y_p);
        let phase_bits = (p as u32) & 15;
        cyl_instances.push(BoxInstance {
            base_center: [shaft_x + cam_ecc, y_p, shaft_z],
            size: [2.0 * cam_radius, cam_width, 2.0 * cam_radius],
            meta: 3 | (KIND_CAM_LOBE << 4) | (phase_bits << 12),
            rod_id: u32::MAX,
            extra: phase_angle,
        });
    }

    // Two static bearing pillow blocks + journal collars supporting the camshaft ends.
    let collar_r = axle_radius * 1.55;
    let block_w = 2.0 * bearing_half_x;
    let block_h = axle_radius * 2.2;
    for y_b in [y_bearing_front, y_bearing_rear] {
        cyl_instances.push(BoxInstance {
            base_center: [shaft_x, y_b, shaft_z],
            size: [2.0 * collar_r, bearing_width, 2.0 * collar_r],
            meta: 3 | (KIND_CAM_BEARING << 4),
            rod_id: u32::MAX,
            extra: 0.0,
        });
        box_instances.push(BoxInstance {
            base_center: [shaft_x, y_b, shaft_z - axle_radius * 0.85],
            size: [block_w, bearing_width * 0.85, block_h],
            meta: 3 | (KIND_CAM_BEARING << 4),
            rod_id: u32::MAX,
            extra: 0.0,
        });
    }

    if is_resonant {
        // Hollow beveled flywheel rim mounted on the front (-Y) end of the camshaft.
        rim_instances.push(BoxInstance {
            base_center: [shaft_x, y_fw, shaft_z],
            size: [2.0 * fw_radius, fw_rim_width, 2.0 * fw_radius],
            meta: 3 | (KIND_FLYWHEEL_RIM << 4),
            rod_id: u32::MAX,
            extra: 0.0,
        });

        // Central machined flywheel hub boss.
        cyl_instances.push(BoxInstance {
            base_center: [shaft_x, y_fw, shaft_z],
            size: [
                2.0 * fw_hub_radius,
                fw_rim_width * 1.32,
                2.0 * fw_hub_radius,
            ],
            meta: 3 | (KIND_FLYWHEEL_SPOKE << 4),
            rod_id: u32::MAX,
            extra: 0.0,
        });

        // Six radial spokes connecting hub to inner rim wall.
        let spoke_inner = fw_hub_radius * 0.82;
        let spoke_outer = fw_inner_radius + fw_radius * 0.04;
        let spoke_len = (spoke_outer - spoke_inner).max(0.1);
        let spoke_mid_r = 0.5 * (spoke_inner + spoke_outer);
        let spoke_y = fw_rim_width * 0.44;
        let spoke_z = (fw_radius * 0.11).clamp(0.12, 0.75);
        for k in 0..FLYWHEEL_SPOKE_COUNT {
            let angle = (k as f32) * std::f32::consts::TAU / (FLYWHEEL_SPOKE_COUNT as f32);
            box_instances.push(BoxInstance {
                base_center: [shaft_x + spoke_mid_r, y_fw, shaft_z],
                size: [spoke_len, spoke_y, spoke_z],
                meta: 3 | (KIND_FLYWHEEL_SPOKE << 4),
                rod_id: u32::MAX,
                extra: angle,
            });
        }

        // High-contrast rim index notch & speed-deviation indicator at angular reference 0 rad.
        let notch_inner = fw_inner_radius + fw_radius * 0.03;
        let notch_len = (notch_outer - notch_inner).max(0.1);
        let notch_mid_r = 0.5 * (notch_inner + notch_outer);
        box_instances.push(BoxInstance {
            base_center: [shaft_x + notch_mid_r, y_fw, shaft_z],
            size: [notch_len, fw_rim_width * 1.14, notch_z],
            meta: 3 | (KIND_FLYWHEEL_NOTCH << 4),
            rod_id: u32::MAX,
            extra: 0.0,
        });
    }

    FlywheelCamshaftAssembly {
        box_instances,
        cyl_instances,
        rim_instances,
        shaft_center: Vec3::new(shaft_x, y_mid, shaft_z),
        is_resonant,
        cam_radius,
        cam_ecc,
        cam_width,
        lobe_y,
    }
}

/// Static instanced geometry for the Level-1 mechanical clock transmission connecting the
/// eccentric camshaft lobes to every clocked logic rod:
/// - Scotch-yoke cam followers straddling each active lobe (`clock_part = 1`),
/// - Die-edge drop legs, guide bushings, and bellcrank manifold pins,
/// - Under-die phase clock-bus rails & collector spines (`clock_part = 2`), and
/// - Per-rod compliant spring drive tines (`clock_part = 3`) flexing between `c_p(theta)` and `q`.
#[derive(Debug, Clone, Default)]
struct ClockTransmissionAssembly {
    box_instances: Vec<BoxInstance>,
    cyl_instances: Vec<BoxInstance>,
    tine_instances: Vec<BoxInstance>,
}

/// Builds the 3D mechanical clock transmission linking `fw_asm`'s eccentric camshaft lobes
/// physically to the clocked rods in `spec`.
#[must_use]
fn build_clock_transmission_assembly(
    spec: &CircuitSpec,
    bounds_min: Vec3,
    _bounds_max: Vec3,
    fw_asm: &FlywheelCamshaftAssembly,
) -> ClockTransmissionAssembly {
    let lobe_count = fw_asm.lobe_y.len().clamp(1, 8);
    if spec.rods.is_empty() || spec.drives.is_empty() {
        return ClockTransmissionAssembly::default();
    }

    // Discover the primary clock phase for each rod driven by a non-constant power-clock spring.
    let mut driven_phase: Vec<Option<usize>> = vec![None; spec.rods.len()];
    let mut phase_active = vec![false; lobe_count];
    for drive in &spec.drives {
        if drive.kind == DriveKind::ConstantTarget || drive.rod >= spec.rods.len() {
            continue;
        }
        let p = drive.phase % lobe_count;
        phase_active[p] = true;
        if driven_phase[drive.rod].is_none() {
            driven_phase[drive.rod] = Some(p);
        }
    }

    if !phase_active.iter().any(|&a| a) {
        return ClockTransmissionAssembly::default();
    }

    #[derive(Clone, Copy)]
    struct ClockedRodAnchor {
        rod_idx: usize,
        mid_x: f32,
        mid_y: f32,
        bot_z: f32,
        explode_layer: u32,
    }

    let mut phase_x_rods: Vec<Vec<ClockedRodAnchor>> = vec![Vec::new(); lobe_count];
    let mut phase_y_rods: Vec<Vec<ClockedRodAnchor>> = vec![Vec::new(); lobe_count];

    for (rod_idx, rod) in spec.rods.iter().enumerate() {
        let Some(p) = driven_phase[rod_idx] else {
            continue;
        };
        if !matches!(rod.motion, MotionKind::Linear(_)) {
            continue;
        }
        let explode_layer = rod_explode_layer(rod);
        let bot_z = rod.origin[2] - 0.5 * rod.cross_section[1];
        match rod.axis {
            Axis::X => phase_x_rods[p].push(ClockedRodAnchor {
                rod_idx,
                mid_x: rod.origin[0] + 0.5 * rod.length,
                mid_y: rod.origin[1],
                bot_z,
                explode_layer,
            }),
            Axis::Y => phase_y_rods[p].push(ClockedRodAnchor {
                rod_idx,
                mid_x: rod.origin[0],
                mid_y: rod.origin[1] + 0.5 * rod.length,
                bot_z,
                explode_layer,
            }),
            Axis::Z => {}
        }
    }

    let any_dual_axis =
        (0..lobe_count).any(|p| !phase_x_rods[p].is_empty() && !phase_y_rods[p].is_empty());
    let active_count = phase_active.iter().filter(|&&a| a).count();

    let rail_h = 0.14_f32;
    let rail_w = 0.18_f32;
    let z_sub_offset = 0.16_f32;
    let z_step = if any_dual_axis {
        0.38_f32
    } else if active_count > 4 {
        0.24_f32
    } else {
        0.30_f32
    };
    let z_base = bounds_min.z - 0.62;

    let shaft_x = fw_asm.shaft_center.x;
    let shaft_z = fw_asm.shaft_center.z;
    let cam_r = fw_asm.cam_radius;
    let cam_ecc = fw_asm.cam_ecc;
    let cam_w = fw_asm.cam_width;

    let cheek_t = (cam_r * 0.26).clamp(0.10, 0.42);
    let bridge_h = cheek_t;
    let yoke_y = (cam_w * 0.92).clamp(0.16, 1.15);
    let slot_half_z = cam_r + cam_ecc + 0.04 * cam_r;
    let cheek_h = 2.0 * (slot_half_z + bridge_h);
    let rod_thick = (cheek_t * 0.85).clamp(0.12, 0.34);

    let x_yoke_right = shaft_x + cam_r + cheek_t;
    // Place the vertical drop leg cleanly right of the Scotch-yoke cheek while staying strictly
    // outside `bounds_min.x` at max forward throw `+cam_ecc` so it never crowds logic rods.
    let x_drop_max = bounds_min.x - cam_ecc - 0.14;
    let x_drop = (x_yoke_right + (0.24_f32).max(rod_thick * 1.4)).min(x_drop_max);
    // Place the bus-side wrist pin at least `cam_ecc + 0.55` right of `x_drop` (safely below
    // `bounds_min.z` on the under-die bus plane) so the two moving wrist pins never collide.
    let x_bus_pin = x_drop + cam_ecc + 0.55;
    let pin_diam = (rod_thick * 1.45).clamp(0.18, 0.44);
    let pin_h = rail_h * 1.48;

    let total_tines: usize = (0..lobe_count)
        .map(|p| phase_x_rods[p].len() + phase_y_rods[p].len())
        .sum();
    let mut box_instances = Vec::with_capacity(active_count * 26);
    let mut cyl_instances = Vec::with_capacity(active_count * 4);
    let mut tine_instances = Vec::with_capacity(total_tines);

    let mut active_slot = 0usize;
    for p in 0..lobe_count {
        if !phase_active[p] {
            continue;
        }
        let y_p = fw_asm.lobe_y[p];
        let phase_angle = (p as f32) * std::f32::consts::TAU / (lobe_count as f32);
        let phase_bits = (p as u32) & 15;
        let rail_z = z_base - (active_slot as f32) * z_step;
        active_slot += 1;

        let meta_yoke_steel = 3 | (KIND_FLYWHEEL_SPOKE << 4) | (phase_bits << 12) | CLOCK_PART_YOKE;
        let meta_yoke_accent = 3 | (KIND_CAM_LOBE << 4) | (phase_bits << 12) | CLOCK_PART_YOKE;
        let meta_yoke_pin = 3 | (KIND_CAM_BEARING << 4) | (phase_bits << 12) | CLOCK_PART_YOKE;
        let meta_bearing = 3 | (KIND_CAM_BEARING << 4) | (phase_bits << 12);

        // 1. Scotch-yoke follower frame straddling eccentric cam lobe `p` with exact tangent contact.
        // Left & right vertical cheeks sit at inner faces `shaft_x +/- cam_r`; translating by
        // `+cam_ecc * cos(theta + phase_angle)` keeps both cheeks tangent to the cam lobe at all angles.
        box_instances.push(BoxInstance {
            base_center: [shaft_x - cam_r - 0.5 * cheek_t, y_p, shaft_z],
            size: [cheek_t, yoke_y, cheek_h],
            meta: meta_yoke_steel,
            rod_id: u32::MAX,
            extra: phase_angle,
        });
        box_instances.push(BoxInstance {
            base_center: [shaft_x + cam_r + 0.5 * cheek_t, y_p, shaft_z],
            size: [cheek_t, yoke_y, cheek_h],
            meta: meta_yoke_steel,
            rod_id: u32::MAX,
            extra: phase_angle,
        });
        // Top & bottom phase-coded yoke bridge bars closing the vertical glide slot.
        let bridge_w = 2.0 * (cam_r + cheek_t);
        box_instances.push(BoxInstance {
            base_center: [shaft_x, y_p, shaft_z + slot_half_z + 0.5 * bridge_h],
            size: [bridge_w, yoke_y, bridge_h],
            meta: meta_yoke_accent,
            rod_id: u32::MAX,
            extra: phase_angle,
        });
        box_instances.push(BoxInstance {
            base_center: [shaft_x, y_p, shaft_z - slot_half_z - 0.5 * bridge_h],
            size: [bridge_w, yoke_y, bridge_h],
            meta: meta_yoke_accent,
            rod_id: u32::MAX,
            extra: phase_angle,
        });

        // 2. Horizontal transfer pushrod from right cheek to the vertical drop leg at `x_drop`.
        let push_x0 = x_yoke_right - 0.04;
        let push_x1 = x_drop + 0.5 * rod_thick;
        if push_x1 > push_x0 + 0.04 {
            box_instances.push(BoxInstance {
                base_center: [0.5 * (push_x0 + push_x1), y_p, shaft_z],
                size: [push_x1 - push_x0, rod_thick, rod_thick],
                meta: meta_yoke_steel,
                rod_id: u32::MAX,
                extra: phase_angle,
            });
        }

        // Static guide collar around the horizontal pushrod only when there is ample clear span.
        let guide_clear_lo = x_yoke_right + cam_ecc + 0.14;
        let guide_clear_hi = x_drop - cam_ecc - 0.14;
        if guide_clear_hi > guide_clear_lo + 0.18 {
            let gx = 0.5 * (guide_clear_lo + guide_clear_hi);
            let gw = (guide_clear_hi - guide_clear_lo).clamp(0.16, 0.38);
            box_instances.push(BoxInstance {
                base_center: [gx, y_p, shaft_z],
                size: [gw, rod_thick * 1.55, rod_thick * 1.55],
                meta: meta_bearing,
                rod_id: u32::MAX,
                extra: 0.0,
            });
        }

        // 3. Vertical drop leg descending from the horizontal pushrod cleanly onto the top of the
        // moving Left Wrist Pin (never plunging through or clipping a stationary cylinder).
        let has_x = !phase_x_rods[p].is_empty();
        let has_y = !phase_y_rods[p].is_empty();
        let z_bus_x = rail_z;
        let z_bus_y = if has_x { rail_z - z_sub_offset } else { rail_z };
        let z_top_bus = if has_x { z_bus_x } else { z_bus_y };
        let z_bot_bus = if has_y { z_bus_y } else { z_bus_x };
        let z_pin_top = z_top_bus + 0.5 * pin_h;
        let z_pin_bot = z_bot_bus - 0.5 * pin_h;
        let z_drop_top = shaft_z + 0.5 * rod_thick;
        let z_drop_bot = z_pin_top - 0.02;
        if z_drop_top > z_drop_bot + 0.04 {
            box_instances.push(BoxInstance {
                base_center: [x_drop, y_p, 0.5 * (z_drop_top + z_drop_bot)],
                size: [rod_thick, rod_thick, z_drop_top - z_drop_bot],
                meta: meta_yoke_accent,
                rod_id: u32::MAX,
                extra: phase_angle,
            });
        }

        // Moving dark-titanium Left Wrist Pin mounted coaxially at the bottom of the drop leg.
        cyl_instances.push(BoxInstance {
            base_center: [x_drop, y_p, 0.5 * (z_pin_top + z_pin_bot)],
            size: [pin_diam, pin_diam, (z_pin_top - z_pin_bot).max(pin_h)],
            meta: meta_yoke_pin,
            rod_id: u32::MAX,
            extra: phase_angle,
        });

        // 4. Under-die phase clock-bus rails & per-rod compliant spring drive tines for X-axis rods.
        if has_x {
            let rods_x = &phase_x_rods[p];
            let meta_bus_x = (KIND_CAM_LOBE << 4) | (phase_bits << 12) | CLOCK_PART_BUS;
            let meta_bus_pin_x = (KIND_CAM_BEARING << 4) | (phase_bits << 12) | CLOCK_PART_BUS;
            let meta_link_x = (KIND_FLYWHEEL_SPOKE << 4) | (phase_bits << 12) | CLOCK_PART_LINK;
            let mut gx_min = f32::INFINITY;
            let mut gx_max = f32::NEG_INFINITY;
            let mut gy_min = f32::INFINITY;
            let mut gy_max = f32::NEG_INFINITY;
            for r in rods_x {
                gx_min = gx_min.min(r.mid_x);
                gx_max = gx_max.max(r.mid_x);
                gy_min = gy_min.min(r.mid_y);
                gy_max = gy_max.max(r.mid_y);
            }

            // Moving dark-titanium Right Wrist Pin mounted on the bus rail at `x_bus_pin`.
            cyl_instances.push(BoxInstance {
                base_center: [x_bus_pin, y_p, z_bus_x],
                size: [pin_diam, pin_diam, pin_h],
                meta: meta_bus_pin_x,
                rod_id: u32::MAX,
                extra: 0.0,
            });

            // Articulated brushed-steel connecting link spanning strictly between Left & Right Wrist Pins.
            box_instances.push(BoxInstance {
                base_center: [x_drop, y_p, z_bus_x],
                size: [x_bus_pin - x_drop, rail_w * 0.68, rail_h * 0.74],
                meta: meta_link_x,
                rod_id: u32::MAX,
                extra: phase_angle,
            });

            let x_spine = gx_min.max(x_bus_pin);
            let spine_y0 = gy_min.min(y_p) - 0.12;
            let spine_y1 = gy_max.max(y_p) + 0.12;

            // Clean bus feeder starting strictly at `x_bus_pin` (zero overhang past the wrist pin).
            if x_spine > x_bus_pin + 0.04 {
                let feed_x0 = x_bus_pin;
                let feed_x1 = x_spine + 0.08;
                box_instances.push(BoxInstance {
                    base_center: [0.5 * (feed_x0 + feed_x1), y_p, z_bus_x],
                    size: [feed_x1 - feed_x0, rail_w, rail_h],
                    meta: meta_bus_x,
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
            }

            // Transverse collector spine running along Y, translating along X by `c_p(theta)`.
            box_instances.push(BoxInstance {
                base_center: [x_spine, 0.5 * (spine_y0 + spine_y1), z_bus_x],
                size: [rail_w, (spine_y1 - spine_y0).max(rail_w), rail_h],
                meta: meta_bus_x,
                rod_id: u32::MAX,
                extra: 0.0,
            });

            // Longitudinal X bus ribs directly beneath rod tracks (exact per-track for <=24 tracks,
            // clean architectural 12-rib distribution grid for large CPUs & wafer fabrics).
            let mut track_spans: std::collections::BTreeMap<i32, (f32, f32, f32)> =
                std::collections::BTreeMap::new();
            for r in rods_x {
                let key = (r.mid_y * 20.0).round() as i32;
                track_spans
                    .entry(key)
                    .and_modify(|e| {
                        e.1 = e.1.min(r.mid_x);
                        e.2 = e.2.max(r.mid_x);
                    })
                    .or_insert((r.mid_y, r.mid_x, r.mid_x));
            }
            if track_spans.len() <= 24 {
                for &(ty, tx_min, tx_max) in track_spans.values() {
                    let rx0 = x_spine.min(tx_min) - 0.06;
                    let rx1 = x_spine.max(tx_max) + 0.18;
                    if rx1 > rx0 + 0.05 {
                        box_instances.push(BoxInstance {
                            base_center: [0.5 * (rx0 + rx1), ty, z_bus_x],
                            size: [rx1 - rx0, rail_w * 0.82, rail_h * 0.88],
                            meta: meta_bus_x,
                            rod_id: u32::MAX,
                            extra: 0.0,
                        });
                    }
                }
            } else {
                const MAX_GRID_RIBS: usize = 12;
                let rib_x0 = x_spine.min(gx_min);
                let rib_x1 = gx_max + 0.18;
                let rib_len = (rib_x1 - rib_x0).max(rail_w);
                for k in 0..MAX_GRID_RIBS {
                    let t = (k as f32) / ((MAX_GRID_RIBS - 1) as f32);
                    let ty = gy_min + t * (gy_max - gy_min);
                    box_instances.push(BoxInstance {
                        base_center: [0.5 * (rib_x0 + rib_x1), ty, z_bus_x],
                        size: [rib_len, rail_w * 0.85, rail_h * 0.88],
                        meta: meta_bus_x,
                        rod_id: u32::MAX,
                        extra: 0.0,
                    });
                }
                // Closing far-side collector spine forming a clean rigid H-frame grid.
                box_instances.push(BoxInstance {
                    base_center: [rib_x1, 0.5 * (gy_min + gy_max), z_bus_x],
                    size: [rail_w, (gy_max - gy_min).max(rail_w), rail_h],
                    meta: meta_bus_x,
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
                // Emit exact per-track sub-rails into the distance-culled close-up buffer so
                // zoomed-in views on large dies always seat every spring tine onto a moving rail.
                for &(ty, tx_min, tx_max) in track_spans.values() {
                    let rx0 = x_spine.min(tx_min) - 0.06;
                    let rx1 = x_spine.max(tx_max) + 0.18;
                    if rx1 > rx0 + 0.05 {
                        tine_instances.push(BoxInstance {
                            base_center: [0.5 * (rx0 + rx1), ty, z_bus_x],
                            size: [rx1 - rx0, rail_w * 0.68, rail_h * 0.74],
                            meta: meta_bus_x,
                            rod_id: u32::MAX,
                            extra: 0.0,
                        });
                    }
                }
            }

            // Per-rod compliant leaf-spring drive tines connecting `z_bus_x` up to each X-rod.
            for r in rods_x {
                let z_bot = z_bus_x + 0.5 * rail_h - 0.02;
                let z_top = r.bot_z + 0.02;
                let tine_h = (z_top - z_bot).max(0.10);
                let meta_tine =
                    (phase_bits << 12) | (r.explode_layer << EXPLODE_LAYER_SHIFT) | CLOCK_PART_TINE;
                tine_instances.push(BoxInstance {
                    base_center: [r.mid_x, r.mid_y, 0.5 * (z_bot + z_top)],
                    size: [0.07, 0.16, tine_h],
                    meta: meta_tine,
                    rod_id: r.rod_idx as u32,
                    extra: 0.0,
                });
            }
        }

        // 5. Under-die phase clock-bus rails & per-rod compliant spring drive tines for Y-axis rods.
        if has_y {
            let rods_y = &phase_y_rods[p];
            let meta_bus_y = 1 | (KIND_CAM_LOBE << 4) | (phase_bits << 12) | CLOCK_PART_BUS;
            let meta_bus_pin_y = 1 | (KIND_CAM_BEARING << 4) | (phase_bits << 12) | CLOCK_PART_BUS;
            let meta_link_y = 1 | (KIND_FLYWHEEL_SPOKE << 4) | (phase_bits << 12) | CLOCK_PART_LINK;
            let mut gx_min = f32::INFINITY;
            let mut gx_max = f32::NEG_INFINITY;
            let mut gy_min = f32::INFINITY;
            let mut gy_max = f32::NEG_INFINITY;
            for r in rods_y {
                gx_min = gx_min.min(r.mid_x);
                gx_max = gx_max.max(r.mid_x);
                gy_min = gy_min.min(r.mid_y);
                gy_max = gy_max.max(r.mid_y);
            }

            // Moving dark-titanium Right Wrist Pin mounted on the Y-bus rail at `x_bus_pin`.
            cyl_instances.push(BoxInstance {
                base_center: [x_bus_pin, y_p, z_bus_y],
                size: [pin_diam, pin_diam, pin_h],
                meta: meta_bus_pin_y,
                rod_id: u32::MAX,
                extra: 0.0,
            });

            // Articulated brushed-steel connecting link pivoting cleanly between Left & Right Wrist Pins.
            box_instances.push(BoxInstance {
                base_center: [x_drop, y_p, z_bus_y],
                size: [x_bus_pin - x_drop, rail_w * 0.68, rail_h * 0.74],
                meta: meta_link_y,
                rod_id: u32::MAX,
                extra: phase_angle,
            });

            let y_spine = gy_min;
            let x_elbow = gx_min.max(x_bus_pin);
            if x_elbow > x_bus_pin + 0.04 {
                let feed_x0 = x_bus_pin;
                let feed_x1 = x_elbow + 0.08;
                box_instances.push(BoxInstance {
                    base_center: [0.5 * (feed_x0 + feed_x1), y_p, z_bus_y],
                    size: [feed_x1 - feed_x0, rail_w, rail_h],
                    meta: meta_bus_y,
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
            }
            // Y-link from `y_p` to `y_spine` at `x_elbow`.
            if (y_spine - y_p).abs() > 0.05 {
                let ly0 = y_spine.min(y_p) - 0.08;
                let ly1 = y_spine.max(y_p) + 0.08;
                box_instances.push(BoxInstance {
                    base_center: [x_elbow, 0.5 * (ly0 + ly1), z_bus_y],
                    size: [rail_w, ly1 - ly0, rail_h],
                    meta: meta_bus_y,
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
            }

            // Transverse collector spine running along X, translating along Y by `c_p(theta)`.
            let spine_x0 = gx_min.min(x_elbow) - 0.12;
            let spine_x1 = gx_max.max(x_elbow) + 0.12;
            box_instances.push(BoxInstance {
                base_center: [0.5 * (spine_x0 + spine_x1), y_spine, z_bus_y],
                size: [(spine_x1 - spine_x0).max(rail_w), rail_w, rail_h],
                meta: meta_bus_y,
                rod_id: u32::MAX,
                extra: 0.0,
            });

            // Longitudinal Y bus ribs beneath rod tracks.
            let mut track_spans: std::collections::BTreeMap<i32, (f32, f32)> =
                std::collections::BTreeMap::new();
            for r in rods_y {
                let key = (r.mid_x * 20.0).round() as i32;
                track_spans
                    .entry(key)
                    .and_modify(|e| e.1 = e.1.max(r.mid_y))
                    .or_insert((r.mid_x, r.mid_y));
            }
            if track_spans.len() <= 24 {
                for &(tx, ty_max) in track_spans.values() {
                    let ry0 = y_spine - 0.06;
                    let ry1 = ty_max + 0.18;
                    if ry1 > ry0 + 0.05 {
                        box_instances.push(BoxInstance {
                            base_center: [tx, 0.5 * (ry0 + ry1), z_bus_y],
                            size: [rail_w * 0.82, ry1 - ry0, rail_h * 0.88],
                            meta: meta_bus_y,
                            rod_id: u32::MAX,
                            extra: 0.0,
                        });
                    }
                }
            } else {
                const MAX_GRID_RIBS: usize = 12;
                let rib_y0 = y_spine;
                let rib_y1 = gy_max + 0.18;
                let rib_len = (rib_y1 - rib_y0).max(rail_w);
                for k in 0..MAX_GRID_RIBS {
                    let t = (k as f32) / ((MAX_GRID_RIBS - 1) as f32);
                    let tx = gx_min + t * (gx_max - gx_min);
                    box_instances.push(BoxInstance {
                        base_center: [tx, 0.5 * (rib_y0 + rib_y1), z_bus_y],
                        size: [rail_w * 0.85, rib_len, rail_h * 0.88],
                        meta: meta_bus_y,
                        rod_id: u32::MAX,
                        extra: 0.0,
                    });
                }
                box_instances.push(BoxInstance {
                    base_center: [0.5 * (gx_min + gx_max), rib_y1, z_bus_y],
                    size: [(gx_max - gx_min).max(rail_w), rail_w, rail_h],
                    meta: meta_bus_y,
                    rod_id: u32::MAX,
                    extra: 0.0,
                });
                for &(tx, ty_max) in track_spans.values() {
                    let ry0 = y_spine - 0.06;
                    let ry1 = ty_max + 0.18;
                    if ry1 > ry0 + 0.05 {
                        tine_instances.push(BoxInstance {
                            base_center: [tx, 0.5 * (ry0 + ry1), z_bus_y],
                            size: [rail_w * 0.68, ry1 - ry0, rail_h * 0.74],
                            meta: meta_bus_y,
                            rod_id: u32::MAX,
                            extra: 0.0,
                        });
                    }
                }
            }

            // Per-rod compliant leaf-spring drive tines connecting `z_bus_y` up to each Y-rod.
            for r in rods_y {
                let z_bot = z_bus_y + 0.5 * rail_h - 0.02;
                let z_top = r.bot_z + 0.02;
                let tine_h = (z_top - z_bot).max(0.10);
                let meta_tine = 1
                    | (phase_bits << 12)
                    | (r.explode_layer << EXPLODE_LAYER_SHIFT)
                    | CLOCK_PART_TINE;
                tine_instances.push(BoxInstance {
                    base_center: [r.mid_x, r.mid_y, 0.5 * (z_bot + z_top)],
                    size: [0.16, 0.07, tine_h],
                    meta: meta_tine,
                    rod_id: r.rod_idx as u32,
                    extra: 0.0,
                });
            }
        }
    }

    ClockTransmissionAssembly {
        box_instances,
        cyl_instances,
        tine_instances,
    }
}

/// Evaluates instantaneous phase clock-bus displacements `c_p(theta)` for phases `0..8`
/// from the live flywheel/camshaft rotation angle `theta_rad`.
#[must_use]
fn compute_wedged_phase_mask(clock: &ClockSchedule, live_mask: u32, jam_margin_lens: bool) -> u32 {
    let mut mask = live_mask;
    if let Some(cam) = clock.train_mode.cam_spec()
        && (jam_margin_lens || mask == 0)
        && cam.wedge_safety_factor(clock) <= 1.0
    {
        let n_ph = clock.num_phases().clamp(1, 16);
        mask |= (1u32 << n_ph).saturating_sub(1);
    }
    mask
}

fn compute_phase_displacements(clock: &ClockSchedule, theta_rad: f32) -> ([f32; 4], [f32; 4]) {
    let u_frac = (f64::from(theta_rad) / std::f64::consts::TAU).rem_euclid(1.0);
    let n = clock.num_phases().clamp(1, 8);
    let mut d = [0.0_f32; 8];
    for (p, slot) in d.iter_mut().enumerate().take(n) {
        let (val, _) = clock.value_and_deriv_at_cycle_fraction(p, ClockChannel::Main, u_frac);
        *slot = if val.is_finite() { val as f32 } else { 0.0 };
    }
    ([d[0], d[1], d[2], d[3]], [d[4], d[5], d[6], d[7]])
}

/// Computes `(theta_rad, omega_dev_norm)` driving the 3D flywheel & camshaft uniforms.
///
/// - Live [`ClockDriveMode::ResonantFlywheel`]: reads exact `(theta, omega)` from
///   [`SimWorld::flywheel_state()`] and normalizes `(omega - target_omega) / target_omega`.
/// - Live [`ClockDriveMode::Kinematic`]: reads [`SimWorld::current_phase_degrees()`] with zero
///   speed deviation.
/// - Scrubbed replay (`Some(frame)`): smoothly derives `theta_rad` from `frame.phase_deg` and
///   replays normalized speed deviation from `frame.flywheel_omega` when resonant.
#[must_use]
fn compute_flywheel_kinematics(world: &SimWorld, scrub_frame: Option<&TraceFrame>) -> (f32, f32) {
    let target_omega = match world.clock().drive_mode {
        ClockDriveMode::ResonantFlywheel { target_omega, .. } => Some(target_omega),
        ClockDriveMode::Kinematic => None,
    };

    let (theta_rad, omega_dev) = if let Some(tf) = scrub_frame {
        let theta = (tf.phase_deg.rem_euclid(360.0)).to_radians() as f32;
        let dev = match (target_omega, tf.flywheel_omega) {
            (Some(t_omega), Some(w)) => {
                ((f64::from(w) - t_omega) / t_omega.abs().max(1.0e-12)) as f32
            }
            _ => 0.0,
        };
        (theta, dev)
    } else if let Some((theta_f64, omega_f64)) = world.flywheel_state() {
        let theta = theta_f64.rem_euclid(std::f64::consts::TAU) as f32;
        let dev = match target_omega {
            Some(t_omega) => ((omega_f64 - t_omega) / t_omega.abs().max(1.0e-12)) as f32,
            None => 0.0,
        };
        (theta, dev)
    } else {
        let theta = (world.current_phase_degrees().rem_euclid(360.0)).to_radians() as f32;
        (theta, 0.0)
    };

    let safe_theta = if theta_rad.is_finite() {
        theta_rad
    } else {
        0.0
    };
    let safe_dev = if omega_dev.is_finite() {
        omega_dev.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (safe_theta, safe_dev)
}

/// Audits flywheel/camshaft clearance, Scotch-yoke tangency, non-overlapping twin-wrist-pin
/// connecting links, and bounded overview transmission box count for any circuit spec.
#[cfg(test)]
pub(crate) fn audit_clock_transmission_for_spec(label: &str, spec: &CircuitSpec) {
    let (bmin, bmax) = circuit_bounds(spec);
    assert!(
        bmin.is_finite() && bmax.is_finite(),
        "{label}: non-finite circuit bounds"
    );
    let fw = build_flywheel_camshaft_assembly(spec, bmin, bmax);
    assert!(
        fw.shaft_center.is_finite() && fw.cam_radius > 0.0 && fw.cam_ecc > 0.0,
        "{label}: invalid flywheel/camshaft parameters"
    );
    let tx = build_clock_transmission_assembly(spec, bmin, bmax, &fw);
    assert!(
        tx.box_instances.len() <= 600,
        "{label}: overview clock transmission must stay compact (<= 600 boxes), got {}",
        tx.box_instances.len()
    );
    for inst in tx
        .box_instances
        .iter()
        .chain(tx.cyl_instances.iter())
        .chain(tx.tine_instances.iter())
    {
        assert!(
            inst.base_center.iter().all(|v| v.is_finite())
                && inst.size.iter().all(|v| v.is_finite() && *v > 0.0),
            "{label}: non-finite or zero-sized clock transmission instance"
        );
    }
    for pin in &tx.cyl_instances {
        let cp = (pin.meta >> CLOCK_PART_SHIFT) & 7;
        assert!(
            cp == 1 || cp == 2,
            "{label}: wrist pin must move with yoke (1) or bus rail (2), got clock_part={cp}"
        );
    }
    for link in tx
        .box_instances
        .iter()
        .filter(|i| ((i.meta >> CLOCK_PART_SHIFT) & 7) == 4)
    {
        assert!(
            link.size[0] >= fw.cam_ecc + 0.50,
            "{label}: connecting link rest span ({:.3}) too short for cam_ecc={:.3}",
            link.size[0],
            fw.cam_ecc
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_eda::{SequentialPdk, synthesize_rev_risc4};
    use steric_sim::{MaterialPreset, PresetCircuit, build_preset_circuit};

    /// Evaluates the exact world-space X coordinate of a vertex transformed identically to
    /// `vs_main` in `shaders.wgsl` at flywheel rotation angle `theta_fw`.
    fn transformed_world_x(
        inst: &BoxInstance,
        local_corner: Vec3,
        shaft_center: Vec3,
        theta_fw: f32,
    ) -> f32 {
        let p0 = Vec3::from_array(inst.base_center) + local_corner * Vec3::from_array(inst.size);
        let kind_bits = (inst.meta >> 4) & 15;
        if (KIND_FLYWHEEL_RIM..=KIND_CAM_LOBE).contains(&kind_bits) {
            let theta = theta_fw + inst.extra;
            let (s, c) = theta.sin_cos();
            let rx = p0.x - shaft_center.x;
            let rz = p0.z - shaft_center.z;
            shaft_center.x + c * rx + s * rz
        } else {
            p0.x
        }
    }

    fn assert_assembly_disjoint_from_bounds(
        label: &str,
        asm: &FlywheelCamshaftAssembly,
        bounds_min: Vec3,
    ) {
        let box_mesh = build_chamfered_box(0.08);
        let cyl_mesh = build_cylinder_y(24);
        let rim_mesh = build_flywheel_rim_y(36, FLYWHEEL_INNER_RATIO);

        let groups: [(&str, &[BoxInstance], &[MeshVertex]); 3] = [
            ("box", &asm.box_instances, &box_mesh.vertices),
            ("cyl", &asm.cyl_instances, &cyl_mesh.vertices),
            ("rim", &asm.rim_instances, &rim_mesh.vertices),
        ];

        for (group_name, instances, vertices) in groups {
            for inst in instances {
                assert_eq!(
                    inst.rod_id,
                    u32::MAX,
                    "{label}/{group_name}: flywheel/camshaft instances must not collide with pickable rod IDs"
                );
                for step in 0..16 {
                    let theta = (step as f32) * std::f32::consts::TAU / 16.0;
                    for v in vertices {
                        let wx = transformed_world_x(
                            inst,
                            Vec3::from_array(v.pos),
                            asm.shaft_center,
                            theta,
                        );
                        assert!(
                            wx.is_finite(),
                            "{label}/{group_name}: non-finite world X at theta={theta}"
                        );
                        assert!(
                            wx <= bounds_min.x - 0.8,
                            "{label}/{group_name}: mesh vertex intersects or crowds circuit bounds_min.x ({}): wx={wx:.4} at theta={theta:.3}",
                            bounds_min.x
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn resonant_flywheel_assembly_for_rev_risc4_has_expected_parts_and_clearance() {
        let period = 2800.0;
        let res =
            synthesize_rev_risc4(MaterialPreset::DiamondNm, period, SequentialPdk::Pdk1Rotary);
        assert!(res.is_ok(), "synthesize_rev_risc4 failed: {res:?}");
        let Ok(mut layout) = res else {
            return;
        };
        let scale = layout.spec.scale;
        layout.spec.clock =
            layout
                .spec
                .clock
                .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                    scale, 6.0e10, 1.0e6, period, 100.0,
                ));

        let (bmin, bmax) = circuit_bounds(&layout.spec);
        let asm = build_flywheel_camshaft_assembly(&layout.spec, bmin, bmax);

        assert!(asm.is_resonant);
        assert_eq!(
            asm.rim_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_RIM)
                .count(),
            1
        );
        assert_eq!(
            asm.box_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_NOTCH)
                .count(),
            1
        );
        // 1 horizontal camshaft axle + 1 central flywheel hub boss in `cyl_instances`.
        assert_eq!(
            asm.cyl_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_SPOKE)
                .count(),
            2
        );
        // 2 static bearing pillow blocks + 2 static bearing journal collars.
        assert_eq!(
            asm.box_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_CAM_BEARING)
                .count(),
            2
        );
        assert_eq!(
            asm.cyl_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_CAM_BEARING)
                .count(),
            2
        );

        let spoke_angles: Vec<f32> = asm
            .box_instances
            .iter()
            .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_SPOKE)
            .map(|i| i.extra)
            .collect();
        assert_eq!(spoke_angles.len(), FLYWHEEL_SPOKE_COUNT);
        for (k, &ang) in spoke_angles.iter().enumerate() {
            let expected = (k as f32) * std::f32::consts::TAU / (FLYWHEEL_SPOKE_COUNT as f32);
            assert!((ang - expected).abs() < 1.0e-5);
        }

        let lobe_angles: Vec<f32> = asm
            .cyl_instances
            .iter()
            .filter(|i| ((i.meta >> 4) & 15) == KIND_CAM_LOBE)
            .map(|i| i.extra)
            .collect();
        assert_eq!(lobe_angles.len(), 8);
        for (p, &ang) in lobe_angles.iter().enumerate() {
            let expected = (p as f32) * std::f32::consts::TAU / 8.0;
            assert!((ang - expected).abs() < 1.0e-5);
        }

        assert_assembly_disjoint_from_bounds("rev_risc4_resonant", &asm, bmin);
    }

    #[test]
    fn kinematic_camshaft_assembly_omits_flywheel_rotor_and_spaces_phase_lobes() {
        let shift_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        let (sbmin, sbmax) = circuit_bounds(&shift_spec);
        let shift_asm = build_flywheel_camshaft_assembly(&shift_spec, sbmin, sbmax);

        assert!(!shift_asm.is_resonant);
        assert_eq!(shift_asm.rim_instances.len(), 0);
        assert_eq!(
            shift_asm
                .box_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_SPOKE)
                .count(),
            0
        );
        assert_eq!(
            shift_asm
                .box_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_NOTCH)
                .count(),
            0
        );
        // Compact kinematic camshaft has 1 main axle cylinder (no flywheel hub boss).
        assert_eq!(
            shift_asm
                .cyl_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_SPOKE)
                .count(),
            1
        );

        let lobe_angles: Vec<f32> = shift_asm
            .cyl_instances
            .iter()
            .filter(|i| ((i.meta >> 4) & 15) == KIND_CAM_LOBE)
            .map(|i| i.extra)
            .collect();
        assert_eq!(lobe_angles.len(), 4);
        for (p, &ang) in lobe_angles.iter().enumerate() {
            let expected = (p as f32) * std::f32::consts::TAU / 4.0;
            assert!((ang - expected).abs() < 1.0e-5);
        }
        assert_assembly_disjoint_from_bounds("shift_register_kinematic", &shift_asm, sbmin);

        let nor_spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let (nbmin, nbmax) = circuit_bounds(&nor_spec);
        let nor_asm = build_flywheel_camshaft_assembly(&nor_spec, nbmin, nbmax);
        assert!(!nor_asm.is_resonant);
        assert_eq!(nor_asm.rim_instances.len(), 0);
        assert_eq!(
            nor_asm
                .cyl_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_FLYWHEEL_SPOKE)
                .count(),
            1
        );
        assert_eq!(
            nor_asm
                .cyl_instances
                .iter()
                .filter(|i| ((i.meta >> 4) & 15) == KIND_CAM_LOBE)
                .count(),
            nor_spec.clock.num_phases().clamp(1, 8)
        );
        assert_assembly_disjoint_from_bounds("nor_gate_kinematic", &nor_asm, nbmin);
    }

    #[test]
    fn flywheel_kinematics_tracks_live_flywheel_kinematic_and_scrub_frames() {
        // 1. ResonantFlywheel live + scrub
        let mut fw_spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let period = 120.0;
        let scale = fw_spec.scale;
        fw_spec.clock = fw_spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                scale, 1.0e5, 1.0e6, period, 100.0,
            ));
        let fw_res = SimWorld::new(fw_spec, 42);
        assert!(fw_res.is_ok(), "SimWorld::new failed for resonant flywheel");
        let Ok(mut fw_world) = fw_res else {
            return;
        };
        fw_world.set_trace_recording(64, 1);
        fw_world.step_n(25);

        let (live_theta, live_dev) = compute_flywheel_kinematics(&fw_world, None);
        assert!(live_theta > 0.0 && live_theta < std::f32::consts::TAU);
        assert!(live_dev.is_finite() && live_dev.abs() <= 1.0);

        let last_frame = fw_world.trace().back();
        assert!(last_frame.is_some(), "expected recorded trace frames");
        if let Some(frame) = last_frame {
            let (scrub_theta, scrub_dev) = compute_flywheel_kinematics(&fw_world, Some(frame));
            let expected_theta = (frame.phase_deg.rem_euclid(360.0)).to_radians() as f32;
            assert!((scrub_theta - expected_theta).abs() < 1.0e-4);
            assert!(scrub_dev.is_finite() && scrub_dev.abs() <= 1.0);
        }

        // 2. Kinematic live + scrub
        let kin_spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let kin_res = SimWorld::new(kin_spec, 7);
        assert!(kin_res.is_ok(), "SimWorld::new failed for kinematic test");
        let Ok(mut kin_world) = kin_res else {
            return;
        };
        kin_world.set_trace_recording(64, 1);
        kin_world.step_n(25);

        let (kin_theta, kin_dev) = compute_flywheel_kinematics(&kin_world, None);
        let expected_kin =
            (kin_world.current_phase_degrees().rem_euclid(360.0)).to_radians() as f32;
        assert!((kin_theta - expected_kin).abs() < 1.0e-4);
        assert_eq!(kin_dev, 0.0);

        let first_frame = kin_world.trace().front();
        assert!(first_frame.is_some(), "expected recorded kinematic frames");
        if let Some(frame) = first_frame {
            let (scrub_theta, scrub_dev) = compute_flywheel_kinematics(&kin_world, Some(frame));
            assert!((scrub_theta - (frame.phase_deg as f32).to_radians()).abs() < 1.0e-4);
            assert_eq!(scrub_dev, 0.0);
        }
    }

    #[test]
    fn exploded_assembly_layers_separate_monotonically_and_build_plate_is_grounded() {
        use steric_eda::{
            MirrorPnrOptions, Pdk0Rules, build_cuccaro_adder_rev, lower_rev_netlist,
            place_and_route_mirror,
        };

        let rev = build_cuccaro_adder_rev(1);
        let graph = lower_rev_netlist(&rev).expect("lower cuccaro1");
        let layout = place_and_route_mirror(
            &graph,
            Pdk0Rules::for_material(MaterialPreset::PolymerMm),
            MirrorPnrOptions::retractile_pdk0(1_200.0),
        );

        // Verify vertical layer explosion strictly separates guides < Tier-0 Lo < Tier-0 Hi < Z-coupler < Tier-1 Lo < Tier-1 Hi.
        let exploded = ViewSettings {
            explode_factor: 1.0,
            ..ViewSettings::default()
        };
        let step = explode_step_strokes(exploded);
        assert!(step > 1.0);
        let zs: Vec<f32> = (0..=5)
            .map(|layer| explode_layer_z_offset(layer, step))
            .collect();
        for win in zs.windows(2) {
            assert!(
                win[1] > win[0],
                "explode layers must increase monotonically: {zs:?}"
            );
        }
        // Build-plate preview mode disables explosion offset.
        let plate_settings = ViewSettings {
            explode_factor: 1.0,
            build_plate_preview: true,
            ..ViewSettings::default()
        };
        assert_eq!(explode_step_strokes(plate_settings), 0.0);

        // Verify build-plate preview builds all 4 plate zones cleanly grounded on z = 0.
        let plate = build_plate_preview_assembly(&layout.spec);
        assert!(plate.box_instances.len() > 20);
        assert!(plate.cyl_instances.len() >= 8);
        assert_eq!(plate.cyl_y_instances.len(), 1);
        for inst in plate
            .box_instances
            .iter()
            .chain(plate.cyl_instances.iter())
            .chain(plate.cyl_y_instances.iter())
        {
            assert_eq!(inst.rod_id, u32::MAX);
            assert!(inst.base_center.iter().all(|v| v.is_finite()));
            assert!(inst.size.iter().all(|v| v.is_finite() && *v > 0.0));
            let z_bottom = inst.base_center[2] - 0.5 * inst.size[2];
            assert!(
                z_bottom >= -0.30,
                "build-plate part fell below bed slab: z_bottom={z_bottom:.3}"
            );
        }
    }

    #[test]
    fn clock_transmission_links_camshaft_to_clocked_rods_with_exact_yoke_tangency() {
        let shift_spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        let (bmin, bmax) = circuit_bounds(&shift_spec);
        let fw = build_flywheel_camshaft_assembly(&shift_spec, bmin, bmax);
        let tx = build_clock_transmission_assembly(&shift_spec, bmin, bmax, &fw);

        let yoke_parts: Vec<&BoxInstance> = tx
            .box_instances
            .iter()
            .filter(|i| ((i.meta >> CLOCK_PART_SHIFT) & 7) == 1)
            .collect();
        let bus_parts: Vec<&BoxInstance> = tx
            .box_instances
            .iter()
            .filter(|i| ((i.meta >> CLOCK_PART_SHIFT) & 7) == 2)
            .collect();
        let link_parts: Vec<&BoxInstance> = tx
            .box_instances
            .iter()
            .filter(|i| ((i.meta >> CLOCK_PART_SHIFT) & 7) == 4)
            .collect();

        assert!(
            !yoke_parts.is_empty(),
            "expected Scotch-yoke follower parts for ShiftRegister4Bit"
        );
        assert!(
            !bus_parts.is_empty(),
            "expected under-die phase clock-bus rails for ShiftRegister4Bit"
        );
        assert!(
            !link_parts.is_empty(),
            "expected articulated connecting links between drop-leg and bus wrist pins"
        );
        assert!(
            !tx.cyl_instances.is_empty(),
            "expected moving wrist pins for ShiftRegister4Bit"
        );
        for pin in &tx.cyl_instances {
            let cp = (pin.meta >> CLOCK_PART_SHIFT) & 7;
            assert!(
                cp == 1 || cp == 2,
                "wrist pins must move with drop-leg (1) or bus rail (2), never stay fixed (0)"
            );
        }
        for link in &link_parts {
            assert!(
                link.size[0] >= fw.cam_ecc + 0.50,
                "connecting link rest span ({:.3}) must keep wrist pins non-overlapping across full throw",
                link.size[0]
            );
        }
        assert!(
            !tx.tine_instances.is_empty(),
            "expected per-rod compliant spring drive tines for ShiftRegister4Bit"
        );

        // Verify exact Scotch-yoke tangency against the rotating eccentric cam lobe across a full revolution.
        for p in 0..fw.lobe_y.len() {
            let phase_angle = (p as f32) * std::f32::consts::TAU / (fw.lobe_y.len() as f32);
            let y_p = fw.lobe_y[p];
            let cheeks: Vec<&BoxInstance> = yoke_parts
                .iter()
                .copied()
                .filter(|i| {
                    ((i.meta >> 12) & 15) == (p as u32)
                        && (i.base_center[1] - y_p).abs() < 1.0e-4
                        && (i.base_center[2] - fw.shaft_center.z).abs() < 1.0e-4
                        && (i.base_center[0] - fw.shaft_center.x).abs()
                            < fw.cam_radius + i.size[0] + 0.05
                        && (i.base_center[0] - fw.shaft_center.x).abs() > fw.cam_radius * 0.5
                })
                .collect();
            if cheeks.len() == 2 {
                let left = cheeks
                    .iter()
                    .min_by(|a, b| a.base_center[0].total_cmp(&b.base_center[0]))
                    .unwrap();
                let right = cheeks
                    .iter()
                    .max_by(|a, b| a.base_center[0].total_cmp(&b.base_center[0]))
                    .unwrap();
                for step in 0..16 {
                    let theta = (step as f32) * std::f32::consts::TAU / 16.0;
                    let lobe_cx = fw.shaft_center.x + fw.cam_ecc * (theta + phase_angle).cos();
                    let dx = fw.cam_ecc * (theta + phase_angle).cos();
                    let left_inner = left.base_center[0] + 0.5 * left.size[0] + dx;
                    let right_inner = right.base_center[0] - 0.5 * right.size[0] + dx;
                    assert!(
                        (left_inner - (lobe_cx - fw.cam_radius)).abs() < 1.0e-4,
                        "left yoke cheek lost tangency on phase {p} at step {step}"
                    );
                    assert!(
                        (right_inner - (lobe_cx + fw.cam_radius)).abs() < 1.0e-4,
                        "right yoke cheek lost tangency on phase {p} at step {step}"
                    );
                }
            }
        }

        // Under-die bus rails must sit strictly below the circuit die and never occupy pickable rod IDs.
        for b in &bus_parts {
            assert_eq!(b.rod_id, u32::MAX);
            assert!(
                b.base_center[2] + 0.5 * b.size[2] < bmin.z,
                "under-die bus rail intrudes into circuit Z slab"
            );
        }

        // Every compliant spring tine must reference a valid clocked linear rod and span up to its underside.
        for tine in &tx.tine_instances {
            if ((tine.meta >> CLOCK_PART_SHIFT) & 7) != 3 {
                continue;
            }
            let rod_idx = tine.rod_id as usize;
            let rod = &shift_spec.rods[rod_idx];
            assert!(matches!(rod.motion, MotionKind::Linear(_)));
            let rod_bot_z = rod.origin[2] - 0.5 * rod.cross_section[1];
            let tine_top_z = tine.base_center[2] + 0.5 * tine.size[2];
            assert!(
                (tine_top_z - (rod_bot_z + 0.02)).abs() < 0.05,
                "tine top ({tine_top_z:.3}) must contact rod bottom ({rod_bot_z:.3})"
            );
        }

        // Verify live phase displacement helper matches ClockSchedule directly.
        let (lo, hi) = compute_phase_displacements(&shift_spec.clock, 0.75);
        for (p, &v) in lo.iter().chain(hi.iter()).enumerate() {
            assert!(v.is_finite());
            if p < shift_spec.clock.num_phases() {
                assert!((-1.0e-5..=1.0 + 1.0e-5).contains(&v));
            }
        }

        // Large-circuit scalability check: Mechanical SRAM 8x16 must stay compact in transmission boxes.
        let sram_layout = steric_eda::synthesize_rev_sram(
            8,
            16,
            steric_eda::RevSramOptions::diamond_flywheel(240.0),
        )
        .expect("synthesize_rev_sram(8, 16)");
        let sram_spec = sram_layout.spec;
        let (sbmin, sbmax) = circuit_bounds(&sram_spec);
        let sfw = build_flywheel_camshaft_assembly(&sram_spec, sbmin, sbmax);
        let stx = build_clock_transmission_assembly(&sram_spec, sbmin, sbmax, &sfw);
        assert!(
            stx.box_instances.len() <= 512,
            "expected compact under-die transmission grid on large circuits, got {} boxes",
            stx.box_instances.len()
        );
        assert!(
            !stx.tine_instances.is_empty(),
            "expected clocked spring tines on MechanicalSram8x16"
        );
    }

    #[test]
    fn wgsl_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(SHADER_WGSL).unwrap_or_else(|err| {
            panic!(
                "WGSL parse error in shaders.wgsl:\n{}",
                err.emit_to_string(SHADER_WGSL)
            );
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        if let Err(err) = validator.validate(&module) {
            panic!(
                "WGSL validation error in shaders.wgsl:\n{}",
                err.emit_to_string(SHADER_WGSL)
            );
        }
    }
}
