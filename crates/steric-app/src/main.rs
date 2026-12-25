//! `steric-app`: Interactive 3D CAD workbench for nanomechanical & macro rod logic.

mod camera;
mod drawer;
mod icons;
mod mesh;
mod renderer;

use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use lumina::{
    AlignItems, Color, ColorScheme, CursorStyle, EventResult, ForeignTextureId, JustifyContent,
    Key, KeyEvent, Overflow, Position, PreferenceOverrides, Radius, Role, Shortcut, Signal, Space,
    View, clone,
};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{ToastLayerExt, Tooltip};
use lumina_ui::prelude::*;
use lumina_ui::theme::{FrostedTheme, ObsidianTheme, ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    AlertVariant, BadgeVariant, ButtonVariant, ControlSize, ScrollController, TextFieldState,
    ToastHost, ToolbarItem, ToolbarOverflow, ToolbarPriority, alert, badge, button, chip,
    disclosure_group, icon_button, interactive_surface, menu_item, menu_separator, scroll_view,
    segmented_control, slider, split_view, status_bar, text_input, toolbar, with_control_size,
};
use steric_eda::{
    DrcSeverity, SequentialPdk, StlExportOptions, compute_layout_stats,
    export_printable_assembly_stl, export_split_plates_stl, run_basic_drc, synthesize_alu_cpu_4bit,
    synthesize_counter_2bit, synthesize_counter_2bit_pdk1, synthesize_full_adder,
};
use steric_sim::{
    AdiabaticPoint, Axis, CircuitSpec, ClockChannel, MaterialPreset, PresetCircuit, RodRole,
    RodSnapshot, SimWorld, ThermalPoint, TraceFrame, adiabatic_sweep_to_csv,
    build_merkle_rotary_shift_register, build_preset_circuit, build_reversible_fredkin_gate,
    format_energy_si, format_force_si, format_freq_si, format_length_si, run_adiabatic_sweep,
    run_thermal_sweep, thermal_sweep_to_csv,
};

use crate::drawer::{DrawerActions, DrawerData, RibbonSample, build_drawer};
use crate::renderer::{ColorMode, StericRenderer, ViewSettings};

/// Workbench circuit choices (PDK-0 linear, PDK-1 Merkle rotary, reversible sub-kT, and synthesized circuits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkbenchCircuit {
    ShiftRegister4Bit,
    RotaryShiftRegisterPdk1,
    RotaryCounter2Bit,
    Counter2Bit,
    AluCpu4Bit,
    ReversibleFredkin,
    SynthesizedFullAdder,
    NorGate,
    AdiabaticInverter,
}

impl WorkbenchCircuit {
    const ALL: [Self; 9] = [
        Self::ShiftRegister4Bit,
        Self::RotaryShiftRegisterPdk1,
        Self::RotaryCounter2Bit,
        Self::Counter2Bit,
        Self::AluCpu4Bit,
        Self::ReversibleFredkin,
        Self::SynthesizedFullAdder,
        Self::NorGate,
        Self::AdiabaticInverter,
    ];

    /// Concise, plain-language label used in the toolbar circuit selector.
    const fn menu_label(self) -> &'static str {
        match self {
            Self::ShiftRegister4Bit => "4-Bit Shift Register",
            Self::RotaryShiftRegisterPdk1 => "Merkle Rotary Ring",
            Self::RotaryCounter2Bit => "Merkle 2-Bit Counter",
            Self::Counter2Bit => "EDA 2-Bit Counter",
            Self::AluCpu4Bit => "4-Bit ALU CPU",
            Self::ReversibleFredkin => "Reversible Fredkin Gate",
            Self::SynthesizedFullAdder => "EDA 1-Bit Full Adder",
            Self::NorGate => "2-Input NOR Gate",
            Self::AdiabaticInverter => "Adiabatic Inverter",
        }
    }

    /// Full descriptive title shown in the left inspector header.
    const fn title(self) -> &'static str {
        match self {
            Self::ShiftRegister4Bit => "4-Phase 4-Bit Shift Register",
            Self::RotaryShiftRegisterPdk1 => "Merkle Rotary Ring (PDK-1)",
            Self::RotaryCounter2Bit => "Merkle Rotary 2-Bit Counter (PDK-1)",
            Self::Counter2Bit => "EDA 2-Bit Sequential Counter (PDK-0)",
            Self::AluCpu4Bit => "4-Bit Mechanical ALU CPU (PDK-1)",
            Self::ReversibleFredkin => "Reversible Fredkin Gate (Sub-kT)",
            Self::SynthesizedFullAdder => "EDA 1-Bit Full Adder (Synthesized)",
            Self::NorGate => "2-Input NOR Gate",
            Self::AdiabaticInverter => "Adiabatic Inverter (NOT)",
        }
    }

    fn build_spec(self, material: MaterialPreset) -> CircuitSpec {
        match self {
            Self::ShiftRegister4Bit => {
                build_preset_circuit(PresetCircuit::ShiftRegister4Bit, material)
            }
            Self::RotaryShiftRegisterPdk1 => {
                build_merkle_rotary_shift_register(material, [true, false], 200.0)
            }
            Self::RotaryCounter2Bit => synthesize_counter_2bit_pdk1(material, 200.0)
                .map(|l| l.spec)
                .unwrap_or_else(|_| {
                    build_merkle_rotary_shift_register(material, [true, false], 200.0)
                }),
            Self::Counter2Bit => synthesize_counter_2bit(material, 200.0)
                .map(|l| l.spec)
                .unwrap_or_else(|_| {
                    build_preset_circuit(PresetCircuit::ShiftRegister4Bit, material)
                }),
            Self::AluCpu4Bit => synthesize_alu_cpu_4bit(material, 200.0, SequentialPdk::Pdk1Rotary)
                .map(|l| l.spec)
                .unwrap_or_else(|_| {
                    build_merkle_rotary_shift_register(material, [true, false], 200.0)
                }),
            Self::ReversibleFredkin => {
                build_reversible_fredkin_gate(material, [true, true, false], 300.0)
            }
            Self::SynthesizedFullAdder => synthesize_full_adder(material, 160.0)
                .map(|l| l.spec)
                .unwrap_or_else(|_| build_preset_circuit(PresetCircuit::NorGate, material)),
            Self::NorGate => build_preset_circuit(PresetCircuit::NorGate, material),
            Self::AdiabaticInverter => {
                build_preset_circuit(PresetCircuit::AdiabaticInverter, material)
            }
        }
    }
}

/// Shared simulation + viewport controller state owned on the UI thread.
struct WorkbenchState {
    world: SimWorld,
    preset: WorkbenchCircuit,
    material: MaterialPreset,
    playing: bool,
    /// Target visual clock cycles per real wall-clock second.
    cycles_per_sec: f64,
    input_a: bool,
    input_b: bool,
    input_cin: bool,
    alu_op: u8,
    alu_imm: u8,
    custom_circuit_label: Option<String>,
    custom_circuit_spec: Option<CircuitSpec>,

    renderer: Option<StericRenderer>,
    settings: ViewSettings,

    // Orbit/pan/click pointer tracking.
    pointer_down: bool,
    pan_mode: bool,
    press_pos: [f32; 2],
    last_pos: [f32; 2],
    drag_distance: f32,

    // Frame timing & throttled UI HUD refresh.
    last_frame: Instant,
    last_hud_sync: Instant,
    fps_smooth: f32,
    drc_errors: usize,
    drc_warnings: usize,
    cached_footprint_dims: String,
    cached_footprint_dofs: String,
    rod_list_show_all: bool,
    rod_list_page: usize,
    visible_rod_indices: Vec<usize>,

    // Timeline scrubbing & cached sweep curves.
    scrub_index: Option<usize>,
    last_slider_frac: f32,
    adiabatic_points: Vec<AdiabaticPoint>,
    thermal_points: Vec<ThermalPoint>,
}

impl WorkbenchState {
    fn new(initial_json: Option<PathBuf>) -> Result<Self, steric_sim::SimError> {
        let preset = WorkbenchCircuit::ShiftRegister4Bit;
        let mut material = MaterialPreset::DiamondNm;
        let mut custom_circuit_label = None;
        let mut custom_circuit_spec = None;

        let spec = if let Some(path) = initial_json {
            match fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|raw| CircuitSpec::from_json(&raw).map_err(|e| e.to_string()))
            {
                Ok(loaded) => {
                    material = if loaded.scale.length_m < 1.0e-6 {
                        MaterialPreset::DiamondNm
                    } else {
                        MaterialPreset::PolymerMm
                    };
                    let title = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map_or_else(|| loaded.name.clone(), |f| format!("{} ({f})", loaded.name));
                    custom_circuit_label = Some(title);
                    custom_circuit_spec = Some(loaded.clone());
                    loaded
                }
                Err(err) => {
                    eprintln!(
                        "Failed to load {}: {err}; falling back to default preset",
                        path.display()
                    );
                    preset.build_spec(material)
                }
            }
        } else {
            preset.build_spec(material)
        };
        let drc = run_basic_drc(&spec);
        let drc_errors = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .count();
        let drc_warnings = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Warning)
            .count();

        let (cached_footprint_dims, cached_footprint_dofs) =
            format_footprint_parts(&spec, material);
        let mut world = SimWorld::new(spec, 2026)?;
        let steps_per_cycle = (world.clock().period_reduced / world.dt_reduced()).max(1.0);
        let stride = ((steps_per_cycle / 180.0).round() as u64).max(1);
        world.set_trace_recording(360, stride);

        let now = Instant::now();
        Ok(Self {
            world,
            preset,
            material,
            playing: true,
            cycles_per_sec: 0.45,
            input_a: false,
            input_b: false,
            input_cin: false,
            alu_op: 0,
            alu_imm: 1,
            custom_circuit_label,
            custom_circuit_spec,
            renderer: None,
            settings: ViewSettings::default(),
            pointer_down: false,
            pan_mode: false,
            press_pos: [0.0, 0.0],
            last_pos: [0.0, 0.0],
            drag_distance: 0.0,
            last_frame: now,
            last_hud_sync: now,
            fps_smooth: 60.0,
            drc_errors,
            drc_warnings,
            cached_footprint_dims,
            cached_footprint_dofs,
            rod_list_show_all: false,
            rod_list_page: 0,
            visible_rod_indices: Vec::new(),
            scrub_index: None,
            last_slider_frac: 1.0,
            adiabatic_points: Vec::new(),
            thermal_points: Vec::new(),
        })
    }

    fn load_spec_into_world(&mut self, spec: CircuitSpec, reset_camera: bool) {
        let drc = run_basic_drc(&spec);
        self.drc_errors = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .count();
        self.drc_warnings = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Warning)
            .count();
        let (dims, dofs) = format_footprint_parts(&spec, self.material);
        self.cached_footprint_dims = dims;
        self.cached_footprint_dofs = dofs;
        self.rod_list_page = 0;

        if let Some(r) = self.renderer.as_mut() {
            r.load_circuit(&spec, reset_camera);
        }

        if let Ok(mut world) = SimWorld::new(spec, 2026) {
            let steps_per_cycle = (world.clock().period_reduced / world.dt_reduced()).max(1.0);
            let stride = ((steps_per_cycle / 180.0).round() as u64).max(1);
            world.set_trace_recording(360, stride);
            self.world = world;
            self.scrub_index = None;
            self.last_slider_frac = 1.0;
            self.adiabatic_points.clear();
            self.thermal_points.clear();
            self.settings.selected_rod = if self.world.spec().rods.is_empty() {
                None
            } else {
                Some(0)
            };
        }
    }

    fn load_custom_spec(&mut self, spec: CircuitSpec, label: String) {
        self.material = if spec.scale.length_m < 1.0e-6 {
            MaterialPreset::DiamondNm
        } else {
            MaterialPreset::PolymerMm
        };
        self.custom_circuit_label = Some(label);
        self.custom_circuit_spec = Some(spec.clone());
        self.load_spec_into_world(spec, true);
    }

    fn set_dual_rail_input_live(&mut self, base: &str, value: bool) {
        let p_name = format!("{base}_p");
        let p_fo = format!("{base}_p_fo");
        let n_name = format!("{base}_n");
        let n_fo = format!("{base}_n_fo");
        let mut p_indices = Vec::new();
        let mut n_indices = Vec::new();
        for (i, r) in self.world.spec().rods.iter().enumerate() {
            if r.name == p_name || r.name.starts_with(&p_fo) {
                p_indices.push(i);
            } else if r.name == n_name || r.name.starts_with(&n_fo) {
                n_indices.push(i);
            }
        }
        let q_pos = if value { 1.0 } else { 0.0 };
        for pi in p_indices {
            self.world.set_constant_input(pi, q_pos);
        }
        for ni in n_indices {
            self.world.set_constant_input(ni, 1.0 - q_pos);
        }
    }

    fn reload_circuit(&mut self, reset_camera: bool) {
        if let Some(custom) = self.custom_circuit_spec.clone() {
            self.load_spec_into_world(custom, reset_camera);
            return;
        }
        let mut spec = self.preset.build_spec(self.material);
        let apply_input = |spec: &mut CircuitSpec, rod_idx: usize, val: bool| {
            let q = if val { 1.0 } else { 0.0 };
            if let Some(r) = spec.rods.get_mut(rod_idx) {
                r.initial_q = q;
            }
            for d in &mut spec.drives {
                if d.rod == rod_idx {
                    d.constant_target = q;
                }
            }
        };
        let apply_dual_rail_by_name = |spec: &mut CircuitSpec, base: &str, val: bool| {
            let p_name = format!("{base}_p");
            let p_fo = format!("{base}_p_fo");
            let n_name = format!("{base}_n");
            let n_fo = format!("{base}_n_fo");
            let p_indices: Vec<usize> = spec
                .rods
                .iter()
                .enumerate()
                .filter(|(_, r)| r.name == p_name || r.name.starts_with(&p_fo))
                .map(|(i, _)| i)
                .collect();
            let n_indices: Vec<usize> = spec
                .rods
                .iter()
                .enumerate()
                .filter(|(_, r)| r.name == n_name || r.name.starts_with(&n_fo))
                .map(|(i, _)| i)
                .collect();
            for pi in p_indices {
                apply_input(spec, pi, val);
            }
            for ni in n_indices {
                apply_input(spec, ni, !val);
            }
        };
        match self.preset {
            WorkbenchCircuit::AdiabaticInverter => {
                apply_input(&mut spec, 0, self.input_a);
            }
            WorkbenchCircuit::NorGate => {
                apply_input(&mut spec, 0, self.input_a);
                apply_input(&mut spec, 1, self.input_b);
            }
            WorkbenchCircuit::SynthesizedFullAdder | WorkbenchCircuit::ReversibleFredkin => {
                apply_input(&mut spec, 0, self.input_a);
                apply_input(&mut spec, 1, self.input_b);
                apply_input(&mut spec, 2, self.input_cin);
            }
            WorkbenchCircuit::AluCpu4Bit => {
                apply_dual_rail_by_name(&mut spec, "op0", (self.alu_op & 1) != 0);
                apply_dual_rail_by_name(&mut spec, "op1", (self.alu_op & 2) != 0);
                apply_dual_rail_by_name(&mut spec, "imm0", (self.alu_imm & 1) != 0);
                apply_dual_rail_by_name(&mut spec, "imm1", (self.alu_imm & 2) != 0);
                apply_dual_rail_by_name(&mut spec, "imm2", (self.alu_imm & 4) != 0);
                apply_dual_rail_by_name(&mut spec, "imm3", (self.alu_imm & 8) != 0);
            }
            WorkbenchCircuit::ShiftRegister4Bit
            | WorkbenchCircuit::RotaryShiftRegisterPdk1
            | WorkbenchCircuit::RotaryCounter2Bit
            | WorkbenchCircuit::Counter2Bit => {}
        }
        self.load_spec_into_world(spec, reset_camera);
    }

    fn reset_camera(&mut self) {
        let cam = camera::OrbitCamera::frame_circuit(self.world.spec());
        if let Some(r) = self.renderer.as_mut() {
            r.camera = cam;
        }
    }

    fn current_scrub_frame(&self) -> Option<&TraceFrame> {
        let idx = self.scrub_index?;
        let trace = self.world.trace();
        trace.get(idx).or_else(|| trace.back())
    }

    fn snap_for_rod(&self, idx: usize) -> Option<RodSnapshot> {
        if let Some(tf) = self.current_scrub_frame() {
            let q = f64::from(tf.rod_q.get(idx).copied().unwrap_or(0.0));
            let v = f64::from(tf.rod_v.get(idx).copied().unwrap_or(0.0));
            let axial_strain = f64::from(tf.rod_axial_strain.get(idx).copied().unwrap_or(0.0));
            let steric_force = f64::from(tf.rod_steric_force.get(idx).copied().unwrap_or(0.0));
            let dissipation_rate = f64::from(tf.rod_diss_rate.get(idx).copied().unwrap_or(0.0));
            let logic_level = if q < 0.25 {
                Some(false)
            } else if q > 0.75 {
                Some(true)
            } else {
                None
            };
            Some(RodSnapshot {
                q,
                v,
                axial_strain,
                steric_force,
                dissipation_rate,
                logic_level,
            })
        } else {
            self.world.rod_snapshot(idx)
        }
    }

    fn step_phase_degrees(&mut self, degrees: f64) {
        self.scrub_index = None;
        let dt_target = self.world.clock().period_reduced * (degrees / 360.0);
        let steps = (dt_target / self.world.dt_reduced()).round().max(1.0) as u64;
        self.world.step_n(steps);
    }

    fn tick_and_render(&mut self) -> Option<wgpu::CommandBuffer> {
        let now = Instant::now();
        let raw_wall_dt = (now - self.last_frame).as_secs_f64().clamp(0.0005, 0.25);
        self.last_frame = now;
        let inst_fps = (1.0 / raw_wall_dt) as f32;
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;

        if self.playing && self.scrub_index.is_none() {
            // Strict 6 ms wall-clock physics budget keeps multi-hundred-rod CPUs locked at 60 fps.
            let sim_wall_dt = raw_wall_dt.min(0.025);
            let period = self.world.clock().period_reduced;
            let sim_dt_budget = sim_wall_dt * self.cycles_per_sec * period;
            let target_steps =
                ((sim_dt_budget / self.world.dt_reduced()).round() as u64).clamp(1, 2000);
            let sim_start = Instant::now();
            let mut done = 0u64;
            while done < target_steps {
                let chunk = (target_steps - done).min(64);
                self.world.step_n(chunk);
                done += chunk;
                if sim_start.elapsed().as_micros() >= 6_000 {
                    break;
                }
            }
        }

        let scrub = self
            .scrub_index
            .and_then(|idx| {
                self.world
                    .trace()
                    .get(idx)
                    .or_else(|| self.world.trace().back())
            })
            .cloned();
        let settings = self.settings;
        let world = &self.world;
        self.renderer
            .as_mut()
            .map(|r| r.render_frame(world, scrub.as_ref(), settings))
    }

    fn circuit_title(&self) -> String {
        self.custom_circuit_label
            .clone()
            .unwrap_or_else(|| self.preset.title().to_owned())
    }
}

/// Reactive signals and controllers owned by the workbench shell.
#[derive(Clone)]
struct WorkbenchUi {
    hud_tick: Signal<u64>,
    circuit_rev: Signal<u64>,
    playing_sig: Signal<bool>,
    dark_mode: Signal<bool>,
    circuit_select: Signal<Option<usize>>,
    material_select: Signal<Option<usize>>,
    speed_select: Signal<Option<usize>>,
    color_select: Signal<Option<usize>>,
    alu_op_sig: Signal<usize>,
    slice_z: Signal<f32>,
    guide_alpha: Signal<f32>,
    phases_open: Signal<bool>,
    cutaway_open: Signal<bool>,
    left_split: Signal<f32>,
    right_split: Signal<f32>,
    drawer_open: Signal<bool>,
    drawer_tab: Signal<usize>,
    drawer_split: Signal<f32>,
    scrub_frac: Signal<f32>,
    viewport_res: Signal<String>,
    rod_filter: TextFieldState,
    rod_scroll: ScrollController,
    inspector_scroll: ScrollController,
    toolbar_overflow: ToolbarOverflow,
    toasts: ToastHost,
}

impl WorkbenchUi {
    fn new(initial_mat_idx: usize) -> Self {
        Self {
            hud_tick: Signal::new(0_u64),
            circuit_rev: Signal::new(0_u64),
            playing_sig: Signal::new(true),
            dark_mode: Signal::new(true),
            circuit_select: Signal::new(Some(0)),
            material_select: Signal::new(Some(initial_mat_idx)),
            speed_select: Signal::new(Some(1)),
            color_select: Signal::new(Some(0)),
            alu_op_sig: Signal::new(0),
            slice_z: Signal::new(1.0_f32),
            guide_alpha: Signal::new(0.22_f32),
            phases_open: Signal::new(true),
            cutaway_open: Signal::new(false),
            left_split: Signal::new(0.22_f32),
            right_split: Signal::new(0.76_f32),
            drawer_open: Signal::new(false),
            drawer_tab: Signal::new(0_usize),
            drawer_split: Signal::new(0.70_f32),
            scrub_frac: Signal::new(1.0_f32),
            viewport_res: Signal::new("—".to_owned()),
            rod_filter: TextFieldState::new(""),
            rod_scroll: ScrollController::new(0.0, 0.0),
            inspector_scroll: ScrollController::new(0.0, 0.0),
            toolbar_overflow: ToolbarOverflow::new(),
            toasts: ToastHost::new(),
        }
    }

    fn bump_hud(&self) {
        self.hud_tick.update(|t| *t = t.wrapping_add(1));
    }

    fn bump_circuit(&self) {
        self.circuit_rev.update(|r| *r = r.wrapping_add(1));
        self.bump_hud();
    }
}

fn open_circuit_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Open steric Circuit JSON")
        .add_filter("steric Circuit JSON", &["json"])
        .pick_file()
    {
        match fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|raw| CircuitSpec::from_json(&raw).map_err(|e| e.to_string()))
        {
            Ok(spec) => {
                let title = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map_or_else(|| spec.name.clone(), |f| format!("{} ({f})", spec.name));
                let mat_i = usize::from(spec.scale.length_m >= 1.0e-6);
                state.borrow_mut().load_custom_spec(spec, title.clone());
                ui.material_select.set(Some(mat_i));
                ui.scrub_frac.set(1.0);
                ui.rod_filter.set("");
                ui.toasts.success(format!("Loaded {title}"));
                ui.bump_circuit();
            }
            Err(err) => {
                ui.toasts.error(format!("Could not open circuit: {err}"));
            }
        }
    }
}

fn export_stl_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, split_plates: bool) {
    let (spec, mm_per_stroke, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let mm = match st.material {
            MaterialPreset::PolymerMm => (s.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm => 4.0,
        };
        let fname = format!("{}.stl", s.name.replace(' ', "_"));
        (s, mm, fname)
    };
    let opts = StlExportOptions {
        mm_per_stroke,
        ..StlExportOptions::default()
    };
    if split_plates {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Choose Folder for Flat-Bed Split-Plate STLs")
            .pick_folder()
        {
            let plates = export_split_plates_stl(&spec, opts);
            let mut written = 0usize;
            for (fname, content) in plates {
                let path = dir.join(&fname);
                if let Err(err) = fs::write(&path, content) {
                    ui.toasts.error(format!("Failed writing {fname}: {err}"));
                    return;
                }
                written += 1;
            }
            ui.toasts
                .success(format!("Exported {written} flat-bed STL plates"));
        }
    } else if let Some(path) = rfd::FileDialog::new()
        .set_title("Export Printable Assembly STL")
        .set_file_name(&default_name)
        .add_filter("STL Mesh", &["stl"])
        .save_file()
    {
        let stl = export_printable_assembly_stl(&spec, None, opts);
        match fs::write(&path, stl) {
            Ok(()) => {
                let name = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("assembly.stl");
                ui.toasts.success(format!("Exported {name}"));
            }
            Err(err) => {
                ui.toasts.error(format!("STL export failed: {err}"));
            }
        }
    }
}

fn toggle_play_pause(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let next_playing = {
        let mut st = state.borrow_mut();
        if st.scrub_index.is_some() {
            st.scrub_index = None;
            st.last_slider_frac = 1.0;
            st.playing = true;
            true
        } else {
            st.playing = !st.playing;
            st.playing
        }
    };
    ui.playing_sig.set(next_playing);
    if next_playing {
        ui.scrub_frac.set(1.0);
    }
    ui.bump_hud();
}

fn step_simulation_5deg(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    {
        let mut st = state.borrow_mut();
        st.playing = false;
        st.step_phase_degrees(5.0);
        st.last_slider_frac = 1.0;
    }
    ui.playing_sig.set(false);
    ui.scrub_frac.set(1.0);
    ui.bump_hud();
}

fn reset_simulation(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    state.borrow_mut().reload_circuit(false);
    ui.scrub_frac.set(1.0);
    ui.toasts.info("Simulation reset");
    ui.bump_hud();
}

fn reset_camera_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    state.borrow_mut().reset_camera();
    ui.toasts.info("Camera reset to circuit bounds");
}

fn main() {
    let cli_args: Vec<String> = env::args().skip(1).collect();
    let mut load_json_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "--load" => {
                i += 1;
                if let Some(p) = cli_args.get(i) {
                    load_json_path = Some(PathBuf::from(p));
                }
            }
            arg if !arg.starts_with('-') && load_json_path.is_none() => {
                load_json_path = Some(PathBuf::from(arg));
            }
            _ => {}
        }
        i += 1;
    }

    let initial = match WorkbenchState::new(load_json_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to initialize steric simulation: {err}");
            return;
        }
    };
    let initial_mat_idx = usize::from(initial.material == MaterialPreset::PolymerMm);
    let state = Rc::new(RefCell::new(initial));
    let ui = WorkbenchUi::new(initial_mat_idx);
    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);

    ThemeContext::set_current(ThemeContext::new(FrostedTheme::new(), ObsidianTheme::new()));
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(ColorScheme::Dark),
        ..Default::default()
    });

    let app_result = lumina_ui::app("steric — Nanomechanical Rod-Logic Workbench")
        .size(1360, 840)
        .min_size(960, 600)
        .continuous_redraw()
        // App-level shortcuts (suppressed automatically when a text field has focus).
        .shortcut(
            Shortcut::key_only(Key::Space),
            "Play / Pause",
            clone!([state, ui], move || toggle_play_pause(&state, &ui)),
        )
        .shortcut(
            Shortcut::key_only(Key::R),
            "Reset Camera",
            clone!([state, ui], move || reset_camera_action(&state, &ui)),
        )
        .shortcut(
            Shortcut::key_only(Key::S),
            "Step +5°",
            clone!([state, ui], move || step_simulation_5deg(&state, &ui)),
        )
        .shortcut(
            Shortcut::key_only(Key::D),
            "Toggle Analysis Drawer",
            clone!([ui], move || {
                ui.drawer_open.set(!ui.drawer_open.get_untracked());
            }),
        )
        // Escape steps back cleanly (never kills the app!).
        .global_shortcut(
            Shortcut::key_only(Key::Escape),
            "Exit Scrub / Clear Selection",
            clone!([state, ui], move || {
                if !ui.rod_filter.get_untracked().is_empty() {
                    ui.rod_filter.set("");
                    ui.bump_hud();
                    return;
                }
                let was_scrubbing = {
                    let mut st = state.borrow_mut();
                    if st.scrub_index.is_some() {
                        st.scrub_index = None;
                        st.last_slider_frac = 1.0;
                        st.playing = true;
                        true
                    } else {
                        false
                    }
                };
                if was_scrubbing {
                    ui.playing_sig.set(true);
                    ui.scrub_frac.set(1.0);
                    ui.bump_hud();
                    return;
                }
                let cleared_sel = {
                    let mut st = state.borrow_mut();
                    st.settings.selected_rod.take().is_some()
                };
                if cleared_sel {
                    ui.bump_hud();
                    return;
                }
                if ui.drawer_open.get_untracked() {
                    ui.drawer_open.set(false);
                }
            }),
        )
        .on_setup({
            let st_slot = Rc::clone(&state);
            let id_sig = foreign_id.clone();
            let hud_sig = ui.hud_tick.clone();
            move |ctx| {
                let device = ctx.device_arc();
                let queue = ctx.queue_arc();
                let view = {
                    let mut st = st_slot.borrow_mut();
                    let renderer = StericRenderer::new(device, queue, 720, 620, st.world.spec());
                    let view = renderer.color_view();
                    st.renderer = Some(renderer);
                    view
                };
                if let Ok(id) = ctx.register_foreign_texture(view) {
                    id_sig.set(Some(id));
                    let st_render = Rc::clone(&st_slot);
                    ctx.on_pre_render(move |_device, _queue| {
                        let (cmd, should_sync_hud) = {
                            let mut st = st_render.borrow_mut();
                            let cmd = st.tick_and_render();
                            let now = Instant::now();
                            let sync = if (now - st.last_hud_sync).as_millis() >= 100 {
                                st.last_hud_sync = now;
                                true
                            } else {
                                false
                            };
                            (cmd, sync)
                        };
                        if should_sync_hud {
                            hud_sig.update(|t| *t = t.wrapping_add(1));
                        }
                        cmd
                    });
                }
            }
        })
        .build(move |cx| {
            let foreign_updater = cx.foreign_textures();
            let vp_id = foreign_id.get();
            let viewport_view = build_3d_viewport(vp_id, &state, &ui, foreign_updater);
            build_workbench_shell(&state, &ui, viewport_view)
        })
        .run();

    if let Err(err) = app_result {
        eprintln!("steric-app failed: {err}");
    }
}

/// Builds the full workbench shell. Extracted as a pure builder so headless layout tests exercise
/// the exact production hierarchy at `960×600` and `1360×840` across Light and Dark themes.
fn build_workbench_shell(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    viewport_view: View,
) -> View {
    // Structural signals only — `hud_tick` is scoped inside `component(...)` subtrees below.
    let is_dark = ui.dark_mode.get();
    let is_drawer_open = ui.drawer_open.get();
    let _circuit_rev = ui.circuit_rev.get();
    state.borrow_mut().settings.is_dark = is_dark;

    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let top_bar = build_top_toolbar(state, ui, is_dark, is_drawer_open);
    let left_pane = build_left_sidebar(state, ui);
    let center_pane = build_center_pane(state, ui, viewport_view);
    let right_pane = build_right_inspector_pane(state, ui);

    let center_and_right = split_view(center_pane, right_pane)
        .key("steric-right-split")
        .ratio(&ui.right_split)
        .min_size(220.0)
        .divider_width(1.0)
        .build();

    let main_area = split_view(left_pane, center_and_right)
        .key("steric-left-split")
        .ratio(&ui.left_split)
        .min_size(210.0)
        .divider_width(1.0)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_height(0.0))
        .fill_width();

    let workspace_body = if is_drawer_open {
        let drawer_comp = component(
            "steric-drawer",
            clone!([state, ui], move || build_drawer_component(&state, &ui)),
        );
        split_view(main_area, drawer_comp)
            .key("steric-drawer-split")
            .vertical()
            .ratio(&ui.drawer_split)
            .min_size(150.0)
            .divider_width(1.0)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0))
            .fill_width()
    } else {
        main_area
    };

    let footer = build_status_footer(state, ui);

    vstack([top_bar, workspace_body, footer])
        .gap(Space::None)
        .build()
        .with_style(|s| s.background(tc.background))
        .fill_width()
        .fill_height()
        .toasts(&ui.toasts)
}

fn build_top_toolbar(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    is_dark: bool,
    is_drawer_open: bool,
) -> View {
    let circuit_names: Vec<&str> = WorkbenchCircuit::ALL
        .iter()
        .map(|c| c.menu_label())
        .collect();

    let file_entries = vec![
        menu_item("Open Circuit JSON…")
            .action(clone!([state, ui], move || open_circuit_dialog(
                &state, &ui
            )))
            .into(),
        menu_item("Export Printable STL…")
            .action(clone!([state, ui], move || export_stl_dialog(
                &state, &ui, false
            )))
            .into(),
        menu_item("Export Flat-Bed Split-Plate STL…")
            .action(clone!([state, ui], move || export_stl_dialog(
                &state, &ui, true
            )))
            .into(),
        menu_separator(),
        menu_item("Reset Camera")
            .shortcut(Shortcut::key_only(Key::R))
            .action(clone!([state, ui], move || reset_camera_action(
                &state, &ui
            )))
            .into(),
        menu_item("Reset Simulation")
            .action(clone!([state, ui], move || reset_simulation(&state, &ui)))
            .into(),
    ];

    // Single primary CTA in the toolbar, isolated in its own reactive component so Space/click
    // swaps Play <-> Pause without rebuilding sibling dropdown menus.
    let play_btn_comp = component(
        "toolbar-play-btn",
        clone!([state, ui], move || {
            let playing = ui.playing_sig.get();
            let icon_src = if playing { icons::PAUSE } else { icons::PLAY };
            let text_lbl = if playing { "Pause" } else { "Play" };
            let tip_text = if playing {
                "Pause physics simulation"
            } else {
                "Play physics simulation"
            };
            with_control_size(ControlSize::Small, || {
                Tooltip::new(tip_text)
                    .shortcut(Shortcut::key_only(Key::Space).display())
                    .trigger(
                        button(text_lbl)
                            .variant(ButtonVariant::Primary)
                            .icon(icon_src)
                            .build()
                            .on_click(clone!([state, ui], move || {
                                toggle_play_pause(&state, &ui);
                            })),
                    )
                    .build()
            })
        }),
    );

    let step_tip = format!(
        "Step clock forward 5° ({})",
        Shortcut::key_only(Key::S).display()
    );
    let drawer_tip = format!(
        "Toggle analysis drawer ({})",
        Shortcut::key_only(Key::D).display()
    );
    let theme_tip = if is_dark {
        "Switch to Light mode"
    } else {
        "Switch to Dark mode"
    };

    let items = vec![
        ToolbarItem::menu(icons::FOLDER, "File", file_entries)
            .with_tooltip("Open circuit, export STL, or reset view")
            .priority(ToolbarPriority::High),
        ToolbarItem::select("Circuit", circuit_names, &ui.circuit_select)
            .on_change(clone!([state, ui], move |idx| {
                let target = WorkbenchCircuit::ALL
                    .get(idx)
                    .copied()
                    .unwrap_or(WorkbenchCircuit::ShiftRegister4Bit);
                {
                    let mut st = state.borrow_mut();
                    let reset_cam = st.preset != target || st.custom_circuit_spec.is_some();
                    st.custom_circuit_label = None;
                    st.custom_circuit_spec = None;
                    st.preset = target;
                    st.reload_circuit(reset_cam);
                }
                ui.scrub_frac.set(1.0);
                ui.rod_filter.set("");
                ui.bump_circuit();
            }))
            .priority(ToolbarPriority::High),
        ToolbarItem::Separator,
        ToolbarItem::custom(play_btn_comp),
        ToolbarItem::icon(
            icons::STEP_FORWARD,
            "Step +5°",
            clone!([state, ui], move || step_simulation_5deg(&state, &ui)),
        )
        .with_tooltip(step_tip)
        .priority(ToolbarPriority::High),
        ToolbarItem::icon(
            icons::RESET,
            "Reset Simulation",
            clone!([state, ui], move || reset_simulation(&state, &ui)),
        )
        .with_tooltip("Reset simulation state")
        .priority(ToolbarPriority::Normal),
        ToolbarItem::Separator,
        ToolbarItem::select(
            "Scale",
            ["Diamond (nm)", "Polymer (mm)"],
            &ui.material_select,
        )
        .on_change(clone!([state, ui], move |idx| {
            let target_mat = if idx == 1 {
                MaterialPreset::PolymerMm
            } else {
                MaterialPreset::DiamondNm
            };
            {
                let mut st = state.borrow_mut();
                if st.material != target_mat {
                    st.material = target_mat;
                    st.custom_circuit_label = None;
                    st.custom_circuit_spec = None;
                    st.reload_circuit(false);
                }
            }
            ui.scrub_frac.set(1.0);
            ui.bump_circuit();
        }))
        .priority(ToolbarPriority::Normal),
        ToolbarItem::select(
            "View",
            ["Logic", "Phase", "Stress", "Heat"],
            &ui.color_select,
        )
        .on_change(clone!([state, ui], move |idx| {
            state.borrow_mut().settings.color_mode = ColorMode::from_index(idx);
            ui.bump_hud();
        }))
        .priority(ToolbarPriority::Normal),
        ToolbarItem::select("Speed", ["Slow", "1×", "Fast"], &ui.speed_select)
            .on_change(clone!([state], move |idx| {
                state.borrow_mut().cycles_per_sec = match idx {
                    0 => 0.15,
                    2 => 1.50,
                    _ => 0.45,
                };
            }))
            .priority(ToolbarPriority::Low),
        ToolbarItem::Spacer,
        ToolbarItem::icon(
            icons::DRAWER,
            "Analysis Drawer",
            clone!([ui], move || {
                ui.drawer_open.set(!ui.drawer_open.get_untracked());
            }),
        )
        .toggled(is_drawer_open)
        .with_tooltip(drawer_tip)
        .priority(ToolbarPriority::High),
        ToolbarItem::icon(
            if is_dark { icons::SUN } else { icons::MOON },
            theme_tip,
            clone!([ui], move || {
                let next = !ui.dark_mode.get_untracked();
                ui.dark_mode.set(next);
                lumina_ui::set_preference_overrides(PreferenceOverrides {
                    color_scheme: Some(if next {
                        ColorScheme::Dark
                    } else {
                        ColorScheme::Light
                    }),
                    ..Default::default()
                });
            }),
        )
        .with_tooltip(theme_tip)
        .priority(ToolbarPriority::High),
    ];

    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    with_control_size(ControlSize::Small, || {
        toolbar(items)
            .overflow(&ui.toolbar_overflow)
            .build()
            .with_style(|s| {
                s.padding_inline(Space::Sm)
                    .background(tc.surface)
                    .border_bottom(1.0, tc.border)
                    .flex_shrink(0.0)
            })
            .fill_width()
    })
}

fn build_left_sidebar(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let (circuit_title, material_sub) = {
        let st = state.borrow();
        let sub = match st.material {
            MaterialPreset::DiamondNm => "Diamondoid nanoscale · 300 K",
            MaterialPreset::PolymerMm => "3D-printed PLA · macro scale",
        };
        (st.circuit_title(), sub.to_owned())
    };

    let header = vstack([
        Tooltip::new(&circuit_title)
            .trigger(label(&circuit_title).subheading().truncate().build())
            .build(),
        label(material_sub).caption().secondary().build(),
    ])
    .gap(Space::Xs)
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let circuit_controls = View::new()
        .with_style(|s| s.flex_shrink(0.0).min_width(0.0).overflow(Overflow::Hidden))
        .fill_width()
        .child(component(
            "left-circuit-controls",
            clone!([state, ui], move || build_circuit_controls(&state, &ui)),
        ));

    let phase_section = disclosure_group(
        "Clock Phases",
        &ui.phases_open,
        clone!([state, ui], move || {
            component(
                "left-phase-meters",
                clone!([state, ui], move || build_phase_meters(&state, &ui)),
            )
        }),
    )
    .key("disc-clock-phases")
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let cutaway_section = disclosure_group(
        "3D Cutaway & Guides",
        &ui.cutaway_open,
        clone!([state, ui], move || {
            component(
                "left-cutaway-sliders",
                clone!([state, ui], move || {
                    let cur_z = ui.slice_z.get();
                    let cur_g = ui.guide_alpha.get();
                    {
                        let mut st = state.borrow_mut();
                        st.settings.slice_z = cur_z;
                        st.settings.guide_alpha = cur_g;
                    }
                    vstack([
                        hstack([
                            Tooltip::new(
                                "Clip upper Z layers of the 3D assembly to inspect interior rods",
                            )
                            .trigger(label("Z Slice").caption().build())
                            .build(),
                            spacer().into(),
                            label(format!("{:.0}%", cur_z * 100.0))
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .secondary()
                                .build(),
                        ])
                        .align(AlignItems::Center)
                        .build(),
                        slider(&ui.slice_z)
                            .key("slice-z-slider")
                            .range(0.15, 1.0)
                            .build()
                            .with_style(|s| s.min_height(20.0)),
                        hstack([
                            Tooltip::new(
                                "Adjust translucency of stationary guide rails and housing frames",
                            )
                            .trigger(label("Guide X-Ray").caption().build())
                            .build(),
                            spacer().into(),
                            label(format!("{:.0}%", cur_g * 100.0))
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .secondary()
                                .build(),
                        ])
                        .align(AlignItems::Center)
                        .build(),
                        slider(&ui.guide_alpha)
                            .key("guide-alpha-slider")
                            .range(0.0, 0.65)
                            .build()
                            .with_style(|s| s.min_height(20.0)),
                    ])
                    .gap(Space::Xs)
                    .build()
                }),
            )
        }),
    )
    .key("disc-cutaway")
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let filter_box = with_control_size(ControlSize::Small, || {
        text_input(&ui.rod_filter)
            .key("rod-filter-input")
            .placeholder("Filter rods by name or role…")
            .build()
            .with_style(|s| s.flex_shrink(0.0))
            .fill_width()
    });

    let rod_list_comp = View::new()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_height(120.0)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
        .child(component(
            "left-rod-list",
            clone!([state, ui], move || build_rod_list(&state, &ui)),
        ));

    vstack([
        header,
        circuit_controls,
        divider().build(),
        phase_section,
        cutaway_section,
        divider().build(),
        filter_box,
        rod_list_comp,
    ])
    .gap(Space::Sm)
    .padding(Space::Md)
    .build()
    .with_style(|s| s.background(tc.surface).overflow(Overflow::Hidden))
    .fill_width()
    .fill_height()
}

fn build_circuit_controls(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let cur_alu_op = ui.alu_op_sig.get();

    // Sync ALU opcode segmented control if changed.
    {
        let mut st = state.borrow_mut();
        if st.preset == WorkbenchCircuit::AluCpu4Bit
            && st.custom_circuit_spec.is_none()
            && usize::from(st.alu_op) != cur_alu_op
        {
            st.alu_op = cur_alu_op as u8;
            st.set_dual_rail_input_live("op0", (cur_alu_op & 1) != 0);
            st.set_dual_rail_input_live("op1", (cur_alu_op & 2) != 0);
        }
    }

    let (is_custom, preset, input_a, input_b, input_cin, alu_imm, counter_state, alu_state) = {
        let st = state.borrow();
        let decode_dual_rail = |base: &str| -> Option<bool> {
            let p_name = format!("{base}_p");
            let n_name = format!("{base}_n");
            let p_idx = st.world.spec().rods.iter().position(|r| r.name == p_name)?;
            let n_idx = st.world.spec().rods.iter().position(|r| r.name == n_name)?;
            let qp = st.snap_for_rod(p_idx)?.q;
            let qn = st.snap_for_rod(n_idx)?.q;
            if qp > 0.6 && qn < 0.4 {
                Some(true)
            } else if qp < 0.4 && qn > 0.6 {
                Some(false)
            } else {
                None
            }
        };

        let counter_state = if st.custom_circuit_spec.is_none()
            && matches!(
                st.preset,
                WorkbenchCircuit::Counter2Bit | WorkbenchCircuit::RotaryCounter2Bit
            ) {
            match (decode_dual_rail("q1"), decode_dual_rail("q0")) {
                (Some(b1), Some(b0)) => {
                    let val = (usize::from(b1) << 1) | usize::from(b0);
                    (
                        format!("Counter Q = {val} ({}{})", usize::from(b1), usize::from(b0)),
                        AlertVariant::Success,
                    )
                }
                _ => (
                    "Counter shifting (between clock phases)".to_owned(),
                    AlertVariant::Warning,
                ),
            }
        } else {
            (String::new(), AlertVariant::Info)
        };

        let alu_state =
            if st.custom_circuit_spec.is_none() && st.preset == WorkbenchCircuit::AluCpu4Bit {
                let bits = [
                    decode_dual_rail("q0"),
                    decode_dual_rail("q1"),
                    decode_dual_rail("q2"),
                    decode_dual_rail("q3"),
                ];
                if bits.iter().all(Option::is_some) {
                    let mut val = 0u8;
                    for (i, b) in bits.iter().enumerate() {
                        if b.unwrap_or(false) {
                            val |= 1 << i;
                        }
                    }
                    (
                        format!("Accumulator = {val} (0b{val:04b})"),
                        AlertVariant::Success,
                    )
                } else {
                    (
                        "Accumulator resetting (phase φ0)".to_owned(),
                        AlertVariant::Warning,
                    )
                }
            } else {
                (String::new(), AlertVariant::Info)
            };

        (
            st.custom_circuit_spec.is_some(),
            st.preset,
            st.input_a,
            st.input_b,
            st.input_cin,
            st.alu_imm,
            counter_state,
            alu_state,
        )
    };

    if is_custom {
        return View::new();
    }

    match preset {
        WorkbenchCircuit::AdiabaticInverter
        | WorkbenchCircuit::NorGate
        | WorkbenchCircuit::SynthesizedFullAdder
        | WorkbenchCircuit::ReversibleFredkin => {
            let is_fredkin = preset == WorkbenchCircuit::ReversibleFredkin;
            let (l0, l1, l2) = if is_fredkin {
                ("C", "A", "B")
            } else {
                ("A", "B", "Cin")
            };
            let mut chips = vec![
                Tooltip::new(format!("Toggle input {l0}"))
                    .trigger(
                        chip(format!("{l0} = {}", usize::from(input_a)))
                            .size(ControlSize::Small)
                            .selected(input_a)
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                st.input_a = !st.input_a;
                                let v = if st.input_a { 1.0 } else { 0.0 };
                                st.world.set_constant_input(0, v);
                                drop(st);
                                ui.bump_hud();
                            }))
                            .build(),
                    )
                    .build(),
            ];
            if matches!(
                preset,
                WorkbenchCircuit::NorGate
                    | WorkbenchCircuit::SynthesizedFullAdder
                    | WorkbenchCircuit::ReversibleFredkin
            ) {
                chips.push(
                    Tooltip::new(format!("Toggle input {l1}"))
                        .trigger(
                            chip(format!("{l1} = {}", usize::from(input_b)))
                                .size(ControlSize::Small)
                                .selected(input_b)
                                .on_click(clone!([state, ui], move || {
                                    let mut st = state.borrow_mut();
                                    st.input_b = !st.input_b;
                                    let v = if st.input_b { 1.0 } else { 0.0 };
                                    st.world.set_constant_input(1, v);
                                    drop(st);
                                    ui.bump_hud();
                                }))
                                .build(),
                        )
                        .build(),
                );
            }
            if matches!(
                preset,
                WorkbenchCircuit::SynthesizedFullAdder | WorkbenchCircuit::ReversibleFredkin
            ) {
                chips.push(
                    Tooltip::new(format!("Toggle input {l2}"))
                        .trigger(
                            chip(format!("{l2} = {}", usize::from(input_cin)))
                                .size(ControlSize::Small)
                                .selected(input_cin)
                                .on_click(clone!([state, ui], move || {
                                    let mut st = state.borrow_mut();
                                    st.input_cin = !st.input_cin;
                                    let v = if st.input_cin { 1.0 } else { 0.0 };
                                    st.world.set_constant_input(2, v);
                                    drop(st);
                                    ui.bump_hud();
                                }))
                                .build(),
                        )
                        .build(),
                );
            }

            let mut items = vec![
                label("Inputs").caption().secondary().build(),
                hstack(chips).gap(Space::Xs).build(),
            ];
            if is_fredkin {
                let (msg, variant) = if input_a {
                    ("Swap active (C = 1): P ↔ Q", BadgeVariant::Success)
                } else {
                    ("Pass-through (C = 0): P = A, Q = B", BadgeVariant::Default)
                };
                items.push(badge(msg).variant(variant).build());
            }
            vstack(items).gap(Space::Xs).build()
        }
        WorkbenchCircuit::Counter2Bit | WorkbenchCircuit::RotaryCounter2Bit => {
            alert(counter_state.0)
                .variant(counter_state.1)
                .compact()
                .build()
        }
        WorkbenchCircuit::AluCpu4Bit => {
            let mut imm_chips = Vec::with_capacity(4);
            for bit in (0..4u8).rev() {
                let on = ((alu_imm >> bit) & 1) != 0;
                let weight = 1u8 << bit;
                imm_chips.push(
                    Tooltip::new(format!("Toggle immediate bit {bit} (value +{weight})"))
                        .trigger(
                            chip(format!("{weight}"))
                                .size(ControlSize::Small)
                                .selected(on)
                                .on_click(clone!([state, ui], move || {
                                    let mut st = state.borrow_mut();
                                    st.alu_imm ^= 1 << bit;
                                    let is_on = ((st.alu_imm >> bit) & 1) != 0;
                                    let name = format!("imm{bit}");
                                    st.set_dual_rail_input_live(&name, is_on);
                                    drop(st);
                                    ui.bump_hud();
                                }))
                                .build(),
                        )
                        .build(),
                );
            }

            with_control_size(ControlSize::Small, || {
                vstack([
                    alert(alu_state.0).variant(alu_state.1).compact().build(),
                    segmented_control(&["ADD", "SUB", "NOR", "XOR"], &ui.alu_op_sig)
                        .size(ControlSize::Small)
                        .build(),
                    hstack([
                        label("Immediate")
                            .caption()
                            .secondary()
                            .build()
                            .with_style(|s| s.flex_shrink(0.0)),
                        spacer().into(),
                        label(format!("{alu_imm} (0b{alu_imm:04b})"))
                            .caption()
                            .monospace()
                            .tabular_nums()
                            .secondary()
                            .build(),
                    ])
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                    hstack(imm_chips)
                        .align(AlignItems::Center)
                        .gap(Space::Xs)
                        .build(),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width()
            })
        }
        WorkbenchCircuit::ShiftRegister4Bit | WorkbenchCircuit::RotaryShiftRegisterPdk1 => {
            View::new()
        }
    }
}

fn build_phase_meters(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (phase_deg, bars) = {
        let st = state.borrow();
        let clk = st.world.clock();
        let t_now = st
            .current_scrub_frame()
            .map_or_else(|| st.world.time_reduced(), |tf| tf.time_reduced);
        let mut out = Vec::with_capacity(clk.num_phases());
        for p in 0..clk.num_phases() {
            out.push((p, clk.value(p, ClockChannel::Main, t_now) as f32));
        }
        (clk.phase_degrees(t_now), out)
    };

    let mut rows = Vec::with_capacity(bars.len() + 1);
    rows.push(
        hstack([
            label("Cycle Angle").caption().secondary().build(),
            spacer().into(),
            label(format!("{phase_deg:5.1}°"))
                .caption()
                .monospace()
                .tabular_nums()
                .build(),
        ])
        .align(AlignItems::Center)
        .build(),
    );

    for (p, val) in bars {
        let fill_col = match p % 4 {
            0 => tc.primary,
            1 => tc.warning,
            2 => tc.success,
            _ => tc.error,
        };
        let pct = (val.clamp(0.0, 1.0) * 100.0).max(2.0);
        let track = View::new()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(40.0)
                    .height(6.0)
                    .background(tc.border.with_alpha(0.5))
                    .corner_radius(Radius::Full)
                    .overflow(Overflow::Hidden)
            })
            .child(View::new().with_style(|s| {
                s.width_percent(pct)
                    .height(6.0)
                    .background(fill_col)
                    .corner_radius(Radius::Full)
            }));

        rows.push(
            hstack([
                label(format!("φ{p}"))
                    .caption()
                    .monospace()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(20.0).flex_shrink(0.0)),
                track,
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build(),
        );
    }

    vstack(rows).gap(Space::Xs).build()
}

fn build_rod_list(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let filter_raw = ui.rod_filter.get();
    let filter_q = filter_raw.trim().to_ascii_lowercase();
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    const ROD_PAGE_SIZE: usize = 28;

    let (total_rod_count, matching_count, selected_rod, show_all, page, page_count, rows) = {
        let mut st = state.borrow_mut();
        let total = st.world.spec().rods.len();
        let sel = st.settings.selected_rod;

        let mut matching: Vec<usize> = if !filter_q.is_empty() {
            st.world
                .spec()
                .rods
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.name.to_ascii_lowercase().contains(&filter_q)
                        || format_rod_role(r.role)
                            .to_ascii_lowercase()
                            .contains(&filter_q)
                })
                .map(|(i, _)| i)
                .collect()
        } else if total > 48 && !st.rod_list_show_all {
            let mut key_indices: Vec<usize> = st
                .world
                .spec()
                .rods
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    matches!(r.role, RodRole::Input | RodRole::Output)
                        || r.name.starts_with("q0_")
                        || r.name.starts_with("q1_")
                        || r.name.starts_with("q2_")
                        || r.name.starts_with("q3_")
                        || r.name.starts_with("op")
                        || r.name.starts_with("imm")
                })
                .map(|(i, _)| i)
                .take(ROD_PAGE_SIZE)
                .collect();
            if let Some(s) = sel
                && s < total
                && !key_indices.contains(&s)
            {
                key_indices.insert(0, s);
            }
            key_indices
        } else {
            (0..total).collect()
        };

        let matching_count = matching.len();
        let page_count = matching_count.div_ceil(ROD_PAGE_SIZE).max(1);
        let page = st.rod_list_page.min(page_count - 1);
        st.rod_list_page = page;

        let start = page * ROD_PAGE_SIZE;
        let end = (start + ROD_PAGE_SIZE).min(matching_count);
        let page_indices: Vec<usize> = if start < end {
            matching.drain(start..end).collect()
        } else {
            Vec::new()
        };
        st.visible_rod_indices = page_indices.clone();

        let mut out = Vec::with_capacity(page_indices.len());
        for idx in page_indices {
            if let Some(r) = st.world.spec().rods.get(idx)
                && let Some(snap) = st.snap_for_rod(idx)
            {
                out.push((idx, r.name.clone(), r.role, r.phase, snap));
            }
        }
        (
            total,
            matching_count,
            sel,
            st.rod_list_show_all,
            page,
            page_count,
            out,
        )
    };

    let header_title = if !filter_q.is_empty() {
        format!("Matches ({matching_count} of {total_rod_count})")
    } else if total_rod_count > 48 && !show_all {
        format!("Key I/O Rods ({total_rod_count} total)")
    } else {
        format!("Rods ({total_rod_count})")
    };

    let mut hdr_items: Vec<View> = vec![
        label(header_title).caption().secondary().build(),
        spacer().into(),
    ];

    if filter_q.is_empty() && total_rod_count > 48 {
        hdr_items.push(
            Tooltip::new(if show_all {
                "Show only key input, output, and register rods"
            } else {
                "Browse all rods in the circuit"
            })
            .trigger(
                button(if show_all { "Key I/O" } else { "All" })
                    .variant(ButtonVariant::Ghost)
                    .build()
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        st.rod_list_show_all = !st.rod_list_show_all;
                        st.rod_list_page = 0;
                        drop(st);
                        ui.bump_hud();
                    })),
            )
            .build(),
        );
    }

    if page_count > 1 {
        hdr_items.push(
            icon_button(icons::CHEVRON_LEFT, "Previous rod page")
                .control_size(ControlSize::Small)
                .tooltip("Previous page")
                .disabled(page == 0)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.rod_list_page = st.rod_list_page.saturating_sub(1);
                    drop(st);
                    ui.bump_hud();
                }))
                .build(),
        );
        hdr_items.push(
            label(format!("{}/{page_count}", page + 1))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
        );
        hdr_items.push(
            icon_button(icons::CHEVRON_RIGHT, "Next rod page")
                .control_size(ControlSize::Small)
                .tooltip("Next page")
                .disabled(page + 1 >= page_count)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    if st.rod_list_page + 1 < page_count {
                        st.rod_list_page += 1;
                    }
                    drop(st);
                    ui.bump_hud();
                }))
                .build(),
        );
    }

    let hdr = with_control_size(ControlSize::Small, || {
        hstack(hdr_items)
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .with_style(|s| s.flex_shrink(0.0))
    });

    let high_tint = tinted_surface(tc.success, tc.surface, 0.16, 0.36);
    let mid_tint = tinted_surface(tc.warning, tc.surface, 0.18, 0.38);

    let list_body = if rows.is_empty() {
        vstack([label("No rods match this filter.")
            .caption()
            .secondary()
            .build()])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .padding(Space::Md)
        .build()
    } else {
        let mut rod_views = Vec::with_capacity(rows.len());
        for (idx, name, role, phase, snap) in rows {
            let is_sel = selected_rod == Some(idx);
            let (bit_label, bit_ink, bit_bg, bit_border) = match snap.logic_level {
                Some(true) => ("1", high_tint.ink, high_tint.background, high_tint.border),
                Some(false) => ("0", tc.text_secondary, tc.background, tc.border),
                None => ("X", mid_tint.ink, mid_tint.background, mid_tint.border),
            };
            let role_tag = match role {
                RodRole::Input => "IN".to_owned(),
                RodRole::Output => "OUT".to_owned(),
                RodRole::ClockBar => "CLK".to_owned(),
                RodRole::Logic => format!("φ{phase}"),
            };
            let a11y_label = format!(
                "Rod {name}, {}, logic {bit_label}, stroke {:.2}",
                format_rod_role(role),
                snap.q
            );

            let bit_pill = hstack([label(bit_label)
                .caption()
                .monospace()
                .color(bit_ink)
                .build()])
            .align(AlignItems::Center)
            .justify(JustifyContent::Center)
            .build()
            .with_style(|s| {
                s.min_width(20.0)
                    .padding_inline(Space::Xs)
                    .padding_block(Space::None)
                    .background(bit_bg)
                    .border(1.0, bit_border)
                    .corner_radius(Radius::Sm)
                    .flex_shrink(0.0)
            });

            let row_content = hstack([
                label(&name)
                    .caption()
                    .monospace()
                    .truncate()
                    .build()
                    .with_style(|s| s.min_width(0.0)),
                label(role_tag)
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                spacer().into(),
                label(format!("{:.2}", snap.q))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                bit_pill,
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build()
            .fill_width();

            let row = interactive_surface(row_content)
                .key(format!("rod-row-{idx}"))
                .role(Role::ListItem)
                .label(a11y_label)
                .selected(is_sel)
                .padding_vh(Space::Xs, Space::Sm)
                .corner_radius(Radius::Sm)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().settings.selected_rod = Some(idx);
                    ui.bump_hud();
                }))
                .build()
                .fill_width();

            rod_views.push(row);
        }

        vstack(rod_views).gap(Space::Xs).build().fill_width()
    };

    let scroller = scroll_view(list_body)
        .controller(&ui.rod_scroll)
        .key_prefix("steric-rods")
        .fill()
        .keyboard_scroll(false)
        .build()
        .on_key_down(clone!([state, ui], move |e: &KeyEvent| {
            let Some(key) = e.key() else {
                return EventResult::Propagate;
            };
            let delta: isize = match key {
                Key::Down => 1,
                Key::Up => -1,
                _ => return EventResult::Propagate,
            };
            let changed = {
                let mut st = state.borrow_mut();
                if st.visible_rod_indices.is_empty() {
                    false
                } else {
                    let cur_pos = st
                        .settings
                        .selected_rod
                        .and_then(|sel| st.visible_rod_indices.iter().position(|&r| r == sel));
                    let next_pos = match cur_pos {
                        Some(p) => (p as isize + delta)
                            .clamp(0, (st.visible_rod_indices.len() - 1) as isize)
                            as usize,
                        None => 0,
                    };
                    let next_rod = st.visible_rod_indices[next_pos];
                    st.settings.selected_rod = Some(next_rod);
                    true
                }
            };
            if changed {
                ui.bump_hud();
                EventResult::Consume
            } else {
                EventResult::Propagate
            }
        }));

    vstack([hdr, scroller])
        .gap(Space::Xs)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
        .fill_width()
        .fill_height()
}

fn build_3d_viewport(
    vp_id: Option<ForeignTextureId>,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    foreign_updater: lumina_ui::ForeignTextureUpdater,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    if let Some(id) = vp_id {
        foreign_viewport(id)
            .key("steric-3d-viewport")
            .label("Steric 3D Mechanical Assembly")
            .flex_grow(1.0)
            .min_size(240.0, 240.0)
            .cursor(CursorStyle::Grab)
            .on_input(clone!(
                [state, ui, foreign_updater],
                move |event| match event {
                    ViewportEvent::PointerDown(e) => {
                        let mut st = state.borrow_mut();
                        st.pointer_down = true;
                        st.pan_mode = e.modifiers.shift || (e.buttons_down & 2) != 0;
                        st.press_pos = [e.local_x, e.local_y];
                        st.last_pos = [e.local_x, e.local_y];
                        st.drag_distance = 0.0;
                        EventResult::ConsumeAndCapture
                    }
                    ViewportEvent::PointerMove(e) => {
                        let mut st = state.borrow_mut();
                        if st.pointer_down && e.buttons_down != 0 {
                            let dx = e.local_x - st.last_pos[0];
                            let dy = e.local_y - st.last_pos[1];
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            let pan = st.pan_mode || e.modifiers.shift;
                            if let Some(r) = st.renderer.as_mut() {
                                if pan {
                                    r.camera.pan(dx, dy, e.view_height.max(1.0));
                                } else {
                                    r.camera.orbit(dx, dy);
                                }
                            }
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::PointerUp(e) => {
                        let mut st = state.borrow_mut();
                        let was_click = st.pointer_down && st.drag_distance < 5.0;
                        st.pointer_down = false;
                        if was_click && e.view_width > 0.0 && e.view_height > 0.0 {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            let settings = st.settings;
                            let scrub_clone = st.current_scrub_frame().cloned();
                            let st_ref = &mut *st;
                            let picked = if let Some(r) = st_ref.renderer.as_mut() {
                                r.pick_rod_at_uv(
                                    &st_ref.world,
                                    scrub_clone.as_ref(),
                                    settings,
                                    u,
                                    v,
                                )
                            } else {
                                None
                            };
                            st.settings.selected_rod = picked;
                            drop(st);
                            ui.bump_hud();
                        }
                        EventResult::Release
                    }
                    ViewportEvent::Scroll(e) => {
                        let mut st = state.borrow_mut();
                        let factor = (1.0 - e.scroll_up_amount() * 0.004).clamp(0.7, 1.35);
                        if let Some(r) = st.renderer.as_mut() {
                            r.camera.zoom(factor);
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::Magnify(e) => {
                        let mut st = state.borrow_mut();
                        let factor = (1.0 - e.delta).clamp(0.7, 1.35);
                        if let Some(r) = st.renderer.as_mut() {
                            r.camera.zoom(factor);
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::Resize(r) => {
                        ui.viewport_res.set(format!(
                            "{}×{} px ({:.1}×)",
                            r.physical_width, r.physical_height, r.scale_factor
                        ));
                        if let Some(renderer) = state.borrow_mut().renderer.as_mut() {
                            let new_view = renderer.resize(r.physical_width, r.physical_height);
                            foreign_updater.update(id, new_view);
                        }
                        EventResult::Consume
                    }
                    _ => EventResult::Propagate,
                }
            ))
            .build()
    } else {
        vstack([label("Initializing 3D viewport…").secondary().build()])
            .align(AlignItems::Center)
            .justify(JustifyContent::Center)
            .build()
            .with_style(|s| s.flex_grow(1.0).background(tc.background))
            .fill_width()
            .fill_height()
    }
}

fn build_center_pane(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    viewport_view: View,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    // Static absolute-positioned wrapper so `component(...)` subtree patches never strip
    // `Position::Absolute` and push the HUD into the flex flow beside the 3D viewport.
    let hud_overlay = View::new()
        .with_style(|s| {
            s.position(Position::Absolute)
                .top(12.0)
                .left(12.0)
                .pointer_events_none()
        })
        .child(component(
            "viewport-hud",
            clone!([state, ui], move || build_viewport_hud(&state, &ui)),
        ));

    // Pointer-only reach for camera reset (`UX_PATTERNS.md §11`).
    let reset_cam_btn = icon_button(icons::FIT_VIEW, "Reset camera to circuit bounds")
        .control_size(ControlSize::Small)
        .tooltip(format!(
            "Reset camera to circuit bounds ({})",
            Shortcut::key_only(Key::R).display()
        ))
        .on_click(clone!([state, ui], move || reset_camera_action(
            &state, &ui
        )))
        .build()
        .with_style(|s| {
            s.position(Position::Absolute)
                .top(12.0)
                .right(12.0)
                .background(tc.surface_elevated.with_alpha(0.88))
                .border(1.0, tc.border)
                .corner_radius(Radius::Md)
        });

    View::new()
        .with_style(|s| s.position(Position::Relative))
        .fill_width()
        .fill_height()
        .child(viewport_view)
        .child(hud_overlay)
        .child(reset_cam_btn)
}

fn build_viewport_hud(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (freq_str, temp_str, diss_short, contacts_len, fps_smooth) = {
        let st = state.borrow();
        let scale = st.world.scale();
        let clk = st.world.clock();
        let scrub = st.current_scrub_frame();
        let energy = scrub.map_or_else(|| st.world.energy(), |tf| tf.energy);
        let freq_hz = scale.freq_to_si(1.0 / clk.period_reduced);
        let diss_si = scale.energy_to_si(energy.cumulative_dissipation);
        let diss_kt = scale.energy_in_kt(energy.cumulative_dissipation, 300.0);
        let diss_short = match st.material {
            MaterialPreset::DiamondNm => {
                if diss_kt.abs() >= 10_000.0 {
                    format!("{:.1}k kT", diss_kt * 1.0e-3)
                } else {
                    format!("{diss_kt:.1} kT")
                }
            }
            MaterialPreset::PolymerMm => format_energy_si(diss_si),
        };
        let temp_str = match st.material {
            MaterialPreset::DiamondNm => format!("{:.0} K", st.world.regime().temperature_k()),
            MaterialPreset::PolymerMm => "PLA macro".to_owned(),
        };
        let contacts =
            scrub.map_or_else(|| st.world.active_contacts().len(), |tf| tf.contacts.len());
        (
            format_freq_si(freq_hz),
            temp_str,
            diss_short,
            contacts,
            st.fps_smooth,
        )
    };

    let backing = tc.surface_elevated;
    let contact_ink = if contacts_len > 0 {
        accessible_ink(tc.warning, backing, 4.5)
    } else {
        tc.text_secondary
    };

    hstack([
        label(format!("Clock {freq_str}"))
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
        label(format!("·  {temp_str}"))
            .caption()
            .monospace()
            .secondary()
            .build(),
        label(format!("·  Heat {diss_short}"))
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
        label(format!("·  Contacts {contacts_len}"))
            .caption()
            .monospace()
            .tabular_nums()
            .color(contact_ink)
            .build(),
        label(format!("·  {fps_smooth:.0} fps"))
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build(),
    ])
    .align(AlignItems::Center)
    .gap(Space::Sm)
    .build()
    .with_style(|s| {
        s.padding_inline(Space::Md)
            .padding_block(Space::Xs)
            .background(backing.with_alpha(0.90))
            .border(1.0, tc.border)
            .corner_radius(Radius::Md)
    })
}

fn build_right_inspector_pane(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let content = component(
        "right-inspector-body",
        clone!([state, ui], move || build_right_inspector_content(
            &state, &ui
        )),
    );

    let scroller = scroll_view(content)
        .controller(&ui.inspector_scroll)
        .key_prefix("steric-inspector")
        .fill()
        .build();

    View::new()
        .with_style(|s| s.background(tc.surface).overflow(Overflow::Hidden))
        .fill_width()
        .fill_height()
        .child(scroller)
}

fn build_right_inspector_content(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (
        selected_detail,
        sparkline_samples,
        diss_primary,
        diss_secondary,
        residual_val,
        residual_str,
        footprint_dims,
        footprint_dofs,
        drc_errors,
        drc_warnings,
    ) = {
        let st = state.borrow();
        let scale = st.world.scale();
        let scrub = st.current_scrub_frame();
        let energy = scrub.map_or_else(|| st.world.energy(), |tf| tf.energy);
        let diss_si = scale.energy_to_si(energy.cumulative_dissipation);
        let diss_kt = scale.energy_in_kt(energy.cumulative_dissipation, 300.0);
        let (diss_primary, diss_secondary) = match st.material {
            MaterialPreset::DiamondNm => {
                let kt_str = if diss_kt.abs() >= 10_000.0 {
                    format!("{:.1}k kT", diss_kt * 1.0e-3)
                } else {
                    format!("{diss_kt:.1} kT")
                };
                (kt_str, Some(format_energy_si(diss_si)))
            }
            MaterialPreset::PolymerMm => (format_energy_si(diss_si), None),
        };
        let res_val = energy.first_law_residual();
        let res_str = format!("{res_val:+.2e}");

        let sel_detail = st.settings.selected_rod.and_then(|idx| {
            let r = st.world.spec().rods.get(idx)?;
            let snap = st.snap_for_rod(idx)?;
            let q_si = format_length_si(scale.length_to_si(snap.q));
            let f_si = format_force_si(scale.force_to_si(snap.steric_force));
            let k_si = format_energy_si(scale.energy_to_si(energy.kinetic));
            let u_steric_si = format_energy_si(scale.energy_to_si(energy.u_steric));
            let u_clk_si = format_energy_si(scale.energy_to_si(energy.u_clock));
            let u_det_si = format_energy_si(scale.energy_to_si(energy.u_detent));
            let w_clk_si = format_energy_si(scale.energy_to_si(energy.cumulative_clock_work));
            Some((
                idx,
                r.name.clone(),
                r.role,
                r.axis,
                r.phase,
                r.segments,
                snap,
                q_si,
                f_si,
                k_si,
                u_steric_si,
                u_clk_si,
                u_det_si,
                w_clk_si,
            ))
        });

        let mut spark = Vec::new();
        if let Some(sel_idx) = st.settings.selected_rod {
            let trace = st.world.trace();
            let take_n = 36usize;
            let total = trace.len();
            let step = (total / take_n).max(1);
            for frame in trace.iter().step_by(step).take(take_n) {
                if let Some(&qv) = frame.rod_q.get(sel_idx) {
                    spark.push(qv);
                }
            }
        }

        (
            sel_detail,
            spark,
            diss_primary,
            diss_secondary,
            res_val,
            res_str,
            st.cached_footprint_dims.clone(),
            st.cached_footprint_dofs.clone(),
            st.drc_errors,
            st.drc_warnings,
        )
    };

    let mut items: Vec<View> = vec![label("Inspector").subheading().build()];

    if let Some((
        idx,
        name,
        role,
        axis,
        phase,
        segs,
        snap,
        q_si,
        f_si,
        k_si,
        u_steric_si,
        u_clk_si,
        u_det_si,
        w_clk_si,
    )) = selected_detail
    {
        let seg_noun = if segs == 1 { "segment" } else { "segments" };
        let force_ink = if snap.steric_force > 0.1 {
            accessible_ink(tc.warning, tc.surface, 4.5)
        } else {
            tc.text
        };
        let residual_ink = if residual_val.abs() < 1.0e-2 {
            accessible_ink(tc.success, tc.surface, 4.5)
        } else if residual_val.abs() < 1.0 {
            accessible_ink(tc.warning, tc.surface, 4.5)
        } else {
            accessible_ink(tc.error, tc.surface, 4.5)
        };

        items.push(
            hstack([
                label(format!("#{idx} {name}"))
                    .body()
                    .monospace()
                    .selectable(true)
                    .build(),
                spacer().into(),
                badge(format!("{} · φ{phase}", format_axis(axis)))
                    .variant(BadgeVariant::Default)
                    .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build(),
        );
        items.push(
            label(format!(
                "{} · {segs} axial {seg_noun}",
                format_rod_role(role)
            ))
            .caption()
            .secondary()
            .build(),
        );
        items.push(divider().build());

        items.push(metric_row_with_detail(
            "Stroke",
            &format!("{:.4}", snap.q),
            Some(&q_si),
            tc.text,
        ));
        items.push(
            Tooltip::new("Normalized rod velocity in stroke units per reference period T₀")
                .trigger(metric_row(
                    "Velocity",
                    &format!("{:+.4} stroke/T₀", snap.v),
                    tc.text,
                ))
                .build(),
        );
        items.push(metric_row("Steric force", &f_si, force_ink));
        items.push(metric_row(
            "Axial strain",
            &format!("{:.4} stroke", snap.axial_strain),
            tc.text_secondary,
        ));

        items.push(divider().build());
        items.push(label("Displacement Trace").caption().secondary().build());
        let spark_view = if sparkline_samples.is_empty() {
            hstack([label("Waiting for trace samples…")
                .caption()
                .secondary()
                .build()])
            .align(AlignItems::Center)
            .justify(JustifyContent::Center)
            .build()
        } else {
            let mut cols = Vec::with_capacity(sparkline_samples.len());
            for val in sparkline_samples {
                let h = (val.clamp(0.0, 1.05) * 42.0).max(2.0);
                let col = if val > 0.75 {
                    tc.success
                } else if val < 0.25 {
                    tc.text_tertiary
                } else {
                    tc.warning
                };
                cols.push(View::new().with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(2.0)
                        .height(h)
                        .background(col)
                        .corner_radius(Radius::Sm)
                }));
            }
            hstack(cols)
                .align(AlignItems::End)
                .gap(Space::Xs)
                .build()
                .fill_width()
        };
        items.push(
            spark_view
                .with_style(|s| {
                    s.height(52.0)
                        .padding(Space::Xs)
                        .background(tc.background)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                        .overflow(Overflow::Hidden)
                })
                .fill_width(),
        );

        items.push(divider().build());
        items.push(
            label("First-Law Energy Audit")
                .caption()
                .secondary()
                .build(),
        );
        items.push(metric_row("Kinetic energy", &k_si, tc.text));
        items.push(metric_row("Steric energy", &u_steric_si, tc.text));
        items.push(metric_row("Clock spring", &u_clk_si, tc.text));
        items.push(metric_row("Detent energy", &u_det_si, tc.text));
        items.push(metric_row("Clock work", &w_clk_si, tc.text));
        items.push(metric_row_with_detail(
            "Dissipated heat",
            &diss_primary,
            diss_secondary.as_deref(),
            tc.text,
        ));
        items.push(
            Tooltip::new(
                "Relative first-law energy balance residual (closer to 0 is tighter conservation)",
            )
            .trigger(metric_row("Energy residual", &residual_str, residual_ink))
            .build(),
        );
    } else {
        items.push(
            label("Click any rod in the 3D viewport or rod list to inspect live kinematics.")
                .caption()
                .secondary()
                .build(),
        );
    }

    items.push(divider().build());
    items.push(metric_row_with_detail(
        "Footprint",
        &footprint_dims,
        Some(&footprint_dofs),
        tc.text_secondary,
    ));

    let (drc_title, drc_variant) = if drc_errors == 0 && drc_warnings == 0 {
        (
            "Design rules: Clean (0 issues)".to_owned(),
            AlertVariant::Success,
        )
    } else {
        let e_word = if drc_errors == 1 { "error" } else { "errors" };
        let w_word = if drc_warnings == 1 {
            "warning"
        } else {
            "warnings"
        };
        let variant = if drc_errors > 0 {
            AlertVariant::Error
        } else {
            AlertVariant::Warning
        };
        (
            format!("Design rules: {drc_errors} {e_word}, {drc_warnings} {w_word}"),
            variant,
        )
    };
    items.push(alert(drc_title).variant(drc_variant).compact().build());

    vstack(items)
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .fill_width()
}

fn build_drawer_component(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let _tab = ui.drawer_tab.get();
    let cur_scrub_frac = ui.scrub_frac.get();

    // Detect user dragging the timeline scrubber slider.
    {
        let mut st = state.borrow_mut();
        if (cur_scrub_frac - st.last_slider_frac).abs() > 1.0e-4 {
            st.last_slider_frac = cur_scrub_frac;
            let len = st.world.trace().len();
            if len > 1 {
                let idx = ((cur_scrub_frac.clamp(0.0, 1.0) * ((len - 1) as f32)).round() as usize)
                    .min(len - 1);
                if cur_scrub_frac >= 0.999 && st.scrub_index.is_none() {
                    // Still at live tail.
                } else {
                    st.playing = false;
                    st.scrub_index = Some(idx);
                    drop(st);
                    ui.playing_sig.set(false);
                }
            }
        }
    }

    let drawer_data = {
        let st = state.borrow();
        let scale = st.world.scale();
        let clk = st.world.clock();
        let scrub = st.current_scrub_frame();
        let trace = st.world.trace();
        let trace_len = trace.len();
        let sel_idx = st.settings.selected_rod.unwrap_or(0);
        let sel_rod_name = st
            .world
            .spec()
            .rods
            .get(sel_idx)
            .map_or_else(|| "none".to_owned(), |r| r.name.clone());

        let playhead_idx = st
            .scrub_index
            .unwrap_or_else(|| trace_len.saturating_sub(1));
        let mut ribbon = Vec::new();
        if trace_len > 0 {
            let bar_count = trace_len.min(64);
            for b in 0..bar_count {
                let idx = if bar_count <= 1 {
                    0
                } else {
                    (b * (trace_len - 1)) / (bar_count - 1)
                };
                if let Some(f) = trace.get(idx) {
                    let qv = f.rod_q.get(sel_idx).copied().unwrap_or(0.0);
                    let next_idx = if b + 1 < bar_count {
                        ((b + 1) * (trace_len - 1)) / (bar_count - 1)
                    } else {
                        trace_len
                    };
                    let is_playhead = playhead_idx >= idx && playhead_idx < next_idx.max(idx + 1);
                    ribbon.push(RibbonSample {
                        trace_idx: idx,
                        q: qv,
                        has_contact: !f.contacts.is_empty(),
                        is_playhead,
                    });
                }
            }
        }

        let t_now = scrub.map_or_else(|| st.world.time_reduced(), |tf| tf.time_reduced);
        let active_contacts =
            scrub.map_or_else(|| st.world.active_contacts().len(), |tf| tf.contacts.len());
        let active_time_str = match st.material {
            MaterialPreset::DiamondNm => format!("{:.2} ps", scale.time_to_si(t_now) * 1e12),
            MaterialPreset::PolymerMm => format!("{:.2} ms", scale.time_to_si(t_now) * 1e3),
        };

        DrawerData {
            trace_len,
            scrub_index: st.scrub_index,
            active_phase_deg: clk.phase_degrees(t_now),
            active_time_str,
            active_contacts,
            selected_rod_name: sel_rod_name,
            material: st.material,
            ribbon,
            adiabatic_points: st.adiabatic_points.clone(),
            thermal_points: st.thermal_points.clone(),
        }
    };

    build_drawer(
        drawer_data,
        &ui.drawer_tab,
        &ui.scrub_frac,
        DrawerActions {
            on_step_frame: Box::new(clone!([state, ui], move |delta: isize| {
                let new_frac = {
                    let mut st = state.borrow_mut();
                    let len = st.world.trace().len();
                    if len == 0 {
                        return;
                    }
                    let cur = st.scrub_index.unwrap_or(len - 1) as isize;
                    let next = (cur + delta).clamp(0, (len - 1) as isize) as usize;
                    st.playing = false;
                    st.scrub_index = Some(next);
                    let f = if len <= 1 {
                        1.0
                    } else {
                        (next as f32) / ((len - 1) as f32)
                    };
                    st.last_slider_frac = f;
                    f
                };
                ui.playing_sig.set(false);
                ui.scrub_frac.set(new_frac);
                ui.bump_hud();
            })),
            on_jump_frame: Box::new(clone!([state, ui], move |target_idx: usize| {
                let new_frac = {
                    let mut st = state.borrow_mut();
                    let len = st.world.trace().len();
                    if len == 0 {
                        return;
                    }
                    let idx = target_idx.min(len - 1);
                    st.playing = false;
                    st.scrub_index = Some(idx);
                    let f = if len <= 1 {
                        1.0
                    } else {
                        (idx as f32) / ((len - 1) as f32)
                    };
                    st.last_slider_frac = f;
                    f
                };
                ui.playing_sig.set(false);
                ui.scrub_frac.set(new_frac);
                ui.bump_hud();
            })),
            on_return_live: Box::new(clone!([state, ui], move || {
                {
                    let mut st = state.borrow_mut();
                    st.scrub_index = None;
                    st.last_slider_frac = 1.0;
                    st.playing = true;
                }
                ui.playing_sig.set(true);
                ui.scrub_frac.set(1.0);
                ui.bump_hud();
            })),
            on_run_adiabatic: Box::new(clone!([state, ui], move || {
                let (spec, base_p) = {
                    let st = state.borrow();
                    (st.world.spec().clone(), st.world.clock().period_reduced)
                };
                let periods = [
                    (base_p * 0.25).max(16.0),
                    (base_p * 0.5).max(24.0),
                    base_p,
                    base_p * 2.0,
                    base_p * 4.0,
                    base_p * 8.0,
                ];
                match run_adiabatic_sweep(&spec, &periods) {
                    Ok(pts) => {
                        let min_kt = pts
                            .iter()
                            .map(|p| p.dissipation_kt_300k)
                            .fold(f64::INFINITY, f64::min);
                        state.borrow_mut().adiabatic_points = pts;
                        ui.toasts.success(format!(
                            "Adiabatic sweep complete (min {min_kt:.3} kT/cycle)"
                        ));
                    }
                    Err(err) => {
                        ui.toasts.error(format!("Adiabatic sweep failed: {err}"));
                    }
                }
                ui.bump_hud();
            })),
            on_export_adiabatic: Box::new(clone!([state, ui], move || {
                let pts = state.borrow().adiabatic_points.clone();
                if pts.is_empty() {
                    return;
                }
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Export Adiabatic Sweep CSV")
                    .set_file_name("steric_adiabatic_sweep.csv")
                    .add_filter("CSV Table", &["csv"])
                    .save_file()
                {
                    let csv = adiabatic_sweep_to_csv(&pts);
                    match fs::write(&path, csv) {
                        Ok(()) => {
                            let name = path
                                .file_name()
                                .and_then(|f| f.to_str())
                                .unwrap_or("sweep.csv");
                            ui.toasts.success(format!("Exported {name}"));
                        }
                        Err(err) => {
                            ui.toasts.error(format!("CSV export failed: {err}"));
                        }
                    }
                }
            })),
            on_run_thermal: Box::new(clone!([state, ui], move || {
                let spec = state.borrow().world.spec().clone();
                let temps = [100.0, 300.0, 600.0, 1200.0, 2400.0];
                match run_thermal_sweep(&spec, &temps, 2026) {
                    Ok(pts) => {
                        state.borrow_mut().thermal_points = pts;
                        ui.toasts.success("Thermal stability sweep complete");
                    }
                    Err(err) => {
                        ui.toasts.error(format!("Thermal sweep failed: {err}"));
                    }
                }
                ui.bump_hud();
            })),
            on_export_thermal: Box::new(clone!([state, ui], move || {
                let pts = state.borrow().thermal_points.clone();
                if pts.is_empty() {
                    return;
                }
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Export Thermal Stability CSV")
                    .set_file_name("steric_thermal_sweep.csv")
                    .add_filter("CSV Table", &["csv"])
                    .save_file()
                {
                    let csv = thermal_sweep_to_csv(&pts);
                    match fs::write(&path, csv) {
                        Ok(()) => {
                            let name = path
                                .file_name()
                                .and_then(|f| f.to_str())
                                .unwrap_or("thermal.csv");
                            ui.toasts.success(format!("Exported {name}"));
                        }
                        Err(err) => {
                            ui.toasts.error(format!("CSV export failed: {err}"));
                        }
                    }
                }
            })),
            on_close: Box::new(clone!([ui], move || {
                ui.drawer_open.set(false);
            })),
        },
    )
}

fn build_status_footer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let hint = format!(
        "Drag: Orbit · Shift+Drag: Pan · Scroll: Zoom · {}: Play/Pause · {}: Step · {}: Reset View · {}: Drawer",
        Shortcut::key_only(Key::Space).display(),
        Shortcut::key_only(Key::S).display(),
        Shortcut::key_only(Key::R).display(),
        Shortcut::key_only(Key::D).display(),
    );

    let (drc_err, drc_warn) = {
        let st = state.borrow();
        (st.drc_errors, st.drc_warnings)
    };
    let drc_pill = if drc_err == 0 && drc_warn == 0 {
        badge("DRC Clean").variant(BadgeVariant::Success).build()
    } else if drc_err > 0 {
        badge(format!("DRC {drc_err}E/{drc_warn}W"))
            .variant(BadgeVariant::Error)
            .build()
    } else {
        badge(format!("DRC {drc_warn}W"))
            .variant(BadgeVariant::Warning)
            .build()
    };

    let res_comp = component(
        "status-viewport-res",
        clone!([ui], move || {
            label(ui.viewport_res.get())
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build()
        }),
    );

    status_bar()
        .left(vec![label(hint).caption().secondary().truncate().build()])
        .right(vec![drc_pill, res_comp])
        .build()
}

fn format_rod_role(role: RodRole) -> &'static str {
    match role {
        RodRole::Input => "Input Driver",
        RodRole::Output => "Output Latch",
        RodRole::ClockBar => "Clock Drive Bar",
        RodRole::Logic => "Logic Rod",
    }
}

fn format_axis(axis: Axis) -> &'static str {
    match axis {
        Axis::X => "X-Axis",
        Axis::Y => "Y-Axis",
        Axis::Z => "Z-Axis",
    }
}

fn format_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn format_footprint_parts(spec: &CircuitSpec, material: MaterialPreset) -> (String, String) {
    let scale = spec.scale;
    let stats = compute_layout_stats(spec);
    let dims = match material {
        MaterialPreset::DiamondNm => format!(
            "{:.1} × {:.1} × {:.1} nm",
            stats.bbox_stroke[0] as f64 * scale.length_m * 1e9,
            stats.bbox_stroke[1] as f64 * scale.length_m * 1e9,
            stats.bbox_stroke[2] as f64 * scale.length_m * 1e9,
        ),
        MaterialPreset::PolymerMm => format!(
            "{:.0} × {:.0} × {:.1} mm",
            stats.bbox_stroke[0] as f64 * scale.length_m * 1e3,
            stats.bbox_stroke[1] as f64 * scale.length_m * 1e3,
            stats.bbox_stroke[2] as f64 * scale.length_m * 1e3,
        ),
    };
    let dofs = format!("{} DOFs", format_thousands(stats.total_segments));
    (dims, dofs)
}

fn metric_row(name: &str, value: &str, value_color: Color) -> View {
    hstack([
        label(name)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
        spacer().into(),
        label(value)
            .caption()
            .monospace()
            .tabular_nums()
            .color(value_color)
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
    ])
    .align(AlignItems::Center)
    .gap(Space::Sm)
    .build()
    .fill_width()
}

fn metric_row_with_detail(
    name: &str,
    value: &str,
    detail: Option<&str>,
    value_color: Color,
) -> View {
    let primary = metric_row(name, value, value_color);
    if let Some(sub) = detail {
        vstack([
            primary,
            hstack([
                spacer().into(),
                label(sub)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build(),
            ])
            .build()
            .fill_width(),
        ])
        .gap(Space::None)
        .build()
        .fill_width()
    } else {
        primary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lumina::ViewTree;
    use lumina_ui::theme::{with_dark_theme, with_light_theme};

    fn assert_workbench_layout(width: f32, height: f32, dark: bool, drawer_open: bool) {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None).unwrap_or_else(|e| unreachable!("init failed: {e}")),
        ));
        let ui = WorkbenchUi::new(0);
        ui.dark_mode.set(dark);
        ui.drawer_open.set(drawer_open);

        let build = || {
            let placeholder = View::new().fill_width().fill_height();
            build_workbench_shell(&state, &ui, placeholder)
        };
        let root = if dark {
            with_dark_theme(build)
        } else {
            with_light_theme(build)
        };

        let mut tree =
            ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree::new failed: {e:?}"));
        let layout_res = tree.compute_layout(width, height);
        assert!(
            layout_res.is_ok(),
            "layout failed at {width}x{height} (dark={dark}, drawer={drawer_open}): {layout_res:?}"
        );
        let root_bounds = tree.get_bounds(tree.root().id());
        assert!(
            root_bounds.is_some(),
            "root node missing layout bounds at {width}x{height}"
        );
        if let Some(b) = root_bounds {
            assert!(
                (b.width - width).abs() < 1.0,
                "root width mismatch: {}",
                b.width
            );
            assert!(
                (b.height - height).abs() < 1.0,
                "root height mismatch: {}",
                b.height
            );
        }
    }

    #[test]
    fn workbench_layout_min_size_dark_and_light() {
        assert_workbench_layout(960.0, 600.0, true, false);
        assert_workbench_layout(960.0, 600.0, false, false);
        assert_workbench_layout(960.0, 600.0, true, true);
        assert_workbench_layout(960.0, 600.0, false, true);
    }

    #[test]
    fn workbench_layout_default_size_dark_and_light() {
        assert_workbench_layout(1360.0, 840.0, true, false);
        assert_workbench_layout(1360.0, 840.0, false, false);
        assert_workbench_layout(1360.0, 840.0, true, true);
        assert_workbench_layout(1360.0, 840.0, false, true);
    }

    #[test]
    fn plain_language_formatters_never_leak_debug_names() {
        assert_eq!(format_rod_role(RodRole::ClockBar), "Clock Drive Bar");
        assert_eq!(format_rod_role(RodRole::Input), "Input Driver");
        assert_eq!(format_rod_role(RodRole::Output), "Output Latch");
        assert_eq!(format_rod_role(RodRole::Logic), "Logic Rod");
        assert_eq!(format_thousands(1604), "1,604");
        assert_eq!(format_thousands(42), "42");
    }
}
