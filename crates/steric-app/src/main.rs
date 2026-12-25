//! `steric-app`: Interactive 3D CAD workbench for nanomechanical & macro rod logic.

mod camera;
mod drawer;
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
    Key, KeyEvent, Overflow, Position, PreferenceOverrides, Radius, Shortcut, Signal, Space, View,
    clone,
};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::prelude::*;
use lumina_ui::theme::{FrostedTheme, ObsidianTheme, ThemeContext};
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, segmented_control, slider, split_view, status_bar,
    with_control_size,
};
use steric_eda::{
    DrcSeverity, SequentialPdk, StlExportOptions, compute_layout_stats,
    export_printable_assembly_stl, run_basic_drc, synthesize_alu_cpu_4bit, synthesize_counter_2bit,
    synthesize_counter_2bit_pdk1, synthesize_full_adder,
};
use steric_sim::{
    AdiabaticPoint, CircuitSpec, ClockChannel, MaterialPreset, PresetCircuit, RodRole, RodSnapshot,
    SimWorld, ThermalPoint, TraceFrame, adiabatic_sweep_to_csv, build_merkle_rotary_shift_register,
    build_preset_circuit, build_reversible_fredkin_gate, format_energy_si, format_force_si,
    format_freq_si, format_length_si, run_adiabatic_sweep, run_thermal_sweep, thermal_sweep_to_csv,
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

    const fn label(self) -> &'static str {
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
    cached_footprint_str: String,
    rod_list_show_all: bool,
    rod_list_page: usize,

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

        let cached_footprint_str = format_footprint_str(&spec, material);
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
            cached_footprint_str,
            rod_list_show_all: false,
            rod_list_page: 0,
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
        self.cached_footprint_str = format_footprint_str(&spec, self.material);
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
        // Apply live input switches for combinational & programmable sequential circuits.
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

    fn current_scrub_frame(&self) -> Option<&TraceFrame> {
        let idx = self.scrub_index?;
        let trace = self.world.trace();
        trace.get(idx).or_else(|| trace.back())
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
            // Clamp sim dt and enforce a strict 6 ms wall-clock physics budget per frame so large
            // multi-hundred-rod processors stay locked at 60+ fps without a spiral of death.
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

    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);
    let hud_tick = Signal::new(0_u64);
    let dark_mode = Signal::new(true);
    let preset_idx = Signal::new(0_usize);
    let material_idx = Signal::new(initial_mat_idx);
    let color_mode_idx = Signal::new(0_usize);
    let speed_idx = Signal::new(1_usize);
    let slice_z = Signal::new(1.0_f32);
    let guide_alpha = Signal::new(0.22_f32);
    let left_split = Signal::new(0.20_f32);
    let right_split = Signal::new(0.75_f32);
    let drawer_open = Signal::new(true);
    let drawer_tab = Signal::new(0_usize);
    let drawer_split = Signal::new(0.71_f32);
    let scrub_frac = Signal::new(1.0_f32);
    let status_text = Signal::new(
        "Drag to orbit · Shift+drag to pan · Scroll to zoom · Click any rod to inspect · Space: Play/Pause · R: Reset view"
            .to_owned(),
    );
    let viewport_res = Signal::new("—".to_owned());

    ThemeContext::set_current(ThemeContext::new(FrostedTheme::new(), ObsidianTheme::new()));
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(ColorScheme::Dark),
        ..Default::default()
    });

    let app_result = lumina_ui::app("steric — Nanomechanical Rod-Logic Workbench")
        .size(1360, 840)
        .min_size(960, 600)
        .continuous_redraw()
        .global_shortcut(
            Shortcut::key_only(Key::Escape),
            "Quit",
            lumina_ui::request_close,
        )
        .on_setup({
            let st_slot = Rc::clone(&state);
            let id_sig = foreign_id.clone();
            let hud_sig = hud_tick.clone();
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
            let _tick = hud_tick.get();
            let is_dark = dark_mode.get();
            let cur_preset_idx = preset_idx.get();
            let cur_mat_idx = material_idx.get();
            let cur_color_idx = color_mode_idx.get();
            let cur_speed_idx = speed_idx.get();
            let cur_slice_z = slice_z.get();
            let cur_guide_alpha = guide_alpha.get();
            let is_drawer_open = drawer_open.get();
            let _cur_drawer_tab = drawer_tab.get();
            let cur_scrub_frac = scrub_frac.get();

            // Sync reactive controls into workbench state.
            {
                let mut st = state.borrow_mut();
                let target_preset = WorkbenchCircuit::ALL
                    .get(cur_preset_idx)
                    .copied()
                    .unwrap_or(WorkbenchCircuit::ShiftRegister4Bit);
                let target_mat = if cur_mat_idx == 1 {
                    MaterialPreset::PolymerMm
                } else {
                    MaterialPreset::DiamondNm
                };
                if st.preset != target_preset || st.material != target_mat {
                    let reset_cam = st.preset != target_preset || st.custom_circuit_spec.is_some();
                    st.custom_circuit_label = None;
                    st.custom_circuit_spec = None;
                    st.preset = target_preset;
                    st.material = target_mat;
                    st.reload_circuit(reset_cam);
                    scrub_frac.set(1.0);
                }
                // Detect user dragging the timeline scrubber slider.
                if (cur_scrub_frac - st.last_slider_frac).abs() > 1.0e-4 {
                    st.last_slider_frac = cur_scrub_frac;
                    let len = st.world.trace().len();
                    if len > 1 {
                        let idx = ((cur_scrub_frac.clamp(0.0, 1.0) * ((len - 1) as f32)).round()
                            as usize)
                            .min(len - 1);
                        if cur_scrub_frac >= 0.999 && st.scrub_index.is_none() {
                            // Still at live tail.
                        } else {
                            st.playing = false;
                            st.scrub_index = Some(idx);
                        }
                    }
                }
                st.settings.color_mode = ColorMode::from_index(cur_color_idx);
                st.settings.slice_z = cur_slice_z;
                st.settings.guide_alpha = cur_guide_alpha;
                st.settings.is_dark = is_dark;
                st.cycles_per_sec = match cur_speed_idx {
                    0 => 0.15,
                    2 => 1.50,
                    _ => 0.45,
                };
            }

            let theme = ThemeContext::current_theme();
            let tc = theme.colors();

            // Snapshot lightweight UI data from state.
            let (
                playing,
                preset,
                circuit_title,
                is_custom_loaded,
                material,
                selected_rod,
                input_a,
                input_b,
                input_cin,
                alu_op,
                alu_imm,
                phase_deg,
                freq_str,
                temp_str,
                diss_str,
                residual_str,
                contacts_len,
                fps_smooth,
                drc_errors,
                drc_warnings,
                footprint_str,
                total_rod_count,
                rod_list_show_all,
                rod_list_page,
                rod_list_page_count,
                counter_badge,
                alu_badge,
                rod_rows,
                selected_detail,
                sparkline_samples,
                phase_bars,
                drawer_data,
            ) = {
                let st = state.borrow();
                let scale = st.world.scale();
                let clk = st.world.clock();
                let scrub = st.current_scrub_frame();
                let energy = scrub.map_or_else(|| st.world.energy(), |tf| tf.energy);
                let temp_k = st.world.regime().temperature_k();
                let footprint_str = st.cached_footprint_str.clone();

                let freq_hz = scale.freq_to_si(1.0 / clk.period_reduced);
                let diss_si = scale.energy_to_si(energy.cumulative_dissipation);
                let diss_kt = scale.energy_in_kt(energy.cumulative_dissipation, 300.0);
                let diss_str = match st.material {
                    MaterialPreset::DiamondNm => {
                        if diss_kt.abs() >= 10_000.0 {
                            format!(
                                "{:.1}k kT ({})",
                                diss_kt * 1.0e-3,
                                format_energy_si(diss_si)
                            )
                        } else {
                            format!("{:.1} kT ({})", diss_kt, format_energy_si(diss_si))
                        }
                    }
                    MaterialPreset::PolymerMm => format_energy_si(diss_si),
                };
                let temp_str = match st.material {
                    MaterialPreset::DiamondNm => format!("{temp_k:.0} K"),
                    MaterialPreset::PolymerMm => "PLA macro".to_owned(),
                };
                let residual_str = format!("{:+.2e}", energy.first_law_residual());

                let snap_for_rod = |idx: usize| -> Option<RodSnapshot> {
                    if let Some(tf) = scrub {
                        let q = f64::from(tf.rod_q.get(idx).copied().unwrap_or(0.0));
                        let v = f64::from(tf.rod_v.get(idx).copied().unwrap_or(0.0));
                        let axial_strain =
                            f64::from(tf.rod_axial_strain.get(idx).copied().unwrap_or(0.0));
                        let steric_force =
                            f64::from(tf.rod_steric_force.get(idx).copied().unwrap_or(0.0));
                        let dissipation_rate =
                            f64::from(tf.rod_diss_rate.get(idx).copied().unwrap_or(0.0));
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
                        st.world.rod_snapshot(idx)
                    }
                };

                let total_rod_count = st.world.spec().rods.len();
                let rod_list_show_all = st.rod_list_show_all;
                const ROD_PAGE_SIZE: usize = 28;
                let rod_list_page_count = total_rod_count.div_ceil(ROD_PAGE_SIZE).max(1);
                let rod_list_page = st.rod_list_page.min(rod_list_page_count - 1);

                // Decode dual-rail counter / ALU register state directly from snapshots (O(N) cheap lookup,
                // independent of rod list filtering/pagination).
                let mut q_bits = [None; 4]; // q0, q0_n, q1, q1_n
                let mut acc_p = [None; 4];
                let mut acc_n = [None; 4];
                if matches!(
                    st.preset,
                    WorkbenchCircuit::Counter2Bit | WorkbenchCircuit::RotaryCounter2Bit
                ) {
                    for (idx, r) in st.world.spec().rods.iter().enumerate() {
                        match r.name.as_str() {
                            "q0" => q_bits[0] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "q0_n" => q_bits[1] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "q1" => q_bits[2] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "q1_n" => q_bits[3] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            _ => {}
                        }
                    }
                } else if st.preset == WorkbenchCircuit::AluCpu4Bit {
                    for (idx, r) in st.world.spec().rods.iter().enumerate() {
                        match r.name.as_str() {
                            "acc0" => acc_p[0] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc0_n" => acc_n[0] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc1" => acc_p[1] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc1_n" => acc_n[1] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc2" => acc_p[2] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc2_n" => acc_n[2] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc3" => acc_p[3] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            "acc3_n" => acc_n[3] = snap_for_rod(idx).and_then(|s| s.logic_level),
                            _ => {}
                        }
                    }
                }
                let counter_badge = match (q_bits[2], q_bits[3], q_bits[0], q_bits[1]) {
                    (Some(b1), Some(b1n), Some(b0), Some(b0n)) if b1 != b1n && b0 != b0n => {
                        let val = (u8::from(b1) << 1) | u8::from(b0);
                        (
                            format!("Counter Q: {}{} ({val})", u8::from(b1), u8::from(b0)),
                            Color::rgb(46, 199, 158),
                        )
                    }
                    _ => (
                        "Counter Q: φ0 reset (in φ1–φ3)".to_owned(),
                        Color::rgb(235, 163, 51),
                    ),
                };
                let mut acc_valid = true;
                let mut acc_val = 0u8;
                for bit in 0..4 {
                    match (acc_p[bit], acc_n[bit]) {
                        (Some(p), Some(n)) if p != n => {
                            if p {
                                acc_val |= 1 << bit;
                            }
                        }
                        _ => acc_valid = false,
                    }
                }
                let alu_badge = if acc_valid {
                    (
                        format!("ACC: {:04b} ({acc_val} / 0x{acc_val:X})", acc_val),
                        Color::rgb(46, 199, 158),
                    )
                } else {
                    (
                        "ACC: φ0 reset (in pipeline)".to_owned(),
                        Color::rgb(235, 163, 51),
                    )
                };

                // Build at most `ROD_PAGE_SIZE` visible rows so large CPUs (500–1,200+ rods) never
                // stall UI layout by rebuilding thousands of DOM widgets per HUD tick.
                let mut rows = Vec::with_capacity(ROD_PAGE_SIZE.min(total_rod_count));
                if total_rod_count <= 48 {
                    for (idx, r) in st.world.spec().rods.iter().enumerate() {
                        if let Some(snap) = snap_for_rod(idx) {
                            rows.push((idx, r.name.clone(), r.role, r.phase, snap));
                        }
                    }
                } else if !rod_list_show_all {
                    for (idx, r) in st.world.spec().rods.iter().enumerate() {
                        let is_key = r.role == RodRole::Input
                            || r.role == RodRole::Output
                            || st.settings.selected_rod == Some(idx);
                        if is_key && let Some(snap) = snap_for_rod(idx) {
                            rows.push((idx, r.name.clone(), r.role, r.phase, snap));
                            if rows.len() >= 40 {
                                break;
                            }
                        }
                    }
                } else {
                    let start = rod_list_page * ROD_PAGE_SIZE;
                    let end = (start + ROD_PAGE_SIZE).min(total_rod_count);
                    for (idx, r) in st.world.spec().rods[start..end].iter().enumerate() {
                        let rod_idx = start + idx;
                        if let Some(snap) = snap_for_rod(rod_idx) {
                            rows.push((rod_idx, r.name.clone(), r.role, r.phase, snap));
                        }
                    }
                }

                let sel_detail = st.settings.selected_rod.and_then(|idx| {
                    let r = st.world.spec().rods.get(idx)?;
                    let snap = snap_for_rod(idx)?;
                    Some((
                        idx,
                        r.name.clone(),
                        r.role,
                        r.axis,
                        r.phase,
                        r.segments,
                        snap,
                        format_length_si(scale.length_to_si(snap.q)),
                        format_force_si(scale.force_to_si(snap.steric_force)),
                        format_energy_si(scale.energy_to_si(energy.kinetic)),
                        format_energy_si(scale.energy_to_si(energy.u_steric)),
                        format_energy_si(scale.energy_to_si(energy.u_clock)),
                        format_energy_si(scale.energy_to_si(energy.u_detent)),
                        format_energy_si(scale.energy_to_si(energy.cumulative_clock_work)),
                    ))
                });

                let trace = st.world.trace();
                let trace_len = trace.len();
                let playhead_idx = st
                    .scrub_index
                    .unwrap_or_else(|| trace_len.saturating_sub(1));

                let mut spark = Vec::new();
                if let Some(sel) = st.settings.selected_rod {
                    let take = trace_len.min(48);
                    let start = trace_len.saturating_sub(take);
                    for frame in trace.iter().skip(start) {
                        if let Some(&qv) = frame.rod_q.get(sel) {
                            spark.push(qv.clamp(0.0, 1.15));
                        }
                    }
                }

                // Subsample up to 72 clickable bars across the full trace ring buffer.
                let sel_rod_idx = st.settings.selected_rod.unwrap_or(0);
                let sel_rod_name = st
                    .world
                    .spec()
                    .rods
                    .get(sel_rod_idx)
                    .map_or_else(|| "none".to_owned(), |r| r.name.clone());
                let max_bars = 72usize;
                let mut ribbon = Vec::with_capacity(trace_len.min(max_bars));
                if trace_len > 0 {
                    let bar_count = trace_len.min(max_bars);
                    for b in 0..bar_count {
                        let idx = if bar_count <= 1 {
                            0
                        } else {
                            (b * (trace_len - 1)) / (bar_count - 1)
                        };
                        if let Some(f) = trace.get(idx) {
                            let qv = f.rod_q.get(sel_rod_idx).copied().unwrap_or(0.0);
                            let next_idx = if b + 1 < bar_count {
                                ((b + 1) * (trace_len - 1)) / (bar_count - 1)
                            } else {
                                trace_len
                            };
                            let is_playhead =
                                playhead_idx >= idx && playhead_idx < next_idx.max(idx + 1);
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
                    MaterialPreset::DiamondNm => {
                        format!("{:.2} ps", scale.time_to_si(t_now) * 1e12)
                    }
                    MaterialPreset::PolymerMm => format!("{:.2} ms", scale.time_to_si(t_now) * 1e3),
                };
                let mut bars = Vec::with_capacity(clk.num_phases());
                for p in 0..clk.num_phases() {
                    let val = clk.value(p, ClockChannel::Main, t_now);
                    bars.push((p, val as f32));
                }

                let drawer_data = DrawerData {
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
                };

                let circuit_title = st
                    .custom_circuit_label
                    .clone()
                    .unwrap_or_else(|| st.preset.label().to_owned());
                let is_custom = st.custom_circuit_spec.is_some();
                let alu_op = st.alu_op;
                let alu_imm = st.alu_imm;
                (
                    st.playing,
                    st.preset,
                    circuit_title,
                    is_custom,
                    st.material,
                    st.settings.selected_rod,
                    st.input_a,
                    st.input_b,
                    st.input_cin,
                    alu_op,
                    alu_imm,
                    clk.phase_degrees(t_now),
                    format_freq_si(freq_hz),
                    temp_str,
                    diss_str,
                    residual_str,
                    active_contacts,
                    st.fps_smooth,
                    st.drc_errors,
                    st.drc_warnings,
                    footprint_str,
                    total_rod_count,
                    rod_list_show_all,
                    rod_list_page,
                    rod_list_page_count,
                    counter_badge,
                    alu_badge,
                    rows,
                    sel_detail,
                    spark,
                    bars,
                    drawer_data,
                )
            };

            // --- Top Toolbar ---
            let toolbar = with_control_size(ControlSize::Small, || {
                hstack([
                    label("steric").subheading().build(),
                    segmented_control(
                        &[
                            "Shift", "Ring", "Rot2", "Ctr2", "ALU", "Fredkin", "Adder", "NOR",
                            "NOT",
                        ],
                        &preset_idx,
                    )
                    .size(ControlSize::Small)
                    .build(),
                    segmented_control(&["Diamond", "Polymer"], &material_idx)
                        .size(ControlSize::Small)
                        .build(),
                    button(if playing { "Pause" } else { "Play" })
                        .variant(ButtonVariant::Primary)
                        .build()
                        .on_click(clone!([state, scrub_frac, hud_tick], move || {
                            let mut st = state.borrow_mut();
                            if st.scrub_index.is_some() {
                                st.scrub_index = None;
                                st.last_slider_frac = 1.0;
                                st.playing = true;
                                drop(st);
                                scrub_frac.set(1.0);
                            } else {
                                st.playing = !st.playing;
                            }
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        })),
                    button("+5°")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(clone!([state, scrub_frac, hud_tick], move || {
                            {
                                let mut st = state.borrow_mut();
                                st.playing = false;
                                st.step_phase_degrees(5.0);
                                st.last_slider_frac = 1.0;
                            }
                            scrub_frac.set(1.0);
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        })),
                    button("Reset")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(clone!([state, scrub_frac, hud_tick], move || {
                            state.borrow_mut().reload_circuit(false);
                            scrub_frac.set(1.0);
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        })),
                    segmented_control(&["Slow", "1×", "Fast"], &speed_idx)
                        .size(ControlSize::Small)
                        .build(),
                    segmented_control(&["Logic", "Phase", "Stress", "Heat"], &color_mode_idx)
                        .size(ControlSize::Small)
                        .build(),
                    spacer().into(),
                    button(if is_drawer_open {
                        "Drawer"
                    } else {
                        "Drawer ▴"
                    })
                    .variant(if is_drawer_open {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .build()
                    .on_click(clone!([drawer_open], move || {
                        drawer_open.set(!drawer_open.get());
                    })),
                    button(if is_dark { "Light" } else { "Dark" })
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(clone!([dark_mode], move || {
                            let next = !dark_mode.get();
                            dark_mode.set(next);
                            lumina_ui::set_preference_overrides(PreferenceOverrides {
                                color_scheme: Some(if next {
                                    ColorScheme::Dark
                                } else {
                                    ColorScheme::Light
                                }),
                                ..Default::default()
                            });
                        })),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .with_style(|s| {
                    s.padding_inline(Space::Md)
                        .padding_block(Space::Sm)
                        .background(tc.surface)
                        .border_bottom(1.0, tc.border)
                        .flex_shrink(0.0)
                })
            });

            // --- Left Panel: Circuit Rods, File Load/STL Export, Live Inputs, Phase Bars, 3D Slice Controls ---
            let mut left_items: Vec<View> = Vec::new();
            left_items.push(label(circuit_title).body().build());
            left_items.push(label(material.label()).caption().secondary().build());
            left_items.push(with_control_size(ControlSize::Small, || {
                hstack([
                    button("Open JSON…")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(clone!(
                            [state, material_idx, scrub_frac, status_text, hud_tick],
                            move || {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Open steric Circuit JSON")
                                    .add_filter("steric Circuit JSON", &["json"])
                                    .pick_file()
                                {
                                    match fs::read_to_string(&path)
                                        .map_err(|e| e.to_string())
                                        .and_then(|raw| {
                                            CircuitSpec::from_json(&raw).map_err(|e| e.to_string())
                                        }) {
                                        Ok(spec) => {
                                            let title = path
                                                .file_name()
                                                .and_then(|s| s.to_str())
                                                .map_or_else(
                                                    || spec.name.clone(),
                                                    |f| format!("{} ({f})", spec.name),
                                                );
                                            let mat_i = usize::from(spec.scale.length_m >= 1.0e-6);
                                            state
                                                .borrow_mut()
                                                .load_custom_spec(spec, title.clone());
                                            material_idx.set(mat_i);
                                            scrub_frac.set(1.0);
                                            status_text.set(format!("Loaded {title}"));
                                            hud_tick.update(|t| *t = t.wrapping_add(1));
                                        }
                                        Err(err) => {
                                            status_text.set(format!("Open failed: {err}"));
                                        }
                                    }
                                }
                            }
                        )),
                    button("Export STL…")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(clone!([state, status_text], move || {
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
                            if let Some(path) = rfd::FileDialog::new()
                                .set_title("Export Printable Assembly STL")
                                .set_file_name(&default_name)
                                .add_filter("STL Mesh", &["stl"])
                                .save_file()
                            {
                                let stl = export_printable_assembly_stl(
                                    &spec,
                                    None,
                                    StlExportOptions {
                                        mm_per_stroke,
                                        ..StlExportOptions::default()
                                    },
                                );
                                match fs::write(&path, stl) {
                                    Ok(()) => status_text.set(format!(
                                        "Exported printable STL to {}",
                                        path.display()
                                    )),
                                    Err(err) => {
                                        status_text.set(format!("STL export failed: {err}"))
                                    }
                                }
                            }
                        })),
                ])
                .gap(Space::Xs)
                .build()
            }));

            // Live input toggles for combinational & reversible circuits.
            if !is_custom_loaded
                && matches!(
                    preset,
                    WorkbenchCircuit::AdiabaticInverter
                        | WorkbenchCircuit::NorGate
                        | WorkbenchCircuit::SynthesizedFullAdder
                        | WorkbenchCircuit::ReversibleFredkin
                )
            {
                let is_fredkin = preset == WorkbenchCircuit::ReversibleFredkin;
                let (l0, l1, l2) = if is_fredkin {
                    ("C", "A", "B")
                } else {
                    ("A", "B", "Cin")
                };
                let mut input_btns: Vec<View> = vec![
                    button(if input_a {
                        format!("{l0} = 1")
                    } else {
                        format!("{l0} = 0")
                    })
                    .variant(if input_a {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .build()
                    .on_click(clone!([state, hud_tick], move || {
                        let mut st = state.borrow_mut();
                        st.input_a = !st.input_a;
                        let val = if st.input_a { 1.0 } else { 0.0 };
                        st.world.set_constant_input(0, val);
                        hud_tick.update(|t| *t = t.wrapping_add(1));
                    })),
                ];
                if matches!(
                    preset,
                    WorkbenchCircuit::NorGate
                        | WorkbenchCircuit::SynthesizedFullAdder
                        | WorkbenchCircuit::ReversibleFredkin
                ) {
                    input_btns.push(
                        button(if input_b {
                            format!("{l1} = 1")
                        } else {
                            format!("{l1} = 0")
                        })
                        .variant(if input_b {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .build()
                        .on_click(clone!([state, hud_tick], move || {
                            let mut st = state.borrow_mut();
                            st.input_b = !st.input_b;
                            let val = if st.input_b { 1.0 } else { 0.0 };
                            st.world.set_constant_input(1, val);
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        })),
                    );
                }
                if matches!(
                    preset,
                    WorkbenchCircuit::SynthesizedFullAdder | WorkbenchCircuit::ReversibleFredkin
                ) {
                    input_btns.push(
                        button(if input_cin {
                            format!("{l2} = 1")
                        } else {
                            format!("{l2} = 0")
                        })
                        .variant(if input_cin {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .build()
                        .on_click(clone!([state, hud_tick], move || {
                            let mut st = state.borrow_mut();
                            st.input_cin = !st.input_cin;
                            let val = if st.input_cin { 1.0 } else { 0.0 };
                            st.world.set_constant_input(2, val);
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        })),
                    );
                }
                left_items.push(with_control_size(ControlSize::Small, || {
                    hstack(input_btns).gap(Space::Xs).build()
                }));
                if is_fredkin {
                    let mode_msg = if input_a {
                        "CSWAP active (C=1): P=B, Q=A"
                    } else {
                        "Pass-through (C=0): P=A, Q=B"
                    };
                    left_items.push(
                        label(mode_msg)
                            .caption()
                            .monospace()
                            .color(Color::rgb(46, 199, 158))
                            .build(),
                    );
                }
            } else if !is_custom_loaded
                && matches!(
                    preset,
                    WorkbenchCircuit::Counter2Bit | WorkbenchCircuit::RotaryCounter2Bit
                )
            {
                let (state_text, badge_col) = counter_badge;
                left_items.push(
                    hstack([label(state_text)
                        .caption()
                        .monospace()
                        .color(badge_col)
                        .build()])
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| {
                        s.padding_inline(Space::Sm)
                            .padding_block(Space::Px(4.0))
                            .background(badge_col.with_alpha(0.14))
                            .border(1.0, badge_col.with_alpha(0.35))
                            .corner_radius(Radius::Sm)
                    }),
                );
            } else if !is_custom_loaded && preset == WorkbenchCircuit::AluCpu4Bit {
                let (acc_text, badge_col) = alu_badge;
                left_items.push(
                    hstack([label(acc_text)
                        .caption()
                        .monospace()
                        .color(badge_col)
                        .build()])
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| {
                        s.padding_inline(Space::Sm)
                            .padding_block(Space::Px(4.0))
                            .background(badge_col.with_alpha(0.14))
                            .border(1.0, badge_col.with_alpha(0.35))
                            .corner_radius(Radius::Sm)
                    }),
                );

                // Live opcode buttons: ADD (00), SUB (01), NOR (10), XOR (11).
                let op_labels = ["ADD", "SUB", "NOR", "XOR"];
                let mut op_btns = Vec::with_capacity(4);
                for (code, op_lbl) in op_labels.iter().enumerate() {
                    let active = usize::from(alu_op) == code;
                    op_btns.push(
                        button(*op_lbl)
                            .variant(if active {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .build()
                            .on_click(clone!([state, hud_tick], move || {
                                let mut st = state.borrow_mut();
                                st.alu_op = code as u8;
                                st.set_dual_rail_input_live("op0", (code & 1) != 0);
                                st.set_dual_rail_input_live("op1", (code & 2) != 0);
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            })),
                    );
                }
                left_items.push(with_control_size(ControlSize::Small, || {
                    hstack(op_btns).gap(Space::Xs).build()
                }));

                // Live 4-bit immediate buttons: 8, 4, 2, 1.
                let mut imm_btns = Vec::with_capacity(5);
                imm_btns.push(
                    label(format!("IMM={alu_imm}"))
                        .caption()
                        .monospace()
                        .secondary()
                        .build(),
                );
                for bit in (0..4u8).rev() {
                    let on = ((alu_imm >> bit) & 1) != 0;
                    let weight = 1u8 << bit;
                    imm_btns.push(
                        button(format!("{weight}"))
                            .variant(if on {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .build()
                            .on_click(clone!([state, hud_tick], move || {
                                let mut st = state.borrow_mut();
                                st.alu_imm ^= 1 << bit;
                                let is_on = ((st.alu_imm >> bit) & 1) != 0;
                                let name = format!("imm{bit}");
                                st.set_dual_rail_input_live(&name, is_on);
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            })),
                    );
                }
                left_items.push(with_control_size(ControlSize::Small, || {
                    hstack(imm_btns)
                        .align(AlignItems::Center)
                        .gap(Space::Xs)
                        .build()
                }));
            }

            left_items.push(hairline(tc.border));
            left_items.push(
                hstack([
                    label("Clock Phase").caption().secondary().build(),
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

            // Visual per-phase amplitude bars.
            for (p, val) in phase_bars {
                let fill_col = match p % 4 {
                    0 => Color::rgb(61, 143, 245),
                    1 => Color::rgb(242, 173, 56),
                    2 => Color::rgb(51, 199, 148),
                    _ => Color::rgb(230, 92, 138),
                };
                let bar_w = (val.clamp(0.0, 1.0) * 112.0).max(2.0);
                left_items.push(
                    hstack([
                        label(format!("φ{p}")).caption().monospace().build(),
                        View::new()
                            .with_style(|s| {
                                s.width(114.0)
                                    .height(7.0)
                                    .background(tc.border)
                                    .corner_radius(Radius::Full)
                                    .overflow(Overflow::Hidden)
                            })
                            .child(View::new().with_style(|s| {
                                s.width(bar_w)
                                    .height(7.0)
                                    .background(fill_col)
                                    .corner_radius(Radius::Full)
                            })),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Sm)
                    .build(),
                );
            }

            left_items.push(hairline(tc.border));
            left_items.push(label("3D Cutaway & Guides").caption().secondary().build());
            left_items.push(
                hstack([
                    label("Z Slice").caption().build(),
                    spacer().into(),
                    label(format!("{:.0}%", cur_slice_z * 100.0))
                        .caption()
                        .tabular_nums()
                        .secondary()
                        .build(),
                ])
                .build(),
            );
            left_items.push(
                slider(&slice_z)
                    .key("slice-z-slider")
                    .range(0.15, 1.0)
                    .build()
                    .with_style(|s| s.min_height(20.0).flex_shrink(0.0)),
            );
            left_items.push(
                hstack([
                    label("Guide X-Ray").caption().build(),
                    spacer().into(),
                    label(format!("{:.0}%", cur_guide_alpha * 100.0))
                        .caption()
                        .tabular_nums()
                        .secondary()
                        .build(),
                ])
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            );
            left_items.push(
                slider(&guide_alpha)
                    .key("guide-alpha-slider")
                    .range(0.0, 0.65)
                    .build()
                    .with_style(|s| s.min_height(20.0).flex_shrink(0.0)),
            );

            left_items.push(hairline(tc.border));
            if total_rod_count > 48 {
                let mut hdr_items: Vec<View> = vec![
                    label(format!("Rods ({total_rod_count})"))
                        .caption()
                        .secondary()
                        .build(),
                    spacer().into(),
                    button(if rod_list_show_all {
                        "Key I/O"
                    } else {
                        "Browse All"
                    })
                    .variant(ButtonVariant::Ghost)
                    .build()
                    .on_click(clone!([state, hud_tick], move || {
                        let mut st = state.borrow_mut();
                        st.rod_list_show_all = !st.rod_list_show_all;
                        st.rod_list_page = 0;
                        hud_tick.update(|t| *t = t.wrapping_add(1));
                    })),
                ];
                if rod_list_show_all {
                    hdr_items.push(button("‹").variant(ButtonVariant::Ghost).build().on_click(
                        clone!([state, hud_tick], move || {
                            let mut st = state.borrow_mut();
                            st.rod_list_page = st.rod_list_page.saturating_sub(1);
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        }),
                    ));
                    hdr_items.push(
                        label(format!("{}/{rod_list_page_count}", rod_list_page + 1))
                            .caption()
                            .monospace()
                            .secondary()
                            .build(),
                    );
                    hdr_items.push(button("›").variant(ButtonVariant::Ghost).build().on_click(
                        clone!([state, hud_tick], move || {
                            let mut st = state.borrow_mut();
                            if st.rod_list_page + 1 < rod_list_page_count {
                                st.rod_list_page += 1;
                            }
                            hud_tick.update(|t| *t = t.wrapping_add(1));
                        }),
                    ));
                }
                left_items.push(with_control_size(ControlSize::Small, || {
                    hstack(hdr_items)
                        .align(AlignItems::Center)
                        .gap(Space::Xs)
                        .build()
                }));
            } else {
                left_items.push(
                    label(format!("Rods ({total_rod_count})"))
                        .caption()
                        .secondary()
                        .build(),
                );
            }

            let mut rod_list_views = Vec::with_capacity(rod_rows.len());
            for (idx, name, role, phase, snap) in rod_rows {
                let is_sel = selected_rod == Some(idx);
                let bit_label = match snap.logic_level {
                    Some(true) => "1",
                    Some(false) => "0",
                    None => "X",
                };
                let bit_col = match snap.logic_level {
                    Some(true) => Color::rgb(46, 199, 158),
                    Some(false) => tc.text_secondary,
                    None => Color::rgb(235, 163, 51),
                };
                let bit_bg = match snap.logic_level {
                    Some(true) => Color::rgb(46, 199, 158).with_alpha(0.20),
                    Some(false) => tc.background.with_alpha(0.85),
                    None => Color::rgb(235, 163, 51).with_alpha(0.24),
                };
                let role_tag = match role {
                    RodRole::Input => "IN",
                    RodRole::Output => "OUT",
                    RodRole::ClockBar => "CLK",
                    RodRole::Logic => "",
                };
                let row_bg = if is_sel {
                    tc.selection
                } else {
                    Color::TRANSPARENT
                };

                let bit_pill = hstack([label(bit_label)
                    .caption()
                    .monospace()
                    .color(bit_col)
                    .build()])
                .align(AlignItems::Center)
                .justify(JustifyContent::Center)
                .build()
                .with_style(|s| {
                    s.min_width(20.0)
                        .padding_inline(Space::Px(5.0))
                        .padding_block(Space::Px(1.0))
                        .background(bit_bg)
                        .border(1.0, tc.border.with_alpha(0.65))
                        .corner_radius(Radius::Sm)
                });

                let row = hstack([
                    label(name).caption().monospace().build(),
                    label(if role_tag.is_empty() {
                        format!("φ{phase}")
                    } else {
                        role_tag.to_owned()
                    })
                    .caption()
                    .secondary()
                    .build(),
                    spacer().into(),
                    label(format!("{:.2}", snap.q))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build(),
                    bit_pill,
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .with_style(|s| {
                    s.padding_inline(Space::Sm)
                        .padding_block(Space::Px(3.0))
                        .background(row_bg)
                        .corner_radius(Radius::Sm)
                        .cursor(CursorStyle::Pointer)
                })
                .on_click(clone!([state, hud_tick], move || {
                    state.borrow_mut().settings.selected_rod = Some(idx);
                    hud_tick.update(|t| *t = t.wrapping_add(1));
                }));
                rod_list_views.push(row);
            }

            left_items.push(
                vstack(rod_list_views)
                    .gap(Space::Px(2.0))
                    .build()
                    .with_style(|s| {
                        s.overflow(Overflow::Scroll)
                            .flex_grow(1.0)
                            .min_height(120.0)
                    }),
            );

            let left_pane = vstack(left_items)
                .gap(Space::Xs)
                .padding(Space::Md)
                .build()
                .with_style(|s| s.background(tc.surface))
                .fill_width()
                .fill_height();

            // --- Center Pane: 3D ForeignViewport + Translucent Telemetry HUD ---
            let foreign_updater = cx.foreign_textures();
            let viewport_view = if let Some(id) = foreign_id.get() {
                foreign_viewport(id)
                    .key("steric-3d-viewport")
                    .label("Steric 3D Mechanical Assembly")
                    .flex_grow(1.0)
                    .min_size(240.0, 240.0)
                    .cursor(CursorStyle::Grab)
                    .on_input(clone!(
                        [state, foreign_updater, viewport_res, status_text, hud_tick],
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
                                    if let Some(idx) = picked
                                        && let Some(rod) = st.world.spec().rods.get(idx)
                                    {
                                        status_text.set(format!(
                                            "Picked rod #{idx}: '{}' (φ{})",
                                            rod.name, rod.phase
                                        ));
                                    }
                                    hud_tick.update(|t| *t = t.wrapping_add(1));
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
                            ViewportEvent::KeyDown(KeyEvent::Down { key, .. }) => match key {
                                Key::Space => {
                                    let mut st = state.borrow_mut();
                                    st.playing = !st.playing;
                                    hud_tick.update(|t| *t = t.wrapping_add(1));
                                    EventResult::Consume
                                }
                                Key::R => {
                                    let mut st = state.borrow_mut();
                                    let cam = camera::OrbitCamera::frame_circuit(st.world.spec());
                                    if let Some(r) = st.renderer.as_mut() {
                                        r.camera = cam;
                                    }
                                    status_text
                                        .set("Camera reset to circuit bounds (R)".to_owned());
                                    EventResult::Consume
                                }
                                _ => EventResult::Propagate,
                            },
                            ViewportEvent::Resize(r) => {
                                viewport_res.set(format!(
                                    "{}×{} px ({:.1}×)",
                                    r.physical_width, r.physical_height, r.scale_factor
                                ));
                                if let Some(renderer) = state.borrow_mut().renderer.as_mut() {
                                    let new_view =
                                        renderer.resize(r.physical_width, r.physical_height);
                                    foreign_updater.update(id, new_view);
                                }
                                EventResult::Consume
                            }
                            _ => EventResult::Propagate,
                        }
                    ))
                    .build()
            } else {
                vstack([label("Initializing GPU viewport…").secondary().build()])
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).background(tc.background))
                    .fill_width()
                    .fill_height()
            };

            let hud_overlay = hstack([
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
                label(format!("·  Heat {diss_str}"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
                label(format!("·  Contacts {contacts_len}"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .color(if contacts_len > 0 {
                        Color::rgb(245, 158, 56)
                    } else {
                        tc.text_secondary
                    })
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
                s.position(Position::Absolute)
                    .top(12.0)
                    .left(12.0)
                    .padding_inline(Space::Md)
                    .padding_block(Space::Xs)
                    .background(tc.surface.with_alpha(0.82))
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Md)
                    .pointer_events_none()
            });

            let center_pane = View::new()
                .with_style(|s| s.position(Position::Relative))
                .fill_width()
                .fill_height()
                .child(viewport_view)
                .child(hud_overlay);

            // --- Right Inspector Pane ---
            let mut right_items: Vec<View> = Vec::new();
            right_items.push(label("Inspector").subheading().build());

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
                right_items.push(
                    hstack([
                        label(format!("#{idx} {name}")).body().monospace().build(),
                        spacer().into(),
                        label(format!("{axis:?}-axis · φ{phase}"))
                            .caption()
                            .secondary()
                            .build(),
                    ])
                    .align(AlignItems::Center)
                    .build(),
                );
                right_items.push(
                    label(format!("Role: {role:?} · {segs} axial segment(s)"))
                        .caption()
                        .secondary()
                        .build(),
                );
                right_items.push(hairline(tc.border));

                right_items.push(metric_row(
                    "Stroke",
                    &format!("{:.4} ({q_si})", snap.q),
                    tc.text,
                ));
                right_items.push(metric_row(
                    "Velocity",
                    &format!("{:+.4} stroke/T0", snap.v),
                    tc.text,
                ));
                right_items.push(metric_row(
                    "Steric force",
                    &f_si,
                    if snap.steric_force > 0.1 {
                        Color::rgb(245, 158, 56)
                    } else {
                        tc.text
                    },
                ));
                right_items.push(metric_row(
                    "Axial strain",
                    &format!("{:.4} stroke", snap.axial_strain),
                    tc.text_secondary,
                ));

                // Live displacement sparkline from trace ring buffer.
                right_items.push(hairline(tc.border));
                right_items.push(label("Displacement Trace").caption().secondary().build());
                let mut cols = Vec::with_capacity(sparkline_samples.len());
                for val in sparkline_samples {
                    let h = (val.clamp(0.0, 1.05) * 44.0).max(2.0);
                    let col = if val > 0.75 {
                        Color::rgb(46, 199, 158)
                    } else if val < 0.25 {
                        Color::rgb(97, 117, 148)
                    } else {
                        Color::rgb(235, 163, 51)
                    };
                    cols.push(View::new().with_style(|s| {
                        s.width(4.0)
                            .height(h)
                            .background(col)
                            .corner_radius(Radius::Sm)
                    }));
                }
                right_items.push(
                    hstack(cols)
                        .align(AlignItems::End)
                        .gap(Space::Px(1.5))
                        .build()
                        .with_style(|s| {
                            s.height(52.0)
                                .padding(Space::Xs)
                                .background(tc.background)
                                .border(1.0, tc.border)
                                .corner_radius(Radius::Sm)
                        })
                        .fill_width(),
                );

                // First-Law Energy Audit card.
                right_items.push(hairline(tc.border));
                right_items.push(
                    label("First-Law Energy Audit")
                        .caption()
                        .secondary()
                        .build(),
                );
                right_items.push(metric_row("Kinetic energy", &k_si, tc.text));
                right_items.push(metric_row("Steric energy", &u_steric_si, tc.text));
                right_items.push(metric_row("Clock spring", &u_clk_si, tc.text));
                right_items.push(metric_row("Detent energy", &u_det_si, tc.text));
                right_items.push(metric_row("Clock work", &w_clk_si, tc.text));
                right_items.push(metric_row("Dissipated heat", &diss_str, tc.text));
                right_items.push(metric_row(
                    "Energy residual",
                    &residual_str,
                    Color::rgb(46, 199, 158),
                ));
            } else {
                right_items.push(
                    label(
                        "Click any rod in the 3D viewport or rod list to inspect live telemetry.",
                    )
                    .caption()
                    .secondary()
                    .build(),
                );
            }

            right_items.push(hairline(tc.border));
            right_items.push(metric_row("Footprint", &footprint_str, tc.text_secondary));
            let drc_label = if drc_errors == 0 && drc_warnings == 0 {
                "Design rules: Clean (0 errors, 0 warnings)".to_owned()
            } else {
                format!("Design rules: {drc_errors} error(s), {drc_warnings} warning(s)")
            };
            let drc_color = if drc_errors > 0 {
                Color::rgb(245, 76, 76)
            } else if drc_warnings > 0 {
                Color::rgb(242, 173, 56)
            } else {
                Color::rgb(46, 199, 158)
            };
            right_items.push(label(drc_label).caption().color(drc_color).build());

            let right_pane = vstack(right_items)
                .gap(Space::Xs)
                .padding(Space::Md)
                .build()
                .with_style(|s| s.background(tc.surface).overflow(Overflow::Scroll))
                .fill_width()
                .fill_height();

            // Assemble 3-pane workspace via nested SplitViews.
            let center_and_right = split_view(center_pane, right_pane)
                .key("steric-right-split")
                .ratio(&right_split)
                .min_size(220.0)
                .divider_width(1.0)
                .build();

            let main_area = split_view(left_pane, center_and_right)
                .key("steric-left-split")
                .ratio(&left_split)
                .min_size(200.0)
                .divider_width(1.0)
                .build()
                .with_style(|s| s.flex_grow(1.0))
                .fill_width();

            let workspace_body = if is_drawer_open {
                let drawer_view = build_drawer(
                    drawer_data,
                    &drawer_tab,
                    &scrub_frac,
                    DrawerActions {
                        on_step_frame: Box::new(clone!(
                            [state, scrub_frac, hud_tick],
                            move |delta: isize| {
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
                                scrub_frac.set(new_frac);
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            }
                        )),
                        on_jump_frame: Box::new(clone!(
                            [state, scrub_frac, hud_tick],
                            move |target_idx: usize| {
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
                                scrub_frac.set(new_frac);
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            }
                        )),
                        on_return_live: Box::new(clone!(
                            [state, scrub_frac, hud_tick],
                            move || {
                                {
                                    let mut st = state.borrow_mut();
                                    st.scrub_index = None;
                                    st.last_slider_frac = 1.0;
                                    st.playing = true;
                                }
                                scrub_frac.set(1.0);
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            }
                        )),
                        on_run_adiabatic: Box::new(clone!(
                            [state, status_text, hud_tick],
                            move || {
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
                                        status_text.set(format!(
                                            "Adiabatic sweep complete (min Q = {min_kt:.3} kT/op)"
                                        ));
                                    }
                                    Err(err) => {
                                        status_text.set(format!("Adiabatic sweep failed: {err}"));
                                    }
                                }
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            }
                        )),
                        on_export_adiabatic: Box::new(clone!([state, status_text], move || {
                            let pts = state.borrow().adiabatic_points.clone();
                            if pts.is_empty() {
                                return;
                            }
                            let csv = adiabatic_sweep_to_csv(&pts);
                            let path = std::env::temp_dir().join("steric_adiabatic_sweep.csv");
                            match fs::write(&path, csv) {
                                Ok(()) => {
                                    status_text.set(format!("Exported CSV to {}", path.display()))
                                }
                                Err(err) => status_text.set(format!("CSV export failed: {err}")),
                            }
                        })),
                        on_run_thermal: Box::new(clone!(
                            [state, status_text, hud_tick],
                            move || {
                                let spec = state.borrow().world.spec().clone();
                                let temps = [100.0, 300.0, 600.0, 1200.0, 2400.0];
                                match run_thermal_sweep(&spec, &temps, 2026) {
                                    Ok(pts) => {
                                        state.borrow_mut().thermal_points = pts;
                                        status_text
                                            .set("Thermal jitter / BER sweep complete".to_owned());
                                    }
                                    Err(err) => {
                                        status_text.set(format!("Thermal sweep failed: {err}"));
                                    }
                                }
                                hud_tick.update(|t| *t = t.wrapping_add(1));
                            }
                        )),
                        on_export_thermal: Box::new(clone!([state, status_text], move || {
                            let pts = state.borrow().thermal_points.clone();
                            if pts.is_empty() {
                                return;
                            }
                            let csv = thermal_sweep_to_csv(&pts);
                            let path = std::env::temp_dir().join("steric_thermal_sweep.csv");
                            match fs::write(&path, csv) {
                                Ok(()) => {
                                    status_text.set(format!("Exported CSV to {}", path.display()))
                                }
                                Err(err) => status_text.set(format!("CSV export failed: {err}")),
                            }
                        })),
                        on_close: Box::new(clone!([drawer_open], move || {
                            drawer_open.set(false);
                        })),
                    },
                );

                split_view(main_area, drawer_view)
                    .key("steric-drawer-split")
                    .vertical()
                    .ratio(&drawer_split)
                    .min_size(140.0)
                    .divider_width(1.0)
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                    .fill_width()
            } else {
                main_area
            };

            let footer = status_bar()
                .left(vec![label(status_text.get()).caption().secondary().build()])
                .right(vec![
                    label(viewport_res.get())
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build(),
                ])
                .build();

            vstack([toolbar, workspace_body, footer])
                .build()
                .with_style(|s| s.background(tc.background))
                .fill_width()
                .fill_height()
        })
        .run();

    if let Err(err) = app_result {
        eprintln!("steric-app failed: {err}");
    }
}

fn format_footprint_str(spec: &CircuitSpec, material: MaterialPreset) -> String {
    let scale = spec.scale;
    let stats = compute_layout_stats(spec);
    match material {
        MaterialPreset::DiamondNm => {
            format!(
                "{:.1}×{:.1}×{:.1} nm ({} DOFs)",
                stats.bbox_stroke[0] as f64 * scale.length_m * 1e9,
                stats.bbox_stroke[1] as f64 * scale.length_m * 1e9,
                stats.bbox_stroke[2] as f64 * scale.length_m * 1e9,
                stats.total_segments
            )
        }
        MaterialPreset::PolymerMm => {
            format!(
                "{:.0}×{:.0}×{:.1} mm ({} DOFs)",
                stats.bbox_stroke[0] as f64 * scale.length_m * 1e3,
                stats.bbox_stroke[1] as f64 * scale.length_m * 1e3,
                stats.bbox_stroke[2] as f64 * scale.length_m * 1e3,
                stats.total_segments
            )
        }
    }
}

fn hairline(color: Color) -> View {
    View::new()
        .with_style(|s| s.height(1.0).background(color).margin_block(4.0))
        .fill_width()
}

fn metric_row(name: &str, value: &str, value_color: Color) -> View {
    hstack([
        label(name).caption().secondary().build(),
        spacer().into(),
        label(value)
            .caption()
            .monospace()
            .tabular_nums()
            .color(value_color)
            .build(),
    ])
    .align(AlignItems::Center)
    .build()
}
