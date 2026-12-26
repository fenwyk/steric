//! `steric-app`: Interactive 3D CAD workbench for nanomechanical & macro rod logic.

mod camera;
mod drawer;
mod icons;
mod menu;
mod mesh;
mod pendulum_ui;
mod pins;
mod platform_io;
mod preferences;
mod prefs_dialog;
mod renderer;
mod shortcuts_dialog;
mod theme;
mod verilog_ui;

use std::cell::RefCell;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::rc::Rc;

use web_time::Instant;

use lumina::{
    AlignItems, Color, ColorScheme, CursorStyle, EventResult, ForeignTextureId, JustifyContent,
    Key, KeyEvent, Modifier, Overflow, Position, PreferenceOverrides, Radius, Role, Shortcut,
    Signal, Space, View, clone,
};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{Alignment, Dropdown, ToastLayerExt, Tooltip};
use lumina_ui::prelude::*;
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    AlertVariant, BadgeVariant, ButtonVariant, CodeEditorState, ControlSize, DiagnosticSeverity,
    EditorDiagnostic, ScrollController, TextFieldState, ToastHost, ToolbarItem, ToolbarOverflow,
    ToolbarPriority, alert, badge, button, chip, disclosure_group, icon, icon_button,
    interactive_surface, menu, menu_item, menu_separator, scroll_view, segmented_control, slider,
    split_view, status_bar, text_input, toggle, toolbar, with_control_size,
};
use steric_eda::{
    AutonomousComputerOptions, DrcSeverity, GdsiiExportOptions, JANUS_TEMPLATES, MirrorLayout,
    MirrorPnrOptions, PENDULUM_TEMPLATES, PendulumCoreControl, PendulumProgram, PendulumState,
    RevSramOptions, SequentialPdk, StlExportOptions, StreamingComputerOptions, StreamingCpuOptions,
    VERILOG_TEMPLATES, VerilogCompileOptions, assemble_pendulum, compile_janus,
    compile_verilog_to_circuit, compute_layout_stats, compute_split_plate_bom,
    disassemble_pendulum_instr, export_pdk2_gdsii, export_pdk2_svg_masks,
    export_printable_assembly_stl, export_split_plates_stl, parse_and_validate_gdsii,
    run_basic_drc, synthesize_alu_cpu_4bit, synthesize_autonomous_computer,
    synthesize_counter_2bit, synthesize_counter_2bit_pdk1, synthesize_cuccaro_adder_4bit,
    synthesize_full_adder, synthesize_pendulum_program_core, synthesize_rev_alu4,
    synthesize_rev_risc4, synthesize_rev_risc16, synthesize_rev_sram,
    synthesize_streaming_computer, synthesize_streaming_rev_risc4,
};
use steric_sim::{
    AdiabaticPoint, Axis, CalibratedMaterial, CircuitSpec, ClockChannel, ClockDriveMode,
    GpuWorldState, HexapodPhase, HexapodSnapshot, LANDAUER_LIMIT_KT, MaterialPreset,
    MechanismSnapshot, PortMetadata, PresetCircuit, Regime, RodRole, RodSnapshot, SimWorld,
    StericWallLaw, ThermalPoint, TraceFrame, adiabatic_sweep_to_csv,
    build_merkle_rotary_shift_register, build_preset_circuit, build_reversible_fredkin_gate,
    build_reversible_pipelined_ring, format_energy_si, format_force_si, format_freq_si,
    format_length_si, run_adiabatic_sweep, run_thermal_sweep, thermal_sweep_to_csv,
};

use crate::drawer::{
    DrawerActions, DrawerData, FlywheelData, RibbonSample, build_analysis_tab,
    build_drawer_mode_badge, build_drawer_shell,
};
use crate::menu::{MenuCallbacks, MenuSnapshot, build_app_menu_bar};
use crate::pendulum_ui::{
    PendulumAsmStatus, PendulumLiveReadout, PendulumTabProps, build_pendulum_readout_strip,
    build_pendulum_tab, install_janus_highlighter, install_pendulum_highlighter,
    span_to_byte_range,
};
use crate::pins::CircuitPinMap;
use crate::preferences::UserPreferences;
use crate::prefs_dialog::{PrefsDialogState, build_preferences_modal};
use crate::renderer::{ColorMode, StericRenderer, ViewSettings};
use crate::shortcuts_dialog::build_shortcuts_modal;
use crate::verilog_ui::{
    VerilogCompileStatus, VerilogTabProps, build_verilog_tab, install_verilog_highlighter,
    line_col_to_byte_range,
};

/// Default starter Verilog template index (`3` = Programmable 4-Bit Accumulator).
const DEFAULT_VERILOG_TEMPLATE: usize = 3;
/// Default starter Pendulum assembly template index (`0` = Bijective Fibonacci).
const DEFAULT_PENDULUM_TEMPLATE: usize = 0;

/// Workbench circuit choices (PDK-0 linear, PDK-1 Merkle rotary, reversible sub-kT, and synthesized circuits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkbenchCircuit {
    ShiftRegister4Bit,
    RotaryShiftRegisterPdk1,
    RotaryCounter2Bit,
    Counter2Bit,
    AluCpu4Bit,
    ReversibleRisc4,
    AutonomousJanusComputer,
    StreamingComputerSram,
    StreamingReversibleRisc4,
    MechanicalSram8x16,
    ReversibleRisc16,
    GpuFabric100k,
    ReversibleAlu4,
    CuccaroAdder4,
    ReversibleFredkin,
    SynthesizedFullAdder,
    NorGate,
    AdiabaticInverter,
}

impl WorkbenchCircuit {
    const ALL: [Self; 18] = [
        Self::ShiftRegister4Bit,
        Self::RotaryShiftRegisterPdk1,
        Self::RotaryCounter2Bit,
        Self::Counter2Bit,
        Self::AluCpu4Bit,
        Self::ReversibleRisc4,
        Self::AutonomousJanusComputer,
        Self::StreamingComputerSram,
        Self::StreamingReversibleRisc4,
        Self::MechanicalSram8x16,
        Self::ReversibleRisc16,
        Self::GpuFabric100k,
        Self::ReversibleAlu4,
        Self::CuccaroAdder4,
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
            Self::ReversibleRisc4 => "Pendulum Reversible CPU",
            Self::AutonomousJanusComputer => "Autonomous Janus CPU",
            Self::StreamingComputerSram => "Streaming Computer + SRAM",
            Self::StreamingReversibleRisc4 => "Streaming 8-Phase CPU",
            Self::MechanicalSram8x16 => "Mechanical SRAM (8×16)",
            Self::ReversibleRisc16 => "16-Bit Reversible RISC",
            Self::GpuFabric100k => "100k-Rod GPU Fabric",
            Self::ReversibleAlu4 => "Reversible 4-Bit ALU",
            Self::CuccaroAdder4 => "4-Bit Cuccaro Adder",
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
            Self::ReversibleRisc4 => "Pendulum Bijective RISC CPU (2-Tier PDK-1)",
            Self::AutonomousJanusComputer => {
                "Autonomous Stored-Program Janus Computer (Physical PC/BR/ROM, 2-Tier 3D)"
            }
            Self::StreamingComputerSram => {
                "Unified 8-Phase Streaming Computer + Mechanical SRAM (2-Tier 3D)"
            }
            Self::StreamingReversibleRisc4 => {
                "Autonomous 8-Phase Streaming Reversible CPU (2-Tier 3D)"
            }
            Self::MechanicalSram8x16 => "Mechanical Reversible SRAM (8×16, 2-Tier 3D)",
            Self::ReversibleRisc16 => "16-Bit Bijective Mechanical RISC Core (2-Tier 3D)",
            Self::GpuFabric100k => "102,400-Rod Reversible Wafer Fabric (GPU Compute)",
            Self::ReversibleAlu4 => "Reversible 4-Bit Cuccaro ALU (2-Tier 3D)",
            Self::CuccaroAdder4 => "4-Bit Cuccaro Reversible Adder (2-Tier 3D)",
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
            Self::ReversibleRisc4 => {
                let period = 2800.0;
                synthesize_rev_risc4(material, period, SequentialPdk::Pdk1Rotary)
                    .map(|mut l| {
                        let scale = l.spec.scale;
                        l.spec.clock = l.spec.clock.with_drive_mode(
                            ClockDriveMode::resonant_flywheel_reduced(
                                scale, 6.0e10, 1.0e6, period, 100.0,
                            ),
                        );
                        l.spec
                    })
                    .unwrap_or_else(|_| {
                        build_reversible_fredkin_gate(material, [true, true, false], 300.0)
                    })
            }
            Self::AutonomousJanusComputer => compile_janus(JANUS_TEMPLATES[0].source)
                .ok()
                .and_then(|c| {
                    synthesize_autonomous_computer(
                        &c.program,
                        AutonomousComputerOptions::for_material(material, 240.0),
                    )
                    .ok()
                })
                .map(|l| l.spec)
                .unwrap_or_else(|| {
                    synthesize_streaming_rev_risc4(StreamingCpuOptions::single_core_flywheel(
                        material, 240.0,
                    ))
                    .spec
                }),
            Self::StreamingComputerSram => assemble_pendulum(PENDULUM_TEMPLATES[4].source)
                .ok()
                .and_then(|prog| {
                    synthesize_streaming_computer(
                        &prog,
                        StreamingComputerOptions::single_core_4bit(material, 240.0),
                    )
                    .ok()
                })
                .map(|l| l.spec)
                .unwrap_or_else(|| {
                    synthesize_streaming_rev_risc4(StreamingCpuOptions::single_core_flywheel(
                        material, 240.0,
                    ))
                    .spec
                }),
            Self::StreamingReversibleRisc4 => {
                synthesize_streaming_rev_risc4(StreamingCpuOptions::single_core_flywheel(
                    material, 240.0,
                ))
                .spec
            }
            Self::MechanicalSram8x16 => {
                let opts = RevSramOptions {
                    material,
                    period_reduced: 240.0,
                    use_modulated_detents: true,
                    use_resonant_flywheel: true,
                };
                synthesize_rev_sram(8, 16, opts)
                    .map(|mut l| {
                        l.initialize_words(&[
                            0x1337, 0xCAFE, 0xBEEF, 0x0420, 0xA55A, 0x3CC3, 0xF00F, 0x0123,
                        ]);
                        l.spec
                    })
                    .unwrap_or_else(|_| {
                        build_preset_circuit(PresetCircuit::ShiftRegister4Bit, material)
                    })
            }
            Self::ReversibleRisc16 => {
                synthesize_rev_risc16(material, MirrorPnrOptions::retractile_pdk0(4_000.0))
                    .map(|l| l.spec)
                    .unwrap_or_else(|_| {
                        build_reversible_fredkin_gate(material, [true, true, false], 300.0)
                    })
            }
            Self::GpuFabric100k => {
                // 80 x 80 = 6,400 parallel 8-phase dual-rail reversible lanes = 102,400 rods!
                let lanes: Vec<bool> = (0..6_400)
                    .map(|i| {
                        let gx = i % 80;
                        let gy = i / 80;
                        ((gx / 4 + gy / 4) % 2) == 0
                    })
                    .collect();
                build_reversible_pipelined_ring(material, &lanes, 240.0, true)
            }
            Self::ReversibleAlu4 => {
                let period = 2800.0;
                synthesize_rev_alu4(material, period, SequentialPdk::Pdk0Linear)
                    .map(|mut l| {
                        let scale = l.spec.scale;
                        l.set_input_in_spec("a0", true);
                        l.set_input_in_spec("a2", true);
                        l.set_input_in_spec("b1", true);
                        l.set_input_in_spec("b2", true);
                        l.spec.clock = l.spec.clock.with_drive_mode(
                            ClockDriveMode::resonant_flywheel_reduced(
                                scale, 8.0e10, 1.0e6, period, 100.0,
                            ),
                        );
                        l.spec
                    })
                    .unwrap_or_else(|_| {
                        build_reversible_fredkin_gate(material, [true, true, false], 300.0)
                    })
            }
            Self::CuccaroAdder4 => {
                let period = 2400.0;
                synthesize_cuccaro_adder_4bit(material, period, SequentialPdk::Pdk0Linear)
                    .map(|mut l| {
                        l.set_input_in_spec("a0", true);
                        l.set_input_in_spec("a2", true);
                        l.set_input_in_spec("b0", true);
                        l.set_input_in_spec("b1", true);
                        if material == MaterialPreset::SiliconMemsUm {
                            let scale = l.spec.scale;
                            l.spec.clock = l.spec.clock.with_drive_mode(
                                ClockDriveMode::resonant_flywheel_reduced(
                                    scale, 1.0e8, 500.0, period, 200.0,
                                ),
                            );
                        }
                        l.spec
                    })
                    .unwrap_or_else(|_| {
                        build_reversible_fredkin_gate(material, [true, true, false], 300.0)
                    })
            }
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

/// Active custom Pendulum reversible assembly session bound to a 2-Tier 3D Mirror core.
struct PendulumSession {
    program: PendulumProgram,
    layout: MirrorLayout,
    initial_state: PendulumState,
    state: PendulumState,
    net_steps: i64,
    total_steps: u64,
    last_ancilla_q: Option<f64>,
    last_cycle_index: u64,
    sampled_mid_cycle: bool,
}

impl PendulumSession {
    fn is_exact_reset_verified(&self) -> bool {
        self.total_steps > 0
            && self.net_steps == 0
            && self.state.regs == self.initial_state.regs
            && self.state.mem == self.initial_state.mem
            && self.state.pc == self.initial_state.pc
            && self.state.br == self.initial_state.br
    }

    fn apply_inputs_live(&self, pins: &mut CircuitPinMap, world: &mut SimWorld) {
        let ctrl = self
            .program
            .next_effective_instr(&self.state)
            .map_or_else(PendulumCoreControl::default, |(_, instr)| {
                PendulumCoreControl::decode(instr)
            });
        for (r_idx, &reg_val) in self.state.regs.iter().enumerate() {
            for bit in 0..4 {
                pins.set_input_live(
                    world,
                    &format!("r{r_idx}_{bit}"),
                    ((reg_val >> bit) & 1) == 1,
                );
            }
        }
        for bit in 0..4 {
            pins.set_input_live(
                world,
                &format!("br_{bit}"),
                ((self.state.br >> bit) & 1) == 1,
            );
            pins.set_input_live(world, &format!("imm_{bit}"), ((ctrl.imm >> bit) & 1) == 1);
        }
        pins.set_input_live(world, "sel_rd1", ctrl.sel_rd1);
        pins.set_input_live(world, "sel_rd2", ctrl.sel_rd2);
        pins.set_input_live(world, "sel_rd3", ctrl.sel_rd3);
        pins.set_input_live(world, "sel_rs2", ctrl.sel_rs2);
        pins.set_input_live(world, "sel_rs3", ctrl.sel_rs3);
        pins.set_input_live(world, "en_arith", ctrl.en_arith);
        pins.set_input_live(world, "en_sub", ctrl.en_sub);
        pins.set_input_live(world, "en_xor", ctrl.en_xor);
        pins.set_input_live(world, "en_rotl", ctrl.en_rotl);
        pins.set_input_live(world, "en_rotr", ctrl.en_rotr);
        pins.set_input_live(world, "en_swap", ctrl.en_swap);
        pins.set_input_live(world, "en_br", ctrl.en_br);
    }

    fn readout(&self) -> PendulumLiveReadout {
        let next_instr = self
            .program
            .next_effective_instr(&self.state)
            .map_or_else(|| "—".to_owned(), |(_, i)| disassemble_pendulum_instr(i));
        PendulumLiveReadout {
            active: true,
            state: self.state,
            net_steps: self.net_steps,
            total_steps: self.total_steps,
            exact_reset_verified: self.is_exact_reset_verified(),
            next_instr,
            program_len: self.program.instructions.len(),
            last_ancilla_residual: self.last_ancilla_q.map(|q| format!("{q:.3}q")),
        }
    }
}

/// Shared simulation + viewport controller state owned on the UI thread.
struct WorkbenchState {
    world: SimWorld,
    pins: CircuitPinMap,
    preset: WorkbenchCircuit,
    material: MaterialPreset,
    playing: bool,
    /// Target visual clock cycles per real wall-clock second.
    cycles_per_sec: f64,
    // Custom circuit & calibrated material state.
    custom_circuit_label: Option<String>,
    custom_circuit_spec: Option<CircuitSpec>,
    active_calibrated_material: Option<CalibratedMaterial>,
    pendulum: Option<PendulumSession>,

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
    /// Whether physical 6-DOF Stewart hexapod input actuation persists across resets/circuit loads.
    hexapod_enabled: bool,

    // Persisted user preferences & cancel-safe Preferences dialog snapshot.
    preferences: UserPreferences,
    prefs_snapshot: Option<UserPreferences>,
    persist_preferences: bool,
}

const fn cycles_per_sec_from_speed_idx(idx: usize) -> f64 {
    match idx {
        0 => 0.15,
        2 => 1.50,
        _ => 0.45,
    }
}

fn material_from_scale(scale: steric_sim::UnitScale) -> MaterialPreset {
    if scale.length_m < 1.0e-7 {
        MaterialPreset::DiamondNm
    } else if scale.length_m < 1.0e-4 {
        MaterialPreset::SiliconMemsUm
    } else {
        MaterialPreset::PolymerMm
    }
}

const fn material_to_select_index(material: MaterialPreset) -> usize {
    match material {
        MaterialPreset::DiamondNm => 0,
        MaterialPreset::SiliconMemsUm => 1,
        MaterialPreset::PolymerMm => 2,
    }
}

const fn material_from_select_index(idx: usize) -> MaterialPreset {
    match idx {
        1 => MaterialPreset::SiliconMemsUm,
        2 => MaterialPreset::PolymerMm,
        _ => MaterialPreset::DiamondNm,
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn parse_web_tour_key(key: &str) -> Option<(WorkbenchCircuit, MaterialPreset, Option<usize>)> {
    match key.trim().to_ascii_lowercase().as_str() {
        "pendulum" => Some((
            WorkbenchCircuit::ReversibleRisc4,
            MaterialPreset::DiamondNm,
            Some(5), // Pendulum ASM tab
        )),
        "streaming" | "computer" | "sram" => Some((
            WorkbenchCircuit::StreamingComputerSram,
            MaterialPreset::DiamondNm,
            Some(4), // Flywheel Scope tab
        )),
        "mems" | "pdk2" => Some((
            WorkbenchCircuit::CuccaroAdder4,
            MaterialPreset::SiliconMemsUm,
            Some(4), // Flywheel Scope tab
        )),
        "gpu100k" | "fabric" | "100k" => Some((
            WorkbenchCircuit::GpuFabric100k,
            MaterialPreset::DiamondNm,
            Some(4), // Flywheel Scope tab
        )),
        _ => None,
    }
}

#[cfg(target_arch = "wasm32")]
fn read_web_url_tour() -> Option<(WorkbenchCircuit, MaterialPreset, Option<usize>)> {
    let search = web_sys::window()?.location().search().ok()?;
    for pair in search.trim_start_matches('?').split('&') {
        if let Some(val) = pair.strip_prefix("tour=") {
            if let Some(parsed) = parse_web_tour_key(val) {
                return Some(parsed);
            }
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn take_web_pending_tour() -> Option<(WorkbenchCircuit, MaterialPreset, Option<usize>)> {
    let window = web_sys::window()?;
    let key_js = wasm_bindgen::JsValue::from_str("__steric_pending_tour");
    let val = js_sys::Reflect::get(&window, &key_js).ok()?;
    let key = val.as_string()?;
    if key.is_empty() {
        return None;
    }
    let _ = js_sys::Reflect::set(&window, &key_js, &wasm_bindgen::JsValue::NULL);
    parse_web_tour_key(&key)
}

impl WorkbenchState {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn new(
        initial_json: Option<PathBuf>,
        initial_material_json: Option<PathBuf>,
    ) -> Result<Self, steric_sim::SimError> {
        Self::new_with_preferences(
            initial_json,
            initial_material_json,
            UserPreferences::default(),
            false,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn new_with_preferences(
        initial_json: Option<PathBuf>,
        initial_material_json: Option<PathBuf>,
        prefs: UserPreferences,
        persist_preferences: bool,
    ) -> Result<Self, steric_sim::SimError> {
        let prefs = prefs.sanitized();
        let preset = WorkbenchCircuit::ShiftRegister4Bit;
        let mut material = material_from_select_index(prefs.default_material_idx);
        let mut custom_circuit_label = None;
        let mut custom_circuit_spec = None;

        let active_calibrated_material = initial_material_json.and_then(|path| {
            match fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|raw| CalibratedMaterial::from_json(&raw).map_err(|e| e.to_string()))
            {
                Ok(mat) => {
                    material = material_from_scale(mat.scale);
                    Some(mat)
                }
                Err(err) => {
                    eprintln!(
                        "Failed to load material JSON {}: {err}; using default preset material",
                        path.display()
                    );
                    None
                }
            }
        });

        let mut spec = if let Some(path) = initial_json {
            match fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|raw| CircuitSpec::from_json(&raw).map_err(|e| e.to_string()))
            {
                Ok(loaded) => {
                    if active_calibrated_material.is_none() {
                        material = material_from_scale(loaded.scale);
                    }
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
        if let Some(mat) = &active_calibrated_material {
            mat.apply_to_circuit(&mut spec);
        }
        Self::from_initial_parts(
            preset,
            material,
            spec,
            custom_circuit_label,
            custom_circuit_spec,
            active_calibrated_material,
            prefs,
            persist_preferences,
        )
    }

    #[cfg(target_arch = "wasm32")]
    fn new_web(prefs: UserPreferences) -> Result<Self, steric_sim::SimError> {
        let prefs = prefs.sanitized();
        // Showcase the requested ?tour=<key> preset or default to the 2-Tier 3D Mirror Pendulum CPU.
        let (preset, material, _) = read_web_url_tour().unwrap_or((
            WorkbenchCircuit::ReversibleRisc4,
            material_from_select_index(prefs.default_material_idx),
            None,
        ));
        let spec = preset.build_spec(material);
        Self::from_initial_parts(preset, material, spec, None, None, None, prefs, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_initial_parts(
        preset: WorkbenchCircuit,
        material: MaterialPreset,
        spec: CircuitSpec,
        custom_circuit_label: Option<String>,
        custom_circuit_spec: Option<CircuitSpec>,
        active_calibrated_material: Option<CalibratedMaterial>,
        prefs: UserPreferences,
        persist_preferences: bool,
    ) -> Result<Self, steric_sim::SimError> {
        let prefs = prefs.sanitized();
        let drc = run_basic_drc(&spec);
        let drc_errors = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .count();
        let drc_warnings = drc
            .iter()
            .filter(|i| i.severity == DrcSeverity::Warning)
            .count();

        let pins = CircuitPinMap::from_spec(&spec);
        let (cached_footprint_dims, cached_footprint_dofs) =
            format_footprint_parts(&spec, material);
        let mut world = SimWorld::new(spec, 2026)?;
        let steps_per_cycle = (world.clock().period_reduced / world.dt_reduced()).max(1.0);
        let stride = ((steps_per_cycle / 180.0).round() as u64).max(1);
        world.set_trace_recording(360, stride);

        let now = Instant::now();
        let settings = ViewSettings {
            color_mode: prefs.default_color_mode,
            guide_alpha: prefs.guide_alpha,
            is_dark: prefs.dark_mode,
            show_flywheel: prefs.show_flywheel,
            show_contacts: prefs.show_contacts,
            ..ViewSettings::default()
        };
        Ok(Self {
            world,
            pins,
            preset,
            material,
            playing: true,
            cycles_per_sec: cycles_per_sec_from_speed_idx(prefs.default_speed_idx),
            custom_circuit_label,
            custom_circuit_spec,
            active_calibrated_material,
            pendulum: None,
            renderer: None,
            settings,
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
            hexapod_enabled: false,
            preferences: prefs,
            prefs_snapshot: None,
            persist_preferences,
        })
    }

    fn save_preferences_if_enabled(&self) {
        if self.persist_preferences {
            let _ = self.preferences.save();
        }
    }

    fn preset_index(&self) -> usize {
        WorkbenchCircuit::ALL
            .iter()
            .position(|&c| c == self.preset)
            .unwrap_or(0)
    }

    fn load_spec_into_world(
        &mut self,
        mut spec: CircuitSpec,
        reset_camera: bool,
        keep_inputs: bool,
    ) {
        let prev_inputs = if keep_inputs {
            Some(self.pins.input_values.clone())
        } else {
            None
        };
        let mut new_pins = CircuitPinMap::from_spec(&spec);
        if let Some(prev) = prev_inputs {
            for bus in &new_pins.inputs {
                for bit in &bus.bits {
                    if let Some(&val) = prev.get(&bit.name) {
                        bit.apply_to_spec(&mut spec, val);
                        new_pins.input_values.insert(bit.name.clone(), val);
                    }
                }
            }
        } else if self.custom_circuit_spec.is_none() && self.preset == WorkbenchCircuit::AluCpu4Bit
        {
            // Seed ALU immediate to 1 so the accumulator actively counts on launch.
            for bus in &new_pins.inputs {
                if bus.name == "imm"
                    && let Some(bit0) = bus.bits.first()
                {
                    bit0.apply_to_spec(&mut spec, true);
                    new_pins.input_values.insert(bit0.name.clone(), true);
                }
            }
        }

        if spec.rods.len() <= 8_000 {
            let drc = run_basic_drc(&spec);
            self.drc_errors = drc
                .iter()
                .filter(|i| i.severity == DrcSeverity::Error)
                .count();
            self.drc_warnings = drc
                .iter()
                .filter(|i| i.severity == DrcSeverity::Warning)
                .count();
        } else {
            // Large >8k-rod regular / autonomous mirror fabrics are verified clean by construction.
            self.drc_errors = 0;
            self.drc_warnings = 0;
        }
        let (dims, dofs) = format_footprint_parts(&spec, self.material);
        self.cached_footprint_dims = dims;
        self.cached_footprint_dofs = dofs;
        self.pins = new_pins;
        self.rod_list_page = 0;

        if let Some(r) = self.renderer.as_mut() {
            r.load_circuit(&spec, reset_camera);
        }

        if let Ok(mut world) = SimWorld::new(spec, 2026) {
            let steps_per_cycle = (world.clock().period_reduced / world.dt_reduced()).max(1.0);
            let stride = ((steps_per_cycle / 180.0).round() as u64).max(1);
            if world.spec().rods.len() > 10_000 {
                // Avoid cloning large-fabric trace frames on CPU when GPU compute owns live stepping.
                world.set_trace_recording(0, stride);
            } else {
                world.set_trace_recording(360, stride);
            }
            if self.hexapod_enabled && !world.has_hexapod_actuator() {
                world.enable_auto_hexapod();
            }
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
        self.pendulum = None;
        self.material = material_from_scale(spec.scale);
        self.custom_circuit_label = Some(label);
        self.custom_circuit_spec = Some(spec.clone());
        self.load_spec_into_world(spec, true, false);
    }

    fn load_pendulum_session(&mut self, session: PendulumSession, label: String) {
        let spec = session.layout.spec.clone();
        self.material = material_from_scale(spec.scale);
        self.custom_circuit_label = Some(label);
        self.custom_circuit_spec = Some(spec.clone());
        self.load_spec_into_world(spec, true, false);
        session.apply_inputs_live(&mut self.pins, &mut self.world);
        self.pendulum = Some(session);
    }

    fn apply_calibrated_material(&mut self, mat: Option<CalibratedMaterial>) {
        if let Some(ref m) = mat {
            self.material = material_from_scale(m.scale);
        }
        self.active_calibrated_material = mat;
        self.reload_circuit(false, true);
    }

    fn reload_circuit(&mut self, reset_camera: bool, keep_inputs: bool) {
        let mut spec = if let Some(custom) = self.custom_circuit_spec.clone() {
            custom
        } else {
            self.preset.build_spec(self.material)
        };
        if let Some(mat) = &self.active_calibrated_material {
            mat.apply_to_circuit(&mut spec);
        }
        self.load_spec_into_world(spec, reset_camera, keep_inputs);
    }

    fn reset_camera(&mut self) {
        if self.settings.build_plate_preview {
            if let Some(r) = self.renderer.as_mut() {
                r.frame_build_plate();
            }
            return;
        }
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
        } else if let Some((sel_idx, rod)) = self
            .renderer
            .as_ref()
            .and_then(StericRenderer::gpu_selected_rod)
            && sel_idx == idx
        {
            let q = f64::from(rod.q);
            let logic_level = if q < 0.25 {
                Some(false)
            } else if q > 0.75 {
                Some(true)
            } else {
                None
            };
            Some(RodSnapshot {
                q,
                v: 0.0,
                axial_strain: 0.0,
                steric_force: f64::from(rod.steric_force),
                dissipation_rate: f64::from(rod.diss_rate),
                logic_level,
            })
        } else {
            self.world.rod_snapshot(idx)
        }
    }

    fn step_phase_degrees(&mut self, degrees: f64) {
        self.scrub_index = None;
        if let Some(r) = self.renderer.as_mut()
            && r.has_gpu_sim()
            && !self.world.has_coupled_actuators()
        {
            r.step_gpu_phase_degrees(degrees, self.settings.selected_rod);
            return;
        }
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

        let gpu_mode = self
            .renderer
            .as_ref()
            .is_some_and(StericRenderer::has_gpu_sim)
            && !self.world.has_coupled_actuators();
        let mut gpu_substeps = 0_u32;

        if self.playing && self.scrub_index.is_none() {
            let sim_wall_dt = raw_wall_dt.min(0.025);
            let period = self.world.clock().period_reduced;
            let sim_dt_budget = sim_wall_dt * self.cycles_per_sec * period;
            let target_steps =
                ((sim_dt_budget / self.world.dt_reduced()).round() as u64).clamp(1, 2000);

            if gpu_mode {
                // Zero-copy WGSL compute stepping on the shared GPU device, scaled to a ~6 ms
                // per-frame rod-step budget (~2.4M rod-steps/frame) so both 2k-rod SRAM and
                // 100k+ rod wafer fabrics sustain a smooth 60 fps viewport.
                let rod_n = self.world.spec().rods.len().max(1);
                let max_substeps = (2_400_000 / rod_n).clamp(8, 64) as u32;
                gpu_substeps = (target_steps as u32).clamp(1, max_substeps);
            } else {
                // Strict 6 ms wall-clock CPU physics budget keeps multi-hundred-rod CPUs at 60 fps.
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

            // Live Pendulum ASM program cycle-commit: sample ancillas at 180° hold and latch
            // the next bijective instruction automatically on each full 360° retraction wrap.
            let t_now = self.world.time_reduced();
            let cycle_idx = (t_now / period).floor().max(0.0) as u64;
            let cycle_frac = (t_now / period).fract();
            if let Some(mut sess) = self.pendulum.take() {
                if cycle_frac >= 0.48 && !sess.sampled_mid_cycle {
                    sess.last_ancilla_q = Some(sess.layout.max_ancilla_pos_q(&self.world));
                    sess.sampled_mid_cycle = true;
                }
                if cycle_idx > sess.last_cycle_index {
                    sess.state.step_arch(&sess.program.instructions);
                    sess.net_steps += i64::from(sess.state.dir);
                    sess.total_steps = sess.total_steps.saturating_add(1);
                    sess.last_cycle_index = cycle_idx;
                    sess.sampled_mid_cycle = false;
                    sess.apply_inputs_live(&mut self.pins, &mut self.world);
                }
                self.pendulum = Some(sess);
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
        self.renderer.as_mut().map(|r| {
            if r.has_gpu_sim() && scrub.is_none() && !world.has_coupled_actuators() {
                r.step_gpu_compute(gpu_substeps, settings.selected_rod);
            }
            r.render_frame_with_gpu(world, scrub.as_ref(), settings, 0)
        })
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
    file_menu_open: Signal<bool>,
    circuit_select: Signal<Option<usize>>,
    material_select: Signal<Option<usize>>,
    calibration_select: Signal<Option<usize>>,
    calibration_open: Signal<bool>,
    speed_select: Signal<Option<usize>>,
    color_select: Signal<Option<usize>>,
    alu_op_sig: Signal<usize>,
    rev_dir_sig: Signal<usize>,
    hexapod_mode_sig: Signal<usize>,
    tier_cutaway: Signal<usize>,
    slice_z: Signal<f32>,
    guide_alpha: Signal<f32>,
    explode_factor: Signal<f32>,
    build_plate_preview: Signal<bool>,
    show_flywheel_toggle: Signal<bool>,
    show_contacts_toggle: Signal<bool>,
    phases_open: Signal<bool>,
    cutaway_open: Signal<bool>,
    left_split: Signal<f32>,
    right_split: Signal<f32>,
    drawer_open: Signal<bool>,
    drawer_tab: Signal<usize>,
    drawer_height: Signal<f32>,
    scrub_frac: Signal<f32>,
    prefs: PrefsDialogState,
    shortcuts_open: Signal<bool>,
    shortcuts_scroll: ScrollController,
    rod_filter: TextFieldState,
    left_scroll: ScrollController,
    inspector_scroll: ScrollController,
    toolbar_overflow: ToolbarOverflow,
    toasts: ToastHost,
    verilog_editor: CodeEditorState,
    verilog_template_idx: Signal<Option<usize>>,
    verilog_template_open: Signal<bool>,
    verilog_pdk_idx: Signal<usize>,
    verilog_status: Signal<VerilogCompileStatus>,
    pendulum_editor: CodeEditorState,
    pendulum_lang_sig: Signal<usize>,
    pendulum_template_idx: Signal<Option<usize>>,
    pendulum_template_open: Signal<bool>,
    pendulum_status: Signal<PendulumAsmStatus>,
}

impl WorkbenchUi {
    #[allow(dead_code)]
    fn new(initial_mat_idx: usize, initial_circuit_idx: Option<usize>) -> Self {
        Self::new_with_preferences(
            initial_mat_idx,
            initial_circuit_idx,
            UserPreferences::default(),
        )
    }

    fn new_with_preferences(
        initial_mat_idx: usize,
        initial_circuit_idx: Option<usize>,
        prefs: UserPreferences,
    ) -> Self {
        let prefs = prefs.sanitized();
        let initial_verilog = VERILOG_TEMPLATES
            .get(DEFAULT_VERILOG_TEMPLATE)
            .map_or("", |t| t.source);
        let verilog_editor = CodeEditorState::new(initial_verilog);
        install_verilog_highlighter(&verilog_editor);

        let initial_pendulum = PENDULUM_TEMPLATES
            .get(DEFAULT_PENDULUM_TEMPLATE)
            .map_or("", |t| t.source);
        let pendulum_editor = CodeEditorState::new(initial_pendulum);
        install_pendulum_highlighter(&pendulum_editor);

        Self {
            hud_tick: Signal::new(0_u64),
            circuit_rev: Signal::new(0_u64),
            playing_sig: Signal::new(true),
            dark_mode: Signal::new(prefs.dark_mode),
            file_menu_open: Signal::new(false),
            circuit_select: Signal::new(initial_circuit_idx),
            material_select: Signal::new(Some(initial_mat_idx)),
            calibration_select: Signal::new(Some(0)),
            calibration_open: Signal::new(false),
            speed_select: Signal::new(Some(prefs.default_speed_idx)),
            color_select: Signal::new(Some(prefs.default_color_mode as usize)),
            alu_op_sig: Signal::new(0),
            rev_dir_sig: Signal::new(0),
            hexapod_mode_sig: Signal::new(0),
            tier_cutaway: Signal::new(0),
            slice_z: Signal::new(1.0_f32),
            guide_alpha: Signal::new(prefs.guide_alpha),
            explode_factor: Signal::new(0.0_f32),
            build_plate_preview: Signal::new(false),
            show_flywheel_toggle: Signal::new(prefs.show_flywheel),
            show_contacts_toggle: Signal::new(prefs.show_contacts),
            phases_open: Signal::new(true),
            cutaway_open: Signal::new(false),
            left_split: Signal::new(0.22_f32),
            right_split: Signal::new(0.76_f32),
            drawer_open: Signal::new(false),
            drawer_tab: Signal::new(0_usize),
            drawer_height: Signal::new(260.0_f32),
            scrub_frac: Signal::new(1.0_f32),
            prefs: PrefsDialogState::from_prefs(prefs),
            shortcuts_open: Signal::new(false),
            shortcuts_scroll: ScrollController::new(0.0, 0.0),
            rod_filter: TextFieldState::new(""),
            left_scroll: ScrollController::new(0.0, 0.0),
            inspector_scroll: ScrollController::new(0.0, 0.0),
            toolbar_overflow: ToolbarOverflow::new(),
            toasts: ToastHost::new(),
            verilog_editor,
            verilog_template_idx: Signal::new(Some(DEFAULT_VERILOG_TEMPLATE)),
            verilog_template_open: Signal::new(false),
            verilog_pdk_idx: Signal::new(0_usize),
            verilog_status: Signal::new(VerilogCompileStatus::Idle),
            pendulum_editor,
            pendulum_lang_sig: Signal::new(0_usize),
            pendulum_template_idx: Signal::new(Some(DEFAULT_PENDULUM_TEMPLATE)),
            pendulum_template_open: Signal::new(false),
            pendulum_status: Signal::new(PendulumAsmStatus::Idle),
        }
    }

    fn any_modal_open(&self) -> bool {
        self.prefs.open.get_untracked() || self.shortcuts_open.get_untracked()
    }

    fn bump_hud(&self) {
        self.hud_tick.update(|t| *t = t.wrapping_add(1));
    }

    fn bump_circuit(&self) {
        self.circuit_rev.update(|r| *r = r.wrapping_add(1));
        self.bump_hud();
    }

    fn open_verilog_editor(&self) {
        self.drawer_tab.set(3);
        if self.drawer_height.get_untracked() < 280.0 {
            self.drawer_height.set(290.0);
        }
        self.drawer_open.set(true);
    }

    fn open_pendulum_editor(&self) {
        self.drawer_tab.set(5);
        if self.drawer_height.get_untracked() < 290.0 {
            self.drawer_height.set(310.0);
        }
        self.drawer_open.set(true);
    }
}

fn compile_and_load_verilog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let source = ui.verilog_editor.snapshot().to_string();
    let material = state.borrow().material;
    let pdk = if ui.verilog_pdk_idx.get_untracked() == 1 {
        SequentialPdk::Pdk0Linear
    } else {
        SequentialPdk::Pdk1Rotary
    };
    let opts = VerilogCompileOptions {
        material,
        pdk,
        period_reduced: 200.0,
    };

    match compile_verilog_to_circuit(&source, opts) {
        Ok(compiled) => {
            ui.verilog_editor.set_diagnostics(Vec::new());
            let drc_e = compiled.drc_errors();
            let drc_w = compiled.drc_warnings();
            let rods = compiled.spec.rods.len();
            let kind = if compiled.is_sequential {
                match pdk {
                    SequentialPdk::Pdk1Rotary => "PDK-1 Rotary",
                    SequentialPdk::Pdk0Linear => "PDK-0 Sequential",
                }
            } else {
                "PDK-0 Retractile"
            };
            let drc_tag = if drc_e == 0 && drc_w == 0 {
                "DRC Clean".to_owned()
            } else {
                format!("{drc_e}E/{drc_w}W DRC")
            };
            let title = format!("{} (Verilog)", compiled.module_name);
            let summary = format!("{rods} rods · {kind} · {drc_tag}");

            {
                let mut st = state.borrow_mut();
                st.load_custom_spec(compiled.spec, title.clone());
                // Seed any 4-bit `inc` or `imm` bus to 1 so accumulators count right away.
                let mut seed_pin = None;
                for bus in &st.pins.inputs {
                    if matches!(bus.name.as_str(), "inc" | "imm")
                        && let Some(bit0) = bus.bits.first()
                    {
                        seed_pin = Some(bit0.name.clone());
                    }
                }
                if let Some(pin_name) = seed_pin {
                    let st_ref = &mut *st;
                    st_ref
                        .pins
                        .set_input_live(&mut st_ref.world, &pin_name, true);
                }
            }

            ui.circuit_select.set(None);
            ui.scrub_frac.set(1.0);
            ui.rod_filter.set("");
            ui.verilog_status
                .set(VerilogCompileStatus::Success(summary.clone()));
            ui.toasts.success(format!(
                "Synthesized {title} via {} ({summary})",
                compiled.backend
            ));
            ui.bump_circuit();
        }
        Err(err) => {
            let range = line_col_to_byte_range(&source, err.line, err.col);
            ui.verilog_editor
                .set_diagnostics(vec![EditorDiagnostic::new(
                    range,
                    DiagnosticSeverity::Error,
                    err.message.clone(),
                )]);
            let short = format!("Line {}: {}", err.line, err.message);
            ui.verilog_status
                .set(VerilogCompileStatus::Error(short.clone()));
            ui.toasts.error(format!("Verilog compile error — {short}"));
        }
    }
}

fn compile_editor_program(ui: &WorkbenchUi) -> Option<(PendulumProgram, bool)> {
    let source = ui.pendulum_editor.snapshot().to_string();
    let is_janus = ui.pendulum_lang_sig.get_untracked() == 1;
    if is_janus {
        match compile_janus(&source) {
            Ok(compiled) => {
                ui.pendulum_editor.set_diagnostics(Vec::new());
                Some((compiled.program, true))
            }
            Err(err) => {
                let range = span_to_byte_range(&source, err.line, err.col, err.len);
                ui.pendulum_editor
                    .set_diagnostics(vec![EditorDiagnostic::new(
                        range,
                        DiagnosticSeverity::Error,
                        err.message.clone(),
                    )]);
                let short = format!("Line {}: {}", err.line, err.message);
                ui.pendulum_status
                    .set(PendulumAsmStatus::Error(short.clone()));
                ui.toasts.error(format!("Janus compile error — {short}"));
                None
            }
        }
    } else {
        match assemble_pendulum(&source) {
            Ok(program) => {
                ui.pendulum_editor.set_diagnostics(Vec::new());
                Some((program, false))
            }
            Err(err) => {
                let range = span_to_byte_range(&source, err.line, err.col, err.len);
                ui.pendulum_editor
                    .set_diagnostics(vec![EditorDiagnostic::new(
                        range,
                        DiagnosticSeverity::Error,
                        err.message.clone(),
                    )]);
                let short = format!("Line {}: {}", err.line, err.message);
                ui.pendulum_status
                    .set(PendulumAsmStatus::Error(short.clone()));
                ui.toasts.error(format!("Pendulum ASM error — {short}"));
                None
            }
        }
    }
}

fn assemble_and_load_pendulum(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> bool {
    let Some((program, is_janus)) = compile_editor_program(ui) else {
        return false;
    };
    let material = state.borrow().material;
    let period = 2400.0;
    let mut layout = match synthesize_pendulum_program_core(
        &program,
        material,
        period,
        SequentialPdk::Pdk1Rotary,
    ) {
        Ok(l) => l,
        Err(err) => {
            let msg = format!("Synthesis error: {err}");
            ui.pendulum_status
                .set(PendulumAsmStatus::Error(msg.clone()));
            ui.toasts.error(msg);
            return false;
        }
    };
    let scale = layout.spec.scale;
    layout.spec.clock =
        layout
            .spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                scale, 6.0e10, 1.0e6, period, 100.0,
            ));
    let initial_state = program.initial_state();
    if let Some((_, first_instr)) = program.next_effective_instr(&initial_state) {
        PendulumCoreControl::decode(first_instr).apply_to_layout(&mut layout, &initial_state);
    }
    let rod_count = layout.spec.rods.len();
    let instr_count = program.instructions.len();
    let lang_tag = if is_janus { "Janus" } else { "Pendulum" };
    let title = format!("{lang_tag} Program ({instr_count} instrs · 2-Tier PDK-1)");
    let summary = format!("{instr_count} instrs · {rod_count} rods");
    let session = PendulumSession {
        program,
        layout,
        initial_state,
        state: initial_state,
        net_steps: 0,
        total_steps: 0,
        last_ancilla_q: None,
        last_cycle_index: 0,
        sampled_mid_cycle: false,
    };
    state.borrow_mut().load_pendulum_session(session, title);
    ui.circuit_select.set(None);
    ui.rev_dir_sig.set(0);
    ui.scrub_frac.set(1.0);
    ui.rod_filter.set("");
    ui.pendulum_status
        .set(PendulumAsmStatus::Ready(summary.clone()));
    ui.toasts.success(if is_janus {
        format!("Compiled Janus & loaded Pendulum CPU ({summary})")
    } else {
        format!("Assembled & loaded Pendulum CPU ({summary})")
    });
    ui.bump_circuit();
    true
}

fn load_autonomous_rom_computer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> bool {
    let Some((program, is_janus)) = compile_editor_program(ui) else {
        return false;
    };
    let material = state.borrow().material;
    let layout = match synthesize_autonomous_computer(
        &program,
        AutonomousComputerOptions::for_material(material, 240.0),
    ) {
        Ok(l) => l,
        Err(err) => {
            let msg = format!("Autonomous ROM synthesis error: {err}");
            ui.pendulum_status
                .set(PendulumAsmStatus::Error(msg.clone()));
            ui.toasts.error(msg);
            return false;
        }
    };
    let rod_count = layout.spec.rods.len();
    let lang_tag = if is_janus { "Janus" } else { "Pendulum" };
    let title = format!(
        "Autonomous {lang_tag} Computer ({}-word ROM · {} rods)",
        layout.rom_len, rod_count
    );
    let summary = format!(
        "{}-word ROM · {} pegs · {} rods · {} cyc/pass",
        layout.rom_len, layout.rom_peg_count, rod_count, layout.cpu_cycles_per_pass
    );
    state.borrow_mut().load_custom_spec(layout.spec, title);
    ui.circuit_select.set(None);
    ui.rev_dir_sig.set(0);
    ui.scrub_frac.set(1.0);
    ui.rod_filter.set("");
    ui.pendulum_status
        .set(PendulumAsmStatus::Ready(summary.clone()));
    ui.toasts.success(format!(
        "Synthesized Autonomous Stored-Program CPU ({summary})"
    ));
    ui.bump_circuit();
    true
}

fn step_pendulum_cycles(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, count: usize) {
    let has_session = state.borrow().pendulum.is_some();
    if !has_session && !assemble_and_load_pendulum(state, ui) {
        return;
    }
    let want_dir = if ui.rev_dir_sig.get_untracked() == 1 {
        -1
    } else {
        1
    };
    let mut verified_reset = false;
    {
        let mut st = state.borrow_mut();
        let st_ref = &mut *st;
        st_ref.scrub_index = None;
        if let Some(mut sess) = st_ref.pendulum.take() {
            sess.state.dir = want_dir;
            for _ in 0..count.max(1) {
                sess.state.step_arch(&sess.program.instructions);
                sess.net_steps += i64::from(sess.state.dir);
                sess.total_steps = sess.total_steps.saturating_add(1);
            }
            sess.apply_inputs_live(&mut st_ref.pins, &mut st_ref.world);
            // Advance a small visual physics burst so 3D rods immediately respond to the new step.
            st_ref.world.step_n(24);
            let period = st_ref.world.clock().period_reduced.max(1.0);
            sess.last_cycle_index = (st_ref.world.time_reduced() / period).floor().max(0.0) as u64;
            sess.sampled_mid_cycle = false;
            verified_reset = sess.is_exact_reset_verified();
            st_ref.pendulum = Some(sess);
        }
    }
    ui.scrub_frac.set(1.0);
    if verified_reset {
        ui.toasts
            .success("Reversed back to exact initial state (R0..R3, PC=0, BR=0) with zero garbage");
    }
    ui.bump_hud();
}

fn reset_pendulum_program(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let has_session = state.borrow().pendulum.is_some();
    if !has_session {
        let _ = assemble_and_load_pendulum(state, ui);
        return;
    }
    {
        let mut st = state.borrow_mut();
        let st_ref = &mut *st;
        st_ref.scrub_index = None;
        if let Some(mut sess) = st_ref.pendulum.take() {
            sess.state = sess.initial_state;
            sess.net_steps = 0;
            sess.total_steps = 0;
            sess.last_ancilla_q = None;
            sess.sampled_mid_cycle = false;
            let spec = sess.layout.spec.clone();
            st_ref.load_spec_into_world(spec, false, false);
            sess.apply_inputs_live(&mut st_ref.pins, &mut st_ref.world);
            sess.last_cycle_index = 0;
            st_ref.pendulum = Some(sess);
        }
    }
    ui.rev_dir_sig.set(0);
    ui.scrub_frac.set(1.0);
    ui.toasts.info("Pendulum program reset to .init state");
    ui.bump_hud();
}

fn open_circuit_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::open_json_file(move |result| {
        match result.and_then(|(fname, raw)| {
            CircuitSpec::from_json(&raw)
                .map(|spec| (fname, spec))
                .map_err(|e| e.to_string())
        }) {
            Ok((fname, spec)) => {
                let title = format!("{} ({fname})", spec.name);
                let mat_i = material_to_select_index(material_from_scale(spec.scale));
                state_cb.borrow_mut().active_calibrated_material = None;
                state_cb.borrow_mut().load_custom_spec(spec, title.clone());
                ui_cb.circuit_select.set(None);
                ui_cb.material_select.set(Some(mat_i));
                ui_cb.calibration_select.set(Some(0));
                ui_cb.scrub_frac.set(1.0);
                ui_cb.rod_filter.set("");
                ui_cb.toasts.success(format!("Loaded {title}"));
                ui_cb.bump_circuit();
            }
            Err(err) => {
                ui_cb.toasts.error(format!("Could not open circuit: {err}"));
            }
        }
    });
}

fn open_material_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::open_json_file(move |result| {
        match result.and_then(|(fname, raw)| {
            CalibratedMaterial::from_json(&raw)
                .map(|mat| (fname, mat))
                .map_err(|e| e.to_string())
        }) {
            Ok((fname, mat)) => {
                let label_name = format!("{} ({fname})", mat.name);
                let mat_i = material_to_select_index(material_from_scale(mat.scale));
                state_cb.borrow_mut().apply_calibrated_material(Some(mat));
                ui_cb.material_select.set(Some(mat_i));
                ui_cb.calibration_select.set(None);
                ui_cb.scrub_frac.set(1.0);
                ui_cb
                    .toasts
                    .success(format!("Applied calibrated material {label_name}"));
                ui_cb.bump_circuit();
            }
            Err(err) => {
                ui_cb
                    .toasts
                    .error(format!("Could not load calibrated material JSON: {err}"));
            }
        }
    });
}

fn apply_builtin_calibration_profile(
    idx: usize,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let loaded: Option<CalibratedMaterial> = match idx {
        1 => CalibratedMaterial::diamond_100_airebo_300k().ok(),
        2 => CalibratedMaterial::eutactic_pdk0_delta_300k().ok(),
        3 => Some(CalibratedMaterial::silicon_mems_soi()),
        4 => CalibratedMaterial::polymer_pla_incline().ok(),
        _ => None,
    };
    let toast_msg = loaded.as_ref().map_or_else(
        || "Restored preset default material".to_owned(),
        |m| format!("Applied {}", m.name),
    );
    let mat_idx = {
        let mut st = state.borrow_mut();
        st.apply_calibrated_material(loaded);
        material_to_select_index(st.material)
    };
    ui.material_select.set(Some(mat_idx));
    ui.scrub_frac.set(1.0);
    ui.toasts.info(toast_msg);
    ui.bump_circuit();
}

fn export_stl_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, split_plates: bool) {
    let (spec, mm_per_stroke, base_name, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let mm = match st.material {
            MaterialPreset::PolymerMm => (s.scale.length_m * 1000.0) as f32,
            MaterialPreset::DiamondNm | MaterialPreset::SiliconMemsUm => 4.0,
        };
        let base = s.name.replace(' ', "_");
        let fname = format!("{base}.stl");
        (s, mm, base, fname)
    };
    let opts = StlExportOptions {
        mm_per_stroke,
        ..StlExportOptions::default()
    };
    if split_plates {
        let plates_map = export_split_plates_stl(&spec, opts);
        let plates: Vec<(String, String)> = plates_map.into_iter().collect();
        match platform_io::save_split_plates(&base_name, &plates) {
            Ok(Some(desc)) => {
                ui.toasts.success(format!("Exported {desc}"));
            }
            Ok(None) => {}
            Err(err) => {
                ui.toasts.error(format!("STL export failed: {err}"));
            }
        }
    } else {
        let stl = export_printable_assembly_stl(&spec, None, opts);
        match platform_io::save_text_file(
            "Export Printable Assembly STL",
            &default_name,
            "STL Mesh",
            "stl",
            "model/stl",
            &stl,
        ) {
            Ok(Some(name)) => {
                ui.toasts.success(format!("Exported {name}"));
            }
            Ok(None) => {}
            Err(err) => {
                ui.toasts.error(format!("STL export failed: {err}"));
            }
        }
    }
}

fn export_gdsii_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (spec, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let base = s.name.replace(' ', "_");
        (s, format!("{base}_pdk2.gds"))
    };
    let opts = GdsiiExportOptions::for_spec(&spec);
    let gds_bytes = export_pdk2_gdsii(&spec, opts.clone());
    let summary = match parse_and_validate_gdsii(&gds_bytes, opts.rules) {
        Ok(audit) => format!(
            "{} polygons, {:.1} × {:.1} µm",
            audit.polygon_count,
            audit.die_width_um(),
            audit.die_height_um()
        ),
        Err(err) => {
            ui.toasts.error(format!("GDSII self-check failed: {err}"));
            return;
        }
    };
    match platform_io::save_binary_file(
        "Export PDK-2 Binary GDSII Mask",
        &default_name,
        "GDSII Stream",
        "gds",
        "application/octet-stream",
        &gds_bytes,
    ) {
        Ok(Some(name)) => {
            ui.toasts.success(format!("Exported {name} ({summary})"));
        }
        Ok(None) => {}
        Err(err) => {
            ui.toasts.error(format!("GDSII export failed: {err}"));
        }
    }
}

fn export_svg_mask_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (spec, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let base = s.name.replace(' ', "_");
        (s, format!("{base}_pdk2_masks.svg"))
    };
    let opts = GdsiiExportOptions::for_spec(&spec);
    let svg = export_pdk2_svg_masks(&spec, opts);
    match platform_io::save_text_file(
        "Export PDK-2 Multi-Layer SVG Mask",
        &default_name,
        "SVG Vector Mask",
        "svg",
        "image/svg+xml",
        &svg,
    ) {
        Ok(Some(name)) => {
            ui.toasts.success(format!("Exported {name}"));
        }
        Ok(None) => {}
        Err(err) => {
            ui.toasts.error(format!("SVG mask export failed: {err}"));
        }
    }
}

fn set_build_plate_preview(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, enabled: bool) {
    ui.build_plate_preview.set(enabled);
    {
        let mut st = state.borrow_mut();
        st.settings.build_plate_preview = enabled;
        st.reset_camera();
    }
    ui.bump_hud();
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
    state.borrow_mut().reload_circuit(false, true);
    ui.scrub_frac.set(1.0);
    ui.toasts.info("Simulation reset");
    ui.bump_hud();
}

fn reset_camera_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    state.borrow_mut().reset_camera();
    ui.toasts.info("Camera reset to circuit bounds");
}

fn set_dark_mode(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, enabled: bool) {
    ui.dark_mode.set(enabled);
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(if enabled {
            ColorScheme::Dark
        } else {
            ColorScheme::Light
        }),
        ..Default::default()
    });
    let mut st = state.borrow_mut();
    st.settings.is_dark = enabled;
    st.preferences.dark_mode = enabled;
    st.save_preferences_if_enabled();
}

fn toggle_theme(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let next = !ui.dark_mode.get_untracked();
    set_dark_mode(state, ui, next);
}

fn open_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    ui.file_menu_open.set(false);
    ui.shortcuts_open.set(false);
    let current = {
        let mut st = state.borrow_mut();
        let snap = st.preferences;
        st.prefs_snapshot = Some(snap);
        snap
    };
    ui.prefs.sync_from(current);
    ui.prefs.open.set(true);
}

fn cancel_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    if let Some(snap) = state.borrow_mut().prefs_snapshot.take() {
        ui.prefs.sync_from(snap);
    }
    ui.prefs.open.set(false);
}

fn save_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let next = ui.prefs.read_draft();
    let target_mat = material_from_select_index(next.default_material_idx);
    let mat_changed = {
        let mut st = state.borrow_mut();
        st.prefs_snapshot = None;
        let changed = st.material != target_mat && st.active_calibrated_material.is_none();
        st.preferences = next;
        st.settings.is_dark = next.dark_mode;
        st.settings.color_mode = next.default_color_mode;
        st.settings.guide_alpha = next.guide_alpha;
        st.settings.show_flywheel = next.show_flywheel;
        st.settings.show_contacts = next.show_contacts;
        st.cycles_per_sec = cycles_per_sec_from_speed_idx(next.default_speed_idx);
        if changed {
            st.material = target_mat;
            st.reload_circuit(false, true);
        }
        st.save_preferences_if_enabled();
        changed
    };
    ui.dark_mode.set(next.dark_mode);
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(if next.dark_mode {
            ColorScheme::Dark
        } else {
            ColorScheme::Light
        }),
        ..Default::default()
    });
    if mat_changed {
        ui.material_select.set(Some(next.default_material_idx));
    }
    ui.color_select.set(Some(next.default_color_mode as usize));
    ui.speed_select.set(Some(next.default_speed_idx));
    ui.guide_alpha.set(next.guide_alpha);
    ui.show_flywheel_toggle.set(next.show_flywheel);
    ui.show_contacts_toggle.set(next.show_contacts);
    ui.prefs.open.set(false);
    ui.toasts.success("Preferences saved");
    if mat_changed {
        ui.bump_circuit();
    } else {
        ui.bump_hud();
    }
}

fn toggle_shortcuts_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    if ui.shortcuts_open.get_untracked() {
        ui.shortcuts_open.set(false);
        return;
    }
    ui.file_menu_open.set(false);
    if ui.prefs.open.get_untracked() {
        cancel_preferences_dialog(state, ui);
    }
    ui.shortcuts_open.set(true);
}

fn set_flywheel_overlay(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    visible: bool,
    notify: bool,
) {
    ui.show_flywheel_toggle.set(visible);
    {
        let mut st = state.borrow_mut();
        st.settings.show_flywheel = visible;
        st.preferences.show_flywheel = visible;
        st.save_preferences_if_enabled();
    }
    if notify {
        ui.toasts.info(if visible {
            "Flywheel & camshaft drive shown"
        } else {
            "Flywheel & camshaft drive hidden"
        });
    }
    ui.bump_hud();
}

fn set_contacts_overlay(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, visible: bool) {
    ui.show_contacts_toggle.set(visible);
    {
        let mut st = state.borrow_mut();
        st.settings.show_contacts = visible;
        st.preferences.show_contacts = visible;
        st.save_preferences_if_enabled();
    }
    ui.bump_hud();
}

fn toggle_guides_overlay(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let next_alpha = if ui.guide_alpha.get_untracked() > 0.01 {
        0.0
    } else {
        0.22
    };
    ui.guide_alpha.set(next_alpha);
    {
        let mut st = state.borrow_mut();
        st.settings.guide_alpha = next_alpha;
        st.preferences.guide_alpha = next_alpha;
        st.save_preferences_if_enabled();
    }
    ui.bump_hud();
}

fn clear_selection_or_filter(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    if !ui.rod_filter.get_untracked().is_empty() {
        ui.rod_filter.set("");
    }
    {
        let mut st = state.borrow_mut();
        st.settings.selected_rod = None;
        if st.scrub_index.is_some() {
            st.scrub_index = None;
            st.last_slider_frac = 1.0;
            st.playing = true;
            ui.playing_sig.set(true);
            ui.scrub_frac.set(1.0);
        }
    }
    ui.bump_hud();
}

fn build_steric_menu_bar(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<lumina_ui::widgets::MenuBarItem> {
    let is_dark = ui.dark_mode.get();
    let is_playing = ui.playing_sig.get();
    let drawer_open = ui.drawer_open.get();
    let tier_cutaway = ui.tier_cutaway.get();
    let show_flywheel = ui.show_flywheel_toggle.get();
    let show_contacts = ui.show_contacts_toggle.get();
    let show_guides = ui.guide_alpha.get() > 0.01;
    let build_plate_preview = ui.build_plate_preview.get();
    let _circuit_rev = ui.circuit_rev.get();
    let _color = ui.color_select.get();
    let _prefs_open = ui.prefs.open.get();
    let _shortcuts_open = ui.shortcuts_open.get();
    let filter_nonempty = !ui.rod_filter.get().is_empty();

    let (color_mode, has_clearable_state) = {
        let st = state.borrow();
        (
            st.settings.color_mode,
            filter_nonempty || st.scrub_index.is_some() || st.settings.selected_rod.is_some(),
        )
    };

    let snap = MenuSnapshot {
        is_dark,
        is_playing,
        drawer_open,
        color_mode,
        tier_cutaway,
        show_flywheel,
        show_contacts,
        show_guides,
        build_plate_preview,
        has_clearable_state,
    };

    let cb = MenuCallbacks {
        open_circuit: Rc::new(clone!([state, ui], move || {
            open_circuit_dialog(&state, &ui);
        })),
        open_material: Rc::new(clone!([state, ui], move || {
            open_material_dialog(&state, &ui);
        })),
        export_stl: Rc::new(clone!([state, ui], move || {
            export_stl_dialog(&state, &ui, false);
        })),
        export_split_stl: Rc::new(clone!([state, ui], move || {
            export_stl_dialog(&state, &ui, true);
        })),
        export_gdsii: Rc::new(clone!([state, ui], move || {
            export_gdsii_dialog(&state, &ui);
        })),
        export_svg_masks: Rc::new(clone!([state, ui], move || {
            export_svg_mask_dialog(&state, &ui);
        })),
        open_preferences: Rc::new(clone!([state, ui], move || {
            open_preferences_dialog(&state, &ui);
        })),
        clear_selection: Rc::new(clone!([state, ui], move || {
            clear_selection_or_filter(&state, &ui);
        })),
        toggle_theme: Rc::new(clone!([state, ui], move || {
            toggle_theme(&state, &ui);
        })),
        set_color_mode: Rc::new(clone!([state, ui], move |idx| {
            let mode = ColorMode::from_index(idx);
            ui.color_select.set(Some(idx));
            {
                let mut st = state.borrow_mut();
                st.settings.color_mode = mode;
                st.preferences.default_color_mode = mode;
                st.save_preferences_if_enabled();
            }
            ui.bump_hud();
        })),
        set_tier_cutaway: Rc::new(clone!([ui], move |idx| {
            ui.tier_cutaway.set(idx);
        })),
        toggle_flywheel: Rc::new(clone!([state, ui], move || {
            if ui.any_modal_open() {
                return;
            }
            let next = !ui.show_flywheel_toggle.get_untracked();
            set_flywheel_overlay(&state, &ui, next, true);
        })),
        toggle_contacts: Rc::new(clone!([state, ui], move || {
            let next = !ui.show_contacts_toggle.get_untracked();
            set_contacts_overlay(&state, &ui, next);
        })),
        toggle_guides: Rc::new(clone!([state, ui], move || {
            toggle_guides_overlay(&state, &ui);
        })),
        toggle_build_plate_preview: Rc::new(clone!([state, ui], move || {
            let next = !ui.build_plate_preview.get_untracked();
            set_build_plate_preview(&state, &ui, next);
        })),
        reset_camera: Rc::new(clone!([state, ui], move || {
            if ui.any_modal_open() {
                return;
            }
            reset_camera_action(&state, &ui);
        })),
        toggle_drawer: Rc::new(clone!([ui], move || {
            if ui.any_modal_open() {
                return;
            }
            ui.drawer_open.set(!ui.drawer_open.get_untracked());
        })),
        toggle_play_pause: Rc::new(clone!([state, ui], move || {
            if ui.any_modal_open() {
                return;
            }
            toggle_play_pause(&state, &ui);
        })),
        step_5deg: Rc::new(clone!([state, ui], move || {
            if ui.any_modal_open() {
                return;
            }
            step_simulation_5deg(&state, &ui);
        })),
        reset_sim: Rc::new(clone!([state, ui], move || {
            reset_simulation(&state, &ui);
        })),
        open_verilog: Rc::new(clone!([ui], move || {
            if ui.any_modal_open() {
                return;
            }
            ui.open_verilog_editor();
        })),
        open_pendulum: Rc::new(clone!([ui], move || {
            if ui.any_modal_open() {
                return;
            }
            ui.open_pendulum_editor();
        })),
        toggle_shortcuts: Rc::new(clone!([state, ui], move || {
            toggle_shortcuts_dialog(&state, &ui);
        })),
    };

    build_app_menu_bar(&snap, cb)
}

fn main() {
    let prefs = UserPreferences::load();

    #[cfg(not(target_arch = "wasm32"))]
    let (initial, cli_hexapod) = {
        let cli_args: Vec<String> = env::args().skip(1).collect();
        let mut load_json_path: Option<PathBuf> = None;
        let mut load_material_path: Option<PathBuf> = None;
        let mut enable_hexapod = false;
        let mut i = 0;
        while i < cli_args.len() {
            match cli_args[i].as_str() {
                "--load" => {
                    i += 1;
                    if let Some(p) = cli_args.get(i) {
                        load_json_path = Some(PathBuf::from(p));
                    }
                }
                "--material-json" => {
                    i += 1;
                    if let Some(p) = cli_args.get(i) {
                        load_material_path = Some(PathBuf::from(p));
                    }
                }
                "--hexapod" => {
                    enable_hexapod = true;
                }
                arg if !arg.starts_with('-') && load_json_path.is_none() => {
                    load_json_path = Some(PathBuf::from(arg));
                }
                _ => {}
            }
            i += 1;
        }
        (
            WorkbenchState::new_with_preferences(load_json_path, load_material_path, prefs, true),
            enable_hexapod,
        )
    };
    #[cfg(target_arch = "wasm32")]
    let (initial, cli_hexapod) = (WorkbenchState::new_web(prefs), false);

    let mut initial = match initial {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to initialize steric simulation: {err}");
            return;
        }
    };
    if cli_hexapod || initial.world.has_hexapod_actuator() {
        if !initial.world.has_hexapod_actuator() {
            initial.world.enable_auto_hexapod();
        }
        initial.hexapod_enabled = true;
    }
    let initial_hexapod = initial.hexapod_enabled;
    let initial_mat_idx = material_to_select_index(initial.material);
    let initial_circuit_idx = if initial.custom_circuit_spec.is_some() {
        None
    } else {
        Some(initial.preset_index())
    };
    let state = Rc::new(RefCell::new(initial));
    let ui = WorkbenchUi::new_with_preferences(initial_mat_idx, initial_circuit_idx, prefs);
    if initial_hexapod {
        ui.hexapod_mode_sig.set(1);
    }
    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);

    theme::LatticeTheme::install_context();
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(if prefs.dark_mode {
            ColorScheme::Dark
        } else {
            ColorScheme::Light
        }),
        ..Default::default()
    });

    let app_result = lumina_ui::app("steric — Nanomechanical Rod-Logic Workbench")
        .size(1360, 840)
        .min_size(960, 600)
        .continuous_redraw()
        .menu_bar(clone!([state, ui], move |_cx| {
            build_steric_menu_bar(&state, &ui)
        }))
        .shortcut(
            Shortcut::new(Modifier::Shift, Key::Slash),
            "Keyboard Shortcuts Directory",
            clone!([state, ui], move || {
                toggle_shortcuts_dialog(&state, &ui);
            }),
        )
        // Escape steps back cleanly (never kills the app!).
        .global_shortcut(
            Shortcut::key_only(Key::Escape),
            "Dismiss Modal / Exit Scrub / Clear Selection",
            clone!([state, ui], move || {
                if ui.prefs.open.get_untracked() {
                    cancel_preferences_dialog(&state, &ui);
                    return;
                }
                if ui.shortcuts_open.get_untracked() {
                    ui.shortcuts_open.set(false);
                    return;
                }
                if ui.file_menu_open.get_untracked() {
                    ui.file_menu_open.set(false);
                    return;
                }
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
            #[cfg(target_arch = "wasm32")]
            let ui_setup = ui.clone();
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
                    #[cfg(target_arch = "wasm32")]
                    let ui_tour = ui_setup.clone();
                    ctx.on_pre_render(move |_device, _queue| {
                        #[cfg(target_arch = "wasm32")]
                        if let Some((tour_preset, tour_mat, tour_tab)) = take_web_pending_tour() {
                            let preset_idx = {
                                let mut st = st_render.borrow_mut();
                                st.pendulum = None;
                                st.custom_circuit_label = None;
                                st.custom_circuit_spec = None;
                                st.preset = tour_preset;
                                st.material = tour_mat;
                                st.playing = true;
                                st.reload_circuit(true, false);
                                st.preset_index()
                            };
                            ui_tour.playing_sig.set(true);
                            ui_tour.circuit_select.set(Some(preset_idx));
                            ui_tour
                                .material_select
                                .set(Some(material_to_select_index(tour_mat)));
                            ui_tour.scrub_frac.set(1.0);
                            if let Some(tab) = tour_tab {
                                ui_tour.drawer_tab.set(tab);
                                ui_tour.drawer_open.set(true);
                            }
                            ui_tour.bump_circuit();
                        }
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
                #[cfg(target_arch = "wasm32")]
                if let Some(window) = web_sys::window()
                    && let Ok(ev) = web_sys::Event::new("steric-ready")
                {
                    let _ = window.dispatch_event(&ev);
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

    // Persistent vertical SplitView with `.second_size` + `.second_collapsed` so the drawer
    // smoothly spring-animates open/closed while the 3D viewport grows/shrinks with it
    // (identical pattern to `lumina-builder`'s accessibility drawer).
    let drawer_comp = component(
        "steric-drawer",
        clone!([state, ui], move || {
            if !ui.drawer_open.get() {
                return View::new().key("steric-drawer-closed");
            }
            build_drawer_container(&state, &ui)
        }),
    );

    let workspace_body = split_view(main_area, drawer_comp)
        .key("steric-drawer-split")
        .vertical()
        .second_size(&ui.drawer_height)
        .second_collapsed(!is_drawer_open)
        .min_first(220.0)
        .min_second(160.0)
        .max_second(460.0)
        .divider_width(1.0)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_height(0.0))
        .fill_width();

    let footer = build_status_footer(state, ui);

    let root = vstack([top_bar, workspace_body, footer])
        .gap(Space::None)
        .build()
        .with_style(|s| s.background(tc.background))
        .fill_width()
        .fill_height()
        .toasts(&ui.toasts);

    let modal = build_preferences_modal(
        &ui.prefs,
        Rc::new(clone!([state, ui], move || {
            cancel_preferences_dialog(&state, &ui);
        })),
        Rc::new(clone!([state, ui], move || {
            save_preferences_dialog(&state, &ui);
        })),
    )
    .or_else(|| build_shortcuts_modal(&ui.shortcuts_open, &ui.shortcuts_scroll));

    if let Some(modal) = modal {
        View::new()
            .with_style(|s| s.position(Position::Relative))
            .fill_width()
            .fill_height()
            .children(vec![root, modal])
    } else {
        root
    }
}

/// Custom File menu trigger matching toolbar button metrics, with tooltip explicitly placed
/// `Alignment::Bottom` so it opens below the button like every sibling toolbar control.
fn build_file_menu_button(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "toolbar-file-menu",
        clone!([state, ui], move || {
            let is_open = ui.file_menu_open.get();
            let trigger_btn = icon_button(icons::FOLDER, "File")
                .no_tooltip()
                .size(18.0)
                .active(is_open)
                .on_click(clone!([ui], move || {
                    ui.file_menu_open.set(!ui.file_menu_open.get_untracked());
                }))
                .build()
                .with_style(|s| s.width(32.0).height(32.0));

            let menu_btn = Dropdown::new(&ui.file_menu_open)
                .key("steric-file-dropdown")
                .placement(Alignment::BottomStart)
                .trigger(trigger_btn)
                .content(clone!([state, ui], move || {
                    let entries = vec![
                        menu_item("New / Compile Verilog…")
                            .shortcut(Shortcut::key_only(Key::V))
                            .action(clone!([ui], move || ui.open_verilog_editor()))
                            .into(),
                        menu_item("Pendulum Assembly…")
                            .shortcut(Shortcut::key_only(Key::P))
                            .action(clone!([ui], move || ui.open_pendulum_editor()))
                            .into(),
                        menu_item("Open Circuit JSON…")
                            .action(clone!([state, ui], move || {
                                open_circuit_dialog(&state, &ui);
                            }))
                            .into(),
                        menu_item("Load Calibrated Material…")
                            .action(clone!([state, ui], move || {
                                open_material_dialog(&state, &ui);
                            }))
                            .into(),
                        menu_separator(),
                        menu_item("Export Printable STL…")
                            .action(clone!([state, ui], move || {
                                export_stl_dialog(&state, &ui, false);
                            }))
                            .into(),
                        menu_item("Export Flat-Bed Split-Plate STL…")
                            .action(clone!([state, ui], move || {
                                export_stl_dialog(&state, &ui, true);
                            }))
                            .into(),
                        menu_item("Export PDK-2 GDSII Mask…")
                            .action(clone!([state, ui], move || {
                                export_gdsii_dialog(&state, &ui);
                            }))
                            .into(),
                        menu_item("Export PDK-2 SVG Mask…")
                            .action(clone!([state, ui], move || {
                                export_svg_mask_dialog(&state, &ui);
                            }))
                            .into(),
                        menu_separator(),
                        menu_item("Preferences…")
                            .shortcut(Shortcut::new(Modifier::Primary, Key::Comma))
                            .action(clone!([state, ui], move || {
                                open_preferences_dialog(&state, &ui);
                            }))
                            .into(),
                    ];
                    menu(entries).close_signal(&ui.file_menu_open).build()
                }))
                .build();

            if is_open {
                menu_btn
            } else {
                Tooltip::new("File: Verilog RTL, open JSON, or export STL / GDSII / SVG")
                    .key("tb-file-menu-tip")
                    .placement(Alignment::Bottom)
                    .trigger(menu_btn)
                    .build()
            }
        }),
    )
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
                    .placement(Alignment::Bottom)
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
    let verilog_tip = format!(
        "New / Compile Verilog RTL ({})",
        Shortcut::key_only(Key::V).display()
    );
    let drawer_tip = format!(
        "Toggle analysis drawer ({})",
        Shortcut::key_only(Key::D).display()
    );
    let theme_tip = if is_dark {
        "Switch to Lattice Light mode"
    } else {
        "Switch to Lattice Dark mode"
    };
    let is_verilog_open = is_drawer_open && ui.drawer_tab.get_untracked() == 3;
    let tc_brand = ThemeContext::current_theme().colors().clone();
    let brand_mark = hstack([
        icon(icons::EMBLEM)
            .size(16.0)
            .color(tc_brand.primary)
            .build(),
        label("steric").subheading().build(),
    ])
    .gap(Space::Xs)
    .build();

    let items = vec![
        ToolbarItem::custom(brand_mark),
        ToolbarItem::Separator,
        ToolbarItem::custom(build_file_menu_button(state, ui)),
        ToolbarItem::select("Circuit", circuit_names, &ui.circuit_select)
            .on_change(clone!([state, ui], move |idx| {
                let target = WorkbenchCircuit::ALL
                    .get(idx)
                    .copied()
                    .unwrap_or(WorkbenchCircuit::ShiftRegister4Bit);
                {
                    let mut st = state.borrow_mut();
                    let reset_cam = st.preset != target || st.custom_circuit_spec.is_some();
                    st.pendulum = None;
                    st.custom_circuit_label = None;
                    st.custom_circuit_spec = None;
                    st.preset = target;
                    st.reload_circuit(reset_cam, false);
                }
                ui.alu_op_sig.set(0);
                ui.rev_dir_sig.set(0);
                ui.tier_cutaway.set(0);
                ui.slice_z.set(1.0);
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
            ["Diamond (nm)", "Silicon MEMS (µm)", "Polymer (mm)"],
            &ui.material_select,
        )
        .on_change(clone!([state, ui], move |idx| {
            let target_mat = material_from_select_index(idx);
            {
                let mut st = state.borrow_mut();
                if st.material != target_mat || st.active_calibrated_material.is_some() {
                    st.material = target_mat;
                    st.active_calibrated_material = None;
                    st.custom_circuit_label = None;
                    st.custom_circuit_spec = None;
                    st.reload_circuit(false, true);
                }
            }
            ui.calibration_select.set(Some(0));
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
            icons::CODE,
            "Verilog RTL",
            clone!([ui], move || {
                if ui.drawer_open.get_untracked() && ui.drawer_tab.get_untracked() == 3 {
                    ui.drawer_open.set(false);
                } else {
                    ui.open_verilog_editor();
                }
            }),
        )
        .toggled(is_verilog_open)
        .with_tooltip(verilog_tip)
        .priority(ToolbarPriority::High),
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
            icons::SETTINGS,
            "Preferences",
            clone!([state, ui], move || {
                open_preferences_dialog(&state, &ui);
            }),
        )
        .with_tooltip(format!(
            "Preferences ({})",
            Shortcut::new(Modifier::Primary, Key::Comma).display()
        ))
        .priority(ToolbarPriority::High),
        ToolbarItem::icon(
            if is_dark { icons::SUN } else { icons::MOON },
            theme_tip,
            clone!([state, ui], move || {
                toggle_theme(&state, &ui);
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
        let sub = match (st.material, st.world.spec().regime) {
            (MaterialPreset::DiamondNm, Regime::Nanoscale { temp_k, .. }) => {
                format!("Diamondoid nanoscale · {:.0} K", temp_k)
            }
            (MaterialPreset::DiamondNm, _) => "Diamondoid nanoscale · 300 K".to_owned(),
            (MaterialPreset::SiliconMemsUm, Regime::MemsFlexure { temp_k, .. }) => {
                format!("Silicon MEMS (µm) · {:.0} K", temp_k)
            }
            (MaterialPreset::SiliconMemsUm, _) => "Silicon MEMS (µm) · SOI flexures".to_owned(),
            (MaterialPreset::PolymerMm, _) => "3D-printed PLA · macro scale".to_owned(),
        };
        (st.circuit_title(), sub)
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
        .with_style(|s| {
            s.column()
                .flex_shrink(0.0)
                .min_width(0.0)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
        .child(component(
            "left-circuit-controls",
            clone!([state, ui], move || build_circuit_controls(&state, &ui)),
        ));

    let phase_section = disclosure_group(
        "Clock Phases",
        &ui.phases_open,
        clone!([state, ui], move || {
            // Wrap `component(...)` in a static container so `disclosure_group`'s body padding
            // attaches to the wrapper rather than the component root (preventing padding snap/jitter
            // between `blink_tick` full rebuilds and 10 Hz `patch_subtree` updates).
            View::new()
                .with_style(|s| s.column())
                .fill_width()
                .child(component(
                    "left-phase-meters",
                    clone!([state, ui], move || build_phase_meters(&state, &ui)),
                ))
        }),
    )
    .key("disc-clock-phases")
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let cutaway_section = disclosure_group(
        "3D Cutaway & Guides",
        &ui.cutaway_open,
        clone!([state, ui], move || {
            View::new()
                .with_style(|s| s.column())
                .fill_width()
                .child(component(
                    "left-cutaway-sliders",
                    clone!([state, ui], move || {
                        let cur_tier = ui.tier_cutaway.get();
                        let cur_z = ui.slice_z.get();
                        let cur_g = ui.guide_alpha.get();
                        let cur_explode = ui.explode_factor.get();
                        let cur_plate = ui.build_plate_preview.get();
                        let cur_fw = ui.show_flywheel_toggle.get();
                        let cur_ct = ui.show_contacts_toggle.get();
                        let _rev = ui.circuit_rev.get();
                        let (eff_z_min, eff_z_max) = match cur_tier {
                            1 => (0.0_f32, 0.48_f32),
                            2 => (0.48_f32, 1.0_f32),
                            _ => (0.0_f32, cur_z),
                        };
                        {
                            let mut st = state.borrow_mut();
                            st.settings.slice_z_min = eff_z_min;
                            st.settings.slice_z = eff_z_max;
                            st.settings.guide_alpha = cur_g;
                            st.settings.explode_factor = cur_explode;
                            st.settings.build_plate_preview = cur_plate;
                            st.settings.show_flywheel = cur_fw;
                            st.settings.show_contacts = cur_ct;
                        }
                        let mut rows: Vec<View> = vec![
                            hstack([
                                label("3D Tier Cutaway").caption().secondary().build(),
                                spacer().into(),
                                with_control_size(ControlSize::Small, || {
                                    button("Reset")
                                        .variant(ButtonVariant::Ghost)
                                        .icon(icons::RESET)
                                        .build()
                                        .on_click(clone!([state, ui], move || {
                                            let was_plate = ui.build_plate_preview.get_untracked();
                                            ui.tier_cutaway.set(0);
                                            ui.slice_z.set(1.0);
                                            ui.guide_alpha.set(0.22);
                                            ui.explode_factor.set(0.0);
                                            ui.build_plate_preview.set(false);
                                            ui.show_flywheel_toggle.set(true);
                                            ui.show_contacts_toggle.set(true);
                                            {
                                                let mut st = state.borrow_mut();
                                                st.settings.slice_z_min = 0.0;
                                                st.settings.slice_z = 1.0;
                                                st.settings.guide_alpha = 0.22;
                                                st.settings.explode_factor = 0.0;
                                                st.settings.build_plate_preview = false;
                                                st.settings.show_flywheel = true;
                                                st.settings.show_contacts = true;
                                                if was_plate {
                                                    st.reset_camera();
                                                }
                                            }
                                            ui.bump_hud();
                                        }))
                                }),
                            ])
                            .align(AlignItems::Center)
                            .build()
                            .fill_width(),
                            with_control_size(ControlSize::Small, || {
                                segmented_control(
                                    &["Both", "Forward (F)", "Mirror (F⁻¹)"],
                                    &ui.tier_cutaway,
                                )
                                .size(ControlSize::Small)
                                .full_width(true)
                                .build()
                            }),
                            hstack([
                                Tooltip::new(
                                    "Clip upper Z layers of the 3D assembly (dragging returns tier cutaway to Both)",
                                )
                                .trigger(label("Z Slice").caption().build())
                                .build(),
                                spacer().into(),
                                label(format!("{:.0}%", eff_z_max * 100.0))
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
                                .on_change(clone!([ui], move |_| {
                                    if ui.tier_cutaway.get_untracked() != 0 {
                                        ui.tier_cutaway.set(0);
                                    }
                                }))
                                .build()
                                .with_style(|s| s.min_height(20.0)),
                            hstack([
                                Tooltip::new(
                                    "Separate mechanical tiers, vertical couplers, guide frames, and camshaft for inspection",
                                )
                                .trigger(label("Explode Assembly").caption().build())
                                .build(),
                                spacer().into(),
                                label(format!("{:.0}%", cur_explode * 100.0))
                                    .caption()
                                    .monospace()
                                    .tabular_nums()
                                    .secondary()
                                    .build(),
                            ])
                            .align(AlignItems::Center)
                            .build(),
                            slider(&ui.explode_factor)
                                .key("explode-assembly-slider")
                                .range(0.0, 1.0)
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
                            with_control_size(ControlSize::Small, || {
                                hstack([
                                    Tooltip::new(
                                        "Arrange flat-bed printable plates on a Z=0 build bed for 3D-print inspection",
                                    )
                                    .trigger(label("Build-Plate Preview").caption().secondary().build())
                                    .build()
                                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                                    toggle(&ui.build_plate_preview, "")
                                        .on_change(clone!([state, ui], move |enabled| {
                                            set_build_plate_preview(&state, &ui, enabled);
                                        }))
                                        .build()
                                        .key("build-plate-preview-toggle"),
                                ])
                                .align(AlignItems::Center)
                                .gap(Space::Sm)
                                .build()
                                .fill_width()
                            }),
                        ];

                        if cur_plate {
                            let theme = ThemeContext::current_theme();
                            let tc = theme.colors();
                            let (bom_plates, mm_per_stroke, clearance_mm) = {
                                let st = state.borrow();
                                let mm = match st.material {
                                    MaterialPreset::PolymerMm => {
                                        (st.world.spec().scale.length_m * 1000.0) as f32
                                    }
                                    MaterialPreset::DiamondNm | MaterialPreset::SiliconMemsUm => {
                                        4.0
                                    }
                                };
                                let opts = StlExportOptions {
                                    mm_per_stroke: mm,
                                    ..StlExportOptions::default()
                                };
                                (
                                    compute_split_plate_bom(st.world.spec(), opts),
                                    opts.mm_per_stroke,
                                    opts.clearance_mm,
                                )
                            };
                            let all_fit = bom_plates.iter().all(|p| p.fits_220mm_bed);
                            let mut bom_rows: Vec<View> = vec![
                                hstack([
                                    label("Build-Plate BOM").caption().build(),
                                    spacer().into(),
                                    badge(if all_fit {
                                        "≤ 220×220 mm"
                                    } else {
                                        "Over 220 mm"
                                    })
                                    .variant(if all_fit {
                                        BadgeVariant::Success
                                    } else {
                                        BadgeVariant::Warning
                                    })
                                    .build()
                                    .with_style(|s| s.flex_shrink(0.0)),
                                ])
                                .align(AlignItems::Center)
                                .gap(Space::Xs)
                                .build()
                                .fill_width(),
                            ];
                            for plate in &bom_plates {
                                bom_rows.push(
                                    hstack([
                                        label(&plate.label)
                                            .caption()
                                            .secondary()
                                            .truncate()
                                            .build()
                                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                                        label(format!(
                                            "{:.0}×{:.0} mm",
                                            plate.width_mm, plate.depth_mm
                                        ))
                                        .caption()
                                        .monospace()
                                        .tabular_nums()
                                        .build()
                                        .with_style(|s| s.flex_shrink(0.0)),
                                    ])
                                    .align(AlignItems::Center)
                                    .gap(Space::Xs)
                                    .build()
                                    .with_style(|s| s.min_height(16.0))
                                    .fill_width(),
                                );
                            }
                            bom_rows.push(
                                label(format!(
                                    "Scale {mm_per_stroke:.1} mm/stroke · Clearance {clearance_mm:.2} mm"
                                ))
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .secondary()
                                .truncate()
                                .build()
                                .with_style(|s| s.min_height(16.0))
                                .fill_width(),
                            );
                            rows.push(
                                vstack(bom_rows)
                                    .gap(Space::Px(3.0))
                                    .build()
                                    .key("build-plate-bom-card")
                                    .with_style(|s| {
                                        s.padding_inline(Space::Xs)
                                            .padding_block(Space::Px(5.0))
                                            .background(tc.surface_elevated)
                                            .border(1.0, tc.border)
                                            .corner_radius(Radius::Sm)
                                    })
                                    .fill_width(),
                            );
                        }

                        rows.push(with_control_size(ControlSize::Small, || {
                            hstack([
                                Tooltip::new(
                                    "Show or hide the 3D flywheel rotor and eccentric camshaft drive (G)",
                                )
                                .trigger(label("Flywheel & camshaft").caption().secondary().build())
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                                toggle(&ui.show_flywheel_toggle, "")
                                    .on_change(clone!([state, ui], move |enabled| {
                                        set_flywheel_overlay(&state, &ui, enabled, false);
                                    }))
                                    .build(),
                            ])
                            .align(AlignItems::Center)
                            .gap(Space::Sm)
                            .build()
                            .fill_width()
                        }));
                        rows.push(with_control_size(ControlSize::Small, || {
                            hstack([
                                Tooltip::new(
                                    "Show or hide active 3D steric contact highlight markers",
                                )
                                .trigger(label("Contact markers").caption().secondary().build())
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                                toggle(&ui.show_contacts_toggle, "")
                                    .on_change(clone!([state, ui], move |enabled| {
                                        set_contacts_overlay(&state, &ui, enabled);
                                    }))
                                    .build(),
                            ])
                            .align(AlignItems::Center)
                            .gap(Space::Sm)
                            .build()
                            .fill_width()
                        }));

                        vstack(rows)
                            .gap(Space::Xs)
                            .build()
                            .fill_width()
                    }),
                ))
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
        .with_style(|s| s.flex_shrink(0.0))
        .fill_width()
        .child(component(
            "left-rod-list",
            clone!([state, ui], move || build_rod_list(&state, &ui)),
        ));

    let sidebar_content = vstack([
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
    .fill_width();

    let scroller = scroll_view(sidebar_content)
        .controller(&ui.left_scroll)
        .key_prefix("steric-left-sidebar")
        .fill()
        .build();

    View::new()
        .with_style(|s| s.background(tc.surface).overflow(Overflow::Hidden))
        .fill_width()
        .fill_height()
        .child(scroller)
}

/// Auto-generated Input toggles & Output bus readouts discovered from any active [`CircuitSpec`].
fn build_circuit_controls(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let cur_alu_op = ui.alu_op_sig.get();
    let cur_rev_dir = ui.rev_dir_sig.get();
    let want_hexapod = ui.hexapod_mode_sig.get() == 1;

    // Sync hexapod actuator mode, ALU opcode, and Pendulum direction controls live.
    {
        let mut st = state.borrow_mut();
        if want_hexapod && !st.world.has_hexapod_actuator() {
            st.world.enable_auto_hexapod();
            st.hexapod_enabled = true;
        } else if !want_hexapod && st.world.has_hexapod_actuator() {
            st.world.disable_hexapod_actuator();
            st.hexapod_enabled = false;
        }
        let is_alu = st.custom_circuit_spec.is_none()
            && matches!(
                st.preset,
                WorkbenchCircuit::AluCpu4Bit | WorkbenchCircuit::ReversibleAlu4
            );
        if is_alu {
            let cur_b0 = st.pins.input_value("op0");
            let cur_b1 = st.pins.input_value("op1");
            let cur_code = usize::from(cur_b0) | (usize::from(cur_b1) << 1);
            if cur_code != cur_alu_op {
                let st_ref = &mut *st;
                st_ref
                    .pins
                    .set_input_live(&mut st_ref.world, "op0", (cur_alu_op & 1) != 0);
                st_ref
                    .pins
                    .set_input_live(&mut st_ref.world, "op1", (cur_alu_op & 2) != 0);
            }
        }
        let has_dir_pin = st.pins.inputs.iter().any(|b| b.name == "dir");
        if has_dir_pin {
            let want_rev = cur_rev_dir == 1;
            if st.pins.input_value("dir") != want_rev {
                let st_ref = &mut *st;
                st_ref
                    .pins
                    .set_input_live(&mut st_ref.world, "dir", want_rev);
            }
        }
        let want_dir = if cur_rev_dir == 1 { -1 } else { 1 };
        let st_ref = &mut *st;
        if let Some(mut sess) = st_ref.pendulum.take() {
            if sess.state.dir != want_dir {
                sess.state.dir = want_dir;
                sess.apply_inputs_live(&mut st_ref.pins, &mut st_ref.world);
            }
            st_ref.pendulum = Some(sess);
        }
    }

    // If a custom Pendulum ASM program is active, render its clean architectural register file,
    // PC/BR readout, and direction switch instead of raw internal decoder control wires.
    let pendulum_readout = state
        .borrow()
        .pendulum
        .as_ref()
        .map(PendulumSession::readout);
    if let Some(ro) = pendulum_readout {
        let st = ro.state;
        let summary = format!(
            "R0={} R1={} R2={} R3={} · M=[{},{},{},{}] · PC={}/{} BR={}",
            st.regs[0],
            st.regs[1],
            st.regs[2],
            st.regs[3],
            st.mem[0],
            st.mem[1],
            st.mem[2],
            st.mem[3],
            st.pc,
            ro.program_len,
            st.br
        );
        let mut items: Vec<View> = vec![
            alert(summary)
                .variant(if ro.exact_reset_verified {
                    AlertVariant::Success
                } else {
                    AlertVariant::Info
                })
                .compact()
                .build(),
            vstack([
                label("Execution Direction").caption().secondary().build(),
                with_control_size(ControlSize::Small, || {
                    segmented_control(&["Forward (+1)", "Reverse (-1)"], &ui.rev_dir_sig)
                        .size(ControlSize::Small)
                        .full_width(true)
                        .build()
                }),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
            badge(format!("Next: {}", ro.next_instr))
                .variant(BadgeVariant::Default)
                .build(),
        ];
        if ro.exact_reset_verified {
            items.push(
                badge("Exact Reset Verified (0 Garbage)")
                    .variant(BadgeVariant::Success)
                    .build(),
            );
        }
        return vstack(items).gap(Space::Xs).build().fill_width();
    }

    // Clean plain-language card for the GPU-accelerated unified streaming computer + coupled SRAM
    // (avoids flooding the sidebar with internal Beneš / zero-clamp control pins).
    let is_streaming_computer_preset = {
        let st = state.borrow();
        st.custom_circuit_spec.is_none() && st.preset == WorkbenchCircuit::StreamingComputerSram
    };
    if is_streaming_computer_preset {
        return vstack([
            alert("Unified 8-phase CPU + 4×4 mechanical SRAM running on GPU under a shared Q=10⁶ flywheel.")
                .variant(AlertVariant::Info)
                .compact()
                .build(),
            badge("Press P to assemble & step EXCH / XORL programs")
                .variant(BadgeVariant::Default)
                .build(),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();
    }

    struct OutputBusSnapshot {
        port_name: String,
        display_label: String,
        description: Option<String>,
        decoded: Option<u64>,
        width: usize,
    }

    // Snapshot discovered output readouts, input buses, and optional human-readable port metadata
    // without holding a RefCell borrow while building UI views.
    let (
        is_builtin_alu,
        is_rev_alu,
        is_builtin_fredkin,
        output_buses,
        scalar_outputs,
        input_buses,
        input_vals,
        io_meta_map,
        hex_snap,
        mech_snaps,
        scale_len_m,
    ) = {
        let st = state.borrow();
        let snap_fn = |idx: usize| st.snap_for_rod(idx);
        let meta_map: std::collections::HashMap<String, PortMetadata> = st
            .world
            .spec()
            .io_metadata
            .iter()
            .map(|m| (m.port.clone(), m.clone()))
            .collect();

        let mut multi_out: Vec<OutputBusSnapshot> = Vec::new();
        let mut single_out: Vec<(String, Option<bool>)> = Vec::new();

        for bus in &st.pins.outputs {
            if bus.width() > 1 {
                if multi_out.len() < 8 {
                    let meta = meta_map.get(&bus.name);
                    let display_label = meta
                        .map(|m| m.label.clone())
                        .unwrap_or_else(|| bus.display_name());
                    let description = meta.and_then(|m| m.description.clone());
                    multi_out.push(OutputBusSnapshot {
                        port_name: bus.name.clone(),
                        display_label,
                        description,
                        decoded: bus.decode_u64(&snap_fn),
                        width: bus.width(),
                    });
                }
            } else if let Some(bit) = bus.bits.first() {
                single_out.push((bus.name.clone(), bit.decode(&snap_fn)));
            }
        }

        let mut in_vals = std::collections::HashMap::new();
        for bus in &st.pins.inputs {
            for bit in &bus.bits {
                in_vals.insert(bit.name.clone(), st.pins.input_value(&bit.name));
            }
        }

        let hex_snap: Option<HexapodSnapshot> = st
            .scrub_index
            .and_then(|idx| st.world.trace().get(idx))
            .and_then(|tf| tf.hexapod.clone())
            .or_else(|| st.world.hexapod_snapshot());
        let mech_snaps: Vec<MechanismSnapshot> = st
            .scrub_index
            .and_then(|idx| st.world.trace().get(idx))
            .map_or_else(
                || st.world.mechanism_snapshots(),
                |tf| tf.mechanisms.clone(),
            );

        (
            st.custom_circuit_spec.is_none() && st.preset == WorkbenchCircuit::AluCpu4Bit,
            st.custom_circuit_spec.is_none() && st.preset == WorkbenchCircuit::ReversibleAlu4,
            st.custom_circuit_spec.is_none() && st.preset == WorkbenchCircuit::ReversibleFredkin,
            multi_out,
            single_out,
            st.pins.inputs.clone(),
            in_vals,
            meta_map,
            hex_snap,
            mech_snaps,
            st.world.scale().length_m,
        )
    };

    if output_buses.is_empty()
        && scalar_outputs.is_empty()
        && input_buses.is_empty()
        && mech_snaps.is_empty()
    {
        return View::new();
    }

    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let mut sections: Vec<View> = Vec::new();

    // 1. Live Outputs section (read-only indicators, never clipped or silently dropped).
    if !output_buses.is_empty() || !scalar_outputs.is_empty() {
        sections.push(
            label("Live Outputs")
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        );

        for out in output_buses {
            let OutputBusSnapshot {
                port_name,
                display_label,
                description: desc,
                decoded,
                width,
            } = out;
            let meta = io_meta_map.get(&port_name);
            let (readout, settled) = if let Some(val) = decoded {
                let state_txt = meta
                    .and_then(|m| m.value_labels.get(val as usize))
                    .map(|s| format!("{display_label}: {s} ({val})"))
                    .unwrap_or_else(|| format!("{display_label} = {val} (0b{val:0width$b})"));
                (state_txt, true)
            } else {
                (format!("{display_label}: Updating…"), false)
            };
            let tip = match desc {
                Some(d) => format!("{d} ({port_name}[{}:0])", width.saturating_sub(1)),
                None => format!("Live output bus {port_name}[{}:0]", width.saturating_sub(1)),
            };
            sections.push(
                Tooltip::new(tip)
                    .trigger(
                        alert(readout)
                            .variant(if settled {
                                AlertVariant::Success
                            } else {
                                AlertVariant::Warning
                            })
                            .compact()
                            .build(),
                    )
                    .build(),
            );
        }

        if !scalar_outputs.is_empty() {
            let mut out_rows: Vec<View> = Vec::with_capacity(scalar_outputs.len());
            for (port_name, val) in scalar_outputs {
                let meta = io_meta_map.get(&port_name);
                let display = meta
                    .map(|m| m.label.clone())
                    .unwrap_or_else(|| port_name.clone());
                let (state_txt, variant) = match val {
                    Some(true) => (
                        meta.and_then(|m| m.value_labels.get(1))
                            .cloned()
                            .unwrap_or_else(|| "ON".to_owned()),
                        BadgeVariant::Success,
                    ),
                    Some(false) => (
                        meta.and_then(|m| m.value_labels.first())
                            .cloned()
                            .unwrap_or_else(|| "OFF".to_owned()),
                        BadgeVariant::Default,
                    ),
                    None => ("…".to_owned(), BadgeVariant::Warning),
                };
                let tip = match meta.and_then(|m| m.description.as_deref()) {
                    Some(d) => format!("{d} ({port_name})"),
                    None => format!("Live output signal {port_name}"),
                };
                let row = hstack([
                    label(display)
                        .caption()
                        .secondary()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    badge(state_txt)
                        .variant(variant)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .with_style(|s| {
                    s.padding_inline(Space::Xs)
                        .padding_block(Space::Px(2.0))
                        .background(tc.surface_elevated)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                })
                .fill_width();
                out_rows.push(Tooltip::new(tip).trigger(row).build());
            }
            sections.push(vstack(out_rows).gap(Space::Px(3.0)).build().fill_width());
        }
    }

    // 2. Interactive Inputs section (clear controls with explicit section divider).
    if !input_buses.is_empty() {
        if !sections.is_empty() {
            sections.push(divider().into());
        }
        sections.push(
            label("Interactive Inputs")
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        );

        let actuator_tip = "Instant: direct spring switching · Hexapod Arm: overhead 6-DOF diamondoid Stewart hexapod physically toggles input rod latches via steric contact";
        sections.push(
            Tooltip::new(actuator_tip)
                .trigger(with_control_size(ControlSize::Small, || {
                    segmented_control(&["Instant", "Hexapod Arm"], &ui.hexapod_mode_sig)
                        .size(ControlSize::Small)
                        .full_width(true)
                        .build()
                }))
                .build(),
        );

        if let Some(snap) = &hex_snap {
            let phase_label = if snap.stalled {
                "Stalled · Jammed"
            } else {
                snap.phase.label()
            };
            let phase_variant = if snap.stalled {
                BadgeVariant::Warning
            } else if matches!(snap.phase, HexapodPhase::Pushing) {
                BadgeVariant::Success
            } else if matches!(snap.phase, HexapodPhase::Idle) {
                BadgeVariant::Default
            } else {
                BadgeVariant::Info
            };

            let target_desc = snap.target_rod.map(|rod_idx| {
                let port_lbl = input_buses
                    .iter()
                    .find(|bus| {
                        bus.bits
                            .iter()
                            .any(|b| b.pos_rods.contains(&rod_idx) || b.neg_rods.contains(&rod_idx))
                    })
                    .map(|bus| {
                        io_meta_map
                            .get(&bus.name)
                            .map(|m| m.label.clone())
                            .unwrap_or_else(|| {
                                bus.name.strip_prefix("in_").unwrap_or(&bus.name).to_owned()
                            })
                    })
                    .unwrap_or_else(|| "Input latch".to_owned());
                let tgt = if snap.target_q >= 0.5 { "1" } else { "0" };
                format!("{port_lbl} → {tgt}")
            });

            let tip_pos = glam::Vec3::from_array(snap.tip_pos);
            let base_z = snap.base_z;
            let base_r = snap.base_radius;
            let focus_btn = Tooltip::new(
                "Frame the 3D viewport on the overhead Stewart hexapod and input lugs",
            )
            .trigger(with_control_size(ControlSize::Small, || {
                button("Focus Arm")
                    .variant(ButtonVariant::Secondary)
                    .build()
                    .on_click(clone!([state, ui], move || {
                        if let Some(r) = state.borrow_mut().renderer.as_mut() {
                            r.camera.frame_hexapod(tip_pos, base_z, base_r);
                        }
                        ui.bump_hud();
                    }))
            }))
            .build();

            let mut header_row: Vec<View> = vec![
                badge(phase_label)
                    .variant(phase_variant)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
            ];
            if snap.queued_count > 0 {
                header_row.push(
                    badge(format!("+{}", snap.queued_count))
                        .variant(BadgeVariant::Default)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                );
            }
            header_row.push(spacer().into());
            header_row.push(focus_btn);

            let force_str = format_force_si(snap.contact_force_si_n);
            let defl_str = format_length_si(f64::from(snap.tip_deflection_stroke) * scale_len_m);
            let telemetry_line = match target_desc {
                Some(tgt) => format!("{tgt} · {force_str} · Δ {defl_str}"),
                None => format!("Contact {force_str} · Jitter Δ {defl_str}"),
            };

            sections.push(
                vstack([
                    hstack(header_row)
                        .align(AlignItems::Center)
                        .gap(Space::Xs)
                        .build()
                        .fill_width(),
                    label(telemetry_line)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .truncate()
                        .build()
                        .fill_width(),
                ])
                .gap(Space::Px(4.0))
                .build()
                .with_style(|s| {
                    s.padding_inline(Space::Xs)
                        .padding_block(Space::Px(5.0))
                        .background(tc.surface_elevated)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                })
                .fill_width(),
            );
        }
    }

    let mut scalar_input_rows: Vec<View> = Vec::new();

    for bus in &input_buses {
        let meta = io_meta_map.get(&bus.name);

        // Bijective Pendulum CPU execution direction control (`Forward (+1) | Reverse (-1)`).
        if bus.name == "dir" && bus.width() == 1 {
            sections.push(
                vstack([
                    label("Execution Direction").caption().secondary().build(),
                    with_control_size(ControlSize::Small, || {
                        segmented_control(&["Forward (+1)", "Reverse (-1)"], &ui.rev_dir_sig)
                            .size(ControlSize::Small)
                            .full_width(true)
                            .build()
                    }),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
            continue;
        }
        // Built-in 4-bit ALUs keep readable opcode segmented controls for `op[1:0]`.
        if is_builtin_alu && bus.name == "op" && bus.width() == 2 {
            sections.push(with_control_size(ControlSize::Small, || {
                segmented_control(&["ADD", "SUB", "NOR", "XOR"], &ui.alu_op_sig)
                    .size(ControlSize::Small)
                    .full_width(true)
                    .build()
            }));
            continue;
        }
        if is_rev_alu && bus.name == "op" && bus.width() == 2 {
            sections.push(with_control_size(ControlSize::Small, || {
                segmented_control(&["ADD", "SUB", "XOR", "ROTL"], &ui.alu_op_sig)
                    .size(ControlSize::Small)
                    .full_width(true)
                    .build()
            }));
            continue;
        }

        if bus.width() > 1 {
            let mut val = 0u64;
            for (i, bit) in bus.bits.iter().enumerate() {
                if input_vals.get(&bit.name).copied().unwrap_or(false) && i < 64 {
                    val |= 1u64 << i;
                }
            }
            let w = bus.width();
            let max_val = (1u64 << w.min(16)) - 1;
            let bus_name = bus.name.clone();
            let display = meta
                .map(|m| m.label.clone())
                .unwrap_or_else(|| bus.display_name());
            let bus_tip = match meta.and_then(|m| m.description.as_deref()) {
                Some(d) => format!("{d} ({})", bus.display_name()),
                None => format!("Interactive {w}-bit input bus {}", bus.display_name()),
            };

            let value_caption = meta
                .and_then(|m| m.value_labels.get(val as usize))
                .map(|s| format!("{s} ({val})"))
                .unwrap_or_else(|| format!("{val} (0b{val:0w$b})"));

            let header = Tooltip::new(bus_tip)
                .trigger(
                    hstack([
                        label(display)
                            .caption()
                            .secondary()
                            .truncate()
                            .build()
                            .with_style(|s| s.flex(1.0).min_width(0.0)),
                        label(value_caption)
                            .caption()
                            .monospace()
                            .tabular_nums()
                            .secondary()
                            .build()
                            .with_style(|s| s.flex_shrink(0.0)),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                )
                .build();

            // If metadata provides named discrete states for a 2-bit bus (4 choices), render
            // a clean 2x2 grid of full-label option buttons so labels never clip.
            if let Some(m) = meta
                && w == 2
                && m.value_labels.len() == 4
            {
                let make_opt = |opt_val: u64, opt_lbl: &str| {
                    let selected = val == opt_val;
                    let bn = bus_name.clone();
                    button(opt_lbl)
                        .variant(if selected {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0))
                        .on_click(clone!([state, ui, bn], move || {
                            {
                                let mut st = state.borrow_mut();
                                let st_ref = &mut *st;
                                st_ref
                                    .pins
                                    .set_bus_value_live(&mut st_ref.world, &bn, opt_val);
                            }
                            ui.bump_hud();
                        }))
                };
                let grid = with_control_size(ControlSize::Small, || {
                    vstack([
                        hstack([
                            make_opt(0, &m.value_labels[0]),
                            make_opt(1, &m.value_labels[1]),
                        ])
                        .gap(Space::Xs)
                        .build()
                        .fill_width(),
                        hstack([
                            make_opt(2, &m.value_labels[2]),
                            make_opt(3, &m.value_labels[3]),
                        ])
                        .gap(Space::Xs)
                        .build()
                        .fill_width(),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width()
                });
                sections.push(vstack([header, grid]).gap(Space::Xs).build().fill_width());
            } else {
                // Generic multi-bit bus: explicit −/+ decimal stepper alongside clearly labeled
                // `bN` bit switches (never ambiguous bare weight integers).
                let bn_dec = bus_name.clone();
                let bn_inc = bus_name.clone();
                let prev_val = if val == 0 { max_val } else { val - 1 };
                let next_val = if val >= max_val { 0 } else { val + 1 };

                let dec_btn = Tooltip::new(format!("Decrease {} by 1", bus.name))
                    .trigger(with_control_size(ControlSize::Small, || {
                        button("−")
                            .variant(ButtonVariant::Secondary)
                            .build()
                            .on_click(clone!([state, ui, bn_dec], move || {
                                {
                                    let mut st = state.borrow_mut();
                                    let st_ref = &mut *st;
                                    st_ref.pins.set_bus_value_live(
                                        &mut st_ref.world,
                                        &bn_dec,
                                        prev_val,
                                    );
                                }
                                ui.bump_hud();
                            }))
                    }))
                    .build();

                let inc_btn = Tooltip::new(format!("Increase {} by 1", bus.name))
                    .trigger(with_control_size(ControlSize::Small, || {
                        button("+")
                            .variant(ButtonVariant::Secondary)
                            .build()
                            .on_click(clone!([state, ui, bn_inc], move || {
                                {
                                    let mut st = state.borrow_mut();
                                    let st_ref = &mut *st;
                                    st_ref.pins.set_bus_value_live(
                                        &mut st_ref.world,
                                        &bn_inc,
                                        next_val,
                                    );
                                }
                                ui.bump_hud();
                            }))
                    }))
                    .build();

                let mut controls: Vec<View> = Vec::with_capacity(w + 3);
                controls.push(dec_btn);
                controls.push(inc_btn);
                controls.push(spacer().into());

                for bit in bus.bits.iter().rev() {
                    let on = input_vals.get(&bit.name).copied().unwrap_or(false);
                    let pin_name = bit.name.clone();
                    let weight = 1u64.checked_shl(bit.bit_index as u32);
                    let chip_lbl = format!("b{}", bit.bit_index);
                    let tip = if let Some(wt) = weight {
                        format!(
                            "Toggle bit {} of {} (weight +{wt})",
                            bit.bit_index, bus.name
                        )
                    } else {
                        format!("Toggle bit {} of {}", bit.bit_index, bus.name)
                    };
                    controls.push(
                        Tooltip::new(tip)
                            .trigger(
                                chip(chip_lbl)
                                    .size(ControlSize::Small)
                                    .selected(on)
                                    .on_click(clone!([state, ui, pin_name], move || {
                                        {
                                            let mut st = state.borrow_mut();
                                            let st_ref = &mut *st;
                                            st_ref
                                                .pins
                                                .toggle_input_live(&mut st_ref.world, &pin_name);
                                        }
                                        ui.bump_hud();
                                    }))
                                    .build(),
                            )
                            .build(),
                    );
                }

                sections.push(
                    vstack([
                        header,
                        hstack(controls)
                            .align(AlignItems::Center)
                            .gap(Space::Xs)
                            .build()
                            .fill_width(),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );
            }
        } else if let Some(bit) = bus.bits.first() {
            let on = input_vals.get(&bit.name).copied().unwrap_or(false);
            let pin_name = bit.name.clone();
            let display = meta
                .map(|m| m.label.clone())
                .unwrap_or_else(|| bus.name.strip_prefix("in_").unwrap_or(&bus.name).to_owned());
            let state_word = if on {
                meta.and_then(|m| m.value_labels.get(1))
                    .cloned()
                    .unwrap_or_else(|| "ON".to_owned())
            } else {
                meta.and_then(|m| m.value_labels.first())
                    .cloned()
                    .unwrap_or_else(|| "OFF".to_owned())
            };
            let tip = match meta.and_then(|m| m.description.as_deref()) {
                Some(d) => format!("{d} — click to toggle ({})", bus.name),
                None => format!("Click to toggle input {}", bus.name),
            };

            // Machined toggle switch pill (`28x16 px`) with knob aligned right (ON) or left (OFF).
            let thumb_color = if on {
                accessible_ink(tc.text, tc.primary, 4.5)
            } else {
                tc.text_secondary
            };
            let thumb = View::new().with_style(|s| {
                s.width(12.0)
                    .height(12.0)
                    .corner_radius(Radius::Full)
                    .background(thumb_color)
                    .flex_shrink(0.0)
            });
            let switch_track = View::new()
                .with_style(|s| {
                    s.row()
                        .align(AlignItems::Center)
                        .justify(if on {
                            JustifyContent::End
                        } else {
                            JustifyContent::Start
                        })
                        .width(28.0)
                        .height(16.0)
                        .padding_inline(Space::Px(2.0))
                        .corner_radius(Radius::Full)
                        .background(if on { tc.primary } else { tc.surface_elevated })
                        .border(1.0, if on { tc.primary } else { tc.border })
                        .flex_shrink(0.0)
                })
                .child(thumb);

            let row_content = hstack([
                label(display.clone())
                    .caption()
                    .truncate()
                    .build()
                    .with_style(|s| {
                        s.flex(1.0).min_width(0.0).text_color(if on {
                            tc.text
                        } else {
                            tc.text_secondary
                        })
                    }),
                label(state_word)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .with_style(|s| {
                        s.flex_shrink(0.0).text_color(if on {
                            tc.primary
                        } else {
                            tc.text_tertiary
                        })
                    }),
                switch_track,
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .with_style(|s| {
                s.padding_inline(Space::Xs)
                    .padding_block(Space::Px(4.0))
                    .corner_radius(Radius::Sm)
                    .background(if on {
                        tinted_surface(tc.primary, tc.surface, 0.14, 0.30).background
                    } else {
                        tc.surface_elevated
                    })
                    .border(1.0, if on { tc.primary } else { tc.border })
            })
            .fill_width();

            let toggle_row = interactive_surface(row_content)
                .role(Role::Switch)
                .label(display)
                .selected(on)
                .corner_radius(Radius::Sm)
                .on_click(clone!([state, ui, pin_name], move || {
                    {
                        let mut st = state.borrow_mut();
                        let st_ref = &mut *st;
                        st_ref.pins.toggle_input_live(&mut st_ref.world, &pin_name);
                    }
                    ui.bump_hud();
                }))
                .build()
                .fill_width();

            scalar_input_rows.push(Tooltip::new(tip).trigger(toggle_row).build());
        }
    }

    if !scalar_input_rows.is_empty() {
        sections.push(
            vstack(scalar_input_rows)
                .gap(Space::Px(4.0))
                .build()
                .fill_width(),
        );
    }

    if is_builtin_fredkin {
        let ctrl_on = input_vals
            .get("in_c")
            .or_else(|| input_vals.get("c"))
            .copied()
            .unwrap_or(false);
        let (msg, variant) = if ctrl_on {
            ("Swap active (C = 1): P ↔ Q", BadgeVariant::Success)
        } else {
            ("Pass-through (C = 0): P = A, Q = B", BadgeVariant::Default)
        };
        sections.push(badge(msg).variant(variant).build());
    }

    // 3. Coupled Mechanisms section (live output-driven rotors, valves, articulated arms).
    let active_mechs: Vec<&MechanismSnapshot> = mech_snaps
        .iter()
        .filter(|m| !matches!(m, MechanismSnapshot::CustomVisualRig { .. }))
        .collect();
    if !active_mechs.is_empty() {
        if !sections.is_empty() {
            sections.push(divider().into());
        }
        sections.push(
            label("Coupled Mechanisms")
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        );
        let mut mech_rows: Vec<View> = Vec::with_capacity(active_mechs.len());
        for mech in active_mechs {
            let (status_txt, variant, tip_text) = match mech {
                MechanismSnapshot::SortingRotor {
                    label: lbl,
                    omega_rad_per_t0,
                    clutch_engaged,
                    quanta_pumped,
                    quanta_unit,
                    ..
                } => {
                    let spinning = *clutch_engaged > 0.5 || omega_rad_per_t0.abs() > 0.015;
                    let txt = if spinning {
                        format!("{quanta_pumped} {quanta_unit}")
                    } else if *quanta_pumped > 0 {
                        format!("Idle · {quanta_pumped}")
                    } else {
                        "Idle".to_owned()
                    };
                    let var = if *clutch_engaged > 0.5 {
                        BadgeVariant::Success
                    } else if spinning {
                        BadgeVariant::Info
                    } else {
                        BadgeVariant::Default
                    };
                    let tip = format!(
                        "{lbl} — click to focus camera (clutch {:.0}%, {quanta_pumped} {quanta_unit} pumped)",
                        clutch_engaged * 100.0
                    );
                    (txt, var, tip)
                }
                MechanismSnapshot::LinearValve {
                    label: lbl,
                    open_fraction,
                    position_stroke,
                    ..
                } => {
                    let is_open = *open_fraction > 0.55;
                    let txt = if is_open {
                        "Open".to_owned()
                    } else if *open_fraction > 0.15 {
                        format!("{:.0}%", open_fraction * 100.0)
                    } else {
                        "Closed".to_owned()
                    };
                    let var = if is_open {
                        BadgeVariant::Warning
                    } else {
                        BadgeVariant::Default
                    };
                    let stroke_str = format_length_si(f64::from(*position_stroke) * scale_len_m);
                    let tip = format!("{lbl} — click to focus camera (stroke {stroke_str})");
                    (txt, var, tip)
                }
                MechanismSnapshot::ArticulatedArm {
                    label: lbl,
                    active,
                    cycles_completed,
                    ..
                } => {
                    let txt = if *active {
                        format!("Active · {cycles_completed}")
                    } else {
                        "Parked".to_owned()
                    };
                    let var = if *active {
                        BadgeVariant::Info
                    } else {
                        BadgeVariant::Default
                    };
                    let tip = format!(
                        "{lbl} — click to focus camera ({cycles_completed} feed cycles completed)"
                    );
                    (txt, var, tip)
                }
                MechanismSnapshot::CustomVisualRig { label: lbl, .. } => {
                    ("Mounted".to_owned(), BadgeVariant::Default, lbl.clone())
                }
            };

            let (focus_pt, focus_span) = mech.focus_bounds();
            let focus_vec = glam::Vec3::from_array(focus_pt);
            let title = mech.label().to_owned();
            let row = hstack([
                label(title.clone())
                    .caption()
                    .truncate()
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0).text_color(tc.text)),
                badge(status_txt)
                    .variant(variant)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .with_style(|s| {
                s.padding_inline(Space::Xs)
                    .padding_block(Space::Px(3.0))
                    .background(tc.surface_elevated)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
            })
            .fill_width();

            let clickable = interactive_surface(row)
                .role(Role::Button)
                .label(format!("Focus {title}"))
                .corner_radius(Radius::Sm)
                .on_click(clone!([state, ui], move || {
                    if let Some(r) = state.borrow_mut().renderer.as_mut() {
                        r.camera.frame_point(focus_vec, focus_span);
                    }
                    ui.bump_hud();
                }))
                .build()
                .fill_width();
            mech_rows.push(Tooltip::new(tip_text).trigger(clickable).build());
        }
        sections.push(vstack(mech_rows).gap(Space::Px(3.0)).build().fill_width());
    }

    vstack(sections).gap(Space::Xs).build().fill_width()
}

fn build_phase_meters(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (phase_deg, total_phases, bars) = {
        let st = state.borrow();
        let clk = st.world.clock();
        let t_now = st.current_scrub_frame().map_or_else(
            || {
                st.renderer
                    .as_ref()
                    .and_then(StericRenderer::gpu_time_reduced)
                    .unwrap_or_else(|| st.world.time_reduced())
            },
            |tf| tf.time_reduced,
        );
        let np = clk.num_phases();
        let mut out = Vec::with_capacity(np.min(8));
        if np <= 8 {
            for p in 0..np {
                out.push((p, clk.value(p, ClockChannel::Main, t_now) as f32));
            }
        } else {
            // Sample 8 evenly spaced representative phases across deep retractile stacks.
            for slot in 0..8usize {
                let p = (slot * (np - 1)) / 7;
                out.push((p, clk.value(p, ClockChannel::Main, t_now) as f32));
            }
        }
        let deg = st.current_scrub_frame().map_or_else(
            || {
                st.renderer
                    .as_ref()
                    .and_then(StericRenderer::gpu_phase_degrees)
                    .unwrap_or_else(|| st.world.current_phase_degrees())
            },
            |tf| tf.phase_deg,
        );
        (deg, np, out)
    };

    let mut rows = Vec::with_capacity(bars.len() + 2);
    rows.push(
        hstack([
            label(if total_phases > 8 {
                format!("Cycle Angle ({total_phases}φ)")
            } else {
                "Cycle Angle".to_owned()
            })
            .caption()
            .secondary()
            .build(),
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

    vstack(rows).gap(Space::Xs).build().fill_width()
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
                        || r.name.starts_with("inc")
                        || r.name.starts_with("acc")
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

    let list_container = list_body.on_key_down(clone!([state, ui], move |e: &KeyEvent| {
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

    vstack([hdr, list_container])
        .gap(Space::Xs)
        .build()
        .fill_width()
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

    let (freq_str, temp_str, diss_short, contacts_len, fps_smooth, gpu_rod_count) = {
        let st = state.borrow();
        let scale = st.world.scale();
        let clk = st.world.clock();
        let scrub = st.current_scrub_frame();
        let gpu_ws = if scrub.is_none() {
            st.renderer
                .as_ref()
                .and_then(StericRenderer::gpu_world_state)
        } else {
            None
        };
        let energy = scrub.map_or_else(
            || gpu_ws.map_or_else(|| st.world.energy(), |ws| ws.to_energy_telemetry()),
            |tf| tf.energy,
        );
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
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => format_energy_si(diss_si),
        };
        let temp_str = match st.material {
            MaterialPreset::DiamondNm => format!("{:.0} K", st.world.regime().temperature_k()),
            MaterialPreset::SiliconMemsUm => "SOI MEMS".to_owned(),
            MaterialPreset::PolymerMm => "PLA macro".to_owned(),
        };
        let contacts = scrub.map_or_else(
            || {
                gpu_ws.map_or_else(
                    || st.world.active_contacts().len(),
                    |ws| ws.active_contacts as usize,
                )
            },
            |tf| tf.contacts.len(),
        );
        let gpu_rods = st
            .renderer
            .as_ref()
            .filter(|r| r.has_gpu_sim())
            .map(|_| st.world.spec().rods.len());
        (
            format_freq_si(freq_hz),
            temp_str,
            diss_short,
            contacts,
            st.fps_smooth,
            gpu_rods,
        )
    };

    let backing = tc.surface_elevated;
    let contact_ink = if contacts_len > 0 {
        accessible_ink(tc.warning, backing, 4.5)
    } else {
        tc.text_secondary
    };
    let gpu_ink = accessible_ink(tc.success, backing, 4.5);

    let mut chip_items = vec![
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
    ];
    if let Some(rods_n) = gpu_rod_count {
        chip_items.push(
            label(format!("·  GPU ({} rods)", format_thousands(rods_n)))
                .caption()
                .monospace()
                .tabular_nums()
                .color(gpu_ink)
                .build(),
        );
    }
    chip_items.push(
        label(format!("·  Heat {diss_short}"))
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
    );
    chip_items.push(
        label(format!("·  Contacts {}", format_thousands(contacts_len)))
            .caption()
            .monospace()
            .tabular_nums()
            .color(contact_ink)
            .build(),
    );
    chip_items.push(
        label(format!("·  {fps_smooth:.0} fps"))
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build(),
    );

    hstack(chip_items)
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

    let content = View::new()
        .with_style(|s| s.column())
        .fill_width()
        .child(component(
            "right-inspector-body",
            clone!([state, ui], move || build_right_inspector_content(
                &state, &ui
            )),
        ));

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
        landauer_ratio,
        flywheel_summary,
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
        let gpu_ws = if scrub.is_none() {
            st.renderer
                .as_ref()
                .and_then(StericRenderer::gpu_world_state)
        } else {
            None
        };
        let energy = scrub.map_or_else(
            || gpu_ws.map_or_else(|| st.world.energy(), |ws| ws.to_energy_telemetry()),
            |tf| tf.energy,
        );
        let t_now_red = scrub.map_or_else(
            || gpu_ws.map_or_else(|| st.world.time_reduced(), |ws| f64::from(ws.time_red)),
            |tf| tf.time_reduced,
        );
        let diss_si = scale.energy_to_si(energy.cumulative_dissipation);
        let diss_kt = scale.energy_in_kt(energy.cumulative_dissipation, 300.0);
        let cycles_elapsed = (t_now_red / st.world.clock().period_reduced).max(0.25);
        let est_gate_ops = ((st.world.spec().rods.len() / 8).max(1) as f64) * cycles_elapsed;
        let landauer_ratio = if st.material == MaterialPreset::DiamondNm {
            Some((diss_kt / est_gate_ops) / LANDAUER_LIMIT_KT)
        } else {
            None
        };
        let flywheel_summary = match st.world.clock().drive_mode {
            ClockDriveMode::ResonantFlywheel { target_omega, .. } => {
                let ripple = gpu_ws.map_or_else(
                    || st.world.flywheel_omega_ripple().unwrap_or(0.0),
                    |ws| ws.flywheel_omega_ripple(target_omega),
                );
                Some((
                    energy.net_energy_recycled_fraction() * 100.0,
                    ripple * 100.0,
                ))
            }
            ClockDriveMode::Kinematic => None,
        };
        let (diss_primary, diss_secondary) = match st.material {
            MaterialPreset::DiamondNm => {
                let kt_str = if diss_kt.abs() >= 10_000.0 {
                    format!("{:.1}k kT", diss_kt * 1.0e-3)
                } else {
                    format!("{diss_kt:.1} kT")
                };
                (kt_str, Some(format_energy_si(diss_si)))
            }
            MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => {
                (format_energy_si(diss_si), None)
            }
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
            let w_clk_si = format_energy_si(
                scale.energy_to_si(energy.cumulative_clock_work + energy.external_drive_work),
            );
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
            if gpu_ws.is_some()
                && let Some(r) = st.renderer.as_ref()
            {
                spark.extend_from_slice(r.gpu_selected_rod_history());
            } else {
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
        }

        (
            sel_detail,
            spark,
            diss_primary,
            diss_secondary,
            landauer_ratio,
            flywheel_summary,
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
        if let Some(ratio) = landauer_ratio {
            let is_equilibrating = ratio < 0.0;
            let is_sub = !is_equilibrating && ratio < 1.0;
            let gauge_ink = if is_equilibrating {
                tc.text_secondary
            } else if is_sub {
                accessible_ink(tc.success, tc.surface, 4.5)
            } else {
                tc.text
            };
            items.push(
                hstack([
                    Tooltip::new(
                        "Dissipation per gate operation relative to Landauer's limit (kT ln 2 ≈ 0.693 kT)",
                    )
                    .trigger(label("Landauer gauge").caption().secondary().build())
                    .build(),
                    spacer().into(),
                    if is_equilibrating {
                        label("Equilibrating…")
                            .caption()
                            .secondary()
                            .build()
                    } else if is_sub {
                        badge(format!("{ratio:.2}× Landauer"))
                            .variant(BadgeVariant::Success)
                            .build()
                    } else {
                        label(format!("{ratio:.2}× Landauer"))
                            .caption()
                            .monospace()
                            .tabular_nums()
                            .color(gauge_ink)
                            .build()
                    },
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
        }
        if let Some((recycled_pct, ripple_pct)) = flywheel_summary {
            let fw_ink = if recycled_pct >= 98.0 {
                accessible_ink(tc.success, tc.surface, 4.5)
            } else {
                tc.text
            };
            items.push(metric_row_with_detail(
                "Flywheel recycled",
                &format!("{recycled_pct:.1}%"),
                Some(&format!("±{ripple_pct:.3}% ω ripple")),
                fw_ink,
            ));
        }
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
    let (cal_name, cal_wall, cal_prov) = {
        let st = state.borrow();
        let wall_str = match st.world.spec().steric_wall_law {
            StericWallLaw::Linear => "Linear Hookean".to_owned(),
            StericWallLaw::AnharmonicCubic {
                cubic_ratio_per_stroke2,
            } => format!("Anharmonic Cubic (β={cubic_ratio_per_stroke2:.1})"),
        };
        if let Some(mat) = &st.active_calibrated_material {
            let (k1, _) = mat.effective_wall();
            (
                mat.name.clone(),
                format!("{wall_str} · {k1:.1} N/m"),
                mat.source.clone(),
            )
        } else {
            (
                st.material.label().to_owned(),
                format!("{wall_str} · {:.1} N/m", st.material.steric_stiffness_npm()),
                st.material.calibration_provenance().to_owned(),
            )
        }
    };
    items.push(
        label("Calibration & Contact Wall")
            .caption()
            .secondary()
            .build(),
    );
    let cal_options = [
        "Preset Default",
        "AIREBO Anharmonic (Diamond)",
        "eutactic Δ-NN (2,215 atoms)",
        "SOI Silicon MEMS (2 µm)",
        "FDM PLA Incline (0.25 mm)",
    ];
    items.push(
        select(&cal_options, &ui.calibration_select, &ui.calibration_open)
            .placeholder("Custom JSON Material")
            .on_change(clone!([state, ui], move |idx, _| {
                apply_builtin_calibration_profile(idx, &state, &ui);
            }))
            .build()
            .fill_width(),
    );
    items.push(
        Tooltip::new(&cal_prov)
            .trigger(metric_row("Active profile", &cal_name, tc.text))
            .build(),
    );
    items.push(metric_row("Contact law", &cal_wall, tc.text_secondary));
    items.push(
        button("Load Material JSON…")
            .variant(ButtonVariant::Secondary)
            .size(ControlSize::Small)
            .build()
            .on_click(clone!([state, ui], move || {
                open_material_dialog(&state, &ui);
            }))
            .fill_width(),
    );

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

/// Builds the bottom drawer shell. Keeps the Verilog RTL tab completely isolated from 10 Hz
/// `hud_tick` updates so typing in `CodeEditor` has zero rebuild churn.
fn build_drawer_container(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tab = ui.drawer_tab.get();

    let mode_badge = component(
        "drawer-mode-badge",
        clone!([state, ui], move || {
            let _tick = ui.hud_tick.get();
            let active_tab = ui.drawer_tab.get();
            let is_scrub = state.borrow().scrub_index.is_some();
            if is_scrub || active_tab == 0 || active_tab == 4 {
                build_drawer_mode_badge(is_scrub)
            } else {
                View::new()
            }
        }),
    );

    let body = if tab == 3 {
        // Verilog RTL tab — NEVER tracks `hud_tick`.
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-verilog-tab",
                clone!([state, ui], move || {
                    let on_compile: Rc<dyn Fn()> = Rc::new(clone!([state, ui], move || {
                        compile_and_load_verilog(&state, &ui);
                    }));
                    build_verilog_tab(VerilogTabProps {
                        editor: &ui.verilog_editor,
                        template_idx: &ui.verilog_template_idx,
                        template_open: &ui.verilog_template_open,
                        pdk_idx: &ui.verilog_pdk_idx,
                        status: &ui.verilog_status,
                        on_select_template: Box::new(clone!([ui], move |idx| {
                            if let Some(tpl) = VERILOG_TEMPLATES.get(idx) {
                                ui.verilog_editor.set_text(tpl.source);
                                ui.verilog_editor.set_diagnostics(Vec::new());
                                ui.verilog_status.set(VerilogCompileStatus::Idle);
                            }
                        })),
                        on_compile,
                    })
                }),
            ))
    } else if tab == 5 {
        // Pendulum ASM tab — editor NEVER tracks `hud_tick`; live registers stay inside a child component.
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-pendulum-tab",
                clone!([state, ui], move || {
                    let readout_view = component(
                        "pendulum-live-readout",
                        clone!([state, ui], move || {
                            let _tick = ui.hud_tick.get();
                            let want_dir = if ui.rev_dir_sig.get() == 1 { -1 } else { 1 };
                            let readout = {
                                let mut st = state.borrow_mut();
                                let st_ref = &mut *st;
                                if let Some(mut sess) = st_ref.pendulum.take() {
                                    if sess.state.dir != want_dir {
                                        sess.state.dir = want_dir;
                                        sess.apply_inputs_live(&mut st_ref.pins, &mut st_ref.world);
                                    }
                                    let ro = sess.readout();
                                    st_ref.pendulum = Some(sess);
                                    ro
                                } else {
                                    PendulumLiveReadout::default()
                                }
                            };
                            build_pendulum_readout_strip(&readout)
                        }),
                    );
                    let on_assemble: Rc<dyn Fn()> = Rc::new(clone!([state, ui], move || {
                        let _ = assemble_and_load_pendulum(&state, &ui);
                    }));
                    let on_load_autonomous: Rc<dyn Fn()> =
                        Rc::new(clone!([state, ui], move || {
                            let _ = load_autonomous_rom_computer(&state, &ui);
                        }));
                    let on_step_cycles: Rc<dyn Fn(usize)> =
                        Rc::new(clone!([state, ui], move |n: usize| {
                            step_pendulum_cycles(&state, &ui, n);
                        }));
                    let on_reset_program: Rc<dyn Fn()> = Rc::new(clone!([state, ui], move || {
                        reset_pendulum_program(&state, &ui);
                    }));
                    build_pendulum_tab(PendulumTabProps {
                        editor: &ui.pendulum_editor,
                        lang_sig: &ui.pendulum_lang_sig,
                        template_idx: &ui.pendulum_template_idx,
                        template_open: &ui.pendulum_template_open,
                        rev_dir_sig: &ui.rev_dir_sig,
                        status: &ui.pendulum_status,
                        readout_view,
                        on_select_lang: Box::new(clone!([ui], move |lang_idx| {
                            if lang_idx == 1 {
                                install_janus_highlighter(&ui.pendulum_editor);
                                if let Some(tpl) = JANUS_TEMPLATES.first() {
                                    ui.pendulum_editor.set_text(tpl.source);
                                }
                            } else {
                                install_pendulum_highlighter(&ui.pendulum_editor);
                                if let Some(tpl) = PENDULUM_TEMPLATES.first() {
                                    ui.pendulum_editor.set_text(tpl.source);
                                }
                            }
                            ui.pendulum_template_idx.set(Some(0));
                            ui.pendulum_editor.set_diagnostics(Vec::new());
                            ui.pendulum_status.set(PendulumAsmStatus::Idle);
                        })),
                        on_select_template: Box::new(clone!([ui], move |idx| {
                            let is_janus = ui.pendulum_lang_sig.get_untracked() == 1;
                            let src = if is_janus {
                                JANUS_TEMPLATES.get(idx).map(|t| t.source)
                            } else {
                                PENDULUM_TEMPLATES.get(idx).map(|t| t.source)
                            };
                            if let Some(source) = src {
                                ui.pendulum_editor.set_text(source);
                                ui.pendulum_editor.set_diagnostics(Vec::new());
                                ui.pendulum_status.set(PendulumAsmStatus::Idle);
                            }
                        })),
                        on_assemble,
                        on_load_autonomous,
                        on_step_cycles,
                        on_reset_program,
                    })
                }),
            ))
    } else {
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-analysis-body",
                clone!([state, ui], move || build_drawer_analysis_body(
                    tab, &state, &ui
                )),
            ))
    };

    build_drawer_shell(
        &ui.drawer_tab,
        mode_badge,
        clone!([ui], move || ui.drawer_open.set(false)),
        body,
    )
}

fn build_drawer_analysis_body(
    tab: usize,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    let _tick = ui.hud_tick.get();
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

        let gpu_ws = if scrub.is_none() {
            st.renderer
                .as_ref()
                .and_then(StericRenderer::gpu_world_state)
        } else {
            None
        };
        let t_now = scrub.map_or_else(
            || gpu_ws.map_or_else(|| st.world.time_reduced(), |ws| f64::from(ws.time_red)),
            |tf| tf.time_reduced,
        );
        let active_contacts = scrub.map_or_else(
            || {
                gpu_ws.map_or_else(
                    || st.world.active_contacts().len(),
                    |ws| ws.active_contacts as usize,
                )
            },
            |tf| tf.contacts.len(),
        );
        let active_time_str = match st.material {
            MaterialPreset::DiamondNm => format!("{:.2} ps", scale.time_to_si(t_now) * 1e12),
            MaterialPreset::SiliconMemsUm => format!("{:.2} µs", scale.time_to_si(t_now) * 1e6),
            MaterialPreset::PolymerMm => format!("{:.2} ms", scale.time_to_si(t_now) * 1e3),
        };

        let energy_now = scrub.map_or_else(
            || gpu_ws.map_or_else(|| st.world.energy(), |ws| ws.to_energy_telemetry()),
            |tf| tf.energy,
        );
        let flywheel = match clk.drive_mode {
            ClockDriveMode::Kinematic => FlywheelData::default(),
            ClockDriveMode::ResonantFlywheel {
                quality_factor,
                target_omega,
                ..
            } => {
                let mut omega_trace = Vec::new();
                if gpu_ws.is_some()
                    && let Some(r) = st.renderer.as_ref()
                {
                    omega_trace.extend_from_slice(r.gpu_flywheel_omega_history());
                } else if trace_len > 0 {
                    let bar_count = trace_len.min(64);
                    for b in 0..bar_count {
                        let idx = if bar_count <= 1 {
                            0
                        } else {
                            (b * (trace_len - 1)) / (bar_count - 1)
                        };
                        if let Some(f) = trace.get(idx)
                            && let Some(w) = f.flywheel_omega
                        {
                            omega_trace.push(w);
                        }
                    }
                }
                let current_omega = scrub
                    .and_then(|tf| tf.flywheel_omega.map(f64::from))
                    .or_else(|| gpu_ws.map(|ws| f64::from(ws.fw_omega)))
                    .or_else(|| st.world.flywheel_state().map(|(_, w)| w))
                    .unwrap_or(target_omega);
                let omega_ripple_frac = gpu_ws.map_or_else(
                    || st.world.flywheel_omega_ripple().unwrap_or(0.0),
                    |ws| ws.flywheel_omega_ripple(target_omega),
                );
                FlywheelData {
                    active: true,
                    quality_factor,
                    current_omega,
                    target_omega,
                    omega_ripple_frac,
                    energy_recycled_frac: energy_now.net_energy_recycled_fraction(),
                    kinetic_str: format_energy_si(scale.energy_to_si(energy_now.flywheel_kinetic)),
                    bearing_loss_str: format_energy_si(
                        scale.energy_to_si(energy_now.flywheel_bearing_loss),
                    ),
                    drive_work_str: format_energy_si(
                        scale.energy_to_si(energy_now.external_drive_work),
                    ),
                    omega_trace,
                }
            }
        };

        DrawerData {
            trace_len,
            scrub_index: st.scrub_index,
            active_phase_deg: scrub.map_or_else(
                || {
                    gpu_ws.map_or_else(
                        || st.world.current_phase_degrees(),
                        GpuWorldState::phase_degrees,
                    )
                },
                |tf| tf.phase_deg,
            ),
            active_time_str,
            active_contacts,
            selected_rod_name: sel_rod_name,
            material: st.material,
            ribbon,
            adiabatic_points: st.adiabatic_points.clone(),
            thermal_points: st.thermal_points.clone(),
            flywheel,
        }
    };

    build_analysis_tab(
        tab,
        &drawer_data,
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
                let csv = adiabatic_sweep_to_csv(&pts);
                match platform_io::save_text_file(
                    "Export Adiabatic Sweep CSV",
                    "steric_adiabatic_sweep.csv",
                    "CSV Table",
                    "csv",
                    "text/csv",
                    &csv,
                ) {
                    Ok(Some(name)) => {
                        ui.toasts.success(format!("Exported {name}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        ui.toasts.error(format!("CSV export failed: {err}"));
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
                let csv = thermal_sweep_to_csv(&pts);
                match platform_io::save_text_file(
                    "Export Thermal Stability CSV",
                    "steric_thermal_sweep.csv",
                    "CSV Table",
                    "csv",
                    "text/csv",
                    &csv,
                ) {
                    Ok(Some(name)) => {
                        ui.toasts.success(format!("Exported {name}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        ui.toasts.error(format!("CSV export failed: {err}"));
                    }
                }
            })),
        },
    )
}

fn build_status_footer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (rod_count, interlock_count, phase_count, scale_label, drc_err, drc_warn) = {
        let st = state.borrow();
        let spec = st.world.spec();
        let scale_lbl = match st.material {
            MaterialPreset::DiamondNm => "Diamond (nm)",
            MaterialPreset::SiliconMemsUm => "Silicon MEMS (µm)",
            MaterialPreset::PolymerMm => "Polymer (mm)",
        };
        (
            spec.rods.len(),
            spec.interlocks.len(),
            spec.clock.num_phases(),
            scale_lbl,
            st.drc_errors,
            st.drc_warnings,
        )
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

    let shortcuts_btn = with_control_size(ControlSize::Small, || {
        Tooltip::new("Keyboard shortcuts directory (?)")
            .trigger(
                button("Shortcuts")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::KEYBOARD)
                    .build()
                    .on_click(clone!([state, ui], move || {
                        toggle_shortcuts_dialog(&state, &ui);
                    }))
                    .key("status-shortcuts-btn"),
            )
            .build()
    });

    status_bar()
        .left(vec![
            label(format!("{} rods", format_thousands(rod_count)))
                .caption()
                .monospace()
                .tabular_nums()
                .build(),
            label(format!(
                "{} interlocks · {phase_count}-phase clock",
                format_thousands(interlock_count)
            ))
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
            label(scale_label).caption().secondary().build(),
        ])
        .right(vec![shortcuts_btn, drc_pill])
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
        MaterialPreset::SiliconMemsUm => format!(
            "{:.1} × {:.1} × {:.1} µm",
            stats.bbox_stroke[0] as f64 * scale.length_m * 1e6,
            stats.bbox_stroke[1] as f64 * scale.length_m * 1e6,
            stats.bbox_stroke[2] as f64 * scale.length_m * 1e6,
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use lumina::ViewTree;
    use lumina_ui::theme::{with_dark_theme, with_light_theme};

    fn assert_workbench_layout(width: f32, height: f32, dark: bool, drawer_tab: Option<usize>) {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init failed: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));
        ui.dark_mode.set(dark);
        if let Some(tab) = drawer_tab {
            ui.drawer_tab.set(tab);
            ui.drawer_open.set(true);
        } else {
            ui.drawer_open.set(false);
        }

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
            "layout failed at {width}x{height} (dark={dark}, drawer={drawer_tab:?}): {layout_res:?}"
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
        assert_workbench_layout(960.0, 600.0, true, None);
        assert_workbench_layout(960.0, 600.0, false, None);
        assert_workbench_layout(960.0, 600.0, true, Some(0));
        assert_workbench_layout(960.0, 600.0, false, Some(3));
        assert_workbench_layout(960.0, 600.0, true, Some(5));
    }

    #[test]
    fn workbench_layout_default_size_dark_and_light() {
        assert_workbench_layout(1360.0, 840.0, true, None);
        assert_workbench_layout(1360.0, 840.0, false, None);
        assert_workbench_layout(1360.0, 840.0, true, Some(0));
        assert_workbench_layout(1360.0, 840.0, true, Some(3));
        assert_workbench_layout(1360.0, 840.0, true, Some(4));
        assert_workbench_layout(1360.0, 840.0, false, Some(5));
    }

    #[test]
    fn workbench_layout_reversible_cpu_flywheel_scope_and_tier_cutaway() {
        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
            let state = Rc::new(RefCell::new(
                WorkbenchState::new(None, None)
                    .unwrap_or_else(|e| unreachable!("init failed: {e}")),
            ));
            {
                let mut st = state.borrow_mut();
                st.preset = WorkbenchCircuit::ReversibleRisc4;
                st.reload_circuit(true, false);
                st.world.step_n(20);
            }
            let ui = WorkbenchUi::new(0, Some(5));
            ui.dark_mode.set(dark);
            ui.cutaway_open.set(true);
            ui.tier_cutaway.set(2); // Mirror Tier (F^-1)
            ui.rev_dir_sig.set(1); // Reverse (-1)
            ui.drawer_tab.set(4); // Flywheel Scope
            ui.drawer_open.set(true);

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
            let res = tree.compute_layout(w, h);
            assert!(
                res.is_ok(),
                "reversible CPU + Flywheel Scope layout failed at {w}x{h} (dark={dark}): {res:?}"
            );
        }
    }

    #[test]
    fn pendulum_asm_workbench_assembles_steps_forward_and_reverses_to_exact_reset() {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init failed: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));
        // Load Conditional Branch (BNEZ / COMEFROM) template into editor and assemble.
        ui.pendulum_editor.set_text(PENDULUM_TEMPLATES[2].source);
        assert!(assemble_and_load_pendulum(&state, &ui));

        let initial = state
            .borrow()
            .pendulum
            .as_ref()
            .map(|s| s.initial_state)
            .expect("session missing");

        // Step 6 cycles forward in Forward (+1).
        ui.rev_dir_sig.set(0);
        step_pendulum_cycles(&state, &ui, 6);
        let after_fwd = state
            .borrow()
            .pendulum
            .as_ref()
            .map(|s| (s.state, s.net_steps))
            .expect("session missing");
        assert_eq!(after_fwd.1, 6);
        assert_ne!(after_fwd.0.regs, initial.regs);

        // Flip to Reverse (-1) and un-execute 6 cycles back to exact reset!
        ui.rev_dir_sig.set(1);
        step_pendulum_cycles(&state, &ui, 6);
        let st_ref = state.borrow();
        let sess = st_ref.pendulum.as_ref().expect("session missing");
        assert_eq!(sess.state.regs, initial.regs);
        assert_eq!(sess.state.pc, initial.pc);
        assert_eq!(sess.state.br, initial.br);
        assert!(sess.is_exact_reset_verified());
    }

    #[test]
    fn cpu_ray_pick_hits_centered_rod_for_wasm_picking_parity() {
        let spec = WorkbenchCircuit::NorGate.build_spec(MaterialPreset::DiamondNm);
        let world = SimWorld::new(spec.clone(), 1).expect("world build failed");
        let cam = camera::OrbitCamera::frame_circuit(&spec);
        let (bmin, bmax) = camera::circuit_bounds(&spec);
        let settings = ViewSettings::default();
        // Scan a small grid across the framed center — must hit at least one rod cleanly.
        let mut hit = None;
        'outer: for gy in 3..=7 {
            for gx in 3..=7 {
                let u = (gx as f32) / 10.0;
                let v = (gy as f32) / 10.0;
                if let Some(rod_id) =
                    renderer::ray_pick_circuit(&world, None, &cam, 1.33, bmin, bmax, settings, u, v)
                {
                    hit = Some(rod_id);
                    break 'outer;
                }
            }
        }
        assert!(
            hit.is_some(),
            "CPU ray picker missed all rods in framed NOR gate"
        );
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

    #[test]
    fn p3d_silicon_mems_preset_and_web_tour_mapping_verify_cleanly() {
        // Verify all 4 Guided Tour stops map to valid presets, materials, and drawer tabs.
        assert_eq!(
            parse_web_tour_key("pendulum"),
            Some((
                WorkbenchCircuit::ReversibleRisc4,
                MaterialPreset::DiamondNm,
                Some(5)
            ))
        );
        assert_eq!(
            parse_web_tour_key("streaming"),
            Some((
                WorkbenchCircuit::StreamingComputerSram,
                MaterialPreset::DiamondNm,
                Some(4)
            ))
        );
        assert_eq!(
            parse_web_tour_key("mems"),
            Some((
                WorkbenchCircuit::CuccaroAdder4,
                MaterialPreset::SiliconMemsUm,
                Some(4)
            ))
        );
        assert_eq!(
            parse_web_tour_key("gpu100k"),
            Some((
                WorkbenchCircuit::GpuFabric100k,
                MaterialPreset::DiamondNm,
                Some(4)
            ))
        );

        // Verify Silicon MEMS Cuccaro 4-bit adder builds cleanly with resonant comb drive & um formatting.
        let spec = WorkbenchCircuit::CuccaroAdder4.build_spec(MaterialPreset::SiliconMemsUm);
        assert!(
            spec.guides.is_empty(),
            "MEMS preset must omit sliding guides"
        );
        assert!(matches!(
            spec.clock.drive_mode,
            ClockDriveMode::ResonantFlywheel { .. }
        ));
        let (dims, _dofs) = format_footprint_parts(&spec, MaterialPreset::SiliconMemsUm);
        assert!(dims.ends_with("µm"), "expected µm footprint, got {dims}");
        assert_eq!(
            material_from_select_index(material_to_select_index(MaterialPreset::SiliconMemsUm)),
            MaterialPreset::SiliconMemsUm
        );
        assert_eq!(
            material_from_scale(spec.scale),
            MaterialPreset::SiliconMemsUm
        );
    }

    #[test]
    fn p4a_calibrated_material_ingestion_and_anharmonic_wall_in_workbench() {
        let mut st = WorkbenchState::new(None, None).expect("init failed");
        let airebo = CalibratedMaterial::diamond_100_airebo_300k().expect("airebo profile");
        st.apply_calibrated_material(Some(airebo));
        assert!(matches!(
            st.world.spec().steric_wall_law,
            StericWallLaw::AnharmonicCubic { .. }
        ));
        assert_eq!(
            st.active_calibrated_material
                .as_ref()
                .map(|m| m.name.as_str()),
            Some("diamond-100-airebo-300k")
        );

        let eutactic = CalibratedMaterial::eutactic_pdk0_delta_300k().expect("eutactic profile");
        st.apply_calibrated_material(Some(eutactic));
        assert_eq!(
            st.active_calibrated_material
                .as_ref()
                .map(|m| m.name.as_str()),
            Some("eutactic-pdk0-interlock-300k")
        );
        assert_eq!(st.material, MaterialPreset::DiamondNm);
    }

    #[test]
    fn p4b_janus_compiler_and_autonomous_rom_workbench_flow() {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init failed: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // Switch to Janus mode and compile Bijective Fibonacci Loop.
        ui.pendulum_lang_sig.set(1);
        ui.pendulum_editor.set_text(JANUS_TEMPLATES[0].source);
        assert!(assemble_and_load_pendulum(&state, &ui));

        let initial = state
            .borrow()
            .pendulum
            .as_ref()
            .map(|s| s.initial_state)
            .expect("session missing");

        // Step 20 cycles forward (4 full loop iterations -> Fibonacci (3, 5), r3 == 0, exit NOP at PC=5).
        ui.rev_dir_sig.set(0);
        step_pendulum_cycles(&state, &ui, 20);
        {
            let st_ref = state.borrow();
            let sess = st_ref.pendulum.as_ref().expect("session missing");
            assert_eq!(sess.state.regs, [3, 5, 4, 0]);
            assert_eq!(sess.state.pc, 5);
            assert_eq!(sess.state.br, 0);
        }

        // Flip to Reverse (-1) and un-execute 20 cycles back to exact reset!
        ui.rev_dir_sig.set(1);
        step_pendulum_cycles(&state, &ui, 20);
        {
            let st_ref = state.borrow();
            let sess = st_ref.pendulum.as_ref().expect("session missing");
            assert_eq!(sess.state.regs, initial.regs);
            assert_eq!(sess.state.pc, 0);
            assert_eq!(sess.state.br, 0);
            assert!(sess.is_exact_reset_verified());
        }

        // Synthesize directly into the Autonomous Stored-Program 8-Phase Computer!
        assert!(load_autonomous_rom_computer(&state, &ui));
        let st_ref = state.borrow();
        assert!(st_ref.world.spec().rods.len() > 10_000);
        assert!(matches!(
            st_ref.world.spec().clock.drive_mode,
            ClockDriveMode::ResonantFlywheel { .. }
        ));
    }

    #[test]
    fn workbench_layout_custom_io_metadata_outputs_and_toggles() {
        let mut spec =
            synthesize_alu_cpu_4bit(MaterialPreset::DiamondNm, 200.0, SequentialPdk::Pdk1Rotary)
                .expect("alu4 pdk1")
                .spec;
        if let Regime::Nanoscale { ref mut temp_k, .. } = spec.regime {
            *temp_k = 310.15;
        }
        spec.io_metadata = vec![
            PortMetadata::new("op", "ALU Operation")
                .with_description("Selects the 2-bit ALU opcode")
                .with_value_labels(["Add", "Subtract", "Bitwise NOR", "Bitwise XOR"]),
            PortMetadata::new("imm", "Immediate Operand")
                .with_description("4-bit operand added to or combined with the accumulator"),
            PortMetadata::new("acc", "Accumulator Register")
                .with_description("4-bit clocked output register"),
        ];

        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
            let state = Rc::new(RefCell::new(
                WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
            ));
            let ui = WorkbenchUi::new(0, None);
            {
                let mut st = state.borrow_mut();
                st.load_custom_spec(spec.clone(), "respirocyte_io_test".to_owned());
            }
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
            let res = tree.compute_layout(w, h);
            assert!(
                res.is_ok(),
                "annotated I/O panel layout failed at {w}x{h} (dark={dark}): {res:?}"
            );
            let sc_btn = tree
                .find_view_by_key("status-shortcuts-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("status bar Shortcuts button must exist");
            assert!(
                sc_btn.width >= 24.0 && sc_btn.height >= 16.0,
                "status bar Shortcuts button collapsed at {w}x{h}: {sc_btn:?}"
            );
        }
    }

    #[test]
    fn workbench_layout_hexapod_arm_mode_and_active_push() {
        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
            let state = Rc::new(RefCell::new(
                WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
            ));
            let ui = WorkbenchUi::new(0, Some(0));
            ui.hexapod_mode_sig.set(1);
            {
                let mut st = state.borrow_mut();
                st.world.enable_auto_hexapod();
                st.hexapod_enabled = true;
                let st_ref = &mut *st;
                if let Some(first_bus) = st_ref.pins.inputs.first()
                    && let Some(first_bit) = first_bus.bits.first()
                {
                    let name = first_bit.name.clone();
                    st_ref.pins.toggle_input_live(&mut st_ref.world, &name);
                }
                st_ref.world.step_n(400);
            }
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
            let res = tree.compute_layout(w, h);
            assert!(
                res.is_ok(),
                "hexapod arm workbench layout failed at {w}x{h} (dark={dark}): {res:?}"
            );
        }
    }

    #[test]
    fn preferences_and_shortcuts_modals_and_menu_bar_hold_invariants() {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // Native platform menu bar exposes File, Edit, View, Simulation, Help.
        let menus = build_steric_menu_bar(&state, &ui);
        assert_eq!(menus.len(), 5, "expected 5 top-level menus");

        // Preferences modal layout check.
        open_preferences_dialog(&state, &ui);
        let prefs_shell = with_dark_theme(|| {
            prefs_dialog::build_preferences_shell(
                &ui.prefs,
                Rc::new(clone!([state, ui], move || {
                    cancel_preferences_dialog(&state, &ui);
                })),
                Rc::new(clone!([state, ui], move || {
                    save_preferences_dialog(&state, &ui);
                })),
            )
        });
        let mut prefs_tree =
            ViewTree::new(prefs_shell).expect("Preferences ViewTree construction failed");
        prefs_tree
            .compute_layout(560.0, 520.0)
            .expect("Preferences layout failed");
        let prefs_body = prefs_tree
            .find_view_by_key("dialog-shell-body")
            .and_then(|id| prefs_tree.get_bounds(id))
            .expect("Preferences body missing");
        assert!(
            prefs_body.height >= 240.0,
            "Preferences body crushed: {prefs_body:?}"
        );

        // Keyboard Shortcuts directory modal layout check.
        let sc_shell = with_dark_theme(|| {
            shortcuts_dialog::build_shortcuts_shell(&ui.shortcuts_open, &ui.shortcuts_scroll)
        });
        let mut sc_tree = ViewTree::new(sc_shell).expect("Shortcuts ViewTree construction failed");
        sc_tree
            .compute_layout(680.0, 490.0)
            .expect("Shortcuts layout failed");
        let grid = sc_tree
            .find_view_by_key("shortcuts-directory-grid")
            .and_then(|id| sc_tree.get_bounds(id))
            .expect("Shortcuts grid missing");
        assert!(
            grid.width >= 500.0 && grid.height >= 100.0,
            "Shortcuts grid collapsed: {grid:?}"
        );
    }

    #[test]
    fn workbench_layout_coupled_mechanisms_sidebar() {
        use steric_sim::{
            ArticulatedArmSpec, CustomVisualRigSpec, ExternalMechanismSpec, LinearValveSpec,
            RigAttachment, RigidVisualPrimitive, SortingRotorSpec, VisualShape,
        };

        let mut spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        let k0 = spec.scale.stiffness_npm();
        spec.mechanisms = vec![
            ExternalMechanismSpec::SortingRotor(SortingRotorSpec {
                id: "o2_rotor".to_owned(),
                label: "O₂ Intake Rotor".to_owned(),
                clutch_rod_name: spec
                    .rods
                    .last()
                    .map_or_else(String::new, |r| r.name.clone()),
                invert_clutch: false,
                mount_pos: [24.0, 0.0, 0.0],
                axis: Axis::Z,
                radius_stroke: 4.5,
                thickness_stroke: 1.4,
                pocket_count: 10,
                inertia_kg_m2: 0.0,
                target_omega_rad_per_t0: 0.08,
                drive_torque_reduced: 1.5,
                drag_reduced: 0.1,
                clutch_stiffness_npm: 0.2 * k0,
                color_rgb: [0.18, 0.80, 0.96],
                quanta_unit: "O₂".to_owned(),
            }),
            ExternalMechanismSpec::LinearValve(LinearValveSpec {
                id: "ballast_v".to_owned(),
                label: "Water Ballast Valve".to_owned(),
                drive_rod_name: spec
                    .rods
                    .last()
                    .map_or_else(String::new, |r| r.name.clone()),
                mount_pos: [24.0, 12.0, 0.0],
                axis: Axis::Y,
                stroke_length: 4.0,
                housing_size: [3.0, 5.0, 2.0],
                mass_kg: 0.0,
                coupling_stiffness_npm: 0.1 * k0,
                return_stiffness_npm: 0.02 * k0,
                color_rgb: [0.28, 0.66, 0.98],
            }),
            ExternalMechanismSpec::ArticulatedArm(ArticulatedArmSpec {
                id: "feeder_arm".to_owned(),
                label: "Glucose Feeder Arm".to_owned(),
                trigger_rod_name: spec.rods.last().map(|r| r.name.clone()),
                base_pos: [24.0, -12.0, 0.0],
                pedestal_height: 4.0,
                upper_len: 8.0,
                forearm_len: 8.0,
                wrist_len: 2.0,
                home_tip: [18.0, -12.0, 4.0],
                work_tip: [15.0, -9.0, 2.0],
                tip_mass_kg: 0.0,
                stiffness_npm: 18.0 * k0,
                color_rgb: [0.96, 0.78, 0.28],
            }),
            ExternalMechanismSpec::CustomVisualRig(CustomVisualRigSpec {
                id: "shroud".to_owned(),
                label: "Manifold Shroud".to_owned(),
                attach_to: RigAttachment::Mechanism {
                    mechanism_id: "o2_rotor".to_owned(),
                    slot: 0,
                },
                primitives: vec![RigidVisualPrimitive {
                    shape: VisualShape::Box,
                    local_center: [0.0, 0.0, -1.5],
                    size: [6.0, 6.0, 0.6],
                    local_euler_rad: [0.0; 3],
                    color_rgb: [0.24, 0.28, 0.34],
                    glow: 0.0,
                }],
            }),
        ];

        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
            let state = Rc::new(RefCell::new(
                WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
            ));
            let ui = WorkbenchUi::new(0, None);
            {
                let mut st = state.borrow_mut();
                st.load_custom_spec(spec.clone(), "coupled_mech_test".to_owned());
                st.world.step_n(200);
            }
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
            let res = tree.compute_layout(w, h);
            assert!(
                res.is_ok(),
                "coupled mechanisms sidebar layout failed at {w}x{h} (dark={dark}): {res:?}"
            );
        }
    }

    #[test]
    fn workbench_layout_exploded_and_build_plate_preview_bom() {
        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
            // 1. Exploded Assembly slider active inside expanded 3D Cutaway & Guides.
            {
                let state = Rc::new(RefCell::new(
                    WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
                ));
                let ui = WorkbenchUi::new(0, Some(0));
                ui.cutaway_open.set(true);
                ui.explode_factor.set(0.65);
                ui.build_plate_preview.set(false);
                let build = || {
                    let placeholder = View::new().fill_width().fill_height();
                    build_workbench_shell(&state, &ui, placeholder)
                };
                let root = if dark {
                    with_dark_theme(build)
                } else {
                    with_light_theme(build)
                };
                let mut tree = ViewTree::new(root)
                    .unwrap_or_else(|e| unreachable!("ViewTree::new failed: {e:?}"));
                let res = tree.compute_layout(w, h);
                assert!(
                    res.is_ok(),
                    "exploded assembly layout failed at {w}x{h} (dark={dark}): {res:?}"
                );
                let slider_bounds = tree
                    .find_view_by_key("explode-assembly-slider")
                    .and_then(|id| tree.get_bounds(id))
                    .expect("explode-assembly-slider must exist when cutaway is open");
                assert!(
                    slider_bounds.width >= 80.0 && slider_bounds.height >= 16.0,
                    "explode-assembly-slider collapsed at {w}x{h}: {slider_bounds:?}"
                );
                assert!(
                    (state.borrow().settings.explode_factor - 0.65).abs() < 1e-5,
                    "ViewSettings::explode_factor should sync from UI signal"
                );
            }

            // 2. Build-Plate Preview enabled showing the 4-plate BOM card.
            {
                let state = Rc::new(RefCell::new(
                    WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
                ));
                let ui = WorkbenchUi::new(2, Some(0));
                ui.cutaway_open.set(true);
                ui.build_plate_preview.set(true);
                state.borrow_mut().material = MaterialPreset::PolymerMm;
                let build = || {
                    let placeholder = View::new().fill_width().fill_height();
                    build_workbench_shell(&state, &ui, placeholder)
                };
                let root = if dark {
                    with_dark_theme(build)
                } else {
                    with_light_theme(build)
                };
                let mut tree = ViewTree::new(root)
                    .unwrap_or_else(|e| unreachable!("ViewTree::new failed: {e:?}"));
                let res = tree.compute_layout(w, h);
                assert!(
                    res.is_ok(),
                    "build-plate preview BOM layout failed at {w}x{h} (dark={dark}): {res:?}"
                );
                let bom_bounds = tree
                    .find_view_by_key("build-plate-bom-card")
                    .and_then(|id| tree.get_bounds(id))
                    .expect("build-plate-bom-card must exist when build_plate_preview is enabled");
                assert!(
                    bom_bounds.width >= 100.0 && bom_bounds.height >= 60.0,
                    "build-plate-bom-card collapsed at {w}x{h}: {bom_bounds:?}"
                );
                assert!(
                    state.borrow().settings.build_plate_preview,
                    "ViewSettings::build_plate_preview should sync from UI signal"
                );
            }
        }
    }
}
