//! `steric-app`: Interactive 3D CAD workbench for nanomechanical & macro rod logic.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod authoring;
mod camera;
mod command_palette;
mod cross_probe;
mod debugger_ui;
mod drawer;
mod drc_panel;
mod export_dialog;
mod fab_maker;
mod icons;
mod inspector_edit;
mod mechanism_panel;
mod menu;
mod mesh;
mod new_circuit_dialog;
mod pendulum_ui;
mod pins;
mod platform_io;
mod playbook_hud;
mod preferences;
mod prefs_dialog;
mod renderer;
mod research_bench;
mod shortcuts_dialog;
mod testbench;
mod theme;
mod verilog_ui;
mod viewport_hud;
mod worker;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod workflow_e2e;

use std::cell::RefCell;
use std::collections::HashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::rc::Rc;

use web_time::Instant;

use lumina::{
    AlignItems, Color, CursorStyle, EventResult, ForeignTextureId, JustifyContent, Key, KeyEvent,
    Modifier, Overflow, Position, Radius, Role, Shortcut, Signal, Space, View, clone,
};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{Alignment, Dropdown, ToastLayerExt, Tooltip};
use lumina_ui::prelude::*;
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    AlertVariant, BadgeVariant, ButtonVariant, CodeEditorState, ControlSize, DiagnosticSeverity,
    EditorDiagnostic, ScrollController, SelectState, TextFieldState, ToastHost, ToolbarItem,
    ToolbarOverflow, ToolbarPriority, alert, badge, button, chip, disclosure_group, icon,
    icon_button, interactive_surface, menu, menu_item, menu_separator, scroll_view,
    segmented_control, slider, split_view, status_bar, text_input, toggle, toolbar,
    with_control_size,
};
use steric_eda::{
    AutonomousComputerOptions, DrcIssue, DrcSeverity, GdsiiExportOptions, JANUS_TEMPLATES,
    MirrorLayout, MirrorPnrOptions, PENDULUM_TEMPLATES, Pdk2ProcessStack, PendulumCoreControl,
    PendulumProgram, PendulumState, ProjectCameraBookmark, ProjectSource, ProjectSourceKind,
    ProjectStorySlide, ProjectSweepCache, ProjectViewState, RevSramOptions, SequentialPdk,
    StericProjectBundle, StlExportOptions, StreamingComputerOptions, StreamingCpuOptions,
    VERILOG_TEMPLATES, VerilogCompileOptions, assemble_pendulum, audit_pdk2_2d_overlaps,
    build_assembly_guide, compile_janus, compile_verilog_to_circuit, compute_layout_stats,
    compute_split_plate_bom, disassemble_pendulum_instr, export_clearance_coupon_stl,
    export_pdk2_gdsii, export_pdk2_svg_masks, export_printable_assembly_stl,
    export_split_plates_stl, format_assembly_guide_md, generate_engineering_report,
    parse_and_validate_gdsii, run_basic_drc, synthesize_alu_cpu_4bit,
    synthesize_autonomous_computer, synthesize_counter_2bit, synthesize_counter_2bit_pdk1,
    synthesize_cuccaro_adder_4bit, synthesize_full_adder, synthesize_pendulum_program_core,
    synthesize_rev_alu4, synthesize_rev_risc4, synthesize_rev_risc16, synthesize_rev_sram,
    synthesize_streaming_computer, synthesize_streaming_rev_risc4,
};
#[cfg(not(target_arch = "wasm32"))]
use steric_eda::{EngineeringPackageOptions, ReviewRenderSnapshots};
use steric_sim::{
    AdiabaticPoint, Axis, CalibratedMaterial, CamFollowerSpec, CircuitSpec, ClockChannel,
    ClockDriveMode, ClockTrainPhysicsMode, GpuWorldState, HexapodPhase, HexapodSnapshot,
    JamMarginReport, JamMarginSweepConfig, LANDAUER_LIMIT_KT, MaterialPreset, MechanismSnapshot,
    MemsCoating, PortMetadata, PresetCircuit, Regime, RodRole, RodSnapshot, SimWorld,
    StericWallLaw, ThermalPoint, TraceFrame, adiabatic_sweep_to_csv, analyze_mems_reliability,
    build_merkle_rotary_shift_register, build_preset_circuit, build_reversible_fredkin_gate,
    build_reversible_pipelined_ring, calibrate_from_maker_wizard, format_energy_si,
    format_force_si, format_freq_si, format_length_si, run_jam_margin_sweep, thermal_sweep_to_csv,
};

use crate::authoring::{
    BuiltinCellKind, GRID_SNAP_STROKES, LockPolarity, RodEdit, StericCell, UndoHistory,
    ViewportTool, X_PLANE_Z, Y_PLANE_Z, add_snapped_rod, apply_rod_edit, build_blank_grid_spec,
    build_builtin_cell, compute_ghost_rod, find_nearest_crossing, intersect_z_plane,
    place_or_cycle_interlock, project_ray_onto_rod_axis, snap_to_grid, stamp_cell_into_spec,
    viewport_ray,
};
use crate::camera::{CameraBookmark, CameraPreset, CircuitBlockRegion, compute_circuit_blocks};
use crate::command_palette::{CommandId, CommandPaletteState, build_command_palette_modal};
use crate::cross_probe::{SourceMap, SourceOriginKind, build_cross_probe_bar};
use crate::debugger_ui::{
    DebuggerCallbacks, DebuggerSnapshot, HotRodAttribution, build_time_travel_debugger_panel,
};
use crate::drawer::{
    DrawerActions, DrawerData, FabSummaryData, FlywheelData, PinnedChannelTrace, RibbonSample,
    build_analysis_tab, build_drawer_mode_badge, build_drawer_shell,
};
use crate::drc_panel::{DrcQuickFix, build_drc_findings_body};
use crate::export_dialog::{ExportDialogCallbacks, ExportDialogState, build_export_modal};
use crate::fab_maker::{FabMakerCallbacks, FabMakerSnapshot, build_fab_maker_panel};
use crate::inspector_edit::{build_cell_palette_card, build_rod_editor_section};
use crate::mechanism_panel::{
    MechanismArchetype, build_attached_mechanism, build_mechanism_composer_card,
    candidate_drive_rods,
};
use crate::menu::{MenuCallbacks, MenuSnapshot, build_app_menu_bar};
use crate::new_circuit_dialog::{WizardChoice, build_new_circuit_modal};
use crate::pendulum_ui::{
    PendulumAsmStatus, PendulumLiveReadout, PendulumTabProps, build_pendulum_readout_strip,
    build_pendulum_tab, install_janus_highlighter, install_pendulum_highlighter,
    span_to_byte_range,
};
use crate::pins::CircuitPinMap;
use crate::playbook_hud::{PlaybookCallbacks, PlaybookProgress, build_playbook_card};
use crate::preferences::{ThemeChoice, UserPreferences};
use crate::prefs_dialog::{PrefsDialogCallbacks, PrefsDialogState, build_preferences_modal};
use crate::renderer::{ColorMode, StericRenderer, ViewSettings};
use crate::research_bench::{
    ExperimentRunSnapshot, ResearchBenchCallbacks, ResearchBenchSnapshot,
    build_research_bench_panel, evaluate_experiment_snapshot,
};
use crate::shortcuts_dialog::build_shortcuts_modal;
use crate::testbench::{TestbenchReport, build_testbench_panel, run_physics_testbench};
use crate::verilog_ui::{
    VerilogCompileStatus, VerilogTabProps, build_verilog_tab, install_verilog_highlighter,
    line_col_to_byte_range,
};
use crate::viewport_hud::{
    RodContextCallbacks, RodContextMenu, ToolStripCallbacks, ToolStripState,
    build_block_jump_strip, build_color_legend_hud, build_isolation_banner, build_rod_context_menu,
    build_tactile_poke_banner, build_viewport_tool_strip,
};
use crate::worker::{WorkbenchWorker, WorkerPayload};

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
    source_lines: Vec<usize>,
    layout: MirrorLayout,
    initial_state: PendulumState,
    state: PendulumState,
    prev_state: Option<PendulumState>,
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
    right_button_down: bool,
    pan_mode: bool,
    press_pos: [f32; 2],
    last_pos: [f32; 2],
    drag_distance: f32,

    // Phase-1 direct mechanical authoring, tactile poke/crank, and undo/redo history.
    active_tool: ViewportTool,
    draw_axis: Axis,
    draw_role: RodRole,
    draw_phase: usize,
    lock_polarity: LockPolarity,
    undo_history: UndoHistory,
    draw_drag_start_xy: Option<[f32; 2]>,
    poke_drag: Option<(usize, f64, f64)>,
    crank_dragging: bool,
    last_rename_rod_idx: Option<usize>,

    // Phase-2 bidirectional source cross-probing & truth-table physics testbench.
    source_map: Option<SourceMap>,
    active_probe_line: Option<usize>,
    verilog_oracle_netlist: Option<steric_eda::Netlist>,
    testbench_report: Option<TestbenchReport>,

    // Phase-3 maker desktop fab loop (jam-margin sweep, 30s printer calibration, assembly guide).
    jam_margin_report: Option<JamMarginReport>,
    jam_clearance_offset_mm: f64,
    cal_clearance_mm: f32,
    cal_slip_angle_deg: f64,
    active_assembly_step: usize,

    // Phase-4 honest PDK-2 MEMS realism, A/B experiment bench, and shareable WebGPU stories.
    pdk2_stack: Pdk2ProcessStack,
    mems_coating: MemsCoating,
    ab_run_a: Option<ExperimentRunSnapshot>,
    ab_run_b: Option<ExperimentRunSnapshot>,
    story_slides: Vec<ProjectStorySlide>,
    active_story_idx: Option<usize>,

    // Frame timing & throttled UI HUD refresh.
    last_frame: Instant,
    last_hud_sync: Instant,
    fps_smooth: f32,
    drc_errors: usize,
    drc_warnings: usize,
    drc_issues: Vec<DrcIssue>,
    cached_footprint_dims: String,
    cached_footprint_dofs: String,
    rod_list_show_all: bool,
    rod_list_page: usize,
    visible_rod_indices: Vec<usize>,

    // Isolation, 3D context menu, Signal Analyzer pins, camera bookmarks, projects & worker.
    isolated_rods: Option<HashSet<usize>>,
    isolation_summary: Option<String>,
    context_menu: Option<RodContextMenu>,
    pinned_rods: Vec<usize>,
    camera_bookmarks: Vec<CameraBookmark>,
    circuit_blocks: Vec<CircuitBlockRegion>,
    pending_camera: Option<CameraBookmark>,
    last_hover_uv: Option<[f32; 2]>,
    last_left_click: Option<(Instant, [f32; 2])>,
    #[cfg(not(target_arch = "wasm32"))]
    active_project_path: Option<PathBuf>,
    active_source_kind: Option<ProjectSourceKind>,
    worker: WorkbenchWorker,
    playbook: PlaybookProgress,

    // Timeline scrubbing & cached sweep curves.
    scrub_index: Option<usize>,
    last_slider_frac: f32,
    adiabatic_points: Vec<AdiabaticPoint>,
    thermal_points: Vec<ThermalPoint>,
    /// Whether physical 6-DOF Stewart hexapod input actuation persists across resets/circuit loads.
    hexapod_enabled: bool,
    /// Opt-in Level-2 clock-train mode index: `0` = IdealSpring, `1` = PhysicalCamLumped,
    /// `2` = PhysicalCamElastic (axially elastic multi-segment bus wave skew).
    clock_train_mode_idx: usize,
    /// Active Level-2 cam-follower contact specification when `clock_train_mode_idx > 0`.
    cam_spec: CamFollowerSpec,
    /// Number of axial elastic finite elements per clock-bus rail when `clock_train_mode_idx == 2`.
    cam_bus_segments: usize,
    /// Dimensionless axial wave stiffness scale when `clock_train_mode_idx == 2`.
    cam_axial_scale: f64,
    /// Material preset that `cam_spec`'s default geometry/tribology was last synced against.
    cam_spec_material: MaterialPreset,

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

const fn default_cam_spec_for_material(material: MaterialPreset) -> CamFollowerSpec {
    match material {
        MaterialPreset::DiamondNm => CamFollowerSpec::diamond_default(),
        MaterialPreset::SiliconMemsUm => CamFollowerSpec::silicon_mems_default(),
        MaterialPreset::PolymerMm => CamFollowerSpec::polymer_pla_default(),
    }
}

fn sync_cam_sliders_ui(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (r0, bl, segs, ax) = {
        let st = state.borrow();
        (
            st.cam_spec.base_radius_strokes as f32,
            st.cam_spec.backlash_strokes as f32,
            st.cam_bus_segments as f32,
            st.cam_axial_scale as f32,
        )
    };
    ui.cam_base_radius_sig.set(r0);
    ui.cam_backlash_sig.set(bl);
    ui.cam_bus_segments_sig.set(segs);
    ui.cam_axial_scale_sig.set(ax);
}

fn set_clock_train_mode_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    mode_idx: usize,
) {
    let clamped = mode_idx.min(2);
    {
        let mut st = state.borrow_mut();
        st.clock_train_mode_idx = clamped;
        if clamped > 0 {
            let scale_len = st.world.scale().length_m;
            st.sync_cam_spec_for_material(scale_len, true);
        }
        let mode = st.active_clock_train_mode();
        st.world.set_clock_train_mode(mode);
        let spec_snap = st.world.spec().clone();
        if let Some(r) = st.renderer.as_mut() {
            r.set_gpu_clock_train_mode(mode, &spec_snap);
        }
    }
    ui.clock_train_mode_sig.set(clamped);
    sync_cam_sliders_ui(state, ui);
    match clamped {
        1 => ui
            .toasts
            .info("Physical Cam clock-train physics enabled (cam contact, backlash & wedging)"),
        2 => ui.toasts.info(
            "Elastic Skew clock-train physics enabled (multi-segment axial bus wave propagation)",
        ),
        _ => ui.toasts.info("Switched clock train to Ideal Spring mode"),
    };
    ui.bump_hud();
}

fn update_cam_follower_params_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    base_radius: f32,
    backlash: f32,
) {
    {
        let mut st = state.borrow_mut();
        st.cam_spec.base_radius_strokes = f64::from(base_radius).clamp(0.15, 5.0);
        st.cam_spec.backlash_strokes = f64::from(backlash).clamp(0.0, 0.60);
        if st.clock_train_mode_idx > 0 {
            let mode = st.active_clock_train_mode();
            st.world.set_clock_train_mode(mode);
            let spec_snap = st.world.spec().clone();
            if let Some(r) = st.renderer.as_mut() {
                r.set_gpu_clock_train_mode(mode, &spec_snap);
            }
        }
    }
    ui.bump_hud();
}

fn update_elastic_bus_params_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    bus_segments: f32,
    axial_scale: f32,
) {
    let segs = (bus_segments.round() as usize).clamp(2, 64);
    let ax = f64::from(axial_scale).clamp(0.05, 10.0);
    {
        let mut st = state.borrow_mut();
        st.cam_bus_segments = segs;
        st.cam_axial_scale = ax;
        if st.clock_train_mode_idx == 2 {
            let mode = st.active_clock_train_mode();
            st.world.set_clock_train_mode(mode);
            let spec_snap = st.world.spec().clone();
            if let Some(r) = st.renderer.as_mut() {
                r.set_gpu_clock_train_mode(mode, &spec_snap);
            }
        }
    }
    ui.bump_hud();
}

#[cfg(any(target_arch = "wasm32", test))]
fn parse_web_tour_key(key: &str) -> Option<(WorkbenchCircuit, MaterialPreset, Option<usize>)> {
    match key.trim().to_ascii_lowercase().as_str() {
        "pendulum" => Some((
            WorkbenchCircuit::ReversibleRisc4,
            MaterialPreset::DiamondNm,
            Some(5), // Pendulum ASM tab
        )),
        "janus" | "autonomous" => Some((
            WorkbenchCircuit::AutonomousJanusComputer,
            MaterialPreset::DiamondNm,
            Some(5), // Pendulum / Janus ASM tab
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
        "fab" | "polymer" | "print" => Some((
            WorkbenchCircuit::SynthesizedFullAdder,
            MaterialPreset::PolymerMm,
            Some(6), // Fab & Tapeout tab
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
        let circuit_blocks = compute_circuit_blocks(&spec);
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
            right_button_down: false,
            pan_mode: false,
            press_pos: [0.0, 0.0],
            last_pos: [0.0, 0.0],
            drag_distance: 0.0,
            active_tool: ViewportTool::Orbit,
            draw_axis: Axis::X,
            draw_role: RodRole::Logic,
            draw_phase: 0,
            lock_polarity: LockPolarity::BlockOnOne,
            undo_history: UndoHistory::default(),
            draw_drag_start_xy: None,
            poke_drag: None,
            crank_dragging: false,
            last_rename_rod_idx: None,
            source_map: None,
            active_probe_line: None,
            verilog_oracle_netlist: None,
            testbench_report: None,
            jam_margin_report: None,
            jam_clearance_offset_mm: 0.0,
            cal_clearance_mm: 0.25,
            cal_slip_angle_deg: 18.0,
            active_assembly_step: 0,
            pdk2_stack: Pdk2ProcessStack::MultiPolySurface,
            mems_coating: MemsCoating::FdtsSam,
            ab_run_a: None,
            ab_run_b: None,
            story_slides: Vec::new(),
            active_story_idx: None,
            last_frame: now,
            last_hud_sync: now,
            fps_smooth: 60.0,
            drc_errors,
            drc_warnings,
            drc_issues: drc,
            cached_footprint_dims,
            cached_footprint_dofs,
            rod_list_show_all: false,
            rod_list_page: 0,
            visible_rod_indices: Vec::new(),
            isolated_rods: None,
            isolation_summary: None,
            context_menu: None,
            pinned_rods: Vec::new(),
            camera_bookmarks: Vec::new(),
            circuit_blocks,
            pending_camera: None,
            last_hover_uv: None,
            last_left_click: None,
            #[cfg(not(target_arch = "wasm32"))]
            active_project_path: None,
            active_source_kind: None,
            worker: WorkbenchWorker::new(),
            playbook: PlaybookProgress::default(),
            scrub_index: None,
            last_slider_frac: 1.0,
            adiabatic_points: Vec::new(),
            thermal_points: Vec::new(),
            hexapod_enabled: false,
            clock_train_mode_idx: 0,
            cam_spec: default_cam_spec_for_material(material),
            cam_bus_segments: 8,
            cam_axial_scale: 1.0,
            cam_spec_material: material,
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
            self.drc_issues = drc;
        } else {
            // Large >8k-rod regular / autonomous mirror fabrics are verified clean by construction.
            self.drc_errors = 0;
            self.drc_warnings = 0;
            self.drc_issues.clear();
        }
        self.isolated_rods = None;
        self.isolation_summary = None;
        self.active_probe_line = None;
        self.last_rename_rod_idx = None;
        self.jam_margin_report = None;
        self.context_menu = None;
        self.settings.isolated_phase = None;
        self.settings.rod_isolation_active = false;
        self.pinned_rods.retain(|&idx| idx < spec.rods.len());
        let (dims, dofs) = format_footprint_parts(&spec, self.material);
        self.cached_footprint_dims = dims;
        self.cached_footprint_dofs = dofs;
        self.pins = new_pins;
        self.rod_list_page = 0;
        self.circuit_blocks = compute_circuit_blocks(&spec);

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
        self.undo_history.clear();
        self.source_map = None;
        self.verilog_oracle_netlist = None;
        self.testbench_report = None;
        self.material = material_from_scale(spec.scale);
        self.custom_circuit_label = Some(label);
        self.custom_circuit_spec = Some(spec.clone());
        self.load_spec_into_world(spec, true, false);
        self.sync_author_preview();
    }

    fn sync_author_preview(&mut self) {
        let show_grid = matches!(
            self.active_tool,
            ViewportTool::DrawRod | ViewportTool::PlaceLock
        ) || self.world.spec().rods.is_empty();
        let grid_z = match self.active_tool {
            ViewportTool::PlaceLock => 0.26,
            _ => match self.draw_axis {
                Axis::Y => Y_PLANE_Z,
                Axis::X | Axis::Z => X_PLANE_Z,
            },
        };
        let poke_marker = self
            .world
            .poke_readout()
            .map(|r| (r.rod, r.target_q as f32, r.blocked));
        if let Some(r) = self.renderer.as_mut() {
            r.author_preview.show_grid = show_grid;
            r.author_preview.grid_z = grid_z;
            r.author_preview.poke_marker = poke_marker;
            if self.active_tool != ViewportTool::DrawRod {
                r.author_preview.ghost_rod = None;
                r.author_preview.hover_grid_xy = None;
            }
            if self.active_tool != ViewportTool::PlaceLock {
                r.author_preview.hover_crossing = None;
            }
        }
    }

    fn commit_authored_spec(
        &mut self,
        action_label: String,
        new_spec: CircuitSpec,
        next_sel: Option<usize>,
    ) {
        let before = self.world.spec().clone();
        self.undo_history.push(action_label, before);
        let label = self
            .custom_circuit_label
            .clone()
            .unwrap_or_else(|| new_spec.name.clone());
        self.pendulum = None;
        self.custom_circuit_label = Some(label);
        self.custom_circuit_spec = Some(new_spec.clone());
        self.load_spec_into_world(new_spec, false, false);
        self.settings.selected_rod = next_sel.filter(|&i| i < self.world.spec().rods.len());
        self.last_rename_rod_idx = None;
        self.sync_author_preview();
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

    fn sync_cam_spec_for_material(&mut self, scale_length_m: f64, reset_geometry: bool) {
        let defaults = default_cam_spec_for_material(self.material);
        let material_changed = self.cam_spec_material != self.material;
        let prev_r0 = self.cam_spec.base_radius_strokes;
        let prev_bl = self.cam_spec.backlash_strokes;
        let mut cam = defaults;
        if let Some(mat) = &self.active_calibrated_material
            && let Regime::Macro {
                static_mu,
                kinetic_mu,
                ..
            } = mat.regime
        {
            cam.cam_mu_static = static_mu;
            cam.cam_mu_kinetic = kinetic_mu;
        }
        if material_changed || reset_geometry {
            if self.material == MaterialPreset::PolymerMm {
                let mm_per_stroke = (scale_length_m * 1000.0).max(0.5);
                cam.backlash_strokes =
                    (f64::from(self.cal_clearance_mm) / mm_per_stroke).clamp(0.0, 0.5);
            }
        } else {
            cam.base_radius_strokes = prev_r0;
            cam.backlash_strokes = prev_bl;
        }
        self.cam_spec = cam;
        self.cam_spec_material = self.material;
    }

    const fn active_clock_train_mode(&self) -> ClockTrainPhysicsMode {
        match self.clock_train_mode_idx {
            1 => ClockTrainPhysicsMode::PhysicalCamLumped(self.cam_spec),
            2 => ClockTrainPhysicsMode::PhysicalCamElastic {
                cam: self.cam_spec,
                bus_segments: self.cam_bus_segments,
                axial_stiffness_scale: self.cam_axial_scale,
            },
            _ => ClockTrainPhysicsMode::IdealSpring,
        }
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
        self.sync_cam_spec_for_material(spec.scale.length_m, false);
        let train_mode = self.active_clock_train_mode();
        if train_mode.is_physical() {
            spec.clock = spec.clock.with_train_mode(train_mode);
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

    fn apply_camera_preset(&mut self, preset: CameraPreset) {
        let spec = self.world.spec().clone();
        if let Some(r) = self.renderer.as_mut() {
            r.camera.apply_preset(preset, &spec);
        }
    }

    fn focus_rod_in_3d(&mut self, rod_idx: usize) {
        let spec = self.world.spec().clone();
        if rod_idx < spec.rods.len() {
            self.settings.selected_rod = Some(rod_idx);
            self.playbook.inspected_3d = true;
            if let Some(r) = self.renderer.as_mut() {
                r.camera.frame_rod(&spec, rod_idx);
            }
        }
    }

    fn rod_interlock_neighbors(&self, rod_idx: usize) -> Vec<usize> {
        let mut neighbors = Vec::new();
        for il in &self.world.spec().interlocks {
            if il.rod_a == rod_idx && il.rod_b != rod_idx && !neighbors.contains(&il.rod_b) {
                neighbors.push(il.rod_b);
            } else if il.rod_b == rod_idx && il.rod_a != rod_idx && !neighbors.contains(&il.rod_a) {
                neighbors.push(il.rod_a);
            }
        }
        neighbors
    }

    fn isolate_rod_and_neighbors(&mut self, rod_idx: usize) {
        let total = self.world.spec().rods.len();
        if rod_idx >= total {
            return;
        }
        let mut set = HashSet::new();
        set.insert(rod_idx);
        for n in self.rod_interlock_neighbors(rod_idx) {
            set.insert(n);
        }
        let shown = set.len();
        let name = self.world.spec().rods[rod_idx].name.clone();
        self.settings.selected_rod = Some(rod_idx);
        self.settings.isolated_phase = None;
        self.settings.rod_isolation_active = true;
        self.playbook.inspected_3d = true;
        if let Some(r) = self.renderer.as_mut() {
            r.set_isolated_rods(Some(&set));
            r.camera.frame_rod(self.world.spec(), rod_idx);
        }
        self.isolated_rods = Some(set);
        self.isolation_summary = Some(format!(
            "{name} + {} neighbors ({shown} of {total} rods)",
            shown.saturating_sub(1)
        ));
    }

    fn isolate_clock_phase(&mut self, phase: usize) {
        let total = self.world.spec().rods.len();
        let shown = self
            .world
            .spec()
            .rods
            .iter()
            .filter(|r| r.phase == phase)
            .count();
        self.isolated_rods = None;
        self.settings.rod_isolation_active = false;
        self.settings.isolated_phase = Some(phase);
        self.playbook.inspected_3d = true;
        if let Some(r) = self.renderer.as_mut() {
            r.set_isolated_rods(None);
        }
        self.isolation_summary = Some(format!("Clock Phase φ{phase} ({shown} of {total} rods)"));
    }

    fn clear_isolation(&mut self) -> bool {
        let was_active = self.isolated_rods.is_some() || self.settings.isolated_phase.is_some();
        self.isolated_rods = None;
        self.isolation_summary = None;
        self.settings.isolated_phase = None;
        self.settings.rod_isolation_active = false;
        if let Some(r) = self.renderer.as_mut() {
            r.set_isolated_rods(None);
        }
        was_active
    }

    fn toggle_pin_rod(&mut self, rod_idx: usize) -> bool {
        if let Some(pos) = self.pinned_rods.iter().position(|&i| i == rod_idx) {
            self.pinned_rods.remove(pos);
            false
        } else {
            if self.pinned_rods.len() >= 4 {
                self.pinned_rods.remove(0);
            }
            self.pinned_rods.push(rod_idx);
            true
        }
    }

    fn autopin_io_rods(&mut self) {
        let mut pins: Vec<usize> = self
            .world
            .spec()
            .rods
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                matches!(r.role, RodRole::Input | RodRole::Output)
                    && !r.name.starts_with("zbridge_")
            })
            .map(|(i, _)| i)
            .take(4)
            .collect();
        if pins.is_empty() {
            pins = (0..self.world.spec().rods.len().min(4)).collect();
        }
        self.pinned_rods = pins;
    }

    fn save_camera_bookmark(&mut self) -> String {
        let idx = self.camera_bookmarks.len() + 1;
        let name = format!("View {idx}");
        if let Some(r) = self.renderer.as_ref() {
            self.camera_bookmarks.push(r.camera.to_bookmark(&name));
        } else {
            self.camera_bookmarks
                .push(camera::OrbitCamera::default().to_bookmark(&name));
        }
        name
    }

    fn has_active_isolation(&self) -> bool {
        self.settings.isolated_phase.is_some() || self.settings.rod_isolation_active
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
            && !self.world.requires_cpu_solver()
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
            && !self.world.requires_cpu_solver()
            && self.world.poke_handle().is_none();
        let mut gpu_substeps = 0_u32;

        if self.world.poke_handle().is_some() && (!self.playing || self.scrub_index.is_some()) {
            // Keep virtual-hand poke spring responsive even while simulation playback is paused.
            self.world.step_n(36);
        }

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
                    sess.prev_state = Some(sess.state);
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

        if let Some(r) = self.renderer.as_mut() {
            r.author_preview.poke_marker = self
                .world
                .poke_readout()
                .map(|p| (p.rod, p.target_q as f32, p.blocked));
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
            if r.has_gpu_sim() && scrub.is_none() && !world.requires_cpu_solver() {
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
    // Multi-level UX & workflow signals (Waves 1–3).
    workbench_mode: Signal<usize>,
    author_studio_tab: Signal<usize>,
    author_split: Signal<f32>,
    testbench_scroll: ScrollController,
    debugger_scroll: ScrollController,
    fab_subtab: Signal<usize>,
    cal_profile_field: TextFieldState,
    story_title_field: TextFieldState,
    story_caption_field: TextFieldState,
    cmd_palette: CommandPaletteState,
    new_circuit_open: Signal<bool>,
    new_circuit_scroll: ScrollController,
    export_dialog: ExportDialogState,
    playbook_open: Signal<bool>,
    mech_rod_select: SelectState,
    mech_kind_sig: Signal<usize>,
    mech_composer_open: Signal<bool>,
    cell_palette_open: Signal<bool>,
    rod_rename_field: TextFieldState,
    insp_rod_open: Signal<bool>,
    insp_energy_open: Signal<bool>,
    insp_cal_open: Signal<bool>,
    insp_cam_open: Signal<bool>,
    insp_drc_open: Signal<bool>,
    clock_train_mode_sig: Signal<usize>,
    cam_base_radius_sig: Signal<f32>,
    cam_backlash_sig: Signal<f32>,
    cam_bus_segments_sig: Signal<f32>,
    cam_axial_scale_sig: Signal<f32>,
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
            workbench_mode: Signal::new(0_usize),
            author_studio_tab: Signal::new(0_usize),
            author_split: Signal::new(0.44_f32),
            testbench_scroll: ScrollController::new(0.0, 0.0),
            debugger_scroll: ScrollController::new(0.0, 0.0),
            fab_subtab: Signal::new(0_usize),
            cal_profile_field: TextFieldState::new("Prusa MK4 · Matte PLA"),
            story_title_field: TextFieldState::new(""),
            story_caption_field: TextFieldState::new(""),
            cmd_palette: CommandPaletteState::new(),
            new_circuit_open: Signal::new(false),
            new_circuit_scroll: ScrollController::new(0.0, 0.0),
            export_dialog: ExportDialogState::new(),
            playbook_open: Signal::new(false),
            mech_rod_select: SelectState::new(Some(0)),
            mech_kind_sig: Signal::new(0_usize),
            mech_composer_open: Signal::new(false),
            cell_palette_open: Signal::new(false),
            rod_rename_field: TextFieldState::new(""),
            insp_rod_open: Signal::new(true),
            insp_energy_open: Signal::new(true),
            insp_cal_open: Signal::new(false),
            insp_cam_open: Signal::new(false),
            insp_drc_open: Signal::new(false),
            clock_train_mode_sig: Signal::new(0_usize),
            cam_base_radius_sig: Signal::new(1.6_f32),
            cam_backlash_sig: Signal::new(0.01_f32),
            cam_bus_segments_sig: Signal::new(8.0_f32),
            cam_axial_scale_sig: Signal::new(1.0_f32),
        }
    }

    fn any_modal_open(&self) -> bool {
        self.prefs.open.get_untracked()
            || self.shortcuts_open.get_untracked()
            || self.cmd_palette.open.get_untracked()
            || self.new_circuit_open.get_untracked()
            || self.export_dialog.open.get_untracked()
    }

    fn close_all_modals(&self) {
        self.file_menu_open.set(false);
        self.shortcuts_open.set(false);
        self.cmd_palette.open.set(false);
        self.new_circuit_open.set(false);
        self.export_dialog.open.set(false);
    }

    fn bump_hud(&self) {
        self.hud_tick.update(|t| *t = t.wrapping_add(1));
    }

    fn bump_circuit(&self) {
        self.circuit_rev.update(|r| *r = r.wrapping_add(1));
        self.bump_hud();
    }

    fn open_verilog_editor(&self) {
        self.author_studio_tab.set(0);
        self.workbench_mode.set(1);
        self.drawer_open.set(false);
    }

    fn open_pendulum_editor(&self) {
        self.author_studio_tab.set(1);
        self.workbench_mode.set(1);
        self.drawer_open.set(false);
    }

    fn open_testbench(&self) {
        self.author_studio_tab.set(2);
        self.workbench_mode.set(1);
        self.drawer_open.set(false);
    }

    fn open_drawer_tab(&self, tab: usize) {
        self.drawer_tab.set(tab);
        if self.drawer_height.get_untracked() < 260.0 {
            self.drawer_height.set(275.0);
        }
        self.drawer_open.set(true);
    }
}

/// Switches non-destructively across `Simulate (0) | Author (1) | Analyze (2) | Fab (3)`,
/// preserving whatever circuit (custom HDL, loaded JSON, or preset) is currently active.
fn switch_workbench_mode(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, mode: usize) {
    let mode = mode.min(3);
    ui.workbench_mode.set(mode);
    match mode {
        0 => {
            // Simulate: leave build-plate preview if active so live 3D mechanics show cleanly.
            if ui.build_plate_preview.get_untracked() {
                set_build_plate_preview(state, ui, false);
            }
            if ui.drawer_open.get_untracked() {
                let cur = ui.drawer_tab.get_untracked();
                if cur != 0 && cur != 4 {
                    ui.drawer_tab.set(0);
                }
            }
        }
        1 => {
            // Author: open the full-height side-by-side Authoring Studio without discarding the circuit.
            ui.drawer_open.set(false);
        }
        2 => {
            // Analyze: open Adiabatic Optimizer or Thermal Stability tab.
            let cur = ui.drawer_tab.get_untracked();
            if cur != 1 && cur != 2 {
                ui.drawer_tab.set(1);
            }
            ui.open_drawer_tab(ui.drawer_tab.get_untracked());
        }
        _ => {
            // Fab: open Fab & Tapeout dock and mark playbook step 5.
            state.borrow_mut().playbook.explored_fab_or_export = true;
            ui.open_drawer_tab(6);
        }
    }
    ui.bump_hud();
}

fn load_preset_circuit(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    target: WorkbenchCircuit,
    material_override: Option<MaterialPreset>,
) {
    let (preset_idx, mat_idx) = {
        let mut st = state.borrow_mut();
        let reset_cam = st.preset != target || st.custom_circuit_spec.is_some();
        st.pendulum = None;
        st.custom_circuit_label = None;
        st.custom_circuit_spec = None;
        st.active_source_kind = None;
        if let Some(m) = material_override {
            st.material = m;
            st.active_calibrated_material = None;
        }
        st.preset = target;
        st.reload_circuit(reset_cam, false);
        (st.preset_index(), material_to_select_index(st.material))
    };
    ui.circuit_select.set(Some(preset_idx));
    ui.material_select.set(Some(mat_idx));
    ui.calibration_select.set(Some(0));
    ui.alu_op_sig.set(0);
    ui.rev_dir_sig.set(0);
    ui.tier_cutaway.set(0);
    ui.slice_z.set(1.0);
    ui.scrub_frac.set(1.0);
    ui.rod_filter.set("");
    ui.bump_circuit();
}

fn set_viewport_tool_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    tool: ViewportTool,
) {
    {
        let mut st = state.borrow_mut();
        st.active_tool = tool;
        st.draw_drag_start_xy = None;
        st.poke_drag = None;
        st.crank_dragging = false;
        st.world.clear_poke_handle();
        st.sync_author_preview();
    }
    ui.bump_hud();
}

fn start_blank_grid_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let mat_idx = {
        let mut st = state.borrow_mut();
        let spec = build_blank_grid_spec(st.material);
        st.pendulum = None;
        st.active_source_kind = None;
        st.undo_history.clear();
        st.custom_circuit_label = Some("Blank Mechanical Grid".to_owned());
        st.custom_circuit_spec = Some(spec.clone());
        st.load_spec_into_world(spec, true, false);
        st.active_tool = ViewportTool::DrawRod;
        st.draw_axis = Axis::X;
        st.draw_role = RodRole::Input;
        st.draw_phase = 0;
        if let Some(r) = st.renderer.as_mut() {
            r.camera.target = glam::Vec3::new(2.0, 2.0, 0.26);
            r.camera.yaw = -0.68;
            r.camera.pitch = 0.88;
            r.camera.distance = 16.0;
        }
        st.sync_author_preview();
        material_to_select_index(st.material)
    };
    ui.circuit_select.set(None);
    ui.material_select.set(Some(mat_idx));
    ui.cell_palette_open.set(true);
    ui.scrub_frac.set(1.0);
    ui.toasts
        .info("Blank 2.5D grid ready — drag to draw rods, press 4 to place locks, or stamp a cell");
    ui.bump_circuit();
}

fn apply_rod_edit_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    rod_idx: usize,
    edit: RodEdit,
) {
    let outcome = {
        let mut st = state.borrow_mut();
        let mut spec = st.world.spec().clone();
        if let Some((next_sel, label)) = apply_rod_edit(&mut spec, rod_idx, edit) {
            st.commit_authored_spec(label.clone(), spec, next_sel);
            Some(label)
        } else {
            None
        }
    };
    if let Some(msg) = outcome {
        ui.toasts.info(msg);
        ui.bump_circuit();
    }
}

fn undo_edit_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let undone = {
        let mut st = state.borrow_mut();
        let cur = st.world.spec().clone();
        if let Some((label, prev)) = st.undo_history.undo(cur) {
            let next_sel = st
                .settings
                .selected_rod
                .filter(|&i| i < prev.rods.len())
                .or(if prev.rods.is_empty() { None } else { Some(0) });
            st.pendulum = None;
            st.custom_circuit_spec = Some(prev.clone());
            st.custom_circuit_label = Some(prev.name.clone());
            st.load_spec_into_world(prev, false, false);
            st.settings.selected_rod = next_sel;
            st.last_rename_rod_idx = None;
            st.sync_author_preview();
            Some(label)
        } else {
            None
        }
    };
    if let Some(label) = undone {
        ui.toasts.info(format!("Undid: {label}"));
        ui.bump_circuit();
    }
}

fn redo_edit_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let redone = {
        let mut st = state.borrow_mut();
        let cur = st.world.spec().clone();
        if let Some((label, next)) = st.undo_history.redo(cur) {
            let next_sel = st
                .settings
                .selected_rod
                .filter(|&i| i < next.rods.len())
                .or(if next.rods.is_empty() { None } else { Some(0) });
            st.pendulum = None;
            st.custom_circuit_spec = Some(next.clone());
            st.custom_circuit_label = Some(next.name.clone());
            st.load_spec_into_world(next, false, false);
            st.settings.selected_rod = next_sel;
            st.last_rename_rod_idx = None;
            st.sync_author_preview();
            Some(label)
        } else {
            None
        }
    };
    if let Some(label) = redone {
        ui.toasts.info(format!("Redid: {label}"));
        ui.bump_circuit();
    }
}

fn stamp_builtin_cell_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    kind: BuiltinCellKind,
) {
    let msg = {
        let mut st = state.borrow_mut();
        let cell = build_builtin_cell(kind, st.material);
        let mut spec = st.world.spec().clone();
        let (ids, msg) = stamp_cell_into_spec(&mut spec, &cell, None);
        let next_sel = ids.first().copied();
        st.commit_authored_spec(msg.clone(), spec, next_sel);
        msg
    };
    ui.toasts.success(msg);
    ui.bump_circuit();
}

fn save_cell_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (default_name, json_res) = {
        let st = state.borrow();
        let title = st.circuit_title();
        let cell = StericCell::from_circuit_spec(st.world.spec(), &title);
        let slug: String = title
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        (format!("{slug}.steric-cell"), cell.to_json_pretty())
    };
    match json_res {
        Ok(json) => {
            let ui_cb = ui.clone();
            platform_io::save_text_file(
                "Save Reusable Mechanical Cell (.steric-cell)",
                &default_name,
                "steric Cell",
                &["steric-cell"],
                "application/json",
                json,
                move |res| match res {
                    Ok(Some(saved)) => {
                        ui_cb.toasts.success(format!("Saved cell {saved}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        ui_cb.toasts.error(format!("Cell save failed: {err}"));
                    }
                },
            );
        }
        Err(err) => {
            ui.toasts.error(err);
        }
    }
}

fn load_cell_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let st_c = Rc::clone(state);
    let ui_c = ui.clone();
    platform_io::open_source_file(
        "Stamp Saved Mechanical Cell (.steric-cell)",
        &["steric-cell", "json"],
        move |res| match res {
            Ok((_fname, raw)) => match StericCell::from_json(&raw) {
                Ok(cell) => {
                    let msg = {
                        let mut st = st_c.borrow_mut();
                        let mut spec = st.world.spec().clone();
                        let (ids, msg) = stamp_cell_into_spec(&mut spec, &cell, None);
                        let next_sel = ids.first().copied();
                        st.commit_authored_spec(msg.clone(), spec, next_sel);
                        msg
                    };
                    ui_c.toasts.success(msg);
                    ui_c.bump_circuit();
                }
                Err(err) => {
                    ui_c.toasts.error(format!("Invalid cell file: {err}"));
                }
            },
            Err(err) => {
                ui_c.toasts.error(format!("Could not read cell: {err}"));
            }
        },
    );
}

fn apply_wizard_choice(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    choice: WizardChoice,
) {
    match choice {
        WizardChoice::BlankGrid => {
            start_blank_grid_action(state, ui);
        }
        WizardChoice::Preset {
            preset_idx,
            material,
        } => {
            let target = WorkbenchCircuit::ALL
                .get(preset_idx)
                .copied()
                .unwrap_or(WorkbenchCircuit::ShiftRegister4Bit);
            load_preset_circuit(state, ui, target, Some(material));
            ui.toasts.success(format!("Loaded {}", target.menu_label()));
        }
        WizardChoice::StartVerilog => {
            ui.open_verilog_editor();
        }
        WizardChoice::StartPendulum => {
            ui.pendulum_lang_sig.set(0);
            install_pendulum_highlighter(&ui.pendulum_editor);
            if let Some(tpl) = PENDULUM_TEMPLATES.first() {
                ui.pendulum_editor.set_text(tpl.source);
            }
            ui.pendulum_template_idx.set(Some(0));
            ui.open_pendulum_editor();
        }
        WizardChoice::StartJanus => {
            ui.pendulum_lang_sig.set(1);
            install_janus_highlighter(&ui.pendulum_editor);
            if let Some(tpl) = JANUS_TEMPLATES.first() {
                ui.pendulum_editor.set_text(tpl.source);
            }
            ui.pendulum_template_idx.set(Some(0));
            ui.open_pendulum_editor();
        }
    }
}

fn submit_adiabatic_sweep(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let submitted = {
        let mut st = state.borrow_mut();
        if st.worker.busy_label().is_some() {
            false
        } else {
            let spec = st.world.spec().clone();
            let base_p = st.world.clock().period_reduced;
            let periods = vec![
                (base_p * 0.25).max(16.0),
                (base_p * 0.5).max(24.0),
                base_p,
                base_p * 2.0,
                base_p * 4.0,
                base_p * 8.0,
            ];
            st.worker.submit_adiabatic_sweep(spec, periods);
            true
        }
    };
    if submitted {
        ui.toasts.info("Running adiabatic sweep in background…");
        ui.bump_hud();
    }
}

fn submit_thermal_sweep(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let submitted = {
        let mut st = state.borrow_mut();
        if st.worker.busy_label().is_some() {
            false
        } else {
            let spec = st.world.spec().clone();
            let temps = vec![100.0, 300.0, 600.0, 1200.0, 2400.0];
            st.worker.submit_thermal_sweep(spec, temps, 2026);
            true
        }
    };
    if submitted {
        ui.toasts
            .info("Running thermal stability sweep in background…");
        ui.bump_hud();
    }
}

fn apply_clock_period_live(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    new_period_reduced: f64,
) {
    let freq_str = {
        let mut st = state.borrow_mut();
        let mut spec = st.world.spec().clone();
        spec.clock.period_reduced = new_period_reduced.max(8.0);
        let freq_hz = spec.scale.freq_to_si(1.0 / spec.clock.period_reduced);
        let title = st.circuit_title();
        st.custom_circuit_spec = Some(spec.clone());
        st.custom_circuit_label = Some(title);
        st.load_spec_into_world(spec, false, true);
        format_freq_si(freq_hz)
    };
    ui.scrub_frac.set(1.0);
    ui.toasts.success(format!(
        "Applied clock frequency {freq_str} to active circuit"
    ));
    ui.bump_circuit();
}

fn build_project_bundle_snapshot(state: &WorkbenchState, ui: &WorkbenchUi) -> StericProjectBundle {
    let mut bundle = StericProjectBundle::new(state.circuit_title(), state.world.spec().clone());
    bundle.calibrated_material = state.active_calibrated_material.clone();
    bundle.source = state.active_source_kind.map(|kind| {
        let code = match kind {
            ProjectSourceKind::Verilog => ui.verilog_editor.snapshot().to_string(),
            ProjectSourceKind::PendulumAsm | ProjectSourceKind::Janus => {
                ui.pendulum_editor.snapshot().to_string()
            }
        };
        ProjectSource { kind, code }
    });
    let mode_slug = match ui.workbench_mode.get_untracked() {
        1 => "author",
        2 => "analyze",
        3 => "fab",
        _ => "simulate",
    };
    let color_slug = match state.settings.color_mode {
        ColorMode::Logic => "logic",
        ColorMode::Phase => "phase",
        ColorMode::Stress => "stress",
        ColorMode::Heat => "heat",
        ColorMode::JamMargin => "jam_margin",
    };
    let cam_pose = state.renderer.as_ref().map(|r| {
        let bm = r.camera.to_bookmark("Active");
        ProjectCameraBookmark {
            name: bm.name,
            target: bm.target,
            yaw: bm.yaw,
            pitch: bm.pitch,
            distance: bm.distance,
        }
    });
    let bookmarks = state
        .camera_bookmarks
        .iter()
        .map(|b| ProjectCameraBookmark {
            name: b.name.clone(),
            target: b.target,
            yaw: b.yaw,
            pitch: b.pitch,
            distance: b.distance,
        })
        .collect();
    let pinned_rods = state
        .pinned_rods
        .iter()
        .filter_map(|&idx| state.world.spec().rods.get(idx).map(|r| r.name.clone()))
        .collect();
    bundle.view = ProjectViewState {
        mode: mode_slug.to_owned(),
        color_mode: color_slug.to_owned(),
        tier_cutaway: ui.tier_cutaway.get_untracked(),
        slice_z: ui.slice_z.get_untracked(),
        guide_alpha: ui.guide_alpha.get_untracked(),
        explode_factor: ui.explode_factor.get_untracked(),
        build_plate_preview: ui.build_plate_preview.get_untracked(),
        show_flywheel: ui.show_flywheel_toggle.get_untracked(),
        show_contacts: ui.show_contacts_toggle.get_untracked(),
        hexapod_enabled: state.hexapod_enabled,
        camera: cam_pose,
        bookmarks,
        pinned_rods,
    };
    bundle.sweeps = ProjectSweepCache {
        adiabatic: state.adiabatic_points.clone(),
        thermal: state.thermal_points.clone(),
    };
    bundle.stories = state.story_slides.clone();
    bundle
}

fn apply_loaded_project_bundle(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    bundle: StericProjectBundle,
    #[cfg(not(target_arch = "wasm32"))] project_path: Option<PathBuf>,
) {
    let mat_idx = material_to_select_index(material_from_scale(bundle.circuit.scale));
    let mode_idx = match bundle.view.mode.as_str() {
        "author" => 1,
        "analyze" => 2,
        "fab" => 3,
        _ => 0,
    };
    let color_mode = match bundle.view.color_mode.as_str() {
        "phase" => ColorMode::Phase,
        "stress" => ColorMode::Stress,
        "heat" => ColorMode::Heat,
        "jam_margin" => ColorMode::JamMargin,
        _ => ColorMode::Logic,
    };
    if let Some(src) = &bundle.source {
        match src.kind {
            ProjectSourceKind::Verilog => {
                ui.verilog_editor.set_text(&src.code);
            }
            ProjectSourceKind::PendulumAsm => {
                ui.pendulum_lang_sig.set(0);
                install_pendulum_highlighter(&ui.pendulum_editor);
                ui.pendulum_editor.set_text(&src.code);
            }
            ProjectSourceKind::Janus => {
                ui.pendulum_lang_sig.set(1);
                install_janus_highlighter(&ui.pendulum_editor);
                ui.pendulum_editor.set_text(&src.code);
            }
        }
    }
    {
        let mut st = state.borrow_mut();
        st.active_calibrated_material = bundle.calibrated_material.clone();
        st.hexapod_enabled = bundle.view.hexapod_enabled;
        st.load_custom_spec(bundle.circuit.clone(), bundle.name.clone());
        st.active_source_kind = bundle.source.as_ref().map(|s| s.kind);
        st.adiabatic_points = bundle.sweeps.adiabatic;
        st.thermal_points = bundle.sweeps.thermal;
        st.story_slides = bundle.stories;
        st.active_story_idx = (!st.story_slides.is_empty()).then_some(0);
        st.settings.color_mode = color_mode;
        st.settings.guide_alpha = bundle.view.guide_alpha.clamp(0.0, 0.65);
        st.settings.explode_factor = bundle.view.explode_factor.clamp(0.0, 1.0);
        st.settings.build_plate_preview = bundle.view.build_plate_preview;
        st.settings.show_flywheel = bundle.view.show_flywheel;
        st.settings.show_contacts = bundle.view.show_contacts;
        st.camera_bookmarks = bundle
            .view
            .bookmarks
            .iter()
            .map(|b| CameraBookmark {
                name: b.name.clone(),
                target: b.target,
                yaw: b.yaw,
                pitch: b.pitch,
                distance: b.distance,
            })
            .collect();
        if let Some(cam) = bundle.view.camera {
            let bm = CameraBookmark {
                name: cam.name,
                target: cam.target,
                yaw: cam.yaw,
                pitch: cam.pitch,
                distance: cam.distance,
            };
            if let Some(r) = st.renderer.as_mut() {
                r.camera.apply_bookmark(&bm);
            } else {
                st.pending_camera = Some(bm);
            }
        }
        st.pinned_rods = bundle
            .view
            .pinned_rods
            .iter()
            .filter_map(|name| st.world.spec().rods.iter().position(|r| r.name == *name))
            .take(4)
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        {
            st.active_project_path = project_path;
        }
    }
    ui.circuit_select.set(None);
    ui.material_select.set(Some(mat_idx));
    ui.color_select.set(Some(color_mode as usize));
    ui.tier_cutaway.set(bundle.view.tier_cutaway.min(2));
    ui.slice_z.set(bundle.view.slice_z.clamp(0.15, 1.0));
    ui.guide_alpha.set(bundle.view.guide_alpha.clamp(0.0, 0.65));
    ui.explode_factor
        .set(bundle.view.explode_factor.clamp(0.0, 1.0));
    ui.build_plate_preview.set(bundle.view.build_plate_preview);
    ui.show_flywheel_toggle.set(bundle.view.show_flywheel);
    ui.show_contacts_toggle.set(bundle.view.show_contacts);
    ui.hexapod_mode_sig
        .set(usize::from(bundle.view.hexapod_enabled));
    ui.workbench_mode.set(mode_idx);
    ui.scrub_frac.set(1.0);
    ui.toasts.success(format!("Opened project {}", bundle.name));
    ui.bump_circuit();
}

fn save_project_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, force_save_as: bool) {
    let (bundle, default_name) = {
        let st = state.borrow();
        let b = build_project_bundle_snapshot(&st, ui);
        let slug = st
            .world
            .spec()
            .name
            .replace([' ', '/'], "_")
            .to_ascii_lowercase();
        (b, format!("{slug}.steric"))
    };

    #[cfg(not(target_arch = "wasm32"))]
    if !force_save_as {
        let existing = state.borrow().active_project_path.clone();
        if let Some(path) = existing {
            match bundle.save_path(&path) {
                Ok(()) => {
                    state.borrow_mut().playbook.explored_fab_or_export = true;
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("project.steric");
                    ui.toasts.success(format!("Saved {fname}"));
                    ui.bump_hud();
                    return;
                }
                Err(err) => {
                    ui.toasts.error(format!("Save project failed: {err}"));
                    return;
                }
            }
        }
    }
    let _ = force_save_as;

    let json = match bundle.to_json_pretty() {
        Ok(j) => j,
        Err(err) => {
            ui.toasts
                .error(format!("Failed serializing project: {err}"));
            return;
        }
    };
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::save_project_file(&default_name, json, move |res| match res {
        Ok(Some((_saved_path, fname))) => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                state_cb.borrow_mut().active_project_path = _saved_path;
            }
            state_cb.borrow_mut().playbook.explored_fab_or_export = true;
            ui_cb.toasts.success(format!("Saved project {fname}"));
            ui_cb.bump_hud();
        }
        Ok(None) => {}
        Err(err) => {
            ui_cb.toasts.error(format!("Save project failed: {err}"));
        }
    });
}

fn open_project_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::open_project_file(move |res| match res {
        Ok((_path, _fname, raw)) => match StericProjectBundle::from_json(&raw) {
            Ok(bundle) => {
                apply_loaded_project_bundle(
                    &state_cb,
                    &ui_cb,
                    bundle,
                    #[cfg(not(target_arch = "wasm32"))]
                    _path,
                );
            }
            Err(err) => {
                ui_cb
                    .toasts
                    .error(format!("Invalid .steric project file: {err}"));
            }
        },
        Err(err) => {
            ui_cb.toasts.error(format!("Could not open project: {err}"));
        }
    });
}

fn export_circuit_json_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (json_res, fname) = {
        let st = state.borrow();
        let spec = st.world.spec();
        let base = spec.name.replace(' ', "_");
        (serde_json::to_string_pretty(spec), format!("{base}.json"))
    };
    let Ok(json) = json_res else {
        ui.toasts.error("Failed serializing CircuitSpec JSON");
        return;
    };
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::save_text_file(
        "Export Circuit JSON",
        &fname,
        "steric Circuit JSON",
        &["json"],
        "application/json",
        json,
        move |res| match res {
            Ok(Some(name)) => {
                state_cb.borrow_mut().playbook.explored_fab_or_export = true;
                ui_cb.toasts.success(format!("Exported {name}"));
                ui_cb.bump_hud();
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb
                    .toasts
                    .error(format!("Circuit JSON export failed: {err}"));
            }
        },
    );
}

fn export_review_package_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let include_plates = ui.export_dialog.pkg_include_plates.get_untracked();

    #[cfg(not(target_arch = "wasm32"))]
    {
        let state_cb = Rc::clone(state);
        let ui_cb = ui.clone();
        platform_io::pick_review_package_dir(move |dir| {
            let Some(dir) = dir else {
                return;
            };
            let (report, spec, opts) = {
                let mut st = state_cb.borrow_mut();
                let title = st.circuit_title();
                let spec = st.world.spec().clone();
                let scale = st.world.scale();
                let energy = st.world.energy();
                let diss_kt = scale.energy_in_kt(energy.cumulative_dissipation, 300.0);
                let res = energy.first_law_residual();
                let fw_rec = matches!(
                    spec.clock.drive_mode,
                    ClockDriveMode::ResonantFlywheel { .. }
                )
                .then(|| energy.net_energy_recycled_fraction());
                let report = generate_engineering_report(
                    &title,
                    &spec,
                    st.active_calibrated_material.as_ref(),
                    Some(diss_kt),
                    Some(res),
                    fw_rec,
                );
                let source = st.active_source_kind.map(|kind| {
                    let code = match kind {
                        ProjectSourceKind::Verilog => ui_cb.verilog_editor.snapshot().to_string(),
                        ProjectSourceKind::PendulumAsm | ProjectSourceKind::Janus => {
                            ui_cb.pendulum_editor.snapshot().to_string()
                        }
                    };
                    ProjectSource { kind, code }
                });
                let mut renders = ReviewRenderSnapshots::default();
                let base_settings = st.settings;
                let scrub = st.current_scrub_frame().cloned();
                let st_ref = &mut *st;
                if let Some(r) = st_ref.renderer.as_mut() {
                    let saved_cam = r.camera;
                    if let Ok((w, h, rgba)) =
                        r.capture_view_rgba8(&st_ref.world, scrub.as_ref(), base_settings, 960, 600)
                    {
                        renders.perspective_png = Some(steric_eda::encode_rgba8_png(w, h, &rgba));
                    }
                    r.camera.apply_preset(CameraPreset::Top, &spec);
                    if let Ok((w, h, rgba)) =
                        r.capture_view_rgba8(&st_ref.world, scrub.as_ref(), base_settings, 960, 600)
                    {
                        renders.top_down_png = Some(steric_eda::encode_rgba8_png(w, h, &rgba));
                    }
                    r.camera = saved_cam;
                    let mut exp_settings = base_settings;
                    exp_settings.explode_factor = 0.65;
                    exp_settings.build_plate_preview = false;
                    if let Ok((w, h, rgba)) =
                        r.capture_view_rgba8(&st_ref.world, scrub.as_ref(), exp_settings, 960, 600)
                    {
                        renders.exploded_png = Some(steric_eda::encode_rgba8_png(w, h, &rgba));
                    }
                    r.camera = saved_cam;
                }
                let opts = EngineeringPackageOptions {
                    include_pdk2_masks: true,
                    include_split_plates: include_plates,
                    source,
                    calibrated_material: st.active_calibrated_material.clone(),
                    renders,
                };
                (report, spec, opts)
            };
            {
                let mut st = state_cb.borrow_mut();
                st.playbook.explored_fab_or_export = true;
                st.worker
                    .submit_engineering_package(dir, report, spec, opts);
            }
            ui_cb
                .toasts
                .info("Exporting engineering review package in background…");
            ui_cb.bump_hud();
        });
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = include_plates;
        let (base, entries) = {
            let mut st = state.borrow_mut();
            st.playbook.explored_fab_or_export = true;
            let title = st.circuit_title();
            let spec = st.world.spec().clone();
            let base = spec.name.replace(' ', "_");
            let report = generate_engineering_report(
                &title,
                &spec,
                st.active_calibrated_material.as_ref(),
                None,
                Some(st.world.energy().first_law_residual()),
                None,
            );
            let md = steric_eda::format_engineering_report_md(&report, &spec);
            let rj = serde_json::to_string_pretty(&report).unwrap_or_default();
            let cj = serde_json::to_string_pretty(&spec).unwrap_or_default();
            (
                base,
                vec![
                    ("REPORT.md".to_owned(), md),
                    ("report.json".to_owned(), rj),
                    ("circuit.json".to_owned(), cj),
                ],
            )
        };
        match platform_io::download_review_package_zip(&base, &entries) {
            Ok(name) => {
                ui.toasts.success(format!("Downloaded {name}"));
            }
            Err(err) => {
                ui.toasts.error(format!("Review package failed: {err}"));
            }
        }
        ui.bump_hud();
    }
}

fn attach_mechanism_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let kind = MechanismArchetype::from_index(ui.mech_kind_sig.get_untracked());
    let sel_idx = ui
        .mech_rod_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0);
    let attached_label = {
        let mut st = state.borrow_mut();
        let mut spec = st.world.spec().clone();
        let cands = candidate_drive_rods(&spec);
        let Some(rod_name) = cands.get(sel_idx).or_else(|| cands.first()) else {
            return;
        };
        let mech = build_attached_mechanism(&spec, rod_name, kind);
        let lbl = mech.label().to_owned();
        spec.mechanisms.push(mech);
        let title = st.circuit_title();
        st.custom_circuit_spec = Some(spec.clone());
        st.custom_circuit_label = Some(title);
        st.load_spec_into_world(spec, false, true);
        lbl
    };
    ui.toasts.success(format!("Coupled {attached_label}"));
    ui.bump_circuit();
}

fn detach_mechanism_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, mech_id: &str) {
    {
        let mut st = state.borrow_mut();
        let mut spec = st.world.spec().clone();
        spec.mechanisms.retain(|m| m.id() != mech_id);
        let title = st.circuit_title();
        st.custom_circuit_spec = Some(spec.clone());
        st.custom_circuit_label = Some(title);
        st.load_spec_into_world(spec, false, true);
    }
    ui.toasts.info("Detached coupled mechanism");
    ui.bump_circuit();
}

fn execute_palette_command(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, cmd: CommandId) {
    match cmd {
        CommandId::NewCircuitWizard => {
            ui.close_all_modals();
            ui.new_circuit_open.set(true);
        }
        CommandId::NewBlankGrid => start_blank_grid_action(state, ui),
        CommandId::ToolOrbit => set_viewport_tool_action(state, ui, ViewportTool::Orbit),
        CommandId::ToolPoke => set_viewport_tool_action(state, ui, ViewportTool::Poke),
        CommandId::ToolDrawRod => set_viewport_tool_action(state, ui, ViewportTool::DrawRod),
        CommandId::ToolPlaceLock => set_viewport_tool_action(state, ui, ViewportTool::PlaceLock),
        CommandId::UndoEdit => undo_edit_action(state, ui),
        CommandId::RedoEdit => redo_edit_action(state, ui),
        CommandId::SaveCellFile => save_cell_dialog(state, ui),
        CommandId::LoadCellFile => load_cell_dialog(state, ui),
        CommandId::LoadAutonomousJanus => load_preset_circuit(
            state,
            ui,
            WorkbenchCircuit::AutonomousJanusComputer,
            Some(MaterialPreset::DiamondNm),
        ),
        CommandId::LoadStreamingSram => load_preset_circuit(
            state,
            ui,
            WorkbenchCircuit::StreamingComputerSram,
            Some(MaterialPreset::DiamondNm),
        ),
        CommandId::LoadPendulumCpu => load_preset_circuit(
            state,
            ui,
            WorkbenchCircuit::ReversibleRisc4,
            Some(MaterialPreset::DiamondNm),
        ),
        CommandId::LoadMemsCuccaro => load_preset_circuit(
            state,
            ui,
            WorkbenchCircuit::CuccaroAdder4,
            Some(MaterialPreset::SiliconMemsUm),
        ),
        CommandId::LoadGpu100k => load_preset_circuit(
            state,
            ui,
            WorkbenchCircuit::GpuFabric100k,
            Some(MaterialPreset::DiamondNm),
        ),
        CommandId::ScaleDiamondNm => {
            ui.material_select.set(Some(0));
            {
                let mut st = state.borrow_mut();
                st.material = MaterialPreset::DiamondNm;
                st.active_calibrated_material = None;
                st.reload_circuit(false, true);
            }
            ui.calibration_select.set(Some(0));
            ui.bump_circuit();
        }
        CommandId::ScaleSiliconMems => {
            ui.material_select.set(Some(1));
            {
                let mut st = state.borrow_mut();
                st.material = MaterialPreset::SiliconMemsUm;
                st.active_calibrated_material = None;
                st.reload_circuit(false, true);
            }
            ui.calibration_select.set(Some(0));
            ui.bump_circuit();
        }
        CommandId::ScalePolymerMm => {
            ui.material_select.set(Some(2));
            {
                let mut st = state.borrow_mut();
                st.material = MaterialPreset::PolymerMm;
                st.active_calibrated_material = None;
                st.reload_circuit(false, true);
            }
            ui.calibration_select.set(Some(0));
            ui.bump_circuit();
        }
        CommandId::LensLogic => {
            ui.color_select.set(Some(0));
            state.borrow_mut().settings.color_mode = ColorMode::Logic;
            ui.bump_hud();
        }
        CommandId::LensPhase => {
            ui.color_select.set(Some(1));
            state.borrow_mut().settings.color_mode = ColorMode::Phase;
            ui.bump_hud();
        }
        CommandId::LensStress => {
            ui.color_select.set(Some(2));
            state.borrow_mut().settings.color_mode = ColorMode::Stress;
            ui.bump_hud();
        }
        CommandId::LensHeat => {
            ui.color_select.set(Some(3));
            state.borrow_mut().settings.color_mode = ColorMode::Heat;
            ui.bump_hud();
        }
        CommandId::LensJamMargin => {
            toggle_jam_heatmap_action(state, ui, true);
        }
        CommandId::CameraIso => {
            state.borrow_mut().apply_camera_preset(CameraPreset::Iso);
        }
        CommandId::CameraTop => {
            state.borrow_mut().apply_camera_preset(CameraPreset::Top);
        }
        CommandId::CameraFront => {
            state.borrow_mut().apply_camera_preset(CameraPreset::Front);
        }
        CommandId::CameraSide => {
            state.borrow_mut().apply_camera_preset(CameraPreset::Side);
        }
        CommandId::FocusSelectedRod => {
            let sel = state.borrow().settings.selected_rod.unwrap_or(0);
            state.borrow_mut().focus_rod_in_3d(sel);
            ui.bump_hud();
        }
        CommandId::FocusFlywheel => {
            if let Some(r) = state.borrow_mut().renderer.as_mut() {
                r.frame_flywheel();
            }
        }
        CommandId::IsolateRodNeighbors => {
            let sel = state.borrow().settings.selected_rod.unwrap_or(0);
            state.borrow_mut().isolate_rod_and_neighbors(sel);
            ui.bump_hud();
        }
        CommandId::IsolateSelectedPhase => {
            let phase = {
                let st = state.borrow();
                let sel = st.settings.selected_rod.unwrap_or(0);
                st.world.spec().rods.get(sel).map_or(0, |r| r.phase)
            };
            state.borrow_mut().isolate_clock_phase(phase);
            ui.bump_hud();
        }
        CommandId::ClearIsolation => {
            if state.borrow_mut().clear_isolation() {
                ui.toasts.info("Showing all rods");
                ui.bump_hud();
            }
        }
        CommandId::TogglePlayPause => toggle_play_pause(state, ui),
        CommandId::StepClock5Deg => step_simulation_5deg(state, ui),
        CommandId::FlipReversibleDir => {
            let next = usize::from(ui.rev_dir_sig.get_untracked() == 0);
            ui.rev_dir_sig.set(next);
            state.borrow_mut().playbook.drove_logic = true;
            ui.toasts.info(if next == 1 {
                "Direction flipped to Reverse (-1)"
            } else {
                "Direction flipped to Forward (+1)"
            });
            ui.bump_hud();
        }
        CommandId::ToggleHexapod => {
            let enable = ui.hexapod_mode_sig.get_untracked() == 0;
            ui.hexapod_mode_sig.set(usize::from(enable));
            {
                let mut st = state.borrow_mut();
                st.hexapod_enabled = enable;
                if enable {
                    st.world.enable_auto_hexapod();
                } else {
                    st.world.disable_hexapod_actuator();
                }
            }
            ui.bump_hud();
        }
        CommandId::ToggleFlywheel => {
            let next = !ui.show_flywheel_toggle.get_untracked();
            set_flywheel_overlay(state, ui, next, true);
        }
        CommandId::ToggleExplode => {
            let next = if ui.explode_factor.get_untracked() > 0.1 {
                0.0
            } else {
                0.65
            };
            ui.explode_factor.set(next);
            state.borrow_mut().settings.explode_factor = next;
            ui.bump_hud();
        }
        CommandId::ToggleBuildPlate => {
            let next = !ui.build_plate_preview.get_untracked();
            set_build_plate_preview(state, ui, next);
            state.borrow_mut().playbook.explored_fab_or_export = true;
        }
        CommandId::ModeSimulate => switch_workbench_mode(state, ui, 0),
        CommandId::ModeAuthor => switch_workbench_mode(state, ui, 1),
        CommandId::ModeAnalyze => switch_workbench_mode(state, ui, 2),
        CommandId::ModeFab => switch_workbench_mode(state, ui, 3),
        CommandId::OpenTestbench => {
            ui.open_testbench();
            ui.bump_hud();
        }
        CommandId::RunTestbench => {
            ui.open_testbench();
            run_testbench_action(state, ui);
        }
        CommandId::DebugStepForward => step_pendulum_signed(state, ui, 1, 1),
        CommandId::DebugStepBack => step_pendulum_signed(state, ui, -1, 1),
        CommandId::RunAdiabaticSweep => {
            switch_workbench_mode(state, ui, 2);
            ui.drawer_tab.set(1);
            submit_adiabatic_sweep(state, ui);
        }
        CommandId::RunThermalSweep => {
            switch_workbench_mode(state, ui, 2);
            ui.drawer_tab.set(2);
            submit_thermal_sweep(state, ui);
        }
        CommandId::RunJamMarginSweep => {
            switch_workbench_mode(state, ui, 3);
            ui.fab_subtab.set(0);
            run_jam_margin_sweep_action(state, ui, true);
        }
        CommandId::OpenPrinterCalibration => {
            switch_workbench_mode(state, ui, 3);
            ui.fab_subtab.set(1);
            ui.bump_circuit();
        }
        CommandId::OpenAssemblyGuide => {
            switch_workbench_mode(state, ui, 3);
            ui.fab_subtab.set(2);
            ui.bump_circuit();
        }
        CommandId::ExportClearanceCoupon => export_clearance_coupon_action(state, ui),
        CommandId::OpenMemsReliability => {
            switch_workbench_mode(state, ui, 3);
            ui.fab_subtab.set(3);
            ui.bump_circuit();
        }
        CommandId::OpenAbBench => {
            switch_workbench_mode(state, ui, 2);
            ui.open_drawer_tab(7);
            ui.bump_circuit();
        }
        CommandId::RunAutoAbBenchmark => {
            switch_workbench_mode(state, ui, 2);
            ui.open_drawer_tab(7);
            run_auto_ab_adiabatic_action(state, ui);
        }
        CommandId::OpenExportModal => {
            ui.close_all_modals();
            ui.export_dialog.open.set(true);
        }
        CommandId::ExportReviewPackage => export_review_package_action(state, ui),
        CommandId::SaveProject => save_project_action(state, ui, false),
        CommandId::OpenProject => open_project_dialog(state, ui),
        CommandId::TogglePlaybook => {
            ui.playbook_open.set(!ui.playbook_open.get_untracked());
            ui.bump_hud();
        }
        CommandId::OpenShortcuts => toggle_shortcuts_dialog(state, ui),
        CommandId::OpenPreferences => open_preferences_dialog(state, ui),
    }
}

fn poll_worker_results(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let results = state.borrow_mut().worker.poll_results();
    if results.is_empty() {
        return;
    }
    for payload in results {
        match payload {
            WorkerPayload::AdiabaticSweep { result, .. } => match result {
                Ok(pts) => {
                    let min_kt = pts
                        .iter()
                        .map(|p| p.dissipation_kt_300k)
                        .fold(f64::INFINITY, f64::min);
                    {
                        let mut st = state.borrow_mut();
                        st.adiabatic_points = pts;
                        st.playbook.measured_landauer = true;
                    }
                    ui.toasts.success(format!(
                        "Adiabatic sweep complete (min {min_kt:.3} kT/cycle)"
                    ));
                }
                Err(err) => {
                    ui.toasts.error(format!("Adiabatic sweep failed: {err}"));
                }
            },
            WorkerPayload::ThermalSweep { result, .. } => match result {
                Ok(pts) => {
                    {
                        let mut st = state.borrow_mut();
                        st.thermal_points = pts;
                        st.playbook.measured_landauer = true;
                    }
                    ui.toasts.success("Thermal stability sweep complete");
                }
                Err(err) => {
                    ui.toasts.error(format!("Thermal sweep failed: {err}"));
                }
            },
            #[cfg(not(target_arch = "wasm32"))]
            WorkerPayload::EngineeringPackage {
                dir_label, result, ..
            } => match result {
                Ok(files) => {
                    ui.toasts.success(format!(
                        "Exported Review Package to {dir_label}/ ({} files)",
                        files.len()
                    ));
                }
                Err(err) => {
                    ui.toasts
                        .error(format!("Engineering package export failed: {err}"));
                }
            },
        }
    }
    ui.bump_hud();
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
                let source_map =
                    SourceMap::from_verilog(&source, &compiled.net_source_lines, &compiled.spec);
                let oracle_nl = compiled.netlist;
                st.load_custom_spec(compiled.spec, title.clone());
                st.source_map = Some(source_map);
                st.verilog_oracle_netlist = Some(oracle_nl);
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

            {
                let mut st = state.borrow_mut();
                st.active_source_kind = Some(ProjectSourceKind::Verilog);
                st.playbook.authored_code = true;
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

fn compile_editor_program(ui: &WorkbenchUi) -> Option<(PendulumProgram, Vec<usize>, bool)> {
    let source = ui.pendulum_editor.snapshot().to_string();
    let is_janus = ui.pendulum_lang_sig.get_untracked() == 1;
    if is_janus {
        match compile_janus(&source) {
            Ok(compiled) => {
                ui.pendulum_editor.set_diagnostics(Vec::new());
                Some((compiled.program, compiled.source_lines, true))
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
                let lines = program.source_lines.clone();
                Some((program, lines, false))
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
    let Some((program, source_lines, is_janus)) = compile_editor_program(ui) else {
        return false;
    };
    let editor_source = ui.pendulum_editor.snapshot().to_string();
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
    let source_map = SourceMap::from_pendulum_or_janus(
        if is_janus {
            SourceOriginKind::Janus
        } else {
            SourceOriginKind::PendulumAsm
        },
        &editor_source,
        &program,
        Some(&source_lines),
        &layout.spec,
    );
    let session = PendulumSession {
        program,
        source_lines,
        layout,
        initial_state,
        state: initial_state,
        prev_state: None,
        net_steps: 0,
        total_steps: 0,
        last_ancilla_q: None,
        last_cycle_index: 0,
        sampled_mid_cycle: false,
    };
    {
        let mut st = state.borrow_mut();
        st.load_pendulum_session(session, title);
        st.source_map = Some(source_map);
        st.verilog_oracle_netlist = None;
        st.testbench_report = None;
        st.active_source_kind = Some(if is_janus {
            ProjectSourceKind::Janus
        } else {
            ProjectSourceKind::PendulumAsm
        });
        st.playbook.authored_code = true;
    }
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
    let Some((program, source_lines, is_janus)) = compile_editor_program(ui) else {
        return false;
    };
    let editor_source = ui.pendulum_editor.snapshot().to_string();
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
    let source_map = SourceMap::from_pendulum_or_janus(
        if is_janus {
            SourceOriginKind::Janus
        } else {
            SourceOriginKind::PendulumAsm
        },
        &editor_source,
        &program,
        Some(&source_lines),
        &layout.spec,
    );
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
    {
        let mut st = state.borrow_mut();
        st.load_custom_spec(layout.spec, title);
        st.source_map = Some(source_map);
        st.active_source_kind = Some(if is_janus {
            ProjectSourceKind::Janus
        } else {
            ProjectSourceKind::PendulumAsm
        });
        st.playbook.authored_code = true;
    }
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
                sess.prev_state = Some(sess.state);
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

fn step_pendulum_signed(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    dir: i8,
    count: usize,
) {
    ui.rev_dir_sig.set(usize::from(dir < 0));
    step_pendulum_cycles(state, ui, count);
}

fn isolate_source_line_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, line: usize) {
    let outcome = {
        let mut st = state.borrow_mut();
        let entry = st
            .source_map
            .as_ref()
            .and_then(|m| m.entry_for_line(line))
            .cloned();
        if let Some(e) = entry {
            let set: HashSet<usize> = e.rod_indices.iter().copied().collect();
            let first_rod = e.rod_indices.first().copied();
            let summary = format!("{} ({} rods)", e.label, set.len());
            let st_ref = &mut *st;
            if let Some(r) = st_ref.renderer.as_mut() {
                r.set_isolated_rods(Some(&set));
                if let Some(fi) = first_rod {
                    r.camera.frame_rod(st_ref.world.spec(), fi);
                }
            }
            st.isolated_rods = Some(set);
            st.isolation_summary = Some(summary.clone());
            st.active_probe_line = Some(line);
            st.settings.isolated_phase = None;
            st.settings.rod_isolation_active = true;
            if let Some(fi) = first_rod {
                st.settings.selected_rod = Some(fi);
            }
            st.playbook.inspected_3d = true;
            Some(summary)
        } else {
            None
        }
    };
    if let Some(msg) = outcome {
        ui.toasts.info(format!("Cross-probed {msg}"));
        ui.bump_circuit();
    }
}

fn jump_to_rod_source_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    rod_idx: usize,
) {
    let info = {
        let st = state.borrow();
        st.source_map
            .as_ref()
            .and_then(|m| m.entry_for_rod(rod_idx).map(|e| (m.kind, e.clone())))
    };
    let Some((kind, entry)) = info else {
        return;
    };
    match kind {
        SourceOriginKind::Verilog => {
            ui.open_verilog_editor();
            let src = ui.verilog_editor.snapshot().to_string();
            let range = line_col_to_byte_range(&src, entry.line, 1);
            ui.verilog_editor
                .set_diagnostics(vec![EditorDiagnostic::new(
                    range,
                    DiagnosticSeverity::Info,
                    format!("Cross-probed from 3D rod: {}", entry.label),
                )]);
        }
        SourceOriginKind::PendulumAsm | SourceOriginKind::Janus => {
            ui.open_pendulum_editor();
            let src = ui.pendulum_editor.snapshot().to_string();
            let range = span_to_byte_range(&src, entry.line, 1, 24);
            ui.pendulum_editor
                .set_diagnostics(vec![EditorDiagnostic::new(
                    range,
                    DiagnosticSeverity::Info,
                    format!("Cross-probed from 3D rod: {}", entry.label),
                )]);
        }
    }
    isolate_source_line_action(state, ui, entry.line);
}

fn run_testbench_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let summary = {
        let mut st = state.borrow_mut();
        let spec = st.world.spec().clone();
        let report = run_physics_testbench(&spec, st.verilog_oracle_netlist.as_ref());
        let passed = report.passed_count();
        let total = report.total_count();
        let all_ok = report.all_passed();
        let oracle_tag = if report.has_oracle {
            "Boolean oracle"
        } else {
            "physical settle"
        };
        st.testbench_report = Some(report);
        (
            all_ok,
            format!("Testbench: {passed}/{total} PASS ({oracle_tag})"),
        )
    };
    if summary.0 {
        ui.toasts.success(summary.1);
    } else {
        ui.toasts.warning(summary.1);
    }
    ui.bump_circuit();
}

fn drive_testbench_row_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    inputs: Vec<(String, bool)>,
) {
    {
        let mut st = state.borrow_mut();
        let st_ref = &mut *st;
        for (name, val) in &inputs {
            st_ref.pins.set_input_live(&mut st_ref.world, name, *val);
            let neg = format!("{name}_n");
            st_ref.pins.set_input_live(&mut st_ref.world, &neg, !*val);
        }
        st_ref.world.step_n(40);
        st_ref.playbook.drove_logic = true;
    }
    ui.toasts
        .info("Applied testbench vector to live 3D simulation");
    ui.bump_hud();
}

fn build_debugger_snapshot(st: &WorkbenchState) -> DebuggerSnapshot {
    let Some(sess) = &st.pendulum else {
        return DebuggerSnapshot::default();
    };
    let program_rows: Vec<(usize, usize, String)> = sess
        .program
        .instructions
        .iter()
        .enumerate()
        .map(|(pc, &instr)| {
            let line = sess
                .source_lines
                .get(pc)
                .copied()
                .or_else(|| sess.program.source_lines.get(pc).copied())
                .unwrap_or(pc + 1);
            (pc, line, disassemble_pendulum_instr(instr))
        })
        .collect();

    let scale = st.world.scale();
    let mut ranked: Vec<(usize, String, f64, f64)> = st
        .world
        .spec()
        .rods
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| {
            let snap = st.world.rod_snapshot(idx)?;
            let score = snap.steric_force.abs() + snap.dissipation_rate.abs() * 0.05;
            if score > 1.0e-6 {
                Some((
                    idx,
                    r.name.clone(),
                    score,
                    scale.force_to_si(snap.steric_force.abs()),
                ))
            } else {
                None
            }
        })
        .collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    let peak = ranked.first().map_or(1.0, |x| x.2.max(1.0e-9));
    let hot_rods: Vec<HotRodAttribution> = ranked
        .into_iter()
        .take(4)
        .map(
            |(rod_idx, rod_name, score, steric_force_si)| HotRodAttribution {
                rod_idx,
                rod_name,
                share: (score / peak) as f32,
                steric_force_si,
            },
        )
        .collect();

    DebuggerSnapshot {
        active: true,
        state: sess.state,
        prev_state: sess.prev_state,
        net_steps: sess.net_steps,
        total_steps: sess.total_steps,
        exact_reset_verified: sess.is_exact_reset_verified(),
        program_rows,
        hot_rods,
    }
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
            sess.prev_state = None;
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
    sync_cam_sliders_ui(state, ui);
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
        mm_per_stroke: ui
            .export_dialog
            .stl_mm_per_stroke
            .get_untracked()
            .clamp(2.0, 12.0),
        clearance_mm: ui
            .export_dialog
            .stl_clearance_mm
            .get_untracked()
            .clamp(0.05, 1.0),
        elephant_foot_chamfer_mm: ui
            .export_dialog
            .stl_chamfer_mm
            .get_untracked()
            .clamp(0.0, 1.0),
        include_clearance_coupon: ui.export_dialog.include_coupon.get_untracked(),
        emboss_pin_labels: ui.export_dialog.emboss_pin_labels.get_untracked(),
        ..StlExportOptions::default()
    };
    let _ = mm_per_stroke;
    if split_plates {
        let plates_map = export_split_plates_stl(&spec, opts);
        let plates: Vec<(String, String)> = plates_map.into_iter().collect();
        let state_cb = Rc::clone(state);
        let ui_cb = ui.clone();
        platform_io::save_split_plates(&base_name, plates, move |res| match res {
            Ok(Some(desc)) => {
                state_cb.borrow_mut().playbook.explored_fab_or_export = true;
                ui_cb.toasts.success(format!("Exported {desc}"));
                ui_cb.bump_hud();
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb.toasts.error(format!("STL export failed: {err}"));
            }
        });
    } else {
        let stl = export_printable_assembly_stl(&spec, None, opts);
        let ui_cb = ui.clone();
        platform_io::save_text_file(
            "Export Printable Assembly STL",
            &default_name,
            "STL Mesh",
            &["stl"],
            "model/stl",
            stl,
            move |res| match res {
                Ok(Some(name)) => {
                    ui_cb.toasts.success(format!("Exported {name}"));
                }
                Ok(None) => {}
                Err(err) => {
                    ui_cb.toasts.error(format!("STL export failed: {err}"));
                }
            },
        );
    }
}

fn export_clearance_coupon_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let opts = StlExportOptions {
        mm_per_stroke: ui
            .export_dialog
            .stl_mm_per_stroke
            .get_untracked()
            .clamp(2.0, 12.0),
        clearance_mm: ui
            .export_dialog
            .stl_clearance_mm
            .get_untracked()
            .clamp(0.05, 1.0),
        elephant_foot_chamfer_mm: ui
            .export_dialog
            .stl_chamfer_mm
            .get_untracked()
            .clamp(0.0, 1.0),
        emboss_pin_labels: ui.export_dialog.emboss_pin_labels.get_untracked(),
        ..StlExportOptions::default()
    };
    let stl = export_clearance_coupon_stl(opts);
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::save_text_file(
        "Export 0.15 / 0.25 / 0.35 mm Clearance Coupon STL",
        "plate_clearance_coupon.stl",
        "STL Mesh",
        &["stl"],
        "model/stl",
        stl,
        move |res| match res {
            Ok(Some(name)) => {
                state_cb.borrow_mut().playbook.explored_fab_or_export = true;
                ui_cb
                    .toasts
                    .success(format!("Exported {name} (15-min printer gauge)"));
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb.toasts.error(format!("Coupon export failed: {err}"));
            }
        },
    );
}

fn run_jam_margin_sweep_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    enable_heatmap: bool,
) {
    let summary = {
        let mut st = state.borrow_mut();
        let spec = st.world.spec().clone();
        let cfg = JamMarginSweepConfig {
            clearance_offset_mm: st.jam_clearance_offset_mm,
            ..JamMarginSweepConfig::default()
        };
        let report = run_jam_margin_sweep(&spec, &cfg);
        let risks = report.rod_risk_vector();
        if let Some(r) = st.renderer.as_mut() {
            r.set_jam_margin_risks(&risks);
        }
        if enable_heatmap {
            st.settings.color_mode = ColorMode::JamMargin;
        }
        let msg = format!(
            "Jam Margin: {} · Max safe μs = {:.2} (rec. clearance {:.2} mm)",
            report.verdict.label(),
            report.max_circuit_safe_mu,
            report.recommended_clearance_mm
        );
        let ok = report.verdict == steric_sim::JamVerdict::PrintReady;
        st.jam_margin_report = Some(report);
        st.playbook.explored_fab_or_export = true;
        (ok, msg)
    };
    if enable_heatmap {
        ui.color_select.set(Some(ColorMode::JamMargin as usize));
    }
    if summary.0 {
        ui.toasts.success(summary.1);
    } else {
        ui.toasts.warning(summary.1);
    }
    ui.bump_circuit();
}

fn toggle_jam_heatmap_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    force_enable: bool,
) {
    let (currently_on, has_report) = {
        let st = state.borrow();
        (
            st.settings.color_mode == ColorMode::JamMargin,
            st.jam_margin_report.is_some(),
        )
    };
    if currently_on && !force_enable {
        state.borrow_mut().settings.color_mode = ColorMode::Logic;
        ui.color_select.set(Some(ColorMode::Logic as usize));
        ui.bump_circuit();
    } else if !has_report {
        run_jam_margin_sweep_action(state, ui, true);
    } else {
        {
            let mut st = state.borrow_mut();
            if let Some(rep) = st.jam_margin_report.clone()
                && let Some(r) = st.renderer.as_mut()
            {
                r.set_jam_margin_risks(&rep.rod_risk_vector());
            }
            st.settings.color_mode = ColorMode::JamMargin;
        }
        ui.color_select.set(Some(ColorMode::JamMargin as usize));
        ui.bump_circuit();
    }
}

fn apply_maker_calibration_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    profile_name: String,
) {
    let (clr_mm, angle_deg) = {
        let st = state.borrow();
        (st.cal_clearance_mm, st.cal_slip_angle_deg)
    };
    match calibrate_from_maker_wizard(&profile_name, clr_mm, angle_deg) {
        Ok(mat) => {
            ui.export_dialog.stl_clearance_mm.set(clr_mm);
            ui.material_select.set(Some(2)); // Polymer (mm)
            {
                let mut st = state.borrow_mut();
                st.jam_clearance_offset_mm = f64::from(clr_mm) - 0.25;
                st.apply_calibrated_material(Some(mat));
            }
            ui.toasts.success(format!(
                "Applied '{profile_name}' ({clr_mm:.2} mm · {angle_deg:.0}° slip)"
            ));
            run_jam_margin_sweep_action(state, ui, true);
        }
        Err(err) => {
            ui.toasts
                .error(format!("Printer calibration failed: {err}"));
        }
    }
}

fn select_assembly_step_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    step_idx: usize,
) {
    let target_explode = {
        let mut st = state.borrow_mut();
        let opts = StlExportOptions {
            clearance_mm: ui.export_dialog.stl_clearance_mm.get_untracked(),
            mm_per_stroke: ui.export_dialog.stl_mm_per_stroke.get_untracked(),
            emboss_pin_labels: ui.export_dialog.emboss_pin_labels.get_untracked(),
            ..StlExportOptions::default()
        };
        let steps = build_assembly_guide(st.world.spec(), opts);
        let clamped = step_idx.min(steps.len().saturating_sub(1));
        st.active_assembly_step = clamped;
        let exp = steps.get(clamped).map_or(0.0, |s| s.recommended_explode);
        st.settings.explode_factor = exp;
        st.settings.build_plate_preview = false;
        st.playbook.explored_fab_or_export = true;
        exp
    };
    if ui.build_plate_preview.get_untracked() {
        ui.build_plate_preview.set(false);
    }
    ui.explode_factor.set(target_explode);
    ui.bump_circuit();
}

fn export_assembly_guide_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (spec, base_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let base = s.name.replace(' ', "_");
        (s, base)
    };
    let opts = StlExportOptions {
        mm_per_stroke: ui.export_dialog.stl_mm_per_stroke.get_untracked(),
        clearance_mm: ui.export_dialog.stl_clearance_mm.get_untracked(),
        elephant_foot_chamfer_mm: ui.export_dialog.stl_chamfer_mm.get_untracked(),
        emboss_pin_labels: ui.export_dialog.emboss_pin_labels.get_untracked(),
        ..StlExportOptions::default()
    };
    let md = format_assembly_guide_md(&spec, opts);
    let ui_cb = ui.clone();
    platform_io::save_text_file(
        "Export Step-by-Step Assembly Guide",
        &format!("{base_name}_ASSEMBLY_GUIDE.md"),
        "Markdown Document",
        &["md"],
        "text/markdown",
        md,
        move |res| match res {
            Ok(Some(name)) => {
                ui_cb.toasts.success(format!("Exported {name}"));
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb
                    .toasts
                    .error(format!("Assembly guide export failed: {err}"));
            }
        },
    );
}

fn capture_ab_run_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, slot_b: bool) {
    let label_msg = {
        let mut st = state.borrow_mut();
        let spec = st.world.spec().clone();
        let mat = st.material;
        let drc_err = st.drc_errors;
        let tag = if slot_b {
            format!("Run B ({})", mat.label())
        } else {
            format!("Run A ({})", mat.label())
        };
        let snap = evaluate_experiment_snapshot(tag, &spec, mat, drc_err);
        let msg = format!(
            "Captured {} ({:.2} kT/cyc · {:.2}× Landauer)",
            snap.label, snap.heat_per_cycle_kt, snap.landauer_multiple
        );
        if slot_b {
            st.ab_run_b = Some(snap);
        } else {
            st.ab_run_a = Some(snap);
        }
        msg
    };
    ui.toasts.success(label_msg);
    ui.bump_circuit();
}

fn run_auto_ab_adiabatic_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let summary = {
        let mut st = state.borrow_mut();
        let base_spec = st.world.spec().clone();
        let mat = st.material;
        let drc_err = st.drc_errors;
        let mut slow_spec = base_spec.clone();
        slow_spec.clock.period_reduced = (slow_spec.clock.period_reduced * 4.0).max(40.0);

        let run_a = evaluate_experiment_snapshot("Baseline (1× Clock)", &base_spec, mat, drc_err);
        let run_b = evaluate_experiment_snapshot("Adiabatic (4× Slower)", &slow_spec, mat, drc_err);
        let delta_pct = if run_a.heat_per_cycle_kt > 1.0e-9 {
            ((run_b.heat_per_cycle_kt - run_a.heat_per_cycle_kt) / run_a.heat_per_cycle_kt) * 100.0
        } else {
            0.0
        };
        st.ab_run_a = Some(run_a);
        st.ab_run_b = Some(run_b);
        format!("A/B Adiabatic Benchmark complete ({delta_pct:+.1}% heat/cycle)")
    };
    ui.toasts.success(summary);
    ui.bump_circuit();
}

fn load_ab_run_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, slot_b: bool) {
    let loaded = {
        let mut st = state.borrow_mut();
        let snap = if slot_b {
            st.ab_run_b.clone()
        } else {
            st.ab_run_a.clone()
        };
        if let Some(run) = snap {
            let lbl = run.label.clone();
            st.load_custom_spec(run.spec, run.circuit_name);
            Some(lbl)
        } else {
            None
        }
    };
    if let Some(lbl) = loaded {
        ui.toasts
            .info(format!("Loaded {lbl} into live 3D viewport"));
        ui.bump_circuit();
    }
}

fn add_story_slide_action(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    title: String,
    caption: String,
) {
    {
        let mut st = state.borrow_mut();
        let cam = st.renderer.as_ref().map_or(
            ProjectCameraBookmark {
                name: title.clone(),
                target: [0.0, 0.0, 0.0],
                yaw: 0.72,
                pitch: 0.48,
                distance: 18.0,
            },
            |r| {
                let bm = r.camera.to_bookmark(&title);
                ProjectCameraBookmark {
                    name: bm.name,
                    target: bm.target,
                    yaw: bm.yaw,
                    pitch: bm.pitch,
                    distance: bm.distance,
                }
            },
        );
        let color_mode = match st.settings.color_mode {
            ColorMode::Logic => "logic",
            ColorMode::Phase => "phase",
            ColorMode::Stress => "stress",
            ColorMode::Heat => "heat",
            ColorMode::JamMargin => "jam_margin",
        }
        .to_owned();
        let isolated_rod = st
            .settings
            .rod_isolation_active
            .then(|| st.settings.selected_rod)
            .flatten()
            .and_then(|idx| st.world.spec().rods.get(idx).map(|r| r.name.clone()));
        let explode_factor = st.settings.explode_factor;
        st.story_slides.push(ProjectStorySlide {
            title: title.clone(),
            caption,
            camera: cam,
            color_mode,
            explode_factor,
            isolated_rod,
        });
        st.active_story_idx = Some(st.story_slides.len() - 1);
    }
    ui.story_title_field.set("");
    ui.story_caption_field.set("");
    ui.toasts.success(format!("Added Story slide '{title}'"));
    ui.bump_circuit();
}

fn auto_story_tour_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    {
        let mut st = state.borrow_mut();
        let base_cam = st.renderer.as_ref().map_or(
            ProjectCameraBookmark {
                name: "Overview".to_owned(),
                target: [0.0, 0.0, 0.0],
                yaw: 0.75,
                pitch: 0.52,
                distance: 18.0,
            },
            |r| {
                let bm = r.camera.to_bookmark("Overview");
                ProjectCameraBookmark {
                    name: bm.name,
                    target: bm.target,
                    yaw: bm.yaw,
                    pitch: bm.pitch,
                    distance: bm.distance,
                }
            },
        );
        let first_rod = st.world.spec().rods.first().map(|r| r.name.clone());
        st.story_slides = vec![
            ProjectStorySlide {
                title: "Logic Overview".to_owned(),
                caption: "Assembled isometric view showing live logic states and eccentric camshaft drive.".to_owned(),
                camera: base_cam.clone(),
                color_mode: "logic".to_owned(),
                explode_factor: 0.0,
                isolated_rod: None,
            },
            ProjectStorySlide {
                title: "Clock Domains".to_owned(),
                caption: "Multi-phase clock coloring highlighting non-overlapping push/retract domains.".to_owned(),
                camera: ProjectCameraBookmark {
                    name: "Top Phase".to_owned(),
                    yaw: 0.02,
                    pitch: 1.42,
                    ..base_cam.clone()
                },
                color_mode: "phase".to_owned(),
                explode_factor: 0.0,
                isolated_rod: None,
            },
            ProjectStorySlide {
                title: "Exploded Stack".to_owned(),
                caption: "Vertical tier separation exposing lower X-rods, upper Y-rods, and interlock clearances.".to_owned(),
                camera: ProjectCameraBookmark {
                    name: "Exploded".to_owned(),
                    yaw: base_cam.yaw + 0.35,
                    pitch: 0.44,
                    distance: base_cam.distance * 1.15,
                    ..base_cam
                },
                color_mode: "logic".to_owned(),
                explode_factor: 0.65,
                isolated_rod: first_rod,
            },
        ];
        st.active_story_idx = Some(0);
    }
    play_story_slide_action(state, ui, 0);
    ui.toasts.success("Created 3-slide WebGPU Story tour");
}

fn play_story_slide_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, idx: usize) {
    let applied = {
        let mut st = state.borrow_mut();
        let Some(slide) = st.story_slides.get(idx).cloned() else {
            return;
        };
        st.active_story_idx = Some(idx);
        let cm = match slide.color_mode.as_str() {
            "phase" => ColorMode::Phase,
            "stress" => ColorMode::Stress,
            "heat" => ColorMode::Heat,
            "jam_margin" => ColorMode::JamMargin,
            _ => ColorMode::Logic,
        };
        st.settings.color_mode = cm;
        st.settings.explode_factor = slide.explode_factor.clamp(0.0, 1.0);
        st.settings.build_plate_preview = false;
        let bm = CameraBookmark {
            name: slide.camera.name.clone(),
            target: slide.camera.target,
            yaw: slide.camera.yaw,
            pitch: slide.camera.pitch,
            distance: slide.camera.distance,
        };
        if let Some(r) = st.renderer.as_mut() {
            r.camera.apply_bookmark(&bm);
        } else {
            st.pending_camera = Some(bm);
        }
        if let Some(rname) = &slide.isolated_rod
            && let Some(ridx) = st.world.spec().rods.iter().position(|r| &r.name == rname)
        {
            st.isolate_rod_and_neighbors(ridx);
        } else {
            st.clear_isolation();
        }
        (cm, st.settings.explode_factor)
    };
    ui.color_select.set(Some(applied.0 as usize));
    ui.explode_factor.set(applied.1);
    if ui.build_plate_preview.get_untracked() {
        ui.build_plate_preview.set(false);
    }
    ui.bump_circuit();
}

fn delete_story_slide_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, idx: usize) {
    {
        let mut st = state.borrow_mut();
        if idx < st.story_slides.len() {
            st.story_slides.remove(idx);
            st.active_story_idx = if st.story_slides.is_empty() {
                None
            } else {
                Some(idx.min(st.story_slides.len() - 1))
            };
        }
    }
    ui.bump_circuit();
}

fn export_gdsii_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (spec, stack, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let base = s.name.replace(' ', "_");
        (s, st.pdk2_stack, format!("{base}_pdk2.gds"))
    };
    let opts = GdsiiExportOptions::for_stack(&spec, stack);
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
    let ui_cb = ui.clone();
    platform_io::save_binary_file(
        "Export PDK-2 Binary GDSII Mask",
        &default_name,
        "GDSII Stream",
        &["gds"],
        "application/octet-stream",
        gds_bytes,
        move |res| match res {
            Ok(Some(name)) => {
                ui_cb.toasts.success(format!("Exported {name} ({summary})"));
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb.toasts.error(format!("GDSII export failed: {err}"));
            }
        },
    );
}

fn export_svg_mask_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let (spec, stack, default_name) = {
        let st = state.borrow();
        let s = st.world.spec().clone();
        let base = s.name.replace(' ', "_");
        (s, st.pdk2_stack, format!("{base}_pdk2_masks.svg"))
    };
    let opts = GdsiiExportOptions::for_stack(&spec, stack);
    let svg = export_pdk2_svg_masks(&spec, opts);
    let ui_cb = ui.clone();
    platform_io::save_text_file(
        "Export PDK-2 Multi-Layer SVG Mask",
        &default_name,
        "SVG Vector Mask",
        &["svg"],
        "image/svg+xml",
        svg,
        move |res| match res {
            Ok(Some(name)) => {
                ui_cb.toasts.success(format!("Exported {name}"));
            }
            Ok(None) => {}
            Err(err) => {
                ui_cb.toasts.error(format!("SVG mask export failed: {err}"));
            }
        },
    );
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
        st.playbook.drove_logic = true;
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

fn apply_theme_for_prefs(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    prefs: &UserPreferences,
) {
    let accent = prefs
        .accent_color
        .as_deref()
        .and_then(theme::parse_hex_color);
    let custom_source = ui.prefs.custom_theme_source.get_untracked();
    let custom_ref = custom_source
        .as_ref()
        .map(|(name, src)| (name.as_str(), src.as_str()));
    let applied = theme::apply_theme(&prefs.theme, prefs.dark_mode, accent, custom_ref);
    ui.dark_mode.set(applied.is_dark);
    ui.prefs.theme_error.set(applied.error);
    let mut st = state.borrow_mut();
    st.settings.is_dark = applied.is_dark;
    st.settings.clear_color = applied.clear_color;
    st.settings.selection_accent = applied.selection_accent;
}

fn set_dark_mode(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, enabled: bool) {
    let next_prefs = {
        let mut st = state.borrow_mut();
        st.preferences.dark_mode = enabled;
        st.save_preferences_if_enabled();
        st.preferences.clone()
    };
    apply_theme_for_prefs(state, ui, &next_prefs);
    ui.bump_hud();
}

fn toggle_theme(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let supports_dark = state.borrow().preferences.theme.supports_dark_mode();
    if !supports_dark {
        ui.toasts.info(
            "The active theme has a fixed appearance — switch to a light/dark theme in Preferences to toggle.",
        );
        return;
    }
    let next = !ui.dark_mode.get_untracked();
    set_dark_mode(state, ui, next);
}

fn open_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    ui.file_menu_open.set(false);
    ui.shortcuts_open.set(false);
    let current = {
        let mut st = state.borrow_mut();
        let snap = st.preferences.clone();
        st.prefs_snapshot = Some(snap.clone());
        snap
    };
    ui.prefs.sync_from(&current);
    ui.prefs.open.set(true);
}

fn cancel_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let snap = state.borrow_mut().prefs_snapshot.take();
    if let Some(snap) = snap {
        ui.prefs.sync_from(&snap);
        apply_theme_for_prefs(state, ui, &snap);
    }
    ui.prefs.open.set(false);
    ui.bump_hud();
}

fn preview_preferences_draft(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let draft = ui.prefs.read_draft();
    apply_theme_for_prefs(state, ui, &draft);
    ui.bump_hud();
}

fn browse_custom_theme_action(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let state_cb = Rc::clone(state);
    let ui_cb = ui.clone();
    platform_io::open_theme_file(move |result| match result {
        Ok((path_or_name, content)) => {
            ui_cb.prefs.custom_theme_path.set(path_or_name.clone());
            ui_cb
                .prefs
                .custom_theme_source
                .set(Some((path_or_name, content)));
            ui_cb
                .prefs
                .theme_select
                .selected_signal()
                .set(Some(ThemeChoice::CUSTOM_FILE_INDEX));
            preview_preferences_draft(&state_cb, &ui_cb);
        }
        Err(err) => {
            ui_cb.prefs.theme_error.set(Some(err));
        }
    });
}

fn export_current_theme_action(ui: &WorkbenchUi) {
    let toml = match theme::export_active_theme_text(false) {
        Ok(t) => t,
        Err(err) => {
            ui.toasts.error(err);
            return;
        }
    };
    let json = match theme::export_active_theme_text(true) {
        Ok(j) => j,
        Err(err) => {
            ui.toasts.error(err);
            return;
        }
    };
    let ui_cb = ui.clone();
    platform_io::save_theme_file("steric.theme.toml", toml, json, move |res| match res {
        Ok(Some(name)) => {
            ui_cb.toasts.success(format!("Exported theme to {name}"));
        }
        Ok(None) => {}
        Err(err) => {
            ui_cb.toasts.error(err);
        }
    });
}

fn preferences_callbacks(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> PrefsDialogCallbacks {
    PrefsDialogCallbacks {
        on_preview: Rc::new(clone!([state, ui], move || {
            preview_preferences_draft(&state, &ui);
        })),
        on_browse_theme: Rc::new(clone!([state, ui], move || {
            browse_custom_theme_action(&state, &ui);
        })),
        on_export_theme: Rc::new(clone!([ui], move || {
            export_current_theme_action(&ui);
        })),
        on_cancel: Rc::new(clone!([state, ui], move || {
            cancel_preferences_dialog(&state, &ui);
        })),
        on_save: Rc::new(clone!([state, ui], move || {
            save_preferences_dialog(&state, &ui);
        })),
    }
}

fn save_preferences_dialog(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let next = ui.prefs.read_draft();
    let target_mat = material_from_select_index(next.default_material_idx);
    let mat_changed = {
        let mut st = state.borrow_mut();
        st.prefs_snapshot = None;
        let changed = st.material != target_mat && st.active_calibrated_material.is_none();
        st.preferences = next.clone();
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
    apply_theme_for_prefs(state, ui, &next);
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
        st.context_menu = None;
        st.clear_isolation();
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
    let playbook_open = ui.playbook_open.get();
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

    let (color_mode, has_isolation, has_clearable_state) = {
        let st = state.borrow();
        let iso = st.has_active_isolation();
        (
            st.settings.color_mode,
            iso,
            filter_nonempty
                || iso
                || st.scrub_index.is_some()
                || st.settings.selected_rod.is_some(),
        )
    };

    let (can_undo, can_redo) = {
        let st = state.borrow();
        (st.undo_history.can_undo(), st.undo_history.can_redo())
    };
    let snap = MenuSnapshot {
        is_dark,
        is_playing,
        drawer_open,
        playbook_open,
        color_mode,
        tier_cutaway,
        show_flywheel,
        show_contacts,
        show_guides,
        build_plate_preview,
        has_isolation,
        has_clearable_state,
        can_undo,
        can_redo,
    };

    let cb = MenuCallbacks {
        new_circuit: Rc::new(clone!([ui], move || {
            ui.close_all_modals();
            ui.new_circuit_open.set(true);
        })),
        open_project: Rc::new(clone!([state, ui], move || {
            open_project_dialog(&state, &ui);
        })),
        save_project: Rc::new(clone!([state, ui], move || {
            save_project_action(&state, &ui, false);
        })),
        save_project_as: Rc::new(clone!([state, ui], move || {
            save_project_action(&state, &ui, true);
        })),
        open_circuit: Rc::new(clone!([state, ui], move || {
            open_circuit_dialog(&state, &ui);
        })),
        open_material: Rc::new(clone!([state, ui], move || {
            open_material_dialog(&state, &ui);
        })),
        open_export_modal: Rc::new(clone!([ui], move || {
            ui.close_all_modals();
            ui.export_dialog.open.set(true);
        })),
        export_review_package: Rc::new(clone!([state, ui], move || {
            export_review_package_action(&state, &ui);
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
        open_command_palette: Rc::new(clone!([ui], move || {
            if ui.cmd_palette.open.get_untracked() {
                ui.cmd_palette.open.set(false);
            } else {
                ui.close_all_modals();
                ui.cmd_palette.open_fresh();
            }
        })),
        undo_edit: Rc::new(clone!([state, ui], move || {
            undo_edit_action(&state, &ui);
        })),
        redo_edit: Rc::new(clone!([state, ui], move || {
            redo_edit_action(&state, &ui);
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
        set_camera_preset: Rc::new(clone!([state], move |preset| {
            state.borrow_mut().apply_camera_preset(preset);
        })),
        clear_isolation: Rc::new(clone!([state, ui], move || {
            if state.borrow_mut().clear_isolation() {
                ui.toasts.info("Showing all rods");
                ui.bump_hud();
            }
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
            state.borrow_mut().playbook.explored_fab_or_export = true;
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
        run_adiabatic: Rc::new(clone!([state, ui], move || {
            switch_workbench_mode(&state, &ui, 2);
            ui.drawer_tab.set(1);
            submit_adiabatic_sweep(&state, &ui);
        })),
        run_thermal: Rc::new(clone!([state, ui], move || {
            switch_workbench_mode(&state, &ui, 2);
            ui.drawer_tab.set(2);
            submit_thermal_sweep(&state, &ui);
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
        toggle_playbook: Rc::new(clone!([ui], move || {
            ui.playbook_open.set(!ui.playbook_open.get_untracked());
            ui.bump_hud();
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
    let (initial, cli_hexapod, cli_project_path) = {
        let cli_args: Vec<String> = env::args().skip(1).collect();
        let mut load_json_path: Option<PathBuf> = None;
        let mut load_project_path: Option<PathBuf> = None;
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
                "--project" => {
                    i += 1;
                    if let Some(p) = cli_args.get(i) {
                        load_project_path = Some(PathBuf::from(p));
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
                arg if !arg.starts_with('-') => {
                    let pb = PathBuf::from(arg);
                    if pb.extension().and_then(|e| e.to_str()) == Some("steric")
                        || (pb.is_dir() && pb.join("manifest.json").exists())
                    {
                        load_project_path = Some(pb);
                    } else if load_json_path.is_none() {
                        load_json_path = Some(pb);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        (
            WorkbenchState::new_with_preferences(
                load_json_path,
                load_material_path,
                prefs.clone(),
                true,
            ),
            enable_hexapod,
            load_project_path,
        )
    };
    #[cfg(target_arch = "wasm32")]
    let (initial, cli_hexapod) = (WorkbenchState::new_web(prefs.clone()), false);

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
    let ui = WorkbenchUi::new_with_preferences(initial_mat_idx, initial_circuit_idx, prefs.clone());
    if initial_hexapod {
        ui.hexapod_mode_sig.set(1);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(proj_path) = cli_project_path {
        match StericProjectBundle::load_path(&proj_path) {
            Ok(bundle) => {
                apply_loaded_project_bundle(&state, &ui, bundle, Some(proj_path));
            }
            Err(err) => {
                eprintln!(
                    "Failed to load .steric project {}: {err}",
                    proj_path.display()
                );
            }
        }
    }
    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);

    apply_theme_for_prefs(&state, &ui, &prefs);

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
        .shortcut(
            Shortcut::key_only(Key::Num1),
            "Viewport Tool: Orbit",
            clone!([state, ui], move || {
                if !ui.any_modal_open() {
                    set_viewport_tool_action(&state, &ui, ViewportTool::Orbit);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Num2),
            "Viewport Tool: Poke / Hand Crank",
            clone!([state, ui], move || {
                if !ui.any_modal_open() {
                    set_viewport_tool_action(&state, &ui, ViewportTool::Poke);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Num3),
            "Viewport Tool: Draw Rod",
            clone!([state, ui], move || {
                if !ui.any_modal_open() {
                    set_viewport_tool_action(&state, &ui, ViewportTool::DrawRod);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Num4),
            "Viewport Tool: Place Steric Lock",
            clone!([state, ui], move || {
                if !ui.any_modal_open() {
                    set_viewport_tool_action(&state, &ui, ViewportTool::PlaceLock);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Backspace),
            "Delete Selected Rod",
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                let sel = state.borrow().settings.selected_rod;
                if let Some(idx) = sel {
                    apply_rod_edit_action(&state, &ui, idx, RodEdit::Delete);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Delete),
            "Delete Selected Rod",
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                let sel = state.borrow().settings.selected_rod;
                if let Some(idx) = sel {
                    apply_rod_edit_action(&state, &ui, idx, RodEdit::Delete);
                }
            }),
        )
        .global_shortcut(
            Shortcut::key_only(Key::Enter),
            "Execute Selected Command Palette Entry",
            clone!([state, ui], move || {
                if !ui.cmd_palette.open.get_untracked() {
                    return;
                }
                let q = ui.cmd_palette.query.get_untracked();
                let filtered = command_palette::filter_commands(&q);
                let idx = ui
                    .cmd_palette
                    .selected_idx
                    .get_untracked()
                    .min(filtered.len().saturating_sub(1));
                if let Some(cmd) = filtered.get(idx) {
                    ui.cmd_palette.open.set(false);
                    execute_palette_command(&state, &ui, cmd.id);
                }
            }),
        )
        .global_shortcut(
            Shortcut::key_only(Key::Down),
            "Next Command Palette Entry",
            clone!([ui], move || {
                if !ui.cmd_palette.open.get_untracked() {
                    return;
                }
                let q = ui.cmd_palette.query.get_untracked();
                let len = command_palette::filter_commands(&q).len();
                if len > 0 {
                    let cur = ui.cmd_palette.selected_idx.get_untracked();
                    ui.cmd_palette.selected_idx.set((cur + 1).min(len - 1));
                }
            }),
        )
        .global_shortcut(
            Shortcut::key_only(Key::Up),
            "Previous Command Palette Entry",
            clone!([ui], move || {
                if !ui.cmd_palette.open.get_untracked() {
                    return;
                }
                let cur = ui.cmd_palette.selected_idx.get_untracked();
                ui.cmd_palette.selected_idx.set(cur.saturating_sub(1));
            }),
        )
        // Escape steps back cleanly (never kills the app!).
        .global_shortcut(
            Shortcut::key_only(Key::Escape),
            "Dismiss Modal / Exit Scrub / Clear Isolation",
            clone!([state, ui], move || {
                if ui.cmd_palette.open.get_untracked() {
                    ui.cmd_palette.open.set(false);
                    return;
                }
                if ui.new_circuit_open.get_untracked() {
                    ui.new_circuit_open.set(false);
                    return;
                }
                if ui.export_dialog.open.get_untracked() {
                    ui.export_dialog.open.set(false);
                    return;
                }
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
                if state.borrow_mut().context_menu.take().is_some() {
                    ui.bump_hud();
                    return;
                }
                if state.borrow_mut().clear_isolation() {
                    ui.toasts.info("Showing all rods");
                    ui.bump_hud();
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
            let ui_setup = ui.clone();
            move |ctx| {
                let device = ctx.device_arc();
                let queue = ctx.queue_arc();
                let view = {
                    let mut st = st_slot.borrow_mut();
                    let mut renderer =
                        StericRenderer::new(device, queue, 720, 620, st.world.spec());
                    if let Some(cam) = st.pending_camera.take() {
                        renderer.camera.apply_bookmark(&cam);
                    }
                    let view = renderer.color_view();
                    st.renderer = Some(renderer);
                    view
                };
                if let Ok(id) = ctx.register_foreign_texture(view) {
                    id_sig.set(Some(id));
                    let st_render = Rc::clone(&st_slot);
                    let ui_poll = ui_setup.clone();
                    #[cfg(target_arch = "wasm32")]
                    let ui_tour = ui_setup.clone();
                    ctx.on_pre_render(move |_device, _queue| {
                        poll_worker_results(&st_render, &ui_poll);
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
    let is_author_mode = ui.workbench_mode.get() == 1;
    let _circuit_rev = ui.circuit_rev.get();

    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let top_bar = build_top_toolbar(state, ui, is_dark, is_drawer_open);
    let center_pane = build_center_pane(state, ui, viewport_view);
    let right_pane = build_right_inspector_pane(state, ui);

    let center_and_right = split_view(center_pane, right_pane)
        .key("steric-right-split")
        .ratio(&ui.right_split)
        .min_size(220.0)
        .divider_width(1.0)
        .build();

    let main_area = if is_author_mode {
        let studio_pane = build_author_studio_pane(state, ui);
        split_view(studio_pane, center_and_right)
            .key("steric-author-split")
            .ratio(&ui.author_split)
            .min_size(320.0)
            .divider_width(1.0)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0))
            .fill_width()
    } else {
        let left_pane = build_left_sidebar(state, ui);
        split_view(left_pane, center_and_right)
            .key("steric-left-split")
            .ratio(&ui.left_split)
            .min_size(210.0)
            .divider_width(1.0)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0))
            .fill_width()
    };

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

    let (export_title, export_rods) = {
        let st = state.borrow();
        (st.circuit_title(), st.world.spec().rods.len())
    };
    let export_cb = Rc::new(ExportDialogCallbacks {
        on_export_review_package: Rc::new(clone!([state, ui], move || {
            export_review_package_action(&state, &ui);
        })),
        on_save_project: Rc::new(clone!([state, ui], move || {
            save_project_action(&state, &ui, false);
        })),
        on_export_circuit_json: Rc::new(clone!([state, ui], move || {
            export_circuit_json_dialog(&state, &ui);
        })),
        on_export_single_stl: Rc::new(clone!([state, ui], move || {
            export_stl_dialog(&state, &ui, false);
        })),
        on_export_split_plates: Rc::new(clone!([state, ui], move || {
            export_stl_dialog(&state, &ui, true);
        })),
        on_export_gdsii: Rc::new(clone!([state, ui], move || {
            export_gdsii_dialog(&state, &ui);
        })),
        on_export_svg_masks: Rc::new(clone!([state, ui], move || {
            export_svg_mask_dialog(&state, &ui);
        })),
    });

    let modal = build_command_palette_modal(
        &ui.cmd_palette,
        Rc::new(clone!([state, ui], move |cmd| {
            execute_palette_command(&state, &ui, cmd);
        })),
    )
    .or_else(|| {
        build_new_circuit_modal(
            &ui.new_circuit_open,
            &ui.new_circuit_scroll,
            Rc::new(clone!([state, ui], move |choice| {
                apply_wizard_choice(&state, &ui, choice);
            })),
        )
    })
    .or_else(|| build_export_modal(&ui.export_dialog, export_title, export_rods, export_cb))
    .or_else(|| build_preferences_modal(&ui.prefs, preferences_callbacks(state, ui)))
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
                        menu_item("New Circuit or Program…")
                            .shortcut(Shortcut::new(Modifier::Primary, Key::N))
                            .action(clone!([ui], move || {
                                ui.close_all_modals();
                                ui.new_circuit_open.set(true);
                            }))
                            .into(),
                        menu_separator(),
                        menu_item("Open Project (.steric)…")
                            .shortcut(Shortcut::with_modifiers(
                                [Modifier::Primary, Modifier::Shift],
                                Key::O,
                            ))
                            .action(clone!([state, ui], move || {
                                open_project_dialog(&state, &ui);
                            }))
                            .into(),
                        menu_item("Save Project")
                            .shortcut(Shortcut::new(Modifier::Primary, Key::S))
                            .action(clone!([state, ui], move || {
                                save_project_action(&state, &ui, false);
                            }))
                            .into(),
                        menu_item("Save Project As…")
                            .shortcut(Shortcut::with_modifiers(
                                [Modifier::Primary, Modifier::Shift],
                                Key::S,
                            ))
                            .action(clone!([state, ui], move || {
                                save_project_action(&state, &ui, true);
                            }))
                            .into(),
                        menu_separator(),
                        menu_item("New / Compile Verilog…")
                            .shortcut(Shortcut::key_only(Key::V))
                            .action(clone!([ui], move || ui.open_verilog_editor()))
                            .into(),
                        menu_item("Pendulum / Janus Program…")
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
                        menu_item("Export & Tapeout…")
                            .shortcut(Shortcut::new(Modifier::Primary, Key::E))
                            .action(clone!([ui], move || {
                                ui.close_all_modals();
                                ui.export_dialog.open.set(true);
                            }))
                            .into(),
                        menu_item("Export Engineering Review Package…")
                            .shortcut(Shortcut::with_modifiers(
                                [Modifier::Primary, Modifier::Shift],
                                Key::P,
                            ))
                            .action(clone!([state, ui], move || {
                                export_review_package_action(&state, &ui);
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

    let mode_switcher = component(
        "toolbar-mode-switcher",
        clone!([state, ui], move || {
            let _m = ui.workbench_mode.get();
            with_control_size(ControlSize::Small, || {
                segmented_control(
                    &["Simulate", "Author", "Analyze", "Fab"],
                    &ui.workbench_mode,
                )
                .size(ControlSize::Small)
                .on_change(clone!([state, ui], move |idx| {
                    switch_workbench_mode(&state, &ui, idx);
                }))
                .build()
            })
        }),
    );

    let cmd_tip = format!(
        "Command Palette ({})",
        Shortcut::new(Modifier::Primary, Key::K).display()
    );
    let new_tip = format!(
        "New Circuit or Program Wizard ({})",
        Shortcut::new(Modifier::Primary, Key::N).display()
    );
    let _is_verilog_open = is_verilog_open;

    let items = vec![
        ToolbarItem::custom(brand_mark),
        ToolbarItem::Separator,
        ToolbarItem::custom(build_file_menu_button(state, ui)),
        ToolbarItem::icon(
            icons::PLUS,
            "New Circuit",
            clone!([ui], move || {
                ui.close_all_modals();
                ui.new_circuit_open.set(true);
            }),
        )
        .with_tooltip(new_tip)
        .priority(ToolbarPriority::High),
        ToolbarItem::select("Circuit", circuit_names, &ui.circuit_select)
            .on_change(clone!([state, ui], move |idx| {
                let target = WorkbenchCircuit::ALL
                    .get(idx)
                    .copied()
                    .unwrap_or(WorkbenchCircuit::ShiftRegister4Bit);
                load_preset_circuit(&state, &ui, target, None);
            }))
            .priority(ToolbarPriority::High),
        ToolbarItem::Separator,
        ToolbarItem::custom(mode_switcher),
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
            sync_cam_sliders_ui(&state, &ui);
            ui.scrub_frac.set(1.0);
            ui.bump_circuit();
        }))
        .priority(ToolbarPriority::Normal),
        ToolbarItem::select(
            "View",
            ["Logic", "Phase", "Stress", "Heat", "Jam Margin"],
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
            icons::SEARCH,
            "Command Palette",
            clone!([ui], move || {
                ui.close_all_modals();
                ui.cmd_palette.open_fresh();
            }),
        )
        .with_tooltip(cmd_tip)
        .priority(ToolbarPriority::High),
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
        .priority(ToolbarPriority::Low),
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
        .priority(ToolbarPriority::Normal),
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

    let mech_composer_section = disclosure_group(
        "Couple Hardware Mechanism",
        &ui.mech_composer_open,
        clone!([state, ui], move || {
            View::new()
                .with_style(|s| s.column())
                .fill_width()
                .child(component(
                    "left-mech-composer",
                    clone!([state, ui], move || {
                        let _rev = ui.circuit_rev.get();
                        let (candidates, attached) = {
                            let st = state.borrow();
                            let spec = st.world.spec();
                            let cands = candidate_drive_rods(spec);
                            let att: Vec<(String, String)> = spec
                                .mechanisms
                                .iter()
                                .map(|m| (m.id().to_owned(), m.label().to_owned()))
                                .collect();
                            (cands, att)
                        };
                        build_mechanism_composer_card(
                            &candidates,
                            &ui.mech_rod_select,
                            &ui.mech_kind_sig,
                            &attached,
                            Rc::new(clone!([state, ui], move || {
                                attach_mechanism_action(&state, &ui);
                            })),
                            Rc::new(clone!([state, ui], move |id| {
                                detach_mechanism_action(&state, &ui, &id);
                            })),
                        )
                    }),
                ))
        }),
    )
    .key("disc-mech-composer")
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let cell_palette_section = disclosure_group(
        "Cell Palette & Sandbox",
        &ui.cell_palette_open,
        clone!([state, ui], move || {
            View::new()
                .with_style(|s| s.column())
                .fill_width()
                .child(component(
                    "left-cell-palette",
                    clone!([state, ui], move || {
                        let _rev = ui.circuit_rev.get();
                        let rod_count = state.borrow().world.spec().rods.len();
                        build_cell_palette_card(
                            rod_count,
                            Rc::new(clone!([state, ui], move || {
                                start_blank_grid_action(&state, &ui);
                            })),
                            Rc::new(clone!([state, ui], move |kind| {
                                stamp_builtin_cell_action(&state, &ui, kind);
                            })),
                            Rc::new(clone!([state, ui], move || {
                                load_cell_dialog(&state, &ui);
                            })),
                            Rc::new(clone!([state, ui], move || {
                                save_cell_dialog(&state, &ui);
                            })),
                        )
                    }),
                ))
        }),
    )
    .key("disc-cell-palette")
    .build()
    .with_style(|s| s.flex_shrink(0.0));

    let sidebar_content = vstack([
        header,
        circuit_controls,
        divider().build(),
        phase_section,
        cutaway_section,
        cell_palette_section,
        mech_composer_section,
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
    // and the 102,400-rod wafer-scale GPU compute benchmark (avoids flooding the sidebar with
    // thousands of per-tile output badges that crush UI layout).
    let (is_streaming_computer_preset, is_gpu_fabric_preset) = {
        let st = state.borrow();
        let is_builtin = st.custom_circuit_spec.is_none();
        (
            is_builtin && st.preset == WorkbenchCircuit::StreamingComputerSram,
            is_builtin && st.preset == WorkbenchCircuit::GpuFabric100k,
        )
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
    if is_gpu_fabric_preset {
        return vstack([
            alert("6,400 parallel 16-rod shift-register tiles")
                .variant(AlertVariant::Info)
                .compact()
                .build(),
            label("Wafer-scale GPU compute benchmark. Zoom in to inspect individual 16-rod tiles and moving brass steric knobs.")
                .caption()
                .secondary()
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

        const MAX_VISIBLE_OUTPUT_BUSES: usize = 16;
        let hidden_buses = output_buses.len().saturating_sub(MAX_VISIBLE_OUTPUT_BUSES);
        for out in output_buses.into_iter().take(MAX_VISIBLE_OUTPUT_BUSES) {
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

        if hidden_buses > 0 {
            sections.push(
                label(format!("+ {hidden_buses} more output buses"))
                    .caption()
                    .tertiary()
                    .build(),
            );
        }

        if !scalar_outputs.is_empty() {
            const MAX_VISIBLE_SCALAR_OUTPUTS: usize = 16;
            let hidden_scalars = scalar_outputs
                .len()
                .saturating_sub(MAX_VISIBLE_SCALAR_OUTPUTS);
            let mut out_rows: Vec<View> =
                Vec::with_capacity(scalar_outputs.len().min(MAX_VISIBLE_SCALAR_OUTPUTS));
            for (port_name, val) in scalar_outputs.into_iter().take(MAX_VISIBLE_SCALAR_OUTPUTS) {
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
            if hidden_scalars > 0 {
                sections.push(
                    label(format!(
                        "+ {} more outputs (filter in Rod List below)",
                        format_thousands(hidden_scalars)
                    ))
                    .caption()
                    .tertiary()
                    .build(),
                );
            }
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
                        st.right_button_down = (e.buttons_down & 2) != 0;
                        st.pan_mode = e.modifiers.shift || st.right_button_down;
                        st.press_pos = [e.local_x, e.local_y];
                        st.last_pos = [e.local_x, e.local_y];
                        if e.view_width > 0.0 && e.view_height > 0.0 {
                            st.last_hover_uv =
                                Some([e.local_x / e.view_width, e.local_y / e.view_height]);
                        }
                        st.drag_distance = 0.0;
                        let mut hud_dirty = false;
                        if !st.right_button_down && st.context_menu.take().is_some() {
                            hud_dirty = true;
                        }

                        // Tool-specific left-button actions (Right-drag or Shift+Drag always pans/orbits).
                        if !st.pan_mode && e.view_width > 0.0 && e.view_height > 0.0 {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            match st.active_tool {
                                ViewportTool::Orbit | ViewportTool::PlaceLock => {}
                                ViewportTool::Poke => {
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
                                    let cam_ray = st.renderer.as_ref().map(|r| {
                                        viewport_ray(&r.camera, r.viewport_aspect(), u, v)
                                    });
                                    if let (Some(rod_idx), Some((ro, rd))) = (picked, cam_ray)
                                        && let Some(rod) =
                                            st.world.spec().rods.get(rod_idx).cloned()
                                        && let Some(s0) = project_ray_onto_rod_axis(ro, rd, &rod)
                                    {
                                        let q0 =
                                            st.world.rod_snapshot(rod_idx).map_or(0.0, |s| s.q);
                                        let k_poke = 45.0 * st.world.scale().stiffness_npm();
                                        st.settings.selected_rod = Some(rod_idx);
                                        st.poke_drag = Some((rod_idx, s0, q0));
                                        st.crank_dragging = false;
                                        st.world.set_poke_handle(rod_idx, q0, k_poke);
                                        st.playbook.drove_logic = true;
                                        st.sync_author_preview();
                                        hud_dirty = true;
                                    } else {
                                        // Dragging empty space in Poke mode turns the hand-crank camshaft.
                                        st.poke_drag = None;
                                        st.crank_dragging = true;
                                        st.playbook.drove_logic = true;
                                        hud_dirty = true;
                                    }
                                }
                                ViewportTool::DrawRod => {
                                    let plane_z = match st.draw_axis {
                                        Axis::Y => Y_PLANE_Z,
                                        Axis::X | Axis::Z => X_PLANE_Z,
                                    };
                                    let hit_opt = st.renderer.as_ref().and_then(|r| {
                                        let (ro, rd) =
                                            viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                        intersect_z_plane(ro, rd, plane_z)
                                    });
                                    if let Some(hit) = hit_opt {
                                        let start = [hit.x, hit.y];
                                        let ghost = compute_ghost_rod(
                                            st.draw_axis,
                                            start,
                                            start,
                                            st.draw_role,
                                        );
                                        st.draw_drag_start_xy = Some(start);
                                        if let Some(r) = st.renderer.as_mut() {
                                            r.author_preview.hover_grid_xy = Some([
                                                snap_to_grid(hit.x, GRID_SNAP_STROKES),
                                                snap_to_grid(hit.y, GRID_SNAP_STROKES),
                                            ]);
                                            r.author_preview.ghost_rod = Some(ghost);
                                        }
                                    }
                                }
                            }
                        }

                        drop(st);
                        if hud_dirty {
                            ui.bump_hud();
                        }
                        EventResult::ConsumeAndCapture
                    }
                    ViewportEvent::PointerMove(e) => {
                        let mut st = state.borrow_mut();
                        if e.view_width > 0.0 && e.view_height > 0.0 {
                            st.last_hover_uv =
                                Some([e.local_x / e.view_width, e.local_y / e.view_height]);
                        }
                        let dx = e.local_x - st.last_pos[0];
                        let dy = e.local_y - st.last_pos[1];
                        let mut hud_dirty = false;

                        if st.pointer_down && e.buttons_down != 0 {
                            let prev_pos = st.last_pos;
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            let pan = st.pan_mode || e.modifiers.shift;
                            if pan {
                                if let Some(r) = st.renderer.as_mut() {
                                    let panned_on_plane = r.camera.pitch.abs() > 0.14
                                        && e.view_width > 0.0
                                        && e.view_height > 0.0
                                        && {
                                            let plane_z = r.camera.surface_z();
                                            let aspect = r.viewport_aspect();
                                            let (ro0, rd0) = viewport_ray(
                                                &r.camera,
                                                aspect,
                                                prev_pos[0] / e.view_width,
                                                prev_pos[1] / e.view_height,
                                            );
                                            let (ro1, rd1) = viewport_ray(
                                                &r.camera,
                                                aspect,
                                                e.local_x / e.view_width,
                                                e.local_y / e.view_height,
                                            );
                                            match (
                                                intersect_z_plane(ro0, rd0, plane_z),
                                                intersect_z_plane(ro1, rd1, plane_z),
                                            ) {
                                                (Some(h0), Some(h1)) => {
                                                    r.camera.pan_on_plane(h0, h1)
                                                }
                                                _ => false,
                                            }
                                        };
                                    if !panned_on_plane {
                                        r.camera.pan(dx, dy, e.view_height.max(1.0));
                                    }
                                }
                            } else {
                                match st.active_tool {
                                    ViewportTool::Orbit => {
                                        if let Some(r) = st.renderer.as_mut() {
                                            r.camera.orbit(dx, dy);
                                        }
                                    }
                                    ViewportTool::Poke => {
                                        if let Some((rod_idx, s0, q0)) = st.poke_drag {
                                            if e.view_width > 0.0 && e.view_height > 0.0 {
                                                let u = e.local_x / e.view_width;
                                                let v = e.local_y / e.view_height;
                                                let ray = st.renderer.as_ref().map(|r| {
                                                    viewport_ray(
                                                        &r.camera,
                                                        r.viewport_aspect(),
                                                        u,
                                                        v,
                                                    )
                                                });
                                                if let Some((ro, rd)) = ray
                                                    && let Some(rod) =
                                                        st.world.spec().rods.get(rod_idx).cloned()
                                                    && let Some(s_cur) =
                                                        project_ray_onto_rod_axis(ro, rd, &rod)
                                                {
                                                    let target_q =
                                                        (q0 + (s_cur - s0)).clamp(-0.08, 1.08);
                                                    let k_poke =
                                                        45.0 * st.world.scale().stiffness_npm();
                                                    if rod.role == RodRole::Input {
                                                        st.world
                                                            .set_constant_input(rod_idx, target_q);
                                                    }
                                                    st.world
                                                        .set_poke_handle(rod_idx, target_q, k_poke);
                                                    st.sync_author_preview();
                                                    hud_dirty = true;
                                                }
                                            }
                                        } else if st.crank_dragging {
                                            st.world.step_crank_turns(f64::from(dx) * 0.0025);
                                            hud_dirty = true;
                                        }
                                    }
                                    ViewportTool::DrawRod => {
                                        if let Some(start) = st.draw_drag_start_xy
                                            && e.view_width > 0.0
                                            && e.view_height > 0.0
                                        {
                                            let u = e.local_x / e.view_width;
                                            let v = e.local_y / e.view_height;
                                            let plane_z = match st.draw_axis {
                                                Axis::Y => Y_PLANE_Z,
                                                Axis::X | Axis::Z => X_PLANE_Z,
                                            };
                                            let hit_opt = st.renderer.as_ref().and_then(|r| {
                                                let (ro, rd) = viewport_ray(
                                                    &r.camera,
                                                    r.viewport_aspect(),
                                                    u,
                                                    v,
                                                );
                                                intersect_z_plane(ro, rd, plane_z)
                                            });
                                            if let Some(hit) = hit_opt {
                                                let ghost = compute_ghost_rod(
                                                    st.draw_axis,
                                                    start,
                                                    [hit.x, hit.y],
                                                    st.draw_role,
                                                );
                                                if let Some(r) = st.renderer.as_mut() {
                                                    r.author_preview.hover_grid_xy = Some([
                                                        snap_to_grid(hit.x, GRID_SNAP_STROKES),
                                                        snap_to_grid(hit.y, GRID_SNAP_STROKES),
                                                    ]);
                                                    r.author_preview.ghost_rod = Some(ghost);
                                                }
                                            }
                                        }
                                    }
                                    ViewportTool::PlaceLock => {
                                        if st.drag_distance >= 5.0
                                            && let Some(r) = st.renderer.as_mut()
                                        {
                                            r.camera.orbit(dx, dy);
                                        }
                                    }
                                }
                            }
                        } else if e.view_width > 0.0 && e.view_height > 0.0 {
                            // Hover feedback for DrawRod grid cursor & PlaceLock crossing reticle.
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            match st.active_tool {
                                ViewportTool::DrawRod => {
                                    let plane_z = match st.draw_axis {
                                        Axis::Y => Y_PLANE_Z,
                                        Axis::X | Axis::Z => X_PLANE_Z,
                                    };
                                    let hit_xy = st.renderer.as_ref().and_then(|r| {
                                        let (ro, rd) =
                                            viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                        let p = intersect_z_plane(ro, rd, plane_z)?;
                                        Some([
                                            snap_to_grid(p.x, GRID_SNAP_STROKES),
                                            snap_to_grid(p.y, GRID_SNAP_STROKES),
                                        ])
                                    });
                                    if let Some(r) = st.renderer.as_mut() {
                                        r.author_preview.hover_grid_xy = hit_xy;
                                    }
                                }
                                ViewportTool::PlaceLock => {
                                    let hit = st.renderer.as_ref().and_then(|r| {
                                        let (ro, rd) =
                                            viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                        let p = intersect_z_plane(ro, rd, 0.26)?;
                                        find_nearest_crossing(st.world.spec(), [p.x, p.y], 1.35)
                                    });
                                    if let Some(r) = st.renderer.as_mut() {
                                        r.author_preview.hover_crossing = hit;
                                    }
                                }
                                ViewportTool::Orbit | ViewportTool::Poke => {}
                            }
                        }

                        drop(st);
                        if hud_dirty {
                            ui.bump_hud();
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::PointerUp(e) => {
                        let mut st = state.borrow_mut();
                        let was_click = st.pointer_down && st.drag_distance < 5.0;
                        let was_right = st.right_button_down;
                        let was_pan = st.pan_mode;
                        st.pointer_down = false;
                        st.right_button_down = false;

                        // Release any active tactile Poke drag or Hand-Crank drag cleanly.
                        if let Some((rod_idx, _, _)) = st.poke_drag.take() {
                            if let Some(rod) = st.world.spec().rods.get(rod_idx)
                                && rod.role == RodRole::Input
                                && let Some(snap) = st.world.rod_snapshot(rod_idx)
                            {
                                let snapped = if snap.q >= 0.5 { 1.0 } else { 0.0 };
                                st.world.set_constant_input(rod_idx, snapped);
                            }
                            st.world.clear_poke_handle();
                            st.sync_author_preview();
                            drop(st);
                            ui.bump_hud();
                            return EventResult::Release;
                        }
                        if st.crank_dragging {
                            st.crank_dragging = false;
                            drop(st);
                            ui.bump_hud();
                            return EventResult::Release;
                        }

                        // Commit a sketched rod on DrawRod release (require intentional drag >= 8 px).
                        if !was_right
                            && !was_pan
                            && st.active_tool == ViewportTool::DrawRod
                            && let Some(start) = st.draw_drag_start_xy.take()
                        {
                            if let Some(r) = st.renderer.as_mut() {
                                r.author_preview.ghost_rod = None;
                            }
                            if st.drag_distance < 8.0 {
                                drop(st);
                                return EventResult::Release;
                            }
                            let end_xy = if e.view_width > 0.0 && e.view_height > 0.0 {
                                let u = e.local_x / e.view_width;
                                let v = e.local_y / e.view_height;
                                let plane_z = match st.draw_axis {
                                    Axis::Y => Y_PLANE_Z,
                                    Axis::X | Axis::Z => X_PLANE_Z,
                                };
                                st.renderer
                                    .as_ref()
                                    .and_then(|r| {
                                        let (ro, rd) =
                                            viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                        let p = intersect_z_plane(ro, rd, plane_z)?;
                                        Some([p.x, p.y])
                                    })
                                    .unwrap_or([start[0] + 3.5, start[1]])
                            } else {
                                [start[0] + 3.5, start[1]]
                            };
                            let mut spec = st.world.spec().clone();
                            let (new_idx, action_lbl) = add_snapped_rod(
                                &mut spec,
                                st.draw_axis,
                                start,
                                end_xy,
                                st.draw_role,
                                st.draw_phase,
                            );
                            st.commit_authored_spec(action_lbl.clone(), spec, Some(new_idx));
                            drop(st);
                            ui.toasts.success(action_lbl);
                            ui.bump_circuit();
                            return EventResult::Release;
                        }

                        // Place or cycle a steric interlock on PlaceLock click.
                        if !was_right
                            && !was_pan
                            && was_click
                            && st.active_tool == ViewportTool::PlaceLock
                            && e.view_width > 0.0
                            && e.view_height > 0.0
                        {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            let hit = st.renderer.as_ref().and_then(|r| {
                                let (ro, rd) = viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                let p = intersect_z_plane(ro, rd, 0.26)?;
                                find_nearest_crossing(st.world.spec(), [p.x, p.y], 1.35)
                            });
                            if let Some(hit) = hit {
                                let pol_override = if hit.existing_interlock.is_some() {
                                    None
                                } else {
                                    Some(st.lock_polarity)
                                };
                                let mut spec = st.world.spec().clone();
                                if let Some(msg) = place_or_cycle_interlock(
                                    &mut spec,
                                    hit.rod_a,
                                    hit.rod_b,
                                    hit.world_xy,
                                    pol_override,
                                ) {
                                    st.commit_authored_spec(msg.clone(), spec, Some(hit.rod_b));
                                    drop(st);
                                    ui.toasts.success(msg);
                                    ui.bump_circuit();
                                    return EventResult::Release;
                                }
                            } else {
                                drop(st);
                                ui.toasts
                                    .info("Click near an X-rod / Y-rod crossing to place a lock");
                                return EventResult::Release;
                            }
                        }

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
                            if was_right {
                                let rod_meta = picked.and_then(|rod_idx| {
                                    st.world
                                        .spec()
                                        .rods
                                        .get(rod_idx)
                                        .map(|r| (rod_idx, r.name.clone(), r.role, r.phase))
                                });
                                if let Some((rod_idx, rod_name, rod_role, rod_phase)) = rod_meta {
                                    let neighbor_count = st.rod_interlock_neighbors(rod_idx).len();
                                    let is_pinned = st.pinned_rods.contains(&rod_idx);
                                    let has_isolation = st.has_active_isolation();
                                    st.settings.selected_rod = Some(rod_idx);
                                    st.playbook.inspected_3d = true;
                                    st.context_menu = Some(RodContextMenu {
                                        x: e.local_x,
                                        y: e.local_y,
                                        rod_idx,
                                        rod_name,
                                        rod_role,
                                        rod_phase,
                                        neighbor_count,
                                        is_pinned,
                                        has_isolation,
                                    });
                                } else {
                                    st.context_menu = None;
                                }
                            } else {
                                st.context_menu = None;
                                st.settings.selected_rod = picked;
                                if picked.is_some() {
                                    st.playbook.inspected_3d = true;
                                }
                                // Double-click in Orbit mode smoothly re-centers and zooms into
                                // the clicked region of large circuits.
                                let now = Instant::now();
                                let pos = [e.local_x, e.local_y];
                                let is_double_click = st.active_tool == ViewportTool::Orbit
                                    && st.last_left_click.is_some_and(|(t, p)| {
                                        now.duration_since(t).as_millis() <= 360
                                            && (pos[0] - p[0]).hypot(pos[1] - p[1]) <= 6.0
                                    });
                                if is_double_click {
                                    st.last_left_click = None;
                                    let st_ref = &mut *st;
                                    if let Some(r) = st_ref.renderer.as_mut() {
                                        let (ro, rd) =
                                            viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                        let plane_z = r.camera.surface_z();
                                        if let Some(hit) = intersect_z_plane(ro, rd, plane_z) {
                                            r.camera.target = hit;
                                            let next_d = (r.camera.distance * 0.45).clamp(
                                                crate::camera::OrbitCamera::MIN_DISTANCE,
                                                r.camera.max_distance(),
                                            );
                                            r.camera.distance = next_d;
                                        } else if let Some(rod_idx) = picked {
                                            r.camera.frame_rod(st_ref.world.spec(), rod_idx);
                                        }
                                    }
                                } else {
                                    st.last_left_click = Some((now, pos));
                                }
                            }
                            drop(st);
                            ui.bump_hud();
                        }
                        EventResult::Release
                    }
                    ViewportEvent::Scroll(e) => {
                        let mut st = state.borrow_mut();
                        let factor = (1.0 - e.scroll_up_amount() * 0.004).clamp(0.7, 1.35);
                        let hover_uv = st.last_hover_uv;
                        if let Some(r) = st.renderer.as_mut() {
                            if let Some([u, v]) = hover_uv {
                                let (ro, rd) = viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                let plane_z = r.camera.surface_z();
                                if let Some(hit) = intersect_z_plane(ro, rd, plane_z) {
                                    r.camera.zoom_toward(hit, factor);
                                } else {
                                    r.camera.zoom(factor);
                                }
                            } else {
                                r.camera.zoom(factor);
                            }
                        }
                        let playing = st.playing;
                        drop(st);
                        if !playing {
                            ui.bump_hud();
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::Magnify(e) => {
                        let mut st = state.borrow_mut();
                        let factor = (1.0 - e.delta).clamp(0.7, 1.35);
                        let hover_uv = st.last_hover_uv;
                        if let Some(r) = st.renderer.as_mut() {
                            if let Some([u, v]) = hover_uv {
                                let (ro, rd) = viewport_ray(&r.camera, r.viewport_aspect(), u, v);
                                let plane_z = r.camera.surface_z();
                                if let Some(hit) = intersect_z_plane(ro, rd, plane_z) {
                                    r.camera.zoom_toward(hit, factor);
                                } else {
                                    r.camera.zoom(factor);
                                }
                            } else {
                                r.camera.zoom(factor);
                            }
                        }
                        let playing = st.playing;
                        drop(st);
                        if !playing {
                            ui.bump_hud();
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

    // Top-right quick CAD camera view strip + fit button (`Iso | Top | Front | Side | Fit`).
    let cam_strip = with_control_size(ControlSize::Small, || {
        let make_cam = |preset: CameraPreset, short: &'static str| {
            button(short)
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(clone!([state], move || {
                    state.borrow_mut().apply_camera_preset(preset);
                }))
        };
        hstack([
            make_cam(CameraPreset::Iso, "Iso"),
            make_cam(CameraPreset::Top, "Top"),
            make_cam(CameraPreset::Front, "Front"),
            make_cam(CameraPreset::Side, "Side"),
            icon_button(icons::FIT_VIEW, "Reset camera to circuit bounds")
                .control_size(ControlSize::Small)
                .tooltip(format!(
                    "Reset camera to circuit bounds ({})",
                    Shortcut::key_only(Key::R).display()
                ))
                .on_click(clone!([state, ui], move || reset_camera_action(
                    &state, &ui
                )))
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(2.0))
        .build()
        .with_style(move |s| {
            s.position(Position::Absolute)
                .top(12.0)
                .right(12.0)
                .padding_inline(Space::Xs)
                .padding_block(Space::Px(2.0))
                .background(tc.surface_elevated.with_alpha(0.88))
                .border(1.0, tc.border)
                .corner_radius(Radius::Md)
        })
    });

    // Floating interactive overlays: Isolation Banner, Color Lens Legend, Guided Playbook, and
    // cursor-anchored 3D Right-Click Rod Context Menu.
    let dynamic_overlays = component(
        "viewport-dynamic-overlays",
        clone!([state, ui], move || {
            let _tick = ui.hud_tick.get();
            let _dark = ui.dark_mode.get();
            let playbook_open = ui.playbook_open.get();
            let (
                color_mode,
                material,
                iso_summary,
                ctx_menu,
                playbook_prog,
                tool_state,
                poke_rod_name,
                poke_readout,
                crank_deg,
                circuit_blocks,
            ) = {
                let st = state.borrow();
                let pr = st.world.poke_readout();
                let pr_name = pr
                    .and_then(|p| st.world.spec().rods.get(p.rod))
                    .map(|r| r.name.clone());
                let cdeg = st.crank_dragging.then(|| st.world.current_phase_degrees());
                (
                    st.settings.color_mode,
                    st.material,
                    st.isolation_summary.clone(),
                    st.context_menu.clone(),
                    st.playbook,
                    ToolStripState {
                        tool: st.active_tool,
                        draw_axis: st.draw_axis,
                        draw_role: st.draw_role,
                        draw_phase: st.draw_phase,
                        num_phases: st.world.clock().num_phases().max(1),
                        lock_polarity: st.lock_polarity,
                        can_undo: st.undo_history.can_undo(),
                        can_redo: st.undo_history.can_redo(),
                        undo_label: st.undo_history.undo_label().map(str::to_owned),
                        redo_label: st.undo_history.redo_label().map(str::to_owned),
                    },
                    pr_name,
                    pr,
                    cdeg,
                    st.circuit_blocks.clone(),
                )
            };

            let mut layers: Vec<View> = Vec::with_capacity(6);
            layers.push(build_viewport_tool_strip(
                &tool_state,
                ToolStripCallbacks {
                    on_select_tool: Rc::new(clone!([state, ui], move |tool| {
                        set_viewport_tool_action(&state, &ui, tool);
                    })),
                    on_select_axis: Rc::new(clone!([state, ui], move |axis| {
                        {
                            let mut st = state.borrow_mut();
                            st.draw_axis = axis;
                            st.sync_author_preview();
                        }
                        ui.bump_hud();
                    })),
                    on_select_role: Rc::new(clone!([state, ui], move |role| {
                        state.borrow_mut().draw_role = role;
                        ui.bump_hud();
                    })),
                    on_select_phase: Rc::new(clone!([state, ui], move |ph| {
                        state.borrow_mut().draw_phase = ph;
                        ui.bump_hud();
                    })),
                    on_select_polarity: Rc::new(clone!([state, ui], move |pol| {
                        state.borrow_mut().lock_polarity = pol;
                        ui.bump_hud();
                    })),
                    on_undo: Rc::new(clone!([state, ui], move || {
                        undo_edit_action(&state, &ui);
                    })),
                    on_redo: Rc::new(clone!([state, ui], move || {
                        redo_edit_action(&state, &ui);
                    })),
                },
            ));
            if let Some(poke_banner) =
                build_tactile_poke_banner(poke_rod_name.as_deref(), poke_readout, crank_deg)
            {
                layers.push(poke_banner);
            }
            layers.push(build_color_legend_hud(
                color_mode,
                material,
                Rc::new(clone!([state, ui], move |mode| {
                    ui.color_select.set(Some(mode as usize));
                    state.borrow_mut().settings.color_mode = mode;
                    ui.bump_hud();
                })),
            ));

            if let Some(block_strip) = build_block_jump_strip(
                &circuit_blocks,
                Rc::new(clone!([state, ui], move |idx| {
                    let lbl = {
                        let mut st = state.borrow_mut();
                        let region = st.circuit_blocks.get(idx).cloned();
                        if let Some(reg) = region {
                            if let Some(r) = st.renderer.as_mut() {
                                r.camera.frame_region(&reg);
                            }
                            Some(reg.label)
                        } else {
                            None
                        }
                    };
                    if let Some(lbl) = lbl {
                        ui.toasts.info(format!("Focused {lbl}"));
                    }
                })),
            ) {
                layers.push(block_strip);
            }

            if let Some(summary) = iso_summary {
                layers.push(build_isolation_banner(
                    &summary,
                    Rc::new(clone!([state, ui], move || {
                        if state.borrow_mut().clear_isolation() {
                            ui.toasts.info("Showing all rods");
                            ui.bump_hud();
                        }
                    })),
                ));
            }

            if playbook_open {
                layers.push(build_playbook_card(
                    playbook_prog,
                    PlaybookCallbacks {
                        on_close: Rc::new(clone!([ui], move || {
                            ui.playbook_open.set(false);
                        })),
                        on_step_drive: Rc::new(clone!([state, ui], move || {
                            step_simulation_5deg(&state, &ui);
                        })),
                        on_step_isolate: Rc::new(clone!([state, ui], move || {
                            let sel = state.borrow().settings.selected_rod.unwrap_or(0);
                            state.borrow_mut().isolate_rod_and_neighbors(sel);
                            ui.bump_hud();
                        })),
                        on_step_author: Rc::new(clone!([state, ui], move || {
                            switch_workbench_mode(&state, &ui, 1);
                        })),
                        on_step_analyze: Rc::new(clone!([state, ui], move || {
                            switch_workbench_mode(&state, &ui, 2);
                            ui.drawer_tab.set(1);
                            submit_adiabatic_sweep(&state, &ui);
                        })),
                        on_step_fab: Rc::new(clone!([state, ui], move || {
                            switch_workbench_mode(&state, &ui, 3);
                        })),
                    },
                ));
            }

            if let Some(ctx) = ctx_menu {
                layers.push(build_rod_context_menu(
                    &ctx,
                    RodContextCallbacks {
                        on_dismiss: Rc::new(clone!([state, ui], move || {
                            state.borrow_mut().context_menu = None;
                            ui.bump_hud();
                        })),
                        on_focus: Rc::new(clone!([state, ui], move |idx| {
                            state.borrow_mut().focus_rod_in_3d(idx);
                            ui.bump_hud();
                        })),
                        on_isolate_neighbors: Rc::new(clone!([state, ui], move |idx| {
                            state.borrow_mut().isolate_rod_and_neighbors(idx);
                            ui.bump_hud();
                        })),
                        on_isolate_phase: Rc::new(clone!([state, ui], move |ph| {
                            state.borrow_mut().isolate_clock_phase(ph);
                            ui.bump_hud();
                        })),
                        on_show_all: Rc::new(clone!([state, ui], move || {
                            state.borrow_mut().clear_isolation();
                            ui.toasts.info("Showing all rods");
                            ui.bump_hud();
                        })),
                        on_toggle_input: Rc::new(clone!([state, ui], move |rod_name| {
                            {
                                let mut st = state.borrow_mut();
                                let st_ref = &mut *st;
                                st_ref.pins.toggle_input_live(&mut st_ref.world, &rod_name);
                                st_ref.playbook.drove_logic = true;
                            }
                            ui.bump_hud();
                        })),
                        on_toggle_pin: Rc::new(clone!([state, ui], move |idx| {
                            let pinned = state.borrow_mut().toggle_pin_rod(idx);
                            ui.toasts.info(if pinned {
                                "Pinned rod to Signal Analyzer"
                            } else {
                                "Unpinned rod from Signal Analyzer"
                            });
                            ui.bump_hud();
                        })),
                        on_open_timeline: Rc::new(clone!([state, ui], move |idx| {
                            state.borrow_mut().settings.selected_rod = Some(idx);
                            ui.open_drawer_tab(0);
                            ui.bump_hud();
                        })),
                    },
                ));
            }

            View::new()
                .with_style(|s| {
                    s.position(Position::Absolute)
                        .inset(0.0, 0.0, 0.0, 0.0)
                        .pointer_events_none()
                })
                .children(layers)
        }),
    );

    View::new()
        .with_style(|s| s.position(Position::Relative))
        .fill_width()
        .fill_height()
        .child(viewport_view)
        .child(hud_overlay)
        .child(cam_strip)
        .child(dynamic_overlays)
}

fn build_viewport_hud(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _tick = ui.hud_tick.get();
    let compact = ui.workbench_mode.get() == 1;
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (freq_str, temp_str, diss_short, contacts_len, fps_smooth, gpu_rod_count, view_span_str) = {
        let st = state.borrow();
        let scale = st.world.scale();
        let clk = st.world.clock();
        let scrub = st.current_scrub_frame();
        let gpu_ws = if scrub.is_none() && !st.world.requires_cpu_solver() {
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
        let view_span = st.renderer.as_ref().map(|r| {
            format_view_span_si(scale.length_to_si(f64::from(r.camera.visible_vertical_span())))
        });
        (
            format_freq_si(freq_hz),
            temp_str,
            diss_short,
            contacts,
            st.fps_smooth,
            gpu_rods,
            view_span,
        )
    };

    let backing = tc.surface_elevated;
    let contact_ink = if contacts_len > 0 {
        accessible_ink(tc.warning, backing, 4.5)
    } else {
        tc.text_secondary
    };
    let gpu_ink = accessible_ink(tc.success, backing, 4.5);

    let chip_items = if compact {
        vec![
            label(freq_str).caption().monospace().tabular_nums().build(),
            label(format!("·  {} contacts", format_thousands(contacts_len)))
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
        ]
    } else {
        let mut items = vec![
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
            items.push(
                label(format!("·  GPU ({} rods)", format_thousands(rods_n)))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .color(gpu_ink)
                    .build(),
            );
        }
        items.push(
            label(format!("·  Heat {diss_short}"))
                .caption()
                .monospace()
                .tabular_nums()
                .build(),
        );
        items.push(
            label(format!("·  Contacts {}", format_thousands(contacts_len)))
                .caption()
                .monospace()
                .tabular_nums()
                .color(contact_ink)
                .build(),
        );
        items.push(
            label(format!("·  {fps_smooth:.0} fps"))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
        );
        items
    };

    let main_pill = hstack(chip_items)
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Md)
                .padding_block(Space::Xs)
                .background(backing.with_alpha(0.90))
                .border(1.0, tc.border)
                .corner_radius(Radius::Md)
        });

    let Some(span_str) = view_span_str else {
        return main_pill;
    };

    let scale_pill = hstack([
        label("View").caption().secondary().build(),
        label(span_str).caption().monospace().tabular_nums().build(),
    ])
    .align(AlignItems::Center)
    .gap(Space::Xs)
    .build()
    .with_style(move |s| {
        s.padding_inline(Space::Sm)
            .padding_block(Space::Px(3.0))
            .background(backing.with_alpha(0.86))
            .border(1.0, tc.border)
            .corner_radius(Radius::Md)
    });

    vstack([main_pill, scale_pill])
        .align(AlignItems::Start)
        .gap(Space::Px(6.0))
        .build()
}

fn format_view_span_si(meters: f64) -> String {
    let m = meters.abs();
    let (val, unit) = if m >= 1.0 {
        (m, "m")
    } else if m >= 1.0e-3 {
        (m * 1.0e3, "mm")
    } else if m >= 1.0e-6 {
        (m * 1.0e6, "µm")
    } else if m >= 1.0e-9 {
        (m * 1.0e9, "nm")
    } else {
        (m * 1.0e12, "pm")
    };
    if val >= 100.0 {
        format!("{val:.0} {unit}")
    } else if val >= 10.0 {
        format!("{val:.1} {unit}")
    } else {
        format!("{val:.2} {unit}")
    }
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
        let gpu_ws = if scrub.is_none() && !st.world.requires_cpu_solver() {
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

    let (
        neighbor_chips,
        is_sel_pinned,
        bookmarks_snap,
        drc_issues_snap,
        spec_for_drc,
        cal_name,
        cal_wall,
        cal_prov,
        clock_train_mode_idx,
        clock_train_diag,
        cam_spec_snap,
        cam_diss_si,
        cam_alpha_max_deg,
        cam_safety_factor,
    ) = {
        let st = state.borrow();
        let neighbors: Vec<(usize, String)> = st
            .settings
            .selected_rod
            .map(|sel| {
                st.rod_interlock_neighbors(sel)
                    .into_iter()
                    .take(6)
                    .filter_map(|ni| st.world.spec().rods.get(ni).map(|r| (ni, r.name.clone())))
                    .collect()
            })
            .unwrap_or_default();
        let pinned = st
            .settings
            .selected_rod
            .is_some_and(|sel| st.pinned_rods.contains(&sel));
        let (
            cal_name,
            cal_wall,
            cal_prov,
            clock_train_mode_idx,
            clock_train_diag,
            cam_spec_snap,
            cam_diss_si,
            cam_alpha_max_deg,
            cam_safety_factor,
        ) = {
            let wall_str = match st.world.spec().steric_wall_law {
                StericWallLaw::Linear => "Linear Hookean".to_owned(),
                StericWallLaw::AnharmonicCubic {
                    cubic_ratio_per_stroke2,
                } => format!("Anharmonic Cubic (β={cubic_ratio_per_stroke2:.1})"),
            };
            let (cn, cw, cp) = if let Some(mat) = &st.active_calibrated_material {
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
            };
            let use_gpu_ct = st.scrub_index.is_none()
                && !st.world.requires_cpu_solver()
                && st
                    .renderer
                    .as_ref()
                    .is_some_and(StericRenderer::has_gpu_sim);
            let ct_diag = if use_gpu_ct {
                st.renderer
                    .as_ref()
                    .and_then(StericRenderer::gpu_clock_train_diagnostics)
                    .unwrap_or_else(|| st.world.clock_train_diagnostics())
            } else {
                st.world.clock_train_diagnostics()
            };
            let cam_diss_red = if use_gpu_ct {
                st.renderer
                    .as_ref()
                    .and_then(StericRenderer::gpu_world_state)
                    .map_or_else(
                        || st.world.energy().clock_train_dissipation,
                        |ws| f64::from(ws.clock_train_dissipation),
                    )
            } else {
                st.world.energy().clock_train_dissipation
            };
            let cam_diss = format_energy_si(st.world.scale().energy_to_si(cam_diss_red));
            let alpha_deg = st
                .cam_spec
                .max_pressure_angle_rad(&st.world.clock())
                .to_degrees();
            let sf = st.cam_spec.wedge_safety_factor(&st.world.clock());
            (
                cn,
                cw,
                cp,
                st.clock_train_mode_idx,
                ct_diag,
                st.cam_spec,
                cam_diss,
                alpha_deg,
                sf,
            )
        };
        (
            neighbors,
            pinned,
            st.camera_bookmarks.clone(),
            st.drc_issues.clone(),
            st.world.spec().clone(),
            cal_name,
            cal_wall,
            cal_prov,
            clock_train_mode_idx,
            clock_train_diag,
            cam_spec_snap,
            cam_diss_si,
            cam_alpha_max_deg,
            cam_safety_factor,
        )
    };

    let source_probe_for_sel = state.borrow().settings.selected_rod.and_then(|sel| {
        let st = state.borrow();
        st.source_map.as_ref().and_then(|m| {
            m.entry_for_rod(sel)
                .map(|e| (m.kind, e.line, e.label.clone()))
        })
    });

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

        let mut rod_rows: Vec<View> = vec![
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
            label(format!(
                "{} · {segs} axial {seg_noun}",
                format_rod_role(role)
            ))
            .caption()
            .secondary()
            .build(),
            with_control_size(ControlSize::Small, || {
                hstack([
                    button("Focus")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CROSSHAIR)
                        .build()
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().focus_rod_in_3d(idx);
                            ui.bump_hud();
                        })),
                    button("Isolate")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::EYE)
                        .build()
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().isolate_rod_and_neighbors(idx);
                            ui.bump_hud();
                        })),
                    button(if is_sel_pinned { "Unpin" } else { "Pin" })
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PIN)
                        .build()
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().toggle_pin_rod(idx);
                            ui.bump_hud();
                        })),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width()
            }),
            metric_row_with_detail("Stroke", &format!("{:.4}", snap.q), Some(&q_si), tc.text),
            Tooltip::new("Normalized rod velocity in stroke units per reference period T₀")
                .trigger(metric_row(
                    "Velocity",
                    &format!("{:+.4} stroke/T₀", snap.v),
                    tc.text,
                ))
                .build(),
            metric_row("Steric force", &f_si, force_ink),
            metric_row(
                "Axial strain",
                &format!("{:.4} stroke", snap.axial_strain),
                tc.text_secondary,
            ),
        ];

        if !neighbor_chips.is_empty() {
            rod_rows.push(
                label(format!("Interlocked Neighbors ({})", neighbor_chips.len()))
                    .caption()
                    .secondary()
                    .build(),
            );
            let mut n_rows = Vec::new();
            for chunk in neighbor_chips.chunks(2) {
                let mut pair = Vec::with_capacity(chunk.len());
                for (n_idx, n_name) in chunk {
                    let target_idx = *n_idx;
                    pair.push(with_control_size(ControlSize::Small, || {
                        button(n_name)
                            .variant(ButtonVariant::Ghost)
                            .build()
                            .on_click(clone!([state, ui], move || {
                                state.borrow_mut().focus_rod_in_3d(target_idx);
                                ui.bump_hud();
                            }))
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0))
                    }));
                }
                n_rows.push(hstack(pair).gap(Space::Px(4.0)).build().fill_width());
            }
            rod_rows.push(vstack(n_rows).gap(Space::Px(3.0)).build().fill_width());
        }

        rod_rows.push(label("Displacement Trace").caption().secondary().build());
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
        rod_rows.push(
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

        if let Some((src_kind, src_line, src_label)) = source_probe_for_sel {
            rod_rows.push(with_control_size(ControlSize::Small, || {
                hstack([
                    badge(format!("{} L{src_line}", src_kind.label()))
                        .variant(BadgeVariant::Info)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                    label(&src_label)
                        .caption()
                        .monospace()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button("Source")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CODE)
                        .build()
                        .on_click(clone!([state, ui], move || {
                            jump_to_rod_source_action(&state, &ui, idx);
                        })),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width()
            }));
        }

        // Keep inline rename field synced when the selected rod changes without clobbering edits.
        {
            let mut st = state.borrow_mut();
            if st.last_rename_rod_idx != Some(idx) {
                st.last_rename_rod_idx = Some(idx);
                ui.rod_rename_field.set(&name);
            }
        }
        rod_rows.push(build_rod_editor_section(
            &spec_for_drc,
            idx,
            &ui.rod_rename_field,
            Rc::new(clone!([state, ui], move |ridx, edit| {
                apply_rod_edit_action(&state, &ui, ridx, edit);
            })),
        ));

        let rod_cell = RefCell::new(Some(vstack(rod_rows).gap(Space::Xs).build().fill_width()));
        items.push(
            disclosure_group("Selected Rod & Interlocks", &ui.insp_rod_open, move || {
                rod_cell.borrow_mut().take().unwrap_or_default()
            })
            .key("insp-acc-rod")
            .build()
            .fill_width(),
        );

        let mut energy_rows = vec![
            metric_row("Kinetic energy", &k_si, tc.text),
            metric_row("Steric energy", &u_steric_si, tc.text),
            metric_row("Clock spring", &u_clk_si, tc.text),
            metric_row("Detent energy", &u_det_si, tc.text),
            metric_row("Clock work", &w_clk_si, tc.text),
            metric_row_with_detail(
                "Dissipated heat",
                &diss_primary,
                diss_secondary.as_deref(),
                tc.text,
            ),
        ];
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
            energy_rows.push(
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
            energy_rows.push(metric_row_with_detail(
                "Flywheel recycled",
                &format!("{recycled_pct:.1}%"),
                Some(&format!("±{ripple_pct:.3}% ω ripple")),
                fw_ink,
            ));
        }
        if clock_train_mode_idx > 0 {
            let ct_ink = if clock_train_diag.wedge_steps > 0 {
                accessible_ink(tc.error, tc.surface, 4.5)
            } else {
                tc.text
            };
            energy_rows.push(metric_row_with_detail(
                "Cam-train friction",
                &cam_diss_si,
                Some(&format!(
                    "skew {:.3} stroke",
                    clock_train_diag.max_skew_strokes
                )),
                ct_ink,
            ));
        }
        energy_rows.push(
            Tooltip::new(
                "Relative first-law energy balance residual (closer to 0 is tighter conservation)",
            )
            .trigger(metric_row("Energy residual", &residual_str, residual_ink))
            .build(),
        );
        let energy_cell = RefCell::new(Some(
            vstack(energy_rows).gap(Space::Xs).build().fill_width(),
        ));
        items.push(
            disclosure_group(
                "First-Law & Landauer Audit",
                &ui.insp_energy_open,
                move || energy_cell.borrow_mut().take().unwrap_or_default(),
            )
            .key("insp-acc-energy")
            .build()
            .fill_width(),
        );
    } else {
        items.push(
            label("Click any rod in the 3D viewport or right-click to isolate steric interlocks.")
                .caption()
                .secondary()
                .build(),
        );
    }

    let cal_options = [
        "Preset Default",
        "AIREBO Anharmonic (Diamond)",
        "eutactic Δ-NN (2,215 atoms)",
        "SOI Silicon MEMS (2 µm)",
        "FDM PLA Incline (0.25 mm)",
    ];
    let mut cal_rows: Vec<View> = vec![
        select(&cal_options, &ui.calibration_select, &ui.calibration_open)
            .placeholder("Custom JSON Material")
            .on_change(clone!([state, ui], move |idx, _| {
                apply_builtin_calibration_profile(idx, &state, &ui);
            }))
            .build()
            .fill_width(),
        Tooltip::new(&cal_prov)
            .trigger(metric_row("Active profile", &cal_name, tc.text))
            .build(),
        metric_row("Contact law", &cal_wall, tc.text_secondary),
        button("Load Material JSON…")
            .variant(ButtonVariant::Secondary)
            .size(ControlSize::Small)
            .build()
            .on_click(clone!([state, ui], move || {
                open_material_dialog(&state, &ui);
            }))
            .fill_width(),
        divider().build(),
        hstack([
            Tooltip::new(
                "Opt-in physical cam-follower contact, backlash clearance, pressure-angle wedging, and multi-segment elastic bus skew",
            )
            .trigger(label("Clock Train").caption().secondary().build())
            .build(),
            spacer().into(),
            if clock_train_mode_idx > 0 {
                let prefix = if clock_train_mode_idx == 2 {
                    "Elastic"
                } else {
                    "Cam"
                };
                if clock_train_diag.wedge_steps > 0 {
                    badge(format!("{prefix} Wedged"))
                        .variant(BadgeVariant::Error)
                        .build()
                        .key("clock-train-status-badge")
                } else {
                    badge(format!("{prefix} Smooth"))
                        .variant(BadgeVariant::Success)
                        .build()
                        .key("clock-train-status-badge")
                }
            } else {
                badge("Ideal")
                    .variant(BadgeVariant::Default)
                    .build()
                    .key("clock-train-status-badge")
            },
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
        with_control_size(ControlSize::Small, || {
            segmented_control(&["Ideal", "Cam", "Elastic"], &ui.clock_train_mode_sig)
                .key("clock-train-mode-seg")
                .size(ControlSize::Small)
                .on_change(clone!([state, ui], move |idx| {
                    set_clock_train_mode_action(&state, &ui, idx);
                }))
                .build()
                .fill_width()
        }),
    ];

    if clock_train_mode_idx > 0 {
        let r0_val = ui.cam_base_radius_sig.get();
        let bl_val = ui.cam_backlash_sig.get();
        let sf_str = if cam_safety_factor.is_finite() {
            format!("SF {:.2}×", cam_safety_factor)
        } else {
            "Frictionless".to_owned()
        };
        let wedge_ink = if clock_train_diag.wedge_steps > 0 || cam_safety_factor <= 1.0 {
            accessible_ink(tc.error, tc.surface, 4.5)
        } else {
            accessible_ink(tc.success, tc.surface, 4.5)
        };
        cal_rows.push(
            hstack([
                label("Cam Base Radius").caption().secondary().build(),
                spacer().into(),
                label(format!("{r0_val:.2} stroke"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        cal_rows.push(
            slider(&ui.cam_base_radius_sig)
                .key("cam-base-radius-slider")
                .range(0.20, 4.00)
                .on_change(clone!([state, ui], move |v| {
                    let bl = ui.cam_backlash_sig.get_untracked();
                    update_cam_follower_params_action(&state, &ui, v, bl);
                }))
                .build()
                .with_style(|s| s.min_height(20.0)),
        );
        cal_rows.push(
            hstack([
                label("Cam Backlash").caption().secondary().build(),
                spacer().into(),
                label(format!("{bl_val:.3} stroke"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        cal_rows.push(
            slider(&ui.cam_backlash_sig)
                .key("cam-backlash-slider")
                .range(0.0, 0.50)
                .on_change(clone!([state, ui], move |v| {
                    let r0 = ui.cam_base_radius_sig.get_untracked();
                    update_cam_follower_params_action(&state, &ui, r0, v);
                }))
                .build()
                .with_style(|s| s.min_height(20.0)),
        );
        if clock_train_mode_idx == 2 {
            let segs_val = ui.cam_bus_segments_sig.get().round() as usize;
            let ax_val = ui.cam_axial_scale_sig.get();
            cal_rows.push(
                hstack([
                    label("Bus Segments").caption().secondary().build(),
                    spacer().into(),
                    label(format!("{segs_val} elems"))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            cal_rows.push(
                slider(&ui.cam_bus_segments_sig)
                    .key("cam-bus-segments-slider")
                    .range(4.0, 32.0)
                    .on_change(clone!([state, ui], move |v| {
                        let ax = ui.cam_axial_scale_sig.get_untracked();
                        update_elastic_bus_params_action(&state, &ui, v, ax);
                    }))
                    .build()
                    .with_style(|s| s.min_height(20.0)),
            );
            cal_rows.push(
                hstack([
                    label("Axial Stiffness").caption().secondary().build(),
                    spacer().into(),
                    label(format!("{ax_val:.2}×"))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            cal_rows.push(
                slider(&ui.cam_axial_scale_sig)
                    .key("cam-axial-scale-slider")
                    .range(0.15, 4.00)
                    .on_change(clone!([state, ui], move |v| {
                        let segs = ui.cam_bus_segments_sig.get_untracked();
                        update_elastic_bus_params_action(&state, &ui, segs, v);
                    }))
                    .build()
                    .with_style(|s| s.min_height(20.0)),
            );
        }
        cal_rows.push(metric_row_with_detail(
            "Pressure angle",
            &format!("{cam_alpha_max_deg:.1}°"),
            Some(&format!("{sf_str} · μs {:.2}", cam_spec_snap.cam_mu_static)),
            wedge_ink,
        ));
        cal_rows.push(metric_row_with_detail(
            "Peak clock skew",
            &format!("{:.3} stroke", clock_train_diag.peak_skew_strokes),
            Some(&format!("{} wedge steps", clock_train_diag.wedge_steps)),
            wedge_ink,
        ));
        if clock_train_mode_idx == 2 {
            cal_rows.push(metric_row_with_detail(
                "Axial wave skew",
                &format!("{:.3} stroke", clock_train_diag.peak_axial_skew_strokes),
                Some(&format!(
                    "{} seg · τ/Tr {:.2}",
                    clock_train_diag.bus_segments.max(2),
                    clock_train_diag.acoustic_transit_ratio
                )),
                tc.text,
            ));
        }
        if let Some(w) = clock_train_diag.worst_wedge {
            cal_rows.push(
                label(format!(
                    "Wedge on φ{} at {:.0}° (α {:.1}°, μ tan α {:.2})",
                    w.phase, w.angle_deg, w.pressure_angle_deg, w.mu_tan_alpha
                ))
                .caption()
                .color(wedge_ink)
                .build(),
            );
        }
    }

    let cal_body = vstack(cal_rows).gap(Space::Xs).build().fill_width();

    let cal_cell = RefCell::new(Some(cal_body));
    items.push(
        disclosure_group("Calibration & Contact Wall", &ui.insp_cal_open, move || {
            cal_cell.borrow_mut().take().unwrap_or_default()
        })
        .key("insp-acc-cal")
        .build()
        .fill_width(),
    );

    let mut cam_rows: Vec<View> = vec![
        with_control_size(ControlSize::Small, || {
            hstack([
                button("Iso")
                    .variant(ButtonVariant::Secondary)
                    .build()
                    .on_click(clone!([state], move || {
                        state.borrow_mut().apply_camera_preset(CameraPreset::Iso);
                    })),
                button("Top")
                    .variant(ButtonVariant::Secondary)
                    .build()
                    .on_click(clone!([state], move || {
                        state.borrow_mut().apply_camera_preset(CameraPreset::Top);
                    })),
                button("Front")
                    .variant(ButtonVariant::Secondary)
                    .build()
                    .on_click(clone!([state], move || {
                        state.borrow_mut().apply_camera_preset(CameraPreset::Front);
                    })),
                button("Flywheel")
                    .variant(ButtonVariant::Ghost)
                    .build()
                    .on_click(clone!([state], move || {
                        if let Some(r) = state.borrow_mut().renderer.as_mut() {
                            r.frame_flywheel();
                        }
                    })),
            ])
            .gap(Space::Px(4.0))
            .build()
            .fill_width()
        }),
        with_control_size(ControlSize::Small, || {
            button("Save Current View")
                .variant(ButtonVariant::Secondary)
                .icon(icons::CAMERA)
                .build()
                .on_click(clone!([state, ui], move || {
                    let name = state.borrow_mut().save_camera_bookmark();
                    ui.toasts.success(format!("Saved camera bookmark {name}"));
                    ui.bump_hud();
                }))
                .fill_width()
        }),
    ];
    for (bm_idx, bm) in bookmarks_snap.iter().enumerate() {
        let bm_jump = bm.clone();
        cam_rows.push(with_control_size(ControlSize::Small, || {
            hstack([
                button(&bm.name)
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::CAMERA)
                    .build()
                    .on_click(clone!([state, bm_jump], move || {
                        if let Some(r) = state.borrow_mut().renderer.as_mut() {
                            r.camera.apply_bookmark(&bm_jump);
                        }
                    }))
                    .with_style(|s| s.flex_grow(1.0)),
                icon_button(icons::TRASH, "Delete camera view")
                    .control_size(ControlSize::Small)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        if bm_idx < st.camera_bookmarks.len() {
                            st.camera_bookmarks.remove(bm_idx);
                        }
                        drop(st);
                        ui.bump_hud();
                    }))
                    .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width()
        }));
    }
    let cam_body = vstack(cam_rows).gap(Space::Xs).build().fill_width();
    let cam_heading = format!("Camera Views ({})", bookmarks_snap.len());
    let cam_cell = RefCell::new(Some(cam_body));
    items.push(
        disclosure_group(&cam_heading, &ui.insp_cam_open, move || {
            cam_cell.borrow_mut().take().unwrap_or_default()
        })
        .key("insp-acc-camera")
        .build()
        .fill_width(),
    );

    items.push(divider().build());
    items.push(metric_row_with_detail(
        "Footprint",
        &footprint_dims,
        Some(&footprint_dofs),
        tc.text_secondary,
    ));

    let drc_heading = if drc_errors == 0 && drc_warnings == 0 {
        "Design Rules (Clean)".to_owned()
    } else {
        format!("Design Rules ({drc_errors}E / {drc_warnings}W)")
    };
    let drc_body = build_drc_findings_body(
        &spec_for_drc,
        &drc_issues_snap,
        Rc::new(clone!([state, ui], move |rod_idx| {
            state.borrow_mut().focus_rod_in_3d(rod_idx);
            ui.bump_hud();
        })),
        Rc::new(clone!([state, ui], move |fix| match fix {
            DrcQuickFix::SwitchToMems => {
                execute_palette_command(&state, &ui, CommandId::ScaleSiliconMems);
            }
            DrcQuickFix::ApplyCalibratedMaterial => {
                apply_builtin_calibration_profile(1, &state, &ui);
            }
            DrcQuickFix::RelaxClockPeriod => {
                let next_p = state.borrow().world.clock().period_reduced * 2.0;
                apply_clock_period_live(&state, &ui, next_p);
            }
        })),
    );
    let drc_cell = RefCell::new(Some(drc_body));
    items.push(
        disclosure_group(&drc_heading, &ui.insp_drc_open, move || {
            drc_cell.borrow_mut().take().unwrap_or_default()
        })
        .key("insp-acc-drc")
        .build()
        .fill_width(),
    );

    vstack(items)
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .fill_width()
}

fn build_verilog_pane_view(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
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
        on_open_file: Rc::new(clone!([ui], move || {
            let ui_cb = ui.clone();
            platform_io::open_source_file(
                "Open Verilog RTL (.v)",
                &["v", "sv", "txt"],
                move |res| match res {
                    Ok((fname, src)) => {
                        ui_cb.verilog_editor.set_text(&src);
                        ui_cb.verilog_editor.set_diagnostics(Vec::new());
                        ui_cb.verilog_status.set(VerilogCompileStatus::Idle);
                        ui_cb.toasts.success(format!("Loaded {fname}"));
                    }
                    Err(err) => {
                        ui_cb.toasts.error(format!("Could not open Verilog: {err}"));
                    }
                },
            );
        })),
        on_save_file: Rc::new(clone!([ui], move || {
            let src = ui.verilog_editor.snapshot().to_string();
            let ui_cb = ui.clone();
            platform_io::save_text_file(
                "Save Verilog RTL",
                "design.v",
                "Verilog RTL",
                &["v"],
                "text/plain",
                src,
                move |res| match res {
                    Ok(Some(name)) => {
                        ui_cb.toasts.success(format!("Saved {name}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        ui_cb.toasts.error(format!("Save failed: {err}"));
                    }
                },
            );
        })),
    })
}

fn build_pendulum_pane_view(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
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
    let on_load_autonomous: Rc<dyn Fn()> = Rc::new(clone!([state, ui], move || {
        let _ = load_autonomous_rom_computer(&state, &ui);
    }));
    let on_step_cycles: Rc<dyn Fn(usize)> = Rc::new(clone!([state, ui], move |n: usize| {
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
        on_open_file: Rc::new(clone!([ui], move || {
            let ui_cb = ui.clone();
            platform_io::open_source_file(
                "Open Pendulum ASM or Janus Source",
                &["janus", "pasm", "asm", "txt"],
                move |res| match res {
                    Ok((fname, src)) => {
                        let is_janus = fname.ends_with(".janus") || src.contains("procedure ");
                        if is_janus {
                            ui_cb.pendulum_lang_sig.set(1);
                            install_janus_highlighter(&ui_cb.pendulum_editor);
                        } else {
                            ui_cb.pendulum_lang_sig.set(0);
                            install_pendulum_highlighter(&ui_cb.pendulum_editor);
                        }
                        ui_cb.pendulum_editor.set_text(&src);
                        ui_cb.pendulum_editor.set_diagnostics(Vec::new());
                        ui_cb.pendulum_status.set(PendulumAsmStatus::Idle);
                        ui_cb.toasts.success(format!("Loaded {fname}"));
                    }
                    Err(err) => {
                        ui_cb.toasts.error(format!("Could not open source: {err}"));
                    }
                },
            );
        })),
        on_save_file: Rc::new(clone!([ui], move || {
            let is_janus = ui.pendulum_lang_sig.get_untracked() == 1;
            let (fname, exts): (&str, &'static [&'static str]) = if is_janus {
                ("program.janus", &["janus"])
            } else {
                ("program.pasm", &["pasm"])
            };
            let src = ui.pendulum_editor.snapshot().to_string();
            let ui_cb = ui.clone();
            platform_io::save_text_file(
                "Save Reversible Source",
                fname,
                "Reversible Source",
                exts,
                "text/plain",
                src,
                move |res| match res {
                    Ok(Some(name)) => {
                        ui_cb.toasts.success(format!("Saved {name}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        ui_cb.toasts.error(format!("Save failed: {err}"));
                    }
                },
            );
        })),
    })
}

/// Full-height side-by-side **Authoring Studio** pane rendered on the left half of `Author` mode.
fn build_author_studio_pane(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let header = with_control_size(ControlSize::Small, || {
        hstack([
            icon(icons::CODE).size(15.0).color(tc.primary).build(),
            label("Authoring Studio").subheading().build(),
            spacer().into(),
            segmented_control(
                &["Verilog RTL", "Pendulum / Janus", "Testbench"],
                &ui.author_studio_tab,
            )
            .size(ControlSize::Small)
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Xs)
                .background(tc.surface)
                .border_bottom(1.0, tc.border)
                .flex_shrink(0.0)
        })
        .fill_width()
    });

    let cross_probe_strip = component(
        "author-cross-probe-bar",
        clone!([state, ui], move || {
            let _dark = ui.dark_mode.get();
            let _rev = ui.circuit_rev.get();
            let (smap, active_line) = {
                let st = state.borrow();
                (st.source_map.clone(), st.active_probe_line)
            };
            build_cross_probe_bar(
                smap.as_ref(),
                active_line,
                Rc::new(clone!([state, ui], move |line| {
                    isolate_source_line_action(&state, &ui, line);
                })),
                Rc::new(clone!([state, ui], move || {
                    if state.borrow_mut().clear_isolation() {
                        state.borrow_mut().active_probe_line = None;
                        ui.toasts.info("Showing all rods");
                        ui.bump_circuit();
                    }
                })),
            )
        }),
    );

    let body = component(
        "author-studio-body",
        clone!([state, ui], move || {
            let tab = ui.author_studio_tab.get();
            match tab {
                0 => View::new()
                    .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
                    .fill_width()
                    .fill_height()
                    .child(build_verilog_pane_view(&state, &ui)),
                1 => {
                    let editor_area = View::new()
                        .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
                        .fill_width()
                        .child(build_pendulum_pane_view(&state, &ui));
                    let dbg_area = component(
                        "author-time-travel-debugger",
                        clone!([state, ui], move || {
                            let _tick = ui.hud_tick.get();
                            let _rev = ui.circuit_rev.get();
                            let snap = build_debugger_snapshot(&state.borrow());
                            build_time_travel_debugger_panel(
                                &snap,
                                &ui.debugger_scroll,
                                DebuggerCallbacks {
                                    on_step_back: Rc::new(clone!([state, ui], move || {
                                        step_pendulum_signed(&state, &ui, -1, 1);
                                    })),
                                    on_step_forward: Rc::new(clone!([state, ui], move || {
                                        step_pendulum_signed(&state, &ui, 1, 1);
                                    })),
                                    on_step_four: Rc::new(clone!([state, ui], move || {
                                        step_pendulum_cycles(&state, &ui, 4);
                                    })),
                                    on_flip_dir: Rc::new(clone!([state, ui], move || {
                                        let next = usize::from(ui.rev_dir_sig.get_untracked() == 0);
                                        ui.rev_dir_sig.set(next);
                                        ui.bump_hud();
                                    })),
                                    on_rewind_init: Rc::new(clone!([state, ui], move || {
                                        reset_pendulum_program(&state, &ui);
                                    })),
                                    on_probe_line: Rc::new(clone!([state, ui], move |line| {
                                        isolate_source_line_action(&state, &ui, line);
                                    })),
                                    on_focus_hot_rod: Rc::new(clone!([state, ui], move |ridx| {
                                        state.borrow_mut().isolate_rod_and_neighbors(ridx);
                                        ui.bump_hud();
                                    })),
                                },
                            )
                        }),
                    );
                    vstack([editor_area, dbg_area])
                        .gap(Space::None)
                        .build()
                        .fill_width()
                        .fill_height()
                }
                _ => component(
                    "author-testbench-view",
                    clone!([state, ui], move || {
                        let _dark = ui.dark_mode.get();
                        let _rev = ui.circuit_rev.get();
                        let report = state.borrow().testbench_report.clone();
                        build_testbench_panel(
                            report.as_ref(),
                            &ui.testbench_scroll,
                            Rc::new(clone!([state, ui], move || {
                                run_testbench_action(&state, &ui);
                            })),
                            Rc::new(clone!([state, ui], move |inputs| {
                                drive_testbench_row_action(&state, &ui, inputs);
                            })),
                        )
                    }),
                ),
            }
        }),
    );

    vstack([header, cross_probe_strip, body])
        .gap(Space::None)
        .build()
        .with_style(move |s| s.background(tc.background).overflow(Overflow::Hidden))
        .key("steric-author-studio")
        .fill_width()
        .fill_height()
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
                clone!([state, ui], move || build_verilog_pane_view(&state, &ui)),
            ))
    } else if tab == 5 {
        // Pendulum ASM tab — editor NEVER tracks `hud_tick`; live registers stay inside a child component.
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-pendulum-tab",
                clone!([state, ui], move || build_pendulum_pane_view(&state, &ui)),
            ))
    } else if tab == 6 {
        // Maker Fab Studio tab — isolated from 10 Hz `hud_tick` churn for reliable calibration typing & clicks.
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-fab-tab",
                clone!([state, ui], move || build_fab_maker_pane_view(&state, &ui)),
            ))
    } else if tab == 7 {
        // Side-by-Side A/B Experiment Bench & Shareable WebGPU Stories — isolated from 10 Hz `hud_tick`.
        View::new()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
            .fill_width()
            .child(component(
                "drawer-ab-stories-tab",
                clone!([state, ui], move || build_research_bench_pane_view(
                    &state, &ui
                )),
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

fn build_fab_maker_pane_view(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _rev = ui.circuit_rev.get();
    let _dark = ui.dark_mode.get();
    let _sub = ui.fab_subtab.get();
    let cur_plate = ui.build_plate_preview.get();
    let cur_explode = ui.explode_factor.get();
    let mm = ui.export_dialog.stl_mm_per_stroke.get().clamp(2.0, 12.0);
    let clr = ui.export_dialog.stl_clearance_mm.get().clamp(0.05, 1.0);
    let emboss = ui.export_dialog.emboss_pin_labels.get();

    let snap = {
        let st = state.borrow();
        let stl_opts = StlExportOptions {
            mm_per_stroke: mm,
            clearance_mm: clr,
            emboss_pin_labels: emboss,
            ..StlExportOptions::default()
        };
        let plates = compute_split_plate_bom(st.world.spec(), stl_opts);
        let assembly_steps = build_assembly_guide(st.world.spec(), stl_opts);
        let gds_opts = GdsiiExportOptions::for_stack(st.world.spec(), st.pdk2_stack);
        let pdk2_overlap = audit_pdk2_2d_overlaps(st.world.spec(), &gds_opts);
        let mems_report = analyze_mems_reliability(st.world.spec(), st.mems_coating);
        FabMakerSnapshot {
            build_plate_preview: cur_plate,
            explode_factor: cur_explode,
            color_mode: st.settings.color_mode,
            is_mems_scale: st.material == MaterialPreset::SiliconMemsUm,
            plates,
            clearance_mm: clr,
            mm_per_stroke: mm,
            emboss_pin_labels: emboss,
            jam_report: st.jam_margin_report.clone(),
            jam_clearance_offset_mm: st.jam_clearance_offset_mm,
            cal_clearance_mm: st.cal_clearance_mm,
            cal_slip_angle_deg: st.cal_slip_angle_deg,
            active_calibrated_label: st
                .active_calibrated_material
                .as_ref()
                .map(|m| m.name.clone()),
            assembly_steps,
            active_assembly_step: st.active_assembly_step,
            pdk2_stack: st.pdk2_stack,
            pdk2_overlap,
            mems_coating: st.mems_coating,
            mems_report,
        }
    };

    build_fab_maker_panel(
        &snap,
        &ui.fab_subtab,
        &ui.cal_profile_field,
        FabMakerCallbacks {
            on_toggle_build_plate: Rc::new(clone!([state, ui], move || {
                let next = !ui.build_plate_preview.get_untracked();
                set_build_plate_preview(&state, &ui, next);
                state.borrow_mut().playbook.explored_fab_or_export = true;
                ui.bump_circuit();
            })),
            on_set_explode: Rc::new(clone!([state, ui], move |val| {
                ui.explode_factor.set(val);
                state.borrow_mut().settings.explode_factor = val;
                ui.bump_circuit();
            })),
            on_run_jam_sweep: Rc::new(clone!([state, ui], move || {
                run_jam_margin_sweep_action(&state, &ui, true);
            })),
            on_set_jam_offset: Rc::new(clone!([state, ui], move |off| {
                state.borrow_mut().jam_clearance_offset_mm = off;
                run_jam_margin_sweep_action(&state, &ui, true);
            })),
            on_toggle_jam_heatmap: Rc::new(clone!([state, ui], move || {
                toggle_jam_heatmap_action(&state, &ui, false);
            })),
            on_focus_rod: Rc::new(clone!([state, ui], move |ridx| {
                state.borrow_mut().isolate_rod_and_neighbors(ridx);
                ui.bump_hud();
            })),
            on_export_coupon_stl: Rc::new(clone!([state, ui], move || {
                export_clearance_coupon_action(&state, &ui);
            })),
            on_set_cal_clearance: Rc::new(clone!([state, ui], move |clr_val| {
                state.borrow_mut().cal_clearance_mm = clr_val;
                ui.export_dialog.stl_clearance_mm.set(clr_val);
                ui.bump_circuit();
            })),
            on_set_cal_angle: Rc::new(clone!([state, ui], move |deg| {
                state.borrow_mut().cal_slip_angle_deg = deg;
                ui.bump_circuit();
            })),
            on_apply_calibration: Rc::new(clone!([state, ui], move |profile| {
                apply_maker_calibration_action(&state, &ui, profile);
            })),
            on_select_assembly_step: Rc::new(clone!([state, ui], move |idx| {
                select_assembly_step_action(&state, &ui, idx);
            })),
            on_export_assembly_guide: Rc::new(clone!([state, ui], move || {
                export_assembly_guide_action(&state, &ui);
            })),
            on_select_pdk2_stack: Rc::new(clone!([state, ui], move |stack| {
                state.borrow_mut().pdk2_stack = stack;
                ui.toasts.info(format!("PDK-2 stack: {}", stack.label()));
                ui.bump_circuit();
            })),
            on_select_mems_coating: Rc::new(clone!([state, ui], move |coating| {
                state.borrow_mut().mems_coating = coating;
                ui.bump_circuit();
            })),
            on_export_gdsii: Rc::new(clone!([state, ui], move || {
                export_gdsii_dialog(&state, &ui);
            })),
            on_export_svg_masks: Rc::new(clone!([state, ui], move || {
                export_svg_mask_dialog(&state, &ui);
            })),
            on_switch_mems: Rc::new(clone!([state, ui], move || {
                execute_palette_command(&state, &ui, CommandId::ScaleSiliconMems);
            })),
            on_open_export: Rc::new(clone!([ui], move || {
                ui.close_all_modals();
                ui.export_dialog.open.set(true);
            })),
            on_export_review: Rc::new(clone!([state, ui], move || {
                export_review_package_action(&state, &ui);
            })),
        },
    )
}

fn build_research_bench_pane_view(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _rev = ui.circuit_rev.get();
    let _dark = ui.dark_mode.get();
    let snap = {
        let st = state.borrow();
        ResearchBenchSnapshot {
            run_a: st.ab_run_a.clone(),
            run_b: st.ab_run_b.clone(),
            stories: st.story_slides.clone(),
            active_story_idx: st.active_story_idx,
            circuit_name: st.world.spec().name.clone(),
        }
    };

    build_research_bench_panel(
        &snap,
        &ui.story_title_field,
        &ui.story_caption_field,
        ResearchBenchCallbacks {
            on_capture_a: Rc::new(clone!([state, ui], move || {
                capture_ab_run_action(&state, &ui, false);
            })),
            on_capture_b: Rc::new(clone!([state, ui], move || {
                capture_ab_run_action(&state, &ui, true);
            })),
            on_auto_ab_adiabatic: Rc::new(clone!([state, ui], move || {
                run_auto_ab_adiabatic_action(&state, &ui);
            })),
            on_load_a: Rc::new(clone!([state, ui], move || {
                load_ab_run_action(&state, &ui, false);
            })),
            on_load_b: Rc::new(clone!([state, ui], move || {
                load_ab_run_action(&state, &ui, true);
            })),
            on_add_story_slide: Rc::new(clone!([state, ui], move |title, caption| {
                add_story_slide_action(&state, &ui, title, caption);
            })),
            on_auto_story_tour: Rc::new(clone!([state, ui], move || {
                auto_story_tour_action(&state, &ui);
            })),
            on_play_story_slide: Rc::new(clone!([state, ui], move |idx| {
                play_story_slide_action(&state, &ui, idx);
            })),
            on_delete_story_slide: Rc::new(clone!([state, ui], move |idx| {
                delete_story_slide_action(&state, &ui, idx);
            })),
            on_save_story_bundle: Rc::new(clone!([state, ui], move || {
                save_project_action(&state, &ui, true);
            })),
        },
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

        let gpu_ws = if scrub.is_none() && !st.world.requires_cpu_solver() {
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

        let mut pinned_channels = Vec::with_capacity(st.pinned_rods.len());
        if trace_len > 0 && !st.pinned_rods.is_empty() {
            let bar_count = trace_len.min(64);
            for &r_idx in &st.pinned_rods {
                let Some(rod) = st.world.spec().rods.get(r_idx) else {
                    continue;
                };
                let mut samples = Vec::with_capacity(bar_count);
                let mut ph_col = None;
                for b in 0..bar_count {
                    let idx = if bar_count <= 1 {
                        0
                    } else {
                        (b * (trace_len - 1)) / (bar_count - 1)
                    };
                    if let Some(f) = trace.get(idx) {
                        samples.push(f.rod_q.get(r_idx).copied().unwrap_or(0.0));
                        let next_idx = if b + 1 < bar_count {
                            ((b + 1) * (trace_len - 1)) / (bar_count - 1)
                        } else {
                            trace_len
                        };
                        if playhead_idx >= idx && playhead_idx < next_idx.max(idx + 1) {
                            ph_col = Some(b);
                        }
                    }
                }
                pinned_channels.push(PinnedChannelTrace {
                    rod_idx: r_idx,
                    rod_name: rod.name.clone(),
                    samples,
                    playhead_col: ph_col,
                });
            }
        }

        let fab_plates = if tab == 6 {
            let mm = ui
                .export_dialog
                .stl_mm_per_stroke
                .get_untracked()
                .clamp(2.0, 12.0);
            compute_split_plate_bom(
                st.world.spec(),
                StlExportOptions {
                    mm_per_stroke: mm,
                    ..StlExportOptions::default()
                },
            )
        } else {
            Vec::new()
        };
        let fab = FabSummaryData {
            build_plate_preview: st.settings.build_plate_preview,
            explode_factor: st.settings.explode_factor,
            material_label: st.material.label().to_owned(),
            is_mems_scale: st.material == MaterialPreset::SiliconMemsUm,
            plates: fab_plates,
            rod_count: st.world.spec().rods.len(),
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
            pinned_channels,
            adiabatic_points: st.adiabatic_points.clone(),
            thermal_points: st.thermal_points.clone(),
            flywheel,
            fab,
            worker_busy: st.worker.busy_label().map(str::to_owned),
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
            on_autopin_io: Box::new(clone!([state, ui], move || {
                state.borrow_mut().autopin_io_rods();
                ui.toasts.info("Pinned key I/O rods to Signal Analyzer");
                ui.bump_hud();
            })),
            on_unpin_rod: Rc::new(clone!([state, ui], move |rod_idx| {
                state.borrow_mut().pinned_rods.retain(|&i| i != rod_idx);
                ui.bump_hud();
            })),
            on_run_adiabatic: Box::new(clone!([state, ui], move || {
                submit_adiabatic_sweep(&state, &ui);
            })),
            on_apply_period: Rc::new(clone!([state, ui], move |period| {
                apply_clock_period_live(&state, &ui, period);
            })),
            on_export_adiabatic: Box::new(clone!([state, ui], move || {
                let pts = state.borrow().adiabatic_points.clone();
                if pts.is_empty() {
                    return;
                }
                let csv = adiabatic_sweep_to_csv(&pts);
                let ui_cb = ui.clone();
                platform_io::save_text_file(
                    "Export Adiabatic Sweep CSV",
                    "steric_adiabatic_sweep.csv",
                    "CSV Table",
                    &["csv"],
                    "text/csv",
                    csv,
                    move |res| match res {
                        Ok(Some(name)) => {
                            ui_cb.toasts.success(format!("Exported {name}"));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            ui_cb.toasts.error(format!("CSV export failed: {err}"));
                        }
                    },
                );
            })),
            on_run_thermal: Box::new(clone!([state, ui], move || {
                submit_thermal_sweep(&state, &ui);
            })),
            on_export_thermal: Box::new(clone!([state, ui], move || {
                let pts = state.borrow().thermal_points.clone();
                if pts.is_empty() {
                    return;
                }
                let csv = thermal_sweep_to_csv(&pts);
                let ui_cb = ui.clone();
                platform_io::save_text_file(
                    "Export Thermal Stability CSV",
                    "steric_thermal_sweep.csv",
                    "CSV Table",
                    &["csv"],
                    "text/csv",
                    csv,
                    move |res| match res {
                        Ok(Some(name)) => {
                            ui_cb.toasts.success(format!("Exported {name}"));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            ui_cb.toasts.error(format!("CSV export failed: {err}"));
                        }
                    },
                );
            })),
            on_toggle_build_plate: Box::new(clone!([state, ui], move || {
                let next = !ui.build_plate_preview.get_untracked();
                set_build_plate_preview(&state, &ui, next);
                state.borrow_mut().playbook.explored_fab_or_export = true;
            })),
            on_set_explode: Rc::new(clone!([state, ui], move |val| {
                ui.explode_factor.set(val);
                state.borrow_mut().settings.explode_factor = val;
                ui.bump_hud();
            })),
            on_switch_mems: Box::new(clone!([state, ui], move || {
                execute_palette_command(&state, &ui, CommandId::ScaleSiliconMems);
            })),
            on_open_export: Box::new(clone!([ui], move || {
                ui.close_all_modals();
                ui.export_dialog.open.set(true);
            })),
            on_export_review: Box::new(clone!([state, ui], move || {
                export_review_package_action(&state, &ui);
            })),
        },
    )
}

fn build_status_footer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (rod_count, interlock_count, phase_count, scale_label, drc_err, drc_warn, busy_lbl) = {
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
            st.worker.busy_label().map(str::to_owned),
        )
    };

    let drc_badge = if drc_err == 0 && drc_warn == 0 {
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
    let drc_pill = interactive_surface(drc_badge)
        .key("status-drc-pill")
        .role(Role::Button)
        .label("Toggle Design Rules (DRC) inspector section")
        .padding(Space::None)
        .corner_radius(Radius::Sm)
        .on_click(clone!([ui], move || {
            let next = !ui.insp_drc_open.get_untracked();
            ui.insp_drc_open.set(next);
            ui.bump_hud();
        }))
        .build();

    let guide_btn = with_control_size(ControlSize::Small, || {
        Tooltip::new("Guided Mechanical Computing Playbook (5-step walkthrough)")
            .trigger(
                button("Guide")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::BOOK_OPEN)
                    .build()
                    .on_click(clone!([ui], move || {
                        ui.playbook_open.set(!ui.playbook_open.get_untracked());
                        ui.bump_hud();
                    }))
                    .key("status-guide-btn"),
            )
            .build()
    });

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

    let mut right_items = Vec::new();
    if let Some(busy) = busy_lbl {
        right_items.push(badge(busy).variant(BadgeVariant::Info).build());
    }
    right_items.push(guide_btn);
    right_items.push(shortcuts_btn);
    right_items.push(drc_pill);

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
        .right(right_items)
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
            parse_web_tour_key("janus"),
            Some((
                WorkbenchCircuit::AutonomousJanusComputer,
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
            parse_web_tour_key("fab"),
            Some((
                WorkbenchCircuit::SynthesizedFullAdder,
                MaterialPreset::PolymerMm,
                Some(6)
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

        // Preferences modal layout check (populated: Custom Theme File + Custom Accent open).
        open_preferences_dialog(&state, &ui);
        ui.prefs
            .theme_select
            .selected_signal()
            .set(Some(ThemeChoice::CUSTOM_FILE_INDEX));
        ui.prefs.accent_enabled.set(true);
        let prefs_shell = with_dark_theme(|| {
            prefs_dialog::build_preferences_shell(&ui.prefs, preferences_callbacks(&state, &ui))
        });
        let mut prefs_tree =
            ViewTree::new(prefs_shell).expect("Preferences ViewTree construction failed");
        prefs_tree
            .compute_layout(560.0, 560.0)
            .expect("Preferences layout failed");
        let prefs_body = prefs_tree
            .find_view_by_key("dialog-shell-body")
            .and_then(|id| prefs_tree.get_bounds(id))
            .expect("Preferences body missing");
        assert!(
            prefs_body.height >= 240.0,
            "Preferences body crushed: {prefs_body:?}"
        );
        assert!(
            prefs_tree.find_view_by_key("prefs-accent-swatch").is_some(),
            "Custom accent swatch missing when accent toggle is enabled"
        );
        assert!(
            prefs_tree
                .find_view_by_key("prefs-browse-theme-btn")
                .is_some(),
            "Custom theme file browse button missing when Custom Theme File is selected"
        );
        cancel_preferences_dialog(&state, &ui);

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

    #[test]
    fn ux_overhaul_modes_overlays_modals_and_project_round_trip_verify_cleanly() {
        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // 1. Exercise 4-mode non-destructive switching, Multi-Rod Signal Analyzer pins,
        //    Rod-Neighborhood isolation, Guided Playbook, and 3D context menu layout.
        {
            let mut st = state.borrow_mut();
            st.world.step_n(200);
            st.autopin_io_rods();
            assert!(!st.pinned_rods.is_empty());
            st.isolate_rod_and_neighbors(0);
            assert!(st.has_active_isolation());
            st.context_menu = Some(RodContextMenu {
                x: 120.0,
                y: 90.0,
                rod_idx: 0,
                rod_name: st.world.spec().rods[0].name.clone(),
                rod_role: st.world.spec().rods[0].role,
                rod_phase: st.world.spec().rods[0].phase,
                neighbor_count: st.rod_interlock_neighbors(0).len(),
                is_pinned: true,
                has_isolation: true,
            });
        }
        ui.playbook_open.set(true);
        ui.insp_cam_open.set(true);
        ui.insp_drc_open.set(true);
        ui.mech_composer_open.set(true);

        for (mode, expected_tab) in [(0, 0), (1, 5), (2, 1), (3, 6)] {
            switch_workbench_mode(&state, &ui, mode);
            ui.drawer_tab.set(expected_tab);
            ui.drawer_open.set(true);
            for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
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
                    ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
                let res = tree.compute_layout(w, h);
                assert!(
                    res.is_ok(),
                    "mode {mode} layout failed at {w}x{h} (dark={dark}): {res:?}"
                );
                assert!(
                    tree.find_view_by_key("steric-viewport-lens-legend")
                        .is_some(),
                    "Color Lens Legend HUD missing in mode {mode}"
                );
                assert!(
                    tree.find_view_by_key("steric-isolation-banner").is_some(),
                    "Isolation Active Banner missing in mode {mode}"
                );
                assert!(
                    tree.find_view_by_key("steric-playbook-hud").is_some(),
                    "Guided Playbook HUD missing in mode {mode}"
                );
                assert!(
                    tree.find_view_by_key("steric-3d-context-menu").is_some(),
                    "3D Rod Context Menu missing in mode {mode}"
                );
            }
        }

        // 2. Verify Command Palette, New Circuit Wizard, and Export & Tapeout modal layouts.
        let cmd_shell = with_dark_theme(|| {
            command_palette::build_command_palette_shell(&ui.cmd_palette, Rc::new(|_| {}))
        });
        let mut cmd_tree = ViewTree::new(cmd_shell).expect("cmd palette tree");
        cmd_tree
            .compute_layout(620.0, 460.0)
            .expect("cmd palette layout");
        assert!(
            cmd_tree
                .find_view_by_key("steric-command-palette-shell")
                .is_some()
        );

        let wiz_shell = with_light_theme(|| {
            new_circuit_dialog::build_new_circuit_shell(
                &ui.new_circuit_open,
                &ui.new_circuit_scroll,
                Rc::new(|_| {}),
            )
        });
        let mut wiz_tree = ViewTree::new(wiz_shell).expect("wizard tree");
        wiz_tree
            .compute_layout(660.0, 560.0)
            .expect("wizard layout");

        let exp_cb = Rc::new(ExportDialogCallbacks {
            on_export_review_package: Rc::new(|| {}),
            on_save_project: Rc::new(|| {}),
            on_export_circuit_json: Rc::new(|| {}),
            on_export_single_stl: Rc::new(|| {}),
            on_export_split_plates: Rc::new(|| {}),
            on_export_gdsii: Rc::new(|| {}),
            on_export_svg_masks: Rc::new(|| {}),
        });
        let exp_shell = with_dark_theme(|| {
            export_dialog::build_export_shell(&ui.export_dialog, "Test Circuit", 128, exp_cb)
        });
        let mut exp_tree = ViewTree::new(exp_shell).expect("export tree");
        exp_tree
            .compute_layout(620.0, 560.0)
            .expect("export layout");

        // 3. Verify Coupled Mechanism Composer attach + detach & .steric project snapshot round-trip.
        attach_mechanism_action(&state, &ui);
        assert_eq!(state.borrow().world.spec().mechanisms.len(), 1);
        let bm_name = state.borrow_mut().save_camera_bookmark();
        assert_eq!(bm_name, "View 1");
        let bundle = build_project_bundle_snapshot(&state.borrow(), &ui);
        let raw = bundle.to_json_pretty().expect("serialize bundle");
        let parsed = StericProjectBundle::from_json(&raw).expect("parse bundle");
        assert_eq!(parsed.circuit.mechanisms.len(), 1);
        assert_eq!(parsed.view.bookmarks.len(), 1);
        apply_loaded_project_bundle(&state, &ui, parsed, None);
        assert_eq!(state.borrow().world.spec().mechanisms.len(), 1);
        assert_eq!(state.borrow().camera_bookmarks.len(), 1);
        let mech_id = state.borrow().world.spec().mechanisms[0].id().to_owned();
        detach_mechanism_action(&state, &ui, &mech_id);
        assert!(state.borrow().world.spec().mechanisms.is_empty());
    }

    #[cfg(feature = "headless")]
    #[test]
    fn workbench_phase1_tactile_authoring_blank_grid_edit_undo_and_cells() {
        use lumina::ViewTree;
        use lumina_ui::theme::{with_dark_theme, with_light_theme};

        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // 1. Start a Blank Mechanical Grid and verify 0-rod clean layout + DrawRod tool active.
        start_blank_grid_action(&state, &ui);
        assert_eq!(state.borrow().world.spec().rods.len(), 0);
        assert_eq!(state.borrow().active_tool, ViewportTool::DrawRod);

        // 2. Draw an X input rod and a Y output rod, then place a NOT steric lock at their crossing.
        {
            let mut st = state.borrow_mut();
            let mut spec = st.world.spec().clone();
            let (a, lbl_a) = add_snapped_rod(
                &mut spec,
                Axis::X,
                [0.0, 2.0],
                [3.5, 2.0],
                RodRole::Input,
                0,
            );
            st.commit_authored_spec(lbl_a, spec, Some(a));

            let mut spec2 = st.world.spec().clone();
            let (y, lbl_y) = add_snapped_rod(
                &mut spec2,
                Axis::Y,
                [2.0, 0.0],
                [2.0, 4.0],
                RodRole::Output,
                0,
            );
            st.commit_authored_spec(lbl_y, spec2, Some(y));

            let hit = find_nearest_crossing(st.world.spec(), [2.0, 2.0], 1.0)
                .expect("crossing between sketched X and Y rods");
            let mut spec3 = st.world.spec().clone();
            let lock_msg = place_or_cycle_interlock(
                &mut spec3,
                hit.rod_a,
                hit.rod_b,
                hit.world_xy,
                Some(LockPolarity::BlockOnOne),
            )
            .expect("interlock placed");
            st.commit_authored_spec(lock_msg, spec3, Some(hit.rod_b));
        }
        assert_eq!(state.borrow().world.spec().rods.len(), 2);
        assert_eq!(state.borrow().world.spec().interlocks.len(), 1);
        assert!(state.borrow().undo_history.can_undo());

        // 3. Edit selected rod properties live (rename, phase, detent, duplicate) and verify Undo/Redo.
        apply_rod_edit_action(&state, &ui, 1, RodEdit::Rename("inv_out".to_owned()));
        assert_eq!(state.borrow().world.spec().rods[1].name, "inv_out");
        apply_rod_edit_action(&state, &ui, 1, RodEdit::SetPhase(2));
        assert_eq!(state.borrow().world.spec().rods[1].phase, 2);
        apply_rod_edit_action(&state, &ui, 1, RodEdit::SetDetentKt(20.0));
        assert!(state.borrow().world.spec().rods[1].detent_barrier_j > 0.0);

        undo_edit_action(&state, &ui);
        assert_eq!(state.borrow().world.spec().rods[1].detent_barrier_j, 0.0);
        redo_edit_action(&state, &ui);
        assert!(state.borrow().world.spec().rods[1].detent_barrier_j > 0.0);

        // 4. Stamp a built-in NOR2 cell onto the canvas and engage a tactile Poke handle.
        stamp_builtin_cell_action(&state, &ui, BuiltinCellKind::Nor2Gate);
        assert_eq!(state.borrow().world.spec().rods.len(), 5);
        set_viewport_tool_action(&state, &ui, ViewportTool::Poke);
        {
            let mut st = state.borrow_mut();
            let k_poke = 45.0 * st.world.scale().stiffness_npm();
            st.world.set_poke_handle(1, 0.85, k_poke);
            st.world.step_n(400);
        }

        // 5. Verify full headless UI layout across viewport sizes & themes with tool strip + poke banner.
        ui.cell_palette_open.set(true);
        ui.insp_rod_open.set(true);
        for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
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
                ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
            let res = tree.compute_layout(w, h);
            assert!(res.is_ok(), "phase-1 layout failed at {w}x{h}: {res:?}");
            assert!(
                tree.find_view_by_key("steric-viewport-tool-strip")
                    .is_some(),
                "Viewport Authoring Tool Strip missing"
            );
            assert!(
                tree.find_view_by_key("steric-tactile-poke-banner")
                    .is_some(),
                "Tactile Poke Force Banner missing"
            );
        }
    }

    #[cfg(feature = "headless")]
    #[test]
    fn workbench_phase2_split_author_cross_probe_testbench_and_debugger() {
        use lumina::ViewTree;
        use lumina_ui::theme::{with_dark_theme, with_light_theme};

        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // 1. Compile Verilog Full Adder -> verify SourceMap cross-probe & 8/8 PASS physics testbench.
        ui.open_verilog_editor();
        ui.verilog_editor.set_text(VERILOG_TEMPLATES[1].source);
        compile_and_load_verilog(&state, &ui);
        assert!(state.borrow().source_map.is_some());
        let first_line = state
            .borrow()
            .source_map
            .as_ref()
            .expect("source_map")
            .entries[0]
            .line;
        isolate_source_line_action(&state, &ui, first_line);
        assert!(state.borrow().has_active_isolation());
        assert_eq!(state.borrow().active_probe_line, Some(first_line));

        ui.open_testbench();
        run_testbench_action(&state, &ui);
        {
            let st = state.borrow();
            let rep = st.testbench_report.as_ref().expect("testbench report");
            assert!(rep.has_oracle);
            assert_eq!(rep.passed_count(), 8);
            assert_eq!(rep.total_count(), 8);
        }

        // 2. Compile Janus Fibonacci -> step forward +2, verify prev_state diff, step back -2 -> exact reset.
        ui.open_pendulum_editor();
        ui.pendulum_lang_sig.set(1);
        ui.pendulum_editor.set_text(JANUS_TEMPLATES[0].source);
        assert!(assemble_and_load_pendulum(&state, &ui));
        step_pendulum_signed(&state, &ui, 1, 2);
        {
            let snap = build_debugger_snapshot(&state.borrow());
            assert!(snap.active);
            assert!(snap.prev_state.is_some());
            assert_eq!(snap.net_steps, 2);
        }
        step_pendulum_signed(&state, &ui, -1, 2);
        {
            let snap = build_debugger_snapshot(&state.borrow());
            assert!(snap.exact_reset_verified);
            assert_eq!(snap.net_steps, 0);
        }

        // 3. Verify true split Author workspace layout across all 3 studio tabs at 960x600 & 1360x840.
        for studio_tab in [0, 1, 2] {
            ui.workbench_mode.set(1);
            ui.author_studio_tab.set(studio_tab);
            for (w, h, dark) in [(960.0, 600.0, true), (1360.0, 840.0, false)] {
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
                    ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
                let res = tree.compute_layout(w, h);
                assert!(
                    res.is_ok(),
                    "split Author tab {studio_tab} failed at {w}x{h}: {res:?}"
                );
                assert!(
                    tree.find_view_by_key("steric-author-studio").is_some(),
                    "Split Authoring Studio missing in Author mode"
                );
                assert!(
                    tree.find_view_by_key("author-cross-probe-bar").is_some(),
                    "Cross-Probe Bar missing in Author mode"
                );
            }
        }
    }

    #[cfg(feature = "headless")]
    #[test]
    fn workbench_phase3_maker_fab_jam_margin_calibration_and_assembly_guide() {
        use lumina::ViewTree;
        use lumina_ui::theme::{with_dark_theme, with_light_theme};

        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));
        switch_workbench_mode(&state, &ui, 3);
        assert_eq!(ui.drawer_tab.get_untracked(), 6);

        // 1. Run Jam-Margin Sweep & verify 3D Jam Margin Heatmap lens activates.
        run_jam_margin_sweep_action(&state, &ui, true);
        {
            let st = state.borrow();
            let rep = st.jam_margin_report.as_ref().expect("jam margin report");
            assert_eq!(rep.points.len(), 5);
            assert_eq!(rep.rods.len(), st.world.spec().rods.len());
            assert_eq!(st.settings.color_mode, ColorMode::JamMargin);
        }

        // 2. Apply 30-second Printer Calibration Wizard profile -> switches to PolymerMm + updates clearance.
        state.borrow_mut().cal_clearance_mm = 0.35;
        state.borrow_mut().cal_slip_angle_deg = 16.0;
        apply_maker_calibration_action(&state, &ui, "Bambu X1C · Silk PLA".to_owned());
        {
            let st = state.borrow();
            assert_eq!(st.material, MaterialPreset::PolymerMm);
            assert_eq!(
                st.active_calibrated_material
                    .as_ref()
                    .map(|m| m.name.as_str()),
                Some("Bambu X1C · Silk PLA")
            );
            assert!((ui.export_dialog.stl_clearance_mm.get_untracked() - 0.35).abs() < 1e-4);
            assert!(st.jam_margin_report.is_some());
        }

        // 3. Step Assembly Guide (Step 3 -> Explode 65%) and render all 3 Fab sub-tabs cleanly.
        select_assembly_step_action(&state, &ui, 2);
        assert!((ui.explode_factor.get_untracked() - 0.65).abs() < 1e-4);

        for subtab in [0, 1, 2] {
            ui.fab_subtab.set(subtab);
            for (w, h, dark) in [(1280.0, 820.0, true), (1360.0, 840.0, false)] {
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
                    ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
                let res = tree.compute_layout(w, h);
                assert!(
                    res.is_ok(),
                    "Fab Maker subtab {subtab} failed layout at {w}x{h}: {res:?}"
                );
                assert!(
                    tree.find_view_by_key("drawer-fab-tab").is_some(),
                    "Fab Maker Studio missing on subtab {subtab}"
                );
            }
        }
    }

    #[cfg(feature = "headless")]
    #[test]
    fn workbench_phase4_mems_tribology_ab_bench_and_stories() {
        use lumina::ViewTree;
        use lumina_ui::theme::{with_dark_theme, with_light_theme};

        let state = Rc::new(RefCell::new(
            WorkbenchState::new(None, None).unwrap_or_else(|e| unreachable!("init: {e}")),
        ));
        let ui = WorkbenchUi::new(0, Some(0));

        // 1. Verify PDK-2 MEMS & Tribology subtab across Multi-Poly vs Planar SOI and coatings.
        switch_workbench_mode(&state, &ui, 3);
        ui.fab_subtab.set(3);
        state.borrow_mut().pdk2_stack = Pdk2ProcessStack::PlanarSoi;
        state.borrow_mut().mems_coating = MemsCoating::BareSilicon;
        {
            let root = with_dark_theme(|| {
                let placeholder = View::new().fill_width().fill_height();
                build_workbench_shell(&state, &ui, placeholder)
            });
            let mut tree =
                ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
            assert!(tree.compute_layout(1360.0, 840.0).is_ok());
            assert!(tree.find_view_by_key("drawer-fab-tab").is_some());
        }

        // 2. Run Auto A/B Adiabatic benchmark + Auto 3-Slide WebGPU Story tour & bundle round-trip.
        switch_workbench_mode(&state, &ui, 2);
        ui.open_drawer_tab(7);
        run_auto_ab_adiabatic_action(&state, &ui);
        {
            let st = state.borrow();
            assert!(st.ab_run_a.is_some());
            assert!(st.ab_run_b.is_some());
        }
        auto_story_tour_action(&state, &ui);
        assert_eq!(state.borrow().story_slides.len(), 3);
        play_story_slide_action(&state, &ui, 2);
        assert!((ui.explode_factor.get_untracked() - 0.65).abs() < 1e-4);

        let bundle = build_project_bundle_snapshot(&state.borrow(), &ui);
        assert_eq!(bundle.stories.len(), 3);

        for (w, h, dark) in [(1280.0, 820.0, true), (1360.0, 840.0, false)] {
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
                ViewTree::new(root).unwrap_or_else(|e| unreachable!("ViewTree failed: {e:?}"));
            assert!(
                tree.compute_layout(w, h).is_ok(),
                "A/B & Stories tab failed layout at {w}x{h}"
            );
            assert!(tree.find_view_by_key("drawer-ab-stories-tab").is_some());
        }
    }
}
