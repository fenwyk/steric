//! Universal `⌘K` Command Palette with plain-language intent search across circuits, physical
//! scales, 3D lenses, camera views, rod/phase isolation, HDL/Janus authoring, sweeps, and fab/export.

use std::rc::Rc;

use lumina::{
    AlignItems, EventResult, Key, KeyEvent, Overflow, Radius, Role, Signal, Space, View, clone,
};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ControlSize, ScrollController, TextFieldState, badge, icon, interactive_surface, scroll_view,
    text_input, with_control_size,
};

use crate::icons;

/// Identifier for every executable Command Palette action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    /// Open the categorized New Circuit / Program wizard (`⌘N`).
    NewCircuitWizard,
    /// Start a blank 2.5D mechanical authoring grid.
    NewBlankGrid,
    /// Switch viewport tool to Orbit (`1`).
    ToolOrbit,
    /// Switch viewport tool to Tactile Poke / Hand Crank (`2`).
    ToolPoke,
    /// Switch viewport tool to Draw Rod (`3`).
    ToolDrawRod,
    /// Switch viewport tool to Place Steric Lock (`4`).
    ToolPlaceLock,
    /// Undo last direct circuit edit (`⌘Z`).
    UndoEdit,
    /// Redo last undone circuit edit (`⇧⌘Z`).
    RedoEdit,
    /// Save current circuit as a reusable `.steric-cell` file.
    SaveCellFile,
    /// Load and stamp a `.steric-cell` file onto the current grid.
    LoadCellFile,
    /// Load Autonomous Stored-Program Janus CPU.
    LoadAutonomousJanus,
    /// Load Streaming Computer + Mechanical SRAM.
    LoadStreamingSram,
    /// Load Pendulum Reversible CPU.
    LoadPendulumCpu,
    /// Load 4-Bit Cuccaro Adder (Silicon MEMS).
    LoadMemsCuccaro,
    /// Load 100k-Rod GPU Reversible Fabric.
    LoadGpu100k,
    /// Switch physical scale to Diamondoid nanoscale (`nm`).
    ScaleDiamondNm,
    /// Switch physical scale to Silicon MEMS (`µm`, `PDK-2`).
    ScaleSiliconMems,
    /// Switch physical scale to 3D-printable Polymer (`mm`).
    ScalePolymerMm,
    /// Switch 3D color mode to Logic levels.
    LensLogic,
    /// Switch 3D color mode to Clock Phase domains.
    LensPhase,
    /// Switch 3D color mode to Steric Contact Stress heatmap.
    LensStress,
    /// Switch 3D color mode to Dissipation Heat heatmap.
    LensHeat,
    /// Switch 3D color mode to Desktop 3D-Print Jam Margin heatmap.
    LensJamMargin,
    /// Frame circuit at standard Isometric CAD angle.
    CameraIso,
    /// Frame circuit from Top-Down XY plan view.
    CameraTop,
    /// Frame circuit from Front XZ elevation view.
    CameraFront,
    /// Frame circuit from Side YZ elevation view.
    CameraSide,
    /// Frame camera on the selected rod.
    FocusSelectedRod,
    /// Frame camera on the resonant flywheel & camshaft.
    FocusFlywheel,
    /// Isolate selected rod and its direct steric interlock neighbors.
    IsolateRodNeighbors,
    /// Isolate only rods in the selected rod's clock phase.
    IsolateSelectedPhase,
    /// Clear active rod or phase isolation and show all rods.
    ClearIsolation,
    /// Play / Pause live physics simulation (`Space`).
    TogglePlayPause,
    /// Step clock forward `+5°` (`S`).
    StepClock5Deg,
    /// Flip reversible execution direction (`Forward (+1) ↔ Reverse (-1)`).
    FlipReversibleDir,
    /// Toggle coupled 6-DOF Stewart hexapod input actuator.
    ToggleHexapod,
    /// Toggle 3D flywheel & camshaft overlay (`G`).
    ToggleFlywheel,
    /// Toggle Exploded Assembly view (`0% ↔ 65%`).
    ToggleExplode,
    /// Toggle flat Z=0 Build-Plate Preview (`Fab` mode).
    ToggleBuildPlate,
    /// Switch to `Simulate` workflow mode.
    ModeSimulate,
    /// Switch to `Author` workflow mode (Verilog RTL / Pendulum ASM / Janus).
    ModeAuthor,
    /// Switch to `Analyze` workflow mode (Sweeps & Signal Analyzer).
    ModeAnalyze,
    /// Switch to `Fab` workflow mode (Build-Plate & PDK-2 MEMS Tapeout).
    ModeFab,
    /// Open the interactive Truth-Table & Vector Testbench in Author Mode.
    OpenTestbench,
    /// Run the real physics Truth-Table Testbench on the active circuit.
    RunTestbench,
    /// Step the Janus / Pendulum Time-Travel Debugger forward 1 instruction.
    DebugStepForward,
    /// Step the Janus / Pendulum Time-Travel Debugger backward 1 instruction.
    DebugStepBack,
    /// Run off-thread Adiabatic Dissipation Sweep.
    RunAdiabaticSweep,
    /// Run off-thread Langevin Thermal Stability Sweep.
    RunThermalSweep,
    /// Run desktop 3D-print Jam-Margin & Tolerance Envelope Sweep.
    RunJamMarginSweep,
    /// Open the 30-Second Printer Calibration Wizard inside Fab mode.
    OpenPrinterCalibration,
    /// Open the Step-by-Step Assembly Guide inside Fab mode.
    OpenAssemblyGuide,
    /// Export standalone `plate_clearance_coupon.stl` gauge block.
    ExportClearanceCoupon,
    /// Open PDK-2 MEMS Stack & Tribology Reliability Analyzer in Fab mode.
    OpenMemsReliability,
    /// Open Side-by-Side A/B Experiment Bench & WebGPU Stories.
    OpenAbBench,
    /// Run a synchronized 1× vs 4× Adiabatic A/B Experiment Benchmark.
    RunAutoAbBenchmark,
    /// Open unified Export & Tapeout modal (`⌘E`).
    OpenExportModal,
    /// Export full Engineering Review Package (`⇧⌘P`).
    ExportReviewPackage,
    /// Save unified `.steric` project bundle (`⌘S`).
    SaveProject,
    /// Open `.steric` project bundle (`⇧⌘O`).
    OpenProject,
    /// Toggle Guided Mechanical Computing Playbook HUD.
    TogglePlaybook,
    /// Open Keyboard Shortcuts directory (`?`).
    OpenShortcuts,
    /// Open Preferences dialog (`⌘,`).
    OpenPreferences,
}

/// Static descriptor for a searchable Command Palette entry.
#[derive(Debug, Clone, Copy)]
pub struct PaletteCommand {
    /// Action enum executed on click / Enter.
    pub id: CommandId,
    /// Plain-language command title.
    pub title: &'static str,
    /// Concise explanation of what the command does.
    pub subtitle: &'static str,
    /// Category tag shown on the right.
    pub category: &'static str,
    /// Optional shortcut badge.
    pub shortcut: &'static str,
    /// Plain-language intent & domain keywords matched during fuzzy search.
    pub keywords: &'static str,
}

/// Ordered catalog of all Command Palette actions.
pub const PALETTE_COMMANDS: &[PaletteCommand] = &[
    PaletteCommand {
        id: CommandId::NewCircuitWizard,
        title: "New Circuit / Program Wizard…",
        subtitle: "Browse categorized logic gates, reversible CPUs, SRAM, and HDL/Janus starters",
        category: "Create",
        shortcut: "⌘N",
        keywords: "new circuit wizard preset gallery starter template create",
    },
    PaletteCommand {
        id: CommandId::NewBlankGrid,
        title: "New Blank Mechanical Grid (Sandbox)",
        subtitle: "Open an empty 2.5D snapped grid for direct rod drawing, steric lock placement, and cell stamping",
        category: "Create",
        shortcut: "",
        keywords: "blank grid empty sandbox sketch draw rod canvas create",
    },
    PaletteCommand {
        id: CommandId::ToolOrbit,
        title: "Viewport Tool: Orbit & Inspect",
        subtitle: "Navigate the 3D CAD camera and click rods to inspect telemetry",
        category: "Tool",
        shortcut: "1",
        keywords: "tool orbit camera navigate inspect select",
    },
    PaletteCommand {
        id: CommandId::ToolPoke,
        title: "Viewport Tool: Poke Rod / Hand Crank",
        subtitle: "Grab and drag any rod through live physics or turn the camshaft hand-crank",
        category: "Tool",
        shortcut: "2",
        keywords: "tool poke drag grab pull push crank tactile physics test",
    },
    PaletteCommand {
        id: CommandId::ToolDrawRod,
        title: "Viewport Tool: Draw Rod on 2.5D Grid",
        subtitle: "Click-drag on the snapped X (z=0) or Y (z=0.52) plane to sketch new rods",
        category: "Tool",
        shortcut: "3",
        keywords: "tool draw sketch rod add create plane grid",
    },
    PaletteCommand {
        id: CommandId::ToolPlaceLock,
        title: "Viewport Tool: Place / Cycle Steric Lock",
        subtitle: "Click any X/Y rod crossing to place or cycle NOT / BUF / Symmetric interlocks",
        category: "Tool",
        shortcut: "4",
        keywords: "tool lock interlock knob crossing gate not buf symmetric",
    },
    PaletteCommand {
        id: CommandId::UndoEdit,
        title: "Undo Circuit Edit",
        subtitle: "Revert the most recent direct rod, interlock, or cell authoring edit",
        category: "Edit",
        shortcut: "⌘Z",
        keywords: "undo revert back edit history",
    },
    PaletteCommand {
        id: CommandId::RedoEdit,
        title: "Redo Circuit Edit",
        subtitle: "Reapply the last undone mechanical authoring edit",
        category: "Edit",
        shortcut: "⇧⌘Z",
        keywords: "redo forward edit history",
    },
    PaletteCommand {
        id: CommandId::SaveCellFile,
        title: "Save Reusable Cell (.steric-cell)…",
        subtitle: "Export the current circuit as a normalized reusable mechanical standard cell",
        category: "Create",
        shortcut: "",
        keywords: "save export cell template steric-cell library reusable",
    },
    PaletteCommand {
        id: CommandId::LoadCellFile,
        title: "Stamp Saved Cell (.steric-cell)…",
        subtitle: "Load a saved .steric-cell file and stamp it onto the next open grid slot",
        category: "Create",
        shortcut: "",
        keywords: "load import stamp cell template steric-cell library",
    },
    PaletteCommand {
        id: CommandId::ModeSimulate,
        title: "Switch to Simulate Mode",
        subtitle: "Live 3D mechanics, I/O controls, Signal Analyzer, and Flywheel Scope",
        category: "Mode",
        shortcut: "",
        keywords: "simulate live timeline oscilloscope signal analyzer flywheel",
    },
    PaletteCommand {
        id: CommandId::ModeAuthor,
        title: "Switch to Author Mode (Verilog / Pendulum / Janus)",
        subtitle: "Edit and compile Verilog RTL, Pendulum ASM, or reversible Janus programs",
        category: "Mode",
        shortcut: "V / P",
        keywords: "author code verilog rtl pendulum asm janus editor compile",
    },
    PaletteCommand {
        id: CommandId::ModeAnalyze,
        title: "Switch to Analyze Mode (Sweeps & Optimizer)",
        subtitle: "Run off-thread Adiabatic and Thermal Stability sweeps toward the Landauer floor",
        category: "Mode",
        shortcut: "",
        keywords: "analyze sweep adiabatic landauer thermal ber optimize chart",
    },
    PaletteCommand {
        id: CommandId::ModeFab,
        title: "Switch to Fab Mode (Build Plates & PDK-2 MEMS)",
        subtitle: "Preview 3D-printer build plates, exploded layers, and SOI Silicon MEMS masks",
        category: "Mode",
        shortcut: "",
        keywords: "fab tapeout print stl gdsii svg mems mask build plate exploded",
    },
    PaletteCommand {
        id: CommandId::OpenTestbench,
        title: "Open Truth-Table & Vector Testbench",
        subtitle: "Verify physical outputs against Boolean oracles and drive any test row into 3D",
        category: "Verify",
        shortcut: "",
        keywords: "testbench truth table verify test vectors oracle pass fail",
    },
    PaletteCommand {
        id: CommandId::RunTestbench,
        title: "Run Physics Truth-Table Testbench",
        subtitle: "Simulate exhaustive input combinations in SimWorld and audit physical outputs",
        category: "Verify",
        shortcut: "",
        keywords: "run testbench verify physics truth table simulation check",
    },
    PaletteCommand {
        id: CommandId::DebugStepForward,
        title: "Time-Travel Debugger: Step Forward (+1)",
        subtitle: "Execute 1 reversible instruction forward with live register diff and 3D update",
        category: "Debug",
        shortcut: "",
        keywords: "debug debugger step forward pendulum janus time travel",
    },
    PaletteCommand {
        id: CommandId::DebugStepBack,
        title: "Time-Travel Debugger: Step Back (−1)",
        subtitle: "Un-execute 1 reversible instruction backward toward exact initial state",
        category: "Debug",
        shortcut: "",
        keywords: "debug debugger step back reverse undo pendulum janus time travel",
    },
    PaletteCommand {
        id: CommandId::IsolateRodNeighbors,
        title: "Isolate Selected Rod + Steric Interlocks",
        subtitle: "Hide unrelated rods to inspect the exact contacting mechanism around the selection",
        category: "3D View",
        shortcut: "",
        keywords: "isolate solo rod neighbor interlock contact hide focus",
    },
    PaletteCommand {
        id: CommandId::IsolateSelectedPhase,
        title: "Isolate Selected Rod's Clock Phase",
        subtitle: "Show only rods driven by the same clock phase domain (zero-rebuild GPU filter)",
        category: "3D View",
        shortcut: "",
        keywords: "isolate phase clock domain filter solo phi",
    },
    PaletteCommand {
        id: CommandId::ClearIsolation,
        title: "Show All Rods (Clear Isolation)",
        subtitle: "Restore full visibility across all rods and clock phases",
        category: "3D View",
        shortcut: "Esc",
        keywords: "show all rods unhide clear isolation restore",
    },
    PaletteCommand {
        id: CommandId::FocusSelectedRod,
        title: "Focus Camera on Selected Rod",
        subtitle: "Frame the 3D viewport directly onto the currently inspected rod",
        category: "Camera",
        shortcut: "",
        keywords: "focus camera frame zoom selected rod",
    },
    PaletteCommand {
        id: CommandId::FocusFlywheel,
        title: "Focus Camera on Flywheel & Camshaft",
        subtitle: "Frame the resonant flywheel rotor and phase-offset eccentric camshaft",
        category: "Camera",
        shortcut: "",
        keywords: "focus flywheel camshaft rotor power clock",
    },
    PaletteCommand {
        id: CommandId::CameraIso,
        title: "Camera: Isometric 3/4 View",
        subtitle: "Reset to the default 3/4 engineering CAD angle",
        category: "Camera",
        shortcut: "R",
        keywords: "camera iso isometric reset fit view",
    },
    PaletteCommand {
        id: CommandId::CameraTop,
        title: "Camera: Top-Down Plan View (XY)",
        subtitle: "Overhead view for inspecting routing lanes and MEMS lithography masks",
        category: "Camera",
        shortcut: "",
        keywords: "camera top xy plan overhead mask",
    },
    PaletteCommand {
        id: CommandId::CameraFront,
        title: "Camera: Front Elevation View (XZ)",
        subtitle: "Side elevation highlighting 2-Tier 3D Mirror deck separation",
        category: "Camera",
        shortcut: "",
        keywords: "camera front xz elevation tier mirror",
    },
    PaletteCommand {
        id: CommandId::CameraSide,
        title: "Camera: Side Elevation View (YZ)",
        subtitle: "End-on view aligned with the camshaft drive axis",
        category: "Camera",
        shortcut: "",
        keywords: "camera side yz elevation camshaft",
    },
    PaletteCommand {
        id: CommandId::LensLogic,
        title: "Color Lens: Logic Levels (0 / 1)",
        subtitle: "Slate 0, emerald 1, amber transition, and brass interlocking knobs",
        category: "Lens",
        shortcut: "",
        keywords: "lens color mode logic bit state",
    },
    PaletteCommand {
        id: CommandId::LensPhase,
        title: "Color Lens: Clock Phase Domains",
        subtitle: "Color every rod and cam lobe by its active phase schedule",
        category: "Lens",
        shortcut: "",
        keywords: "lens color mode phase clock domain",
    },
    PaletteCommand {
        id: CommandId::LensStress,
        title: "Color Lens: Steric Contact Stress Heatmap",
        subtitle: "Cryo-to-Thermal ramp highlighting live mechanical contact forces",
        category: "Lens",
        shortcut: "",
        keywords: "lens color mode stress force contact heatmap",
    },
    PaletteCommand {
        id: CommandId::LensHeat,
        title: "Color Lens: Dissipation Heat Heatmap",
        subtitle: "Cryo-to-Thermal ramp showing instantaneous viscous/Landauer heat loss",
        category: "Lens",
        shortcut: "",
        keywords: "lens color mode heat dissipation landauer energy thermal",
    },
    PaletteCommand {
        id: CommandId::RunAdiabaticSweep,
        title: "Run Adiabatic Dissipation Sweep",
        subtitle: "Sweep 6 clock speeds off-thread to verify 1/T scaling below kT ln 2",
        category: "Analyze",
        shortcut: "",
        keywords: "run adiabatic sweep landauer dissipation kt energy optimize",
    },
    PaletteCommand {
        id: CommandId::RunThermalSweep,
        title: "Run Thermal Stability (BER) Sweep",
        subtitle: "Sweep 100 K–2400 K Langevin bath temperatures off-thread for bit-error margins",
        category: "Analyze",
        shortcut: "",
        keywords: "run thermal stability sweep temperature ber noise langevin",
    },
    PaletteCommand {
        id: CommandId::TogglePlayPause,
        title: "Play / Pause Physics Simulation",
        subtitle: "Toggle live BAOAB Langevin mechanical stepping",
        category: "Simulate",
        shortcut: "Space",
        keywords: "play pause simulation run stop",
    },
    PaletteCommand {
        id: CommandId::StepClock5Deg,
        title: "Step Clock Forward +5°",
        subtitle: "Advance the mechanical clock precisely 5 degrees for close inspection",
        category: "Simulate",
        shortcut: "S",
        keywords: "step clock single frame advance",
    },
    PaletteCommand {
        id: CommandId::FlipReversibleDir,
        title: "Reverse Time Direction (Flip DIR)",
        subtitle: "Toggle Forward (+1) / Reverse (-1) execution on reversible CPUs",
        category: "Simulate",
        shortcut: "",
        keywords: "reverse direction dir uncompute backward pendulum janus",
    },
    PaletteCommand {
        id: CommandId::ToggleHexapod,
        title: "Toggle 6-DOF Stewart Hexapod Input Arm",
        subtitle: "Actuate input latches physically with the coupled diamondoid hexapod stylus",
        category: "Simulate",
        shortcut: "",
        keywords: "hexapod stewart arm actuator physical input toggle",
    },
    PaletteCommand {
        id: CommandId::ToggleFlywheel,
        title: "Toggle 3D Flywheel & Camshaft Hardware",
        subtitle: "Show or hide the external resonant flywheel rotor and phase cams",
        category: "3D View",
        shortcut: "G",
        keywords: "flywheel camshaft toggle hide show overlay",
    },
    PaletteCommand {
        id: CommandId::ToggleExplode,
        title: "Toggle Exploded 3D Assembly View",
        subtitle: "Separate Forward/Mirror tiers, Z-couplers, guides, and camshaft vertically",
        category: "Fab",
        shortcut: "",
        keywords: "explode assembly layers cutaway tiers inspect",
    },
    PaletteCommand {
        id: CommandId::ToggleBuildPlate,
        title: "Toggle Flat Z=0 Build-Plate Preview",
        subtitle: "Lay out printable frame, rods, camshaft, and clearance coupon on a print bed",
        category: "Fab",
        shortcut: "",
        keywords: "build plate preview 3d print bed stl fdm",
    },
    PaletteCommand {
        id: CommandId::ScaleDiamondNm,
        title: "Scale: Diamondoid Nanoscale (nm)",
        subtitle: "Sub-nanometer Drexlerian diamondoid rods at 300 K (sub-Landauer regime)",
        category: "Scale",
        shortcut: "",
        keywords: "scale diamond nm nanoscale drexler pdk0 pdk1",
    },
    PaletteCommand {
        id: CommandId::ScaleSiliconMems,
        title: "Scale: Silicon MEMS (µm · PDK-2)",
        subtitle: "Monolithic SOI compliant flexures with MHz comb drives & GDSII mask tapeout",
        category: "Scale",
        shortcut: "",
        keywords: "scale silicon mems um pdk2 soi flexure foundry gds",
    },
    PaletteCommand {
        id: CommandId::ScalePolymerMm,
        title: "Scale: 3D-Printable Polymer (mm)",
        subtitle: "FDM PLA hand-crank macro scale calibrated from incline-plane trials",
        category: "Scale",
        shortcut: "",
        keywords: "scale polymer pla mm 3d print macro desktop fab",
    },
    PaletteCommand {
        id: CommandId::LoadAutonomousJanus,
        title: "Load Preset: Autonomous Janus CPU",
        subtitle: "Self-driving stored-program 8-phase computer with physical PC/BR/ROM & SRAM",
        category: "Preset",
        shortcut: "",
        keywords: "preset autonomous janus cpu stored program rom",
    },
    PaletteCommand {
        id: CommandId::LoadStreamingSram,
        title: "Load Preset: Streaming Computer + SRAM",
        subtitle: "2,707-rod unified 8-phase CPU coupled to mechanical rotary SRAM",
        category: "Preset",
        shortcut: "",
        keywords: "preset streaming computer sram flywheel",
    },
    PaletteCommand {
        id: CommandId::LoadPendulumCpu,
        title: "Load Preset: Pendulum Reversible CPU",
        subtitle: "2-Tier 3D Mirror bijective RISC CPU with resonant flywheel",
        category: "Preset",
        shortcut: "",
        keywords: "preset pendulum reversible risc cpu",
    },
    PaletteCommand {
        id: CommandId::LoadMemsCuccaro,
        title: "Load Preset: 4-Bit Cuccaro Adder (Silicon MEMS)",
        subtitle: "PDK-2 SOI silicon MEMS reversible adder ready for binary GDSII tapeout",
        category: "Preset",
        shortcut: "",
        keywords: "preset cuccaro adder mems silicon pdk2 gds",
    },
    PaletteCommand {
        id: CommandId::LoadGpu100k,
        title: "Load Preset: 100k-Rod GPU Reversible Fabric",
        subtitle: "102,400 rods simulated live on zero-copy WebGPU compute",
        category: "Preset",
        shortcut: "",
        keywords: "preset 100k gpu fabric wafer scale",
    },
    PaletteCommand {
        id: CommandId::SaveProject,
        title: "Save Project (.steric)…",
        subtitle: "Save circuit, HDL/Janus source, material, camera bookmarks, and sweeps",
        category: "File",
        shortcut: "⌘S",
        keywords: "save project steric bundle file",
    },
    PaletteCommand {
        id: CommandId::OpenProject,
        title: "Open Project (.steric)…",
        subtitle: "Restore a saved .steric project bundle with full viewport state",
        category: "File",
        shortcut: "⇧⌘O",
        keywords: "open load project steric bundle file",
    },
    PaletteCommand {
        id: CommandId::OpenExportModal,
        title: "Export & Tapeout Modal…",
        subtitle: "Export printable STLs, split build plates, PDK-2 GDSII/SVG masks, or JSON",
        category: "Export",
        shortcut: "⌘E",
        keywords: "export stl split plate gdsii gds svg json tapeout",
    },
    PaletteCommand {
        id: CommandId::LensJamMargin,
        title: "3D Lens: Jam Margin Heatmap",
        subtitle: "Color every rod by desktop 3D-print friction safety margin (Emerald safe → Coral jam risk)",
        category: "View",
        shortcut: "",
        keywords: "lens view jam margin heatmap friction print pla",
    },
    PaletteCommand {
        id: CommandId::RunJamMarginSweep,
        title: "Run Desktop-Print Jam-Margin Sweep",
        subtitle: "Sweep μs = 0.15..0.45 in Stribeck–Coulomb PLA physics and flag binding rods",
        category: "Fab",
        shortcut: "",
        keywords: "fab print jam margin sweep friction tolerance pla clearance",
    },
    PaletteCommand {
        id: CommandId::OpenPrinterCalibration,
        title: "30-Second Printer Calibration Wizard",
        subtitle: "Calibrate your FDM printer's slot clearance and tilt-slip friction angle in-app",
        category: "Fab",
        shortcut: "",
        keywords: "fab printer calibration wizard incline coupon clearance pla",
    },
    PaletteCommand {
        id: CommandId::OpenAssemblyGuide,
        title: "Step-by-Step Mechanical Assembly Guide",
        subtitle: "Interactive 5-step exploded assembly walkthrough for printed parts",
        category: "Fab",
        shortcut: "",
        keywords: "fab assembly guide steps explode instructions print build",
    },
    PaletteCommand {
        id: CommandId::ExportClearanceCoupon,
        title: "Export 0.15 / 0.25 / 0.35 mm Clearance Coupon STL…",
        subtitle: "Export the standalone 15-minute printer calibration gauge block & test slider",
        category: "Export",
        shortcut: "",
        keywords: "export clearance coupon stl calibration gauge printer",
    },
    PaletteCommand {
        id: CommandId::OpenMemsReliability,
        title: "PDK-2 MEMS Stack & Tribology Reliability Analyzer",
        subtitle: "Inspect Multi-Poly vs Planar SOI 2D overlaps, flexure strain, stiction margin, and Archard wear",
        category: "Fab",
        shortcut: "",
        keywords: "mems pdk2 multipoly soi tribology stiction wear archard uncd fdts coating",
    },
    PaletteCommand {
        id: CommandId::OpenAbBench,
        title: "Side-by-Side A/B Experiment Bench & WebGPU Stories",
        subtitle: "Compare two runs side-by-side and record shareable camera/lens Story slides",
        category: "Analyze",
        shortcut: "",
        keywords: "ab experiment bench compare delta stories webgpu tour slides",
    },
    PaletteCommand {
        id: CommandId::RunAutoAbBenchmark,
        title: "Run Auto A/B Benchmark (1× vs 4× Adiabatic)",
        subtitle: "Compare nominal clock vs 4× slower adiabatic clocking in synchronized 1-cycle physics",
        category: "Analyze",
        shortcut: "",
        keywords: "auto ab benchmark compare adiabatic heat landauer delta",
    },
    PaletteCommand {
        id: CommandId::ExportReviewPackage,
        title: "Export Engineering Review Package…",
        subtitle: "Bundle REPORT.md, report.json, GPU PNG renders, masks, and circuit artifacts",
        category: "Export",
        shortcut: "⇧⌘P",
        keywords: "export review package report markdown png renders share",
    },
    PaletteCommand {
        id: CommandId::TogglePlaybook,
        title: "Toggle Guided Mechanical Computing Playbook",
        subtitle: "Show or hide the 5-step interactive workflow checklist",
        category: "Help",
        shortcut: "",
        keywords: "guide playbook tutorial walkthrough checklist onboarding",
    },
    PaletteCommand {
        id: CommandId::OpenShortcuts,
        title: "Keyboard Shortcuts Directory…",
        subtitle: "View all viewport, simulation, editor, and file shortcuts",
        category: "Help",
        shortcut: "?",
        keywords: "keyboard shortcuts hotkeys help bindings",
    },
    PaletteCommand {
        id: CommandId::OpenPreferences,
        title: "Preferences…",
        subtitle: "Configure default appearance, physical scale, speed, and 3D overlays",
        category: "Help",
        shortcut: "⌘,",
        keywords: "preferences settings config theme appearance",
    },
];

/// Reactive UI state owned by the Command Palette modal.
#[derive(Clone)]
pub struct CommandPaletteState {
    /// Whether the palette modal is currently visible.
    pub open: Signal<bool>,
    /// Live search query text.
    pub query: TextFieldState,
    /// Highlighted row index within the filtered results.
    pub selected_idx: Signal<usize>,
    /// Scroll controller for the filtered command list.
    pub scroll: ScrollController,
}

impl CommandPaletteState {
    /// Creates a closed Command Palette state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            open: Signal::new(false),
            query: TextFieldState::new(""),
            selected_idx: Signal::new(0),
            scroll: ScrollController::new(0.0, 0.0),
        }
    }

    /// Opens the palette and resets the search filter and selection.
    pub fn open_fresh(&self) {
        self.query.set("");
        self.selected_idx.set(0);
        self.open.set(true);
    }
}

impl Default for CommandPaletteState {
    fn default() -> Self {
        Self::new()
    }
}

/// Filters and ranks [`PALETTE_COMMANDS`] for plain-language query `q`.
#[must_use]
pub fn filter_commands(q: &str) -> Vec<&'static PaletteCommand> {
    let trimmed = q.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return PALETTE_COMMANDS.iter().collect();
    }
    let terms: Vec<&str> = trimmed.split_whitespace().collect();
    let mut scored: Vec<(i32, &'static PaletteCommand)> = Vec::new();
    for cmd in PALETTE_COMMANDS {
        let title_l = cmd.title.to_ascii_lowercase();
        let sub_l = cmd.subtitle.to_ascii_lowercase();
        let cat_l = cmd.category.to_ascii_lowercase();
        let kw_l = cmd.keywords.to_ascii_lowercase();

        let mut score = 0i32;
        let mut all_match = true;
        for term in &terms {
            if title_l.contains(term) {
                score += if title_l.starts_with(term) { 40 } else { 25 };
            } else if kw_l.contains(term) {
                score += 18;
            } else if cat_l.contains(term) {
                score += 14;
            } else if sub_l.contains(term) {
                score += 10;
            } else {
                all_match = false;
                break;
            }
        }
        if all_match {
            scored.push((score, cmd));
        }
    }
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().map(|(_, c)| c).collect()
}

/// Builds the lazy `⌘K` Command Palette modal when `pal.open` is `true`.
pub fn build_command_palette_modal(
    pal: &CommandPaletteState,
    on_exec: Rc<dyn Fn(CommandId)>,
) -> Option<View> {
    if !pal.open.get() {
        return None;
    }
    let pal_content = pal.clone();
    let pal_cancel = pal.clone();
    let modal = Modal::new(&pal.open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(move || pal_cancel.open.set(false))
        .content(move || build_command_palette_shell(&pal_content, Rc::clone(&on_exec)))
        .build();
    Some(modal)
}

/// Builds the inner Command Palette dialog panel (exposed for headless layout tests).
pub fn build_command_palette_shell(
    pal: &CommandPaletteState,
    on_exec: Rc<dyn Fn(CommandId)>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let query_text = pal.query.get();
    let filtered = filter_commands(&query_text);
    let max_idx = filtered.len().saturating_sub(1);
    let sel_idx = pal.selected_idx.get().min(max_idx);

    let pal_change = pal.clone();
    let search_bar = with_control_size(ControlSize::Regular, || {
        hstack([
            icon(icons::SEARCH)
                .size(16.0)
                .color(tc.text_secondary)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            text_input(&pal.query)
                .key("steric-cmd-palette-input")
                .placeholder(
                    "Type a command, circuit, lens, or export (e.g. mems, gds, isolate, landauer)…",
                )
                .on_change(move |_| {
                    pal_change.selected_idx.set(0);
                })
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .padding(Space::Sm)
        .build()
        .fill_width()
    });

    let list_view = if filtered.is_empty() {
        vstack([label(
            "No matching commands. Try \"mems\", \"isolate\", \"janus\", or \"export\".",
        )
        .caption()
        .secondary()
        .build()])
        .align(AlignItems::Center)
        .padding(Space::Lg)
        .build()
        .fill_width()
    } else {
        let mut rows = Vec::with_capacity(filtered.len());
        for (i, cmd) in filtered.iter().enumerate() {
            let is_sel = i == sel_idx;
            let cmd_id = cmd.id;
            let exec_cb = Rc::clone(&on_exec);
            let open_sig = pal.open.clone();

            let mut right_items = vec![badge(cmd.category).build()];
            if !cmd.shortcut.is_empty() {
                right_items.push(
                    label(cmd.shortcut)
                        .caption()
                        .monospace()
                        .secondary()
                        .build(),
                );
            }

            let row_content = hstack([
                vstack([
                    label(cmd.title).body().truncate().build(),
                    label(cmd.subtitle).caption().secondary().truncate().build(),
                ])
                .gap(Space::Px(1.0))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                hstack(right_items)
                    .align(AlignItems::Center)
                    .gap(Space::Xs)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build()
            .fill_width();

            let row = interactive_surface(row_content)
                .key(format!("cmd-pal-row-{i}"))
                .role(Role::Button)
                .label(cmd.title)
                .selected(is_sel)
                .padding_vh(Space::Xs, Space::Sm)
                .corner_radius(Radius::Sm)
                .on_click(move || {
                    open_sig.set(false);
                    exec_cb(cmd_id);
                })
                .build()
                .fill_width();
            rows.push(row);
        }

        let inner = vstack(rows)
            .gap(Space::Px(3.0))
            .build()
            .with_style(|s| s.padding_right(Space::Md))
            .fill_width();
        scroll_view(inner)
            .controller(&pal.scroll)
            .key_prefix("steric-cmd-palette-scroll")
            .fill()
            .build()
    };

    let footer = hstack([
        label("↑ / ↓ Navigate · Enter Run · Esc Close")
            .caption()
            .secondary()
            .build(),
        label(format!("{} commands", filtered.len()))
            .caption()
            .monospace()
            .secondary()
            .build(),
    ])
    .align(AlignItems::Center)
    .justify(lumina::JustifyContent::SpaceBetween)
    .padding(Space::Sm)
    .build()
    .fill_width();

    let filtered_ids: Vec<CommandId> = filtered.iter().map(|c| c.id).collect();
    let pal_key = pal.clone();
    let exec_key = Rc::clone(&on_exec);

    vstack([
        search_bar,
        divider().build(),
        View::new()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_height(180.0)
                    .padding(Space::Sm)
                    .overflow(Overflow::Hidden)
            })
            .fill_width()
            .child(list_view),
        divider().build(),
        footer,
    ])
    .gap(Space::None)
    .build()
    .key("steric-command-palette-shell")
    .with_style(move |s| {
        s.width(620.0)
            .height(460.0)
            .background(tc.surface)
            .border(1.0, tc.border)
            .corner_radius(Radius::Lg)
            .overflow(Overflow::Hidden)
    })
    .on_key_down(clone!([pal_key], move |e: &KeyEvent| {
        let Some(key) = e.key() else {
            return EventResult::Propagate;
        };
        match key {
            Key::Down => {
                if !filtered_ids.is_empty() {
                    let cur = pal_key.selected_idx.get_untracked();
                    pal_key
                        .selected_idx
                        .set((cur + 1).min(filtered_ids.len() - 1));
                }
                EventResult::Consume
            }
            Key::Up => {
                let cur = pal_key.selected_idx.get_untracked();
                pal_key.selected_idx.set(cur.saturating_sub(1));
                EventResult::Consume
            }
            Key::Enter => {
                let idx = pal_key.selected_idx.get_untracked();
                if let Some(&cmd_id) = filtered_ids.get(idx) {
                    pal_key.open.set(false);
                    exec_key(cmd_id);
                }
                EventResult::Consume
            }
            Key::Escape => {
                pal_key.open.set(false);
                EventResult::Consume
            }
            _ => EventResult::Propagate,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intent_search_finds_mems_gds_and_isolate() {
        let mems = filter_commands("gds mems");
        assert!(
            mems.iter()
                .any(|c| c.id == CommandId::ScaleSiliconMems || c.id == CommandId::ModeFab),
            "expected MEMS/Fab match"
        );
        let iso = filter_commands("isolate interlock");
        assert_eq!(
            iso.first().map(|c| c.id),
            Some(CommandId::IsolateRodNeighbors)
        );
        let all = filter_commands("");
        assert_eq!(all.len(), PALETTE_COMMANDS.len());
    }
}
