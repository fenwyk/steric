//! Native platform menu bar for `steric-app` (`MenuBarStyle::Platform`).
//!
//! On macOS, `lumina-ui` mounts these menus directly into the screen-top system
//! menu bar (merging the standard App, Window, and Help roles automatically).
//! On Windows, Linux, and the web, `lumina-ui` renders a standard top menu bar.

use std::rc::Rc;

use lumina::{Key, Modifier, Shortcut};
use lumina_ui::widgets::{
    MenuBarItem, MenuEntry, edit_menu_entries, menu_bar_item, menu_item, menu_separator,
};

use crate::camera::CameraPreset;
use crate::renderer::ColorMode;

/// Snapshot of workbench state needed to render live checkmarks and enabled states.
pub struct MenuSnapshot {
    /// Active dark appearance flag.
    pub is_dark: bool,
    /// Active simulation playing state.
    pub is_playing: bool,
    /// Active bottom drawer open flag.
    pub drawer_open: bool,
    /// Active Guided Playbook HUD visibility.
    pub playbook_open: bool,
    /// Active 3D shading mode.
    pub color_mode: ColorMode,
    /// Active 3D tier cutaway (`0` = Both, `1` = Forward, `2` = Mirror).
    pub tier_cutaway: usize,
    /// Whether 3D flywheel & camshaft hardware is visible.
    pub show_flywheel: bool,
    /// Whether steric contact markers are visible.
    pub show_contacts: bool,
    /// Whether guide rails are visible (`guide_alpha > 0.01`).
    pub show_guides: bool,
    /// Whether the flat Z=0 3D-printer build-plate preview layout is active.
    pub build_plate_preview: bool,
    /// Whether rod-neighborhood or phase isolation is currently active.
    pub has_isolation: bool,
    /// Whether any rod selection, filter text, isolation, or timeline scrub is active.
    pub has_clearable_state: bool,
    /// Whether an undoable direct circuit edit exists.
    pub can_undo: bool,
    /// Whether a redoable direct circuit edit exists.
    pub can_redo: bool,
}

/// Callback table invoked by platform menu items.
pub struct MenuCallbacks {
    /// Open New Circuit / Program wizard (`⌘N`).
    pub new_circuit: Rc<dyn Fn()>,
    /// Open `.steric` project bundle (`⇧⌘O`).
    pub open_project: Rc<dyn Fn()>,
    /// Save `.steric` project bundle (`⌘S`, in-place if active).
    pub save_project: Rc<dyn Fn()>,
    /// Save `.steric` project bundle to a new path (`⇧⌘S`).
    pub save_project_as: Rc<dyn Fn()>,
    /// Open circuit JSON file picker (`⌘O`).
    pub open_circuit: Rc<dyn Fn()>,
    /// Open calibrated material JSON file picker (`⇧⌘M`).
    pub open_material: Rc<dyn Fn()>,
    /// Open unified Export & Tapeout modal (`⌘E`).
    pub open_export_modal: Rc<dyn Fn()>,
    /// Export Engineering Review Package (`⇧⌘P`).
    pub export_review_package: Rc<dyn Fn()>,
    /// Export flat-bed split-plate STL kit (`⇧⌘E`).
    pub export_split_stl: Rc<dyn Fn()>,
    /// Export `PDK-2` binary GDSII v6.0 lithographic mask stream (`.gds`).
    pub export_gdsii: Rc<dyn Fn()>,
    /// Export `PDK-2` multi-layer color-coded SVG lithographic mask plot (`.svg`).
    pub export_svg_masks: Rc<dyn Fn()>,
    /// Open Preferences modal (`⌘,`).
    pub open_preferences: Rc<dyn Fn()>,
    /// Open `⌘K` Command Palette.
    pub open_command_palette: Rc<dyn Fn()>,
    /// Undo last direct circuit edit (`⌘Z`).
    pub undo_edit: Rc<dyn Fn()>,
    /// Redo last undone direct circuit edit (`⇧⌘Z`).
    pub redo_edit: Rc<dyn Fn()>,
    /// Clear active selection, rod filter, isolation, or timeline scrub.
    pub clear_selection: Rc<dyn Fn()>,
    /// Toggle dark / light Lattice appearance.
    pub toggle_theme: Rc<dyn Fn()>,
    /// Switch 3D viewport color shading mode.
    pub set_color_mode: Rc<dyn Fn(usize)>,
    /// Switch 3D tier cutaway preset (`0` = Both, `1` = Forward, `2` = Mirror).
    pub set_tier_cutaway: Rc<dyn Fn(usize)>,
    /// Apply standard CAD camera viewpoint (`Iso`, `Top`, `Front`, `Side`).
    pub set_camera_preset: Rc<dyn Fn(CameraPreset)>,
    /// Clear active rod or phase isolation.
    pub clear_isolation: Rc<dyn Fn()>,
    /// Toggle 3D flywheel & camshaft visibility.
    pub toggle_flywheel: Rc<dyn Fn()>,
    /// Toggle steric contact marker visibility.
    pub toggle_contacts: Rc<dyn Fn()>,
    /// Toggle guide-rail X-ray visibility (`0.0` ↔ `0.22`).
    pub toggle_guides: Rc<dyn Fn()>,
    /// Toggle flat Z=0 3D-printer build-plate preview layout.
    pub toggle_build_plate_preview: Rc<dyn Fn()>,
    /// Fit / reset 3D camera bounds.
    pub reset_camera: Rc<dyn Fn()>,
    /// Toggle bottom analysis drawer.
    pub toggle_drawer: Rc<dyn Fn()>,
    /// Play / pause physics simulation.
    pub toggle_play_pause: Rc<dyn Fn()>,
    /// Step clock forward +5°.
    pub step_5deg: Rc<dyn Fn()>,
    /// Reset simulation state.
    pub reset_sim: Rc<dyn Fn()>,
    /// Run off-thread Adiabatic Dissipation Sweep.
    pub run_adiabatic: Rc<dyn Fn()>,
    /// Run off-thread Langevin Thermal Stability Sweep.
    pub run_thermal: Rc<dyn Fn()>,
    /// Open Verilog RTL editor tab.
    pub open_verilog: Rc<dyn Fn()>,
    /// Open Pendulum ASM / Janus editor tab.
    pub open_pendulum: Rc<dyn Fn()>,
    /// Toggle Guided Mechanical Computing Playbook HUD.
    pub toggle_playbook: Rc<dyn Fn()>,
    /// Toggle Keyboard Shortcuts directory modal.
    pub toggle_shortcuts: Rc<dyn Fn()>,
}

/// Builds the reactive 5-menu platform menu bar (`File`, `Edit`, `View`, `Simulation`, `Help`).
pub fn build_app_menu_bar(snap: &MenuSnapshot, cb: MenuCallbacks) -> Vec<MenuBarItem> {
    let open_prefs_help = Rc::clone(&cb.open_preferences);

    let file_menu = menu_bar_item(
        "File",
        vec![
            menu_item("New Circuit or Program…")
                .shortcut(Shortcut::new(Modifier::Primary, Key::N))
                .action(move || (cb.new_circuit)())
                .into(),
            menu_separator(),
            menu_item("Open Project (.steric)…")
                .shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::O,
                ))
                .action(move || (cb.open_project)())
                .into(),
            menu_item("Save Project")
                .shortcut(Shortcut::new(Modifier::Primary, Key::S))
                .action(move || (cb.save_project)())
                .into(),
            menu_item("Save Project As…")
                .shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::S,
                ))
                .action(move || (cb.save_project_as)())
                .into(),
            menu_separator(),
            menu_item("Open Circuit JSON…")
                .shortcut(Shortcut::open())
                .action(move || (cb.open_circuit)())
                .into(),
            menu_item("Load Calibrated Material…")
                .shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::M,
                ))
                .action(move || (cb.open_material)())
                .into(),
            menu_separator(),
            menu_item("Export & Tapeout…")
                .shortcut(Shortcut::new(Modifier::Primary, Key::E))
                .action(move || (cb.open_export_modal)())
                .into(),
            menu_item("Export Engineering Review Package…")
                .shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::P,
                ))
                .action(move || (cb.export_review_package)())
                .into(),
            menu_item("Export Flat-Bed Split-Plate STL…")
                .shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::E,
                ))
                .action(move || (cb.export_split_stl)())
                .into(),
            menu_item("Export PDK-2 GDSII Mask…")
                .action(move || (cb.export_gdsii)())
                .into(),
            menu_item("Export PDK-2 SVG Mask…")
                .action(move || (cb.export_svg_masks)())
                .into(),
            menu_separator(),
            menu_item("Preferences…")
                .shortcut(Shortcut::new(Modifier::Primary, Key::Comma))
                .action(move || (cb.open_preferences)())
                .into(),
        ],
    );

    let mut edit_entries = vec![
        menu_item("Undo Circuit Edit")
            .shortcut(Shortcut::new(Modifier::Primary, Key::Z))
            .disabled(!snap.can_undo)
            .action(move || (cb.undo_edit)())
            .into(),
        menu_item("Redo Circuit Edit")
            .shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::Z,
            ))
            .disabled(!snap.can_redo)
            .action(move || (cb.redo_edit)())
            .into(),
        menu_separator(),
    ];
    edit_entries.extend(edit_menu_entries());
    edit_entries.push(menu_separator());
    edit_entries.push(
        menu_item("Command Palette…")
            .shortcut(Shortcut::new(Modifier::Primary, Key::K))
            .action(move || (cb.open_command_palette)())
            .into(),
    );
    edit_entries.push(
        menu_item("Clear Selection / Isolation")
            .disabled(!snap.has_clearable_state)
            .action(move || (cb.clear_selection)())
            .into(),
    );
    let edit_menu = menu_bar_item("Edit", edit_entries);

    let color_entries: Vec<MenuEntry> = [
        (0, "Logic", ColorMode::Logic),
        (1, "Phase", ColorMode::Phase),
        (2, "Stress", ColorMode::Stress),
        (3, "Heat", ColorMode::Heat),
        (4, "Jam Margin", ColorMode::JamMargin),
    ]
    .into_iter()
    .map(|(idx, label_txt, mode)| {
        let setter = Rc::clone(&cb.set_color_mode);
        menu_item(label_txt)
            .checked(snap.color_mode == mode)
            .action(move || setter(idx))
            .into()
    })
    .collect();

    let tier_entries: Vec<MenuEntry> = [(0, "Both Tiers"), (1, "Forward (F)"), (2, "Mirror (F⁻¹)")]
        .into_iter()
        .map(|(idx, label_txt)| {
            let setter = Rc::clone(&cb.set_tier_cutaway);
            menu_item(label_txt)
                .checked(snap.tier_cutaway == idx)
                .action(move || setter(idx))
                .into()
        })
        .collect();

    let cam_entries: Vec<MenuEntry> = [
        CameraPreset::Iso,
        CameraPreset::Top,
        CameraPreset::Front,
        CameraPreset::Side,
    ]
    .into_iter()
    .map(|preset| {
        let setter = Rc::clone(&cb.set_camera_preset);
        menu_item(preset.label())
            .action(move || setter(preset))
            .into()
    })
    .collect();

    let view_menu = menu_bar_item(
        "View",
        vec![
            menu_item("Dark Appearance")
                .checked(snap.is_dark)
                .action(move || (cb.toggle_theme)())
                .into(),
            menu_separator(),
            menu_item("Shading Mode").submenu(color_entries).into(),
            menu_item("3D Tier Cutaway").submenu(tier_entries).into(),
            menu_item("Camera Views").submenu(cam_entries).into(),
            menu_separator(),
            menu_item("Show All Rods (Clear Isolation)")
                .disabled(!snap.has_isolation)
                .action(move || (cb.clear_isolation)())
                .into(),
            menu_item("Show Flywheel & Camshaft")
                .shortcut(Shortcut::key_only(Key::G))
                .checked(snap.show_flywheel)
                .action(move || (cb.toggle_flywheel)())
                .into(),
            menu_item("Show Contact Markers")
                .checked(snap.show_contacts)
                .action(move || (cb.toggle_contacts)())
                .into(),
            menu_item("Show Guide Rails")
                .checked(snap.show_guides)
                .action(move || (cb.toggle_guides)())
                .into(),
            menu_item("Build-Plate Preview")
                .checked(snap.build_plate_preview)
                .action(move || (cb.toggle_build_plate_preview)())
                .into(),
            menu_separator(),
            menu_item("Reset Camera")
                .shortcut(Shortcut::key_only(Key::R))
                .action(move || (cb.reset_camera)())
                .into(),
            menu_item("Analysis Drawer")
                .shortcut(Shortcut::key_only(Key::D))
                .checked(snap.drawer_open)
                .action(move || (cb.toggle_drawer)())
                .into(),
        ],
    );

    let sim_menu = menu_bar_item(
        "Simulation",
        vec![
            menu_item(if snap.is_playing {
                "Pause Simulation"
            } else {
                "Play Simulation"
            })
            .shortcut(Shortcut::key_only(Key::Space))
            .action(move || (cb.toggle_play_pause)())
            .into(),
            menu_item("Step Clock +5°")
                .shortcut(Shortcut::key_only(Key::S))
                .action(move || (cb.step_5deg)())
                .into(),
            menu_item("Reset Simulation")
                .action(move || (cb.reset_sim)())
                .into(),
            menu_separator(),
            menu_item("Run Adiabatic Sweep")
                .action(move || (cb.run_adiabatic)())
                .into(),
            menu_item("Run Thermal Stability Sweep")
                .action(move || (cb.run_thermal)())
                .into(),
            menu_separator(),
            menu_item("Verilog RTL Editor")
                .shortcut(Shortcut::key_only(Key::V))
                .action(move || (cb.open_verilog)())
                .into(),
            menu_item("Pendulum ASM / Janus Editor")
                .shortcut(Shortcut::key_only(Key::P))
                .action(move || (cb.open_pendulum)())
                .into(),
        ],
    );

    let help_menu = menu_bar_item(
        "Help",
        vec![
            menu_item("Guided Mechanical Computing Playbook")
                .checked(snap.playbook_open)
                .action(move || (cb.toggle_playbook)())
                .into(),
            menu_item("Keyboard Shortcuts…")
                .shortcut(Shortcut::new(Modifier::Primary, Key::Slash))
                .action(move || (cb.toggle_shortcuts)())
                .into(),
            menu_separator(),
            menu_item("Preferences…")
                .action(move || open_prefs_help())
                .into(),
        ],
    );

    vec![file_menu, edit_menu, view_menu, sim_menu, help_menu]
}
