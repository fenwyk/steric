//! End-to-end interactive UI workflow tests driving the real production `build_workbench_shell`
//! through `lumina_ui::testing::TestHarness`:
//!
//! - Real pointer clicks across all 4 workbench modes (`Simulate | Author | Analyze | Fab`) and
//!   transport controls (`Pause / Play`, `Step +5°`, `Reset Simulation`)
//! - Non-destructive preservation of custom Verilog RTL & compiled circuits across mode switches
//! - Preset-switching matrix spanning small (`ShiftRegister4Bit`), medium (`MechanicalSram8x16`),
//!   and giant (`AutonomousJanusComputer`, `GpuFabric100k`) circuits with a hard **UI widget-tree
//!   node budget** (locking out the 38,400-view / 5 FPS sidebar regression) plus 3D flywheel &
//!   twin-wrist-pin clock-transmission integrity checks
//! - Responsive modal layout, viewport-bounds checks, backdrop occlusion, and dismissal across
//!   desktop (`1440×900`) and narrow (`960×680`) viewports
//! - Full vertical engineering loop: Verilog compile -> 8/8 physics testbench, Pendulum forward +
//!   reverse exact reset, Blank Grid authoring + Undo/Redo, and `.steric` project JSON round-trip

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use lumina::{Key, Modifiers, Overflow, Position, Role, View};
use lumina_ui::testing::{TestError, TestHarness, by_key, by_role_and_label};
use steric_sim::{Axis, RodRole};

use crate::authoring::{
    LockPolarity, RodEdit, ViewportTool, add_snapped_rod, find_nearest_crossing,
    place_or_cycle_interlock,
};
use crate::renderer::audit_clock_transmission_for_spec;
use crate::theme::LatticeTheme;
use crate::{
    PENDULUM_TEMPLATES, VERILOG_TEMPLATES, WorkbenchCircuit, WorkbenchState, WorkbenchUi,
    apply_rod_edit_action, assemble_and_load_pendulum, build_project_bundle_snapshot,
    build_workbench_shell, compile_and_load_verilog, load_preset_circuit, redo_edit_action,
    run_testbench_action, start_blank_grid_action, step_pendulum_cycles, undo_edit_action,
};

/// Builds a live `TestHarness` hosting the exact production `build_workbench_shell` view hierarchy
/// with a lightweight placeholder 3D viewport node (no GPU adapter required).
fn build_test_workbench_harness(
    width: u32,
    height: u32,
) -> Result<(TestHarness, Rc<RefCell<WorkbenchState>>, WorkbenchUi), TestError> {
    LatticeTheme::install_context();

    let state = Rc::new(RefCell::new(
        WorkbenchState::new(None, None).expect("initialize WorkbenchState"),
    ));
    let ui = WorkbenchUi::new(0, Some(0));

    let st_b = Rc::clone(&state);
    let ui_b = ui.clone();
    let harness = TestHarness::new(width, height, move || {
        let placeholder_vp = View::new().key("steric-3d-viewport").with_style(|s| {
            s.position(Position::Relative)
                .flex(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        });
        build_workbench_shell(&st_b, &ui_b, placeholder_vp)
    })?;
    Ok((harness, state, ui))
}

fn assert_bounds_inside_viewport(
    harness: &TestHarness,
    key: &str,
    vp_w: f32,
    vp_h: f32,
    context: &str,
) -> Result<(), TestError> {
    let node = harness.find(&by_key(key))?;
    let bounds = node.bounds;
    assert!(
        bounds.width > 0.0 && bounds.height > 0.0,
        "{context}: view '{key}' collapsed to zero bounds: {bounds:?}"
    );
    assert!(
        bounds.x >= -1.0 && bounds.x + bounds.width <= vp_w + 1.0,
        "{context}: view '{key}' overflowed horizontal viewport [0, {vp_w}]: {bounds:?}"
    );
    assert!(
        bounds.y >= -1.0 && bounds.y + bounds.height <= vp_h + 1.0,
        "{context}: view '{key}' overflowed vertical viewport [0, {vp_h}]: {bounds:?}"
    );
    Ok(())
}

fn count_tree_nodes(harness: &TestHarness) -> usize {
    let tree = harness.tree().expect("harness view tree");
    fn walk(view: &View) -> usize {
        1 + view.child_views().iter().map(walk).sum::<usize>()
    }
    walk(tree.root())
}

#[test]
fn e2e_workbench_modes_preserve_custom_hdl_and_circuits_via_real_clicks() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    // 1. Switch to Author mode via real pointer click on the top segmented control.
    harness.click(&by_role_and_label(Role::RadioButton, "Author"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(ui.workbench_mode.get(), 1, "Author mode should be active");

    // 2. Compile custom Verilog RTL into a live circuit.
    let custom_verilog = "\
module custom_xor(input a, input b, output y);
    wire nab, a_nb, na_b;
    assign nab = ~(a & b);
    assign a_nb = ~(a & nab);
    assign na_b = ~(b & nab);
    assign y = ~(a_nb & na_b);
endmodule
";
    ui.verilog_editor.set_text(custom_verilog);
    compile_and_load_verilog(&state, &ui);
    harness.run_until_idle(Duration::from_secs(1))?;

    let compiled_rods = state.borrow().world.spec().rods.len();
    assert!(
        state.borrow().source_map.is_some() && compiled_rods >= 4,
        "custom Verilog RTL should compile cleanly"
    );

    // 3. Click through Simulate -> Analyze -> Fab -> Author and assert zero silent overwrite.
    for (mode_label, expected_idx) in [
        ("Simulate", 0usize),
        ("Analyze", 2usize),
        ("Fab", 3usize),
        ("Author", 1usize),
    ] {
        harness.click(&by_role_and_label(Role::RadioButton, mode_label))?;
        harness.run_until_idle(Duration::from_secs(1))?;
        assert_eq!(
            ui.workbench_mode.get(),
            expected_idx,
            "clicking '{mode_label}' must activate mode {expected_idx}"
        );
        assert_eq!(
            state.borrow().world.spec().rods.len(),
            compiled_rods,
            "switching to '{mode_label}' must not discard the compiled custom circuit"
        );
        assert_eq!(
            ui.verilog_editor.snapshot().to_string(),
            custom_verilog,
            "switching to '{mode_label}' must preserve custom Verilog editor text"
        );
    }

    // 4. Exercise real transport buttons (Pause -> Step +5° -> Play -> Reset Simulation).
    harness.click(&by_role_and_label(Role::RadioButton, "Simulate"))?;
    harness.run_until_idle(Duration::from_secs(1))?;

    assert!(state.borrow().playing);
    harness.click(&by_role_and_label(Role::Button, "Pause"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        !state.borrow().playing,
        "clicking Pause must pause simulation"
    );

    let t_before = state.borrow().world.time_reduced();
    harness.click(&by_role_and_label(Role::Button, "Step +5°"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        state.borrow().world.time_reduced() > t_before,
        "clicking Step +5° must advance reduced simulation time"
    );

    harness.click(&by_role_and_label(Role::Button, "Play"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        state.borrow().playing,
        "clicking Play must resume simulation"
    );

    harness.click(&by_role_and_label(Role::Button, "Reset Simulation"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        state.borrow().world.time_reduced() <= 1.0e-9,
        "clicking Reset Simulation must rewind simulation time to 0"
    );

    Ok(())
}

#[test]
fn e2e_preset_switching_matrix_bounded_widget_tree_and_clock_transmission_gate()
-> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    let presets = [
        WorkbenchCircuit::ShiftRegister4Bit,
        WorkbenchCircuit::ReversibleRisc4,
        WorkbenchCircuit::MechanicalSram8x16,
        WorkbenchCircuit::AutonomousJanusComputer,
        WorkbenchCircuit::GpuFabric100k,
    ];

    for preset in presets {
        load_preset_circuit(&state, &ui, preset, None);
        harness.run_until_idle(Duration::from_secs(1))?;

        let label = preset.menu_label();
        let node_count = count_tree_nodes(&harness);
        assert!(
            node_count < 2_500,
            "preset '{label}' exploded UI tree to {node_count} nodes (budget < 2,500 to prevent 5 FPS sidebar regression)"
        );

        assert_bounds_inside_viewport(
            &harness,
            "steric-3d-viewport",
            1440.0,
            900.0,
            &format!("preset '{label}' viewport"),
        )?;

        let spec = state.borrow().world.spec().clone();
        audit_clock_transmission_for_spec(label, &spec);
    }

    Ok(())
}

#[test]
fn e2e_modals_command_palette_preferences_and_shortcuts_responsive_layout() -> Result<(), TestError>
{
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    struct ModalCase {
        name: &'static str,
        content_keys: &'static [&'static str],
        open_fn: fn(&WorkbenchUi, &Rc<RefCell<WorkbenchState>>),
        close_fn: fn(&WorkbenchUi),
    }

    let modal_cases = [
        ModalCase {
            name: "Command Palette",
            content_keys: &["steric-command-palette-shell"],
            open_fn: |u, _| {
                u.close_all_modals();
                u.cmd_palette.open_fresh();
            },
            close_fn: |u| u.cmd_palette.open.set(false),
        },
        ModalCase {
            name: "New Circuit Wizard",
            content_keys: &["dialog-shell-header", "dialog-shell-footer"],
            open_fn: |u, _| {
                u.close_all_modals();
                u.new_circuit_open.set(true);
            },
            close_fn: |u| u.new_circuit_open.set(false),
        },
        ModalCase {
            name: "Export & Tapeout",
            content_keys: &["dialog-shell-header", "dialog-shell-footer"],
            open_fn: |u, _| {
                u.close_all_modals();
                u.export_dialog.open.set(true);
            },
            close_fn: |u| u.export_dialog.open.set(false),
        },
        ModalCase {
            name: "Preferences",
            content_keys: &["dialog-shell-header", "dialog-shell-footer"],
            open_fn: |u, s| crate::open_preferences_dialog(s, u),
            close_fn: |u| u.prefs.open.set(false),
        },
        ModalCase {
            name: "Keyboard Shortcuts",
            content_keys: &["dialog-shell-header", "dialog-shell-footer"],
            open_fn: |u, _| {
                u.close_all_modals();
                u.shortcuts_open.set(true);
            },
            close_fn: |u| u.shortcuts_open.set(false),
        },
    ];

    for (w, h) in [(1440u32, 900u32), (960u32, 680u32)] {
        harness.resize(w, h)?;
        harness.run_until_idle(Duration::from_secs(1))?;

        for case in &modal_cases {
            (case.open_fn)(&ui, &state);
            harness.run_until_idle(Duration::from_secs(1))?;

            for &ck in case.content_keys {
                assert_bounds_inside_viewport(
                    &harness,
                    ck,
                    w as f32,
                    h as f32,
                    &format!("{} modal ({ck}) at {w}x{h}", case.name),
                )?;
            }

            // Background toolbar control must be occluded while modal backdrop is active.
            let bg_res = harness.click(&by_role_and_label(Role::RadioButton, "Fab"));
            assert!(
                matches!(bg_res, Err(TestError::NotHittable { .. })),
                "{} modal at {w}x{h} must block background clicks, got {bg_res:?}",
                case.name
            );

            let _ = harness.press_key(Key::Escape, Modifiers::none());
            harness.run_until_idle(Duration::from_secs(1))?;
            (case.close_fn)(&ui);
            harness.run_until_idle(Duration::from_secs(1))?;
            assert!(
                !ui.any_modal_open(),
                "{} modal should close cleanly at {w}x{h}",
                case.name
            );
        }
    }

    // Verify clicking real toolbar/status-bar trigger buttons opens and closes modals cleanly.
    harness.resize(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_role_and_label(Role::Button, "Command Palette"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.cmd_palette.open.get());
    ui.cmd_palette.open.set(false);
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_role_and_label(Role::Button, "Preferences"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.prefs.open.get());
    harness.click(&by_role_and_label(Role::Button, "Cancel"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.prefs.open.get());

    harness.click(&by_role_and_label(Role::Button, "Shortcuts"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.shortcuts_open.get());
    ui.shortcuts_open.set(false);
    harness.run_until_idle(Duration::from_secs(1))?;

    Ok(())
}

#[test]
fn e2e_authoring_testbench_reversible_debugger_and_project_roundtrip() {
    let state = Rc::new(RefCell::new(
        WorkbenchState::new(None, None).expect("init WorkbenchState"),
    ));
    let ui = WorkbenchUi::new(0, Some(0));

    // 1. Verilog Full Adder -> compile -> run exhaustive 8-row physics testbench against Boolean oracle.
    ui.verilog_editor.set_text(VERILOG_TEMPLATES[1].source);
    compile_and_load_verilog(&state, &ui);
    run_testbench_action(&state, &ui);
    {
        let st = state.borrow();
        let report = st.testbench_report.as_ref().expect("testbench report");
        assert!(report.has_oracle);
        assert_eq!(report.total_count(), 8);
        assert_eq!(
            report.passed_count(),
            8,
            "all 8 full-adder physics rows must pass Boolean oracle"
        );
    }

    // 2. Pendulum reversible assembly: step 6 cycles forward, flip DIR, step 6 back -> exact reset.
    ui.pendulum_editor.set_text(PENDULUM_TEMPLATES[2].source);
    assert!(assemble_and_load_pendulum(&state, &ui));
    let initial = state
        .borrow()
        .pendulum
        .as_ref()
        .expect("pendulum session")
        .initial_state;
    ui.rev_dir_sig.set(0);
    step_pendulum_cycles(&state, &ui, 6);
    ui.rev_dir_sig.set(1);
    step_pendulum_cycles(&state, &ui, 6);
    {
        let st = state.borrow();
        let sess = st.pendulum.as_ref().expect("pendulum session");
        assert_eq!(sess.state.regs, initial.regs);
        assert_eq!(sess.state.pc, initial.pc);
        assert!(sess.is_exact_reset_verified());
    }

    // 3. Blank Grid authoring + interlock placement + rod edit + Undo/Redo round-trip.
    start_blank_grid_action(&state, &ui);
    assert_eq!(state.borrow().world.spec().rods.len(), 0);
    assert_eq!(state.borrow().active_tool, ViewportTool::DrawRod);
    {
        let mut st = state.borrow_mut();
        let mut s1 = st.world.spec().clone();
        let (a, la) = add_snapped_rod(&mut s1, Axis::X, [0.0, 2.0], [3.5, 2.0], RodRole::Input, 0);
        st.commit_authored_spec(la, s1, Some(a));

        let mut s2 = st.world.spec().clone();
        let (y, ly) = add_snapped_rod(&mut s2, Axis::Y, [2.0, 0.0], [2.0, 4.0], RodRole::Output, 0);
        st.commit_authored_spec(ly, s2, Some(y));

        let hit =
            find_nearest_crossing(st.world.spec(), [2.0, 2.0], 1.0).expect("authored rod crossing");
        let mut s3 = st.world.spec().clone();
        let msg = place_or_cycle_interlock(
            &mut s3,
            hit.rod_a,
            hit.rod_b,
            hit.world_xy,
            Some(LockPolarity::BlockOnOne),
        )
        .expect("place NOT lock");
        st.commit_authored_spec(msg, s3, Some(hit.rod_b));
    }
    assert_eq!(state.borrow().world.spec().rods.len(), 2);
    assert_eq!(state.borrow().world.spec().interlocks.len(), 1);
    apply_rod_edit_action(&state, &ui, 1, RodEdit::Duplicate);
    assert_eq!(state.borrow().world.spec().rods.len(), 3);
    undo_edit_action(&state, &ui);
    assert_eq!(state.borrow().world.spec().rods.len(), 2);
    redo_edit_action(&state, &ui);
    assert_eq!(state.borrow().world.spec().rods.len(), 3);

    // 4. Unified `.steric` Project Bundle lossless JSON round-trip.
    let bundle = {
        let st = state.borrow();
        build_project_bundle_snapshot(&st, &ui)
    };
    let json = serde_json::to_string(&bundle).expect("serialize StericProjectBundle");
    let decoded: steric_eda::StericProjectBundle =
        serde_json::from_str(&json).expect("deserialize StericProjectBundle");
    assert_eq!(decoded.circuit.rods.len(), bundle.circuit.rods.len());
    assert_eq!(
        decoded.circuit.interlocks.len(),
        bundle.circuit.interlocks.len()
    );
}

#[test]
fn e2e_level2_physical_cam_toggle_wedging_diagnostics_and_bar_sync() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    ui.insp_cal_open.set(true);
    harness.run_until_idle(Duration::from_secs(1))?;

    // Start in Diamond (nm), enable opt-in Physical Cam, then switch Scale to Polymer (mm)
    // and confirm cam tribology automatically updates from Diamond (~0.02) to Polymer PLA (>= 0.20).
    assert!(!state.borrow().world.is_physical_clock_train());
    crate::set_clock_train_mode_action(&state, &ui, 1);
    assert!(state.borrow().cam_spec.cam_mu_static < 0.05);

    load_preset_circuit(
        &state,
        &ui,
        WorkbenchCircuit::ShiftRegister4Bit,
        Some(steric_sim::MaterialPreset::PolymerMm),
    );
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(state.borrow().world.is_physical_clock_train());
    assert!(
        state.borrow().cam_spec.cam_mu_static >= 0.20,
        "Switching Scale to Polymer while Physical Cam is active must refresh cam tribology"
    );
    assert!(state.borrow().world.clock_bar_displacements().is_some());

    // Shrink cam base radius into self-locking wedge territory, step 1 full cycle, verify wedge UI badge!
    crate::update_cam_follower_params_action(&state, &ui, 0.22, 0.04);
    {
        let mut st = state.borrow_mut();
        let steps = (st.world.clock().period_reduced / st.world.dt_reduced()).round() as u64;
        st.world.step_n(steps);
        let diag = st.world.clock_train_diagnostics();
        assert!(diag.active && diag.wedge_steps > 0 && diag.worst_wedge.is_some());
    }
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    let status_node = harness.find(&by_key("clock-train-status-badge"))?;
    assert!(
        status_node.bounds.width > 0.0 && status_node.bounds.height > 0.0,
        "Clock Train status badge should render cleanly when Physical Cam is active"
    );

    // Switch to M3 Elastic Skew (multi-segment axially elastic bus), step 1/4 cycle, verify axial wave skew!
    crate::set_clock_train_mode_action(&state, &ui, 2);
    crate::update_elastic_bus_params_action(&state, &ui, 8.0, 0.35);
    {
        let mut st = state.borrow_mut();
        assert!(st.world.requires_cpu_solver());
        let steps =
            ((st.world.clock().period_reduced / st.world.dt_reduced()) * 0.25).round() as u64;
        st.world.step_n(steps);
        let diag = st.world.clock_train_diagnostics();
        assert!(diag.active && diag.bus_segments == 8 && diag.peak_axial_skew_strokes > 0.0);
    }
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    let elastic_badge = harness.find(&by_key("clock-train-status-badge"))?;
    assert!(elastic_badge.bounds.width > 0.0 && elastic_badge.bounds.height > 0.0);

    // Toggle back to Ideal Spring and confirm zero-overhead mode restores cleanly.
    crate::set_clock_train_mode_action(&state, &ui, 0);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!state.borrow().world.is_physical_clock_train());
    assert!(state.borrow().world.clock_bar_displacements().is_none());

    Ok(())
}
