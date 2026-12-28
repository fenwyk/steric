//! Keyboard Shortcuts directory modal (`Help → Keyboard Shortcuts…`, `⌘/`, or `?`).

use lumina::{AlignItems, Key, Modifier, Radius, Shortcut, Signal, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ControlSize, ScrollController, dialog_shell, scroll_view, with_control_size,
};

/// Builds the Keyboard Shortcuts directory modal when `open` is `true`.
pub fn build_shortcuts_modal(open: &Signal<bool>, scroll: &ScrollController) -> Option<View> {
    if !open.get() {
        return None;
    }

    let open_content = open.clone();
    let scroll_content = scroll.clone();
    let modal = Modal::new(open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(clone!([open], move || {
            open.set(false);
        }))
        .content(move || build_shortcuts_shell(&open_content, &scroll_content))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for the Keyboard Shortcuts directory (exposed for headless tests).
pub fn build_shortcuts_shell(open: &Signal<bool>, scroll: &ScrollController) -> View {
    let sc_cmd = Shortcut::new(Modifier::Primary, Key::K).display();
    let sc_new = Shortcut::new(Modifier::Primary, Key::N).display();
    let sc_save = Shortcut::new(Modifier::Primary, Key::S).display();
    let sc_open_proj =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::O).display();
    let sc_pkg = Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::P).display();
    let sc_open = Shortcut::open().display();
    let sc_mat = Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::M).display();
    let sc_stl = Shortcut::new(Modifier::Primary, Key::E).display();
    let sc_plates =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::E).display();
    let sc_prefs = Shortcut::new(Modifier::Primary, Key::Comma).display();
    let sc_help = Shortcut::new(Modifier::Primary, Key::Slash).display();
    let sc_compile = Shortcut::new(Modifier::Primary, Key::Enter).display();
    let sc_undo = Shortcut::new(Modifier::Primary, Key::Z).display();
    let sc_redo = Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::Z).display();

    let body = with_control_size(ControlSize::Small, || {
        let viewport_section = shortcut_group(
            "VIEWPORT & AUTHORING TOOLS",
            &[
                ("Command Palette", &sc_cmd),
                (
                    "Viewport tools (Orbit / Poke / Draw / Lock)",
                    "1 · 2 · 3 · 4",
                ),
                (
                    "Undo / Redo circuit edit",
                    &format!("{sc_undo} / {sc_redo}"),
                ),
                ("Delete selected rod", "Backspace / Del"),
                ("Reset / fit camera", "R"),
                ("Toggle flywheel & camshaft drive", "G"),
                ("Toggle analysis drawer", "D"),
                ("Orbit camera / Poke rod", "Drag"),
                ("Pan camera", "Shift + Drag / Right-Drag"),
                ("Zoom camera", "Scroll / Pinch"),
                ("Inspect rod / Rod context menu", "Click / Right-Click"),
            ],
        );

        let sim_section = shortcut_group(
            "SIMULATION & EDITORS",
            &[
                ("Play / Pause simulation", "Space"),
                ("Step clock forward +5°", "S"),
                ("Open Verilog RTL editor", "V"),
                ("Open Pendulum ASM / Janus editor", "P"),
                ("Compile / assemble active editor", &sc_compile),
            ],
        );

        let files_section = shortcut_group(
            "FILES, PROJECTS & EXPORTS",
            &[
                ("New circuit / program wizard", &sc_new),
                ("Save project (.steric)", &sc_save),
                ("Open project (.steric)", &sc_open_proj),
                ("Open circuit JSON", &sc_open),
                ("Load calibrated material", &sc_mat),
                ("Export dialog / printable STL", &sc_stl),
                ("Export flat-bed split-plate STL", &sc_plates),
                ("Export engineering review package", &sc_pkg),
                ("Open preferences", &sc_prefs),
                ("Keyboard shortcuts directory", &format!("{sc_help}  or  ?")),
                ("Exit scrub / clear isolation / close modal", "Esc"),
            ],
        );

        let left_col = vstack([viewport_section, divider().build(), sim_section])
            .gap(Space::Md)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0));

        let right_col = vstack([files_section])
            .gap(Space::Md)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0));

        let grid = hstack([left_col, right_col])
            .gap(Space::Lg)
            .align(AlignItems::Start)
            .build()
            .with_style(|s| s.padding_right(Space::Md))
            .fill_width()
            .key("shortcuts-directory-grid");

        scroll_view(grid)
            .controller(scroll)
            .key_prefix("steric-shortcuts-scroll")
            .fill()
            .build()
    });

    dialog_shell("Keyboard Shortcuts", body)
        .subtitle("Viewport navigation, simulation playback, HDL editors, and menu commands.")
        .body_padding(Space::Md)
        .size(680.0, 490.0)
        .confirm_label("Done")
        .on_confirm(clone!([open], move || {
            open.set(false);
        }))
        .build()
}

fn shortcut_group(heading: &str, rows: &[(&str, &str)]) -> View {
    let mut children = Vec::with_capacity(rows.len() + 1);
    children.push(label(heading).caption().secondary().build());
    for &(action, binding) in rows {
        children.push(shortcut_row(action, binding));
    }
    vstack(children).gap(Space::Xs).build().fill_width()
}

fn shortcut_row(action: &str, binding: &str) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let badge = View::new()
        .with_style(move |s| {
            s.background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .padding_edges(
                    Space::Px(2.0),
                    Space::Px(7.0),
                    Space::Px(2.0),
                    Space::Px(7.0),
                )
                .flex_shrink(0.0)
        })
        .child(label(binding).caption().monospace().build());

    hstack([
        label(action)
            .caption()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        badge,
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}
