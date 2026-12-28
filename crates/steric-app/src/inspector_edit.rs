//! Live editable **Rod Property Sheet** (Right Inspector) and **Cell Palette & Sketcher**
//! sidebar card for Phase-1 direct mechanical authoring.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, TextFieldState, badge, button, icon_button,
    text_input, with_control_size,
};
use steric_sim::{BOLTZMANN_J_PER_K, CircuitSpec, RodRole};

use crate::authoring::{BuiltinCellKind, LockPolarity, RodEdit, classify_lock_polarity};
use crate::icons;

/// Snapshot of a steric interlock touching the currently selected rod.
#[derive(Debug, Clone)]
pub struct RodInterlockRow {
    /// Index in `CircuitSpec::interlocks`.
    pub interlock_idx: usize,
    /// Neighbor rod name.
    pub peer_name: String,
    /// Classified lock polarity.
    pub polarity: LockPolarity,
}

/// Collects all interlock rows touching `rod_idx` in `spec`.
#[must_use]
pub fn collect_rod_interlock_rows(spec: &CircuitSpec, rod_idx: usize) -> Vec<RodInterlockRow> {
    spec.interlocks
        .iter()
        .enumerate()
        .filter_map(|(idx, il)| {
            let peer_idx = if il.rod_a == rod_idx {
                il.rod_b
            } else if il.rod_b == rod_idx {
                il.rod_a
            } else {
                return None;
            };
            let peer_name = spec
                .rods
                .get(peer_idx)
                .map_or_else(|| format!("#{peer_idx}"), |r| r.name.clone());
            Some(RodInterlockRow {
                interlock_idx: idx,
                peer_name,
                polarity: classify_lock_polarity(il),
            })
        })
        .collect()
}

/// Builds the live **Edit Rod Properties** controls rendered inside the Right Inspector's
/// Selected Rod accordion, dispatching every edit cleanly through `on_edit` (with Undo/Redo).
pub fn build_rod_editor_section(
    spec: &CircuitSpec,
    rod_idx: usize,
    rename_field: &TextFieldState,
    on_edit: Rc<dyn Fn(usize, RodEdit)>,
) -> View {
    let Some(rod) = spec.rods.get(rod_idx) else {
        return View::new();
    };
    let tc = ThemeContext::current_theme().colors().clone();
    let num_phases = spec.clock.num_phases().max(1);
    let cur_role = rod.role;
    let cur_phase = rod.phase;
    let cur_len = rod.length;
    let detent_kt = if spec.scale.length_m < 1.0e-7 {
        rod.detent_barrier_j / (BOLTZMANN_J_PER_K * 300.0)
    } else if spec.scale.energy_j() > 0.0 {
        (rod.detent_barrier_j / (0.15 * spec.scale.energy_j())) * 45.0
    } else {
        0.0
    };

    let rename_state_btn = rename_field.clone();
    let on_rename_btn = Rc::clone(&on_edit);
    let rename_state_sub = rename_field.clone();
    let on_rename_sub = Rc::clone(&on_edit);

    let rename_row = with_control_size(ControlSize::Small, || {
        hstack([
            text_input(rename_field)
                .placeholder("Rod name…")
                .on_submit(move |_| {
                    on_rename_sub(rod_idx, RodEdit::Rename(rename_state_sub.get_untracked()));
                })
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            button("Rename")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || {
                    on_rename_btn(rod_idx, RodEdit::Rename(rename_state_btn.get_untracked()));
                }),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let make_role_btn = |lbl: &'static str, role: RodRole| {
        let cb = Rc::clone(&on_edit);
        let variant = if cur_role == role {
            ButtonVariant::Primary
        } else {
            ButtonVariant::Secondary
        };
        button(lbl)
            .variant(variant)
            .build()
            .on_click(move || cb(rod_idx, RodEdit::SetRole(role)))
            .with_style(|s| s.flex(1.0).min_width(0.0))
    };

    let role_row = with_control_size(ControlSize::Small, || {
        hstack([
            make_role_btn("Input", RodRole::Input),
            make_role_btn("Logic", RodRole::Logic),
            make_role_btn("Output", RodRole::Output),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .fill_width()
    });

    let cb_ph_dec = Rc::clone(&on_edit);
    let cb_ph_inc = Rc::clone(&on_edit);
    let prev_phase = if cur_phase == 0 {
        num_phases.saturating_sub(1)
    } else {
        cur_phase - 1
    };
    let next_phase = (cur_phase + 1) % num_phases;

    let phase_row = with_control_size(ControlSize::Small, || {
        hstack([
            label("Phase").caption().secondary().build(),
            spacer().into(),
            button("−")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || cb_ph_dec(rod_idx, RodEdit::SetPhase(prev_phase))),
            badge(format!("φ{cur_phase} / {num_phases}"))
                .variant(BadgeVariant::Info)
                .build(),
            button("+")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || cb_ph_inc(rod_idx, RodEdit::SetPhase(next_phase))),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let make_detent_btn = |lbl: &'static str, kt: f64, active: bool| {
        let cb = Rc::clone(&on_edit);
        button(lbl)
            .variant(if active {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .build()
            .on_click(move || cb(rod_idx, RodEdit::SetDetentKt(kt)))
    };

    let detent_row = with_control_size(ControlSize::Small, || {
        hstack([
            label("Detent").caption().secondary().build(),
            spacer().into(),
            make_detent_btn("0", 0.0, detent_kt < 1.0),
            make_detent_btn("20 kT", 20.0, (1.0..32.0).contains(&detent_kt)),
            make_detent_btn("45 kT", 45.0, detent_kt >= 32.0),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .fill_width()
    });

    let make_nudge = |lbl: &'static str, delta: [f32; 3]| {
        let cb = Rc::clone(&on_edit);
        button(lbl)
            .variant(ButtonVariant::Ghost)
            .build()
            .on_click(move || cb(rod_idx, RodEdit::NudgeOrigin(delta)))
    };
    let cb_len_dec = Rc::clone(&on_edit);
    let cb_len_inc = Rc::clone(&on_edit);

    let geom_row = with_control_size(ControlSize::Small, || {
        hstack([
            make_nudge("−X", [-0.5, 0.0, 0.0]),
            make_nudge("+X", [0.5, 0.0, 0.0]),
            make_nudge("−Y", [0.0, -0.5, 0.0]),
            make_nudge("+Y", [0.0, 0.5, 0.0]),
            spacer().into(),
            button("L−")
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || cb_len_dec(rod_idx, RodEdit::AdjustLength(-0.5))),
            label(format!("{cur_len:.1}"))
                .caption()
                .monospace()
                .secondary()
                .build(),
            button("L+")
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || cb_len_inc(rod_idx, RodEdit::AdjustLength(0.5))),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(2.0))
        .build()
        .fill_width()
    });

    let cb_dup = Rc::clone(&on_edit);
    let cb_del = Rc::clone(&on_edit);
    let action_row = with_control_size(ControlSize::Small, || {
        hstack([
            button("Duplicate")
                .variant(ButtonVariant::Secondary)
                .icon(icons::COPY)
                .build()
                .on_click(move || cb_dup(rod_idx, RodEdit::Duplicate))
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            button("Delete Rod")
                .variant(ButtonVariant::Danger)
                .icon(icons::TRASH)
                .build()
                .on_click(move || cb_del(rod_idx, RodEdit::Delete))
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let mut rows: Vec<View> = vec![
        divider().build(),
        label("EDIT ROD PROPERTIES").caption().secondary().build(),
        rename_row,
        role_row,
        phase_row,
        detent_row,
        geom_row,
        action_row,
    ];

    let il_rows = collect_rod_interlock_rows(spec, rod_idx);
    if !il_rows.is_empty() {
        rows.push(
            label(format!("INTERLOCKS ({})", il_rows.len()))
                .caption()
                .secondary()
                .build(),
        );
        for row in il_rows.into_iter().take(6) {
            let cb_cyc = Rc::clone(&on_edit);
            let cb_rm = Rc::clone(&on_edit);
            let il_i = row.interlock_idx;
            let pol_lbl = row.polarity.short_label();
            rows.push(with_control_size(ControlSize::Small, || {
                hstack([
                    label(format!("↔ {}", row.peer_name))
                        .caption()
                        .monospace()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button(pol_lbl)
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || cb_cyc(rod_idx, RodEdit::CycleInterlock(il_i))),
                    icon_button(icons::TRASH, "Remove steric interlock")
                        .control_size(ControlSize::Small)
                        .tooltip("Remove this steric interlock")
                        .on_click(move || cb_rm(rod_idx, RodEdit::RemoveInterlock(il_i)))
                        .build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .with_style(move |s| {
                    s.padding_inline(Space::Xs)
                        .padding_block(Space::Px(2.0))
                        .background(tc.background)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                })
                .fill_width()
            }));
        }
    }

    vstack(rows).gap(Space::Xs).build().fill_width()
}

/// Builds the sidebar **Cell Palette & Sandbox** card for stamping built-in or saved
/// `.steric-cell` mechanical standard cells and starting a Blank Mechanical Grid.
pub fn build_cell_palette_card(
    rod_count: usize,
    on_blank_grid: Rc<dyn Fn()>,
    on_stamp_builtin: Rc<dyn Fn(BuiltinCellKind)>,
    on_load_cell: Rc<dyn Fn()>,
    on_save_cell: Rc<dyn Fn()>,
) -> View {
    let make_stamp = |kind: BuiltinCellKind| {
        let cb = Rc::clone(&on_stamp_builtin);
        button(kind.label())
            .variant(ButtonVariant::Secondary)
            .icon(icons::PLUS)
            .build()
            .on_click(move || cb(kind))
            .with_style(|s| s.flex(1.0).min_width(0.0))
    };

    with_control_size(ControlSize::Small, || {
        let grid_row1 = hstack([
            make_stamp(BuiltinCellKind::NotInverter),
            make_stamp(BuiltinCellKind::Nor2Gate),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        let grid_row2 = hstack([
            make_stamp(BuiltinCellKind::LatchStage),
            make_stamp(BuiltinCellKind::CrossCoupler),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        let io_row = hstack([
            button("Load Cell…")
                .variant(ButtonVariant::Ghost)
                .icon(icons::FOLDER)
                .build()
                .on_click(move || on_load_cell())
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            button("Save Cell…")
                .variant(ButtonVariant::Ghost)
                .icon(icons::SAVE)
                .disabled(rod_count == 0)
                .build()
                .on_click(move || on_save_cell())
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        vstack([
            label("Stamp reusable mechanical cells onto the 3D grid or open a blank canvas.")
                .caption()
                .secondary()
                .build(),
            button("New Blank Mechanical Grid")
                .variant(ButtonVariant::Primary)
                .icon(icons::GRID)
                .build()
                .on_click(move || on_blank_grid())
                .fill_width(),
            grid_row1,
            grid_row2,
            io_row,
        ])
        .gap(Space::Xs)
        .build()
        .fill_width()
    })
}
