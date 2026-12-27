//! Live reactive **Guided Mechanical Computing Playbook** floating HUD
//! (`Help → Guided Playbook`, `⌘K → Guided Playbook`, or status-bar `Guide` pill).
//!
//! Automatically ticks off 5 core mechanical computing workflows as the user drives inputs,
//! isolates 3D steric interlocks, compiles HDL/Janus, measures Landauer efficiency, and previews
//! fabrication or exports deliverables.

use std::rc::Rc;

use lumina::{AlignItems, Position, Radius, Space, View};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon, icon_button, with_control_size,
};

use crate::icons;

/// Snapshot of which playbook milestones the user has completed in this session.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaybookProgress {
    /// Step 1: Toggled an input, flipped `DIR`, or stepped a circuit.
    pub drove_logic: bool,
    /// Step 2: Picked a rod in 3D or isolated steric interlocks / clock phase.
    pub inspected_3d: bool,
    /// Step 3: Compiled Verilog RTL, Pendulum ASM, or Janus code.
    pub authored_code: bool,
    /// Step 4: Ran an Adiabatic or Thermal Stability sweep.
    pub measured_landauer: bool,
    /// Step 5: Previewed Build-Plate / MEMS Fab or saved a `.steric` project / Review Package.
    pub explored_fab_or_export: bool,
}

impl PlaybookProgress {
    /// Total completed steps (`0..=5`).
    #[must_use]
    pub const fn completed_count(self) -> usize {
        self.drove_logic as usize
            + self.inspected_3d as usize
            + self.authored_code as usize
            + self.measured_landauer as usize
            + self.explored_fab_or_export as usize
    }
}

/// Action callbacks for the quick-jump buttons inside each Playbook step.
pub struct PlaybookCallbacks {
    /// Close / dismiss the floating playbook HUD.
    pub on_close: Rc<dyn Fn()>,
    /// Step 1 quick action (load reversible CPU or step simulation).
    pub on_step_drive: Rc<dyn Fn()>,
    /// Step 2 quick action (isolate selected rod + interlock neighbors).
    pub on_step_isolate: Rc<dyn Fn()>,
    /// Step 3 quick action (open Author mode / Janus or Verilog editor).
    pub on_step_author: Rc<dyn Fn()>,
    /// Step 4 quick action (open Analyze mode & trigger adiabatic sweep).
    pub on_step_analyze: Rc<dyn Fn()>,
    /// Step 5 quick action (open Fab mode / Export dialog).
    pub on_step_fab: Rc<dyn Fn()>,
}

/// Builds the dismissible bottom-right **Guided Playbook** checklist card.
#[must_use]
pub fn build_playbook_card(progress: PlaybookProgress, cb: PlaybookCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let completed = progress.completed_count();

    let make_step_row =
        |idx: usize, done: bool, title: &'static str, hint: &'static str, btn: View| {
            let check_col = if done { tc.success } else { tc.text_tertiary };
            hstack([
                icon(if done {
                    icons::CHECK_CIRCLE
                } else {
                    icons::CROSSHAIR
                })
                .size(14.0)
                .color(check_col)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
                vstack([
                    label(title).caption().build(),
                    label(hint).caption().secondary().build(),
                ])
                .gap(Space::Px(1.0))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                btn,
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .key(format!("steric-playbook-step-{idx}"))
            .fill_width()
        };

    let card = with_control_size(ControlSize::Small, || {
        let header = hstack([
            icon(icons::BOOK_OPEN)
                .size(14.0)
                .color(tc.primary)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            label("GUIDED PLAYBOOK")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            badge(format!("{completed} / 5"))
                .variant(if completed == 5 {
                    BadgeVariant::Success
                } else {
                    BadgeVariant::Info
                })
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            icon_button(icons::CLOSE, "Close Guided Playbook")
                .control_size(ControlSize::Small)
                .on_click(move || (cb.on_close)())
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let rows = vstack([
            make_step_row(
                1,
                progress.drove_logic,
                "Drive & reverse logic",
                "Toggle an input, step +5°, or flip DIR",
                button(if progress.drove_logic { "Done" } else { "Step" })
                    .variant(ButtonVariant::Ghost)
                    .build()
                    .on_click(move || (cb.on_step_drive)()),
            ),
            make_step_row(
                2,
                progress.inspected_3d,
                "Isolate 3D steric interlocks",
                "Right-click any rod to solo its contacts",
                button(if progress.inspected_3d {
                    "Done"
                } else {
                    "Isolate"
                })
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (cb.on_step_isolate)()),
            ),
            make_step_row(
                3,
                progress.authored_code,
                "Compile Verilog or Janus",
                "Synthesize custom RTL or reversible code",
                button(if progress.authored_code {
                    "Done"
                } else {
                    "Author"
                })
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (cb.on_step_author)()),
            ),
            make_step_row(
                4,
                progress.measured_landauer,
                "Measure Landauer scaling",
                "Run an off-thread Adiabatic or Thermal sweep",
                button(if progress.measured_landauer {
                    "Done"
                } else {
                    "Sweep"
                })
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (cb.on_step_analyze)()),
            ),
            make_step_row(
                5,
                progress.explored_fab_or_export,
                "Preview Fab & export package",
                "Inspect build plates, MEMS masks, or save .steric",
                button(if progress.explored_fab_or_export {
                    "Done"
                } else {
                    "Fab"
                })
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (cb.on_step_fab)()),
            ),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        vstack([header, divider().build(), rows])
            .gap(Space::Xs)
            .padding(Space::Sm)
            .build()
            .with_style(move |s| {
                s.width(316.0)
                    .background(tc.surface_elevated.with_alpha(0.95))
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Md)
            })
    });

    View::new()
        .with_style(|s| s.position(Position::Absolute).bottom(12.0).right(12.0))
        .child(card)
        .key("steric-playbook-hud")
}
