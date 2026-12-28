//! Preferences modal built with `lumina-ui`'s `dialog_shell` and cancel-safe snapshots.

use lumina::{AlignItems, Signal, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, ScrollController, SelectState, button, dialog_shell, scroll_view,
    select_with_state, slider, toggle, with_control_size,
};

use crate::preferences::UserPreferences;

const MATERIAL_OPTIONS: &[&str] = &["Diamond (nm)", "Silicon MEMS (µm)", "Polymer (mm)"];
const SPEED_OPTIONS: &[&str] = &["Slow", "1×", "Fast"];
const COLOR_OPTIONS: &[&str] = &["Logic", "Phase", "Stress", "Heat", "Jam Margin"];

/// Reactive draft controls owned by the Preferences modal.
#[derive(Clone)]
pub struct PrefsDialogState {
    /// Whether the Preferences modal is open.
    pub open: Signal<bool>,
    /// Dark appearance draft toggle.
    pub dark_toggle: Signal<bool>,
    /// Default physical material scale dropdown.
    pub material_select: SelectState,
    /// Default simulation speed dropdown.
    pub speed_select: SelectState,
    /// Default viewport color mode dropdown.
    pub color_select: SelectState,
    /// Show 3D flywheel & camshaft drive assembly toggle.
    pub flywheel_toggle: Signal<bool>,
    /// Show 3D steric contact highlight markers toggle.
    pub contacts_toggle: Signal<bool>,
    /// Default guide-rail X-ray opacity slider (`0.0..=0.65`).
    pub guide_alpha: Signal<f32>,
    /// Scroll controller for the modal body.
    pub scroll: ScrollController,
}

impl PrefsDialogState {
    /// Initializes draft controls from a [`UserPreferences`] snapshot.
    #[must_use]
    pub fn from_prefs(prefs: UserPreferences) -> Self {
        let prefs = prefs.sanitized();
        Self {
            open: Signal::new(false),
            dark_toggle: Signal::new(prefs.dark_mode),
            material_select: SelectState::new(Some(prefs.default_material_idx)),
            speed_select: SelectState::new(Some(prefs.default_speed_idx)),
            color_select: SelectState::new(Some(prefs.default_color_mode as usize)),
            flywheel_toggle: Signal::new(prefs.show_flywheel),
            contacts_toggle: Signal::new(prefs.show_contacts),
            guide_alpha: Signal::new(prefs.guide_alpha),
            scroll: ScrollController::new(0.0, 0.0),
        }
    }

    /// Synchronizes draft controls to match `prefs`.
    pub fn sync_from(&self, prefs: UserPreferences) {
        let prefs = prefs.sanitized();
        self.dark_toggle.set(prefs.dark_mode);
        self.material_select
            .selected_signal()
            .set(Some(prefs.default_material_idx));
        self.speed_select
            .selected_signal()
            .set(Some(prefs.default_speed_idx));
        self.color_select
            .selected_signal()
            .set(Some(prefs.default_color_mode as usize));
        self.flywheel_toggle.set(prefs.show_flywheel);
        self.contacts_toggle.set(prefs.show_contacts);
        self.guide_alpha.set(prefs.guide_alpha);
    }

    /// Reads the current draft [`UserPreferences`] from the modal controls.
    #[must_use]
    pub fn read_draft(&self) -> UserPreferences {
        UserPreferences {
            dark_mode: self.dark_toggle.get_untracked(),
            default_material_idx: self
                .material_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
            default_color_mode: crate::renderer::ColorMode::from_index(
                self.color_select
                    .selected_signal()
                    .get_untracked()
                    .unwrap_or(0),
            ),
            default_speed_idx: self
                .speed_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(1),
            guide_alpha: self.guide_alpha.get_untracked(),
            show_flywheel: self.flywheel_toggle.get_untracked(),
            show_contacts: self.contacts_toggle.get_untracked(),
        }
        .sanitized()
    }
}

/// Builds the Preferences modal overlay when `prefs_ui.open` is `true`.
pub fn build_preferences_modal(
    prefs_ui: &PrefsDialogState,
    on_cancel: std::rc::Rc<dyn Fn()>,
    on_save: std::rc::Rc<dyn Fn()>,
) -> Option<View> {
    if !prefs_ui.open.get() {
        return None;
    }

    let prefs_for_content = prefs_ui.clone();
    let cancel_for_modal = std::rc::Rc::clone(&on_cancel);
    let modal = Modal::new(&prefs_ui.open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(move || cancel_for_modal())
        .content(move || {
            build_preferences_shell(
                &prefs_for_content,
                std::rc::Rc::clone(&on_cancel),
                std::rc::Rc::clone(&on_save),
            )
        })
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for the Preferences modal (exposed for headless layout tests).
pub fn build_preferences_shell(
    prefs_ui: &PrefsDialogState,
    on_cancel: std::rc::Rc<dyn Fn()>,
    on_save: std::rc::Rc<dyn Fn()>,
) -> View {
    let storage_hint = UserPreferences::storage_location_hint();
    let cur_alpha = prefs_ui.guide_alpha.get();

    let body = with_control_size(ControlSize::Small, || {
        let appearance_rows = vstack([
            section_heading("APPEARANCE & SIMULATION"),
            toggle_row("Dark appearance", &prefs_ui.dark_toggle),
            select_row(
                "Default physical scale",
                MATERIAL_OPTIONS,
                &prefs_ui.material_select,
                "prefs-material-select",
            ),
            select_row(
                "Default playback speed",
                SPEED_OPTIONS,
                &prefs_ui.speed_select,
                "prefs-speed-select",
            ),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let viewport_rows = vstack([
            section_heading("3D VIEWPORT & OVERLAYS"),
            select_row(
                "Default shading mode",
                COLOR_OPTIONS,
                &prefs_ui.color_select,
                "prefs-color-select",
            ),
            toggle_row(
                "Show 3D flywheel & camshaft drive",
                &prefs_ui.flywheel_toggle,
            ),
            toggle_row("Show steric contact markers", &prefs_ui.contacts_toggle),
            hstack([
                label("Default guide-rail X-ray").body().build(),
                spacer().into(),
                label(format!("{:.0}%", cur_alpha * 100.0))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            slider(&prefs_ui.guide_alpha)
                .key("prefs-guide-alpha-slider")
                .range(0.0, 0.65)
                .build()
                .with_style(|s| s.min_height(20.0)),
            label(format!("Saved to {storage_hint}"))
                .caption()
                .secondary()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let content = vstack([appearance_rows, divider().build(), viewport_rows])
            .gap(Space::Md)
            .build()
            .with_style(|s| s.padding_right(Space::Md))
            .fill_width();

        scroll_view(content)
            .controller(&prefs_ui.scroll)
            .key_prefix("steric-prefs-scroll")
            .fill()
            .build()
    });

    let reset_btn = button("Reset Defaults")
        .variant(ButtonVariant::Ghost)
        .on_click(clone!([prefs_ui], move || {
            prefs_ui.sync_from(UserPreferences::default());
        }))
        .build()
        .key("prefs-reset-btn");

    dialog_shell("Preferences", body)
        .subtitle("Configure default appearance, physical scale, 3D overlays, and playback.")
        .body_padding(Space::Md)
        .size(560.0, 520.0)
        .footer_leading(reset_btn)
        .cancel_label("Cancel")
        .confirm_label("Save")
        .on_cancel(move || on_cancel())
        .on_confirm(move || on_save())
        .build()
}

fn section_heading(text: &str) -> View {
    label(text).caption().secondary().build()
}

fn toggle_row(caption: &str, sig: &Signal<bool>) -> View {
    hstack([
        label(caption)
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        toggle(sig, "").build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn select_row(caption: &str, options: &[&str], sel: &SelectState, key: &'static str) -> View {
    hstack([
        label(caption)
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        select_with_state(options, sel)
            .build()
            .with_style(|s| s.width(210.0))
            .key(key),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}
