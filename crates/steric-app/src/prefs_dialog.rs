//! Preferences modal built with `lumina-ui`'s `dialog_shell`, live theme/accent
//! preview, and cancel-safe snapshots.

use std::rc::Rc;

use lumina::{AlignItems, Color, Signal, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ColorSwatchState, ControlSize, ScrollController, SelectState, button,
    color_swatch, dialog_shell, scroll_view, select_with_state, slider, toggle, with_control_size,
};

use crate::preferences::{ThemeChoice, UserPreferences};
use crate::theme::{DEFAULT_ACCENT_COLOR, format_hex_color, parse_hex_color};

const MATERIAL_OPTIONS: &[&str] = &["Diamond (nm)", "Silicon MEMS (µm)", "Polymer (mm)"];
const SPEED_OPTIONS: &[&str] = &["Slow", "1×", "Fast"];
const COLOR_OPTIONS: &[&str] = &["Logic", "Phase", "Stress", "Heat", "Jam Margin"];

/// Action callbacks wired into the Preferences modal.
#[derive(Clone)]
pub struct PrefsDialogCallbacks {
    /// Applies the current draft theme, polarity, and accent live while editing.
    pub on_preview: Rc<dyn Fn()>,
    /// Opens a file picker to load a custom TOML or JSON Lumina theme.
    pub on_browse_theme: Rc<dyn Fn()>,
    /// Exports the currently active theme as a `.theme.toml` or `.theme.json` starter file.
    pub on_export_theme: Rc<dyn Fn()>,
    /// Cancels edits and restores the pre-open snapshot.
    pub on_cancel: Rc<dyn Fn()>,
    /// Commits edits and persists preferences to disk.
    pub on_save: Rc<dyn Fn()>,
}

/// Reactive draft controls owned by the Preferences modal.
#[derive(Clone)]
pub struct PrefsDialogState {
    /// Whether the Preferences modal is open.
    pub open: Signal<bool>,
    /// Selected UI theme family dropdown.
    pub theme_select: SelectState,
    /// Custom theme file path (or session filename on web).
    pub custom_theme_path: Signal<String>,
    /// Optional in-memory custom theme `(filename_or_path, raw_text)` loaded via file picker.
    pub custom_theme_source: Signal<Option<(String, String)>>,
    /// Plain-language inline error when a custom theme file fails to load.
    pub theme_error: Signal<Option<String>>,
    /// Dark appearance draft toggle.
    pub dark_toggle: Signal<bool>,
    /// Whether a custom accent color override is active.
    pub accent_enabled: Signal<bool>,
    /// Interactive accent color swatch state.
    pub accent_swatch: ColorSwatchState,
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
        let seed_accent = prefs
            .accent_color
            .as_deref()
            .and_then(parse_hex_color)
            .unwrap_or(DEFAULT_ACCENT_COLOR);
        Self {
            open: Signal::new(false),
            theme_select: SelectState::new(Some(prefs.theme.to_index())),
            custom_theme_path: Signal::new(prefs.theme.custom_file_path().unwrap_or("").to_owned()),
            custom_theme_source: Signal::new(None),
            theme_error: Signal::new(None),
            dark_toggle: Signal::new(prefs.dark_mode),
            accent_enabled: Signal::new(prefs.accent_color.is_some()),
            accent_swatch: ColorSwatchState::new(seed_accent),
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
    pub fn sync_from(&self, prefs: &UserPreferences) {
        let prefs = prefs.clone().sanitized();
        self.theme_select
            .selected_signal()
            .set(Some(prefs.theme.to_index()));
        self.custom_theme_path
            .set(prefs.theme.custom_file_path().unwrap_or("").to_owned());
        self.dark_toggle.set(prefs.dark_mode);
        self.accent_enabled.set(prefs.accent_color.is_some());
        let seed_accent = prefs
            .accent_color
            .as_deref()
            .and_then(parse_hex_color)
            .unwrap_or(DEFAULT_ACCENT_COLOR);
        self.accent_swatch.seed(seed_accent);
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
        let theme_idx = self
            .theme_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        let custom_path = self.custom_theme_path.get_untracked();
        let theme = ThemeChoice::from_index(theme_idx, &custom_path);
        let accent_color = if self.accent_enabled.get_untracked() {
            Some(format_hex_color(self.accent_swatch.color()))
        } else {
            None
        };
        UserPreferences {
            theme,
            accent_color,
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
    callbacks: PrefsDialogCallbacks,
) -> Option<View> {
    if !prefs_ui.open.get() {
        return None;
    }

    let prefs_for_content = prefs_ui.clone();
    let cancel_for_modal = Rc::clone(&callbacks.on_cancel);
    let modal = Modal::new(&prefs_ui.open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(move || cancel_for_modal())
        .content(move || build_preferences_shell(&prefs_for_content, callbacks.clone()))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for the Preferences modal (exposed for headless layout tests).
pub fn build_preferences_shell(
    prefs_ui: &PrefsDialogState,
    callbacks: PrefsDialogCallbacks,
) -> View {
    let storage_hint = UserPreferences::storage_location_hint();
    let cur_alpha = prefs_ui.guide_alpha.get();
    let theme_idx = prefs_ui.theme_select.selected_signal().get().unwrap_or(0);
    let custom_path = prefs_ui.custom_theme_path.get();
    let active_choice = ThemeChoice::from_index(theme_idx, &custom_path);
    let is_custom_file = matches!(active_choice, ThemeChoice::CustomFile(_));
    let supports_dark = active_choice.supports_dark_mode();
    let accent_on = prefs_ui.accent_enabled.get();
    let accent_hex = format_hex_color(prefs_ui.accent_swatch.hsv.get().to_color());
    let theme_error = prefs_ui.theme_error.get();
    let tc = ThemeContext::current_theme().colors().clone();

    let body = with_control_size(ControlSize::Small, || {
        let mut theme_items: Vec<View> = vec![
            section_heading("APPEARANCE & THEME"),
            hstack([
                label("Theme")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                select_with_state(ThemeChoice::SELECTOR_LABELS, &prefs_ui.theme_select)
                    .on_change(clone!([callbacks.on_preview => preview], move |_, _| {
                        preview();
                    }))
                    .build()
                    .with_style(|s| s.width(210.0))
                    .key("prefs-theme-select"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ];

        if is_custom_file {
            let file_label = if custom_path.trim().is_empty() {
                "No theme file selected".to_owned()
            } else {
                short_display_path(&custom_path)
            };
            theme_items.push(
                hstack([
                    label("Theme file")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    label(file_label)
                        .caption()
                        .monospace()
                        .secondary()
                        .build()
                        .with_style(|s| s.max_width(140.0)),
                    button("Browse…")
                        .variant(ButtonVariant::Secondary)
                        .on_click(clone!([callbacks.on_browse_theme => browse], move || {
                            browse();
                        }))
                        .build()
                        .key("prefs-browse-theme-btn"),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            if let Some(err) = theme_error {
                theme_items.push(label(err).caption().color(tc.error).wrap().build());
            } else {
                theme_items.push(
                    label("Load any Lumina TOML or JSON theme file to restyle the workbench.")
                        .caption()
                        .secondary()
                        .wrap()
                        .build(),
                );
            }
        } else if let Some(err) = theme_error {
            theme_items.push(label(err).caption().color(tc.error).wrap().build());
        }

        if supports_dark {
            theme_items.push(
                hstack([
                    label("Dark appearance")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&prefs_ui.dark_toggle, "")
                        .on_change(clone!([callbacks.on_preview => preview], move |_| {
                            preview();
                        }))
                        .build()
                        .key("prefs-dark-toggle"),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        } else {
            theme_items.push(
                label("This theme uses a fixed color polarity.")
                    .caption()
                    .secondary()
                    .build(),
            );
        }

        theme_items.push(
            hstack([
                label("Custom accent color")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&prefs_ui.accent_enabled, "")
                    .on_change(clone!([callbacks.on_preview => preview], move |_| {
                        preview();
                    }))
                    .build()
                    .key("prefs-accent-toggle"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        if accent_on {
            theme_items.push(
                hstack([
                    label("Accent color")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    color_swatch(&prefs_ui.accent_swatch)
                        .show_alpha(false)
                        .label("Accent Color")
                        .key("prefs-accent-swatch")
                        .on_change(clone!([callbacks.on_preview => preview], move |_c: Color| {
                            preview();
                        }))
                        .build(),
                    label(accent_hex)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }

        theme_items.push(
            hstack([
                label("Starter theme template")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                button("Export Current Theme…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([callbacks.on_export_theme => export], move || {
                        export();
                    }))
                    .build()
                    .key("prefs-export-theme-btn"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        let appearance_rows = vstack(theme_items).gap(Space::Sm).build().fill_width();

        let simulation_rows = vstack([
            section_heading("SIMULATION DEFAULTS"),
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

        let content = vstack([
            appearance_rows,
            divider().build(),
            simulation_rows,
            divider().build(),
            viewport_rows,
        ])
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
        .on_click(clone!(
            [prefs_ui, callbacks.on_preview => preview],
            move || {
                prefs_ui.custom_theme_source.set(None);
                prefs_ui.theme_error.set(None);
                prefs_ui.sync_from(&UserPreferences::default());
                preview();
            }
        ))
        .build()
        .key("prefs-reset-btn");

    let on_cancel = callbacks.on_cancel;
    let on_save = callbacks.on_save;
    dialog_shell("Preferences", body)
        .subtitle("Configure theme, accent color, physical scale, 3D overlays, and playback.")
        .body_padding(Space::Md)
        .size(560.0, 560.0)
        .footer_leading(reset_btn)
        .cancel_label("Cancel")
        .confirm_label("Save")
        .on_cancel(move || on_cancel())
        .on_confirm(move || on_save())
        .build()
}

fn short_display_path(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| path.to_owned(), str::to_owned)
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
