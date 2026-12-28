//! Persistent user preferences for `steric-app`.
//!
//! Stored as JSON in the platform's standard application configuration directory
//! (`~/Library/Application Support/steric/preferences.json` on macOS,
//! `$XDG_CONFIG_HOME/steric/preferences.json` on Linux,
//! `%APPDATA%\steric\preferences.json` on Windows) and kept in memory on `wasm32`.

use serde::{Deserialize, Serialize};

use crate::renderer::ColorMode;

/// Selected UI theme family persisted in user preferences.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    /// Unified Lattice optical-bench theme (Light, Dark, and High Contrast).
    #[default]
    Lattice,
    /// One of `lumina-ui`'s built-in theme families or canonical theme slugs.
    Builtin(String),
    /// External `.theme.toml` or `.theme.json` file loaded from disk.
    CustomFile(String),
}

impl ThemeChoice {
    /// Built-in theme families offered in the Preferences Theme dropdown:
    /// `(canonical_id, display_label, supports_dark_mode)`.
    pub const BUILTIN_PRESETS: &'static [(&'static str, &'static str, bool)] = &[
        ("frosted_obsidian", "Frosted & Obsidian", true),
        ("glass", "Measured Glass", true),
        ("win11", "Windows 11", true),
        ("breeze", "Breeze", true),
        ("adwaita", "Adwaita", true),
        ("high_contrast", "High Contrast", true),
        ("ember", "Ember", false),
        ("solstice", "Solstice", false),
        ("aqua", "Aqua", false),
        ("aqua_graphite", "Aqua Graphite", false),
        ("vista", "Vista", false),
        ("default", "Lumina Default", false),
    ];

    /// Dropdown labels in exact index order (index `0` = Lattice, last = Custom Theme File).
    pub const SELECTOR_LABELS: &'static [&'static str] = &[
        "Lattice (Default)",
        "Frosted & Obsidian",
        "Measured Glass",
        "Windows 11",
        "Breeze",
        "Adwaita",
        "High Contrast",
        "Ember",
        "Solstice",
        "Aqua",
        "Aqua Graphite",
        "Vista",
        "Lumina Default",
        "Custom Theme File",
    ];

    /// Dropdown index corresponding to [`ThemeChoice::CustomFile`].
    pub const CUSTOM_FILE_INDEX: usize = Self::BUILTIN_PRESETS.len() + 1;

    /// Returns `true` when this theme family provides paired light and dark variants.
    #[must_use]
    pub fn supports_dark_mode(&self) -> bool {
        match self {
            Self::Lattice => true,
            Self::Builtin(id) => {
                let norm = id.trim().to_ascii_lowercase();
                matches!(
                    norm.as_str(),
                    "frosted_obsidian" | "glass" | "win11" | "breeze" | "adwaita" | "high_contrast"
                )
            }
            Self::CustomFile(_) => false,
        }
    }

    /// Returns the dropdown index corresponding to this choice.
    #[must_use]
    pub fn to_index(&self) -> usize {
        match self {
            Self::Lattice => 0,
            Self::Builtin(id) => Self::BUILTIN_PRESETS
                .iter()
                .position(|&(slug, _, _)| slug.eq_ignore_ascii_case(id.trim()))
                .map_or(0, |i| i + 1),
            Self::CustomFile(_) => Self::CUSTOM_FILE_INDEX,
        }
    }

    /// Reconstructs a [`ThemeChoice`] from a dropdown index and custom file path.
    #[must_use]
    pub fn from_index(idx: usize, custom_path: &str) -> Self {
        if idx == 0 {
            Self::Lattice
        } else if idx == Self::CUSTOM_FILE_INDEX {
            Self::CustomFile(custom_path.trim().to_owned())
        } else if let Some(&(slug, _, _)) = Self::BUILTIN_PRESETS.get(idx - 1) {
            Self::Builtin(slug.to_owned())
        } else {
            Self::Lattice
        }
    }

    /// Returns the custom theme file path when [`Self::CustomFile`] is active.
    #[must_use]
    pub fn custom_file_path(&self) -> Option<&str> {
        match self {
            Self::CustomFile(path) => Some(path.as_str()),
            _ => None,
        }
    }
}

/// User-configurable workbench defaults persisted across sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPreferences {
    /// Selected UI theme family (Lattice, a `lumina-ui` built-in, or a custom theme file).
    pub theme: ThemeChoice,
    /// Optional custom accent color override as an uppercase `#RRGGBB` hex string (`None` = theme default).
    pub accent_color: Option<String>,
    /// Dark (`true`) vs. light (`false`) appearance for light/dark theme families.
    pub dark_mode: bool,
    /// Default physical material scale (`0` = Diamond nm, `1` = Silicon MEMS µm, `2` = Polymer mm).
    pub default_material_idx: usize,
    /// Default 3D viewport shading mode (`Logic`, `Phase`, `Stress`, `Heat`).
    pub default_color_mode: ColorMode,
    /// Default simulation speed (`0` = Slow, `1` = 1×, `2` = Fast).
    pub default_speed_idx: usize,
    /// Default guide-rail X-ray opacity (`0.0..=0.65`).
    pub guide_alpha: f32,
    /// Whether the 3D resonant flywheel & eccentric camshaft drive assembly is visible.
    pub show_flywheel: bool,
    /// Whether active steric contact highlight markers are drawn.
    pub show_contacts: bool,
}

impl Default for UserPreferences {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::Lattice,
            accent_color: None,
            dark_mode: true,
            default_material_idx: 0,
            default_color_mode: ColorMode::Logic,
            default_speed_idx: 1,
            guide_alpha: 0.22,
            show_flywheel: true,
            show_contacts: true,
        }
    }
}

impl UserPreferences {
    /// Clamps out-of-range numeric fields and canonicalizes theme/accent values after deserialization.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.theme = match self.theme {
            ThemeChoice::Lattice => ThemeChoice::Lattice,
            ThemeChoice::Builtin(slug) => {
                let trimmed = slug.trim();
                if trimmed.is_empty() {
                    ThemeChoice::Lattice
                } else {
                    ThemeChoice::Builtin(trimmed.to_owned())
                }
            }
            ThemeChoice::CustomFile(path) => ThemeChoice::CustomFile(path.trim().to_owned()),
        };
        self.accent_color = self
            .accent_color
            .as_deref()
            .and_then(crate::theme::parse_hex_color)
            .map(crate::theme::format_hex_color);
        self.default_material_idx = self.default_material_idx.min(2);
        self.default_speed_idx = self.default_speed_idx.min(2);
        self.guide_alpha = if self.guide_alpha.is_finite() {
            self.guide_alpha.clamp(0.0, 0.65)
        } else {
            0.22
        };
        self
    }

    /// Parses preferences JSON, falling back to defaults on malformed input.
    #[cfg(any(not(target_arch = "wasm32"), test))]
    #[must_use]
    pub fn from_json_str(text: &str) -> Self {
        serde_json::from_str::<Self>(text)
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    /// Serializes preferences to pretty JSON.
    #[cfg(any(not(target_arch = "wasm32"), test))]
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.clone().sanitized())
    }

    /// Loads persisted preferences from disk (returns defaults if absent or unreadable).
    #[must_use]
    pub fn load() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = preferences_path()
                && let Ok(text) = std::fs::read_to_string(path)
            {
                return Self::from_json_str(&text);
            }
            Self::default()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::default()
        }
    }

    /// Persists preferences to disk (best-effort; returns a plain-language error on failure).
    pub fn save(&self) -> Result<(), String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(path) = preferences_path() else {
                return Err("Could not determine the user configuration directory.".to_owned());
            };
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create preferences folder: {e}"))?;
            }
            let json = self
                .to_json_pretty()
                .map_err(|e| format!("Failed to serialize preferences: {e}"))?;
            std::fs::write(&path, json)
                .map_err(|e| format!("Failed to save preferences to '{}': {e}", path.display()))?;
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self;
            Ok(())
        }
    }

    /// Human-readable storage location hint for the Preferences dialog.
    #[must_use]
    pub fn storage_location_hint() -> String {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = preferences_path() {
                if let Some(home) = std::env::var_os("HOME") {
                    let home_path = std::path::PathBuf::from(home);
                    if let Ok(rel) = path.strip_prefix(&home_path) {
                        return format!("~/{}", rel.display());
                    }
                }
                return path.display().to_string();
            }
            "Session only".to_owned()
        }
        #[cfg(target_arch = "wasm32")]
        {
            "Session only in web browser".to_owned()
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn preferences_path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("steric")
                .join("preferences.json")
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA").map(|appdata| {
            std::path::PathBuf::from(appdata)
                .join("steric")
                .join("preferences.json")
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Some(
                std::path::PathBuf::from(xdg)
                    .join("steric")
                    .join("preferences.json"),
            );
        }
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join(".config")
                .join("steric")
                .join("preferences.json")
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn preferences_round_trip_and_clamp() {
        let prefs = UserPreferences {
            theme: ThemeChoice::Builtin("breeze".to_owned()),
            accent_color: Some("#3b82f6".to_owned()),
            dark_mode: false,
            default_material_idx: 9,
            default_color_mode: ColorMode::Stress,
            default_speed_idx: 2,
            guide_alpha: 1.5,
            show_flywheel: false,
            show_contacts: false,
        };
        let json = prefs.to_json_pretty().expect("serialize");
        let parsed = UserPreferences::from_json_str(&json);
        assert_eq!(parsed.theme, ThemeChoice::Builtin("breeze".to_owned()));
        assert_eq!(parsed.accent_color.as_deref(), Some("#3B82F6"));
        assert!(!parsed.dark_mode);
        assert_eq!(parsed.default_material_idx, 2);
        assert_eq!(parsed.default_color_mode, ColorMode::Stress);
        assert_eq!(parsed.default_speed_idx, 2);
        assert!((parsed.guide_alpha - 0.65).abs() < 1e-6);
        assert!(!parsed.show_flywheel);
        assert!(!parsed.show_contacts);
    }

    #[test]
    fn preferences_partial_and_invalid_json_use_defaults() {
        let partial = UserPreferences::from_json_str(
            r#"{"show_flywheel": false, "accent_color": "not-a-color"}"#,
        );
        assert_eq!(partial.theme, ThemeChoice::Lattice);
        assert!(partial.accent_color.is_none());
        assert!(partial.dark_mode);
        assert!(!partial.show_flywheel);
        assert!(partial.show_contacts);

        let broken = UserPreferences::from_json_str("{broken");
        assert_eq!(broken, UserPreferences::default());
    }

    #[test]
    fn theme_choice_index_round_trips_all_entries() {
        for idx in 0..ThemeChoice::SELECTOR_LABELS.len() {
            let choice = ThemeChoice::from_index(idx, "/tmp/my.theme.toml");
            assert_eq!(choice.to_index(), idx);
        }
        assert!(ThemeChoice::Lattice.supports_dark_mode());
        assert!(ThemeChoice::Builtin("glass".to_owned()).supports_dark_mode());
        assert!(!ThemeChoice::Builtin("ember".to_owned()).supports_dark_mode());
        assert!(!ThemeChoice::CustomFile("/tmp/a.toml".to_owned()).supports_dark_mode());
    }
}
