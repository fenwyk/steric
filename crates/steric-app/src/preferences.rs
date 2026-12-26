//! Persistent user preferences for `steric-app`.
//!
//! Stored as JSON in the platform's standard application configuration directory
//! (`~/Library/Application Support/steric/preferences.json` on macOS,
//! `$XDG_CONFIG_HOME/steric/preferences.json` on Linux,
//! `%APPDATA%\steric\preferences.json` on Windows) and kept in memory on `wasm32`.

use serde::{Deserialize, Serialize};

use crate::renderer::ColorMode;

/// User-configurable workbench defaults persisted across sessions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPreferences {
    /// Dark (`true`) vs. light (`false`) Lattice appearance.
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
    /// Clamps out-of-range numeric fields after deserialization.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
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
    pub fn to_json_pretty(self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.sanitized())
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
        let partial = UserPreferences::from_json_str(r#"{"show_flywheel": false}"#);
        assert!(partial.dark_mode);
        assert!(!partial.show_flywheel);
        assert!(partial.show_contacts);

        let broken = UserPreferences::from_json_str("{broken");
        assert_eq!(broken, UserPreferences::default());
    }
}
