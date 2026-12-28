//! Unified schema-v1 `.steric` project bundles supporting both portable single-file `.steric`
//! JSON archives and git-diffable `.steric/` directory bundles.
//!
//! Round-trips the active [`CircuitSpec`], optional Verilog / Pendulum ASM / Janus source code,
//! optional [`CalibratedMaterial`] profile, viewport camera pose & bookmarks, isolation/overlay
//! state, pinned Signal Analyzer channels, and cached adiabatic/thermal sweeps.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use steric_sim::{AdiabaticPoint, CalibratedMaterial, CircuitSpec, ThermalPoint};
use thiserror::Error;

/// Current `.steric` project bundle schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Errors returned while loading, saving, or packing `.steric` project bundles.
#[derive(Debug, Error)]
pub enum ProjectError {
    /// Underlying filesystem I/O failure.
    #[error("project I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or deserialization failure.
    #[error("project JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Unsupported project schema version.
    #[error(
        "unsupported .steric project schema version {found} (max supported: {PROJECT_SCHEMA_VERSION})"
    )]
    UnsupportedVersion {
        /// Version found in the bundle manifest.
        found: u32,
    },
    /// Required file missing from a directory bundle.
    #[error("missing required file '{0}' in .steric directory bundle")]
    MissingBundleFile(String),
}

/// Source language attached to a `.steric` project when synthesized from HDL or reversible code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectSourceKind {
    /// Synthesizable Verilog RTL (`.v`).
    Verilog,
    /// Pendulum reversible assembly (`.pasm`).
    PendulumAsm,
    /// Structured reversible Janus source (`.janus`).
    Janus,
}

impl ProjectSourceKind {
    /// Canonical filename used inside git-diffable `.steric/` directory bundles.
    #[must_use]
    pub const fn bundle_filename(self) -> &'static str {
        match self {
            Self::Verilog => "source.v",
            Self::PendulumAsm => "source.pasm",
            Self::Janus => "source.janus",
        }
    }
}

/// Optional HDL or reversible source text stored alongside the compiled circuit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectSource {
    /// Language of `code`.
    pub kind: ProjectSourceKind,
    /// Raw source text.
    pub code: String,
}

/// Serializable named camera pose bookmark saved inside a `.steric` project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectCameraBookmark {
    /// User-visible bookmark name.
    pub name: String,
    /// Look-at target in stroke-grid coordinates.
    pub target: [f32; 3],
    /// Azimuth yaw angle in radians.
    pub yaw: f32,
    /// Elevation pitch angle in radians.
    pub pitch: f32,
    /// Orbit distance in stroke-grid units.
    pub distance: f32,
}

/// One annotated camera keyframe slide in a shareable WebGPU Story saved inside a `.steric` bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectStorySlide {
    /// Slide headline shown in the Storybook player.
    pub title: String,
    /// Explanatory annotation rendered beneath the 3D scene during playback.
    #[serde(default)]
    pub caption: String,
    /// Camera pose keyframe for this slide.
    pub camera: ProjectCameraBookmark,
    /// 3D color lens slug (`"logic"`, `"phase"`, `"stress"`, `"heat"`, `"jam_margin"`).
    #[serde(default = "default_color_mode")]
    pub color_mode: String,
    /// Assembly explosion factor (`0.0..=1.0`) for this slide.
    #[serde(default)]
    pub explode_factor: f32,
    /// Optional rod name to isolate + frame when this slide is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isolated_rod: Option<String>,
}

/// Restorable 3D camera pose and workbench UI state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectViewState {
    /// Active workflow mode slug (`"simulate"`, `"author"`, `"analyze"`, `"fab"`).
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Active 3D shading mode slug (`"logic"`, `"phase"`, `"stress"`, `"heat"`).
    #[serde(default = "default_color_mode")]
    pub color_mode: String,
    /// Active tier cutaway index (`0` = Both, `1` = Forward, `2` = Mirror).
    #[serde(default)]
    pub tier_cutaway: usize,
    /// Normalized Z-slice upper bound `[0.15, 1.0]`.
    #[serde(default = "default_one")]
    pub slice_z: f32,
    /// Guide-rail X-ray opacity `[0.0, 0.65]`.
    #[serde(default = "default_guide_alpha")]
    pub guide_alpha: f32,
    /// Exploded assembly factor `[0.0, 1.0]`.
    #[serde(default)]
    pub explode_factor: f32,
    /// Flat Z=0 build-plate preview toggle.
    #[serde(default)]
    pub build_plate_preview: bool,
    /// Flywheel & camshaft hardware overlay toggle.
    #[serde(default = "default_true")]
    pub show_flywheel: bool,
    /// Steric contact marker overlay toggle.
    #[serde(default = "default_true")]
    pub show_contacts: bool,
    /// Coupled 6-DOF Stewart hexapod input actuator enabled toggle.
    #[serde(default)]
    pub hexapod_enabled: bool,
    /// Optional saved camera pose (`target`, `yaw`, `pitch`, `distance`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<ProjectCameraBookmark>,
    /// Named user camera bookmarks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bookmarks: Vec<ProjectCameraBookmark>,
    /// Pinned rod names shown in the Multi-Rod Signal Analyzer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_rods: Vec<String>,
}

fn default_mode() -> String {
    "simulate".to_owned()
}

fn default_color_mode() -> String {
    "logic".to_owned()
}

const fn default_one() -> f32 {
    1.0
}

const fn default_guide_alpha() -> f32 {
    0.22
}

const fn default_true() -> bool {
    true
}

impl Default for ProjectViewState {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            color_mode: default_color_mode(),
            tier_cutaway: 0,
            slice_z: 1.0,
            guide_alpha: 0.22,
            explode_factor: 0.0,
            build_plate_preview: false,
            show_flywheel: true,
            show_contacts: true,
            hexapod_enabled: false,
            camera: None,
            bookmarks: Vec::new(),
            pinned_rods: Vec::new(),
        }
    }
}

/// Cached adiabatic & thermal sweeps stored with the project so teams see prior results instantly.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProjectSweepCache {
    /// Cached adiabatic dissipation sweep points.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adiabatic: Vec<AdiabaticPoint>,
    /// Cached Langevin thermal stability sweep points.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thermal: Vec<ThermalPoint>,
}

/// Unified schema-v1 `.steric` project bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StericProjectBundle {
    /// Schema version (must equal [`PROJECT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable project display name.
    pub name: String,
    /// Active mechanical circuit specification.
    pub circuit: CircuitSpec,
    /// Optional HDL or reversible source code that produced `circuit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ProjectSource>,
    /// Optional calibrated material profile applied on top of `circuit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_material: Option<CalibratedMaterial>,
    /// Restorable 3D viewport, camera bookmarks, and Signal Analyzer pin state.
    #[serde(default)]
    pub view: ProjectViewState,
    /// Cached physics sweeps.
    #[serde(default)]
    pub sweeps: ProjectSweepCache,
    /// Shareable WebGPU Story slides (annotated camera keyframes + lens/explode states).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stories: Vec<ProjectStorySlide>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DirectoryManifest {
    schema_version: u32,
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_kind: Option<ProjectSourceKind>,
    #[serde(default)]
    has_material: bool,
    #[serde(default)]
    has_sweeps: bool,
}

impl StericProjectBundle {
    /// Constructs a new schema-v1 project bundle around `circuit`.
    #[must_use]
    pub fn new(name: impl Into<String>, circuit: CircuitSpec) -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: name.into(),
            circuit,
            source: None,
            calibrated_material: None,
            view: ProjectViewState::default(),
            sweeps: ProjectSweepCache::default(),
            stories: Vec::new(),
        }
    }

    /// Serializes this bundle to pretty-printed single-file `.steric` JSON.
    ///
    /// # Errors
    /// Returns [`ProjectError::Json`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, ProjectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses a single-file `.steric` JSON string and validates schema version compatibility.
    ///
    /// # Errors
    /// Returns [`ProjectError::Json`] or [`ProjectError::UnsupportedVersion`].
    pub fn from_json(raw: &str) -> Result<Self, ProjectError> {
        let bundle: Self = serde_json::from_str(raw)?;
        if bundle.schema_version > PROJECT_SCHEMA_VERSION {
            return Err(ProjectError::UnsupportedVersion {
                found: bundle.schema_version,
            });
        }
        Ok(bundle)
    }

    /// Loads a `.steric` project from either a single JSON file or a git-diffable `.steric/` directory.
    ///
    /// # Errors
    /// Returns [`ProjectError`] if files are missing, unreadable, invalid JSON, or unsupported schema.
    pub fn load_path(path: &Path) -> Result<Self, ProjectError> {
        if path.is_dir() {
            Self::load_directory(path)
        } else {
            let raw = fs::read_to_string(path)?;
            Self::from_json(&raw)
        }
    }

    /// Saves this project as a single `.steric` JSON file (or as a directory bundle if `path` is an
    /// existing directory).
    ///
    /// # Errors
    /// Returns [`ProjectError`] on I/O or serialization failure.
    pub fn save_path(&self, path: &Path) -> Result<(), ProjectError> {
        if path.is_dir() {
            self.save_directory(path)
        } else {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let json = self.to_json_pretty()?;
            fs::write(path, json)?;
            Ok(())
        }
    }

    /// Saves a git-diffable `.steric/` directory bundle (`manifest.json`, `circuit.json`,
    /// optional `source.*`, optional `material.json`, `view.json`, optional `sweeps.json`).
    ///
    /// # Errors
    /// Returns [`ProjectError`] on I/O or serialization failure.
    pub fn save_directory(&self, dir: &Path) -> Result<(), ProjectError> {
        fs::create_dir_all(dir)?;
        let manifest = DirectoryManifest {
            schema_version: self.schema_version,
            name: self.name.clone(),
            source_kind: self.source.as_ref().map(|s| s.kind),
            has_material: self.calibrated_material.is_some(),
            has_sweeps: !self.sweeps.adiabatic.is_empty() || !self.sweeps.thermal.is_empty(),
        };
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        fs::write(
            dir.join("circuit.json"),
            serde_json::to_string_pretty(&self.circuit)?,
        )?;
        fs::write(
            dir.join("view.json"),
            serde_json::to_string_pretty(&self.view)?,
        )?;
        if let Some(src) = &self.source {
            fs::write(dir.join(src.kind.bundle_filename()), &src.code)?;
        }
        if let Some(mat) = &self.calibrated_material {
            fs::write(
                dir.join("material.json"),
                serde_json::to_string_pretty(mat)?,
            )?;
        }
        if manifest.has_sweeps {
            fs::write(
                dir.join("sweeps.json"),
                serde_json::to_string_pretty(&self.sweeps)?,
            )?;
        }
        if !self.stories.is_empty() {
            fs::write(
                dir.join("stories.json"),
                serde_json::to_string_pretty(&self.stories)?,
            )?;
        }
        Ok(())
    }

    /// Loads a git-diffable `.steric/` directory bundle.
    ///
    /// # Errors
    /// Returns [`ProjectError`] if required bundle files are missing or invalid.
    pub fn load_directory(dir: &Path) -> Result<Self, ProjectError> {
        let manifest_path = dir.join("manifest.json");
        if !manifest_path.exists() {
            return Err(ProjectError::MissingBundleFile("manifest.json".to_owned()));
        }
        let manifest: DirectoryManifest =
            serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;
        if manifest.schema_version > PROJECT_SCHEMA_VERSION {
            return Err(ProjectError::UnsupportedVersion {
                found: manifest.schema_version,
            });
        }
        let circuit_path = dir.join("circuit.json");
        if !circuit_path.exists() {
            return Err(ProjectError::MissingBundleFile("circuit.json".to_owned()));
        }
        let circuit: CircuitSpec = serde_json::from_str(&fs::read_to_string(&circuit_path)?)?;
        let view = {
            let vp = dir.join("view.json");
            if vp.exists() {
                serde_json::from_str(&fs::read_to_string(vp)?)?
            } else {
                ProjectViewState::default()
            }
        };
        let source = if let Some(kind) = manifest.source_kind {
            let sp = dir.join(kind.bundle_filename());
            if sp.exists() {
                Some(ProjectSource {
                    kind,
                    code: fs::read_to_string(sp)?,
                })
            } else {
                None
            }
        } else {
            None
        };
        let calibrated_material = {
            let mp = dir.join("material.json");
            if mp.exists() {
                Some(serde_json::from_str(&fs::read_to_string(mp)?)?)
            } else {
                None
            }
        };
        let sweeps = {
            let swp = dir.join("sweeps.json");
            if swp.exists() {
                serde_json::from_str(&fs::read_to_string(swp)?)?
            } else {
                ProjectSweepCache::default()
            }
        };

        let stories = {
            let stp = dir.join("stories.json");
            if stp.exists() {
                serde_json::from_str(&fs::read_to_string(stp)?)?
            } else {
                Vec::new()
            }
        };

        Ok(Self {
            schema_version: manifest.schema_version,
            name: manifest.name,
            circuit,
            source,
            calibrated_material,
            view,
            sweeps,
            stories,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_sim::{MaterialPreset, PresetCircuit, build_preset_circuit};

    #[test]
    fn single_file_and_directory_project_round_trip() {
        let spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        let mut bundle = StericProjectBundle::new("Shift Register Study", spec);
        bundle.source = Some(ProjectSource {
            kind: ProjectSourceKind::Janus,
            code: "procedure main\n  r0 += r1\nend".to_owned(),
        });
        bundle.stories.push(ProjectStorySlide {
            title: "Clock Phase Overview".to_owned(),
            caption: "4-phase isometric view of interlocking rails.".to_owned(),
            camera: ProjectCameraBookmark {
                name: "Overview".to_owned(),
                target: [0.0, 0.0, 0.0],
                yaw: 0.7,
                pitch: 0.5,
                distance: 18.0,
            },
            color_mode: "phase".to_owned(),
            explode_factor: 0.35,
            isolated_rod: None,
        });
        bundle.view.mode = "analyze".to_owned();
        bundle.view.pinned_rods = vec!["in_0".to_owned(), "out_0".to_owned()];
        bundle.view.bookmarks.push(ProjectCameraBookmark {
            name: "Flywheel Close-up".to_owned(),
            target: [1.0, 2.0, 0.5],
            yaw: -0.7,
            pitch: 0.4,
            distance: 14.0,
        });

        // 1. Single-file JSON round-trip.
        let json = bundle.to_json_pretty().expect("serialize");
        let parsed = StericProjectBundle::from_json(&json).expect("deserialize");
        assert_eq!(parsed.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(parsed.name, "Shift Register Study");
        assert_eq!(parsed.circuit.rods.len(), bundle.circuit.rods.len());
        assert_eq!(parsed.view.bookmarks.len(), 1);
        assert_eq!(parsed.view.pinned_rods.len(), 2);

        // 2. Directory bundle round-trip.
        let tmp = std::env::temp_dir().join("steric_test_project_bundle_v1");
        let _ = fs::remove_dir_all(&tmp);
        bundle.save_directory(&tmp).expect("save dir");
        assert!(tmp.join("manifest.json").exists());
        assert!(tmp.join("circuit.json").exists());
        assert!(tmp.join("source.janus").exists());
        assert!(tmp.join("view.json").exists());

        let loaded = StericProjectBundle::load_path(&tmp).expect("load dir");
        assert_eq!(loaded.name, bundle.name);
        assert_eq!(loaded.source, bundle.source);
        assert_eq!(loaded.view, bundle.view);
        let _ = fs::remove_dir_all(&tmp);
    }
}
