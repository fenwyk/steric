//! `steric-sim`: Reduced-order nanomechanical & macro rod-logic physics engine.
//!
//! Models Drexler-style rectilinear rod logic (`PDK-0`) using SI-boundary / reduced-unit
//! BAOAB Langevin & Velocity-Verlet integration, smooth 2D steric interlock SDF potentials,
//! compliant multi-phase power-clocks, and exact First-Law energy accounting.

pub mod calibrate;
pub mod checkpoint;
pub mod clock;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hexapod;
pub mod jam_margin;
pub mod mechanisms;
pub mod mems_reliability;
pub mod model;
pub mod pdk0;
pub mod pdk1;
pub mod reversible;
pub mod solver;
pub mod steric;
pub mod sweep;
pub mod units;

pub use calibrate::{
    ARCHIVED_AIREBO_DRAG_CSV, ARCHIVED_AIREBO_PMF_CSV, ARCHIVED_AIREBO_RINGDOWN_CSV,
    ARCHIVED_EUTACTIC_PDK0_DELTA_JSON, ARCHIVED_POLYMER_INCLINE_CSV, AnharmonicPmfFit,
    CalibratedMaterial, CalibrationError, DIAMOND_100_AIREBO_DRAG_KGPS,
    DIAMOND_100_AIREBO_ONSET_STROKE, DIAMOND_100_AIREBO_PROVENANCE,
    DIAMOND_100_AIREBO_STIFFNESS_NPM, InclineFrictionFit, InclineSample, LammpsDeck,
    MacroFrictionFit, POLYMER_PLA_KINETIC_MU, POLYMER_PLA_PROVENANCE, POLYMER_PLA_SLEEVE_PRELOAD_N,
    POLYMER_PLA_STATIC_MU, PhononDragFit, STANDARD_GRAVITY_MPS2, StericPmfFit,
    calibrate_diamond_profile, calibrate_polymer_incline_profile, export_lammps_diamond_deck,
    fit_incline_friction, fit_macro_friction, fit_phonon_drag, fit_steric_pmf,
    fit_steric_pmf_anharmonic, parse_incline_csv, parse_two_col_csv, synthetic_diamond_lj_pmf,
};
pub use checkpoint::{
    EntropyScrubConfig, EntropyScrubTracker, ScrubGroup, ScrubReport, syndrome_landauer_kt,
};
pub use clock::{
    CamFollowerSpec, CamWedgeDiagnostic, ClockChannel, ClockDriveMode, ClockSchedule,
    ClockTopology, ClockTrainDiagnostics, ClockTrainPhysicsMode,
};
#[cfg(feature = "gpu")]
pub use gpu::{GpuRodRenderState, GpuSimError, GpuSimWorld, GpuWorldState, PHYSICS_WGSL};
pub use hexapod::{
    HexapodPhase, HexapodSnapshot, HexapodSpec, HexapodStrutPose, rod_actuator_lug_base,
    rod_actuator_lug_pos_and_tangent,
};
pub use jam_margin::{
    JamMarginPoint, JamMarginReport, JamMarginSweepConfig, JamVerdict, RodJamMargin,
    calibrate_from_maker_wizard, effective_sleeve_preload_n, normalize_spec_to_polymer_mm,
    run_jam_margin_sweep,
};
pub use mechanisms::{
    ArticulatedArmSpec, CustomVisualRigSpec, ExternalMechanismSpec, LinearValveSpec,
    MechanismSnapshot, RigAttachment, RigidVisualPrimitive, SortingRotorSpec, VisualShape,
    resolve_rod_by_name,
};
pub use mems_reliability::{
    CamWearReport, MemsCoating, MemsReliabilityReport, MemsVerdict, SILICON_110_YOUNGS_MODULUS_PA,
    SILICON_DRIE_FRACTURE_STRESS_PA, analyze_mems_reliability, format_duration_human,
};
pub use model::{
    Axis, CircuitSpec, ClockDriveSpec, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MotionKind,
    PortMetadata, Regime, RodRole, RodSpec,
};
pub use pdk0::{MaterialPreset, PresetCircuit, SILICON_MEMS_PROVENANCE, build_preset_circuit};
pub use pdk1::build_merkle_rotary_shift_register;
pub use reversible::{
    LANDAUER_LIMIT_KT, build_bennett_reversible_counter_step, build_reversible_fredkin_gate,
    build_reversible_pipelined_ring,
};
pub use solver::{
    ActiveContact, EnergyTelemetry, PokeHandle, PokeReadout, RodSnapshot, SimError, SimWorld,
    TraceFrame,
};
pub use steric::{StericContact, StericWallLaw, eval_steric_box, eval_steric_box_with_cubic};
pub use sweep::{
    AdiabaticPoint, ThermalPoint, adiabatic_sweep_to_csv, run_adiabatic_sweep, run_thermal_sweep,
    thermal_sweep_to_csv,
};
pub use units::{
    BOLTZMANN_J_PER_K, UnitScale, format_energy_si, format_force_si, format_freq_si,
    format_length_si,
};
