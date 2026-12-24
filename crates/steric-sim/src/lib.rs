//! `steric-sim`: Reduced-order nanomechanical & macro rod-logic physics engine.
//!
//! Models Drexler-style rectilinear rod logic (`PDK-0`) using SI-boundary / reduced-unit
//! BAOAB Langevin & Velocity-Verlet integration, smooth 2D steric interlock SDF potentials,
//! compliant multi-phase power-clocks, and exact First-Law energy accounting.

pub mod clock;
pub mod model;
pub mod pdk0;
pub mod solver;
pub mod steric;
pub mod sweep;
pub mod units;

pub use clock::{ClockChannel, ClockSchedule, ClockTopology};
pub use model::{
    Axis, CircuitSpec, ClockDriveSpec, DriveKind, GuideSpec, InterlockSpec, KnobSpec, Regime,
    RodRole, RodSpec,
};
pub use pdk0::{MaterialPreset, PresetCircuit, build_preset_circuit};
pub use solver::{ActiveContact, EnergyTelemetry, RodSnapshot, SimError, SimWorld, TraceFrame};
pub use sweep::{
    AdiabaticPoint, ThermalPoint, adiabatic_sweep_to_csv, run_adiabatic_sweep, run_thermal_sweep,
    thermal_sweep_to_csv,
};
pub use units::{
    BOLTZMANN_J_PER_K, UnitScale, format_energy_si, format_force_si, format_freq_si,
    format_length_si,
};
