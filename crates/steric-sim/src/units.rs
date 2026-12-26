//! SI unit conversions and reduced-unit scaling for `steric-sim`.
//!
//! Public APIs, PDK parameters, and UI telemetry use explicit SI units (`m`, `kg`, `s`, `J`, `N`,
//! `K`, `Hz`). Inside the solver and 3D renderer, all state variables are normalized by a
//! [`UnitScale`] `(length_m, mass_kg, time_s)` so displacements, masses, stiffnesses, and energies
//! remain near `O(1)` across both nanometer diamondoid and millimeter 3D-printed regimes.

use serde::{Deserialize, Serialize};

/// Boltzmann constant in joules per kelvin (exact 2019 SI definition).
pub const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;

/// Characteristic base scales `(L0, M0, T0)` mapping between SI and dimensionless reduced units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitScale {
    /// Characteristic stroke length `L0` in meters.
    pub length_m: f64,
    /// Characteristic reference rod mass `M0` in kilograms.
    pub mass_kg: f64,
    /// Characteristic mechanical time scale `T0` in seconds.
    pub time_s: f64,
}

impl UnitScale {
    /// Drexler-scale diamondoid preset (`L0 = 0.4 nm`, `M0 = 3.5e-23 kg`, `T0 = 1.0 ps`).
    #[must_use]
    pub const fn diamond_nm() -> Self {
        Self {
            length_m: 4.0e-10,
            mass_kg: 3.5e-23,
            time_s: 1.0e-12,
        }
    }

    /// Macro 3D-printed polymer preset (`L0 = 3.0 mm`, `M0 = 3.4e-4 kg`, `T0 = 1.0 ms`).
    #[must_use]
    pub const fn polymer_mm() -> Self {
        Self {
            length_m: 3.0e-3,
            mass_kg: 3.4e-4,
            time_s: 1.0e-3,
        }
    }

    /// Monolithic SOI silicon MEMS flexure preset (`L0 = 2.0 um`, `M0 = 1.0e-12 kg`, `T0 = 1.0 us`).
    ///
    /// Derived SI scales: `V0 = 2.0 m/s`, `F0 = 2.0 uN`, `E0 = 4.0 pJ`, `K0 = 1.0 N/m`,
    /// `G0 = 1.0e-6 kg/s` (MHz electrostatic comb-drive resonant regime).
    #[must_use]
    pub const fn silicon_mems_um() -> Self {
        Self {
            length_m: 2.0e-6,
            mass_kg: 1.0e-12,
            time_s: 1.0e-6,
        }
    }

    /// Derived velocity unit `V0 = L0 / T0` in `m/s`.
    #[must_use]
    pub fn velocity_mps(self) -> f64 {
        self.length_m / self.time_s
    }

    /// Derived energy unit `E0 = M0 * L0^2 / T0^2` in joules.
    #[must_use]
    pub fn energy_j(self) -> f64 {
        self.mass_kg * self.length_m * self.length_m / (self.time_s * self.time_s)
    }

    /// Derived force unit `F0 = M0 * L0 / T0^2` in newtons.
    #[must_use]
    pub fn force_n(self) -> f64 {
        self.mass_kg * self.length_m / (self.time_s * self.time_s)
    }

    /// Derived stiffness unit `K0 = M0 / T0^2` in `N/m`.
    #[must_use]
    pub fn stiffness_npm(self) -> f64 {
        self.mass_kg / (self.time_s * self.time_s)
    }

    /// Derived viscous damping unit `G0 = M0 / T0` in `kg/s` (`N*s/m`).
    #[must_use]
    pub fn damping_kgps(self) -> f64 {
        self.mass_kg / self.time_s
    }

    /// Converts an SI length (meters) into reduced units.
    #[must_use]
    pub fn length_to_reduced(self, meters: f64) -> f64 {
        meters / self.length_m
    }

    /// Converts a reduced length into SI meters.
    #[must_use]
    pub fn length_to_si(self, reduced: f64) -> f64 {
        reduced * self.length_m
    }

    /// Converts an SI mass (kilograms) into reduced units.
    #[must_use]
    pub fn mass_to_reduced(self, kg: f64) -> f64 {
        kg / self.mass_kg
    }

    /// Converts an SI time (seconds) into reduced units.
    #[must_use]
    pub fn time_to_reduced(self, seconds: f64) -> f64 {
        seconds / self.time_s
    }

    /// Converts a reduced time into SI seconds.
    #[must_use]
    pub fn time_to_si(self, reduced: f64) -> f64 {
        reduced * self.time_s
    }

    /// Converts an SI energy (joules) into reduced units.
    #[must_use]
    pub fn energy_to_reduced(self, joules: f64) -> f64 {
        joules / self.energy_j()
    }

    /// Converts a reduced energy into SI joules.
    #[must_use]
    pub fn energy_to_si(self, reduced: f64) -> f64 {
        reduced * self.energy_j()
    }

    /// Converts an SI stiffness (`N/m`) into reduced units.
    #[must_use]
    pub fn stiffness_to_reduced(self, n_per_m: f64) -> f64 {
        n_per_m / self.stiffness_npm()
    }

    /// Converts an SI cubic anharmonic stiffness (`N/m^3`) into reduced `F0 / L0^3` units.
    #[must_use]
    pub fn cubic_stiffness_to_reduced(self, n_per_m3: f64) -> f64 {
        n_per_m3 * self.length_m * self.length_m / self.stiffness_npm()
    }

    /// Converts an SI viscous drag (`kg/s`) into reduced units.
    #[must_use]
    pub fn damping_to_reduced(self, kg_per_s: f64) -> f64 {
        kg_per_s / self.damping_kgps()
    }

    /// Converts a reduced force into SI newtons.
    #[must_use]
    pub fn force_to_si(self, reduced: f64) -> f64 {
        reduced * self.force_n()
    }

    /// Converts a reduced frequency (`1 / T0`) into SI hertz.
    #[must_use]
    pub fn freq_to_si(self, reduced_freq: f64) -> f64 {
        reduced_freq / self.time_s
    }

    /// Converts an SI frequency (Hz) into reduced cycles per `T0`.
    #[must_use]
    pub fn freq_to_reduced(self, hz: f64) -> f64 {
        hz * self.time_s
    }

    /// Thermal energy `k_B * T` expressed in reduced energy units.
    #[must_use]
    pub fn kt_reduced(self, temp_k: f64) -> f64 {
        (BOLTZMANN_J_PER_K * temp_k) / self.energy_j()
    }

    /// Converts reduced energy into multiples of `k_B * T` at `temp_k`.
    /// Returns `0.0` if `temp_k <= 0.0`.
    #[must_use]
    pub fn energy_in_kt(self, reduced_energy: f64, temp_k: f64) -> f64 {
        if temp_k <= 0.0 {
            return 0.0;
        }
        self.energy_to_si(reduced_energy) / (BOLTZMANN_J_PER_K * temp_k)
    }
}

/// Formats an SI length with engineering prefix (`nm`, `um`, `mm`, `m`).
#[must_use]
pub fn format_length_si(meters: f64) -> String {
    let a = meters.abs();
    if a < 1.0e-6 {
        format!("{:.3} nm", meters * 1.0e9)
    } else if a < 1.0e-3 {
        format!("{:.3} um", meters * 1.0e6)
    } else if a < 1.0 {
        format!("{:.3} mm", meters * 1.0e3)
    } else {
        format!("{meters:.3} m")
    }
}

/// Formats an SI force with engineering prefix (`pN`, `nN`, `uN`, `mN`, `N`).
#[must_use]
pub fn format_force_si(newtons: f64) -> String {
    let a = newtons.abs();
    if a < 1.0e-9 {
        format!("{:.2} pN", newtons * 1.0e12)
    } else if a < 1.0e-6 {
        format!("{:.2} nN", newtons * 1.0e9)
    } else if a < 1.0e-3 {
        format!("{:.2} uN", newtons * 1.0e6)
    } else if a < 1.0 {
        format!("{:.2} mN", newtons * 1.0e3)
    } else {
        format!("{newtons:.3} N")
    }
}

/// Formats an SI frequency with engineering prefix (`Hz`, `kHz`, `MHz`, `GHz`).
#[must_use]
pub fn format_freq_si(hz: f64) -> String {
    let a = hz.abs();
    if a >= 1.0e9 {
        format!("{:.2} GHz", hz * 1.0e-9)
    } else if a >= 1.0e6 {
        format!("{:.2} MHz", hz * 1.0e-6)
    } else if a >= 1.0e3 {
        format!("{:.2} kHz", hz * 1.0e-3)
    } else {
        format!("{hz:.2} Hz")
    }
}

/// Formats an SI energy with engineering prefix (`zJ`, `aJ`, `fJ`, `pJ`, `mJ`, `J`).
#[must_use]
pub fn format_energy_si(joules: f64) -> String {
    let a = joules.abs();
    if a < 1.0e-18 {
        format!("{:.2} zJ", joules * 1.0e21)
    } else if a < 1.0e-15 {
        format!("{:.2} aJ", joules * 1.0e18)
    } else if a < 1.0e-12 {
        format!("{:.2} fJ", joules * 1.0e15)
    } else if a < 1.0e-9 {
        format!("{:.2} pJ", joules * 1.0e12)
    } else if a < 1.0e-3 {
        format!("{:.2} uJ", joules * 1.0e6)
    } else if a < 1.0 {
        format!("{:.3} mJ", joules * 1.0e3)
    } else {
        format!("{joules:.4} J")
    }
}
