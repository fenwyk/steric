//! `PDK-0`: Drexler-style rectilinear sliding-rod standard circuits and material presets.
//!
//! Provides physically aligned 3D geometry (knobs sit at exact steric contact coordinates) for:
//! - [`PresetCircuit::AdiabaticInverter`] — single-stage reversible retractile inverter (`Y = !A`)
//! - [`PresetCircuit::NorGate`] — 2-input clocked NOR gate (`Y = !(A | B)`) with 3-segment output rod
//! - [`PresetCircuit::ShiftRegister4Bit`] — 16-stage 4-phase circulating shift register holding 4 bits

use serde::{Deserialize, Serialize};

use crate::clock::{ClockChannel, ClockSchedule, ClockTopology};
use crate::model::{
    Axis, CircuitSpec, ClockDriveSpec, DriveKind, GuideSpec, InterlockSpec, KnobSpec, Regime,
    RodRole, RodSpec,
};
use crate::units::{BOLTZMANN_J_PER_K, UnitScale};

/// Provenance summary for the `PDK-2` monolithic SOI silicon MEMS flexure regime.
pub const SILICON_MEMS_PROVENANCE: &str = "SOI <110> silicon DRIE folded-beam flexure (E=169 GPa, 2.0 um stroke, 1 pg shuttle, w=0.25 um, L=28 um, k_flex=0.12 N/m, 10 Pa squeeze-film Q=500, zero sliding friction)";

/// Built-in material / scale presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MaterialPreset {
    /// Nanoscale diamondoid rod logic at 300 K (`L0 = 0.4 nm`, `T0 = 1 ps`).
    DiamondNm,
    /// Monolithic SOI silicon MEMS flexure logic (`L0 = 2.0 um`, `T0 = 1 us`, MHz comb-drive).
    SiliconMemsUm,
    /// Macro 3D-printed PLA rod logic (`L0 = 3.0 mm`, `T0 = 1 ms`) with dry Coulomb friction.
    PolymerMm,
}

impl MaterialPreset {
    /// Human-readable UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DiamondNm => "Diamond (nm, 300 K)",
            Self::SiliconMemsUm => "Silicon MEMS (µm, SOI)",
            Self::PolymerMm => "Polymer (mm, PLA)",
        }
    }

    /// Corresponding [`UnitScale`].
    #[must_use]
    pub const fn unit_scale(self) -> UnitScale {
        match self {
            Self::DiamondNm => UnitScale::diamond_nm(),
            Self::SiliconMemsUm => UnitScale::silicon_mems_um(),
            Self::PolymerMm => UnitScale::polymer_mm(),
        }
    }

    /// Default [`Regime`] for this preset.
    #[must_use]
    pub const fn regime(self) -> Regime {
        match self {
            Self::DiamondNm => Regime::diamond_300k(),
            Self::SiliconMemsUm => Regime::silicon_mems(),
            Self::PolymerMm => Regime::polymer_pla(),
        }
    }

    /// Calibrated steric contact wall stiffness in SI `N/m`.
    #[must_use]
    pub const fn steric_stiffness_npm(self) -> f64 {
        match self {
            Self::DiamondNm => crate::calibrate::DIAMOND_100_AIREBO_STIFFNESS_NPM,
            Self::SiliconMemsUm => 60.0,
            Self::PolymerMm => 3_500.0,
        }
    }

    /// Human-readable calibration provenance metadata for this material preset.
    #[must_use]
    pub const fn calibration_provenance(self) -> &'static str {
        match self {
            Self::DiamondNm => crate::calibrate::DIAMOND_100_AIREBO_PROVENANCE,
            Self::SiliconMemsUm => SILICON_MEMS_PROVENANCE,
            Self::PolymerMm => crate::calibrate::POLYMER_PLA_PROVENANCE,
        }
    }
}

/// Built-in M1 demonstration and benchmark circuits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetCircuit {
    /// Reversible retractile inverter (`Y = !A`, zero detent, sub-kT capable).
    AdiabaticInverter,
    /// 2-input clocked NOR gate (`Y = !(A | B)`) with 3-segment elastic output rod.
    NorGate,
    /// 4-phase 16-stage circulating shift register holding 4 independent bits (`1011`).
    ShiftRegister4Bit,
}

impl PresetCircuit {
    /// All preset variants in display order.
    pub const ALL: [Self; 3] = [
        Self::ShiftRegister4Bit,
        Self::NorGate,
        Self::AdiabaticInverter,
    ];

    /// Human-readable UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AdiabaticInverter => "Adiabatic Inverter (NOT)",
            Self::NorGate => "2-Input NOR Gate",
            Self::ShiftRegister4Bit => "4-Phase 4-Bit Shift Register",
        }
    }
}

/// Builds a ready-to-simulate [`CircuitSpec`] for the requested preset and material.
#[must_use]
pub fn build_preset_circuit(preset: PresetCircuit, material: MaterialPreset) -> CircuitSpec {
    match preset {
        PresetCircuit::AdiabaticInverter => build_adiabatic_inverter(material, true, 60.0),
        PresetCircuit::NorGate => build_nor_gate(material, false, false, 60.0),
        PresetCircuit::ShiftRegister4Bit => {
            build_shift_register_4bit(material, [true, false, true, true], 200.0, 0.0)
        }
    }
}

/// Builds a reversible retractile inverter (`Y = !A`) with explicit input `input_a` and clock period.
#[must_use]
pub fn build_adiabatic_inverter(
    material: MaterialPreset,
    input_a: bool,
    period_reduced: f64,
) -> CircuitSpec {
    let scale = material.unit_scale();
    let regime = material.regime();
    let k0 = scale.stiffness_npm();

    let mut in_a = RodSpec::default_for_scale(
        "in_a",
        RodRole::Input,
        Axis::X,
        0,
        [-2.0, 0.0, 0.0],
        3.2,
        scale,
    );
    in_a.initial_q = if input_a { 1.0 } else { 0.0 };

    let out_y = RodSpec::default_for_scale(
        "out_y",
        RodRole::Output,
        Axis::Y,
        0,
        [0.0, -1.8, 0.52],
        3.6,
        scale,
    );

    // Visual clock comb bar moving in parallel beside out_y.
    let clk_bar = RodSpec::default_for_scale(
        "clk_drive",
        RodRole::ClockBar,
        Axis::Y,
        0,
        [1.15, -1.8, 0.52],
        3.6,
        scale,
    );

    let knobs = vec![
        // Input A lock knob: at q_a = 0 -> x = -1.0; at q_a = 1 -> x = 0.0 (directly under out_y).
        KnobSpec {
            rod: 0,
            local_offset: [1.0, 0.0, 0.26],
            size: [0.44, 0.44, 0.42],
        },
        // Output Y stop lug: at q_y = 0 -> y = -0.50; passes through y = 0.0 as q_y moves 0 -> 1.
        KnobSpec {
            rod: 1,
            local_offset: [0.0, 1.30, -0.26],
            size: [0.42, 0.44, 0.42],
        },
    ];

    let drives = vec![
        ClockDriveSpec {
            rod: 0,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::ConstantTarget,
            constant_target: if input_a { 1.0 } else { 0.0 },
            stiffness_npm: 80.0 * k0,
        },
        ClockDriveSpec {
            rod: 1,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::Bidirectional,
            constant_target: 0.0,
            stiffness_npm: 8.0 * k0,
        },
        ClockDriveSpec {
            rod: 2,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::Bidirectional,
            constant_target: 0.0,
            stiffness_npm: 60.0 * k0,
        },
    ];

    let interlocks = vec![InterlockSpec {
        rod_a: 0,
        seg_a: 0,
        rod_b: 1,
        seg_b: 0,
        a_range: [0.50, 1.45],
        b_range: [0.16, 1.35],
        bevel_radius: 0.05,
        stiffness_npm: 140.0 * k0,
        world_anchor: [0.0, 0.0, 0.26],
        pressure_angle_rad: 0.0,
    }];

    let guides = if material == MaterialPreset::SiliconMemsUm {
        Vec::new()
    } else {
        vec![
            GuideSpec {
                center: [-0.4, 0.0, -0.30],
                size: [4.2, 0.68, 0.16],
            },
            GuideSpec {
                center: [0.0, 0.0, 0.82],
                size: [0.68, 4.4, 0.16],
            },
        ]
    };

    CircuitSpec {
        name: "Adiabatic Inverter".to_owned(),
        description: "Single-stage reversible retractile rod-logic NOT gate (Y = !A).".to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, period_reduced),
        dt_reduced: 0.004,
        rods: vec![in_a, out_y, clk_bar],
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: crate::steric::StericWallLaw::Linear,
        io_metadata: vec![
            crate::model::PortMetadata::new("in_a", "Input A")
                .with_description("Retractile logic input rod"),
            crate::model::PortMetadata::new("out_y", "Output Y (!A)")
                .with_description("Inverted retractile output rod"),
        ],
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

/// Builds a 2-input clocked NOR gate (`Y = !(A | B)`) with a 3-segment elastic output rod.
#[must_use]
pub fn build_nor_gate(
    material: MaterialPreset,
    input_a: bool,
    input_b: bool,
    period_reduced: f64,
) -> CircuitSpec {
    let scale = material.unit_scale();
    let regime = material.regime();
    let k0 = scale.stiffness_npm();

    let mut in_a = RodSpec::default_for_scale(
        "in_a",
        RodRole::Input,
        Axis::X,
        0,
        [-2.2, -1.2, 0.0],
        3.4,
        scale,
    );
    in_a.initial_q = if input_a { 1.0 } else { 0.0 };

    let mut in_b = RodSpec::default_for_scale(
        "in_b",
        RodRole::Input,
        Axis::X,
        0,
        [-2.2, 1.2, 0.0],
        3.4,
        scale,
    );
    in_b.initial_q = if input_b { 1.0 } else { 0.0 };

    let mut out_y = RodSpec::default_for_scale(
        "out_y",
        RodRole::Output,
        Axis::Y,
        0,
        [0.0, -2.6, 0.52],
        5.4,
        scale,
    );
    out_y.segments = 3;
    out_y.axial_stiffness_npm = 120.0 * k0;

    let clk_bar = RodSpec::default_for_scale(
        "clk_drive",
        RodRole::ClockBar,
        Axis::Y,
        0,
        [1.25, -2.6, 0.52],
        5.4,
        scale,
    );

    let knobs = vec![
        // Input A lock knob at y = -1.2, x = -1.0 + q_a.
        KnobSpec {
            rod: 0,
            local_offset: [1.2, 0.0, 0.26],
            size: [0.44, 0.44, 0.42],
        },
        // Input B lock knob at y = +1.2, x = -1.0 + q_b.
        KnobSpec {
            rod: 1,
            local_offset: [1.2, 0.0, 0.26],
            size: [0.44, 0.44, 0.42],
        },
        // Output Y stop lug A at y = -1.70 + q_y (blocks against in_a at y = -1.2).
        KnobSpec {
            rod: 2,
            local_offset: [0.0, 0.90, -0.26],
            size: [0.42, 0.44, 0.42],
        },
        // Output Y stop lug B at y = +0.70 + q_y (blocks against in_b at y = +1.2).
        KnobSpec {
            rod: 2,
            local_offset: [0.0, 3.30, -0.26],
            size: [0.42, 0.44, 0.42],
        },
    ];

    let drives = vec![
        ClockDriveSpec {
            rod: 0,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::ConstantTarget,
            constant_target: if input_a { 1.0 } else { 0.0 },
            stiffness_npm: 80.0 * k0,
        },
        ClockDriveSpec {
            rod: 1,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::ConstantTarget,
            constant_target: if input_b { 1.0 } else { 0.0 },
            stiffness_npm: 80.0 * k0,
        },
        // Drive segment 0 of out_y; segment 1 & 2 transmit motion through axial elasticity.
        ClockDriveSpec {
            rod: 2,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::Bidirectional,
            constant_target: 0.0,
            stiffness_npm: 8.0 * k0,
        },
        ClockDriveSpec {
            rod: 3,
            segment: 0,
            phase: 0,
            channel: ClockChannel::Main,
            kind: DriveKind::Bidirectional,
            constant_target: 0.0,
            stiffness_npm: 60.0 * k0,
        },
    ];

    let interlocks = vec![
        InterlockSpec {
            rod_a: 0,
            seg_a: 0,
            rod_b: 2,
            seg_b: 0,
            a_range: [0.50, 1.45],
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 220.0 * k0,
            world_anchor: [0.0, -1.2, 0.26],
            pressure_angle_rad: 0.0,
        },
        InterlockSpec {
            rod_a: 1,
            seg_a: 0,
            rod_b: 2,
            seg_b: 2,
            a_range: [0.50, 1.45],
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 220.0 * k0,
            world_anchor: [0.0, 1.2, 0.26],
            pressure_angle_rad: 0.0,
        },
    ];

    let guides = if material == MaterialPreset::SiliconMemsUm {
        Vec::new()
    } else {
        vec![
            GuideSpec {
                center: [-0.5, -1.2, -0.30],
                size: [4.4, 0.64, 0.16],
            },
            GuideSpec {
                center: [-0.5, 1.2, -0.30],
                size: [4.4, 0.64, 0.16],
            },
            GuideSpec {
                center: [0.0, 0.1, 0.82],
                size: [0.68, 6.2, 0.16],
            },
        ]
    };

    CircuitSpec {
        name: "2-Input Clocked NOR".to_owned(),
        description:
            "Two orthogonal input locks gating a 3-segment elastic output rod (Y = !(A | B))."
                .to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, period_reduced),
        dt_reduced: 0.003,
        rods: vec![in_a, in_b, out_y, clk_bar],
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: crate::steric::StericWallLaw::Linear,
        io_metadata: vec![
            crate::model::PortMetadata::new("in_a", "Input A")
                .with_description("First orthogonal lock rod"),
            crate::model::PortMetadata::new("in_b", "Input B")
                .with_description("Second orthogonal lock rod"),
            crate::model::PortMetadata::new("out_y", "Output Y (!(A | B))")
                .with_description("3-segment elastic NOR output rod"),
        ],
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

/// Builds a 16-stage, 4-phase circulating shift register storing 4 independent bits `[b0, b1, b2, b3]`.
///
/// Stages `0..16` form a closed, non-self-intersecting 2-layer orthogonal loop (`z = 0.0` for X-rods,
/// `z = 0.52` for Y-rods) with active bistable detents and push/reset power-clock combs.
/// Each 4-stage cell shifts its bit by 1 full cell per clock cycle with double inversion every 2 stages.
#[must_use]
pub fn build_shift_register_4bit(
    material: MaterialPreset,
    initial_bits: [bool; 4],
    period_reduced: f64,
    pressure_angle_rad: f64,
) -> CircuitSpec {
    let scale = material.unit_scale();
    // Pipelined irreversible detents need moderate sleeve damping (zeta ~ 0.25) so rods settle
    // cleanly into the latched well instead of rebounding elastically back over the barrier.
    let regime = match material {
        MaterialPreset::DiamondNm => Regime::Nanoscale {
            temp_k: 300.0,
            drag_kgps: 0.35 * scale.damping_kgps(),
        },
        MaterialPreset::SiliconMemsUm => Regime::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 0.30 * scale.damping_kgps(),
            flexure_stiffness_npm: 0.12,
            flexure_rest_stroke: 0.5,
            flexure_beam_width_um: 0.25,
            flexure_beam_length_um: 28.0,
        },
        MaterialPreset::PolymerMm => material.regime(),
    };
    let k0 = scale.stiffness_npm();

    // Bistable detent barrier: ~45 kT in diamond-nm (exp(-45) thermal stability) and 0.15 E0
    // in silicon-mems / polymer-mm, easily overcome by push/reset combs and cleanly caught by damping.
    let detent_barrier_j = match material {
        MaterialPreset::DiamondNm => 45.0 * BOLTZMANN_J_PER_K * 300.0,
        MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.15 * scale.energy_j(),
    };

    // 16 distinct vertices of a 2-fold symmetric rectilinear loop (pitch S = 3.0 stroke units).
    // Even edges (0,2,...,14) are horizontal X-rods at z = 0.0.
    // Odd edges (1,3,...,15) are vertical Y-rods at z = 0.52.
    const S: f32 = 3.0;
    let vertices: [[f32; 2]; 16] = [
        [-2.0 * S, -S],      // v0
        [-S, -S],            // v1
        [-S, -2.0 * S],      // v2
        [0.0, -2.0 * S],     // v3
        [0.0, -S],           // v4
        [S, -S],             // v5
        [S, -2.0 * S],       // v6
        [2.0 * S, -2.0 * S], // v7
        [2.0 * S, S],        // v8
        [S, S],              // v9
        [S, 2.0 * S],        // v10
        [0.0, 2.0 * S],      // v11
        [0.0, S],            // v12
        [-S, S],             // v13
        [-S, 2.0 * S],       // v14
        [-2.0 * S, 2.0 * S], // v15
    ];

    let mut rods = Vec::with_capacity(16);
    let mut knobs = Vec::with_capacity(32);
    let mut drives = Vec::with_capacity(32);
    let mut interlocks = Vec::with_capacity(16);
    let mut guides = Vec::with_capacity(16);

    for k in 0..16 {
        let v_in = vertices[k];
        let v_out = vertices[(k + 1) % 16];
        let is_x = k % 2 == 0;
        let axis = if is_x { Axis::X } else { Axis::Y };
        let z = if is_x { 0.0_f32 } else { 0.52_f32 };
        let knob_dz = if is_x { 0.26_f32 } else { -0.26_f32 };
        let phase = k % 4;
        let bit_idx = k / 4;

        // Along the rod's sliding axis:
        // - Stop lug sits at `coord_in - 0.50` (when q = 0), crossing `coord_in` as q moves 0 -> 1.
        // - Lock knob sits at `coord_out - 1.00` (when q = 0), arriving at `coord_out` when q = 1.
        let (coord_in, coord_out, perp) = if is_x {
            (v_in[0], v_out[0], v_in[1])
        } else {
            (v_in[1], v_out[1], v_in[0])
        };

        let lug_coord = coord_in - 0.50;
        let lock_coord = coord_out - 1.00;
        let body_min = lug_coord.min(lock_coord) - 0.28;
        let body_max = lug_coord.max(lock_coord) + 0.28;
        let length = body_max - body_min;

        let origin = if is_x {
            [body_min, perp, z]
        } else {
            [perp, body_min, z]
        };

        let mut rod = RodSpec::default_for_scale(
            format!("b{bit_idx}_p{phase}"),
            if phase == 0 {
                RodRole::Output
            } else {
                RodRole::Logic
            },
            axis,
            phase,
            origin,
            length,
            scale,
        );
        rod.detent_barrier_j = detent_barrier_j;
        if length > 5.5 {
            rod.segments = 3;
            rod.axial_stiffness_npm = 220.0 * k0;
        }

        // At t = 0:
        // - Phase 0 of cell `c` is about to push [0.00..0.24].
        // - Phase 3 of cell `(c + 3) % 4` feeds directly into Phase 0 of cell `c` and sits
        //   undisturbed in its detent window [0.25..0.49]; initializing it to `!initial_bits[c]`
        //   causes cell `c`'s Phase 0 rod to evaluate to `initial_bits[c]` on cycle 0.
        rod.initial_q = match phase {
            3 => {
                let target_cell = (bit_idx + 1) % 4;
                if !initial_bits[target_cell] { 1.0 } else { 0.0 }
            }
            _ => 0.0,
        };

        rods.push(rod);

        // Attach stop lug (at input vertex) and lock knob (at output vertex).
        let lug_off = lug_coord - body_min;
        let lock_off = lock_coord - body_min;
        if is_x {
            knobs.push(KnobSpec {
                rod: k,
                local_offset: [lug_off, 0.0, knob_dz],
                size: [0.42, 0.42, 0.42],
            });
            knobs.push(KnobSpec {
                rod: k,
                local_offset: [lock_off, 0.0, knob_dz],
                size: [0.44, 0.44, 0.42],
            });
            if material != MaterialPreset::SiliconMemsUm {
                guides.push(GuideSpec {
                    center: [0.5 * (body_min + body_max) + 0.5, perp, -0.30],
                    size: [length + 1.0, 0.58, 0.14],
                });
            }
        } else {
            knobs.push(KnobSpec {
                rod: k,
                local_offset: [0.0, lug_off, knob_dz],
                size: [0.42, 0.42, 0.42],
            });
            knobs.push(KnobSpec {
                rod: k,
                local_offset: [0.0, lock_off, knob_dz],
                size: [0.44, 0.44, 0.42],
            });
            if material != MaterialPreset::SiliconMemsUm {
                guides.push(GuideSpec {
                    center: [perp, 0.5 * (body_min + body_max) + 0.5, 0.82],
                    size: [0.58, length + 1.0, 0.14],
                });
            }
        }

        // Push comb and reset comb on segment 0 (or middle segment if multi-segment).
        let drive_seg = rods[k].segments / 2;
        drives.push(ClockDriveSpec {
            rod: k,
            segment: drive_seg,
            phase,
            channel: ClockChannel::Push,
            kind: DriveKind::PushForward,
            constant_target: 0.0,
            stiffness_npm: 14.0 * k0,
        });
        drives.push(ClockDriveSpec {
            rod: k,
            segment: drive_seg,
            phase,
            channel: ClockChannel::Reset,
            kind: DriveKind::ResetBackward,
            constant_target: 0.0,
            stiffness_npm: 18.0 * k0,
        });
    }

    // Wire all 16 cyclic interlocks: rod k blocks rod (k + 1) % 16 at vertex (k + 1) % 16.
    for k in 0..16 {
        let next = (k + 1) % 16;
        let anchor = vertices[next];
        let seg_a = if rods[k].segments > 1 {
            // Pick segment closest to output vertex.
            let v_in = vertices[k];
            let v_out = vertices[next];
            let is_x = k % 2 == 0;
            let increasing = if is_x {
                v_out[0] >= v_in[0]
            } else {
                v_out[1] >= v_in[1]
            };
            if increasing { rods[k].segments - 1 } else { 0 }
        } else {
            0
        };
        let seg_b = if rods[next].segments > 1 {
            let v_in = vertices[next];
            let v_out = vertices[(next + 1) % 16];
            let is_x = next % 2 == 0;
            let increasing = if is_x {
                v_out[0] >= v_in[0]
            } else {
                v_out[1] >= v_in[1]
            };
            if increasing {
                0
            } else {
                rods[next].segments - 1
            }
        } else {
            0
        };

        interlocks.push(InterlockSpec {
            rod_a: k,
            seg_a,
            rod_b: next,
            seg_b,
            a_range: [0.50, 1.45],
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 220.0 * k0,
            world_anchor: [anchor[0], anchor[1], 0.26],
            pressure_angle_rad,
        });
    }

    CircuitSpec {
        name: "4-Phase 4-Bit Shift Register".to_owned(),
        description:
            "16-stage two-layer rectilinear loop circulating 4 bits with active restoration."
                .to_owned(),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, period_reduced),
        dt_reduced: 0.004,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: crate::steric::StericWallLaw::Linear,
        io_metadata: (0..4)
            .map(|i| {
                crate::model::PortMetadata::new(format!("b{i}_p0"), format!("Bit {i} (Stage 0)"))
                    .with_description(format!(
                        "Circulating shift-register cell {i}, phase-0 output latch"
                    ))
            })
            .collect(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::SimWorld;

    /// Benchmark 3a: 2-input NOR truth table verified across all 4 input combinations in diamond-nm.
    #[test]
    fn nor_gate_truth_table_diamond_300k() {
        let cases = [
            (false, false, true),
            (false, true, false),
            (true, false, false),
            (true, true, false),
        ];

        for (a, b, expected_y) in cases {
            let spec = build_nor_gate(MaterialPreset::DiamondNm, a, b, 60.0);
            let mut world = SimWorld::new(spec, 101).unwrap();
            world.set_trace_recording(0, 1);

            // Advance to mid-hold of retractile slot (slot 1.5 out of 4 -> u = 0.375, t = 22.5).
            let steps_to_hold = (22.5 / world.dt_reduced()).round() as u64;
            world.step_n(steps_to_hold);

            let out = world.rod_snapshot(2).unwrap();
            assert_eq!(
                out.logic_level,
                Some(expected_y),
                "NOR({a}, {b}) expected {expected_y}, got q={:.3}",
                out.q
            );
            if expected_y {
                assert!(out.q > 0.85, "expected high margin >0.85, got {:.3}", out.q);
            } else {
                assert!(out.q < 0.20, "expected low margin <0.20, got {:.3}", out.q);
            }
        }
    }

    /// Benchmark 3b: Adiabatic Inverter dissipation scales ~1/T_clk across 2 decades and
    /// drops strictly below 1 k_B T per cycle in the slow-clock diamond-nm regime.
    #[test]
    fn adiabatic_inverter_sub_kt_dissipation_scaling() {
        let periods = [40.0, 160.0, 640.0];
        let mut diss_kt = Vec::new();

        for &period in &periods {
            // Test unblocked switching (input_a = false -> full stroke 0 -> 1 -> 0).
            // Use noiseless nanoscale phonon drag (T=0 for exact deterministic dissipation,
            // evaluated in units of 300 K k_B T).
            let mut spec = build_adiabatic_inverter(MaterialPreset::DiamondNm, false, period);
            spec.regime = Regime::Nanoscale {
                temp_k: 0.0,
                drag_kgps: 3.5e-13,
            };
            spec.dt_reduced = 0.005;

            let mut world = SimWorld::new(spec, 7).unwrap();
            world.set_trace_recording(0, 1);

            let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
            // Warm up 1 cycle, then measure 1 clean cycle.
            world.step_n(steps_per_cycle);
            world.reset_energy_counters();
            world.step_n(steps_per_cycle);

            let q_cycle_red = world.energy().cumulative_dissipation;
            let q_kt_300k = world.scale().energy_in_kt(q_cycle_red, 300.0);
            diss_kt.push(q_kt_300k);
        }

        // Dissipation must drop monotonically with longer period (~4x per 4x period).
        assert!(
            diss_kt[1] < diss_kt[0] * 0.4,
            "expected ~1/T scaling from T=40 to T=160: {diss_kt:?}"
        );
        assert!(
            diss_kt[2] < diss_kt[1] * 0.4,
            "expected ~1/T scaling from T=160 to T=640: {diss_kt:?}"
        );
        // Slowest period must cross strictly below 1 kT/op at 300 K!
        assert!(
            diss_kt[2] < 1.0,
            "expected sub-kT dissipation at T=640 ps, got {:.3} kT (all={diss_kt:?})",
            diss_kt[2]
        );
    }

    /// Benchmark 3c: Thermal noise induces measurable bit flips when barrier/temperature margin collapses.
    #[test]
    fn thermal_noise_induces_bit_flips_at_low_barrier() {
        let scale = UnitScale::diamond_nm();
        let mut spec = build_shift_register_4bit(
            MaterialPreset::DiamondNm,
            [true, false, true, true],
            40.0,
            0.0,
        );
        // Collapse detent barrier to 0.5 kT and crank temperature to 3000 K.
        for r in &mut spec.rods {
            r.detent_barrier_j = 0.5 * BOLTZMANN_J_PER_K * 300.0;
        }
        spec.regime = Regime::Nanoscale {
            temp_k: 3000.0,
            drag_kgps: 0.4 * scale.damping_kgps(),
        };
        // Disable clock drives so rods sit solely in their thermal detent wells.
        spec.drives.clear();

        let mut world = SimWorld::new(spec, 99).unwrap();
        world.set_trace_recording(0, 1);
        world.step_n(10_000);

        let mut flipped = 0;
        for (i, r) in world.spec().rods.iter().enumerate() {
            let snap = world.rod_snapshot(i).unwrap();
            if (snap.q - r.initial_q).abs() > 0.45 {
                flipped += 1;
            }
        }
        assert!(
            flipped > 0,
            "expected thermal escapes at 3000 K with 0.5 kT barrier"
        );
    }

    /// Benchmark 4a: 4-phase 4-bit shift register circulates `[1, 0, 1, 1]` cleanly for 3 full cycles
    /// in BOTH `diamond-nm` (300 K) and `polymer-mm` (with dry Coulomb friction).
    #[test]
    fn shift_register_circulates_four_bits_in_both_regimes() {
        let init = [true, false, true, true];

        for preset in [
            MaterialPreset::DiamondNm,
            MaterialPreset::SiliconMemsUm,
            MaterialPreset::PolymerMm,
        ] {
            let period = 200.0;
            let spec = build_shift_register_4bit(preset, init, period, 0.0);
            let mut world = SimWorld::new(spec, 2026).unwrap();
            world.set_trace_recording(0, 1);

            let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
            // Sample at u = 0.37 (phase 0 sitting cleanly in its undisturbed detent window [0.24..0.52]).
            let offset_steps = (0.37 * period / world.dt_reduced()).round() as u64;

            world.step_n(offset_steps);
            for cycle in 0..3 {
                // After `cycle` full clock cycles, bit `b_k` has shifted forward by `cycle` cells!
                for cell in 0..4 {
                    let rod_idx = cell * 4; // phase 0 rod of cell `cell`
                    let expected = init[(cell + 4 - (cycle % 4)) % 4];
                    let snap = world.rod_snapshot(rod_idx).unwrap();
                    assert_eq!(
                        snap.logic_level,
                        Some(expected),
                        "preset={preset:?} cycle={cycle} cell={cell} rod={rod_idx}: expected {expected}, got q={:.3}",
                        snap.q
                    );
                }
                if cycle < 2 {
                    world.step_n(steps_per_cycle);
                }
            }
        }
    }

    /// Benchmark 4b: Negative friction-wedging test in `polymer-mm` — excessive static friction
    /// + steep bevel pressure angle demonstrably jams/degrades a blocked release.
    #[test]
    fn macro_high_friction_wedging_detects_jam() {
        let mut spec = build_adiabatic_inverter(MaterialPreset::PolymerMm, true, 60.0);
        // Set very high static friction + steep 78-deg pressure angle so normal load wedges the rod.
        spec.regime = Regime::Macro {
            static_mu: 0.9,
            kinetic_mu: 0.7,
            sleeve_preload_n: 0.25,
            viscous_drag_kgps: 0.02,
            v_reg_mps: 0.01,
        };
        spec.interlocks[0].pressure_angle_rad = 78.0_f64.to_radians();
        // Now release input_a to 0 and attempt to switch out_y: excessive sleeve preload + friction
        // should prevent out_y from completing full stroke.
        spec.rods[0].initial_q = 0.0;
        spec.drives[0].constant_target = 0.0;
        spec.drives[1].stiffness_npm = 0.15 * spec.scale.stiffness_npm();

        let mut world = SimWorld::new(spec, 7).unwrap();
        world.set_trace_recording(0, 1);

        let steps_to_hold = (22.5 / world.dt_reduced()).round() as u64;
        world.step_n(steps_to_hold);

        let out = world.rod_snapshot(1).unwrap();
        assert!(
            out.q < 0.30,
            "expected high static friction to jam/stall out_y, but it reached q={:.3}",
            out.q
        );
    }

    /// Verifies `MaterialPreset::SiliconMemsUm` conservative folded-beam flexure energy closure
    /// and MHz-band resonant comb-drive flywheel operation (`L0 = 2.0 um`, `M0 = 1 pg`, `T0 = 1 us`).
    #[test]
    fn mems_flexure_regime_preserves_first_law_under_mhz_resonant_drive() {
        use crate::clock::ClockDriveMode;

        let scale = MaterialPreset::SiliconMemsUm.unit_scale();
        assert!((scale.length_m - 2.0e-6).abs() < 1.0e-15);
        assert!((scale.stiffness_npm() - 1.0).abs() < 1.0e-12);
        assert!((scale.energy_j() - 4.0e-12).abs() < 1.0e-24);

        let period = 10.0; // 10 us = 100 kHz resonant comb-drive clock (sub-MHz/MHz MEMS band)
        let mut spec = build_adiabatic_inverter(MaterialPreset::SiliconMemsUm, false, period);
        assert!(
            spec.guides.is_empty(),
            "MEMS flexure circuits must emit zero sliding-contact guides"
        );
        spec.clock = spec
            .clock
            .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                scale, 1.0e6, 500.0, period, 100.0,
            ));

        let mut world = SimWorld::new(spec, 42).unwrap();
        world.set_trace_recording(0, 1);
        let steps_per_cycle = (period / world.dt_reduced()).round() as u64;
        world.step_n(steps_per_cycle * 2);

        let e = world.energy();
        assert!(
            e.u_axial > 0.0,
            "expected nonzero elastic flexure potential in u_axial, got {}",
            e.u_axial
        );
        let rel_res = e.first_law_residual().abs() / e.initial_mechanical.abs().max(1.0);
        assert!(
            rel_res < 1.0e-3,
            "SiliconMemsUm resonant First-Law residual too large: {rel_res:.3e}"
        );
    }
}
