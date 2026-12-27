//! Interactive **Coupled Mechanism Composer** letting users attach and remove live 3D
//! Drexlerian nanomechanical hardware (`SortingRotor`, `LinearValve`, `ArticulatedArm`) directly
//! onto any output rod without hand-editing circuit JSON.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Space, View};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, SelectState, button, icon_button, segmented_control,
    select_with_state, with_control_size,
};
use steric_sim::{
    ArticulatedArmSpec, Axis, CircuitSpec, ExternalMechanismSpec, LinearValveSpec, RodRole,
    SortingRotorSpec,
};

use crate::camera::circuit_bounds;
use crate::icons;

/// Physical hardware archetypes available in the interactive Coupled Mechanism Composer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MechanismArchetype {
    /// Pocketed molecular sorting rotor driven by a mechanical clutch rod.
    SortingRotor,
    /// Reciprocating linear molecular valve piston.
    LinearValve,
    /// 3-DOF articulated nanomechanical robotic arm triggered by an output latch.
    ArticulatedArm,
}

impl MechanismArchetype {
    /// Converts a segmented-control index (`0..=2`) into a [`MechanismArchetype`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::LinearValve,
            2 => Self::ArticulatedArm,
            _ => Self::SortingRotor,
        }
    }
}

/// Discovers candidate output (or fallback logic) rod names suitable for driving a coupled mechanism.
#[must_use]
pub fn candidate_drive_rods(spec: &CircuitSpec) -> Vec<String> {
    let mut out: Vec<String> = spec
        .rods
        .iter()
        .filter(|r| r.role == RodRole::Output && !r.name.starts_with("zbridge_"))
        .map(|r| r.name.clone())
        .collect();
    if out.is_empty() {
        out = spec
            .rods
            .iter()
            .filter(|r| r.role != RodRole::ClockBar)
            .take(12)
            .map(|r| r.name.clone())
            .collect();
    }
    out.truncate(32);
    out
}

/// Builds a cleanly spaced, physically calibrated [`ExternalMechanismSpec`] mounted along the
/// `+X` edge of `spec` so multiple attached mechanisms never collide with the circuit or each other.
#[must_use]
pub fn build_attached_mechanism(
    spec: &CircuitSpec,
    drive_rod_name: &str,
    archetype: MechanismArchetype,
) -> ExternalMechanismSpec {
    let (bmin, bmax) = circuit_bounds(spec);
    let slot = spec.mechanisms.len();
    let k0 = spec.scale.stiffness_npm().max(1.0e-6);
    let mount_x = bmax.x + 6.5;
    let base_y = 0.5 * (bmin.y + bmax.y);
    let slot_offset_y = if slot == 0 {
        0.0
    } else {
        let sign = if slot % 2 == 1 { 1.0 } else { -1.0 };
        let tier = slot.div_ceil(2) as f32;
        sign * tier * 11.5
    };
    let mount_y = base_y + slot_offset_y;
    let mount_z = bmin.z.max(0.0);
    let uid = slot + 1;

    match archetype {
        MechanismArchetype::SortingRotor => ExternalMechanismSpec::SortingRotor(SortingRotorSpec {
            id: format!("rotor_{uid}"),
            label: format!("Sorting Rotor #{uid} ({drive_rod_name})"),
            clutch_rod_name: drive_rod_name.to_owned(),
            invert_clutch: false,
            mount_pos: [mount_x, mount_y, mount_z],
            axis: Axis::Z,
            radius_stroke: 4.2,
            thickness_stroke: 1.4,
            pocket_count: 10,
            inertia_kg_m2: 0.0,
            target_omega_rad_per_t0: 0.08,
            drive_torque_reduced: 1.5,
            drag_reduced: 0.1,
            clutch_stiffness_npm: 0.2 * k0,
            color_rgb: [0.22, 0.78, 0.83],
            quanta_unit: "mol".to_owned(),
        }),
        MechanismArchetype::LinearValve => ExternalMechanismSpec::LinearValve(LinearValveSpec {
            id: format!("valve_{uid}"),
            label: format!("Linear Valve #{uid} ({drive_rod_name})"),
            drive_rod_name: drive_rod_name.to_owned(),
            mount_pos: [mount_x, mount_y, mount_z],
            axis: Axis::Y,
            stroke_length: 3.6,
            housing_size: [2.8, 4.6, 1.8],
            mass_kg: 0.0,
            coupling_stiffness_npm: 0.12 * k0,
            return_stiffness_npm: 0.025 * k0,
            color_rgb: [0.30, 0.66, 0.96],
        }),
        MechanismArchetype::ArticulatedArm => {
            ExternalMechanismSpec::ArticulatedArm(ArticulatedArmSpec {
                id: format!("arm_{uid}"),
                label: format!("3-DOF Arm #{uid} ({drive_rod_name})"),
                trigger_rod_name: Some(drive_rod_name.to_owned()),
                base_pos: [mount_x, mount_y, mount_z],
                pedestal_height: 3.6,
                upper_len: 7.2,
                forearm_len: 7.2,
                wrist_len: 1.8,
                home_tip: [mount_x - 4.8, mount_y, mount_z + 4.2],
                work_tip: [mount_x - 6.8, mount_y + 2.2, mount_z + 1.8],
                tip_mass_kg: 0.0,
                stiffness_npm: 16.0 * k0,
                color_rgb: [0.92, 0.70, 0.28],
            })
        }
    }
}

/// Builds the compact **Attach Hardware Mechanism** composer card for the workbench sidebar.
pub fn build_mechanism_composer_card(
    candidates: &[String],
    rod_select: &SelectState,
    kind_sig: &lumina::Signal<usize>,
    attached_ids: &[(String, String)],
    on_attach: Rc<dyn Fn()>,
    on_remove: Rc<dyn Fn(String)>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let cand_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    let can_attach = !cand_refs.is_empty();

    let mut rows: Vec<View> = vec![
        label("Couple a live 3D actuator directly to any output rod (with Newton's 3rd-law load).")
            .caption()
            .secondary()
            .build(),
        with_control_size(ControlSize::Small, || {
            segmented_control(&["Rotor", "Valve", "3-DOF Arm"], kind_sig)
                .size(ControlSize::Small)
                .full_width(true)
                .build()
        }),
    ];

    if can_attach {
        rows.push(with_control_size(ControlSize::Small, || {
            hstack([
                select_with_state(&cand_refs, rod_select)
                    .placeholder("Output rod…")
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0))
                    .key("mech-composer-rod-select"),
                button("Attach")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::PLUS)
                    .build()
                    .on_click(move || on_attach()),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width()
        }));
    } else {
        rows.push(
            label("Load a circuit with output rods to couple external hardware.")
                .caption()
                .secondary()
                .build(),
        );
    }

    for (id, lbl) in attached_ids {
        let rm = Rc::clone(&on_remove);
        let id_owned = id.clone();
        rows.push(with_control_size(ControlSize::Small, || {
            hstack([
                label(lbl)
                    .caption()
                    .truncate()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                spacer().into(),
                icon_button(icons::TRASH, "Detach mechanism")
                    .control_size(ControlSize::Small)
                    .tooltip("Remove attached mechanism")
                    .on_click(move || rm(id_owned.clone()))
                    .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .with_style(|s| {
                s.padding_inline(Space::Xs)
                    .padding_block(Space::Px(2.0))
                    .background(tc.background)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
            })
            .fill_width()
        }));
    }

    vstack(rows).gap(Space::Xs).build().fill_width()
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_sim::{MaterialPreset, PresetCircuit, SimWorld, build_preset_circuit};

    #[test]
    fn attached_mechanisms_simulate_cleanly_on_shift_register() {
        let mut spec =
            build_preset_circuit(PresetCircuit::ShiftRegister4Bit, MaterialPreset::DiamondNm);
        let cands = candidate_drive_rods(&spec);
        assert!(!cands.is_empty());
        for kind in [
            MechanismArchetype::SortingRotor,
            MechanismArchetype::LinearValve,
            MechanismArchetype::ArticulatedArm,
        ] {
            let mech = build_attached_mechanism(&spec, &cands[0], kind);
            spec.mechanisms.push(mech);
        }
        let mut world = SimWorld::new(spec, 2026).expect("world with attached mechs");
        world.step_n(200);
        assert_eq!(world.mechanism_snapshots().len(), 3);
        assert!(world.energy().first_law_residual().is_finite());
    }
}
