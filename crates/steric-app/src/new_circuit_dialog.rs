//! Categorized **New Circuit & Program Wizard (`⌘N`)** organizing `steric`'s circuits and HDL
//! starters by engineering goal rather than a flat 18-item dropdown.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Role, Signal, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ControlSize, ScrollController, badge, dialog_shell, interactive_surface,
    scroll_view, with_control_size,
};
use steric_sim::MaterialPreset;

/// Selection emitted when a user picks a card inside the New Circuit Wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardChoice {
    /// Start a blank 2.5D mechanical grid canvas ready for direct rod & lock authoring.
    BlankGrid,
    /// Load a built-in circuit preset by its `WorkbenchCircuit::ALL` index and recommended scale.
    Preset {
        /// Index into `WorkbenchCircuit::ALL`.
        preset_idx: usize,
        /// Recommended physical scale.
        material: MaterialPreset,
    },
    /// Jump straight into the Verilog RTL authoring editor.
    StartVerilog,
    /// Jump straight into the Pendulum ASM authoring editor.
    StartPendulum,
    /// Jump straight into the Janus structured reversible language editor.
    StartJanus,
}

struct WizardCard {
    title: &'static str,
    subtitle: &'static str,
    tag: &'static str,
    tag_variant: BadgeVariant,
    choice: WizardChoice,
}

const REVERSIBLE_CARDS: &[WizardCard] = &[
    WizardCard {
        title: "Autonomous Stored-Program Janus CPU",
        subtitle: "Self-driving 8-phase computer with physical PC/BR, steric ROM, and mechanical SRAM; flip DIR to reverse cleanly.",
        tag: "Flagship · 19k rods",
        tag_variant: BadgeVariant::Success,
        choice: WizardChoice::Preset {
            preset_idx: 6,
            material: MaterialPreset::DiamondNm,
        },
    },
    WizardCard {
        title: "Streaming Computer + Mechanical SRAM",
        subtitle: "Unified 8-phase reversible CPU coupled to rotary mechanical memory under a Q = 10⁶ resonant flywheel.",
        tag: "2.7k rods · Sub-kT",
        tag_variant: BadgeVariant::Info,
        choice: WizardChoice::Preset {
            preset_idx: 7,
            material: MaterialPreset::DiamondNm,
        },
    },
    WizardCard {
        title: "Pendulum Reversible CPU",
        subtitle: "2-Tier 3D Mirror bijective RISC core ideal for interactive single-instruction forward/reverse stepping.",
        tag: "2-Tier Mirror",
        tag_variant: BadgeVariant::Info,
        choice: WizardChoice::Preset {
            preset_idx: 5,
            material: MaterialPreset::DiamondNm,
        },
    },
];

const FAB_AND_SCALE_CARDS: &[WizardCard] = &[
    WizardCard {
        title: "4-Bit Cuccaro Adder — Silicon MEMS (µm)",
        subtitle: "PDK-2 monolithic SOI folded-beam flexures & MHz resonant comb drives; exports binary GDSII v6.0 masks.",
        tag: "PDK-2 MEMS · GDSII",
        tag_variant: BadgeVariant::Info,
        choice: WizardChoice::Preset {
            preset_idx: 13,
            material: MaterialPreset::SiliconMemsUm,
        },
    },
    WizardCard {
        title: "Reversible Fredkin Gate — Printable PLA Kit",
        subtitle: "Conservative universal logic gate sized for 3D printing on a 220×220 mm bed with keyed hand-crank camshaft.",
        tag: "Desktop Fab · STL",
        tag_variant: BadgeVariant::Warning,
        choice: WizardChoice::Preset {
            preset_idx: 14,
            material: MaterialPreset::PolymerMm,
        },
    },
    WizardCard {
        title: "100k-Rod GPU Reversible Wafer Fabric",
        subtitle: "102,400 rods running live on zero-copy WebGPU compute with coupled resonant flywheel telemetry.",
        tag: "102k rods · GPU",
        tag_variant: BadgeVariant::Success,
        choice: WizardChoice::Preset {
            preset_idx: 11,
            material: MaterialPreset::DiamondNm,
        },
    },
];

const LOGIC_AND_CODE_CARDS: &[WizardCard] = &[
    WizardCard {
        title: "Blank Mechanical Grid (Direct Sandbox)",
        subtitle: "Start on an empty snapped 2.5D grid — draw X/Y rods, place steric locks, poke interlocks, or stamp standard cells.",
        tag: "Sandbox · Draw",
        tag_variant: BadgeVariant::Success,
        choice: WizardChoice::BlankGrid,
    },
    WizardCard {
        title: "4-Bit Shift Register (PDK-0)",
        subtitle: "Compact 4-phase mechanical register ideal for learning steric locks and inspecting contacts up close.",
        tag: "Starter · PDK-0",
        tag_variant: BadgeVariant::Default,
        choice: WizardChoice::Preset {
            preset_idx: 0,
            material: MaterialPreset::DiamondNm,
        },
    },
    WizardCard {
        title: "4-Bit Mechanical ALU CPU (PDK-1 Rotary)",
        subtitle: "Merkle parallel-crank rotary linkages executing live ADD / SUB / NOR / XOR operations.",
        tag: "PDK-1 Rotary",
        tag_variant: BadgeVariant::Default,
        choice: WizardChoice::Preset {
            preset_idx: 4,
            material: MaterialPreset::DiamondNm,
        },
    },
    WizardCard {
        title: "Start from Verilog RTL",
        subtitle: "Synthesize custom combinational or sequential Verilog modules directly into 3D mechanical rods.",
        tag: "Author · Verilog",
        tag_variant: BadgeVariant::Info,
        choice: WizardChoice::StartVerilog,
    },
    WizardCard {
        title: "Start from Pendulum Assembly",
        subtitle: "Write low-level reversible Pendulum instructions (ADD, SUB, EXCH, BNEZ/COMEFROM) and step cycle-by-cycle.",
        tag: "Author · Pendulum",
        tag_variant: BadgeVariant::Info,
        choice: WizardChoice::StartPendulum,
    },
    WizardCard {
        title: "Start from Janus Reversible Program",
        subtitle: "Write structured reversible loops & procedures and compile directly to a self-driving mechanical ROM.",
        tag: "Author · Janus",
        tag_variant: BadgeVariant::Success,
        choice: WizardChoice::StartJanus,
    },
];

/// Builds the lazy **New Circuit / Program Wizard** modal when `open` is `true`.
pub fn build_new_circuit_modal(
    open: &Signal<bool>,
    scroll: &ScrollController,
    on_choose: Rc<dyn Fn(WizardChoice)>,
) -> Option<View> {
    if !open.get() {
        return None;
    }
    let open_c = open.clone();
    let scroll_c = scroll.clone();
    let modal = Modal::new(open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(clone!([open], move || open.set(false)))
        .content(move || build_new_circuit_shell(&open_c, &scroll_c, Rc::clone(&on_choose)))
        .build();
    Some(modal)
}

/// Builds the inner `dialog_shell` for the New Circuit Wizard (exposed for headless tests).
pub fn build_new_circuit_shell(
    open: &Signal<bool>,
    scroll: &ScrollController,
    on_choose: Rc<dyn Fn(WizardChoice)>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();

    let render_group = |heading: &'static str, cards: &[WizardCard]| -> View {
        let mut rows = vec![label(heading).caption().secondary().build()];
        for (idx, card) in cards.iter().enumerate() {
            let choice = card.choice;
            let cb = Rc::clone(&on_choose);
            let open_sig = open.clone();
            let inner = vstack([
                hstack([
                    label(card.title)
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    badge(card.tag)
                        .variant(card.tag_variant)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .fill_width(),
                label(card.subtitle).caption().secondary().build(),
            ])
            .gap(Space::Px(3.0))
            .build()
            .fill_width();

            let surf = interactive_surface(inner)
                .key(format!("wizard-card-{heading}-{idx}"))
                .role(Role::Button)
                .label(card.title)
                .padding_vh(Space::Sm, Space::Md)
                .corner_radius(Radius::Md)
                .on_click(move || {
                    open_sig.set(false);
                    cb(choice);
                })
                .build()
                .with_style(move |s| s.border(1.0, tc.border).background(tc.surface_elevated))
                .fill_width();
            rows.push(surf);
        }
        vstack(rows).gap(Space::Xs).build().fill_width()
    };

    let body = with_control_size(ControlSize::Small, || {
        let content = vstack([
            render_group("SUB-LANDAUER REVERSIBLE COMPUTERS", REVERSIBLE_CARDS),
            divider().build(),
            render_group("MEMS TAPEOUT, DESKTOP FAB & GPU SCALE", FAB_AND_SCALE_CARDS),
            divider().build(),
            render_group("STARTER LOGIC & CODE AUTHORING", LOGIC_AND_CODE_CARDS),
        ])
        .gap(Space::Md)
        .build()
        .with_style(|s| s.padding_right(Space::Md))
        .fill_width();

        scroll_view(content)
            .controller(scroll)
            .key_prefix("steric-new-circuit-scroll")
            .fill()
            .build()
    });

    dialog_shell("New Circuit or Program", body)
        .subtitle("Pick a curated mechanical architecture, fabrication showcase, or start directly from HDL / Janus code.")
        .body_padding(Space::Md)
        .size(660.0, 560.0)
        .cancel_label("Close")
        .on_cancel(clone!([open], move || open.set(false)))
        .build()
}
