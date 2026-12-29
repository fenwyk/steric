//! In-viewport floating HUD overlays for `steric-app`:
//! - Quantitative **Color Mode Legend HUD** (bottom-left) with unit-aware thresholds & quick switcher.
//! - **Isolation Active Banner** (top-center) when Rod-Neighborhood or Clock-Phase isolation is active.
//! - Cursor-anchored **3D Right-Click Rod Context Menu** (`Focus`, `Isolate Interlocks`,
//!   `Isolate Phase`, `Show All`, `Toggle Input`, `Pin to Signal Analyzer`, `Inspect in Timeline`).

use std::rc::Rc;

use lumina::{AlignItems, Color, Position, Radius, Role, Space, View};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon, interactive_surface,
    with_control_size,
};
use steric_sim::{Axis, MaterialPreset, PokeReadout, RodRole, format_force_si};

use crate::authoring::{LockPolarity, ViewportTool};
use crate::camera::CircuitBlockRegion;
use crate::icons;
use crate::renderer::ColorMode;

/// Context menu state anchored to a short right-click on a 3D rod.
#[derive(Debug, Clone)]
pub struct RodContextMenu {
    /// Local viewport X coordinate (logical px).
    pub x: f32,
    /// Local viewport Y coordinate (logical px).
    pub y: f32,
    /// Picked rod index.
    pub rod_idx: usize,
    /// Rod name.
    pub rod_name: String,
    /// Rod role (enables direct `Toggle Input` on `RodRole::Input`).
    pub rod_role: RodRole,
    /// Clock phase index (`0..N`).
    pub rod_phase: usize,
    /// Number of direct steric interlock neighbors for this rod.
    pub neighbor_count: usize,
    /// Whether this rod is currently pinned in the Multi-Rod Signal Analyzer.
    pub is_pinned: bool,
    /// Whether any rod or phase isolation is currently active.
    pub has_isolation: bool,
}

/// Actions invoked from the 3D Right-Click Rod Context Menu.
pub struct RodContextCallbacks {
    /// Dismiss menu.
    pub on_dismiss: Rc<dyn Fn()>,
    /// Focus camera on `rod_idx`.
    pub on_focus: Rc<dyn Fn(usize)>,
    /// Isolate `rod_idx` + direct steric interlock neighbors.
    pub on_isolate_neighbors: Rc<dyn Fn(usize)>,
    /// Isolate clock phase `rod_phase`.
    pub on_isolate_phase: Rc<dyn Fn(usize)>,
    /// Clear active isolation (show all rods).
    pub on_show_all: Rc<dyn Fn()>,
    /// Toggle input rod value (`0 <-> 1`).
    pub on_toggle_input: Rc<dyn Fn(String)>,
    /// Pin / unpin rod in Multi-Rod Signal Analyzer.
    pub on_toggle_pin: Rc<dyn Fn(usize)>,
    /// Jump to Timeline / Signal Analyzer tab for this rod.
    pub on_open_timeline: Rc<dyn Fn(usize)>,
}

/// Live state rendered inside the top-center floating **Viewport Authoring Tool Strip**.
#[derive(Debug, Clone)]
pub struct ToolStripState {
    /// Active viewport manipulation tool.
    pub tool: ViewportTool,
    /// Active drawing plane axis for `DrawRod` (`Axis::X` at `z=0`, `Axis::Y` at `z=0.52`).
    pub draw_axis: Axis,
    /// Role assigned to newly sketched rods (`Input`, `Logic`, `Output`).
    pub draw_role: RodRole,
    /// Clock phase assigned to newly sketched rods (`0..num_phases`).
    pub draw_phase: usize,
    /// Number of clock phases in the active circuit.
    pub num_phases: usize,
    /// Lock polarity used when placing new interlocks in `PlaceLock` mode.
    pub lock_polarity: LockPolarity,
    /// Whether an undo snapshot is available.
    pub can_undo: bool,
    /// Whether a redo snapshot is available.
    pub can_redo: bool,
    /// Optional tooltip for Undo.
    pub undo_label: Option<String>,
    /// Optional tooltip for Redo.
    pub redo_label: Option<String>,
}

/// Callbacks wired into the floating **Viewport Authoring Tool Strip**.
pub struct ToolStripCallbacks {
    /// Switch active [`ViewportTool`].
    pub on_select_tool: Rc<dyn Fn(ViewportTool)>,
    /// Switch `DrawRod` axis (`X` vs `Y`).
    pub on_select_axis: Rc<dyn Fn(Axis)>,
    /// Switch `DrawRod` rod role (`Input`, `Logic`, `Output`).
    pub on_select_role: Rc<dyn Fn(RodRole)>,
    /// Switch `DrawRod` clock phase.
    pub on_select_phase: Rc<dyn Fn(usize)>,
    /// Switch `PlaceLock` polarity.
    pub on_select_polarity: Rc<dyn Fn(LockPolarity)>,
    /// Undo last edit (`⌘Z`).
    pub on_undo: Rc<dyn Fn()>,
    /// Redo last undone edit (`⇧⌘Z`).
    pub on_redo: Rc<dyn Fn()>,
}

/// Builds the top-center floating **Viewport Authoring Tool Strip** (`Orbit | Poke | Draw Rod | Lock`
/// + Undo/Redo + contextual sub-controls for Draw Rod & Place Lock).
#[must_use]
pub fn build_viewport_tool_strip(st: &ToolStripState, cb: ToolStripCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let tool_btn = |tool: ViewportTool, icon_src, key_hint: &'static str| {
        let on_sel = Rc::clone(&cb.on_select_tool);
        let active = st.tool == tool;
        let tip = format!("{} ({key_hint})", tool.label());
        lumina_ui::overlay::Tooltip::new(tip)
            .trigger(
                button(tool.label())
                    .variant(if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .icon(icon_src)
                    .build()
                    .on_click(move || on_sel(tool))
                    .key(format!("steric-tool-{}", tool.index()))
                    .with_style(|s| s.flex_shrink(0.0)),
            )
            .build()
    };

    let undo_tip = st
        .undo_label
        .as_deref()
        .map_or_else(|| "Undo (⌘Z)".to_owned(), |l| format!("Undo: {l} (⌘Z)"));
    let redo_tip = st
        .redo_label
        .as_deref()
        .map_or_else(|| "Redo (⇧⌘Z)".to_owned(), |l| format!("Redo: {l} (⇧⌘Z)"));

    let main_row = with_control_size(ControlSize::Small, || {
        hstack([
            tool_btn(ViewportTool::Orbit, icons::CROSSHAIR, "1"),
            tool_btn(ViewportTool::Poke, icons::HAND, "2"),
            tool_btn(ViewportTool::DrawRod, icons::PENCIL, "3"),
            tool_btn(ViewportTool::PlaceLock, icons::LOCK, "4"),
            lumina_ui::layout::Divider::vertical().build(),
            lumina_ui::widgets::icon_button(icons::UNDO, &undo_tip)
                .control_size(ControlSize::Small)
                .tooltip(undo_tip)
                .disabled(!st.can_undo)
                .on_click(move || (cb.on_undo)())
                .build(),
            lumina_ui::widgets::icon_button(icons::REDO, &redo_tip)
                .control_size(ControlSize::Small)
                .tooltip(redo_tip)
                .disabled(!st.can_redo)
                .on_click(move || (cb.on_redo)())
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(3.0))
        .build()
    });

    let mut stack_rows = vec![main_row];

    match st.tool {
        ViewportTool::DrawRod => {
            let on_ax_x = Rc::clone(&cb.on_select_axis);
            let on_ax_y = Rc::clone(&cb.on_select_axis);
            let on_r_in = Rc::clone(&cb.on_select_role);
            let on_r_lg = Rc::clone(&cb.on_select_role);
            let on_r_ou = Rc::clone(&cb.on_select_role);
            let on_ph = Rc::clone(&cb.on_select_phase);
            let next_ph = (st.draw_phase + 1) % st.num_phases.max(1);
            let sub = with_control_size(ControlSize::Small, || {
                hstack([
                    button("X (z=0)")
                        .variant(if st.draw_axis == Axis::X {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .build()
                        .on_click(move || on_ax_x(Axis::X)),
                    button("Y (z=.52)")
                        .variant(if st.draw_axis == Axis::Y {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .build()
                        .on_click(move || on_ax_y(Axis::Y)),
                    lumina_ui::layout::Divider::vertical().build(),
                    button("Input")
                        .variant(if st.draw_role == RodRole::Input {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .build()
                        .on_click(move || on_r_in(RodRole::Input)),
                    button("Logic")
                        .variant(if st.draw_role == RodRole::Logic {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .build()
                        .on_click(move || on_r_lg(RodRole::Logic)),
                    button("Output")
                        .variant(if st.draw_role == RodRole::Output {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .build()
                        .on_click(move || on_r_ou(RodRole::Output)),
                    lumina_ui::layout::Divider::vertical().build(),
                    button(format!("φ{}", st.draw_phase))
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || on_ph(next_ph)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Px(3.0))
                .build()
            });
            stack_rows.push(sub);
        }
        ViewportTool::PlaceLock => {
            let make_pol = |pol: LockPolarity| {
                let on_pol = Rc::clone(&cb.on_select_polarity);
                button(pol.label())
                    .variant(if st.lock_polarity == pol {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .build()
                    .on_click(move || on_pol(pol))
            };
            let sub = with_control_size(ControlSize::Small, || {
                hstack([
                    label("Click X/Y crossing:").caption().secondary().build(),
                    make_pol(LockPolarity::BlockOnOne),
                    make_pol(LockPolarity::BlockOnZero),
                    make_pol(LockPolarity::Symmetric),
                ])
                .align(AlignItems::Center)
                .gap(Space::Px(3.0))
                .build()
            });
            stack_rows.push(sub);
        }
        ViewportTool::Poke => {
            let sub = label(
                "Drag any rod to poke against steric locks · Drag empty space to turn hand-crank",
            )
            .caption()
            .secondary()
            .build();
            stack_rows.push(sub);
        }
        ViewportTool::Orbit => {}
    }

    let pill = vstack(stack_rows)
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(4.0))
                .background(tc.surface_elevated.with_alpha(0.92))
                .border(1.0, tc.border)
                .corner_radius(Radius::Md)
        });

    View::new()
        .with_style(|s| {
            s.position(Position::Absolute)
                .top(50.0)
                .right(12.0)
                .pointer_events_none()
        })
        .child(pill)
        .key("steric-viewport-tool-strip")
}

/// Builds the live bottom-center **Tactile Force / Hand-Crank Readout Pill** shown while dragging
/// a rod or scrubbing the clock camshaft in `Poke` mode.
#[must_use]
pub fn build_tactile_poke_banner(
    rod_name: Option<&str>,
    readout: Option<PokeReadout>,
    crank_phase_deg: Option<f64>,
) -> Option<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let card = if let Some(r) = readout {
        let name = rod_name.unwrap_or("rod");
        let badge_view = if r.blocked {
            badge("BLOCKED BY INTERLOCK")
                .variant(BadgeVariant::Error)
                .build()
        } else {
            badge("SLIDING").variant(BadgeVariant::Success).build()
        };
        let force_str = if r.blocked {
            format!("Wall {}", format_force_si(r.steric_force_si))
        } else {
            format!("Pull {}", format_force_si(r.poke_force_si.abs()))
        };
        let border_col = if r.blocked {
            tc.error.with_alpha(0.75)
        } else {
            tc.success.with_alpha(0.65)
        };
        hstack([
            icon(icons::HAND).size(14.0).color(tc.primary).build(),
            badge_view,
            label(format!(
                "{name} · q = {:.2} → {:.2} · {force_str}",
                r.actual_q, r.target_q
            ))
            .caption()
            .monospace()
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(5.0))
                .background(tc.surface_elevated.with_alpha(0.95))
                .border(1.0, border_col)
                .corner_radius(Radius::Md)
        })
    } else {
        let deg = crank_phase_deg?;
        hstack([
            icon(icons::HAND).size(14.0).color(tc.primary).build(),
            badge("HAND CRANK").variant(BadgeVariant::Info).build(),
            label(format!("Camshaft phase {deg:.1}°"))
                .caption()
                .monospace()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(5.0))
                .background(tc.surface_elevated.with_alpha(0.95))
                .border(1.0, tc.primary.with_alpha(0.65))
                .corner_radius(Radius::Md)
        })
    };

    Some(
        View::new()
            .with_style(|s| {
                s.position(Position::Absolute)
                    .bottom(52.0)
                    .left(0.0)
                    .right(0.0)
                    .pointer_events_none()
            })
            .child(
                hstack([card])
                    .justify(lumina::JustifyContent::Center)
                    .build()
                    .fill_width(),
            )
            .key("steric-tactile-poke-banner"),
    )
}

/// Builds the bottom-left floating **Color Lens Legend HUD** with unit-aware scale stops.
#[must_use]
pub fn build_color_legend_hud(
    color_mode: ColorMode,
    material: MaterialPreset,
    on_select_mode: Rc<dyn Fn(ColorMode)>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let (title, swatches): (&str, Vec<(Color, String)>) = match color_mode {
        ColorMode::Logic => (
            "Logic",
            vec![
                (Color::rgb(69, 82, 102), "0 (Rest)".to_owned()),
                (Color::rgb(224, 163, 61), "Transition".to_owned()),
                (Color::rgb(46, 199, 158), "1 (Logic)".to_owned()),
                (Color::rgb(71, 158, 245), "Input High".to_owned()),
                (Color::rgb(235, 194, 88), "Knob".to_owned()),
            ],
        ),
        ColorMode::Phase => (
            "Clock Phase",
            vec![
                (Color::rgb(61, 143, 245), "φ0 / φ4".to_owned()),
                (Color::rgb(242, 173, 56), "φ1 / φ5".to_owned()),
                (Color::rgb(51, 199, 148), "φ2 / φ6".to_owned()),
                (Color::rgb(230, 92, 138), "φ3 / φ7".to_owned()),
            ],
        ),
        ColorMode::Stress => {
            let unit = match material {
                MaterialPreset::DiamondNm => "nN",
                MaterialPreset::SiliconMemsUm => "µN",
                MaterialPreset::PolymerMm => "mN",
            };
            (
                "Steric Stress",
                vec![
                    (Color::rgb(44, 59, 78), format!("0 {unit}")),
                    (Color::rgb(43, 158, 179), "Low".to_owned()),
                    (Color::rgb(234, 179, 72), "Moderate".to_owned()),
                    (Color::rgb(242, 92, 84), "Peak Load".to_owned()),
                ],
            )
        }
        ColorMode::Heat => (
            "Dissipation",
            vec![
                (Color::rgb(44, 59, 78), "Adiabatic".to_owned()),
                (Color::rgb(43, 158, 179), "< kT ln 2".to_owned()),
                (Color::rgb(234, 179, 72), "Elevated".to_owned()),
                (Color::rgb(242, 92, 84), "Hotspot".to_owned()),
            ],
        ),
        ColorMode::JamMargin => (
            "Jam Margin",
            vec![
                (Color::rgb(46, 199, 158), "Safe (μ ≥ 0.40)".to_owned()),
                (Color::rgb(234, 179, 72), "Marginal (0.25)".to_owned()),
                (Color::rgb(242, 92, 84), "Jam Risk (< 0.18)".to_owned()),
            ],
        ),
    };

    let mut row_items: Vec<View> = vec![label(title).caption().build()];
    for (col, txt) in swatches {
        let dot = View::new().with_style(move |s| {
            s.width(8.0)
                .height(8.0)
                .background(col)
                .corner_radius(Radius::Full)
                .flex_shrink(0.0)
        });
        row_items.push(
            hstack([dot, label(txt).caption().secondary().build()])
                .align(AlignItems::Center)
                .gap(Space::Px(4.0))
                .build(),
        );
    }

    if color_mode != ColorMode::Logic {
        let cb = Rc::clone(&on_select_mode);
        row_items.push(with_control_size(ControlSize::Small, || {
            button("Reset")
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || cb(ColorMode::Logic))
        }));
    }

    View::new()
        .with_style(|s| s.position(Position::Absolute).bottom(12.0).left(12.0))
        .child(
            hstack(row_items)
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .with_style(move |s| {
                    s.padding_inline(Space::Sm)
                        .padding_block(Space::Px(5.0))
                        .background(tc.surface_elevated.with_alpha(0.90))
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Md)
                }),
        )
        .key("steric-viewport-lens-legend")
}

/// Builds a floating top-center pill banner whenever Rod or Clock-Phase isolation is active.
#[must_use]
pub fn build_isolation_banner(summary: &str, on_clear: Rc<dyn Fn()>) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let card = with_control_size(ControlSize::Small, || {
        hstack([
            icon(icons::EYE)
                .size(14.0)
                .color(tc.primary)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            badge("ISOLATED").variant(BadgeVariant::Info).build(),
            label(summary).caption().build(),
            button("Show All")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || on_clear()),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(4.0))
                .background(tc.surface_elevated.with_alpha(0.94))
                .border(1.0, tc.primary.with_alpha(0.65))
                .corner_radius(Radius::Md)
        })
    });

    View::new()
        .with_style(|s| s.position(Position::Absolute).bottom(50.0).left(12.0))
        .child(card)
        .key("steric-isolation-banner")
}

/// Builds the bottom-right floating **Architectural Block Jump Strip** shown on large circuits
/// (`>= 1,000` rods) so users can navigate directly to functional subsystems in one click.
#[must_use]
pub fn build_block_jump_strip(
    blocks: &[CircuitBlockRegion],
    on_jump: Rc<dyn Fn(usize)>,
) -> Option<View> {
    if blocks.is_empty() {
        return None;
    }
    let tc = ThemeContext::current_theme().colors().clone();
    let row = with_control_size(ControlSize::Small, || {
        let mut items: Vec<View> = Vec::with_capacity(blocks.len() + 1);
        items.push(
            label("Blocks")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.padding_inline(Space::Px(4.0)).flex_shrink(0.0)),
        );
        for (idx, blk) in blocks.iter().enumerate() {
            let cb = Rc::clone(&on_jump);
            items.push(
                lumina_ui::overlay::Tooltip::new(blk.tooltip.clone())
                    .trigger(
                        button(blk.label.clone())
                            .variant(ButtonVariant::Ghost)
                            .build()
                            .on_click(move || cb(idx))
                            .key(format!("steric-block-jump-{idx}"))
                            .with_style(|s| s.flex_shrink(0.0)),
                    )
                    .build(),
            );
        }
        hstack(items)
            .align(AlignItems::Center)
            .gap(Space::Px(2.0))
            .build()
            .with_style(move |s| {
                s.padding_inline(Space::Xs)
                    .padding_block(Space::Px(3.0))
                    .background(tc.surface_elevated.with_alpha(0.90))
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Md)
            })
    });

    Some(
        View::new()
            .with_style(|s| s.position(Position::Absolute).bottom(12.0).right(12.0))
            .child(row)
            .key("steric-block-jump-strip"),
    )
}

/// Builds the cursor-anchored **3D Right-Click Rod Context Menu**.
#[must_use]
pub fn build_rod_context_menu(ctx: &RodContextMenu, cb: RodContextCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let rod_idx = ctx.rod_idx;
    let rod_phase = ctx.rod_phase;
    let rod_name = ctx.rod_name.clone();

    let mut items: Vec<View> = vec![
        hstack([
            label(format!("#{rod_idx} {}", ctx.rod_name))
                .caption()
                .monospace()
                .truncate()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            badge(format!("φ{rod_phase}")).build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(|s| s.padding_inline(Space::Sm).padding_block(Space::Px(3.0)))
        .fill_width(),
        divider().build(),
    ];

    let icon_col = tc.text_secondary;
    let menu_btn = |key_suffix: &str, text: String, icon_src, on_click: Box<dyn Fn()>| {
        let accessible_label = text.clone();
        let row_content = hstack([
            icon(icon_src)
                .size(13.0)
                .color(icon_col)
                .build()
                .with_style(|s| s.width(15.0).flex_shrink(0.0)),
            label(text)
                .caption()
                .truncate()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .fill_width();

        interactive_surface(row_content)
            .key(format!("steric-ctx-{key_suffix}"))
            .role(Role::MenuItem)
            .label(accessible_label)
            .padding_vh(Space::Px(5.0), Space::Sm)
            .corner_radius(Radius::Sm)
            .on_click(on_click)
            .build()
            .fill_width()
    };

    items.push(menu_btn(
        "focus",
        "Focus Camera on Rod".to_owned(),
        icons::CROSSHAIR,
        Box::new({
            let f = Rc::clone(&cb.on_focus);
            let d = Rc::clone(&cb.on_dismiss);
            move || {
                d();
                f(rod_idx);
            }
        }),
    ));

    items.push(menu_btn(
        "isolate-neighbors",
        format!("Isolate + {} Interlock Neighbors", ctx.neighbor_count),
        icons::EYE,
        Box::new({
            let f = Rc::clone(&cb.on_isolate_neighbors);
            let d = Rc::clone(&cb.on_dismiss);
            move || {
                d();
                f(rod_idx);
            }
        }),
    ));

    items.push(menu_btn(
        "isolate-phase",
        format!("Isolate Clock Phase φ{rod_phase}"),
        icons::LAYERS,
        Box::new({
            let f = Rc::clone(&cb.on_isolate_phase);
            let d = Rc::clone(&cb.on_dismiss);
            move || {
                d();
                f(rod_phase);
            }
        }),
    ));

    if ctx.has_isolation {
        items.push(menu_btn(
            "show-all",
            "Show All Rods".to_owned(),
            icons::RESET,
            Box::new({
                let f = Rc::clone(&cb.on_show_all);
                let d = Rc::clone(&cb.on_dismiss);
                move || {
                    d();
                    f();
                }
            }),
        ));
    }

    if ctx.rod_role == RodRole::Input {
        items.push(divider().build());
        items.push(menu_btn(
            "toggle-input",
            "Toggle Input State (0 ↔ 1)".to_owned(),
            icons::SPARKLES,
            Box::new({
                let f = Rc::clone(&cb.on_toggle_input);
                let d = Rc::clone(&cb.on_dismiss);
                move || {
                    d();
                    f(rod_name.clone());
                }
            }),
        ));
    }

    items.push(divider().build());
    items.push(menu_btn(
        "toggle-pin",
        if ctx.is_pinned {
            "Unpin from Signal Analyzer".to_owned()
        } else {
            "Pin to Signal Analyzer".to_owned()
        },
        icons::PIN,
        Box::new({
            let f = Rc::clone(&cb.on_toggle_pin);
            let d = Rc::clone(&cb.on_dismiss);
            move || {
                d();
                f(rod_idx);
            }
        }),
    ));
    items.push(menu_btn(
        "open-timeline",
        "Inspect in Timeline".to_owned(),
        icons::ACTIVITY,
        Box::new({
            let f = Rc::clone(&cb.on_open_timeline);
            let d = Rc::clone(&cb.on_dismiss);
            move || {
                d();
                f(rod_idx);
            }
        }),
    ));

    let left = ctx.x.clamp(12.0, 520.0);
    let top = ctx.y.clamp(12.0, 320.0);

    View::new()
        .with_style(move |s| s.position(Position::Absolute).left(left).top(top))
        .child(
            vstack(items)
                .gap(Space::Px(2.0))
                .padding(Space::Xs)
                .build()
                .with_style(move |s| {
                    s.width(248.0)
                        .background(tc.surface_elevated.with_alpha(0.97))
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Md)
                }),
        )
        .key("steric-3d-context-menu")
}
