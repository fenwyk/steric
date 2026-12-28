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
use steric_sim::{MaterialPreset, RodRole};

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
        .with_style(|s| s.position(Position::Absolute).top(48.0).left(12.0))
        .child(card)
        .key("steric-isolation-banner")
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
