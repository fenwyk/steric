//! Unified **Export & Tapeout Modal (`⌘E`)** consolidating 3D-printable STL kits, `PDK-2` SOI
//! Silicon MEMS GDSII/SVG masks, Circuit JSON, `.steric` project bundles, and one-click
//! **Engineering Review Packages (`⇧⌘P`)** with off-thread writing and GPU PNG renders.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Signal, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, ScrollController, badge, button, dialog_shell,
    scroll_view, slider, toggle, with_control_size,
};

use crate::icons;

/// Reactive state owned by the unified Export & Tapeout modal.
#[derive(Clone)]
pub struct ExportDialogState {
    /// Whether the Export modal is currently open.
    pub open: Signal<bool>,
    /// Scroll controller for the export cards.
    pub scroll: ScrollController,
    /// Printable STL scale (`mm` per stroke unit).
    pub stl_mm_per_stroke: Signal<f32>,
    /// Printable STL sliding clearance (`mm`).
    pub stl_clearance_mm: Signal<f32>,
    /// Bottom-face 45° elephant-foot chamfer (`mm`).
    pub stl_chamfer_mm: Signal<f32>,
    /// Include companion clearance test coupon plate in split-plate kits.
    pub include_coupon: Signal<bool>,
    /// Emboss raised 3D relief pin & frame labels (`A`, `B`, `OUT`, `BASE`, `CAP`) onto STLs.
    pub emboss_pin_labels: Signal<bool>,
    /// Include split-plate STLs inside the Engineering Review Package.
    pub pkg_include_plates: Signal<bool>,
}

impl ExportDialogState {
    /// Initializes default desktop-fab export parameters.
    #[must_use]
    pub fn new() -> Self {
        Self {
            open: Signal::new(false),
            scroll: ScrollController::new(0.0, 0.0),
            stl_mm_per_stroke: Signal::new(4.0_f32),
            stl_clearance_mm: Signal::new(0.25_f32),
            stl_chamfer_mm: Signal::new(0.30_f32),
            include_coupon: Signal::new(true),
            emboss_pin_labels: Signal::new(true),
            pkg_include_plates: Signal::new(false),
        }
    }
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self::new()
    }
}

/// Action callbacks wired into the Export & Tapeout modal.
pub struct ExportDialogCallbacks {
    /// Export full Engineering Review Package (off-thread + GPU PNG renders).
    pub on_export_review_package: Rc<dyn Fn()>,
    /// Save unified `.steric` project bundle.
    pub on_save_project: Rc<dyn Fn()>,
    /// Export standalone `CircuitSpec` JSON.
    pub on_export_circuit_json: Rc<dyn Fn()>,
    /// Export single assembled printable STL.
    pub on_export_single_stl: Rc<dyn Fn()>,
    /// Export flat-bed split-plate STL kit.
    pub on_export_split_plates: Rc<dyn Fn()>,
    /// Export `PDK-2` binary GDSII v6.0 mask stream (`.gds`).
    pub on_export_gdsii: Rc<dyn Fn()>,
    /// Export `PDK-2` multi-layer SVG mask sheet (`.svg`).
    pub on_export_svg_masks: Rc<dyn Fn()>,
}

/// Builds the lazy Export & Tapeout modal when `st.open` is `true`.
pub fn build_export_modal(
    st: &ExportDialogState,
    circuit_label: String,
    rod_count: usize,
    cb: Rc<ExportDialogCallbacks>,
) -> Option<View> {
    if !st.open.get() {
        return None;
    }
    let st_c = st.clone();
    let open_cancel = st.open.clone();
    let modal = Modal::new(&st.open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(move || open_cancel.set(false))
        .content(move || build_export_shell(&st_c, &circuit_label, rod_count, Rc::clone(&cb)))
        .build();
    Some(modal)
}

/// Builds the inner `dialog_shell` for the Export & Tapeout modal (exposed for headless tests).
pub fn build_export_shell(
    st: &ExportDialogState,
    circuit_label: &str,
    rod_count: usize,
    cb: Rc<ExportDialogCallbacks>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let cur_mm = st.stl_mm_per_stroke.get();
    let cur_clr = st.stl_clearance_mm.get();
    let cur_chm = st.stl_chamfer_mm.get();

    let card_style = move |v: View| {
        v.with_style(move |s| {
            s.padding(Space::Sm)
                .background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Md)
        })
        .fill_width()
    };

    let body = with_control_size(ControlSize::Small, || {
        let open_pkg = st.open.clone();
        let cb_pkg = Rc::clone(&cb);
        let review_card = card_style(
            vstack([
                hstack([
                    label("Engineering Review Package").body().build(),
                    spacer().into(),
                    badge("REPORT.md + PNGs + Artifacts")
                        .variant(BadgeVariant::Success)
                        .build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
                label("Exports a self-contained folder with Markdown & JSON reports, DRC audit, First-Law & Landauer telemetry, 3D GPU PNG renders, circuit JSON, HDL source, and MEMS masks.")
                    .caption()
                    .secondary()
                    .build(),
                hstack([
                    label("Include split-plate STLs (circuits ≤ 1,000 rods)")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&st.pkg_include_plates, "").build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .fill_width(),
                button("Export Engineering Package…")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::EXPORT)
                    .build()
                    .on_click(move || {
                        open_pkg.set(false);
                        (cb_pkg.on_export_review_package)();
                    })
                    .fill_width(),
            ])
            .gap(Space::Xs)
            .build(),
        );

        let open_proj = st.open.clone();
        let cb_proj = Rc::clone(&cb);
        let open_json = st.open.clone();
        let cb_json = Rc::clone(&cb);
        let project_card = card_style(
            vstack([
                label("Project & Interchange").body().build(),
                label("Save a full .steric project (circuit, HDL/Janus source, calibrated material, camera bookmarks, sweeps) or a standalone CircuitSpec JSON.")
                    .caption()
                    .secondary()
                    .build(),
                hstack([
                    button("Save Project (.steric)…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::SAVE)
                        .build()
                        .on_click(move || {
                            open_proj.set(false);
                            (cb_proj.on_save_project)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                    button("Export Circuit JSON…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::EXPORT)
                        .build()
                        .on_click(move || {
                            open_json.set(false);
                            (cb_json.on_export_circuit_json)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            ])
            .gap(Space::Xs)
            .build(),
        );

        let open_stl = st.open.clone();
        let cb_stl = Rc::clone(&cb);
        let open_plates = st.open.clone();
        let cb_plates = Rc::clone(&cb);
        let stl_card = card_style(
            vstack([
                hstack([
                    label("Desktop Fab — 3D-Printable STL Kits").body().build(),
                    spacer().into(),
                    badge("Watertight Manifold")
                        .variant(BadgeVariant::Info)
                        .build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
                hstack([
                    label("Print scale").caption().secondary().build(),
                    spacer().into(),
                    label(format!("{cur_mm:.1} mm/stroke"))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ])
                .build()
                .fill_width(),
                slider(&st.stl_mm_per_stroke)
                    .key("export-stl-scale")
                    .range(2.0, 8.0)
                    .build()
                    .with_style(|s| s.min_height(18.0)),
                hstack([
                    label("Sliding clearance").caption().secondary().build(),
                    spacer().into(),
                    label(format!("{cur_clr:.2} mm"))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ])
                .build()
                .fill_width(),
                slider(&st.stl_clearance_mm)
                    .key("export-stl-clearance")
                    .range(0.10, 0.50)
                    .build()
                    .with_style(|s| s.min_height(18.0)),
                hstack([
                    label("Elephant-foot chamfer").caption().secondary().build(),
                    spacer().into(),
                    label(format!("{cur_chm:.2} mm"))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ])
                .build()
                .fill_width(),
                slider(&st.stl_chamfer_mm)
                    .key("export-stl-chamfer")
                    .range(0.0, 0.60)
                    .build()
                    .with_style(|s| s.min_height(18.0)),
                hstack([
                    label("Include 0.15 / 0.25 / 0.35 mm clearance gauge coupon")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&st.include_coupon, "").build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .fill_width(),
                hstack([
                    label("Emboss raised 3D pin & frame labels (A, B, OUT, BASE, CAP)")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&st.emboss_pin_labels, "").build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build()
                .fill_width(),
                hstack([
                    button("Single Assembly STL…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::EXPORT)
                        .build()
                        .on_click(move || {
                            open_stl.set(false);
                            (cb_stl.on_export_single_stl)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                    button("Flat-Bed Split Plates…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::LAYERS)
                        .build()
                        .on_click(move || {
                            open_plates.set(false);
                            (cb_plates.on_export_split_plates)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            ])
            .gap(Space::Xs)
            .build(),
        );

        let open_gds = st.open.clone();
        let cb_gds = Rc::clone(&cb);
        let open_svg = st.open.clone();
        let cb_svg = Rc::clone(&cb);
        let mems_card = card_style(
            vstack([
                hstack([
                    label("PDK-2 SOI Silicon MEMS Foundry Masks").body().build(),
                    spacer().into(),
                    badge("5-Layer GDSII v6.0").variant(BadgeVariant::Info).build(),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
                label("1 nm database unit covering Device Si (1/0), Folded Flexures (2/0), Comb Drives (3/0), Release Vias (4/0), and Seal Ring (5/0).")
                    .caption()
                    .secondary()
                    .build(),
                hstack([
                    button("Export Binary GDSII (.gds)…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::EXPORT)
                        .build()
                        .on_click(move || {
                            open_gds.set(false);
                            (cb_gds.on_export_gdsii)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                    button("Export Mask Sheet (.svg)…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::EXPORT)
                        .build()
                        .on_click(move || {
                            open_svg.set(false);
                            (cb_svg.on_export_svg_masks)();
                        })
                        .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            ])
            .gap(Space::Xs)
            .build(),
        );

        let content = vstack([
            review_card,
            project_card,
            divider().build(),
            stl_card,
            mems_card,
        ])
        .gap(Space::Sm)
        .build()
        .with_style(|s| s.padding_right(Space::Md))
        .fill_width();

        scroll_view(content)
            .controller(&st.scroll)
            .key_prefix("steric-export-scroll")
            .fill()
            .build()
    });

    let open_close = st.open.clone();
    dialog_shell("Export & Tapeout", body)
        .subtitle(format!("{circuit_label} · {rod_count} rods"))
        .body_padding(Space::Md)
        .size(620.0, 560.0)
        .cancel_label("Close")
        .on_cancel(clone!([open_close], move || open_close.set(false)))
        .build()
}
