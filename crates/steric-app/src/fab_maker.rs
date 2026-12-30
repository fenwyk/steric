//! Maker-First **"Print & Crank" Desktop Fab Studio** (`Fab` workbench mode / Drawer Tab 6).
//!
//! Unifies three hands-on desktop-3D-printing workflows directly below the live 3D viewport:
//! 1. **Print & Jam Margin** — multi-friction Stribeck–Coulomb sweep (`μs ∈ [0.15, 0.45]`),
//!    per-rod 3D Jam Margin Heatmap toggle, clickable worst-margin rods, and flat-bed BOM.
//! 2. **30-Second Printer Calibration Wizard** — one-click clearance coupon export, gauge slot
//!    selection (`0.15 / 0.25 / 0.35 mm`), tilt-angle breakaway input, and live `CalibratedMaterial`
//!    fitting via `steric_sim::calibrate_from_maker_wizard`.
//! 3. **Step-by-Step Assembly Guide (1–5)** — numbered build steps synchronized live with the
//!    3D viewport's Explode Assembly factor (`0% → 100%`) plus `ASSEMBLY_GUIDE.md` export.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Signal, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, TextFieldState, badge, button, interactive_surface,
    segmented_control, text_input, with_control_size,
};
use steric_eda::{AssemblyGuideStep, Pdk2OverlapAudit, Pdk2ProcessStack, SplitPlateSummary};
use steric_sim::{
    JamMarginReport, JamVerdict, MemsCoating, MemsReliabilityReport, MemsVerdict,
    POLYMER_PLA_SLEEVE_PRELOAD_N, effective_sleeve_preload_n, format_duration_human,
    format_force_si, format_freq_si,
};

use crate::icons;
use crate::renderer::ColorMode;

/// Snapshot of Fab & Maker Studio state rendered in Drawer Tab 6 (isolated from 10 Hz `hud_tick`).
#[derive(Debug, Clone)]
pub struct FabMakerSnapshot {
    /// Whether flat Z=0 build-plate preview is active.
    pub build_plate_preview: bool,
    /// Current vertical explosion factor (`0.0..=1.0`).
    pub explode_factor: f32,
    /// Active 3D visualization lens (`ColorMode::JamMargin` highlights jam risk in 3D).
    pub color_mode: ColorMode,
    /// True when Silicon MEMS (`µm`) scale is active.
    pub is_mems_scale: bool,
    /// Flat-bed split-plate BOM entries at current scale and clearance.
    pub plates: Vec<SplitPlateSummary>,
    /// Active STL channel clearance in millimeters (`0.15..=0.45`).
    pub clearance_mm: f32,
    /// Active STL scale in millimeters per stroke unit.
    pub mm_per_stroke: f32,
    /// Whether raised embossed pin labels are enabled on STL export.
    pub emboss_pin_labels: bool,
    /// Cached result of the latest Jam-Margin & Tolerance Envelope Sweep.
    pub jam_report: Option<JamMarginReport>,
    /// Clearance offset (`mm`) configured for the Jam-Margin sweep (`-0.05 / 0.0 / +0.05`).
    pub jam_clearance_offset_mm: f64,
    /// Selected tightest smooth clearance slot (`0.15 / 0.25 / 0.35 mm`) in Calibration Wizard.
    pub cal_clearance_mm: f32,
    /// Measured incline breakaway slip angle (`degrees`) in Calibration Wizard.
    pub cal_slip_angle_deg: f64,
    /// Name of currently applied calibrated printer/material profile, if any.
    pub active_calibrated_label: Option<String>,
    /// Generated 5-step numbered mechanical assembly guide for the active circuit.
    pub assembly_steps: Vec<AssemblyGuideStep>,
    /// Currently selected assembly step index (`0..5`).
    pub active_assembly_step: usize,
    /// Selected `PDK-2` foundry process stack (`MultiPolySurface` vs `PlanarSoi`).
    pub pdk2_stack: Pdk2ProcessStack,
    /// Live 2D mask overlap & planar-crossover audit for `pdk2_stack`.
    pub pdk2_overlap: Pdk2OverlapAudit,
    /// Selected MEMS sidewall coating / non-contact architecture.
    pub mems_coating: MemsCoating,
    /// Live MEMS flexure fatigue, stiction, and Archard wear reliability report.
    pub mems_report: MemsReliabilityReport,
}

/// Interactive callbacks wired into the Maker Fab Studio panel.
pub struct FabMakerCallbacks {
    /// Toggle flat Z=0 Build-Plate Preview.
    pub on_toggle_build_plate: Rc<dyn Fn()>,
    /// Set vertical Explode Assembly factor directly (`0.0`, `0.5`, `1.0`).
    pub on_set_explode: Rc<dyn Fn(f32)>,
    /// Run a Jam-Margin & Tolerance Envelope Sweep on the active circuit.
    pub on_run_jam_sweep: Rc<dyn Fn()>,
    /// Select tolerance offset (`-0.05`, `0.0`, `+0.05 mm`) for the Jam-Margin sweep.
    pub on_set_jam_offset: Rc<dyn Fn(f64)>,
    /// Toggle the 3D Jam Margin Heatmap color lens (auto-running a sweep if needed).
    pub on_toggle_jam_heatmap: Rc<dyn Fn()>,
    /// Focus and isolate a specific rod in 3D from the worst-margin list.
    pub on_focus_rod: Rc<dyn Fn(usize)>,
    /// Export standalone `plate_clearance_coupon.stl` for the 30-second printer test.
    pub on_export_coupon_stl: Rc<dyn Fn()>,
    /// Select tightest smooth slot (`0.15`, `0.25`, `0.35 mm`) in Calibration Wizard.
    pub on_set_cal_clearance: Rc<dyn Fn(f32)>,
    /// Adjust measured tilt breakaway slip angle (`degrees`) in Calibration Wizard.
    pub on_set_cal_angle: Rc<dyn Fn(f64)>,
    /// Fit and apply the calibrated `PolymerMm` printer profile + re-run jam sweep.
    pub on_apply_calibration: Rc<dyn Fn(String)>,
    /// Select a numbered assembly step (`0..5`), syncing the 3D Explode Assembly view.
    pub on_select_assembly_step: Rc<dyn Fn(usize)>,
    /// Export `ASSEMBLY_GUIDE.md` directly to disk.
    pub on_export_assembly_guide: Rc<dyn Fn()>,
    /// Select `PDK-2` process stack (`MultiPolySurface` vs `PlanarSoi`).
    pub on_select_pdk2_stack: Rc<dyn Fn(Pdk2ProcessStack)>,
    /// Select MEMS sidewall coating for tribology/endurance analysis.
    pub on_select_mems_coating: Rc<dyn Fn(MemsCoating)>,
    /// Export binary GDSII v6.0 mask using the active `Pdk2ProcessStack`.
    pub on_export_gdsii: Rc<dyn Fn()>,
    /// Export color-coded multi-layer SVG mask sheet using the active `Pdk2ProcessStack`.
    pub on_export_svg_masks: Rc<dyn Fn()>,
    /// Switch active scale to `PDK-2` Silicon MEMS (`µm`).
    pub on_switch_mems: Rc<dyn Fn()>,
    /// Open the unified Export & Tapeout modal (`⌘E`).
    pub on_open_export: Rc<dyn Fn()>,
    /// Export full Engineering Review Package (`⇧⌘P`).
    pub on_export_review: Rc<dyn Fn()>,
}

/// Builds the full **Maker Print & Crank Fab Studio** docked inside Drawer Tab 6.
pub fn build_fab_maker_panel(
    snap: &FabMakerSnapshot,
    subtab: &Signal<usize>,
    profile_field: &TextFieldState,
    cb: FabMakerCallbacks,
) -> View {
    let active_tab = subtab.get();
    let is_heatmap = snap.color_mode == ColorMode::JamMargin;

    let top_bar = with_control_size(ControlSize::Small, || {
        let on_plate = Rc::clone(&cb.on_toggle_build_plate);
        let on_heat = Rc::clone(&cb.on_toggle_jam_heatmap);
        let on_exp = Rc::clone(&cb.on_open_export);
        let on_rev = Rc::clone(&cb.on_export_review);
        let exp0 = Rc::clone(&cb.on_set_explode);
        let exp50 = Rc::clone(&cb.on_set_explode);
        let exp100 = Rc::clone(&cb.on_set_explode);

        hstack([
            segmented_control(
                &[
                    "Print & Jam Margin",
                    "30s Calibration",
                    "Assembly (1–5)",
                    "PDK-2 MEMS & Tribology",
                ],
                subtab,
            )
            .size(ControlSize::Small)
            .build(),
            lumina_ui::layout::Divider::vertical()
                .build()
                .with_style(|s| s.height(18.0).flex_shrink(0.0)),
            button(if snap.build_plate_preview {
                "Exit Build Plate"
            } else {
                "Build Plate (Z=0)"
            })
            .variant(if snap.build_plate_preview {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .icon(icons::LAYERS)
            .build()
            .on_click(move || on_plate()),
            button("0%")
                .variant(if snap.explode_factor < 0.05 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp0(0.0)),
            button("50%")
                .variant(if (snap.explode_factor - 0.5).abs() < 0.15 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp50(0.5)),
            button("100%")
                .variant(if snap.explode_factor > 0.85 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp100(1.0)),
            button(if is_heatmap {
                "Exit 3D Jam Heatmap"
            } else {
                "3D Jam Heatmap"
            })
            .variant(if is_heatmap {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .icon(icons::FLAME)
            .build()
            .on_click(move || on_heat())
            .key("fab-jam-heatmap-btn"),
            spacer().into(),
            button("Export…")
                .variant(ButtonVariant::Secondary)
                .icon(icons::EXPORT)
                .build()
                .on_click(move || on_exp()),
            button("Review Package…")
                .variant(ButtonVariant::Primary)
                .icon(icons::SAVE)
                .build()
                .on_click(move || on_rev()),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let content = match active_tab {
        1 => build_calibration_wizard_tab(snap, profile_field, &cb),
        2 => build_assembly_guide_tab(snap, &cb),
        3 => build_pdk2_mems_tribology_tab(snap, &cb),
        _ => build_jam_margin_and_bom_tab(snap, &cb),
    };

    vstack([top_bar, content])
        .gap(Space::Sm)
        .padding(Space::Sm)
        .build()
        .key("steric-fab-maker-studio")
        .fill_width()
        .fill_height()
}

fn build_jam_margin_and_bom_tab(snap: &FabMakerSnapshot, cb: &FabMakerCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let on_run = Rc::clone(&cb.on_run_jam_sweep);

    let verdict_badge = match &snap.jam_report {
        None => badge("Not Yet Swept")
            .variant(BadgeVariant::Default)
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
        Some(rep) => {
            let v = match rep.verdict {
                JamVerdict::PrintReady => BadgeVariant::Success,
                JamVerdict::Marginal => BadgeVariant::Warning,
                JamVerdict::LikelyJam => BadgeVariant::Error,
            };
            badge(rep.verdict.label())
                .variant(v)
                .build()
                .with_style(|s| s.flex_shrink(0.0))
        }
    };

    let make_off_btn = |offset: f64, text: &'static str| {
        let on_off = Rc::clone(&cb.on_set_jam_offset);
        let active = (snap.jam_clearance_offset_mm - offset).abs() < 1.0e-3;
        button(text)
            .variant(if active {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Ghost
            })
            .build()
            .on_click(move || on_off(offset))
    };

    let sweep_hdr = with_control_size(ControlSize::Small, || {
        hstack([
            label("Jam-Margin & Tolerance Envelope").body().build(),
            verdict_badge,
            spacer().into(),
            make_off_btn(-0.05, "−0.05 Tight"),
            make_off_btn(0.0, "0.00 Nom"),
            make_off_btn(0.05, "+0.05 Loose"),
            button("Run Sweep")
                .variant(ButtonVariant::Primary)
                .icon(icons::PLAY)
                .build()
                .on_click(move || on_run())
                .key("fab-run-jam-sweep-btn"),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let mut jam_rows: Vec<View> = vec![sweep_hdr];
    if let Some(rep) = &snap.jam_report {
        let summary_line = hstack([label(format!(
            "Max Safe μs = {:.2} · Recommended Clearance {:.2} mm · Effective Preload {}",
            rep.max_circuit_safe_mu,
            rep.recommended_clearance_mm,
            format_force_si(
                rep.points
                    .first()
                    .map_or(POLYMER_PLA_SLEEVE_PRELOAD_N, |p| p.effective_preload_n)
            ),
        ))
        .caption()
        .monospace()
        .secondary()
        .truncate()
        .build()
        .with_style(|s| s.flex_grow(1.0).min_width(0.0))])
        .align(AlignItems::Center)
        .build()
        .fill_width();
        jam_rows.push(summary_line);

        // Friction envelope bars across swept μs points.
        let mut cols: Vec<View> = Vec::with_capacity(rep.points.len());
        for pt in &rep.points {
            let pct = (pt.pass_fraction * 100.0).round() as usize;
            let bar_col = if pt.pass_fraction >= 0.99 {
                tc.success
            } else if pt.pass_fraction >= 0.65 {
                tc.warning
            } else {
                tc.error
            };
            let fill_frac = pt.pass_fraction.clamp(0.06, 1.0) as f32;
            let rem_frac = (1.0 - fill_frac).max(0.0);
            cols.push(
                vstack([
                    hstack([
                        label(format!("μs {:.2}", pt.mu_s))
                            .caption()
                            .monospace()
                            .build(),
                        spacer().into(),
                        label(format!("{pct}%"))
                            .caption()
                            .monospace()
                            .color(accessible_ink(bar_col, tc.surface_elevated, 4.5))
                            .build(),
                    ])
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                    hstack([
                        View::new().with_style(move |s| {
                            s.flex_grow(fill_frac)
                                .flex_basis(0.0)
                                .height(6.0)
                                .background(bar_col)
                                .corner_radius(Radius::Sm)
                        }),
                        View::new()
                            .with_style(move |s| s.flex_grow(rem_frac).flex_basis(0.0).height(6.0)),
                    ])
                    .gap(Space::None)
                    .build()
                    .with_style(move |s| {
                        s.height(6.0)
                            .background(tc.background)
                            .corner_radius(Radius::Sm)
                    })
                    .fill_width(),
                    label(format!(
                        "{}/{} · {}",
                        pt.passed_rods,
                        pt.total_active_rods,
                        format_force_si(pt.peak_force_n)
                    ))
                    .caption()
                    .monospace()
                    .secondary()
                    .truncate()
                    .build(),
                ])
                .gap(Space::Px(3.0))
                .padding(Space::Xs)
                .build()
                .with_style(move |s| {
                    s.flex(1.0)
                        .min_width(0.0)
                        .background(tc.surface_elevated)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                }),
            );
        }
        jam_rows.push(
            hstack(cols)
                .align(AlignItems::Stretch)
                .gap(Space::Xs)
                .build()
                .fill_width(),
        );

        // Top 3 tightest-margin clickable rods to inspect & isolate in 3D.
        let mut worst: Vec<_> = rep.rods.iter().collect();
        worst.sort_by(|a, b| b.jam_risk.total_cmp(&a.jam_risk));
        let mut tight_chips: Vec<View> = vec![
            label("Tightest Rods:")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        ];
        for r in worst.into_iter().take(3) {
            let ridx = r.rod_idx;
            let focus = Rc::clone(&cb.on_focus_rod);
            let risk_col = if r.jam_risk >= 0.65 {
                tc.error
            } else if r.jam_risk >= 0.30 {
                tc.warning
            } else {
                tc.success
            };
            tight_chips.push(with_control_size(ControlSize::Small, || {
                interactive_surface(
                    hstack([
                        View::new().with_style(move |s| {
                            s.width(7.0)
                                .height(7.0)
                                .background(risk_col)
                                .corner_radius(Radius::Full)
                                .flex_shrink(0.0)
                        }),
                        label(format!("{} (μ≤{:.2})", r.rod_name, r.max_safe_mu))
                            .caption()
                            .monospace()
                            .build(),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Px(4.0))
                    .build(),
                )
                .key(format!("fab-worst-rod-{ridx}"))
                .label(format!("Focus {} in 3D", r.rod_name))
                .padding_vh(Space::Px(2.0), Space::Xs)
                .corner_radius(Radius::Sm)
                .on_click(move || focus(ridx))
                .build()
            }));
        }
        jam_rows.push(
            hstack(tight_chips)
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
        );
    } else {
        jam_rows.push(
            label(
                "Click Run Sweep (or 3D Jam Heatmap) to test this mechanism across μs = 0.15..0.45 in Stribeck–Coulomb PLA physics and highlight binding rods directly in 3D.",
            )
            .caption()
            .secondary()
            .build(),
        );
    }

    let jam_card = vstack(jam_rows)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.45)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        });

    // Right column: Desktop Fab Print Plate BOM + Embossed Label Status.
    let all_fit = !snap.plates.is_empty() && snap.plates.iter().all(|p| p.fits_220mm_bed);
    let mut bom_rows = vec![
        hstack([
            label("Build-Plate BOM").body().build(),
            spacer().into(),
            badge(if all_fit {
                "≤ 220×220 mm"
            } else {
                "Check Bed Fit"
            })
            .variant(if all_fit {
                BadgeVariant::Success
            } else {
                BadgeVariant::Warning
            })
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
    ];
    for p in &snap.plates {
        bom_rows.push(
            hstack([
                label(&p.label)
                    .caption()
                    .truncate()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label(format!("{:.0}×{:.0} mm", p.width_mm, p.depth_mm))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );
    }
    bom_rows.push(divider().build());
    bom_rows.push(
        hstack([
            label(format!(
                "{:.1} mm/stroke · {:.2} mm clr · Labels {}",
                snap.mm_per_stroke,
                snap.clearance_mm,
                if snap.emboss_pin_labels { "ON" } else { "Off" }
            ))
            .caption()
            .monospace()
            .secondary()
            .truncate()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            with_control_size(ControlSize::Small, || {
                let on_mems = Rc::clone(&cb.on_switch_mems);
                if snap.is_mems_scale {
                    badge("PDK-2 MEMS")
                        .variant(BadgeVariant::Info)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0))
                } else {
                    button("PDK-2 MEMS")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_mems())
                }
            }),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );

    let bom_card = vstack(bom_rows)
        .gap(Space::Px(3.0))
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.0)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        });

    hstack([jam_card, bom_card])
        .align(AlignItems::Stretch)
        .gap(Space::Sm)
        .build()
        .fill_width()
}

fn build_calibration_wizard_tab(
    snap: &FabMakerSnapshot,
    profile_field: &TextFieldState,
    cb: &FabMakerCallbacks,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let angle = snap.cal_slip_angle_deg.clamp(4.0, 55.0);
    let mu_s = angle.to_radians().tan();
    let mu_k = 0.78 * mu_s;
    let preload_n = effective_sleeve_preload_n(
        POLYMER_PLA_SLEEVE_PRELOAD_N,
        f64::from(snap.cal_clearance_mm) - 0.25,
    );

    let step1 = {
        let on_coupon = Rc::clone(&cb.on_export_coupon_stl);
        vstack([
            hstack([
                badge("Step 1")
                    .variant(BadgeVariant::Info)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                label("Print Clearance Coupon").body().build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build(),
            label(
                "Prints a 15-minute gauge block with 0.15 / 0.25 / 0.35 mm channels and a chamfered test slider (zero supports).",
            )
            .caption()
            .secondary()
            .build(),
            spacer().into(),
            with_control_size(ControlSize::Small, || {
                button("Export Coupon STL")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::EXPORT)
                    .build()
                    .on_click(move || on_coupon())
                    .key("fab-export-coupon-btn")
            }),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.0)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
    };

    let step2 = {
        let make_slot = |clr: f32, tag: &'static str| {
            let on_clr = Rc::clone(&cb.on_set_cal_clearance);
            let active = (snap.cal_clearance_mm - clr).abs() < 0.02;
            button(tag)
                .variant(if active {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .build()
                .on_click(move || on_clr(clr))
        };
        let dec_angle = Rc::clone(&cb.on_set_cal_angle);
        let inc_angle = Rc::clone(&cb.on_set_cal_angle);
        let p_smooth = Rc::clone(&cb.on_set_cal_angle);
        let p_std = Rc::clone(&cb.on_set_cal_angle);
        let p_matte = Rc::clone(&cb.on_set_cal_angle);

        vstack([
            hstack([
                badge("Step 2")
                    .variant(BadgeVariant::Info)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                label("Measure Slot & Tilt Slip").body().build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build(),
            with_control_size(ControlSize::Small, || {
                hstack([
                    label("Tightest smooth slot:")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                    make_slot(0.15, "0.15 mm"),
                    make_slot(0.25, "0.25 mm"),
                    make_slot(0.35, "0.35 mm"),
                ])
                .align(AlignItems::Center)
                .gap(Space::Px(4.0))
                .build()
            }),
            with_control_size(ControlSize::Small, || {
                hstack([
                    label("Tilt slip angle:")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                    button("−1°")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || dec_angle((angle - 1.0).max(6.0))),
                    badge(format!("{angle:.0}°"))
                        .variant(BadgeVariant::Info)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                    button("+1°")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || inc_angle((angle + 1.0).min(45.0))),
                    button("14° Silk")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || p_smooth(14.0)),
                    button("18° PLA")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || p_std(18.0)),
                    button("24° Matte")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || p_matte(24.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Px(4.0))
                .build()
            }),
            label(format!(
                "Fitted preview: μs = {mu_s:.3} · μk = {mu_k:.3} · Preload N₀ = {}",
                format_force_si(preload_n)
            ))
            .caption()
            .monospace()
            .secondary()
            .build(),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.45)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
    };

    let step3 = {
        let on_apply = Rc::clone(&cb.on_apply_calibration);
        let field_c = profile_field.clone();
        let active_tag = snap
            .active_calibrated_label
            .as_deref()
            .unwrap_or("Default PLA");
        vstack([
            hstack([
                badge("Step 3")
                    .variant(BadgeVariant::Success)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                label("Apply Printer Profile").body().build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build(),
            with_control_size(ControlSize::Small, || {
                text_input(profile_field)
                    .placeholder("Printer & filament name…")
                    .build()
                    .fill_width()
            }),
            label(format!("Active: {active_tag}"))
                .caption()
                .monospace()
                .secondary()
                .truncate()
                .build(),
            spacer().into(),
            with_control_size(ControlSize::Small, || {
                button("Apply Profile & Verify")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::CHECK_CIRCLE)
                    .build()
                    .on_click(move || {
                        let name = field_c.get_untracked();
                        on_apply(if name.trim().is_empty() {
                            "Custom Desktop Printer · PLA".to_owned()
                        } else {
                            name.trim().to_owned()
                        });
                    })
                    .key("fab-apply-calibration-btn")
                    .fill_width()
            }),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.05)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
    };

    hstack([step1, step2, step3])
        .align(AlignItems::Stretch)
        .gap(Space::Sm)
        .build()
        .key("steric-fab-calibration-wizard")
        .fill_width()
}

fn build_assembly_guide_tab(snap: &FabMakerSnapshot, cb: &FabMakerCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let total = snap.assembly_steps.len().max(1);
    let idx = snap.active_assembly_step.min(total - 1);

    let mut step_pills: Vec<View> = Vec::with_capacity(total + 3);
    for (i, step) in snap.assembly_steps.iter().enumerate() {
        let on_sel = Rc::clone(&cb.on_select_assembly_step);
        let active = i == idx;
        step_pills.push(with_control_size(ControlSize::Small, || {
            button(format!(
                "{}. {}",
                step.step_number,
                short_step_label(step.step_number)
            ))
            .variant(if active {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .build()
            .on_click(move || on_sel(i))
            .key(format!("fab-asm-step-{}", step.step_number))
        }));
    }
    step_pills.push(spacer().into());
    let on_prev = Rc::clone(&cb.on_select_assembly_step);
    let on_next = Rc::clone(&cb.on_select_assembly_step);
    let on_md = Rc::clone(&cb.on_export_assembly_guide);
    step_pills.push(with_control_size(ControlSize::Small, || {
        button("Prev")
            .variant(ButtonVariant::Ghost)
            .icon(icons::CHEVRON_LEFT)
            .disabled(idx == 0)
            .build()
            .on_click(move || on_prev(idx.saturating_sub(1)))
    }));
    step_pills.push(with_control_size(ControlSize::Small, || {
        button("Next")
            .variant(ButtonVariant::Secondary)
            .icon(icons::CHEVRON_RIGHT)
            .disabled(idx + 1 >= total)
            .build()
            .on_click(move || on_next((idx + 1).min(total - 1)))
    }));
    step_pills.push(with_control_size(ControlSize::Small, || {
        button("Export Guide (.md)")
            .variant(ButtonVariant::Ghost)
            .icon(icons::EXPORT)
            .build()
            .on_click(move || on_md())
    }));

    let nav_row = hstack(step_pills)
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width();

    let detail_card = if let Some(step) = snap.assembly_steps.get(idx) {
        let accent_bg = tinted_surface(tc.primary, tc.surface, 0.08, 0.22).background;
        vstack([
            hstack([
                badge(format!("Step {} of {total}", step.step_number))
                    .variant(BadgeVariant::Info)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                label(&step.title).subheading().build(),
                spacer().into(),
                badge(&step.plate_name)
                    .variant(BadgeVariant::Default)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
                badge(format!("Explode {:.0}%", step.recommended_explode * 100.0))
                    .variant(BadgeVariant::Success)
                    .build()
                    .with_style(|s| s.flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width(),
            label(&step.parts_summary)
                .caption()
                .monospace()
                .secondary()
                .build(),
            label(&step.instructions).body().build(),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.background(accent_bg)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
        .fill_width()
    } else {
        View::new()
    };

    vstack([nav_row, detail_card])
        .gap(Space::Sm)
        .build()
        .key("steric-fab-assembly-guide")
        .fill_width()
}

fn build_pdk2_mems_tribology_tab(snap: &FabMakerSnapshot, cb: &FabMakerCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let rep = &snap.mems_report;
    let ov = &snap.pdk2_overlap;

    // Left column: Honest PDK-2 Foundry Process Stack & 2D Inter-Polygon Overlap Audit.
    let on_multi = Rc::clone(&cb.on_select_pdk2_stack);
    let on_mumps = Rc::clone(&cb.on_select_pdk2_stack);
    let on_soi = Rc::clone(&cb.on_select_pdk2_stack);
    let on_gds = Rc::clone(&cb.on_export_gdsii);
    let on_svg = Rc::clone(&cb.on_export_svg_masks);
    let on_mems = Rc::clone(&cb.on_switch_mems);

    let stack_clean = ov.has_no_structural_shorts();
    let stack_badge = if stack_clean {
        badge("Zero Structural Shorts")
            .variant(BadgeVariant::Success)
            .build()
            .with_style(|s| s.flex_shrink(0.0))
    } else {
        badge(format!(
            "{} Planar Welds",
            ov.planar_xy_crossovers + ov.same_layer_shuttle_overlaps
        ))
        .variant(BadgeVariant::Error)
        .build()
        .with_style(|s| s.flex_shrink(0.0))
    };

    let stack_col = vstack([
        hstack([
            label("PDK-2 Foundry Stack & 2D DRC").body().build(),
            spacer().into(),
            stack_badge,
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
        with_control_size(ControlSize::Small, || {
            hstack([
                button("Multi-Poly (1/6/7)")
                    .variant(if snap.pdk2_stack == Pdk2ProcessStack::MultiPolySurface {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .build()
                    .on_click(move || on_multi(Pdk2ProcessStack::MultiPolySurface))
                    .key("pdk2-stack-multipoly-btn"),
                button("PolyMUMPs (45/49/51)")
                    .variant(if snap.pdk2_stack == Pdk2ProcessStack::PolyMumps {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .build()
                    .on_click(move || on_mumps(Pdk2ProcessStack::PolyMumps))
                    .key("pdk2-stack-polymumps-btn"),
                button("Planar SOI (1/0)")
                    .variant(if snap.pdk2_stack == Pdk2ProcessStack::PlanarSoi {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .build()
                    .on_click(move || on_soi(Pdk2ProcessStack::PlanarSoi))
                    .key("pdk2-stack-soi-btn"),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width()
        }),
        label(format!(
            "X/Y planar crossovers: {} · Flexure/comb 2D overlaps: {} · Metal bus traces: {}",
            ov.planar_xy_crossovers, ov.flexure_comb_overlaps, ov.metal_bus_traces
        ))
        .caption()
        .monospace()
        .secondary()
        .truncate()
        .build(),
        label(if ov.planar_xy_crossovers > 0 {
            "Planar single-layer SOI welds perpendicular X/Y rods together on Layer 1/0. Switch to Multi-Poly Surface or MEMSCAP PolyMUMPs Foundry."
        } else if snap.pdk2_stack == Pdk2ProcessStack::PolyMumps {
            "MEMSCAP PolyMUMPs Rev 14 stack: POLY0 (13/0), ANCHOR1 (43/0), POLY1 (45/0 X-shuttles), VIA (48/0), POLY2 (49/0 Y-shuttles), DIMPLE (50/0), METAL (51/0) at 2.0 µm line/space."
        } else if snap.pdk2_stack == Pdk2ProcessStack::MultiPolySurface {
            "7-layer Multi-Poly stack: POLY1 (1/0 X-shuttles), POLY2 (6/0 Y-shuttles), Flexures (2/0), Combs (3/0), Oxide Vias (4/0), Metal Clock Bus (7/0), Bond Pads (5/0)."
        } else {
            "Zero X/Y crossovers detected — single-layer monolithic <110> SOI DRIE is geometrically clean."
        })
        .caption()
        .secondary()
        .build(),
        spacer().into(),
        with_control_size(ControlSize::Small, || {
            hstack([
                button("Export GDSII (.gds)")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::EXPORT)
                    .build()
                    .on_click(move || on_gds()),
                button("Export SVG Masks")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::LAYERS)
                    .build()
                    .on_click(move || on_svg()),
                spacer().into(),
                if snap.is_mems_scale {
                    badge("MEMS µm Active")
                        .variant(BadgeVariant::Info)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0))
                } else {
                    button("Switch Scale → µm")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_mems())
                },
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width()
        }),
    ])
    .gap(Space::Xs)
    .padding(Space::Sm)
    .build()
    .with_style(move |s| {
        s.flex_grow(1.0)
            .flex_basis(0.0)
            .min_width(0.0)
            .background(tc.surface)
            .border(1.0, tc.border)
            .corner_radius(Radius::Sm)
    });

    // Right column: MEMS Reliability & Tribology Panel (Fatigue, Stiction, Archard Wear).
    let verdict_variant = match rep.verdict {
        MemsVerdict::Fabricable => BadgeVariant::Success,
        MemsVerdict::CoatingOrTuningNeeded => BadgeVariant::Warning,
        MemsVerdict::RedesignRequired => BadgeVariant::Error,
    };

    let mut coating_btns: Vec<View> = Vec::with_capacity(MemsCoating::ALL.len());
    for c in MemsCoating::ALL {
        let on_c = Rc::clone(&cb.on_select_mems_coating);
        coating_btns.push(with_control_size(ControlSize::Small, || {
            button(c.short_label())
                .variant(if snap.mems_coating == c {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || on_c(c))
                .key(format!(
                    "mems-coating-{}",
                    c.short_label().to_ascii_lowercase()
                ))
        }));
    }

    let make_stat_tile = |title: &str, big: String, sub: String, status_col: lumina::Color| {
        let ink = accessible_ink(status_col, tc.surface_elevated, 4.5);
        vstack([
            label(title).caption().secondary().build(),
            label(big).body().monospace().color(ink).truncate().build(),
            label(sub)
                .caption()
                .monospace()
                .secondary()
                .truncate()
                .build(),
        ])
        .gap(Space::Px(2.0))
        .padding(Space::Xs)
        .build()
        .with_style(move |s| {
            s.flex(1.0)
                .min_width(0.0)
                .background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
    };

    let fatigue_col = if rep.fatigue_safety_factor >= 3.0 {
        tc.success
    } else {
        tc.error
    };
    let stiction_col =
        if rep.stiction_safety_factor.is_infinite() || rep.stiction_safety_factor >= 2.0 {
            tc.success
        } else if rep.stiction_safety_factor >= 1.0 {
            tc.warning
        } else {
            tc.error
        };
    let wear_col = if rep.endurance_cycles.is_infinite() || rep.endurance_cycles >= 1.0e8 {
        tc.success
    } else if rep.endurance_cycles >= 1.0e5 {
        tc.warning
    } else {
        tc.error
    };

    let stiction_str = if rep.stiction_safety_factor.is_infinite() {
        "∞ (Zero-Touch)".to_owned()
    } else {
        format!("{:.2}× SF", rep.stiction_safety_factor)
    };
    let endurance_str = if rep.endurance_cycles.is_infinite() {
        "∞ cycles".to_owned()
    } else {
        format!("{:.1e} cyc", rep.endurance_cycles)
    };

    let cam_wear_col = if (rep.cam_wear.cam_endurance_cycles.is_infinite()
        || rep.cam_wear.cam_endurance_cycles >= 1.0e8)
        && (rep.cam_wear.wedge_safety_factor.is_infinite()
            || rep.cam_wear.wedge_safety_factor > 1.2)
    {
        tc.success
    } else if (rep.cam_wear.cam_endurance_cycles.is_infinite()
        || rep.cam_wear.cam_endurance_cycles >= 1.0e5)
        && (rep.cam_wear.wedge_safety_factor.is_infinite()
            || rep.cam_wear.wedge_safety_factor > 1.0)
    {
        tc.warning
    } else {
        tc.error
    };
    let cam_sf_str = if rep.cam_wear.wedge_safety_factor.is_infinite() {
        "Zero-Touch".to_owned()
    } else {
        format!(
            "PV {:.2} · SF {:.1}×",
            rep.cam_wear.pv_mpa_mps, rep.cam_wear.wedge_safety_factor
        )
    };

    let tiles = hstack([
        make_stat_tile(
            "Flexure Bending",
            format!(
                "{:.3}% ({:.0}× SF)",
                rep.peak_bending_strain_pct, rep.fatigue_safety_factor
            ),
            format!(
                "{:.1} MPa · k={:.2} N/m",
                rep.peak_stress_mpa, rep.flexure_stiffness_npm
            ),
            fatigue_col,
        ),
        make_stat_tile(
            "Stiction Safety",
            stiction_str,
            format!(
                "F_res {:.2} µN vs {:.2} µN",
                rep.restore_force_un, rep.adhesion_force_un
            ),
            stiction_col,
        ),
        make_stat_tile(
            "Sidewall Wear",
            format_duration_human(rep.lifetime_seconds),
            format!("{endurance_str} @ {}", format_freq_si(rep.clock_freq_hz)),
            wear_col,
        ),
        make_stat_tile(
            "Cam-Follower Wear",
            format_duration_human(rep.cam_wear.cam_lifetime_seconds),
            cam_sf_str,
            cam_wear_col,
        ),
    ])
    .align(AlignItems::Stretch)
    .gap(Space::Xs)
    .build()
    .fill_width();

    let primary_note = rep
        .notes
        .iter()
        .find(|n| n.contains("Under-sprung") || n.contains("Rapid sidewall"))
        .or_else(|| rep.notes.get(1))
        .or_else(|| rep.notes.first())
        .map_or("", String::as_str);

    let tribology_col = vstack([
        hstack([
            label("Silicon MEMS Reliability & Tribology").body().build(),
            spacer().into(),
            badge(rep.verdict.label())
                .variant(verdict_variant)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
        hstack(coating_btns)
            .align(AlignItems::Center)
            .gap(Space::Px(3.0))
            .build()
            .fill_width(),
        tiles,
        label(primary_note).caption().secondary().truncate().build(),
    ])
    .gap(Space::Xs)
    .padding(Space::Sm)
    .build()
    .with_style(move |s| {
        s.flex_grow(1.35)
            .flex_basis(0.0)
            .min_width(0.0)
            .background(tc.surface)
            .border(1.0, tc.border)
            .corner_radius(Radius::Sm)
    });

    hstack([stack_col, tribology_col])
        .align(AlignItems::Stretch)
        .gap(Space::Sm)
        .build()
        .key("steric-fab-mems-tribology")
        .fill_width()
}

fn short_step_label(step_number: usize) -> &'static str {
    match step_number {
        1 => "Base Frame",
        2 => "X-Rods",
        3 => "Y-Rods",
        4 => "Camshaft",
        _ => "Top Cap",
    }
}
