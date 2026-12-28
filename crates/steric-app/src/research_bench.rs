//! **Side-by-Side A/B Experiment Bench** and **Shareable WebGPU Story Recorder/Player**
//! (Drawer Tab 7: `A/B & Stories`, isolated from 10 Hz `hud_tick` churn).

use std::rc::Rc;

use lumina::{AlignItems, Radius, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, TextFieldState, badge, button, text_input,
    with_control_size,
};
use steric_eda::ProjectStorySlide;
use steric_sim::{
    CircuitSpec, LANDAUER_LIMIT_KT, MaterialPreset, SimWorld, format_energy_si, format_force_si,
    format_freq_si,
};

use crate::icons;

/// Captured physics & telemetry snapshot for one side (`A` or `B`) of the A/B Experiment Bench.
#[derive(Debug, Clone)]
pub struct ExperimentRunSnapshot {
    /// Human-readable run label (e.g. `"Baseline (1× Clock)"` or `"Diamond (nm)"`).
    pub label: String,
    /// Circuit name.
    pub circuit_name: String,
    /// Material & scale label.
    pub scale_label: String,
    /// Clock frequency formatted in SI units.
    pub clock_freq_str: String,
    /// Dissipated heat over one reference cycle in `kT` (`300 K` equivalent).
    pub heat_per_cycle_kt: f64,
    /// Dissipated heat over one reference cycle in SI joules.
    pub heat_per_cycle_j: f64,
    /// Multiple of the Landauer limit (`heat_per_cycle_kt / (kT ln 2)`).
    pub landauer_multiple: f64,
    /// Peak instantaneous steric contact force over the cycle in SI newtons.
    pub peak_force_si: f64,
    /// Rod count in the snapshotted circuit.
    pub rod_count: usize,
    /// Interlock count in the snapshotted circuit.
    pub interlock_count: usize,
    /// DRC error count.
    pub drc_errors: usize,
    /// Full restorable circuit spec so users can click `Load A` / `Load B`.
    pub spec: CircuitSpec,
}

/// Runs a deterministic 1-cycle synchronized `SimWorld` evaluation of `spec` to populate an
/// [`ExperimentRunSnapshot`] with comparable heat/cycle, Landauer multiple, and peak force.
#[must_use]
pub fn evaluate_experiment_snapshot(
    label: impl Into<String>,
    spec: &CircuitSpec,
    material: MaterialPreset,
    drc_errors: usize,
) -> ExperimentRunSnapshot {
    let freq_hz = spec
        .scale
        .freq_to_si(1.0 / spec.clock.period_reduced.max(1.0));
    let mut heat_kt = 0.0_f64;
    let mut heat_j = 0.0_f64;
    let mut peak_force_si = 0.0_f64;

    if let Ok(mut world) = SimWorld::new(spec.clone(), 0xAB00_2026) {
        let dt = world.dt_reduced().max(1.0e-5);
        let period = spec.clock.period_reduced.max(1.0);
        let total_steps = ((period / dt).ceil() as u64).clamp(16, 6_000);
        let samples = 24_u64;
        let stride = (total_steps / samples).max(1);
        let mut rem = total_steps;
        let mut peak_red = 0.0_f64;
        while rem > 0 {
            let chunk = rem.min(stride);
            world.step_n(chunk);
            rem -= chunk;
            for i in 0..spec.rods.len() {
                if let Some(s) = world.rod_snapshot(i) {
                    peak_red = peak_red.max(s.steric_force.abs());
                }
            }
        }
        let e = world.energy();
        heat_j = world.scale().energy_to_si(e.cumulative_dissipation.abs());
        heat_kt = world
            .scale()
            .energy_in_kt(e.cumulative_dissipation.abs(), 300.0);
        peak_force_si = world.scale().force_to_si(peak_red);
    }

    ExperimentRunSnapshot {
        label: label.into(),
        circuit_name: spec.name.clone(),
        scale_label: material.label().to_owned(),
        clock_freq_str: format_freq_si(freq_hz),
        heat_per_cycle_kt: heat_kt,
        heat_per_cycle_j: heat_j,
        landauer_multiple: heat_kt / LANDAUER_LIMIT_KT,
        peak_force_si,
        rod_count: spec.rods.len(),
        interlock_count: spec.interlocks.len(),
        drc_errors,
        spec: spec.clone(),
    }
}

/// Snapshot passed to [`build_research_bench_panel`].
#[derive(Debug, Clone)]
pub struct ResearchBenchSnapshot {
    /// Baseline Run A snapshot, if captured.
    pub run_a: Option<ExperimentRunSnapshot>,
    /// Candidate Run B snapshot, if captured.
    pub run_b: Option<ExperimentRunSnapshot>,
    /// Recorded shareable WebGPU Story slides persisted in `.steric` project bundles.
    pub stories: Vec<ProjectStorySlide>,
    /// Currently active story slide index during playback.
    pub active_story_idx: Option<usize>,
    /// Current circuit name (used for default WebGPU share link preview).
    pub circuit_name: String,
}

/// Callbacks wired into [`build_research_bench_panel`].
pub struct ResearchBenchCallbacks {
    /// Snapshot the current live circuit into slot A.
    pub on_capture_a: Rc<dyn Fn()>,
    /// Snapshot the current live circuit into slot B.
    pub on_capture_b: Rc<dyn Fn()>,
    /// Run a synchronized 1-click A/B Adiabatic benchmark (`1× Clock` vs `4× Slower Adiabatic`).
    pub on_auto_ab_adiabatic: Rc<dyn Fn()>,
    /// Load Run A's `CircuitSpec` back into the live 3D viewport.
    pub on_load_a: Rc<dyn Fn()>,
    /// Load Run B's `CircuitSpec` back into the live 3D viewport.
    pub on_load_b: Rc<dyn Fn()>,
    /// Add a new WebGPU Story slide capturing the current 3D camera, color lens, and explode state.
    pub on_add_story_slide: Rc<dyn Fn(String, String)>,
    /// Auto-generate a 3-slide camera/lens/explode showcase story for the active circuit.
    pub on_auto_story_tour: Rc<dyn Fn()>,
    /// Jump the live 3D viewport to story slide `idx`.
    pub on_play_story_slide: Rc<dyn Fn(usize)>,
    /// Delete story slide `idx`.
    pub on_delete_story_slide: Rc<dyn Fn(usize)>,
    /// Save the `.steric` project bundle including all recorded Story slides.
    pub on_save_story_bundle: Rc<dyn Fn()>,
}

/// Builds the combined **A/B Experiment Bench & Shareable WebGPU Stories** dock panel.
pub fn build_research_bench_panel(
    snap: &ResearchBenchSnapshot,
    title_field: &TextFieldState,
    caption_field: &TextFieldState,
    cb: ResearchBenchCallbacks,
) -> View {
    let ab_col = build_ab_bench_column(snap, &cb);
    let story_col = build_stories_column(snap, title_field, caption_field, &cb);

    hstack([ab_col, story_col])
        .align(AlignItems::Stretch)
        .gap(Space::Sm)
        .padding(Space::Sm)
        .build()
        .key("steric-research-ab-stories")
        .fill_width()
        .fill_height()
}

fn build_ab_bench_column(snap: &ResearchBenchSnapshot, cb: &ResearchBenchCallbacks) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let on_a = Rc::clone(&cb.on_capture_a);
    let on_b = Rc::clone(&cb.on_capture_b);
    let on_auto = Rc::clone(&cb.on_auto_ab_adiabatic);

    let hdr = with_control_size(ControlSize::Small, || {
        hstack([
            label("Side-by-Side A/B Experiment Bench").body().build(),
            spacer().into(),
            button("Auto A/B (1× vs 4×)")
                .variant(ButtonVariant::Primary)
                .icon(icons::SPARKLES)
                .build()
                .on_click(move || on_auto())
                .key("ab-auto-adiabatic-btn"),
            button("Capture A")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || on_a()),
            button("Capture B")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || on_b()),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let mut rows: Vec<View> = vec![hdr];

    match (&snap.run_a, &snap.run_b) {
        (Some(a), Some(b)) => {
            let delta_pct = if a.heat_per_cycle_kt > 1.0e-9 {
                ((b.heat_per_cycle_kt - a.heat_per_cycle_kt) / a.heat_per_cycle_kt) * 100.0
            } else {
                0.0
            };
            let improved = delta_pct <= 0.0;
            let delta_col = if improved { tc.success } else { tc.warning };
            let delta_ink = accessible_ink(delta_col, tc.surface_elevated, 4.5);

            let make_row = |metric: &str, va: String, vb: String, vd: String, highlight: bool| {
                hstack([
                    label(metric)
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(104.0).flex_shrink(0.0)),
                    label(va)
                        .caption()
                        .monospace()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    label(vb)
                        .caption()
                        .monospace()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    label(vd)
                        .caption()
                        .monospace()
                        .color(if highlight {
                            delta_ink
                        } else {
                            tc.text_secondary
                        })
                        .build()
                        .with_style(|s| s.width(86.0).flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width()
            };

            let load_a = Rc::clone(&cb.on_load_a);
            let load_b = Rc::clone(&cb.on_load_b);
            rows.push(with_control_size(ControlSize::Small, || {
                hstack([
                    label("Metric")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(104.0).flex_shrink(0.0)),
                    hstack([
                        badge("A")
                            .variant(BadgeVariant::Info)
                            .build()
                            .with_style(|s| s.flex_shrink(0.0)),
                        label(&a.label)
                            .caption()
                            .truncate()
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        button("Load")
                            .variant(ButtonVariant::Ghost)
                            .build()
                            .on_click(move || load_a()),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Px(4.0))
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0)),
                    hstack([
                        badge("B")
                            .variant(BadgeVariant::Success)
                            .build()
                            .with_style(|s| s.flex_shrink(0.0)),
                        label(&b.label)
                            .caption()
                            .truncate()
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        button("Load")
                            .variant(ButtonVariant::Ghost)
                            .build()
                            .on_click(move || load_b()),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Px(4.0))
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0)),
                    label("Delta (B − A)")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(86.0).flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width()
            }));
            rows.push(divider().build());
            rows.push(make_row(
                "Scale / Clock",
                format!("{} · {}", a.scale_label, a.clock_freq_str),
                format!("{} · {}", b.scale_label, b.clock_freq_str),
                "Synced 1 cyc".to_owned(),
                false,
            ));
            let fmt_kt = |v: f64| {
                if v.abs() >= 1.0e4 {
                    format!("{v:.2e} kT")
                } else {
                    format!("{v:.2} kT")
                }
            };
            let fmt_mult = |v: f64| {
                if v.abs() >= 1.0e4 {
                    format!("{v:.2e}×")
                } else {
                    format!("{v:.2}×")
                }
            };
            let fmt_delta_mult = |v: f64| {
                if v.abs() >= 1.0e4 {
                    format!("{v:+.2e}×")
                } else {
                    format!("{v:+.2}×")
                }
            };
            rows.push(make_row(
                "Heat / Cycle",
                format!(
                    "{} ({})",
                    fmt_kt(a.heat_per_cycle_kt),
                    format_energy_si(a.heat_per_cycle_j)
                ),
                format!(
                    "{} ({})",
                    fmt_kt(b.heat_per_cycle_kt),
                    format_energy_si(b.heat_per_cycle_j)
                ),
                format!("{delta_pct:+.1}%"),
                true,
            ));
            rows.push(make_row(
                "Landauer Ratio",
                format!("{} kT ln 2", fmt_mult(a.landauer_multiple)),
                format!("{} kT ln 2", fmt_mult(b.landauer_multiple)),
                fmt_delta_mult(b.landauer_multiple - a.landauer_multiple),
                true,
            ));
            rows.push(make_row(
                "Peak Steric Load",
                format_force_si(a.peak_force_si),
                format_force_si(b.peak_force_si),
                format!(
                    "{:+.0}%",
                    if a.peak_force_si > 1.0e-15 {
                        ((b.peak_force_si - a.peak_force_si) / a.peak_force_si) * 100.0
                    } else {
                        0.0
                    }
                ),
                false,
            ));
            rows.push(make_row(
                "Circuit / DRC",
                format!(
                    "{} rods · {} locks · {} err",
                    a.rod_count, a.interlock_count, a.drc_errors
                ),
                format!(
                    "{} rods · {} locks · {} err",
                    b.rod_count, b.interlock_count, b.drc_errors
                ),
                format!("{:+} rods", b.rod_count as isize - a.rod_count as isize),
                false,
            ));
        }
        (Some(a), None) => {
            rows.push(
                label(format!(
                    "Captured A: '{}' ({} · {:.2} kT/cycle). Modify clock, scale, or circuit and click Capture B (or Auto A/B).",
                    a.label, a.clock_freq_str, a.heat_per_cycle_kt
                ))
                .caption()
                .secondary()
                .build(),
            );
        }
        _ => {
            rows.push(
                label(
                    "Click Auto A/B (1× vs 4×) for an instant synchronized adiabatic comparison, or Capture A and Capture B across different regimes, clocks, or topologies.",
                )
                .caption()
                .secondary()
                .build(),
            );
        }
    }

    vstack(rows)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex_grow(1.25)
                .flex_basis(0.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
}

fn build_stories_column(
    snap: &ResearchBenchSnapshot,
    title_field: &TextFieldState,
    caption_field: &TextFieldState,
    cb: &ResearchBenchCallbacks,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let on_tour = Rc::clone(&cb.on_auto_story_tour);
    let on_save = Rc::clone(&cb.on_save_story_bundle);

    let hdr = with_control_size(ControlSize::Small, || {
        hstack([
            label("Shareable WebGPU Stories").body().build(),
            badge(format!("{} slides", snap.stories.len()))
                .variant(if snap.stories.is_empty() {
                    BadgeVariant::Default
                } else {
                    BadgeVariant::Info
                })
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            spacer().into(),
            button("Auto 3-Slide Tour")
                .variant(ButtonVariant::Secondary)
                .icon(icons::CAMERA)
                .build()
                .on_click(move || on_tour())
                .key("stories-auto-tour-btn"),
            button("Save .steric")
                .variant(ButtonVariant::Ghost)
                .icon(icons::SAVE)
                .build()
                .on_click(move || on_save()),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let on_add = Rc::clone(&cb.on_add_story_slide);
    let tf = title_field.clone();
    let cf = caption_field.clone();
    let add_row = with_control_size(ControlSize::Small, || {
        hstack([
            text_input(title_field)
                .placeholder("Slide title…")
                .build()
                .with_style(|s| s.flex(0.85).min_width(0.0)),
            text_input(caption_field)
                .placeholder("Annotation caption…")
                .build()
                .with_style(|s| s.flex(1.25).min_width(0.0)),
            button("Add Slide")
                .variant(ButtonVariant::Primary)
                .icon(icons::PLUS)
                .build()
                .on_click(move || {
                    let t = tf.get_untracked();
                    let c = cf.get_untracked();
                    on_add(
                        if t.trim().is_empty() {
                            "Key View".to_owned()
                        } else {
                            t.trim().to_owned()
                        },
                        c.trim().to_owned(),
                    );
                }),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()
    });

    let mut rows: Vec<View> = vec![hdr, add_row];

    if snap.stories.is_empty() {
        rows.push(
            label(format!(
                "Record camera keyframes, lenses, and explode states for '{}' into a portable .steric story bundle.",
                snap.circuit_name
            ))
            .caption()
            .secondary()
            .build(),
        );
    } else {
        let cur = snap
            .active_story_idx
            .unwrap_or(0)
            .min(snap.stories.len() - 1);
        let mut pills: Vec<View> = Vec::with_capacity(snap.stories.len() + 3);
        for (i, slide) in snap.stories.iter().enumerate() {
            let play = Rc::clone(&cb.on_play_story_slide);
            pills.push(with_control_size(ControlSize::Small, || {
                button(format!("{}. {}", i + 1, slide.title))
                    .variant(if i == cur {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .build()
                    .on_click(move || play(i))
                    .key(format!("story-slide-btn-{i}"))
            }));
        }
        pills.push(spacer().into());
        let on_prev = Rc::clone(&cb.on_play_story_slide);
        let on_next = Rc::clone(&cb.on_play_story_slide);
        let on_del = Rc::clone(&cb.on_delete_story_slide);
        let total = snap.stories.len();
        pills.push(with_control_size(ControlSize::Small, || {
            button("Prev")
                .variant(ButtonVariant::Ghost)
                .disabled(cur == 0)
                .build()
                .on_click(move || on_prev(cur.saturating_sub(1)))
        }));
        pills.push(with_control_size(ControlSize::Small, || {
            button("Next")
                .variant(ButtonVariant::Secondary)
                .disabled(cur + 1 >= total)
                .build()
                .on_click(move || on_next((cur + 1).min(total - 1)))
        }));
        pills.push(with_control_size(ControlSize::Small, || {
            button("Delete")
                .variant(ButtonVariant::Ghost)
                .icon(icons::TRASH)
                .build()
                .on_click(move || on_del(cur))
        }));
        rows.push(
            hstack(pills)
                .align(AlignItems::Center)
                .gap(Space::Px(4.0))
                .build()
                .fill_width(),
        );

        if let Some(slide) = snap.stories.get(cur) {
            let card_bg = tinted_surface(tc.primary, tc.surface_elevated, 0.08, 0.22).background;
            rows.push(
                vstack([
                    hstack([
                        label(&slide.title).caption().build(),
                        spacer().into(),
                        badge(format!(
                            "Lens: {} · Explode {:.0}%",
                            slide.color_mode,
                            slide.explode_factor * 100.0
                        ))
                        .variant(BadgeVariant::Info)
                        .build()
                        .with_style(|s| s.flex_shrink(0.0)),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                    label(if slide.caption.is_empty() {
                        "Click Prev / Next or any slide pill to animate camera & lens state."
                    } else {
                        &slide.caption
                    })
                    .caption()
                    .secondary()
                    .build(),
                ])
                .gap(Space::Px(3.0))
                .padding(Space::Xs)
                .build()
                .with_style(move |s| {
                    s.background(card_bg)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                })
                .fill_width(),
            );
        }
    }

    vstack(rows)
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
}
