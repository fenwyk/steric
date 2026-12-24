//! Collapsible bottom drawer: Timeline Scrubber, Adiabatic `E_diss(f_clk)` Sweep, and Thermal BER.

use lumina::{
    AlignItems, Color, CursorStyle, JustifyContent, Overflow, Radius, Signal, Space, View,
};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, segmented_control, slider, with_control_size,
};
use steric_sim::{
    AdiabaticPoint, MaterialPreset, ThermalPoint, format_energy_si, format_force_si, format_freq_si,
};

/// Single bar on the timeline waveform + contact ribbon.
#[derive(Debug, Clone, Copy)]
pub struct RibbonSample {
    /// Original index inside `world.trace()`.
    pub trace_idx: usize,
    /// Selected rod displacement `q in [0, 1.1]`.
    pub q: f32,
    /// True if any steric contact was active on this frame.
    pub has_contact: bool,
    /// True if this bar corresponds to the currently active/scrubbed playhead frame.
    pub is_playhead: bool,
}

/// Read-only snapshot passed into [`build_drawer`] each UI rebuild.
#[derive(Debug, Clone)]
pub struct DrawerData {
    /// Total frames currently stored in the trace ring buffer.
    pub trace_len: usize,
    /// `Some(idx)` when scrubbed to historical frame `idx`; `None` when live.
    pub scrub_index: Option<usize>,
    /// Active frame phase angle in degrees `[0, 360)`.
    pub active_phase_deg: f64,
    /// Active frame time formatted in SI (`ps` or `ms`).
    pub active_time_str: String,
    /// Active frame contact count.
    pub active_contacts: usize,
    /// Name of the currently selected rod shown in the timeline ribbon.
    pub selected_rod_name: String,
    /// Active material preset.
    pub material: MaterialPreset,
    /// Subsampled ribbon bars spanning the trace ring buffer.
    pub ribbon: Vec<RibbonSample>,
    /// Cached results from the last adiabatic sweep run.
    pub adiabatic_points: Vec<AdiabaticPoint>,
    /// Cached results from the last thermal BER sweep run.
    pub thermal_points: Vec<ThermalPoint>,
}

/// Interactive callbacks wired from `main.rs` into the bottom drawer.
pub struct DrawerActions {
    /// Step scrub cursor by signed frame delta (e.g. `-1` or `+1`).
    pub on_step_frame: Box<dyn Fn(isize)>,
    /// Jump scrub cursor to an exact trace frame index.
    pub on_jump_frame: Box<dyn Fn(usize)>,
    /// Exit scrub mode and resume live playback.
    pub on_return_live: Box<dyn Fn()>,
    /// Execute adiabatic dissipation sweep on the active circuit.
    pub on_run_adiabatic: Box<dyn Fn()>,
    /// Export cached adiabatic sweep to CSV.
    pub on_export_adiabatic: Box<dyn Fn()>,
    /// Execute thermal jitter / BER sweep on the active circuit.
    pub on_run_thermal: Box<dyn Fn()>,
    /// Export cached thermal sweep to CSV.
    pub on_export_thermal: Box<dyn Fn()>,
    /// Collapse the bottom drawer.
    pub on_close: Box<dyn Fn()>,
}

/// Builds the bottom timeline / sweep drawer view.
#[must_use]
pub fn build_drawer(
    data: DrawerData,
    drawer_tab: &Signal<usize>,
    scrub_frac: &Signal<f32>,
    actions: DrawerActions,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let active_tab = drawer_tab.get();
    let is_scrubbing = data.scrub_index.is_some();

    let mode_badge = hstack([label(if is_scrubbing { "SCRUB" } else { "LIVE" })
        .caption()
        .monospace()
        .color(if is_scrubbing {
            Color::rgb(245, 158, 56)
        } else {
            Color::rgb(46, 199, 158)
        })
        .build()])
    .align(AlignItems::Center)
    .build()
    .with_style(|s| {
        s.padding_inline(Space::Sm)
            .padding_block(Space::Px(2.0))
            .background(if is_scrubbing {
                Color::rgb(245, 158, 56).with_alpha(0.18)
            } else {
                Color::rgb(46, 199, 158).with_alpha(0.18)
            })
            .corner_radius(Radius::Sm)
    });

    let header = with_control_size(ControlSize::Small, || {
        hstack([
            segmented_control(
                &["Timeline Scrubber", "Adiabatic Sweep", "Thermal BER"],
                drawer_tab,
            )
            .size(ControlSize::Small)
            .build(),
            mode_badge,
            spacer().into(),
            button("Hide")
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (actions.on_close)()),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(|s| {
            s.padding_inline(Space::Md)
                .padding_block(Space::Xs)
                .border_bottom(1.0, tc.border)
                .flex_shrink(0.0)
        })
    });

    let body = match active_tab {
        1 => build_adiabatic_tab(&data, actions.on_run_adiabatic, actions.on_export_adiabatic),
        2 => build_thermal_tab(&data, actions.on_run_thermal, actions.on_export_thermal),
        _ => build_timeline_tab(
            &data,
            scrub_frac,
            actions.on_step_frame,
            actions.on_jump_frame,
            actions.on_return_live,
        ),
    };

    vstack([header, body])
        .build()
        .with_style(|s| {
            s.background(tc.surface)
                .border_top(1.0, tc.border)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
        .fill_height()
}

fn build_timeline_tab(
    data: &DrawerData,
    scrub_frac: &Signal<f32>,
    on_step_frame: Box<dyn Fn(isize)>,
    on_jump_frame: Box<dyn Fn(usize)>,
    on_return_live: Box<dyn Fn()>,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let cur_idx = data
        .scrub_index
        .unwrap_or_else(|| data.trace_len.saturating_sub(1));
    let on_step_rc = std::rc::Rc::new(on_step_frame);
    let on_jump_rc = std::rc::Rc::new(on_jump_frame);

    let controls = with_control_size(ControlSize::Small, || {
        let step_back = std::rc::Rc::clone(&on_step_rc);
        let step_fwd = std::rc::Rc::clone(&on_step_rc);
        let step_back_5 = std::rc::Rc::clone(&on_step_rc);
        let step_fwd_5 = std::rc::Rc::clone(&on_step_rc);

        hstack([
            button("« -5")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || step_back_5(-5)),
            button("‹ -1")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || step_back(-1)),
            button("+1 ›")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || step_fwd(1)),
            button("+5 »")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || step_fwd_5(5)),
            button("Live")
                .variant(if data.scrub_index.is_some() {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(on_return_live),
            spacer().into(),
            label(format!(
                "Rod {}  ·  Frame {}/{}  ·  {:5.1}°  ·  {}  ·  Contacts {}",
                data.selected_rod_name,
                cur_idx + 1,
                data.trace_len.max(1),
                data.active_phase_deg,
                data.active_time_str,
                data.active_contacts
            ))
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
    });

    let scrub_bar = slider(scrub_frac)
        .key("timeline-scrub-slider")
        .range(0.0, 1.0)
        .build();

    // Clickable waveform + contact marker ribbon.
    let mut ribbon_cols = Vec::with_capacity(data.ribbon.len());
    for sample in &data.ribbon {
        let h = (sample.q.clamp(0.0, 1.08) * 38.0).max(3.0);
        let bar_col = if sample.is_playhead {
            Color::rgb(250, 232, 115)
        } else if sample.q > 0.75 {
            Color::rgb(46, 199, 158)
        } else if sample.q < 0.25 {
            Color::rgb(97, 117, 148)
        } else {
            Color::rgb(235, 163, 51)
        };
        let contact_col = if sample.has_contact {
            Color::rgb(245, 145, 48)
        } else {
            Color::TRANSPARENT
        };
        let target_idx = sample.trace_idx;
        let jump = std::rc::Rc::clone(&on_jump_rc);

        let col_view = vstack([
            View::new().with_style(|s| {
                s.width(8.0)
                    .height(h)
                    .background(bar_col)
                    .corner_radius(Radius::Sm)
            }),
            View::new().with_style(|s| {
                s.width(8.0)
                    .height(4.0)
                    .background(contact_col)
                    .corner_radius(Radius::Full)
            }),
        ])
        .align(AlignItems::Center)
        .justify(JustifyContent::End)
        .gap(Space::Px(2.0))
        .build()
        .with_style(|s| s.height(46.0).flex_grow(1.0).cursor(CursorStyle::Pointer))
        .on_click(move || jump(target_idx));

        ribbon_cols.push(col_view);
    }

    let ribbon = hstack(ribbon_cols)
        .align(AlignItems::End)
        .gap(Space::Px(2.0))
        .build()
        .with_style(|s| {
            s.height(54.0)
                .padding(Space::Xs)
                .background(tc.background)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
        .fill_width();

    let legend = hstack([
        label("Click any bar or drag slider to inspect exact historical rod kinematics & steric contacts.")
            .caption()
            .secondary()
            .build(),
        spacer().into(),
        label("■ Orange dot = active steric contact")
            .caption()
            .color(Color::rgb(245, 158, 56))
            .build(),
    ])
    .align(AlignItems::Center)
    .build();

    vstack([controls, scrub_bar, ribbon, legend])
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .with_style(|s| s.flex_grow(1.0))
        .fill_width()
}

fn build_adiabatic_tab(data: &DrawerData, on_run: Box<dyn Fn()>, on_export: Box<dyn Fn()>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let controls = with_control_size(ControlSize::Small, || {
        hstack([
            button("Run Adiabatic Sweep")
                .variant(ButtonVariant::Primary)
                .build()
                .on_click(on_run),
            button("Export CSV")
                .variant(ButtonVariant::Secondary)
                .disabled(data.adiabatic_points.is_empty())
                .build()
                .on_click(on_export),
            spacer().into(),
            label("Measures Q_diss per cycle across 6 clock periods (green = sub-kT at 300 K)")
                .caption()
                .secondary()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
    });

    if data.adiabatic_points.is_empty() {
        return vstack([
            controls,
            label("Click \"Run Adiabatic Sweep\" to plot energy dissipation vs. clock frequency for the active circuit.")
                .caption()
                .secondary()
                .build(),
        ])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
        .fill_width();
    }

    let max_kt = data
        .adiabatic_points
        .iter()
        .map(|p| p.dissipation_kt_300k.max(1.0e-3))
        .fold(1.0_f64, f64::max);
    let max_log = (max_kt.max(1.0)).log10() + 1.5;

    let mut rows = Vec::with_capacity(data.adiabatic_points.len());
    for p in &data.adiabatic_points {
        let log_val = ((p.dissipation_kt_300k.max(0.05)).log10() + 1.5).clamp(0.05, max_log);
        let frac = (log_val / max_log.max(0.5)) as f32;
        let bar_w = (frac * 340.0).max(6.0);
        let sub_kt = p.dissipation_kt_300k < 1.0;
        let bar_col = if sub_kt {
            Color::rgb(46, 199, 158)
        } else {
            Color::rgb(61, 143, 245)
        };
        let q_label = match data.material {
            MaterialPreset::DiamondNm => format!(
                "{:8.3} kT  ({})",
                p.dissipation_kt_300k,
                format_energy_si(p.dissipation_j)
            ),
            MaterialPreset::PolymerMm => format_energy_si(p.dissipation_j),
        };

        rows.push(
            hstack([
                label(format!("{:>10}", format_freq_si(p.freq_hz)))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
                View::new()
                    .with_style(|s| {
                        s.width(344.0)
                            .height(10.0)
                            .background(tc.background)
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Full)
                            .overflow(Overflow::Hidden)
                    })
                    .child(View::new().with_style(|s| {
                        s.width(bar_w)
                            .height(10.0)
                            .background(bar_col)
                            .corner_radius(Radius::Full)
                    })),
                label(q_label)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .color(if sub_kt {
                        Color::rgb(46, 199, 158)
                    } else {
                        tc.text
                    })
                    .build(),
                spacer().into(),
                label(format!(
                    "Peak F: {}",
                    format_force_si(p.peak_steric_force_n)
                ))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build(),
        );
    }

    vstack([
        controls,
        vstack(rows)
            .gap(Space::Px(4.0))
            .build()
            .with_style(|s| s.overflow(Overflow::Scroll).flex_grow(1.0)),
    ])
    .gap(Space::Sm)
    .padding(Space::Md)
    .build()
    .with_style(|s| s.flex_grow(1.0))
    .fill_width()
}

fn build_thermal_tab(data: &DrawerData, on_run: Box<dyn Fn()>, on_export: Box<dyn Fn()>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let controls = with_control_size(ControlSize::Small, || {
        hstack([
            button("Run Thermal Sweep")
                .variant(ButtonVariant::Primary)
                .build()
                .on_click(on_run),
            button("Export CSV")
                .variant(ButtonVariant::Secondary)
                .disabled(data.thermal_points.is_empty())
                .build()
                .on_click(on_export),
            spacer().into(),
            label("Compares Langevin thermal trajectories (100 K – 2400 K) against noiseless baseline")
                .caption()
                .secondary()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
    });

    if data.thermal_points.is_empty() {
        return vstack([
            controls,
            label("Click \"Run Thermal Sweep\" to measure RMS positional jitter and logic bit-error rate across temperatures.")
                .caption()
                .secondary()
                .build(),
        ])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
        .fill_width();
    }

    let max_jit = data
        .thermal_points
        .iter()
        .map(|p| p.rms_jitter_stroke)
        .fold(0.05_f64, f64::max);

    let mut rows = Vec::with_capacity(data.thermal_points.len());
    for p in &data.thermal_points {
        let bar_w = ((p.rms_jitter_stroke / max_jit).clamp(0.02, 1.0) as f32) * 280.0;
        let bar_col = if p.error_rate > 0.0 {
            Color::rgb(245, 76, 76)
        } else if p.rms_jitter_stroke > 0.08 {
            Color::rgb(242, 173, 56)
        } else {
            Color::rgb(46, 199, 158)
        };

        rows.push(
            hstack([
                label(format!("{:>6.0} K", p.temp_k))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
                View::new()
                    .with_style(|s| {
                        s.width(284.0)
                            .height(10.0)
                            .background(tc.background)
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Full)
                            .overflow(Overflow::Hidden)
                    })
                    .child(View::new().with_style(|s| {
                        s.width(bar_w)
                            .height(10.0)
                            .background(bar_col)
                            .corner_radius(Radius::Full)
                    })),
                label(format!("RMS {:.4} stroke", p.rms_jitter_stroke))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build(),
                label(format!("Peak {:.4}", p.max_jitter_stroke))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build(),
                spacer().into(),
                label(format!("BER {:5.1}%", p.error_rate * 100.0))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .color(if p.error_rate > 0.0 {
                        Color::rgb(245, 76, 76)
                    } else {
                        Color::rgb(46, 199, 158)
                    })
                    .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build(),
        );
    }

    vstack([
        controls,
        vstack(rows)
            .gap(Space::Px(4.0))
            .build()
            .with_style(|s| s.overflow(Overflow::Scroll).flex_grow(1.0)),
    ])
    .gap(Space::Sm)
    .padding(Space::Md)
    .build()
    .with_style(|s| s.flex_grow(1.0))
    .fill_width()
}
