//! Collapsible bottom analysis & RTL workbench drawer for `steric-app`.
//!
//! Hosts four studio-grade diagnostic & authoring tabs:
//! 1. **Timeline Scrubber**: historical rod stroke waveform, steric contact markers, frame stepping,
//!    and a direct pointer exit back to live simulation.
//! 2. **Adiabatic Sweep**: dissipation `Q_diss(f)` scaling across clock periods with Landauer
//!    (`kT ln 2`) reference and CSV export.
//! 3. **Thermal Stability**: stochastic Langevin thermal jitter and bit-error rate (BER) sweep
//!    across temperatures with CSV export.
//! 4. **Verilog RTL**: live syntax-highlighted Verilog editor with starter templates, PDK choice,
//!    inline diagnostics, and one-click synthesis into the 3D mechanical viewport.

use lumina::{AlignItems, Color, JustifyContent, Overflow, Radius, Role, Signal, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon_button, interactive_surface,
    segmented_control, slider, with_control_size,
};
use steric_sim::{AdiabaticPoint, MaterialPreset, ThermalPoint, format_energy_si, format_freq_si};

use crate::icons;

/// Single downsampled column in the timeline waveform ribbon.
#[derive(Debug, Clone, Copy)]
pub struct RibbonSample {
    /// Original index inside the simulation trace ring buffer.
    pub trace_idx: usize,
    /// Selected rod displacement `q` in stroke units.
    pub q: f32,
    /// Whether any steric contact was active in this trace frame.
    pub has_contact: bool,
    /// Whether this column corresponds to the active playhead frame.
    pub is_playhead: bool,
}

/// Coupled resonant flywheel diagnostics shown in the Flywheel Scope drawer tab.
#[derive(Debug, Clone, Default)]
pub struct FlywheelData {
    /// True when the active circuit uses `ClockDriveMode::ResonantFlywheel`.
    pub active: bool,
    /// Quality factor $Q$ of the flywheel bearing.
    pub quality_factor: f64,
    /// Instantaneous angular velocity $\dot\theta$ in reduced `rad / T0`.
    pub current_omega: f64,
    /// Target nominal angular velocity $\omega_{\text{target}}$ in reduced `rad / T0`.
    pub target_omega: f64,
    /// Peak-to-peak fractional angular velocity ripple (`0.005` = `0.5%`).
    pub omega_ripple_frac: f64,
    /// Fraction of injected elastic spring energy recycled back into the flywheel (`[0, 1]`).
    pub energy_recycled_frac: f64,
    /// Formatted flywheel rotational kinetic energy.
    pub kinetic_str: String,
    /// Formatted cumulative bearing $Q$-factor heat loss.
    pub bearing_loss_str: String,
    /// Formatted cumulative external replenishment work.
    pub drive_work_str: String,
    /// Downsampled $\dot\theta(t)$ trace samples (`<= 64` bars).
    pub omega_trace: Vec<f32>,
}

/// Snapshot of state required to render the timeline, sweep, and flywheel tabs.
#[derive(Debug, Clone)]
pub struct DrawerData {
    /// Total frames currently stored in the trace ring buffer.
    pub trace_len: usize,
    /// Currently inspected frame index (`None` = following live tail).
    pub scrub_index: Option<usize>,
    /// Active clock phase in degrees (`[0, 360)`).
    pub active_phase_deg: f64,
    /// Formatted physical time string (`ps` or `ms`).
    pub active_time_str: String,
    /// Number of active steric contacts at the inspected frame.
    pub active_contacts: usize,
    /// Name of the currently selected rod (shown above the waveform ribbon).
    pub selected_rod_name: String,
    /// Active material preset for physical-unit formatting.
    pub material: MaterialPreset,
    /// Downsampled timeline ribbon columns (`<= 64` bars).
    pub ribbon: Vec<RibbonSample>,
    /// Cached results from the last adiabatic sweep.
    pub adiabatic_points: Vec<AdiabaticPoint>,
    /// Cached results from the last thermal stability sweep.
    pub thermal_points: Vec<ThermalPoint>,
    /// Live resonant flywheel telemetry for the Flywheel Scope tab.
    pub flywheel: FlywheelData,
}

/// Action callbacks wired from the workbench into the timeline & sweep tabs.
pub struct DrawerActions {
    /// Step scrub frame by signed delta (`-5`, `-1`, `+1`, `+5`).
    pub on_step_frame: Box<dyn Fn(isize)>,
    /// Jump directly to a specific trace frame index.
    pub on_jump_frame: Box<dyn Fn(usize)>,
    /// Exit scrub mode and resume live simulation.
    pub on_return_live: Box<dyn Fn()>,
    /// Execute a multi-period adiabatic sweep for the active circuit.
    pub on_run_adiabatic: Box<dyn Fn()>,
    /// Export the cached adiabatic sweep points to a user-chosen CSV path.
    pub on_export_adiabatic: Box<dyn Fn()>,
    /// Execute a multi-temperature Langevin thermal stability sweep.
    pub on_run_thermal: Box<dyn Fn()>,
    /// Export the cached thermal stability sweep points to a user-chosen CSV path.
    pub on_export_thermal: Box<dyn Fn()>,
}

/// Builds the persistent drawer shell (tab bar + close button + supplied active tab body).
///
/// Keeping the header shell separate from the 10 Hz timeline body ensures that editing Verilog RTL
/// or reading sweep tables is never interrupted by live physics ticks.
pub fn build_drawer_shell(
    drawer_tab: &Signal<usize>,
    mode_badge: View,
    on_close: impl Fn() + 'static,
    body: View,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let close_btn = icon_button(icons::CLOSE, "Hide analysis drawer")
        .control_size(ControlSize::Small)
        .tooltip("Hide analysis drawer (D)")
        .on_click(on_close)
        .build();

    let header = with_control_size(ControlSize::Small, || {
        hstack([
            segmented_control(
                &[
                    "Timeline Scrubber",
                    "Adiabatic Sweep",
                    "Thermal Stability",
                    "Verilog RTL",
                    "Flywheel Scope",
                    "Pendulum ASM",
                ],
                drawer_tab,
            )
            .size(ControlSize::Small)
            .build(),
            mode_badge,
            spacer().into(),
            close_btn,
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(|s| {
            s.padding_inline(Space::Md)
                .padding_block(Space::Xs)
                .background(tc.surface)
                .border_bottom(1.0, tc.border)
                .flex_shrink(0.0)
        })
    });

    vstack([header, body])
        .gap(Space::None)
        .build()
        .with_style(|s| {
            s.background(tc.background)
                .border_top(1.0, tc.border)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
        .fill_height()
}

/// Builds the live/scrub mode badge for the drawer header.
pub fn build_drawer_mode_badge(is_scrubbing: bool) -> View {
    if is_scrubbing {
        badge("SCRUB").variant(BadgeVariant::Warning).build()
    } else {
        badge("LIVE").variant(BadgeVariant::Success).build()
    }
}

/// Builds the Timeline Scrubber, Adiabatic Sweep, Thermal Stability, or Flywheel Scope tab body.
pub fn build_analysis_tab(
    tab: usize,
    data: &DrawerData,
    scrub_frac: &Signal<f32>,
    actions: DrawerActions,
) -> View {
    match tab {
        1 => build_adiabatic_tab(data, actions.on_run_adiabatic, actions.on_export_adiabatic),
        2 => build_thermal_tab(data, actions.on_run_thermal, actions.on_export_thermal),
        4 => build_flywheel_tab(&data.flywheel),
        _ => build_timeline_tab(
            data,
            scrub_frac,
            actions.on_step_frame,
            actions.on_jump_frame,
            actions.on_return_live,
        ),
    }
}

fn build_flywheel_tab(fw: &FlywheelData) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    if !fw.active {
        return vstack([
            label("Resonant Flywheel Power-Clock Inactive")
                .subheading()
                .build(),
            label(
                "This circuit uses a kinematic clock schedule. Select Pendulum Reversible CPU or Reversible 4-Bit ALU from the toolbar to inspect live high-Q flywheel energy recycling and angular-velocity stability.",
            )
            .caption()
            .secondary()
            .build(),
        ])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .gap(Space::Sm)
        .padding(Space::Lg)
        .build()
        .fill_width()
        .fill_height();
    }

    let recycle_pct = fw.energy_recycled_frac * 100.0;
    let ripple_pct = fw.omega_ripple_frac * 100.0;
    let recycle_badge = if recycle_pct >= 98.0 {
        badge(format!("{recycle_pct:.2}% Recycled"))
            .variant(BadgeVariant::Success)
            .build()
    } else {
        badge(format!("{recycle_pct:.1}% Recycled"))
            .variant(BadgeVariant::Warning)
            .build()
    };
    let ripple_badge = if ripple_pct < 0.5 {
        badge(format!("±{ripple_pct:.3}% Ripple"))
            .variant(BadgeVariant::Success)
            .build()
    } else {
        badge(format!("±{ripple_pct:.2}% Ripple"))
            .variant(BadgeVariant::Warning)
            .build()
    };

    let stats_row = hstack([
        recycle_badge,
        ripple_badge,
        badge(format!("Q = {:.0e}", fw.quality_factor))
            .variant(BadgeVariant::Default)
            .build(),
        spacer().into(),
        label(format!("Kinetic {}", fw.kinetic_str))
            .caption()
            .monospace()
            .secondary()
            .build(),
        label(format!("Bearing loss {}", fw.bearing_loss_str))
            .caption()
            .monospace()
            .secondary()
            .build(),
        label(format!("Drive work {}", fw.drive_work_str))
            .caption()
            .monospace()
            .secondary()
            .build(),
    ])
    .align(AlignItems::Center)
    .gap(Space::Sm)
    .build()
    .fill_width();

    let scope_plot = if fw.omega_trace.is_empty() {
        hstack([label("Collecting flywheel angular-velocity trace…")
            .caption()
            .secondary()
            .build()])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .build()
    } else {
        let target = fw.target_omega.max(1e-9) as f32;
        let max_dev = fw
            .omega_trace
            .iter()
            .map(|&w| (w - target).abs())
            .fold(target * 0.002, f32::max);
        let mut bars = Vec::with_capacity(fw.omega_trace.len());
        for &w in &fw.omega_trace {
            let norm = (0.5 + 0.42 * ((w - target) / max_dev)).clamp(0.08, 0.96);
            let h = norm * 96.0;
            let bar_col = if (w - target).abs() / target < 0.005 {
                tc.primary
            } else {
                tc.warning
            };
            bars.push(View::new().with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(3.0)
                    .height(h)
                    .background(bar_col)
                    .corner_radius(Radius::Sm)
            }));
        }
        hstack(bars)
            .align(AlignItems::End)
            .gap(Space::Xs)
            .build()
            .fill_width()
    };

    let scope_card = vstack([
        hstack([
            label("Flywheel Angular Velocity ω(t)")
                .caption()
                .secondary()
                .build(),
            spacer().into(),
            label(format!(
                "ω = {:.5} / target {:.5} rad/T₀",
                fw.current_omega, fw.target_omega
            ))
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build(),
        ])
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        scope_plot
            .with_style(|s| {
                s.height(104.0)
                    .padding(Space::Xs)
                    .background(tc.surface)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
                    .overflow(Overflow::Hidden)
            })
            .fill_width(),
    ])
    .gap(Space::Xs)
    .build()
    .fill_width();

    vstack([stats_row, scope_card])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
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
    let is_scrubbing = data.scrub_index.is_some();
    let active_idx = data
        .scrub_index
        .unwrap_or_else(|| data.trace_len.saturating_sub(1));
    let frame_str = if data.trace_len == 0 {
        "0 / 0".to_owned()
    } else {
        format!("{} / {}", active_idx + 1, data.trace_len)
    };

    let step_fn = std::rc::Rc::new(on_step_frame);
    let jump_fn = std::rc::Rc::new(on_jump_frame);
    let no_frames = data.trace_len <= 1;

    let contact_ink = if data.active_contacts > 0 {
        accessible_ink(tc.warning, tc.background, 4.5)
    } else {
        tc.text_secondary
    };

    let controls = with_control_size(ControlSize::Small, || {
        let mut row: Vec<View> = vec![
            icon_button(icons::CHEVRONS_LEFT, "Step back 5 frames")
                .control_size(ControlSize::Small)
                .tooltip("Step back 5 recorded frames")
                .disabled(no_frames)
                .on_click({
                    let f = step_fn.clone();
                    move || f(-5)
                })
                .build(),
            icon_button(icons::CHEVRON_LEFT, "Step back 1 frame")
                .control_size(ControlSize::Small)
                .tooltip("Step back 1 recorded frame")
                .disabled(no_frames)
                .on_click({
                    let f = step_fn.clone();
                    move || f(-1)
                })
                .build(),
            icon_button(icons::CHEVRON_RIGHT, "Step forward 1 frame")
                .control_size(ControlSize::Small)
                .tooltip("Step forward 1 recorded frame")
                .disabled(no_frames)
                .on_click({
                    let f = step_fn.clone();
                    move || f(1)
                })
                .build(),
            icon_button(icons::CHEVRONS_RIGHT, "Step forward 5 frames")
                .control_size(ControlSize::Small)
                .tooltip("Step forward 5 recorded frames")
                .disabled(no_frames)
                .on_click({
                    let f = step_fn.clone();
                    move || f(5)
                })
                .build(),
        ];

        if is_scrubbing {
            row.push(
                Tooltip::new("Exit timeline scrub and resume live simulation (Esc)")
                    .trigger(
                        button("Return to Live")
                            .variant(ButtonVariant::Primary)
                            .build()
                            .on_click(on_return_live),
                    )
                    .build(),
            );
        }

        row.push(spacer().into());
        row.push(
            label(format!("Rod {}", data.selected_rod_name))
                .caption()
                .monospace()
                .build(),
        );
        row.push(
            label(format!("·  Frame {frame_str}"))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
        );
        row.push(
            label(format!("·  {:5.1}°", data.active_phase_deg))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
        );
        row.push(
            label(format!("·  {}", data.active_time_str))
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build(),
        );
        row.push(
            label(format!("·  Contacts {}", data.active_contacts))
                .caption()
                .monospace()
                .tabular_nums()
                .color(contact_ink)
                .build(),
        );

        hstack(row).align(AlignItems::Center).gap(Space::Xs).build()
    });

    let scrub_slider = slider(scrub_frac)
        .key("timeline-scrub-slider")
        .range(0.0, 1.0)
        .build()
        .with_style(|s| s.min_height(20.0).flex_shrink(0.0));

    let ribbon_view = if data.ribbon.is_empty() {
        hstack([label(
            "Collecting physics trace frames — play or step the simulation to populate.",
        )
        .caption()
        .secondary()
        .build()])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .build()
        .with_style(|s| {
            s.height(64.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
        .fill_width()
    } else {
        let playhead_tint = tinted_surface(tc.primary, tc.surface, 0.20, 0.55);
        let mut cols = Vec::with_capacity(data.ribbon.len());
        for sample in &data.ribbon {
            let h = (sample.q.clamp(0.0, 1.05) * 44.0).max(3.0);
            let bar_col = if sample.is_playhead {
                tc.primary
            } else if sample.q > 0.75 {
                tc.success
            } else if sample.q < 0.25 {
                tc.text_tertiary
            } else {
                tc.warning
            };
            let dot_col = if sample.has_contact {
                tc.warning
            } else {
                Color::TRANSPARENT
            };
            let target_idx = sample.trace_idx;
            let bar_label = if sample.has_contact {
                format!(
                    "Frame {}, stroke {:.2}, active steric contact",
                    target_idx + 1,
                    sample.q
                )
            } else {
                format!("Frame {}, stroke {:.2}", target_idx + 1, sample.q)
            };

            let col_inner = vstack([
                View::new().with_style(|s| {
                    s.width(6.0)
                        .height(h)
                        .background(bar_col)
                        .corner_radius(Radius::Sm)
                }),
                View::new().with_style(|s| {
                    s.width(4.0)
                        .height(4.0)
                        .background(dot_col)
                        .corner_radius(Radius::Full)
                }),
            ])
            .align(AlignItems::Center)
            .justify(JustifyContent::End)
            .gap(Space::Xs)
            .build()
            .with_style(|s| s.height(54.0));

            let mut surf = interactive_surface(col_inner)
                .role(Role::Button)
                .label(bar_label)
                .selected(sample.is_playhead)
                .padding(Space::None)
                .corner_radius(Radius::Sm)
                .on_click({
                    let f = jump_fn.clone();
                    move || f(target_idx)
                });
            if sample.is_playhead {
                surf = surf.background(playhead_tint.background);
            }
            cols.push(surf.build().with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(6.0)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::End)
            }));
        }

        hstack(cols)
            .align(AlignItems::End)
            .gap(Space::Xs)
            .build()
            .with_style(|s| {
                s.height(66.0)
                    .padding_inline(Space::Sm)
                    .padding_block(Space::Xs)
                    .background(tc.surface)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
                    .overflow(Overflow::Hidden)
            })
            .fill_width()
    };

    let contact_swatch = View::new().with_style(|s| {
        s.width(6.0)
            .height(6.0)
            .background(tc.warning)
            .corner_radius(Radius::Full)
            .flex_shrink(0.0)
    });

    let legend = hstack([
        label("Click any bar or drag the scrubber to inspect recorded rod kinematics.")
            .caption()
            .secondary()
            .build(),
        spacer().into(),
        contact_swatch,
        label("Active mechanical contact")
            .caption()
            .secondary()
            .build(),
    ])
    .align(AlignItems::Center)
    .gap(Space::Xs)
    .build();

    vstack([controls, scrub_slider, ribbon_view, legend])
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .fill_width()
        .fill_height()
}

fn build_adiabatic_tab(data: &DrawerData, on_run: Box<dyn Fn()>, on_export: Box<dyn Fn()>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let has_pts = !data.adiabatic_points.is_empty();
    let success_ink = accessible_ink(tc.success, tc.background, 4.5);
    let warning_ink = accessible_ink(tc.warning, tc.background, 4.5);

    let top = with_control_size(ControlSize::Small, || {
        hstack([
            Tooltip::new("Simulate 6 clock speeds to measure viscous dissipation scaling")
                .trigger(
                    button("Run Adiabatic Sweep")
                        .variant(ButtonVariant::Primary)
                        .build()
                        .on_click(on_run),
                )
                .build(),
            Tooltip::new(if has_pts {
                "Save sweep results as a CSV table"
            } else {
                "Run an adiabatic sweep first to enable CSV export"
            })
            .trigger(
                button("Export CSV…")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::EXPORT)
                    .disabled(!has_pts)
                    .build()
                    .on_click(on_export),
            )
            .build(),
            spacer().into(),
            label("Viscous dissipation scales as 1/T toward the Landauer floor (0.693 kT)")
                .caption()
                .secondary()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
    });

    let content = if data.adiabatic_points.is_empty() {
        vstack([label(
            "Run an adiabatic sweep to compare energy dissipated per cycle across 6 clock speeds.",
        )
        .caption()
        .secondary()
        .build()])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
        .fill_width()
    } else {
        let max_kt = data
            .adiabatic_points
            .iter()
            .map(|p| p.dissipation_kt_300k)
            .fold(1.0_f64, f64::max);
        let mut rows = Vec::with_capacity(data.adiabatic_points.len() + 2);
        rows.push(
            hstack([
                label("Clock Frequency")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(108.0).flex_shrink(0.0)),
                label("Dissipation (relative)")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0)),
                label("Energy / Cycle")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(148.0).flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build(),
        );
        rows.push(divider().build());

        for pt in &data.adiabatic_points {
            let frac = (pt.dissipation_kt_300k / max_kt).clamp(0.02, 1.0) as f32;
            let bar_col = if pt.dissipation_kt_300k < 1.0 {
                tc.success
            } else if pt.dissipation_kt_300k < 50.0 {
                tc.primary
            } else {
                tc.warning
            };
            let energy_col = if pt.dissipation_kt_300k < 1.0 {
                success_ink
            } else if pt.dissipation_kt_300k >= 50.0 {
                warning_ink
            } else {
                tc.text
            };
            let energy_label = match data.material {
                MaterialPreset::DiamondNm => format!(
                    "{:.2} kT ({})",
                    pt.dissipation_kt_300k,
                    format_energy_si(pt.dissipation_j)
                ),
                MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => {
                    format_energy_si(pt.dissipation_j)
                }
            };
            let track = View::new()
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(60.0)
                        .height(10.0)
                        .background(tc.border.with_alpha(0.45))
                        .corner_radius(Radius::Full)
                        .overflow(Overflow::Hidden)
                })
                .child(View::new().with_style(|s| {
                    s.width_percent(frac * 100.0)
                        .height(10.0)
                        .background(bar_col)
                        .corner_radius(Radius::Full)
                }));

            rows.push(
                hstack([
                    label(format_freq_si(pt.freq_hz))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.min_width(108.0).flex_shrink(0.0)),
                    track,
                    label(energy_label)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .color(energy_col)
                        .build()
                        .with_style(|s| s.min_width(148.0).flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build(),
            );
        }

        vstack(rows)
            .gap(Space::Xs)
            .padding(Space::Sm)
            .build()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .background(tc.surface)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
                    .overflow(Overflow::Hidden)
            })
            .fill_width()
    };

    vstack([top, content])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
        .fill_width()
        .fill_height()
}

fn build_thermal_tab(data: &DrawerData, on_run: Box<dyn Fn()>, on_export: Box<dyn Fn()>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let has_pts = !data.thermal_points.is_empty();
    let success_ink = accessible_ink(tc.success, tc.background, 4.5);
    let error_ink = accessible_ink(tc.error, tc.background, 4.5);

    let top = with_control_size(ControlSize::Small, || {
        hstack([
            Tooltip::new("Run stochastic Langevin thermal noise sweep from 100 K to 2400 K")
                .trigger(
                    button("Run Thermal Sweep")
                        .variant(ButtonVariant::Primary)
                        .build()
                        .on_click(on_run),
                )
                .build(),
            Tooltip::new(if has_pts {
                "Save thermal stability results as a CSV table"
            } else {
                "Run a thermal sweep first to enable CSV export"
            })
            .trigger(
                button("Export CSV…")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::EXPORT)
                    .disabled(!has_pts)
                    .build()
                    .on_click(on_export),
            )
            .build(),
            spacer().into(),
            label("Measures RMS rod jitter and bit-error rate (BER) across temperatures")
                .caption()
                .secondary()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
    });

    let content = if data.thermal_points.is_empty() {
        vstack([label(
            "Run a thermal sweep to measure Brownian rod jitter and detent bit-error rate (100–2400 K).",
        )
        .caption()
        .secondary()
        .build()])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        })
        .fill_width()
    } else {
        let max_rms = data
            .thermal_points
            .iter()
            .map(|p| p.rms_jitter_stroke)
            .fold(0.05_f64, f64::max);
        let mut rows = Vec::with_capacity(data.thermal_points.len() + 2);
        rows.push(
            hstack([
                label("Temperature")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(88.0).flex_shrink(0.0)),
                label("RMS Thermal Jitter")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0)),
                label("RMS Stroke")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(92.0).flex_shrink(0.0)),
                label("Max Jitter")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(88.0).flex_shrink(0.0)),
                label("Bit-Error Rate")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.min_width(96.0).flex_shrink(0.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build(),
        );
        rows.push(divider().build());

        for pt in &data.thermal_points {
            let frac = (pt.rms_jitter_stroke / max_rms).clamp(0.03, 1.0) as f32;
            let bar_col = if pt.error_rate > 0.01 {
                tc.error
            } else if pt.rms_jitter_stroke > 0.08 {
                tc.warning
            } else {
                tc.success
            };
            let ber_col = if pt.error_rate > 0.0 {
                error_ink
            } else {
                success_ink
            };
            let track = View::new()
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(60.0)
                        .height(10.0)
                        .background(tc.border.with_alpha(0.45))
                        .corner_radius(Radius::Full)
                        .overflow(Overflow::Hidden)
                })
                .child(View::new().with_style(|s| {
                    s.width_percent(frac * 100.0)
                        .height(10.0)
                        .background(bar_col)
                        .corner_radius(Radius::Full)
                }));

            rows.push(
                hstack([
                    label(format!("{:>6.0} K", pt.temp_k))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.min_width(88.0).flex_shrink(0.0)),
                    track,
                    label(format!("{:.4}", pt.rms_jitter_stroke))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.min_width(92.0).flex_shrink(0.0)),
                    label(format!("{:.4}", pt.max_jitter_stroke))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build()
                        .with_style(|s| s.min_width(88.0).flex_shrink(0.0)),
                    label(format!("{:.2}%", pt.error_rate * 100.0))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .color(ber_col)
                        .build()
                        .with_style(|s| s.min_width(96.0).flex_shrink(0.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Sm)
                .build(),
            );
        }

        vstack(rows)
            .gap(Space::Xs)
            .padding(Space::Sm)
            .build()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .background(tc.surface)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
                    .overflow(Overflow::Hidden)
            })
            .fill_width()
    };

    vstack([top, content])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
        .fill_width()
        .fill_height()
}
