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

use std::rc::Rc;

use lumina::{AlignItems, Color, JustifyContent, Overflow, Radius, Role, Signal, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::{ThemeContext, accessible_ink, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon_button, interactive_surface,
    segmented_control, slider, with_control_size,
};
use steric_eda::SplitPlateSummary;
use steric_sim::{
    AdiabaticPoint, LANDAUER_LIMIT_KT, MaterialPreset, ThermalPoint, format_energy_si,
    format_freq_si,
};

use crate::icons;

/// Compact synchronized waveform channel pinned inside the Multi-Rod Signal Analyzer.
#[derive(Debug, Clone)]
pub struct PinnedChannelTrace {
    /// Rod index inside `CircuitSpec::rods`.
    pub rod_idx: usize,
    /// Human-readable rod name.
    pub rod_name: String,
    /// Downsampled displacement values aligned with the timeline ribbon columns.
    pub samples: Vec<f32>,
    /// Index of the active playhead column inside `samples`.
    pub playhead_col: Option<usize>,
}

/// Fabrication summary displayed inside the dedicated **Fab & Tapeout** drawer tab.
#[derive(Debug, Clone, Default)]
pub struct FabSummaryData {
    /// Whether flat Z=0 build-plate preview is currently enabled.
    pub build_plate_preview: bool,
    /// Current vertical assembly explosion factor (`0.0..=1.0`).
    pub explode_factor: f32,
    /// Active material preset.
    pub material_label: String,
    /// Whether the active circuit is at `PDK-2` Silicon MEMS (`µm`) scale.
    pub is_mems_scale: bool,
    /// Split-plate BOM entries at default desktop-fab scaling.
    pub plates: Vec<SplitPlateSummary>,
    /// Current circuit rod count.
    pub rod_count: usize,
}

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
    /// Pinned multi-rod Signal Analyzer channels (`<= 4` channels).
    pub pinned_channels: Vec<PinnedChannelTrace>,
    /// Cached results from the last adiabatic sweep.
    pub adiabatic_points: Vec<AdiabaticPoint>,
    /// Cached results from the last thermal stability sweep.
    pub thermal_points: Vec<ThermalPoint>,
    /// Live resonant flywheel telemetry for the Flywheel Scope tab.
    pub flywheel: FlywheelData,
    /// Fabrication & tapeout summary for the Fab tab.
    pub fab: FabSummaryData,
    /// Active background worker status label (when an off-thread sweep/export is running).
    pub worker_busy: Option<String>,
}

/// Action callbacks wired from the workbench into the timeline, sweep, optimizer, and fab tabs.
pub struct DrawerActions {
    /// Step scrub frame by signed delta (`-5`, `-1`, `+1`, `+5`).
    pub on_step_frame: Box<dyn Fn(isize)>,
    /// Jump directly to a specific trace frame index.
    pub on_jump_frame: Box<dyn Fn(usize)>,
    /// Exit scrub mode and resume live simulation.
    pub on_return_live: Box<dyn Fn()>,
    /// Auto-pin key input/output rods into the Multi-Rod Signal Analyzer.
    pub on_autopin_io: Box<dyn Fn()>,
    /// Remove a rod from the pinned Signal Analyzer channels.
    pub on_unpin_rod: Rc<dyn Fn(usize)>,
    /// Execute an off-thread multi-period adiabatic sweep for the active circuit.
    pub on_run_adiabatic: Box<dyn Fn()>,
    /// Apply a chosen clock period (reduced units) directly to the live circuit.
    pub on_apply_period: Rc<dyn Fn(f64)>,
    /// Export the cached adiabatic sweep points to a user-chosen CSV path.
    pub on_export_adiabatic: Box<dyn Fn()>,
    /// Execute an off-thread multi-temperature Langevin thermal stability sweep.
    pub on_run_thermal: Box<dyn Fn()>,
    /// Export the cached thermal stability sweep points to a user-chosen CSV path.
    pub on_export_thermal: Box<dyn Fn()>,
    /// Toggle flat Z=0 build-plate preview from the Fab tab.
    pub on_toggle_build_plate: Box<dyn Fn()>,
    /// Set vertical explosion factor (`0.0`, `0.5`, `1.0`) from the Fab tab.
    pub on_set_explode: Rc<dyn Fn(f32)>,
    /// Switch scale to Silicon MEMS (`µm`) from the Fab tab.
    pub on_switch_mems: Box<dyn Fn()>,
    /// Open Export / Tapeout modal from the Fab tab.
    pub on_open_export: Box<dyn Fn()>,
    /// Export Engineering Review Package directly from the Fab tab.
    pub on_export_review: Box<dyn Fn()>,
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
                    "Signal Analyzer",
                    "Adiabatic",
                    "Thermal",
                    "Verilog RTL",
                    "Flywheel",
                    "Pendulum / Janus",
                    "Fab & Tapeout",
                    "A/B & Stories",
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

/// Builds the Signal Analyzer, Adiabatic Optimizer, Thermal Stability, Flywheel Scope, or Fab tab body.
pub fn build_analysis_tab(
    tab: usize,
    data: &DrawerData,
    scrub_frac: &Signal<f32>,
    actions: DrawerActions,
) -> View {
    match tab {
        1 => build_adiabatic_tab(
            data,
            actions.on_run_adiabatic,
            actions.on_apply_period,
            actions.on_export_adiabatic,
        ),
        2 => build_thermal_tab(data, actions.on_run_thermal, actions.on_export_thermal),
        4 => build_flywheel_tab(&data.flywheel),
        6 => build_fab_tab(
            &data.fab,
            actions.on_toggle_build_plate,
            actions.on_set_explode,
            actions.on_switch_mems,
            actions.on_open_export,
            actions.on_export_review,
        ),
        _ => build_timeline_tab(
            data,
            scrub_frac,
            actions.on_step_frame,
            actions.on_jump_frame,
            actions.on_return_live,
            actions.on_autopin_io,
            actions.on_unpin_rod,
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
    on_autopin_io: Box<dyn Fn()>,
    on_unpin_rod: Rc<dyn Fn(usize)>,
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
        with_control_size(ControlSize::Small, || {
            Tooltip::new("Pin key input and output rods as stacked multi-channel traces")
                .trigger(
                    button("Auto-Pin I/O")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PIN)
                        .build()
                        .on_click(on_autopin_io),
                )
                .build()
        }),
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

    let mut stack_items = vec![controls, scrub_slider, ribbon_view];
    if !data.pinned_channels.is_empty() {
        let mut ch_rows = Vec::with_capacity(data.pinned_channels.len());
        for ch in &data.pinned_channels {
            let unpin_cb = Rc::clone(&on_unpin_rod);
            let r_idx = ch.rod_idx;
            let mut mini_bars = Vec::with_capacity(ch.samples.len());
            for (ci, &q) in ch.samples.iter().enumerate() {
                let is_ph = ch.playhead_col == Some(ci);
                let col = if is_ph {
                    tc.primary
                } else if q > 0.75 {
                    tc.success
                } else if q < 0.25 {
                    tc.text_tertiary.with_alpha(0.55)
                } else {
                    tc.warning
                };
                let h = (q.clamp(0.0, 1.0) * 14.0).max(2.0);
                mini_bars.push(View::new().with_style(move |s| {
                    s.flex_grow(1.0)
                        .min_width(2.0)
                        .height(h)
                        .background(col)
                        .corner_radius(Radius::Sm)
                }));
            }
            let wave = hstack(mini_bars)
                .align(AlignItems::End)
                .gap(Space::Px(1.0))
                .build()
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .height(18.0)
                        .padding_inline(Space::Xs)
                        .background(tc.surface)
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                        .overflow(Overflow::Hidden)
                });
            ch_rows.push(
                hstack([
                    label(&ch.rod_name)
                        .caption()
                        .monospace()
                        .truncate()
                        .build()
                        .with_style(|s| s.width(86.0).flex_shrink(0.0)),
                    wave,
                    with_control_size(ControlSize::Small, || {
                        icon_button(icons::CLOSE, "Unpin channel")
                            .control_size(ControlSize::Small)
                            .tooltip("Remove rod from Signal Analyzer")
                            .on_click(move || unpin_cb(r_idx))
                            .build()
                    }),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
        }
        stack_items.push(vstack(ch_rows).gap(Space::Px(3.0)).build().fill_width());
    }
    stack_items.push(legend);

    vstack(stack_items)
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .fill_width()
        .fill_height()
}

fn build_adiabatic_tab(
    data: &DrawerData,
    on_run: Box<dyn Fn()>,
    on_apply_period: Rc<dyn Fn(f64)>,
    on_export: Box<dyn Fn()>,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let has_pts = !data.adiabatic_points.is_empty();
    let is_busy = data.worker_busy.is_some();
    let success_ink = accessible_ink(tc.success, tc.background, 4.5);
    let warning_ink = accessible_ink(tc.warning, tc.background, 4.5);

    let optimal_pt = data
        .adiabatic_points
        .iter()
        .min_by(|a, b| a.dissipation_kt_300k.total_cmp(&b.dissipation_kt_300k))
        .cloned();

    let top = with_control_size(ControlSize::Small, || {
        let mut bar_items = vec![
            Tooltip::new(
                "Simulate 6 clock speeds off-thread to measure viscous dissipation scaling",
            )
            .trigger(
                button(if is_busy {
                    "Sweeping…"
                } else {
                    "Run Adiabatic Sweep"
                })
                .variant(ButtonVariant::Primary)
                .disabled(is_busy)
                .build()
                .on_click(on_run),
            )
            .build(),
        ];
        if let Some(ref opt) = optimal_pt {
            let apply_opt = Rc::clone(&on_apply_period);
            let opt_p = opt.period_reduced;
            bar_items.push(
                Tooltip::new(
                    "Apply the lowest-dissipation clock period directly to the live circuit",
                )
                .trigger(
                    button(format!("Apply Optimal ({})", format_freq_si(opt.freq_hz)))
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::SPARKLES)
                        .build()
                        .on_click(move || apply_opt(opt_p)),
                )
                .build(),
            );
        }
        bar_items.push(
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
        );
        if let Some(ref busy) = data.worker_busy {
            bar_items.push(badge(busy).variant(BadgeVariant::Info).build());
        }
        bar_items.push(spacer().into());
        bar_items.push(
            label(format!(
                "Landauer floor: {LANDAUER_LIMIT_KT:.3} kT (1/T adiabatic scaling)"
            ))
            .caption()
            .secondary()
            .build(),
        );
        hstack(bar_items)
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

            let apply_row = Rc::clone(&on_apply_period);
            let row_period = pt.period_reduced;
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
                    with_control_size(ControlSize::Small, || {
                        button("Use")
                            .variant(ButtonVariant::Ghost)
                            .build()
                            .on_click(move || apply_row(row_period))
                    }),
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
    let is_busy = data.worker_busy.is_some();
    let success_ink = accessible_ink(tc.success, tc.background, 4.5);
    let error_ink = accessible_ink(tc.error, tc.background, 4.5);

    let top = with_control_size(ControlSize::Small, || {
        let mut items = vec![
            Tooltip::new(
                "Run off-thread stochastic Langevin thermal noise sweep from 100 K to 2400 K",
            )
            .trigger(
                button(if is_busy {
                    "Sweeping…"
                } else {
                    "Run Thermal Sweep"
                })
                .variant(ButtonVariant::Primary)
                .disabled(is_busy)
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
        ];
        if let Some(ref busy) = data.worker_busy {
            items.push(badge(busy).variant(BadgeVariant::Info).build());
        }
        items.push(spacer().into());
        items.push(
            label("Measures RMS rod jitter and bit-error rate (BER) across temperatures")
                .caption()
                .secondary()
                .build(),
        );
        hstack(items)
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

fn build_fab_tab(
    fab: &FabSummaryData,
    on_toggle_build_plate: Box<dyn Fn()>,
    on_set_explode: Rc<dyn Fn(f32)>,
    on_switch_mems: Box<dyn Fn()>,
    on_open_export: Box<dyn Fn()>,
    on_export_review: Box<dyn Fn()>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let all_fit = !fab.plates.is_empty() && fab.plates.iter().all(|p| p.fits_220mm_bed);

    let exp0 = Rc::clone(&on_set_explode);
    let exp50 = Rc::clone(&on_set_explode);
    let exp100 = Rc::clone(&on_set_explode);

    let top = with_control_size(ControlSize::Small, || {
        let mut items = vec![
            button(if fab.build_plate_preview {
                "Exit Build-Plate Preview"
            } else {
                "Build-Plate Preview (Z=0)"
            })
            .variant(if fab.build_plate_preview {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .icon(icons::LAYERS)
            .build()
            .on_click(on_toggle_build_plate),
            button("0% Explode")
                .variant(if fab.explode_factor < 0.05 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp0(0.0)),
            button("50% Explode")
                .variant(if (fab.explode_factor - 0.5).abs() < 0.15 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp50(0.5)),
            button("100% Explode")
                .variant(if fab.explode_factor > 0.85 {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .build()
                .on_click(move || exp100(1.0)),
            spacer().into(),
        ];
        if !fab.is_mems_scale {
            items.push(
                button("Switch to PDK-2 MEMS (µm)")
                    .variant(ButtonVariant::Ghost)
                    .build()
                    .on_click(on_switch_mems),
            );
        }
        items.push(
            button("Export & Tapeout…")
                .variant(ButtonVariant::Secondary)
                .icon(icons::EXPORT)
                .build()
                .on_click(on_open_export),
        );
        items.push(
            button("Review Package…")
                .variant(ButtonVariant::Primary)
                .icon(icons::SAVE)
                .build()
                .on_click(on_export_review),
        );
        hstack(items)
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width()
    });

    let mut bom_rows = vec![
        hstack([
            label("Desktop Fab Print Plates (FDM PLA)").body().build(),
            spacer().into(),
            badge(if all_fit {
                "Fits ≤ 220×220 mm Bed"
            } else {
                "Check Bed Fit"
            })
            .variant(if all_fit {
                BadgeVariant::Success
            } else {
                BadgeVariant::Warning
            })
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
    ];
    for p in &fab.plates {
        bom_rows.push(
            hstack([
                label(&p.label)
                    .caption()
                    .truncate()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label(format!("{:.1} × {:.1} mm", p.width_mm, p.depth_mm))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build(),
            ])
            .align(AlignItems::Center)
            .gap(Space::Sm)
            .build()
            .fill_width(),
        );
    }

    let bom_card = vstack(bom_rows)
        .gap(Space::Px(3.0))
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex(1.0)
                .min_width(0.0)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        });

    let mems_card = vstack([
        hstack([
            label("PDK-2 SOI Silicon MEMS Stack").body().build(),
            spacer().into(),
            badge(if fab.is_mems_scale {
                "Active (µm)"
            } else {
                "Ready"
            })
            .variant(if fab.is_mems_scale {
                BadgeVariant::Success
            } else {
                BadgeVariant::Default
            })
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width(),
        label("1/0 Device Si · 2/0 Folded Flexures (≥ 0.25 µm) · 3/0 Comb Drives · 4/0 HF Release Vias · 5/0 Seal Ring")
            .caption()
            .secondary()
            .build(),
        label(format!(
            "Active scale: {} · {} rods ready for GDSII v6.0 (.gds) + SVG mask export",
            fab.material_label, fab.rod_count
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
        s.flex(1.0)
            .min_width(0.0)
            .background(tc.surface)
            .border(1.0, tc.border)
            .corner_radius(Radius::Sm)
    });

    let cards = hstack([bom_card, mems_card])
        .align(AlignItems::Stretch)
        .gap(Space::Sm)
        .build()
        .fill_width();

    vstack([top, cards])
        .gap(Space::Sm)
        .padding(Space::Md)
        .build()
        .fill_width()
        .fill_height()
}
