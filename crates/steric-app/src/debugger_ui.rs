//! Live **Janus & Pendulum Time-Travel Debugger** with register/SRAM diff highlighting,
//! synchronized source-line PC trace, and per-rod mechanical energy attribution.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::theme::{ThemeContext, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, ScrollController, badge, button, icon,
    interactive_surface, scroll_view, with_control_size,
};
use steric_eda::PendulumState;
use steric_sim::format_force_si;

use crate::icons;

/// One physical rod ranked by live mechanical dissipation / steric load for Energy Attribution.
#[derive(Debug, Clone)]
pub struct HotRodAttribution {
    /// Rod index in `CircuitSpec::rods`.
    pub rod_idx: usize,
    /// Human-readable rod name.
    pub rod_name: String,
    /// Normalized share (`0.0..=1.0`) of peak dissipation/load.
    pub share: f32,
    /// Instantaneous steric contact force in SI newtons.
    pub steric_force_si: f64,
}

/// Snapshot of the live reversible debugger state displayed in the Authoring Studio.
#[derive(Debug, Clone)]
pub struct DebuggerSnapshot {
    /// Whether a compiled Pendulum/Janus session is actively loaded.
    pub active: bool,
    /// Active architectural state (`R0..R3`, `M0..M3`, `PC`, `BR`, `DIR`).
    pub state: PendulumState,
    /// Previous architectural state (for highlighting changed registers/SRAM cells).
    pub prev_state: Option<PendulumState>,
    /// Net signed instruction steps (`+1` forward, `-1` reverse).
    pub net_steps: i64,
    /// Total executed steps.
    pub total_steps: u64,
    /// True when stepped away and reversed bit-exactly back to `.init`.
    pub exact_reset_verified: bool,
    /// Program disassembly rows `(pc, source_line, disasm_text)`.
    pub program_rows: Vec<(usize, usize, String)>,
    /// Top mechanical hotspots ranked by live dissipation & steric load.
    pub hot_rods: Vec<HotRodAttribution>,
}

impl Default for DebuggerSnapshot {
    fn default() -> Self {
        Self {
            active: false,
            state: PendulumState::fibonacci_reset(),
            prev_state: None,
            net_steps: 0,
            total_steps: 0,
            exact_reset_verified: false,
            program_rows: Vec::new(),
            hot_rods: Vec::new(),
        }
    }
}

/// Callbacks wired into the **Time-Travel Debugger** panel.
pub struct DebuggerCallbacks {
    /// Step backward 1 reversible instruction (flips `DIR` transiently if needed).
    pub on_step_back: Rc<dyn Fn()>,
    /// Step forward 1 reversible instruction.
    pub on_step_forward: Rc<dyn Fn()>,
    /// Step forward 4 instructions in the current direction.
    pub on_step_four: Rc<dyn Fn()>,
    /// Toggle `DIR` (`Forward (+1)` ↔ `Reverse (-1)`).
    pub on_flip_dir: Rc<dyn Fn()>,
    /// Rewind cleanly back to `.init` (`PC=0, BR=0, DIR=+1`).
    pub on_rewind_init: Rc<dyn Fn()>,
    /// Isolate 3D rods corresponding to a clicked source line in the trace list.
    pub on_probe_line: Rc<dyn Fn(usize)>,
    /// Focus & isolate a hotspot rod in the 3D viewport.
    pub on_focus_hot_rod: Rc<dyn Fn(usize)>,
}

/// Builds the live **Time-Travel Debugger & Energy Attribution** panel docked inside Author Mode.
pub fn build_time_travel_debugger_panel(
    snap: &DebuggerSnapshot,
    scroll: &ScrollController,
    cb: DebuggerCallbacks,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();

    if !snap.active {
        return vstack([hstack([
            badge("Time-Travel Debugger")
                .variant(BadgeVariant::Default)
                .build(),
            label("Click Compile & Load above to activate step-forward / step-back debugging.")
                .caption()
                .secondary()
                .truncate()
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width()])
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.background(tc.surface)
                .border_top(1.0, tc.border)
                .flex_shrink(0.0)
        })
        .fill_width();
    }

    let dir_badge = if snap.state.dir >= 0 {
        badge("DIR +1 (Fwd)")
            .variant(BadgeVariant::Success)
            .build()
            .with_style(|s| s.flex_shrink(0.0))
    } else {
        badge("DIR -1 (Rev)")
            .variant(BadgeVariant::Warning)
            .build()
            .with_style(|s| s.flex_shrink(0.0))
    };
    let reset_badge = if snap.exact_reset_verified {
        badge("EXACT RESET VERIFIED")
            .variant(BadgeVariant::Success)
            .build()
            .with_style(|s| s.flex_shrink(0.0))
    } else {
        badge(format!(
            "Net {:+} · {} ops",
            snap.net_steps, snap.total_steps
        ))
        .variant(BadgeVariant::Info)
        .build()
        .with_style(|s| s.flex_shrink(0.0))
    };

    let controls = with_control_size(ControlSize::Small, || {
        hstack([
            button("Back")
                .variant(ButtonVariant::Secondary)
                .icon(icons::CHEVRON_LEFT)
                .build()
                .on_click(move || (cb.on_step_back)()),
            button("Step")
                .variant(ButtonVariant::Primary)
                .icon(icons::CHEVRON_RIGHT)
                .build()
                .on_click(move || (cb.on_step_forward)()),
            button("+4")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || (cb.on_step_four)()),
            button("Flip DIR")
                .variant(ButtonVariant::Ghost)
                .build()
                .on_click(move || (cb.on_flip_dir)()),
            button("Rewind")
                .variant(ButtonVariant::Ghost)
                .icon(icons::RESET)
                .build()
                .on_click(move || (cb.on_rewind_init)()),
            spacer().into(),
            dir_badge,
            reset_badge,
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .fill_width()
    });

    // Register & SRAM diff tiles (changed registers glow with primary accent border).
    let make_reg_tile = |name: &str, val: u8, changed: bool| {
        let bg = tc.surface_elevated;
        let border = if changed { tc.primary } else { tc.border };
        let name_ink = if changed {
            tc.primary
        } else {
            tc.text_secondary
        };
        hstack([
            label(name).caption().monospace().color(name_ink).build(),
            label(format!("{val:X}"))
                .caption()
                .monospace()
                .color(tc.text)
                .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Xs)
                .padding_block(Space::Px(2.0))
                .background(bg)
                .border(1.0, border)
                .corner_radius(Radius::Sm)
        })
    };

    let prev = snap.prev_state;
    let reg_row = hstack([
        make_reg_tile(
            "PC",
            snap.state.pc,
            prev.is_some_and(|p| p.pc != snap.state.pc),
        ),
        make_reg_tile(
            "BR",
            snap.state.br,
            prev.is_some_and(|p| p.br != snap.state.br),
        ),
        make_reg_tile(
            "R0",
            snap.state.regs[0],
            prev.is_some_and(|p| p.regs[0] != snap.state.regs[0]),
        ),
        make_reg_tile(
            "R1",
            snap.state.regs[1],
            prev.is_some_and(|p| p.regs[1] != snap.state.regs[1]),
        ),
        make_reg_tile(
            "R2",
            snap.state.regs[2],
            prev.is_some_and(|p| p.regs[2] != snap.state.regs[2]),
        ),
        make_reg_tile(
            "R3",
            snap.state.regs[3],
            prev.is_some_and(|p| p.regs[3] != snap.state.regs[3]),
        ),
        make_reg_tile(
            "M0",
            snap.state.mem[0],
            prev.is_some_and(|p| p.mem[0] != snap.state.mem[0]),
        ),
        make_reg_tile(
            "M1",
            snap.state.mem[1],
            prev.is_some_and(|p| p.mem[1] != snap.state.mem[1]),
        ),
        make_reg_tile(
            "M2",
            snap.state.mem[2],
            prev.is_some_and(|p| p.mem[2] != snap.state.mem[2]),
        ),
        make_reg_tile(
            "M3",
            snap.state.mem[3],
            prev.is_some_and(|p| p.mem[3] != snap.state.mem[3]),
        ),
    ])
    .align(AlignItems::Center)
    .gap(Space::Px(4.0))
    .build()
    .fill_width();

    // Synchronized PC source trace list.
    let mut trace_rows: Vec<View> = Vec::with_capacity(snap.program_rows.len());
    for &(pc, src_line, ref disasm) in &snap.program_rows {
        let is_active = pc == usize::from(snap.state.pc);
        let probe_cb = Rc::clone(&cb.on_probe_line);
        let bg = if is_active {
            tinted_surface(tc.primary, tc.surface_elevated, 0.16, 0.34).background
        } else {
            tc.background
        };
        let pc_marker = if is_active {
            icon(icons::PLAY)
                .size(10.0)
                .color(tc.primary)
                .build()
                .with_style(|s| s.width(12.0))
        } else {
            View::new().with_style(|s| s.width(12.0).height(10.0))
        };
        let row_content = hstack([
            pc_marker,
            label(format!("{pc:02}"))
                .caption()
                .monospace()
                .secondary()
                .build()
                .with_style(|s| s.width(20.0)),
            label(format!("L{src_line}"))
                .caption()
                .monospace()
                .secondary()
                .build()
                .with_style(|s| s.width(28.0)),
            label(disasm)
                .caption()
                .monospace()
                .truncate()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .fill_width();

        trace_rows.push(
            interactive_surface(row_content)
                .key(format!("dbg-pc-{pc}"))
                .label(format!("Inspect PC {pc} line {src_line}: {disasm}"))
                .padding_vh(Space::Px(2.0), Space::Xs)
                .corner_radius(Radius::Sm)
                .on_click(move || probe_cb(src_line))
                .build()
                .with_style(move |s| s.background(bg))
                .fill_width(),
        );
    }

    let trace_col = scroll_view(vstack(trace_rows).gap(Space::Px(2.0)).build().fill_width())
        .controller(scroll)
        .key_prefix("steric-debugger-trace")
        .build()
        .with_style(|s| {
            s.flex_grow(1.15)
                .flex_basis(0.0)
                .min_width(0.0)
                .height(126.0)
        });

    // Energy / Load Attribution (top-4 hottest rods clickable to focus & isolate in 3D).
    let mut hot_rows: Vec<View> = vec![
        label("ENERGY & LOAD HOTSPOTS")
            .caption()
            .secondary()
            .build(),
    ];
    if snap.hot_rods.is_empty() {
        hot_rows.push(
            label("Step simulation to rank rod dissipation & steric loads.")
                .caption()
                .secondary()
                .build(),
        );
    } else {
        for hr in snap.hot_rods.iter().take(4) {
            let ridx = hr.rod_idx;
            let focus_cb = Rc::clone(&cb.on_focus_hot_rod);
            let bar_w = (hr.share.clamp(0.08, 1.0) * 64.0).round();
            let row = hstack([
                label(&hr.rod_name)
                    .caption()
                    .monospace()
                    .truncate()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                View::new().with_style(move |s| {
                    s.width(bar_w)
                        .height(6.0)
                        .background(tc.warning)
                        .corner_radius(Radius::Sm)
                        .flex_shrink(0.0)
                }),
                label(format_force_si(hr.steric_force_si))
                    .caption()
                    .monospace()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(56.0)),
            ])
            .align(AlignItems::Center)
            .gap(Space::Xs)
            .build()
            .fill_width();

            hot_rows.push(
                interactive_surface(row)
                    .key(format!("dbg-hot-rod-{ridx}"))
                    .label(format!("Focus hot rod {}", hr.rod_name))
                    .padding_vh(Space::Px(2.0), Space::Xs)
                    .corner_radius(Radius::Sm)
                    .on_click(move || focus_cb(ridx))
                    .build()
                    .fill_width(),
            );
        }
    }

    let hot_col = vstack(hot_rows)
        .gap(Space::Px(3.0))
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .flex_basis(0.0)
                .min_width(0.0)
                .height(126.0)
        });

    let lower = hstack([
        trace_col,
        lumina_ui::layout::Divider::vertical()
            .build()
            .with_style(|s| s.height(120.0).flex_shrink(0.0)),
        hot_col,
    ])
    .align(AlignItems::Stretch)
    .gap(Space::Sm)
    .build()
    .fill_width();

    vstack([controls, reg_row, divider().build(), lower])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.background(tc.surface)
                .border_top(1.0, tc.border)
                .flex_shrink(0.0)
        })
        .key("steric-time-travel-debugger")
        .fill_width()
}
