//! Pendulum reversible assembly syntax highlighter, diagnostic mapper, and live execution
//! workbench drawer tab (`steric-app`).

use std::ops::Range;
use std::rc::Rc;

use lumina::{
    AlignItems, EventResult, Key, KeyEvent, Modifier, Overflow, Radius, Shortcut, Signal, Space,
    SpanStyle, StyledSpan, View,
};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::{ThemeContext, accessible_ink};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, CodeEditorState, ControlSize, ResolvedSyntaxPalette, badge,
    button, code_editor, fn_highlighter, segmented_control, select, with_control_size,
};
use steric_eda::{JANUS_TEMPLATES, PENDULUM_TEMPLATES, PendulumState};

use crate::icons;

/// Assembly and execution status displayed in the Pendulum ASM drawer header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendulumAsmStatus {
    /// No custom program assembled yet.
    Idle,
    /// Program assembled and loaded onto the 2-Tier 3D Mirror Pendulum CPU.
    Ready(String),
    /// Assembly or validation error with diagnostic summary.
    Error(String),
}

/// Live architectural snapshot shown in the Pendulum ASM status strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendulumLiveReadout {
    /// Whether a custom Pendulum program is currently loaded on the workbench CPU.
    pub active: bool,
    /// Current architectural state (`R0..R3`, `PC`, `BR`, `DIR`).
    pub state: PendulumState,
    /// Net signed step counter (`+1` per forward step, `-1` per reverse step).
    pub net_steps: i64,
    /// Total instructions executed (forward + reverse) since assemble/reset.
    pub total_steps: u64,
    /// True when the program stepped away from initial state and reversed cleanly back to exact reset.
    pub exact_reset_verified: bool,
    /// Human-readable disassembly of the next instruction to execute (accounting for `DIR`).
    pub next_instr: String,
    /// Number of instructions in the loaded program.
    pub program_len: usize,
    /// Latest measured physical ancilla clearance (`max_ancilla_pos_q`, if sampled).
    pub last_ancilla_residual: Option<String>,
}

impl Default for PendulumLiveReadout {
    fn default() -> Self {
        Self {
            active: false,
            state: PendulumState::fibonacci_reset(),
            net_steps: 0,
            total_steps: 0,
            exact_reset_verified: false,
            next_instr: "—".to_owned(),
            program_len: 0,
            last_ancilla_residual: None,
        }
    }
}

/// Installs a Pendulum assembly syntax highlighter on `editor` using the active theme's WCAG-AA
/// [`ResolvedSyntaxPalette`].
pub fn install_pendulum_highlighter(editor: &CodeEditorState) {
    editor.set_highlighter(fn_highlighter(highlight_pendulum_line));
}

/// Installs a Janus structured reversible language syntax highlighter on `editor` using the
/// active theme's WCAG-AA [`ResolvedSyntaxPalette`].
pub fn install_janus_highlighter(editor: &CodeEditorState) {
    editor.set_highlighter(fn_highlighter(highlight_janus_line));
}

fn is_janus_keyword(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "procedure"
            | "init"
            | "mem"
            | "if"
            | "then"
            | "else"
            | "fi"
            | "from"
            | "do"
            | "loop"
            | "until"
            | "call"
            | "uncall"
            | "local"
            | "delocal"
            | "rotl"
            | "rotr"
            | "skip"
    )
}

fn highlight_janus_line(
    _line_idx: usize,
    line: &str,
    palette: &ResolvedSyntaxPalette,
    out: &mut Vec<StyledSpan>,
) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            out.push(StyledSpan::new(
                i..bytes.len(),
                SpanStyle::new().color(palette.comment),
            ));
            break;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[start..i];
            if is_janus_keyword(word) {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.keyword),
                ));
            } else if is_pendulum_register(word) || word.eq_ignore_ascii_case("m") {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.type_name),
                ));
            } else if i < bytes.len() && bytes[i] == b'(' {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.function),
                ));
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.number),
            ));
            continue;
        }
        if matches!(
            b,
            b'+' | b'-' | b'^' | b'<' | b'>' | b'=' | b'!' | b'[' | b']'
        ) {
            out.push(StyledSpan::new(
                i..i + 1,
                SpanStyle::new().color(palette.operator),
            ));
        }
        i += 1;
    }
}

fn is_pendulum_opcode(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "ADD"
            | "SUB"
            | "XOR"
            | "ROTL"
            | "ROTR"
            | "SWAP"
            | "EXCH"
            | "XORL"
            | "BNEZ"
            | "COMEFROM"
            | "NOP"
    )
}

fn is_pendulum_register(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "R0" | "R1" | "R2" | "R3" | "M0" | "M1" | "M2" | "M3"
    )
}

fn highlight_pendulum_line(
    _line_idx: usize,
    line: &str,
    palette: &ResolvedSyntaxPalette,
    out: &mut Vec<StyledSpan>,
) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        // Comments `; ...`, `# ...`, or `// ...`
        if b == b';' || b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            out.push(StyledSpan::new(
                i..bytes.len(),
                SpanStyle::new().color(palette.comment),
            ));
            break;
        }
        // Assembler directives `.init`
        if b == b'.' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.keyword),
            ));
            continue;
        }
        // Identifiers, opcodes, registers, and labels (`name:`)
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[start..i];
            if i < bytes.len() && bytes[i] == b':' {
                i += 1;
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.function),
                ));
            } else if is_pendulum_opcode(word) {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.keyword),
                ));
            } else if is_pendulum_register(word) {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.type_name),
                ));
            }
            continue;
        }
        // Numeric literals (`0..15`, `0xF`, `0b1010`)
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.number),
            ));
            continue;
        }
        // Assignment & punctuation operators
        if matches!(b, b'=' | b',' | b':' | b'[' | b']') {
            out.push(StyledSpan::new(
                i..i + 1,
                SpanStyle::new().color(palette.operator),
            ));
        }
        i += 1;
    }
}

/// Converts a 1-based `(line, col, len)` assembler error span into a UTF-8 byte range in `source`.
#[must_use]
pub fn span_to_byte_range(source: &str, line: usize, col: usize, len: usize) -> Range<usize> {
    let target_line = line.saturating_sub(1);
    let mut offset = 0usize;
    for (idx, seg) in source.split_inclusive('\n').enumerate() {
        if idx == target_line {
            let line_body = seg.trim_end_matches(['\r', '\n']);
            let col_off = col.saturating_sub(1).min(line_body.len());
            let start = offset + col_off;
            let end = (start + len.max(1)).min(offset + line_body.len().max(col_off));
            return start..end.max(start);
        }
        offset += seg.len();
    }
    let end = source.len();
    end.saturating_sub(1)..end
}

/// State signals and callbacks wired into the **Pendulum / Janus** workbench tab.
pub struct PendulumTabProps<'a> {
    /// Persistent rope-backed editor state.
    pub editor: &'a CodeEditorState,
    /// Editor source language (`0 = Pendulum ASM`, `1 = Janus`).
    pub lang_sig: &'a Signal<usize>,
    /// Selected starter program template index.
    pub template_idx: &'a Signal<Option<usize>>,
    /// Dropdown open signal for the starter program selector.
    pub template_open: &'a Signal<bool>,
    /// Execution direction segmented control (`0 = Forward (+1)`, `1 = Reverse (-1)`).
    pub rev_dir_sig: &'a Signal<usize>,
    /// Latest assemble/load status.
    pub status: &'a Signal<PendulumAsmStatus>,
    /// Reactive readout strip (built inside a separate `component(...)` so typing never flickers).
    pub readout_view: View,
    /// Callback invoked when the user toggles between Pendulum ASM (`0`) and Janus (`1`).
    pub on_select_lang: Box<dyn Fn(usize)>,
    /// Callback invoked when the user picks a starter program template.
    pub on_select_template: Box<dyn Fn(usize)>,
    /// Callback invoked when the user clicks "Assemble/Compile & Load" or presses `⌘Enter`.
    pub on_assemble: Rc<dyn Fn()>,
    /// Callback invoked to synthesize the program into the Autonomous Stored-Program 8-Phase ROM CPU.
    pub on_load_autonomous: Rc<dyn Fn()>,
    /// Callback invoked to execute `N` instruction steps in the active direction (`+1` or `-1`).
    pub on_step_cycles: Rc<dyn Fn(usize)>,
    /// Callback invoked to reset the loaded program back to `.init` (`PC=0, BR=0, DIR=+1`).
    pub on_reset_program: Rc<dyn Fn()>,
    /// Callback invoked when the user opens a `.pasm` or `.janus` source file.
    pub on_open_file: Rc<dyn Fn()>,
    /// Callback invoked when the user saves the active `.pasm` or `.janus` source file.
    pub on_save_file: Rc<dyn Fn()>,
}

/// Builds the live **Pendulum / Janus** drawer tab with syntax highlighting, starter reversible
/// programs, inline diagnostics, autonomous ROM synthesis, forward/reverse stepping, and live
/// register telemetry.
pub fn build_pendulum_tab(props: PendulumTabProps<'_>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let status = props.status.get();
    let is_janus = props.lang_sig.get() == 1;

    let template_names: Vec<&str> = if is_janus {
        JANUS_TEMPLATES.iter().map(|t| t.name).collect()
    } else {
        PENDULUM_TEMPLATES.iter().map(|t| t.name).collect()
    };
    let assemble_shortcut = Shortcut::new(Modifier::Primary, Key::Enter).display();

    let status_badge = match &status {
        PendulumAsmStatus::Idle => badge(if is_janus {
            format!("{assemble_shortcut} compile")
        } else {
            format!("{assemble_shortcut} assemble")
        })
        .variant(BadgeVariant::Default)
        .build(),
        PendulumAsmStatus::Ready(msg) => badge(msg).variant(BadgeVariant::Success).build(),
        PendulumAsmStatus::Error(msg) => Tooltip::new(msg)
            .trigger(badge(msg).variant(BadgeVariant::Error).build())
            .build(),
    };

    let on_assemble_btn = Rc::clone(&props.on_assemble);
    let on_assemble_key = Rc::clone(&props.on_assemble);
    let on_load_auto_btn = Rc::clone(&props.on_load_autonomous);
    let on_step_1 = Rc::clone(&props.on_step_cycles);
    let on_step_4 = Rc::clone(&props.on_step_cycles);
    let on_reset = Rc::clone(&props.on_reset_program);
    let on_open = Rc::clone(&props.on_open_file);
    let on_save = Rc::clone(&props.on_save_file);

    let compile_label = if is_janus {
        "Compile & Load"
    } else {
        "Assemble & Load"
    };
    let compile_tooltip = if is_janus {
        "Compile Janus to Pendulum ASM and load onto the 2-Tier 3D Mirror CPU"
    } else {
        "Assemble Pendulum code and load onto the 2-Tier 3D Mirror CPU"
    };

    let controls = with_control_size(ControlSize::Small, || {
        hstack([
            segmented_control(&["ASM", "Janus"], props.lang_sig)
                .size(ControlSize::Small)
                .on_change(move |idx| (props.on_select_lang)(idx))
                .build(),
            select(&template_names, props.template_idx, props.template_open)
                .on_change(move |idx, _| (props.on_select_template)(idx))
                .build(),
            Tooltip::new(compile_tooltip)
                .shortcut(assemble_shortcut)
                .trigger(
                    button(compile_label)
                        .variant(ButtonVariant::Primary)
                        .icon(icons::CODE)
                        .build()
                        .on_click(move || on_assemble_btn()),
                )
                .build(),
            Tooltip::new(
                "Synthesize into the Autonomous Stored-Program 8-Phase Computer (physical PC/BR/ROM, zero host stepping)",
            )
            .trigger(
                button("Auto ROM")
                    .variant(ButtonVariant::Secondary)
                    .build()
                    .on_click(move || on_load_auto_btn()),
            )
            .build(),
            segmented_control(&["Fwd", "Rev"], props.rev_dir_sig)
                .size(ControlSize::Small)
                .build(),
            Tooltip::new("Execute 1 Pendulum cycle in the active direction and update 3D rods")
                .trigger(
                    button("+1")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || on_step_1(1)),
                )
                .build(),
            Tooltip::new("Execute 4 Pendulum cycles in the active direction")
                .trigger(
                    button("+4")
                        .variant(ButtonVariant::Secondary)
                        .build()
                        .on_click(move || on_step_4(4)),
                )
                .build(),
            Tooltip::new("Reset R0..R3, M0..M3, PC=0, BR=0, DIR=+1 to .init/.mem")
                .trigger(
                    button("Reset")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_reset()),
                )
                .build(),
            Tooltip::new("Open a .pasm or .janus source file")
                .trigger(
                    button("Open…")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_open()),
                )
                .build(),
            Tooltip::new("Save current reversible source file")
                .trigger(
                    button("Save…")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_save()),
                )
                .build(),
            spacer().into(),
            status_badge,
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(|s| s.flex_shrink(0.0))
        .fill_width()
    });

    let placeholder_text = if is_janus {
        "// Write Janus (procedure main() { from r3 == 0 do r0 += r1 ... until r3 == 0 })…"
    } else {
        "; Write Pendulum assembly (ADD, SUB, XOR, ROTL, ROTR, SWAP, EXCH, XORL, BNEZ, COMEFROM, NOP)…"
    };

    let editor_view = code_editor(props.editor)
        .key("steric-pendulum-code-editor")
        .label("Reversible language source editor")
        .placeholder(placeholder_text)
        .line_numbers(true)
        .highlight_active_line(true)
        .tab_width(4)
        .insert_spaces(true)
        .on_key_override(move |ev: &KeyEvent, _state| {
            if let KeyEvent::Down {
                key: Key::Enter,
                modifiers,
                ..
            } = ev
                && (modifiers.ctrl || modifiers.meta)
            {
                on_assemble_key();
                return EventResult::Consume;
            }
            EventResult::Propagate
        })
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_height(90.0)
                .border(1.0, tc.border)
                .overflow(Overflow::Hidden)
        })
        .fill_width();

    vstack([controls, props.readout_view, editor_view])
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
        .fill_width()
        .fill_height()
}

/// Builds the live register/PC/BR telemetry strip displayed above the Pendulum ASM editor.
pub fn build_pendulum_readout_strip(readout: &PendulumLiveReadout) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    if !readout.active {
        return hstack([label(
            "Click Assemble & Load (or ⌘Enter) to synthesize your Pendulum program onto the 2-Tier 3D Mirror CPU.",
        )
        .caption()
        .secondary()
        .build()])
        .align(AlignItems::Center)
        .build()
        .with_style(|s| {
            s.padding_block(Space::Xs)
                .padding_inline(Space::Sm)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .flex_shrink(0.0)
        })
        .fill_width();
    }

    let st = readout.state;
    let dir_str = if st.dir >= 0 { "+1" } else { "-1" };
    let regs_str = format!(
        "R0={:<2} R1={:<2} R2={:<2} R3={:<2}  ·  SRAM=[{},{},{},{}]  ·  PC={}/{}  ·  BR={}  ·  DIR={dir_str}  ·  Net={:+}",
        st.regs[0],
        st.regs[1],
        st.regs[2],
        st.regs[3],
        st.mem[0],
        st.mem[1],
        st.mem[2],
        st.mem[3],
        st.pc,
        readout.program_len,
        st.br,
        readout.net_steps,
    );
    let next_ink = accessible_ink(tc.primary, tc.surface, 4.5);

    let mut items: Vec<View> = vec![
        label(regs_str)
            .caption()
            .monospace()
            .tabular_nums()
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
        label(format!("·  Next: {}", readout.next_instr))
            .caption()
            .monospace()
            .color(next_ink)
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
        spacer().into(),
    ];

    if let Some(anc) = &readout.last_ancilla_residual {
        items.push(
            badge(format!("Ancillas {anc}"))
                .variant(BadgeVariant::Default)
                .build(),
        );
    }

    if readout.exact_reset_verified {
        items.push(
            badge("Exact Reset Verified (0 Garbage)")
                .variant(BadgeVariant::Success)
                .build(),
        );
    }

    hstack(items)
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(|s| {
            s.padding_block(Space::Xs)
                .padding_inline(Space::Sm)
                .background(tc.surface)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .flex_shrink(0.0)
        })
        .fill_width()
}
