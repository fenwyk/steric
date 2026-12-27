//! Verilog RTL syntax highlighter, diagnostic mapper, and live compilation drawer tab.

use std::ops::Range;

use lumina::{
    AlignItems, EventResult, Key, KeyEvent, Modifier, Overflow, Shortcut, Signal, Space, SpanStyle,
    StyledSpan, View,
};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, CodeEditorState, ControlSize, ResolvedSyntaxPalette, badge,
    button, code_editor, fn_highlighter, segmented_control, select, with_control_size,
};
use steric_eda::VERILOG_TEMPLATES;

use crate::icons;

/// Status of the most recent Verilog compile attempt displayed in the Verilog RTL tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerilogCompileStatus {
    /// Ready to compile (no build triggered yet).
    Idle,
    /// Last compile succeeded and loaded into the 3D viewport.
    Success(String),
    /// Last compile failed with an error summary.
    Error(String),
}

/// Installs a Verilog RTL syntax highlighter on `editor` using the active theme's WCAG-AA
/// [`ResolvedSyntaxPalette`].
pub fn install_verilog_highlighter(editor: &CodeEditorState) {
    editor.set_highlighter(fn_highlighter(highlight_verilog_line));
}

fn is_verilog_keyword(word: &str) -> bool {
    matches!(
        word,
        "module"
            | "endmodule"
            | "input"
            | "output"
            | "inout"
            | "wire"
            | "reg"
            | "assign"
            | "always"
            | "posedge"
            | "negedge"
            | "begin"
            | "end"
            | "if"
            | "else"
            | "case"
            | "endcase"
            | "localparam"
            | "parameter"
            | "initial"
    )
}

fn highlight_verilog_line(
    _line_idx: usize,
    line: &str,
    palette: &ResolvedSyntaxPalette,
    out: &mut Vec<StyledSpan>,
) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment `// ...`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            out.push(StyledSpan::new(
                i..bytes.len(),
                SpanStyle::new().color(palette.comment),
            ));
            break;
        }
        // Identifiers / keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[start..i];
            if is_verilog_keyword(word) {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.keyword),
                ));
            }
            continue;
        }
        // Numeric literals (including sized literals like `4'b0101`, `2'd1`, `4'hF`)
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'\'' || bytes[i] == b'_')
            {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.number),
            ));
            continue;
        }
        // Operators
        if matches!(
            b,
            b'~' | b'&'
                | b'|'
                | b'^'
                | b'+'
                | b'-'
                | b'='
                | b'<'
                | b'>'
                | b'!'
                | b'?'
                | b':'
                | b'@'
        ) {
            let start = i;
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'=' | b'&' | b'|' | b'^') {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.operator),
            ));
            continue;
        }
        i += 1;
    }
}

/// Converts a 1-based `(line, col)` compiler error location into a UTF-8 byte range in `source`
/// suitable for [`lumina_ui::widgets::EditorDiagnostic`].
#[must_use]
pub fn line_col_to_byte_range(source: &str, line: usize, col: usize) -> Range<usize> {
    let target_line = line.saturating_sub(1);
    let mut offset = 0usize;
    for (idx, seg) in source.split_inclusive('\n').enumerate() {
        if idx == target_line {
            let line_body = seg.trim_end_matches(['\r', '\n']);
            let col_off = col.saturating_sub(1).min(line_body.len());
            let start = offset + col_off;
            // Highlight up to the end of the token (or at least 1 byte / rest of line).
            let rest = &line_body[col_off..];
            let token_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, ';' | ',' | ')' | '('))
                .unwrap_or(rest.len())
                .max(1)
                .min(rest.len().max(1));
            let end = (start + token_len).min(source.len());
            return start..end.max(start);
        }
        offset += seg.len();
    }
    let end = source.len();
    end.saturating_sub(1)..end
}

/// Callbacks and state signals for the live Verilog RTL tab.
pub struct VerilogTabProps<'a> {
    /// Persistent rope-backed editor state.
    pub editor: &'a CodeEditorState,
    /// Selected starter template index.
    pub template_idx: &'a Signal<Option<usize>>,
    /// Dropdown open signal for the starter template selector.
    pub template_open: &'a Signal<bool>,
    /// Selected sequential PDK (`0` = PDK-1 Rotary, `1` = PDK-0 Linear).
    pub pdk_idx: &'a Signal<usize>,
    /// Latest compile result status.
    pub status: &'a Signal<VerilogCompileStatus>,
    /// Callback invoked when the user chooses a starter template.
    pub on_select_template: Box<dyn Fn(usize)>,
    /// Callback invoked when the user clicks "Compile & Load" or presses `⌘Enter`.
    pub on_compile: std::rc::Rc<dyn Fn()>,
    /// Callback invoked when the user clicks "Open…" to load a `.v` file.
    pub on_open_file: std::rc::Rc<dyn Fn()>,
    /// Callback invoked when the user clicks "Save…" to export the active Verilog source.
    pub on_save_file: std::rc::Rc<dyn Fn()>,
}

/// Builds the live **Verilog RTL** drawer tab with syntax highlighting, starter templates,
/// PDK selection, inline diagnostics, and one-click synthesis into the 3D viewport.
pub fn build_verilog_tab(props: VerilogTabProps<'_>) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let status = props.status.get();

    let template_names: Vec<&str> = VERILOG_TEMPLATES.iter().map(|t| t.name).collect();
    let compile_shortcut = Shortcut::new(Modifier::Primary, Key::Enter).display();

    let status_badge = match &status {
        VerilogCompileStatus::Idle => {
            badge(format!("Edit Verilog · {compile_shortcut} to compile"))
                .variant(BadgeVariant::Default)
                .build()
        }
        VerilogCompileStatus::Success(msg) => badge(msg).variant(BadgeVariant::Success).build(),
        VerilogCompileStatus::Error(msg) => Tooltip::new(msg)
            .trigger(badge(msg).variant(BadgeVariant::Error).build())
            .build(),
    };

    let on_compile_btn = props.on_compile.clone();
    let on_compile_key = props.on_compile.clone();
    let on_open = props.on_open_file.clone();
    let on_save = props.on_save_file.clone();

    let controls = with_control_size(ControlSize::Small, || {
        hstack([
            label("Template")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            select(&template_names, props.template_idx, props.template_open)
                .on_change(move |idx, _| (props.on_select_template)(idx))
                .build(),
            segmented_control(&["PDK-1 Rotary", "PDK-0 Linear"], props.pdk_idx)
                .size(ControlSize::Small)
                .build(),
            Tooltip::new("Synthesize Verilog into 3D mechanical rods, run DRC, and load live")
                .shortcut(compile_shortcut)
                .trigger(
                    button("Compile & Load")
                        .variant(ButtonVariant::Primary)
                        .icon(icons::CODE)
                        .build()
                        .on_click(move || on_compile_btn()),
                )
                .build(),
            Tooltip::new("Open a Verilog (.v) file from disk")
                .trigger(
                    button("Open…")
                        .variant(ButtonVariant::Ghost)
                        .build()
                        .on_click(move || on_open()),
                )
                .build(),
            Tooltip::new("Save current Verilog source (.v)")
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
        .gap(Space::Sm)
        .build()
        .with_style(|s| s.flex_shrink(0.0))
        .fill_width()
    });

    let editor_view = code_editor(props.editor)
        .key("steric-verilog-code-editor")
        .label("Verilog RTL source editor")
        .placeholder("// Write Verilog RTL and click Compile & Load…")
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
                on_compile_key();
                return EventResult::Consume;
            }
            EventResult::Propagate
        })
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_height(100.0)
                .border(1.0, tc.border)
                .overflow(Overflow::Hidden)
        })
        .fill_width();

    vstack([controls, editor_view])
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden))
        .fill_width()
        .fill_height()
}
