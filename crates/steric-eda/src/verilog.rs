//! Built-in zero-dependency Verilog RTL subset compiler with automatic `yosys` fallback.
//!
//! Translates standard combinational and sequential Verilog modules directly into `steric-eda`'s
//! [`Netlist`] IR and synthesizes them onto `PDK-0` (linear rods) or `PDK-1` (Merkle rotary
//! 4-bar linkages) with swept-AABB DRC.
//!
//! Supported built-in subset (no external tools required):
//! - `module <name>(...); ... endmodule` (ANSI and classic port lists)
//! - `input`, `output`, `wire`, `reg` declarations with optional `[MSB:LSB]` vectors and initializers
//! - `assign lhs = expr;` combinational logic (`~`, `!`, `&`, `|`, `^`, `~&`, `~|`, `~^`, `+`, `-`,
//!   `==`, `!=`, ternary `?:`, indexing `a[i]`, slicing `a[hi:lo]`, concatenation `{a, b}`,
//!   sized/unsized literals `4'b0101`, `4'd3`, `4'hF`, `0`, `1`)
//! - `always @(posedge clk)` with `<=` non-blocking assignments and `if (...) ... else ...`
//!
//! If an unsupported construct is encountered and `yosys` is available on `PATH` (or Homebrew
//! locations), compilation transparently falls back to `yosys` + [`parse_yosys_json`].

use std::collections::{BTreeMap, HashMap};
#[cfg(not(target_arch = "wasm32"))]
use std::process::Command;

use serde::{Deserialize, Serialize};
use steric_sim::{CircuitSpec, MaterialPreset};
use thiserror::Error;

use crate::drc::{DrcIssue, DrcSeverity, LayoutStats, compute_layout_stats, run_full_drc};
#[cfg(not(target_arch = "wasm32"))]
use crate::netlist::parse_yosys_json;
use crate::netlist::{LogicGateKind, Netlist, NetlistBuilder, NetlistError, lower_and_balance};
use crate::pdk::Pdk0Rules;
use crate::place_route::place_and_route;
use crate::sequential::{
    SequentialPdk, lower_and_balance_sequential, place_and_route_sequential_with_pdk,
};

/// Starter Verilog templates shipped with `steric` so users can edit and synthesize live.
#[derive(Debug, Clone, Copy)]
pub struct VerilogTemplate {
    /// Human-readable display name.
    pub name: &'static str,
    /// Short one-line description.
    pub summary: &'static str,
    /// Starter Verilog source code.
    pub source: &'static str,
}

/// Built-in starter Verilog templates (combinational and sequential).
pub const VERILOG_TEMPLATES: &[VerilogTemplate] = &[
    VerilogTemplate {
        name: "2-Input NOR Gate",
        summary: "Minimal combinational steric NOR gate",
        source: r#"// Minimal 2-input mechanical NOR gate (PDK-0 retractile)
module nor_gate (
    input  a,
    input  b,
    output y
);
    assign y = ~(a | b);
endmodule
"#,
    },
    VerilogTemplate {
        name: "1-Bit Full Adder",
        summary: "Combinational sum + carry-out from a, b, cin",
        source: r#"// 1-Bit Mechanical Full Adder
module full_adder (
    input  a,
    input  b,
    input  cin,
    output sum,
    output cout
);
    assign sum  = a ^ b ^ cin;
    assign cout = (a & b) | (cin & (a ^ b));
endmodule
"#,
    },
    VerilogTemplate {
        name: "2-Bit Counter",
        summary: "Sequential 2-bit counter (0 -> 1 -> 2 -> 3 -> 0)",
        source: r#"// Sequential 2-Bit Mechanical Counter (4-phase feedback)
module counter_2bit (
    input            clk,
    output reg [1:0] q
);
    always @(posedge clk) begin
        q <= q + 2'd1;
    end
endmodule
"#,
    },
    VerilogTemplate {
        name: "4-Bit Accumulator",
        summary: "Programmable 4-bit adder + register (q <= q + inc)",
        source: r#"// Programmable 4-Bit Mechanical Accumulator
// Toggle inc[3:0] in the left sidebar to change the step size live!
module accumulator_4bit (
    input            clk,
    input      [3:0] inc,
    output reg [3:0] q
);
    always @(posedge clk) begin
        q <= q + inc;
    end
endmodule
"#,
    },
    VerilogTemplate {
        name: "4-Bit Shift Register",
        summary: "Serial-in parallel-out shift register with live din",
        source: r#"// 4-Bit Mechanical Shift Register
// Toggle din in the left sidebar to shift bits through q[3:0].
module shift_reg_4bit (
    input            clk,
    input            din,
    output reg [3:0] q
);
    always @(posedge clk) begin
        q <= {q[2:0], din};
    end
endmodule
"#,
    },
    VerilogTemplate {
        name: "4-Bit Mini ALU",
        summary: "Selectable ADD / XOR / NOR accumulator (op[1:0], imm[3:0])",
        source: r#"// 4-Bit Mechanical Mini ALU + Accumulator
// op=0: ADD, op=1: SUB, op=2: NOR, op=3: XOR
module mini_alu_4bit (
    input            clk,
    input      [1:0] op,
    input      [3:0] imm,
    output reg [3:0] acc
);
    wire [3:0] sum_res = acc + imm;
    wire [3:0] sub_res = acc - imm;
    wire [3:0] nor_res = ~(acc | imm);
    wire [3:0] xor_res = acc ^ imm;

    always @(posedge clk) begin
        acc <= op[1] ? (op[0] ? xor_res : nor_res)
                     : (op[0] ? sub_res : sum_res);
    end
endmodule
"#,
    },
];

/// Compilation options for [`compile_verilog_to_circuit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VerilogCompileOptions {
    /// Physical material / scale regime.
    pub material: MaterialPreset,
    /// Target mechanical PDK for sequential circuits.
    pub pdk: SequentialPdk,
    /// Reduced-unit clock period (e.g. `180.0`–`240.0`).
    pub period_reduced: f64,
}

impl Default for VerilogCompileOptions {
    fn default() -> Self {
        Self {
            material: MaterialPreset::DiamondNm,
            pdk: SequentialPdk::Pdk1Rotary,
            period_reduced: 200.0,
        }
    }
}

/// Result of compiling Verilog RTL all the way to a 3D mechanical [`CircuitSpec`].
#[derive(Debug, Clone)]
pub struct CompiledVerilog {
    /// Compiled module name.
    pub module_name: String,
    /// Whether the module contains sequential flip-flops (`always @(posedge clk)`).
    pub is_sequential: bool,
    /// Whether compilation used the built-in Rust front-end or external `yosys`.
    pub backend: &'static str,
    /// Gate-level Boolean netlist (retained for exact truth-table testbench verification).
    pub netlist: Netlist,
    /// 1-based Verilog source line map (`signal_name -> line`) for bidirectional 3D cross-probing.
    pub net_source_lines: BTreeMap<String, usize>,
    /// Complete 3D mechanical circuit ready for `SimWorld` and `steric-app`.
    pub spec: CircuitSpec,
    /// Full swept-AABB DRC results.
    pub drc_issues: Vec<DrcIssue>,
    /// Layout footprint / rod / DOF statistics.
    pub stats: LayoutStats,
}

impl CompiledVerilog {
    /// Number of DRC errors.
    #[must_use]
    pub fn drc_errors(&self) -> usize {
        self.drc_issues
            .iter()
            .filter(|i| i.severity == DrcSeverity::Error)
            .count()
    }

    /// Number of DRC warnings.
    #[must_use]
    pub fn drc_warnings(&self) -> usize {
        self.drc_issues
            .iter()
            .filter(|i| i.severity == DrcSeverity::Warning)
            .count()
    }
}

/// Structured Verilog compilation error with 1-based line and column coordinates for editor diagnostics.
#[derive(Debug, Error)]
#[error("line {line}, col {col}: {message}")]
pub struct VerilogCompileError {
    /// 1-based line number in the Verilog source.
    pub line: usize,
    /// 1-based UTF-8 column number.
    pub col: usize,
    /// Human-readable error message.
    pub message: String,
}

impl VerilogCompileError {
    fn new(line: usize, col: usize, message: impl Into<String>) -> Self {
        Self {
            line: line.max(1),
            col: col.max(1),
            message: message.into(),
        }
    }
}

/// Compiles Verilog RTL into a gate-level [`Netlist`], using the built-in zero-dependency compiler
/// first and transparently falling back to `yosys` (if installed) for advanced constructs.
///
/// # Errors
/// Returns [`VerilogCompileError`] with line/column diagnostics if parsing or lowering fails.
pub fn compile_verilog_to_netlist(
    source: &str,
) -> Result<(Netlist, &'static str), VerilogCompileError> {
    match compile_builtin_verilog(source) {
        Ok(nl) => Ok((nl, "built-in RTL")),
        Err(builtin_err) => {
            if let Some(yosys_bin) = find_yosys_binary() {
                match compile_via_yosys(&yosys_bin, source) {
                    Ok(nl) => Ok((nl, "Yosys")),
                    Err(yosys_msg) => Err(VerilogCompileError::new(
                        builtin_err.line,
                        builtin_err.col,
                        format!(
                            "{} (Yosys fallback also failed: {yosys_msg})",
                            builtin_err.message
                        ),
                    )),
                }
            } else {
                Err(builtin_err)
            }
        }
    }
}

/// Compiles Verilog RTL all the way to a DRC-checked 3D mechanical [`CircuitSpec`].
///
/// # Errors
/// Returns [`VerilogCompileError`] if parsing, synthesis, or steric lowering fails.
pub fn compile_verilog_to_circuit(
    source: &str,
    opts: VerilogCompileOptions,
) -> Result<CompiledVerilog, VerilogCompileError> {
    let (netlist, backend) = compile_verilog_to_netlist(source)?;
    let module_name = netlist.name.clone();
    let is_sequential = netlist.is_sequential();
    let rules = Pdk0Rules::for_material(opts.material);

    let spec = if is_sequential {
        let graph = lower_and_balance_sequential(&netlist).map_err(|e| map_netlist_err(&e))?;
        place_and_route_sequential_with_pdk(&graph, rules, opts.period_reduced, opts.pdk).spec
    } else {
        let balanced = lower_and_balance(&netlist, true).map_err(|e| map_netlist_err(&e))?;
        place_and_route(&balanced, rules, opts.period_reduced).spec
    };

    let drc_issues = run_full_drc(&spec, rules);
    let stats = compute_layout_stats(&spec);
    let net_source_lines = extract_verilog_net_source_lines(source);

    Ok(CompiledVerilog {
        module_name,
        is_sequential,
        backend,
        netlist,
        net_source_lines,
        spec,
        drc_issues,
        stats,
    })
}

/// Extracts a 1-based Verilog source line map from signal declarations and `assign` / `<=`
/// assignments so `steric-app` can cross-probe between Verilog source lines and 3D rods.
#[must_use]
pub fn extract_verilog_net_source_lines(source: &str) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let code = raw_line.split("//").next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        // Prefer assignment lines (`assign <lhs> = ...` or `<lhs> <= ...`) over port declarations.
        if let Some(rest) = code.strip_prefix("assign ") {
            if let Some(lhs) = rest.split('=').next()
                && let Some(ident) = first_verilog_ident(lhs)
            {
                map.insert(ident, line_no);
            }
            continue;
        }
        if let Some((lhs, _)) = code.split_once("<=") {
            if let Some(ident) = first_verilog_ident(lhs) {
                map.insert(ident, line_no);
            }
            continue;
        }
        // Port or net declarations (`input`, `output`, `wire`, `reg`).
        let is_decl = code.starts_with("input")
            || code.starts_with("output")
            || code.starts_with("wire")
            || code.starts_with("reg");
        if is_decl {
            let lhs = code.split('=').next().unwrap_or(code);
            let mut last_ident: Option<String> = None;
            for tok in lhs.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if tok.is_empty()
                    || matches!(
                        tok,
                        "input" | "output" | "inout" | "wire" | "reg" | "signed" | "unsigned"
                    )
                    || tok.chars().all(|c| c.is_ascii_digit())
                {
                    continue;
                }
                last_ident = Some(tok.to_owned());
            }
            if let Some(ident) = last_ident {
                map.entry(ident).or_insert(line_no);
            }
        }
    }
    map
}

fn first_verilog_ident(s: &str) -> Option<String> {
    let trimmed = s.trim();
    let end = trimmed
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(trimmed.len());
    let cand = &trimmed[..end];
    if !cand.is_empty()
        && cand
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
    {
        Some(cand.to_owned())
    } else {
        None
    }
}

fn map_netlist_err(err: &NetlistError) -> VerilogCompileError {
    VerilogCompileError::new(1, 1, format!("steric synthesis error: {err}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn find_yosys_binary() -> Option<String> {
    for candidate in ["yosys", "/opt/homebrew/bin/yosys", "/usr/local/bin/yosys"] {
        if Command::new(candidate)
            .arg("-V")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(candidate.to_owned());
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn find_yosys_binary() -> Option<String> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn compile_via_yosys(yosys_bin: &str, source: &str) -> Result<Netlist, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir();
    let stamp = std::process::id();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let v_path = tmp.join(format!("steric_live_{stamp}_{seq}.v"));
    let json_path = tmp.join(format!("steric_live_{stamp}_{seq}.json"));
    std::fs::write(&v_path, source).map_err(|e| format!("write temp Verilog: {e}"))?;
    let script = format!(
        "read_verilog {}; synth -flatten -auto-top; dfflegalize -cell $_DFF_P_ 01; abc -g NOR,AND,OR,XOR,NAND,XNOR,ANDNOT; opt_clean -purge; write_json {}",
        v_path.display(),
        json_path.display()
    );
    let output = Command::new(yosys_bin)
        .args(["-q", "-p", &script])
        .output()
        .map_err(|e| format!("spawn yosys: {e}"))?;
    let _ = std::fs::remove_file(&v_path);
    if !output.status.success() {
        let _ = std::fs::remove_file(&json_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first_line = stderr.lines().next().unwrap_or("syntax error").trim();
        return Err(first_line.to_owned());
    }
    let json = std::fs::read_to_string(&json_path).map_err(|e| format!("read Yosys JSON: {e}"))?;
    let _ = std::fs::remove_file(&json_path);
    parse_yosys_json(&json, None).map_err(|e| e.to_string())
}

#[cfg(target_arch = "wasm32")]
fn compile_via_yosys(_yosys_bin: &str, _source: &str) -> Result<Netlist, String> {
    Err("external yosys fallback is unavailable on wasm32".to_owned())
}

// =============================================================================
// Built-in Zero-Dependency Verilog RTL Subset Compiler
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Number { value: u64, width: Option<usize> },
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Colon,
    Question,
    At,
    Eq,
    EqEq,
    BangEq,
    LtEq,
    Tilde,
    Bang,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    TildeAmp,
    TildePipe,
    TildeCaret,
    Plus,
    Minus,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    line: usize,
    col: usize,
}

fn tokenize(src: &str) -> Result<Vec<Token>, VerilogCompileError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            let start_col = col;
            i += 2;
            col += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    col += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(VerilogCompileError::new(
                    start_line,
                    start_col,
                    "unterminated block comment",
                ));
            }
            continue;
        }

        let start_col = col;
        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let ident = String::from_utf8_lossy(&bytes[start..i]).into_owned();
            out.push(Token {
                kind: TokKind::Ident(ident),
                line,
                col: start_col,
            });
            continue;
        }

        // Number: plain decimal or sized literal like 4'b0101 / 4'd3 / 4'hF
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let lead_str: String = String::from_utf8_lossy(&bytes[start..i])
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let lead_val: u64 = lead_str.parse().map_err(|_| {
                VerilogCompileError::new(line, start_col, format!("invalid number '{lead_str}'"))
            })?;

            if i < bytes.len() && bytes[i] == b'\'' {
                i += 1;
                col += 1;
                if i >= bytes.len() {
                    return Err(VerilogCompileError::new(
                        line,
                        start_col,
                        "expected radix (b, d, h) after `'`",
                    ));
                }
                let radix_ch = (bytes[i] as char).to_ascii_lowercase();
                i += 1;
                col += 1;
                let radix = match radix_ch {
                    'b' => 2,
                    'd' => 10,
                    'h' => 16,
                    _ => {
                        return Err(VerilogCompileError::new(
                            line,
                            start_col,
                            format!("unsupported literal radix `'{radix_ch}` (use b, d, or h)"),
                        ));
                    }
                };
                let digits_start = i;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let digits: String = String::from_utf8_lossy(&bytes[digits_start..i])
                    .chars()
                    .filter(|&c| c != '_')
                    .collect();
                let value = u64::from_str_radix(&digits, radix).map_err(|_| {
                    VerilogCompileError::new(
                        line,
                        start_col,
                        format!("invalid base-{radix} literal '{digits}'"),
                    )
                })?;
                let width = (lead_val as usize).clamp(1, 32);
                out.push(Token {
                    kind: TokKind::Number {
                        value,
                        width: Some(width),
                    },
                    line,
                    col: start_col,
                });
            } else {
                out.push(Token {
                    kind: TokKind::Number {
                        value: lead_val,
                        width: None,
                    },
                    line,
                    col: start_col,
                });
            }
            continue;
        }

        // Two-character operators
        let next = bytes.get(i + 1).copied();
        let two = match (b, next) {
            (b'=', Some(b'=')) => Some(TokKind::EqEq),
            (b'!', Some(b'=')) => Some(TokKind::BangEq),
            (b'<', Some(b'=')) => Some(TokKind::LtEq),
            (b'&', Some(b'&')) => Some(TokKind::AmpAmp),
            (b'|', Some(b'|')) => Some(TokKind::PipePipe),
            (b'~', Some(b'&')) => Some(TokKind::TildeAmp),
            (b'~', Some(b'|')) => Some(TokKind::TildePipe),
            (b'~', Some(b'^')) | (b'^', Some(b'~')) => Some(TokKind::TildeCaret),
            _ => None,
        };
        if let Some(kind) = two {
            out.push(Token {
                kind,
                line,
                col: start_col,
            });
            i += 2;
            col += 2;
            continue;
        }

        let one = match b {
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b'[' => TokKind::LBracket,
            b']' => TokKind::RBracket,
            b'{' => TokKind::LBrace,
            b'}' => TokKind::RBrace,
            b',' => TokKind::Comma,
            b';' => TokKind::Semi,
            b':' => TokKind::Colon,
            b'?' => TokKind::Question,
            b'@' => TokKind::At,
            b'=' => TokKind::Eq,
            b'~' => TokKind::Tilde,
            b'!' => TokKind::Bang,
            b'&' => TokKind::Amp,
            b'|' => TokKind::Pipe,
            b'^' => TokKind::Caret,
            b'+' => TokKind::Plus,
            b'-' => TokKind::Minus,
            _ => {
                return Err(VerilogCompileError::new(
                    line,
                    start_col,
                    format!("unexpected character '{}'", b as char),
                ));
            }
        };
        out.push(Token {
            kind: one,
            line,
            col: start_col,
        });
        i += 1;
        col += 1;
    }

    out.push(Token {
        kind: TokKind::Eof,
        line,
        col,
    });
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortDir {
    Input,
    Output,
    Internal,
}

#[derive(Debug, Clone)]
struct SignalDecl {
    name: String,
    dir: PortDir,
    is_reg: bool,
    width: usize,
    init_value: u64,
}

#[derive(Debug, Clone)]
enum Expr {
    Ident(String, usize, usize),
    Number {
        value: u64,
        width: Option<usize>,
    },
    Index {
        name: String,
        bit: usize,
        line: usize,
        col: usize,
    },
    Slice {
        name: String,
        msb: usize,
        lsb: usize,
        line: usize,
        col: usize,
    },
    Concat(Vec<Expr>),
    Unary {
        op: UnaryOp,
        rhs: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_e: Box<Expr>,
        else_e: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy)]
enum UnaryOp {
    BitNot,
    LogNot,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Xnor,
    Add,
    Sub,
    Eq,
    Neq,
}

#[derive(Debug, Clone)]
enum SeqStmt {
    Assign {
        lhs: String,
        rhs: Expr,
        line: usize,
        col: usize,
    },
    If {
        cond: Expr,
        then_body: Vec<SeqStmt>,
        else_body: Vec<SeqStmt>,
    },
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| &self.tokens[self.tokens.len() - 1])
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(s) if s == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Result<(String, usize, usize), VerilogCompileError> {
        let t = self.bump();
        match t.kind {
            TokKind::Ident(s) => Ok((s, t.line, t.col)),
            _ => Err(VerilogCompileError::new(
                t.line,
                t.col,
                format!("expected {ctx}"),
            )),
        }
    }

    fn expect_tok(&mut self, expected: &TokKind, desc: &str) -> Result<Token, VerilogCompileError> {
        let t = self.bump();
        if &t.kind == expected {
            Ok(t)
        } else {
            Err(VerilogCompileError::new(
                t.line,
                t.col,
                format!("expected {desc}"),
            ))
        }
    }

    fn parse_range_opt(&mut self) -> Result<usize, VerilogCompileError> {
        if self.peek().kind != TokKind::LBracket {
            return Ok(1);
        }
        self.bump();
        let msb = self.expect_usize("MSB index")?;
        self.expect_tok(&TokKind::Colon, "':' in vector range")?;
        let lsb = self.expect_usize("LSB index")?;
        self.expect_tok(&TokKind::RBracket, "']' after vector range")?;
        if lsb != 0 || msb >= 16 {
            let t = self.peek();
            return Err(VerilogCompileError::new(
                t.line,
                t.col,
                format!("vector range [{msb}:{lsb}] must be [N:0] with width <= 16"),
            ));
        }
        Ok(msb - lsb + 1)
    }

    fn expect_usize(&mut self, desc: &str) -> Result<usize, VerilogCompileError> {
        let t = self.bump();
        match t.kind {
            TokKind::Number { value, .. } => Ok(value as usize),
            _ => Err(VerilogCompileError::new(
                t.line,
                t.col,
                format!("expected integer for {desc}"),
            )),
        }
    }

    fn parse_module(&mut self) -> Result<ParsedModule, VerilogCompileError> {
        if !self.eat_kw("module") {
            let t = self.peek();
            return Err(VerilogCompileError::new(
                t.line,
                t.col,
                "expected `module` declaration",
            ));
        }
        let (name, _, _) = self.expect_ident("module name")?;
        let mut signals: Vec<SignalDecl> = Vec::new();
        let mut signal_map: HashMap<String, usize> = HashMap::new();
        let mut assigns: Vec<(String, Expr, usize, usize)> = Vec::new();
        let mut always_stmts: Vec<SeqStmt> = Vec::new();
        let mut clock_names: Vec<String> = Vec::new();

        // Port list
        if self.peek().kind == TokKind::LParen {
            self.bump();
            let mut cur_dir: Option<PortDir> = None;
            let mut cur_reg = false;
            let mut cur_width = 1usize;
            while self.peek().kind != TokKind::RParen && self.peek().kind != TokKind::Eof {
                let mut saw_dir = false;
                if self.eat_kw("input") {
                    cur_dir = Some(PortDir::Input);
                    cur_reg = false;
                    cur_width = 1;
                    saw_dir = true;
                } else if self.eat_kw("output") {
                    cur_dir = Some(PortDir::Output);
                    cur_reg = false;
                    cur_width = 1;
                    saw_dir = true;
                }
                if self.eat_kw("wire") {
                    cur_reg = false;
                    saw_dir = true;
                } else if self.eat_kw("reg") {
                    cur_reg = true;
                    saw_dir = true;
                }
                if self.peek().kind == TokKind::LBracket {
                    cur_width = self.parse_range_opt()?;
                    saw_dir = true;
                }
                let (port_name, _, _) = self.expect_ident("port name")?;
                let mut init_value = 0u64;
                if self.peek().kind == TokKind::Eq {
                    self.bump();
                    let t = self.bump();
                    if let TokKind::Number { value, .. } = t.kind {
                        init_value = value;
                    } else {
                        return Err(VerilogCompileError::new(
                            t.line,
                            t.col,
                            "expected numeric initializer",
                        ));
                    }
                }
                if let Some(dir) = cur_dir {
                    let decl = SignalDecl {
                        name: port_name.clone(),
                        dir,
                        is_reg: cur_reg,
                        width: cur_width,
                        init_value,
                    };
                    if let Some(&idx) = signal_map.get(&port_name) {
                        signals[idx] = decl;
                    } else {
                        let idx = signals.len();
                        signal_map.insert(port_name, idx);
                        signals.push(decl);
                    }
                } else if !saw_dir {
                    // Non-ANSI port name — direction declared in module body.
                }
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect_tok(&TokKind::RParen, "')' closing port list")?;
        }
        self.expect_tok(&TokKind::Semi, "';' after module header")?;

        // Module body items
        while !self.eat_kw("endmodule") {
            if self.peek().kind == TokKind::Eof {
                let t = self.peek();
                return Err(VerilogCompileError::new(
                    t.line,
                    t.col,
                    "missing `endmodule`",
                ));
            }
            if self.is_kw("input")
                || self.is_kw("output")
                || self.is_kw("wire")
                || self.is_kw("reg")
            {
                let mut dir = PortDir::Internal;
                let mut is_reg = false;
                if self.eat_kw("input") {
                    dir = PortDir::Input;
                } else if self.eat_kw("output") {
                    dir = PortDir::Output;
                }
                if self.eat_kw("wire") {
                    is_reg = false;
                } else if self.eat_kw("reg") {
                    is_reg = true;
                }
                let width = self.parse_range_opt()?;
                loop {
                    let (sig_name, s_line, s_col) = self.expect_ident("signal name")?;
                    let mut init_value = 0u64;
                    let mut inline_assign: Option<Expr> = None;
                    if self.peek().kind == TokKind::Eq {
                        self.bump();
                        let rhs = self.parse_expr()?;
                        if is_reg {
                            if let Expr::Number { value, .. } = rhs {
                                init_value = value;
                            } else {
                                return Err(VerilogCompileError::new(
                                    s_line,
                                    s_col,
                                    "reg initializer must be a constant integer",
                                ));
                            }
                        } else {
                            inline_assign = Some(rhs);
                        }
                    }
                    if let Some(&idx) = signal_map.get(&sig_name) {
                        if dir != PortDir::Internal {
                            signals[idx].dir = dir;
                        }
                        if is_reg {
                            signals[idx].is_reg = true;
                        }
                        if width > 1 {
                            signals[idx].width = width;
                        }
                        if init_value != 0 {
                            signals[idx].init_value = init_value;
                        }
                    } else {
                        let idx = signals.len();
                        signal_map.insert(sig_name.clone(), idx);
                        signals.push(SignalDecl {
                            name: sig_name.clone(),
                            dir,
                            is_reg,
                            width,
                            init_value,
                        });
                    }
                    if let Some(expr) = inline_assign {
                        assigns.push((sig_name, expr, s_line, s_col));
                    }
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect_tok(&TokKind::Semi, "';' after declaration")?;
            } else if self.eat_kw("assign") {
                let (lhs, line, col) = self.expect_ident("target signal in `assign`")?;
                self.expect_tok(&TokKind::Eq, "'=' in `assign`")?;
                let rhs = self.parse_expr()?;
                self.expect_tok(&TokKind::Semi, "';' after `assign`")?;
                assigns.push((lhs, rhs, line, col));
            } else if self.eat_kw("always") {
                self.expect_tok(&TokKind::At, "'@' after `always`")?;
                self.expect_tok(&TokKind::LParen, "'(' after `@`")?;
                if !self.eat_kw("posedge") {
                    let t = self.peek();
                    return Err(VerilogCompileError::new(
                        t.line,
                        t.col,
                        "only `always @(posedge clk)` sequential blocks are supported natively",
                    ));
                }
                let (clk_name, _, _) = self.expect_ident("clock signal name")?;
                clock_names.push(clk_name);
                self.expect_tok(&TokKind::RParen, "')' after sensitivity list")?;
                let stmts = self.parse_seq_block()?;
                always_stmts.extend(stmts);
            } else {
                let t = self.peek();
                return Err(VerilogCompileError::new(
                    t.line,
                    t.col,
                    "unsupported statement in built-in Verilog subset (install `yosys` for full RTL)",
                ));
            }
        }

        Ok(ParsedModule {
            name,
            signals,
            assigns,
            always_stmts,
            clock_names,
        })
    }

    fn parse_seq_block(&mut self) -> Result<Vec<SeqStmt>, VerilogCompileError> {
        if self.eat_kw("begin") {
            let mut stmts = Vec::new();
            while !self.eat_kw("end") {
                if self.peek().kind == TokKind::Eof {
                    let t = self.peek();
                    return Err(VerilogCompileError::new(t.line, t.col, "missing `end`"));
                }
                stmts.push(self.parse_seq_stmt()?);
            }
            Ok(stmts)
        } else {
            Ok(vec![self.parse_seq_stmt()?])
        }
    }

    fn parse_seq_stmt(&mut self) -> Result<SeqStmt, VerilogCompileError> {
        if self.eat_kw("if") {
            self.expect_tok(&TokKind::LParen, "'(' after `if`")?;
            let cond = self.parse_expr()?;
            self.expect_tok(&TokKind::RParen, "')' after `if` condition")?;
            let then_body = self.parse_seq_block()?;
            let else_body = if self.eat_kw("else") {
                self.parse_seq_block()?
            } else {
                Vec::new()
            };
            Ok(SeqStmt::If {
                cond,
                then_body,
                else_body,
            })
        } else {
            let (lhs, line, col) = self.expect_ident("register name")?;
            self.expect_tok(&TokKind::LtEq, "'<=' non-blocking assignment")?;
            let rhs = self.parse_expr()?;
            self.expect_tok(&TokKind::Semi, "';' after register assignment")?;
            Ok(SeqStmt::Assign {
                lhs,
                rhs,
                line,
                col,
            })
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, VerilogCompileError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, VerilogCompileError> {
        let cond = self.parse_or()?;
        if self.peek().kind == TokKind::Question {
            self.bump();
            let then_e = self.parse_expr()?;
            self.expect_tok(&TokKind::Colon, "':' in ternary expression")?;
            let else_e = self.parse_ternary()?;
            Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_e: Box::new(then_e),
                else_e: Box::new(else_e),
            })
        } else {
            Ok(cond)
        }
    }

    fn parse_or(&mut self) -> Result<Expr, VerilogCompileError> {
        let mut lhs = self.parse_xor()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Pipe | TokKind::PipePipe => BinOp::Or,
                TokKind::TildePipe => BinOp::Nor,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_xor()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_xor(&mut self) -> Result<Expr, VerilogCompileError> {
        let mut lhs = self.parse_and()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Caret => BinOp::Xor,
                TokKind::TildeCaret => BinOp::Xnor,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, VerilogCompileError> {
        let mut lhs = self.parse_eq()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Amp | TokKind::AmpAmp => BinOp::And,
                TokKind::TildeAmp => BinOp::Nand,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_eq()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, VerilogCompileError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TokKind::EqEq => BinOp::Eq,
                TokKind::BangEq => BinOp::Neq,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, VerilogCompileError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, VerilogCompileError> {
        match self.peek().kind {
            TokKind::Tilde => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    rhs: Box::new(self.parse_unary()?),
                })
            }
            TokKind::Bang => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::LogNot,
                    rhs: Box::new(self.parse_unary()?),
                })
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, VerilogCompileError> {
        let t = self.bump();
        match t.kind {
            TokKind::Number { value, width } => Ok(Expr::Number { value, width }),
            TokKind::LParen => {
                let e = self.parse_expr()?;
                self.expect_tok(&TokKind::RParen, "')'")?;
                Ok(e)
            }
            TokKind::LBrace => {
                let mut parts = Vec::new();
                while self.peek().kind != TokKind::RBrace && self.peek().kind != TokKind::Eof {
                    parts.push(self.parse_expr()?);
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect_tok(&TokKind::RBrace, "'}' closing concatenation")?;
                Ok(Expr::Concat(parts))
            }
            TokKind::Ident(name) => {
                if self.peek().kind == TokKind::LBracket {
                    self.bump();
                    let hi = self.expect_usize("bit index")?;
                    if self.peek().kind == TokKind::Colon {
                        self.bump();
                        let lo = self.expect_usize("slice LSB")?;
                        self.expect_tok(&TokKind::RBracket, "']' after slice")?;
                        if lo > hi {
                            return Err(VerilogCompileError::new(
                                t.line,
                                t.col,
                                format!("invalid slice [{hi}:{lo}]"),
                            ));
                        }
                        Ok(Expr::Slice {
                            name,
                            msb: hi,
                            lsb: lo,
                            line: t.line,
                            col: t.col,
                        })
                    } else {
                        self.expect_tok(&TokKind::RBracket, "']' after bit index")?;
                        Ok(Expr::Index {
                            name,
                            bit: hi,
                            line: t.line,
                            col: t.col,
                        })
                    }
                } else {
                    Ok(Expr::Ident(name, t.line, t.col))
                }
            }
            _ => Err(VerilogCompileError::new(
                t.line,
                t.col,
                "expected expression",
            )),
        }
    }
}

struct ParsedModule {
    name: String,
    signals: Vec<SignalDecl>,
    assigns: Vec<(String, Expr, usize, usize)>,
    always_stmts: Vec<SeqStmt>,
    clock_names: Vec<String>,
}

/// Single lowered bit: either a compile-time constant or a concrete netlist wire.
/// Folding constants before emitting gates eliminates redundant adder/mux logic and avoids
/// synthesizing unprimed `seed & ~seed` constant loops in sequential pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BitVal {
    Const(bool),
    Net(usize),
}

/// Bit-vector of lowered bits (LSB first: `bits[0]` is bit 0).
type BitVec = Vec<BitVal>;

struct Lowerer {
    builder: NetlistBuilder,
    env: HashMap<String, BitVec>,
    /// Fallback constant `0`/`1` nets (only materialized if a constant directly drives a primary output).
    const_zero: Option<usize>,
    const_one: Option<usize>,
    seed_net: Option<usize>,
    temp_counter: usize,
}

impl Lowerer {
    fn new(module_name: &str) -> Self {
        Self {
            builder: NetlistBuilder::new(module_name),
            env: HashMap::new(),
            const_zero: None,
            const_one: None,
            seed_net: None,
            temp_counter: 0,
        }
    }

    fn next_name(&mut self, prefix: &str) -> String {
        let id = self.temp_counter;
        self.temp_counter += 1;
        format!("{prefix}_{id}")
    }

    fn materialize_bit(&mut self, b: BitVal) -> Result<usize, VerilogCompileError> {
        match b {
            BitVal::Net(n) => Ok(n),
            BitVal::Const(val) => {
                if val && let Some(n) = self.const_one {
                    return Ok(n);
                }
                if !val && let Some(n) = self.const_zero {
                    return Ok(n);
                }
                let seed = self.seed_net.ok_or_else(|| {
                    VerilogCompileError::new(
                        1,
                        1,
                        "module needs at least one input or register to synthesize logic constants",
                    )
                })?;
                let n_seed = self.next_name("c_inv");
                let inv = self.builder.add_unary(n_seed, LogicGateKind::Not, seed);
                let n_zero = self.next_name("c_zero");
                let zero = self
                    .builder
                    .add_binary(n_zero, LogicGateKind::And2, seed, inv);
                let n_one = self.next_name("c_one");
                let one = self.builder.add_unary(n_one, LogicGateKind::Not, zero);
                self.const_zero = Some(zero);
                self.const_one = Some(one);
                Ok(if val { one } else { zero })
            }
        }
    }

    fn bit_not(&mut self, a: BitVal) -> BitVal {
        match a {
            BitVal::Const(v) => BitVal::Const(!v),
            BitVal::Net(n) => {
                let nm = self.next_name("not");
                BitVal::Net(self.builder.add_unary(nm, LogicGateKind::Not, n))
            }
        }
    }

    fn bit_and(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(false), _) | (_, BitVal::Const(false)) => BitVal::Const(false),
            (BitVal::Const(true), x) | (x, BitVal::Const(true)) => x,
            (BitVal::Net(x), BitVal::Net(y)) if x == y => BitVal::Net(x),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("and");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::And2, x, y))
            }
        }
    }

    fn bit_or(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(true), _) | (_, BitVal::Const(true)) => BitVal::Const(true),
            (BitVal::Const(false), x) | (x, BitVal::Const(false)) => x,
            (BitVal::Net(x), BitVal::Net(y)) if x == y => BitVal::Net(x),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("or");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::Or2, x, y))
            }
        }
    }

    fn bit_xor(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(false), x) | (x, BitVal::Const(false)) => x,
            (BitVal::Const(true), x) | (x, BitVal::Const(true)) => self.bit_not(x),
            (BitVal::Net(x), BitVal::Net(y)) if x == y => BitVal::Const(false),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("xor");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::Xor2, x, y))
            }
        }
    }

    fn bit_nand(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(false), _) | (_, BitVal::Const(false)) => BitVal::Const(true),
            (BitVal::Const(true), x) | (x, BitVal::Const(true)) => self.bit_not(x),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("nand");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::Nand2, x, y))
            }
        }
    }

    fn bit_nor(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(true), _) | (_, BitVal::Const(true)) => BitVal::Const(false),
            (BitVal::Const(false), x) | (x, BitVal::Const(false)) => self.bit_not(x),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("nor");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::Nor2, x, y))
            }
        }
    }

    fn bit_xnor(&mut self, a: BitVal, b: BitVal) -> BitVal {
        match (a, b) {
            (BitVal::Const(true), x) | (x, BitVal::Const(true)) => x,
            (BitVal::Const(false), x) | (x, BitVal::Const(false)) => self.bit_not(x),
            (BitVal::Net(x), BitVal::Net(y)) if x == y => BitVal::Const(true),
            (BitVal::Net(x), BitVal::Net(y)) => {
                let nm = self.next_name("xnor");
                BitVal::Net(self.builder.add_binary(nm, LogicGateKind::Xnor2, x, y))
            }
        }
    }

    fn fit_width(&self, mut v: BitVec, width: usize) -> BitVec {
        while v.len() < width {
            v.push(BitVal::Const(false));
        }
        v.truncate(width);
        v
    }

    fn mux_bit(&mut self, sel: BitVal, then_b: BitVal, else_b: BitVal) -> BitVal {
        if then_b == else_b {
            return then_b;
        }
        match sel {
            BitVal::Const(true) => then_b,
            BitVal::Const(false) => else_b,
            BitVal::Net(_) => {
                let t = self.bit_and(sel, then_b);
                let not_sel = self.bit_not(sel);
                let e = self.bit_and(not_sel, else_b);
                self.bit_or(t, e)
            }
        }
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        hint_width: Option<usize>,
    ) -> Result<BitVec, VerilogCompileError> {
        match expr {
            Expr::Number { value, width } => {
                let w = (*width).or(hint_width).unwrap_or(1);
                let mut bits = Vec::with_capacity(w);
                for b in 0..w {
                    bits.push(BitVal::Const(((value >> b) & 1) != 0));
                }
                Ok(bits)
            }
            Expr::Ident(name, line, col) => self.env.get(name).cloned().ok_or_else(|| {
                VerilogCompileError::new(*line, *col, format!("unknown signal '{name}'"))
            }),
            Expr::Index {
                name,
                bit,
                line,
                col,
            } => {
                let vec = self.env.get(name).ok_or_else(|| {
                    VerilogCompileError::new(*line, *col, format!("unknown signal '{name}'"))
                })?;
                vec.get(*bit).copied().map(|n| vec![n]).ok_or_else(|| {
                    VerilogCompileError::new(
                        *line,
                        *col,
                        format!(
                            "bit index {bit} out of bounds for '{name}' (width {})",
                            vec.len()
                        ),
                    )
                })
            }
            Expr::Slice {
                name,
                msb,
                lsb,
                line,
                col,
            } => {
                let vec = self.env.get(name).ok_or_else(|| {
                    VerilogCompileError::new(*line, *col, format!("unknown signal '{name}'"))
                })?;
                if *msb >= vec.len() {
                    return Err(VerilogCompileError::new(
                        *line,
                        *col,
                        format!(
                            "slice [{msb}:{lsb}] out of bounds for '{name}' (width {})",
                            vec.len()
                        ),
                    ));
                }
                Ok(vec[*lsb..=*msb].to_vec())
            }
            Expr::Concat(parts) => {
                // Verilog concatenation `{msb, ..., lsb}` puts the last element in bit 0.
                let mut out = Vec::new();
                for part in parts.iter().rev() {
                    let bits = self.lower_expr(part, None)?;
                    out.extend(bits);
                }
                Ok(out)
            }
            Expr::Unary { op, rhs } => {
                let rv = self.lower_expr(rhs, hint_width)?;
                match op {
                    UnaryOp::BitNot => Ok(rv.into_iter().map(|b| self.bit_not(b)).collect()),
                    UnaryOp::LogNot => {
                        let any = self.reduce_or(&rv);
                        Ok(vec![self.bit_not(any)])
                    }
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let lv = self.lower_expr(lhs, hint_width)?;
                let rv = self.lower_expr(rhs, Some(lv.len()))?;
                let w = lv.len().max(rv.len()).max(hint_width.unwrap_or(1));
                let lv = self.fit_width(lv, w);
                let rv = self.fit_width(rv, w);
                match op {
                    BinOp::And => Ok((0..w).map(|i| self.bit_and(lv[i], rv[i])).collect()),
                    BinOp::Or => Ok((0..w).map(|i| self.bit_or(lv[i], rv[i])).collect()),
                    BinOp::Xor => Ok((0..w).map(|i| self.bit_xor(lv[i], rv[i])).collect()),
                    BinOp::Nand => Ok((0..w).map(|i| self.bit_nand(lv[i], rv[i])).collect()),
                    BinOp::Nor => Ok((0..w).map(|i| self.bit_nor(lv[i], rv[i])).collect()),
                    BinOp::Xnor => Ok((0..w).map(|i| self.bit_xnor(lv[i], rv[i])).collect()),
                    BinOp::Add => Ok(self.lower_adder(&lv, &rv, false)),
                    BinOp::Sub => Ok(self.lower_adder(&lv, &rv, true)),
                    BinOp::Eq | BinOp::Neq => {
                        let diffs: Vec<BitVal> =
                            (0..w).map(|i| self.bit_xor(lv[i], rv[i])).collect();
                        let any_diff = self.reduce_or(&diffs);
                        if matches!(op, BinOp::Neq) {
                            Ok(vec![any_diff])
                        } else {
                            Ok(vec![self.bit_not(any_diff)])
                        }
                    }
                }
            }
            Expr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                let cv = self.lower_expr(cond, Some(1))?;
                let sel = self.reduce_or(&cv);
                let tv = self.lower_expr(then_e, hint_width)?;
                let ev = self.lower_expr(else_e, Some(tv.len()))?;
                let w = tv.len().max(ev.len()).max(hint_width.unwrap_or(1));
                let tv = self.fit_width(tv, w);
                let ev = self.fit_width(ev, w);
                Ok((0..w).map(|i| self.mux_bit(sel, tv[i], ev[i])).collect())
            }
        }
    }

    fn reduce_or(&mut self, bits: &[BitVal]) -> BitVal {
        let mut acc = BitVal::Const(false);
        for &b in bits {
            acc = self.bit_or(acc, b);
        }
        acc
    }

    fn lower_adder(&mut self, a: &[BitVal], b: &[BitVal], subtract: bool) -> BitVec {
        let w = a.len();
        let mut sum = Vec::with_capacity(w);
        let mut carry = BitVal::Const(subtract);

        for i in 0..w {
            let bi = if subtract { self.bit_not(b[i]) } else { b[i] };
            let axorb = self.bit_xor(a[i], bi);
            let s = self.bit_xor(axorb, carry);
            sum.push(s);
            if i + 1 < w {
                let ab = self.bit_and(a[i], bi);
                let p = self.bit_and(carry, axorb);
                carry = self.bit_or(ab, p);
            }
        }
        sum
    }
}

fn compile_builtin_verilog(source: &str) -> Result<Netlist, VerilogCompileError> {
    let tokens = tokenize(source)?;
    let mut parser = Parser::new(tokens);
    let module = parser.parse_module()?;

    let mut lowerer = Lowerer::new(&module.name);
    let mut ff_table: HashMap<String, Vec<usize>> = HashMap::new();
    let mut reg_widths: HashMap<String, usize> = HashMap::new();

    // 1. Register primary inputs (excluding clock signal) and flip-flop Q nets.
    for sig in &module.signals {
        if module.clock_names.contains(&sig.name) {
            continue;
        }
        if sig.dir == PortDir::Input {
            let mut bits = Vec::with_capacity(sig.width);
            for b in 0..sig.width {
                let pin_name = if sig.width == 1 {
                    sig.name.clone()
                } else {
                    format!("{}{b}", sig.name)
                };
                let net = lowerer.builder.add_input(pin_name);
                if lowerer.seed_net.is_none() {
                    lowerer.seed_net = Some(net);
                }
                bits.push(BitVal::Net(net));
            }
            lowerer.env.insert(sig.name.clone(), bits);
        } else if sig.is_reg {
            let mut q_bits = Vec::with_capacity(sig.width);
            let mut ff_indices = Vec::with_capacity(sig.width);
            for b in 0..sig.width {
                let ff_name = if sig.width == 1 {
                    sig.name.clone()
                } else {
                    format!("{}{b}", sig.name)
                };
                let init_b = ((sig.init_value >> b) & 1) != 0;
                let (ff_idx, q_net) = lowerer.builder.add_dff(ff_name, init_b);
                if lowerer.seed_net.is_none() {
                    lowerer.seed_net = Some(q_net);
                }
                ff_indices.push(ff_idx);
                q_bits.push(BitVal::Net(q_net));
            }
            lowerer.env.insert(sig.name.clone(), q_bits);
            ff_table.insert(sig.name.clone(), ff_indices);
            reg_widths.insert(sig.name.clone(), sig.width);
        }
    }

    // 2. Lower combinational `assign` statements in declaration order.
    let width_by_name: HashMap<&str, usize> = module
        .signals
        .iter()
        .map(|s| (s.name.as_str(), s.width))
        .collect();
    for (lhs, rhs, line, col) in &module.assigns {
        let target_w = width_by_name.get(lhs.as_str()).copied().ok_or_else(|| {
            VerilogCompileError::new(*line, *col, format!("undeclared assign target '{lhs}'"))
        })?;
        let val = lowerer.lower_expr(rhs, Some(target_w))?;
        let fitted = lowerer.fit_width(val, target_w);
        lowerer.env.insert(lhs.clone(), fitted);
    }

    // 3. Lower sequential `always @(posedge clk)` next-state equations.
    let mut next_state: BTreeMap<String, BitVec> = BTreeMap::new();
    for reg_name in ff_table.keys() {
        if let Some(cur_q) = lowerer.env.get(reg_name).cloned() {
            next_state.insert(reg_name.clone(), cur_q);
        }
    }
    lower_seq_stmts(
        &module.always_stmts,
        BitVal::Const(true),
        &reg_widths,
        &mut lowerer,
        &mut next_state,
    )?;

    for (reg_name, ff_indices) in &ff_table {
        if let Some(d_bits) = next_state.get(reg_name) {
            for (b, &ff_idx) in ff_indices.iter().enumerate() {
                if let Some(&d_val) = d_bits.get(b) {
                    let d_net = lowerer.materialize_bit(d_val)?;
                    lowerer.builder.connect_dff_next(ff_idx, d_net);
                }
            }
        }
    }

    // 4. Register primary outputs.
    for sig in &module.signals {
        if sig.dir != PortDir::Output {
            continue;
        }
        let bits = lowerer.env.get(&sig.name).cloned().ok_or_else(|| {
            VerilogCompileError::new(1, 1, format!("output port '{}' is never driven", sig.name))
        })?;
        for (b, &bit_val) in bits.iter().enumerate() {
            let pin_name = if sig.width == 1 {
                sig.name.clone()
            } else {
                format!("{}{b}", sig.name)
            };
            let net = lowerer.materialize_bit(bit_val)?;
            lowerer.builder.add_output(pin_name, net);
        }
    }

    Ok(lowerer.builder.build())
}

fn lower_seq_stmts(
    stmts: &[SeqStmt],
    guard: BitVal,
    reg_widths: &HashMap<String, usize>,
    lowerer: &mut Lowerer,
    next_state: &mut BTreeMap<String, BitVec>,
) -> Result<(), VerilogCompileError> {
    for stmt in stmts {
        match stmt {
            SeqStmt::Assign {
                lhs,
                rhs,
                line,
                col,
            } => {
                let target_w = reg_widths.get(lhs).copied().ok_or_else(|| {
                    VerilogCompileError::new(
                        *line,
                        *col,
                        format!("'{lhs}' must be declared `reg` to be assigned in `always`"),
                    )
                })?;
                let val = lowerer.lower_expr(rhs, Some(target_w))?;
                let fitted = lowerer.fit_width(val, target_w);
                if guard == BitVal::Const(true) {
                    next_state.insert(lhs.clone(), fitted);
                } else {
                    let prev = next_state
                        .get(lhs)
                        .cloned()
                        .unwrap_or_else(|| fitted.clone());
                    let muxed: BitVec = (0..target_w)
                        .map(|i| lowerer.mux_bit(guard, fitted[i], prev[i]))
                        .collect();
                    next_state.insert(lhs.clone(), muxed);
                }
            }
            SeqStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = lowerer.lower_expr(cond, Some(1))?;
                let cond_bit = lowerer.reduce_or(&cv);
                let then_guard = lowerer.bit_and(guard, cond_bit);
                lower_seq_stmts(then_body, then_guard, reg_widths, lowerer, next_state)?;
                if !else_body.is_empty() {
                    let not_c = lowerer.bit_not(cond_bit);
                    let else_guard = lowerer.bit_and(guard, not_c);
                    lower_seq_stmts(else_body, else_guard, reg_widths, lowerer, next_state)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_verilog_templates_compile_and_pass_drc() {
        let opts = VerilogCompileOptions {
            material: MaterialPreset::DiamondNm,
            pdk: SequentialPdk::Pdk1Rotary,
            period_reduced: 200.0,
        };
        for tpl in VERILOG_TEMPLATES {
            let res = compile_verilog_to_circuit(tpl.source, opts);
            assert!(
                res.is_ok(),
                "template '{}' failed: {:?}",
                tpl.name,
                res.err()
            );
            if let Ok(compiled) = res {
                assert_eq!(
                    compiled.drc_errors(),
                    0,
                    "template '{}' had DRC errors: {:?}",
                    tpl.name,
                    compiled.drc_issues
                );
                assert!(
                    !compiled.spec.rods.is_empty(),
                    "template '{}' produced empty circuit",
                    tpl.name
                );
            }
        }
    }

    #[test]
    fn verilog_counter_2bit_counts_physically_at_300k() {
        let tpl = &VERILOG_TEMPLATES[2]; // 2-Bit Counter
        let (nl, _) = compile_verilog_to_netlist(tpl.source)
            .unwrap_or_else(|e| unreachable!("netlist failed: {e}"));
        assert_eq!(nl.flip_flops.len(), 2, "expected 2 FFs, got: {nl:#?}");
        let compiled = compile_verilog_to_circuit(
            tpl.source,
            VerilogCompileOptions {
                material: MaterialPreset::DiamondNm,
                pdk: SequentialPdk::Pdk1Rotary,
                period_reduced: 200.0,
            },
        )
        .unwrap_or_else(|e| unreachable!("compile failed: {e}"));
        let q0_p = compiled
            .spec
            .rods
            .iter()
            .position(|r| r.name == "q0" || r.name == "q0_p");
        let q1_p = compiled
            .spec
            .rods
            .iter()
            .position(|r| r.name == "q1" || r.name == "q1_p");
        assert!(
            q0_p.is_some() && q1_p.is_some() && q0_p != q1_p,
            "missing q0_p/q1_p in rods: {:?}",
            compiled
                .spec
                .rods
                .iter()
                .map(|r| r.name.as_str())
                .collect::<Vec<_>>()
        );
        let q0_p = q0_p.unwrap_or(0);
        let q1_p = q1_p.unwrap_or(0);
        let mut world = steric_sim::SimWorld::new(compiled.spec, 2026)
            .unwrap_or_else(|e| unreachable!("sim init failed: {e}"));
        let steps_per_cycle = (world.clock().period_reduced / world.dt_reduced()).round() as u64;
        let sample_offset = (steps_per_cycle as f64 * 0.37).round() as u64;
        world.step_n(sample_offset);

        let mut observed = Vec::new();
        for _ in 0..8 {
            let b0 = world.rod_snapshot(q0_p).is_some_and(|s| s.q > 0.5);
            let b1 = world.rod_snapshot(q1_p).is_some_and(|s| s.q > 0.5);
            observed.push((usize::from(b1) << 1) | usize::from(b0));
            world.step_n(steps_per_cycle);
        }
        assert_eq!(
            observed,
            vec![0, 1, 2, 3, 0, 1, 2, 3],
            "expected counter_2bit to count 0,1,2,3,0,1,2,3; netlist={nl:#?}"
        );
    }

    #[test]
    fn verilog_syntax_error_reports_line_and_column() {
        let bad = "module broken (\n  input a,\n  output y\n);\n  assign y = a + ;\nendmodule\n";
        let res = compile_verilog_to_netlist(bad);
        assert!(res.is_err(), "expected syntax error");
        if let Err(err) = res {
            assert_eq!(err.line, 5);
            assert!(err.col >= 1);
        }
    }
}
