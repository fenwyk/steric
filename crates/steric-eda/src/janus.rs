//! Pure-Rust **Janus** structured reversible programming language compiler targeting the
//! bijective 4-bit Pendulum mechanical RISC ISA ([`PendulumProgram`]).
//!
//! Supported Janus subset (strictly 1-to-1 reversible by construction, zero garbage history):
//! - Top-level initialization:
//!   - `init r0 = 0, r1 = 1, r2 = 4, r3 = 0` (4-bit values `0..=15`, decimal/hex/binary)
//!   - `mem m0 = 3, m1 = 5, m2 = 2, m3 = 4` or `mem [3, 5, 2, 4]`
//! - Procedures & exact syntactic program inversion:
//!   - `procedure <name>() { <stmt>* }`
//!   - `call <name>()` — inlines `<name>` in forward order
//!   - `uncall <name>()` — applies the exact syntactic inverter to `<name>` and inlines it
//! - Scoped zero-ancilla assertions:
//!   - `local rK = 0` ... `delocal rK = 0` (verifies matched scoped temporary register)
//! - Bijective statements (`rd != rs`, `rd != ra` statically enforced):
//!   - `rD += rS` → `ADD Rd, Rs` (inverse `rD -= rS`)
//!   - `rD -= rS` → `SUB Rd, Rs` (inverse `rD += rS`)
//!   - `rD ^= rS` → `XOR Rd, Rs` (self-inverse)
//!   - `rA <=> rB` → `SWAP Ra, Rb` (self-inverse)
//!   - `rD <=> m[rA]` / `m[rA] <=> rD` → `EXCH Rd, [Ra]` (self-inverse)
//!   - `rD ^= m[rA]` → `XORL Rd, [Ra]` (self-inverse)
//!   - `rotl rD` / `rotl(rD)` → `ROTL Rd` (inverse `rotr rD`)
//!   - `rotr rD` / `rotr(rD)` → `ROTR Rd` (inverse `rotl rD`)
//!   - `skip` → `NOP`
//! - Zero-history reversible control flow (lowers directly to paired `BNEZ` / `COMEFROM`):
//!   - `if rC == 0 then <stmt>* fi rC == 0`
//!   - `from rC == 0 do <stmt>* until rC == 0`

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::pendulum_asm::{PendulumProgram, assemble_pendulum};

/// Starter Janus structured reversible program shipped with `steric`.
#[derive(Debug, Clone, Copy)]
pub struct JanusTemplate {
    /// Human-readable display name.
    pub name: &'static str,
    /// Short one-line description.
    pub summary: &'static str,
    /// Complete Janus source code.
    pub source: &'static str,
}

/// Built-in starter Janus structured reversible programs for the Studio drawer, CLI, and tests.
pub const JANUS_TEMPLATES: &[JanusTemplate] = &[
    JanusTemplate {
        name: "Bijective Fibonacci Loop",
        summary: "Structured from/do/until loop computing 4-iteration Fibonacci with zero branch history",
        source: "// Bijective 4-Iteration Fibonacci Loop in Janus\n\
                 // Entry assertion r3 == 0; r3 steps +4 mod 16: 4, 8, 12, 0.\n\
                 // Flip DIR = Reverse on the autonomous computer to un-execute back to (0, 1)!\n\
                 init r0 = 0, r1 = 1, r2 = 4, r3 = 0\n\n\
                 procedure fib_step() {\n\
                     r0 += r1\n\
                     r0 <=> r1\n\
                 }\n\n\
                 procedure main() {\n\
                     from r3 == 0 do\n\
                         r3 += r2\n\
                         call fib_step()\n\
                     until r3 == 0\n\
                 }\n",
    },
    JanusTemplate {
        name: "SRAM Array Loop Accumulator",
        summary: "Autonomous loop reading & updating physical SRAM M0..M3 via ^= m[r] and <=> m[r]",
        source: "// Autonomous Reversible SRAM Accumulator in Janus\n\
                 // Loops twice (r3: 0 -> 8 -> 0), XOR-accumulates M[r1] into r0,\n\
                 // increments r0, and swaps r1 with M[0] — 100% reversible!\n\
                 init r0 = 0, r1 = 1, r2 = 8, r3 = 0\n\
                 mem  [3, 5, 2, 4]\n\n\
                 procedure main() {\n\
                     from r3 == 0 do\n\
                         r3 += r2\n\
                         r0 ^= m[r1]\n\
                         r0 += r1\n\
                         r1 <=> m[r3]\n\
                     until r3 == 0\n\
                 }\n",
    },
    JanusTemplate {
        name: "Bennett Compute / Uncall Proof",
        summary: "Calls a Feistel-style reversible cipher, copies result to SRAM, then uncalls it cleanly",
        source: "// Bennett Compute-Copy-Uncall Proof in Janus\n\
                 // `call mix()` scrambles r0..r2; `r3 ^= m[r0]` extracts a signature;\n\
                 // `uncall mix()` syntactically inverts `mix()` back to exact initial r0..r2!\n\
                 init r0 = 5, r1 = 3, r2 = 1, r3 = 0\n\
                 mem  m0 = 6, m1 = 9, m2 = 4, m3 = 11\n\n\
                 procedure mix() {\n\
                     r0 ^= r1\n\
                     rotl r0\n\
                     r1 += r2\n\
                     r0 <=> r1\n\
                 }\n\n\
                 procedure main() {\n\
                     call mix()\n\
                     r3 ^= r0\n\
                     uncall mix()\n\
                 }\n",
    },
    JanusTemplate {
        name: "Conditional Swap (if / fi)",
        summary: "Zero-history reversible conditional guard using paired BNEZ + COMEFROM",
        source: "// Reversible Conditional Guard (if / then / fi) in Janus\n\
                 // When r3 == 0, executes the swap + accumulate block; when r3 != 0, skips it.\n\
                 // Paired fi assertion guarantees zero-history BR uncomputation in reverse.\n\
                 init r0 = 2, r1 = 5, r2 = 1, r3 = 0\n\n\
                 procedure main() {\n\
                     if r3 == 0 then\n\
                         r0 += r1\n\
                         rotl r0\n\
                         r0 <=> r1\n\
                     fi r3 == 0\n\
                     r2 += r1\n\
                 }\n",
    },
];

/// Janus parse, bijectivity, or lowering error with exact 1-based source location.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Line {line}, col {col}: {message}")]
pub struct JanusError {
    /// 1-based source line number.
    pub line: usize,
    /// 1-based byte column offset on `line`.
    pub col: usize,
    /// Approximate offending token length in bytes (`>= 1`).
    pub len: usize,
    /// Human-readable error explanation.
    pub message: String,
}

impl JanusError {
    /// Constructs a new [`JanusError`].
    #[must_use]
    pub fn new(line: usize, col: usize, len: usize, message: impl Into<String>) -> Self {
        Self {
            line: line.max(1),
            col: col.max(1),
            len: len.max(1),
            message: message.into(),
        }
    }
}

/// Output of compiling a Janus structured reversible program to Pendulum ASM & bytecode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledJanus {
    /// Assembled Pendulum bijective program ready for architectural or autonomous 3D execution.
    pub program: PendulumProgram,
    /// Human-readable generated Pendulum assembly source (including `.init`, `.mem`, and labels).
    pub assembly: String,
    /// 1-based Janus source line number corresponding to each emitted instruction index.
    pub source_lines: Vec<usize>,
    /// Number of declared `procedure` definitions in the source.
    pub proc_count: usize,
    /// Entry procedure name (e.g. `"main"`).
    pub entry_proc: String,
}

// =============================================================================
// Lexer
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    line: usize,
    col: usize,
    len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Int(i32),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Eq,      // =
    EqEq,    // ==
    BangEq,  // !=
    PlusEq,  // +=
    MinusEq, // -=
    CaretEq, // ^=
    SwapOp,  // <=>
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    span: Span,
}

fn lex_janus(source: &str) -> Result<Vec<Token>, JanusError> {
    let mut tokens = Vec::new();
    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_no = line_idx + 1;
        let bytes = raw_line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b == b';' || b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
            {
                // Note: `;` inside Janus can be either a statement separator or comment?
                // Treat `//` and `#` as comments, and `;` as optional statement separator!
                if b != b';' {
                    break;
                }
                tokens.push(Token {
                    kind: TokKind::Semi,
                    span: Span {
                        line: line_no,
                        col: i + 1,
                        len: 1,
                    },
                });
                i += 1;
                continue;
            }

            let col = i + 1;
            // Multi-char operators first
            if i + 2 < bytes.len() && &raw_line[i..i + 3] == "<=>" {
                tokens.push(Token {
                    kind: TokKind::SwapOp,
                    span: Span {
                        line: line_no,
                        col,
                        len: 3,
                    },
                });
                i += 3;
                continue;
            }
            if i + 1 < bytes.len() {
                let two = &raw_line[i..i + 2];
                let multi = match two {
                    "==" => Some(TokKind::EqEq),
                    "!=" => Some(TokKind::BangEq),
                    "+=" => Some(TokKind::PlusEq),
                    "-=" => Some(TokKind::MinusEq),
                    "^=" => Some(TokKind::CaretEq),
                    _ => None,
                };
                if let Some(kind) = multi {
                    tokens.push(Token {
                        kind,
                        span: Span {
                            line: line_no,
                            col,
                            len: 2,
                        },
                    });
                    i += 2;
                    continue;
                }
            }

            // Single-char delimiters
            let single = match b {
                b'(' => Some(TokKind::LParen),
                b')' => Some(TokKind::RParen),
                b'{' => Some(TokKind::LBrace),
                b'}' => Some(TokKind::RBrace),
                b'[' => Some(TokKind::LBracket),
                b']' => Some(TokKind::RBracket),
                b',' => Some(TokKind::Comma),
                b'=' => Some(TokKind::Eq),
                _ => None,
            };
            if let Some(kind) = single {
                tokens.push(Token {
                    kind,
                    span: Span {
                        line: line_no,
                        col,
                        len: 1,
                    },
                });
                i += 1;
                continue;
            }

            // Integer literal (decimal, 0x hex, 0b binary)
            if b.is_ascii_digit() {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let slice = &raw_line[start..i];
                let val = parse_int_lit(slice).ok_or_else(|| {
                    JanusError::new(
                        line_no,
                        col,
                        slice.len(),
                        format!("Invalid integer literal '{slice}'"),
                    )
                })?;
                tokens.push(Token {
                    kind: TokKind::Int(val),
                    span: Span {
                        line: line_no,
                        col,
                        len: slice.len(),
                    },
                });
                continue;
            }

            // Identifier / keyword
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let slice = &raw_line[start..i];
                tokens.push(Token {
                    kind: TokKind::Ident(slice.to_owned()),
                    span: Span {
                        line: line_no,
                        col,
                        len: slice.len(),
                    },
                });
                continue;
            }

            return Err(JanusError::new(
                line_no,
                col,
                1,
                format!(
                    "Unexpected character '{}'",
                    raw_line[i..].chars().next().unwrap_or('?')
                ),
            ));
        }
    }
    Ok(tokens)
}

fn parse_int_lit(tok: &str) -> Option<i32> {
    let clean = tok.replace('_', "");
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        i32::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        i32::from_str_radix(bin, 2).ok()
    } else {
        clean.parse::<i32>().ok()
    }
}

// =============================================================================
// AST
// =============================================================================

#[derive(Debug, Clone)]
struct JanusProgramAst {
    initial_regs: [u8; 4],
    initial_mem: [u8; 4],
    procs: Vec<JanusProc>,
}

#[derive(Debug, Clone)]
struct JanusProc {
    name: String,
    span: Span,
    body: Vec<JanusStmt>,
}

#[derive(Debug, Clone)]
enum JanusStmt {
    Add {
        rd: usize,
        rs: usize,
        span: Span,
    },
    Sub {
        rd: usize,
        rs: usize,
        span: Span,
    },
    Xor {
        rd: usize,
        rs: usize,
        span: Span,
    },
    Swap {
        ra: usize,
        rb: usize,
        span: Span,
    },
    Exch {
        rd: usize,
        ra: usize,
        span: Span,
    },
    XorLoad {
        rd: usize,
        ra: usize,
        span: Span,
    },
    Rotl {
        rd: usize,
        span: Span,
    },
    Rotr {
        rd: usize,
        span: Span,
    },
    Skip {
        span: Span,
    },
    Local {
        reg: usize,
        init_val: u8,
        span: Span,
    },
    Delocal {
        reg: usize,
        exit_val: u8,
        span: Span,
    },
    Call {
        name: String,
        span: Span,
    },
    Uncall {
        name: String,
        span: Span,
    },
    IfZero {
        cond_reg: usize,
        then_body: Vec<JanusStmt>,
        span: Span,
    },
    FromUntilZero {
        cond_reg: usize,
        body: Vec<JanusStmt>,
        span: Span,
    },
}

/// Exact syntactic Janus program inverter (`invert_block` / `invert_stmt`) used by `uncall`.
fn invert_block(stmts: &[JanusStmt]) -> Vec<JanusStmt> {
    stmts.iter().rev().map(invert_stmt).collect()
}

fn invert_stmt(stmt: &JanusStmt) -> JanusStmt {
    match stmt {
        JanusStmt::Add { rd, rs, span } => JanusStmt::Sub {
            rd: *rd,
            rs: *rs,
            span: *span,
        },
        JanusStmt::Sub { rd, rs, span } => JanusStmt::Add {
            rd: *rd,
            rs: *rs,
            span: *span,
        },
        JanusStmt::Xor { rd, rs, span } => JanusStmt::Xor {
            rd: *rd,
            rs: *rs,
            span: *span,
        },
        JanusStmt::Swap { ra, rb, span } => JanusStmt::Swap {
            ra: *ra,
            rb: *rb,
            span: *span,
        },
        JanusStmt::Exch { rd, ra, span } => JanusStmt::Exch {
            rd: *rd,
            ra: *ra,
            span: *span,
        },
        JanusStmt::XorLoad { rd, ra, span } => JanusStmt::XorLoad {
            rd: *rd,
            ra: *ra,
            span: *span,
        },
        JanusStmt::Rotl { rd, span } => JanusStmt::Rotr {
            rd: *rd,
            span: *span,
        },
        JanusStmt::Rotr { rd, span } => JanusStmt::Rotl {
            rd: *rd,
            span: *span,
        },
        JanusStmt::Skip { span } => JanusStmt::Skip { span: *span },
        JanusStmt::Local {
            reg,
            init_val,
            span,
        } => JanusStmt::Delocal {
            reg: *reg,
            exit_val: *init_val,
            span: *span,
        },
        JanusStmt::Delocal {
            reg,
            exit_val,
            span,
        } => JanusStmt::Local {
            reg: *reg,
            init_val: *exit_val,
            span: *span,
        },
        JanusStmt::Call { name, span } => JanusStmt::Uncall {
            name: name.clone(),
            span: *span,
        },
        JanusStmt::Uncall { name, span } => JanusStmt::Call {
            name: name.clone(),
            span: *span,
        },
        JanusStmt::IfZero {
            cond_reg,
            then_body,
            span,
        } => JanusStmt::IfZero {
            cond_reg: *cond_reg,
            then_body: invert_block(then_body),
            span: *span,
        },
        JanusStmt::FromUntilZero {
            cond_reg,
            body,
            span,
        } => JanusStmt::FromUntilZero {
            cond_reg: *cond_reg,
            body: invert_block(body),
            span: *span,
        },
    }
}

// =============================================================================
// Recursive-Descent Parser
// =============================================================================

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_kind(&self) -> Option<&TokKind> {
        self.peek().map(|t| &t.kind)
    }

    fn last_span(&self) -> Span {
        self.tokens.get(self.pos.saturating_sub(1)).map_or(
            Span {
                line: 1,
                col: 1,
                len: 1,
            },
            |t| t.span,
        )
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn skip_semis(&mut self) {
        while matches!(self.peek_kind(), Some(TokKind::Semi)) {
            self.pos += 1;
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek_kind(), Some(TokKind::Ident(s)) if s.eq_ignore_ascii_case(kw))
    }

    fn expect_kw(&mut self, kw: &str) -> Result<Span, JanusError> {
        let Some(tok) = self.next() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                format!("Expected keyword '{kw}', reached end of file"),
            ));
        };
        match tok.kind {
            TokKind::Ident(ref s) if s.eq_ignore_ascii_case(kw) => Ok(tok.span),
            _ => Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                format!("Expected keyword '{kw}'"),
            )),
        }
    }

    fn expect_tok(&mut self, expected: &TokKind, desc: &str) -> Result<Span, JanusError> {
        let Some(tok) = self.next() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                format!("Expected {desc}, reached end of file"),
            ));
        };
        if &tok.kind == expected {
            Ok(tok.span)
        } else {
            Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                format!("Expected {desc}"),
            ))
        }
    }

    fn parse_reg(&mut self) -> Result<(usize, Span), JanusError> {
        let Some(tok) = self.next() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                "Expected register r0..r3, reached end of file",
            ));
        };
        let TokKind::Ident(ref name) = tok.kind else {
            return Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                "Expected register r0, r1, r2, or r3",
            ));
        };
        let idx = parse_reg_name(name).ok_or_else(|| {
            JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                format!("Unknown register '{name}' (expected r0, r1, r2, or r3)"),
            )
        })?;
        Ok((idx, tok.span))
    }

    fn parse_u4(&mut self) -> Result<(u8, Span), JanusError> {
        let Some(tok) = self.next() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                "Expected 4-bit integer literal (0..=15)",
            ));
        };
        let TokKind::Int(v) = tok.kind else {
            return Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                "Expected 4-bit integer literal (0..=15)",
            ));
        };
        if !(0..=15).contains(&v) {
            return Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                format!("Value {v} out of 4-bit range (0..=15)"),
            ));
        }
        Ok((v as u8, tok.span))
    }

    fn parse_program(&mut self) -> Result<JanusProgramAst, JanusError> {
        let mut initial_regs = [0u8, 1, 0, 0];
        let mut initial_mem = [0u8; 4];
        let mut procs: Vec<JanusProc> = Vec::new();
        let mut bare_stmts: Vec<JanusStmt> = Vec::new();

        self.skip_semis();
        while self.peek().is_some() {
            if self.is_kw("init") {
                self.parse_init(&mut initial_regs)?;
            } else if self.is_kw("mem") {
                self.parse_mem(&mut initial_mem)?;
            } else if self.is_kw("procedure") {
                if !bare_stmts.is_empty() {
                    let sp = self.peek().map_or(self.last_span(), |t| t.span);
                    return Err(JanusError::new(
                        sp.line,
                        sp.col,
                        sp.len,
                        "Cannot mix top-level bare statements with 'procedure' declarations",
                    ));
                }
                procs.push(self.parse_procedure()?);
            } else {
                if !procs.is_empty() {
                    let sp = self.peek().map_or(self.last_span(), |t| t.span);
                    return Err(JanusError::new(
                        sp.line,
                        sp.col,
                        sp.len,
                        "Expected 'procedure', 'init', or 'mem' at top level",
                    ));
                }
                bare_stmts.push(self.parse_stmt()?);
            }
            self.skip_semis();
        }

        if !bare_stmts.is_empty() {
            procs.push(JanusProc {
                name: "main".to_owned(),
                span: Span {
                    line: 1,
                    col: 1,
                    len: 1,
                },
                body: bare_stmts,
            });
        }

        if procs.is_empty() {
            return Err(JanusError::new(
                1,
                1,
                1,
                "Janus program has no procedures or statements",
            ));
        }

        Ok(JanusProgramAst {
            initial_regs,
            initial_mem,
            procs,
        })
    }

    fn parse_init(&mut self, regs: &mut [u8; 4]) -> Result<(), JanusError> {
        let _ = self.expect_kw("init")?;
        loop {
            let (reg, _) = self.parse_reg()?;
            let _ = self.expect_tok(&TokKind::Eq, "'='")?;
            let (val, _) = self.parse_u4()?;
            regs[reg] = val;
            if matches!(self.peek_kind(), Some(TokKind::Comma)) {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_mem(&mut self, mem: &mut [u8; 4]) -> Result<(), JanusError> {
        let _ = self.expect_kw("mem")?;
        if matches!(self.peek_kind(), Some(TokKind::LBracket)) {
            self.pos += 1;
            let mut idx = 0usize;
            while !matches!(self.peek_kind(), Some(TokKind::RBracket)) {
                let (val, sp) = self.parse_u4()?;
                if idx >= 4 {
                    return Err(JanusError::new(
                        sp.line,
                        sp.col,
                        sp.len,
                        "SRAM bank supports at most 4 words (m0..m3)",
                    ));
                }
                mem[idx] = val;
                idx += 1;
                if matches!(self.peek_kind(), Some(TokKind::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let _ = self.expect_tok(&TokKind::RBracket, "']'")?;
            return Ok(());
        }

        loop {
            let Some(tok) = self.next() else {
                let sp = self.last_span();
                return Err(JanusError::new(
                    sp.line,
                    sp.col,
                    sp.len,
                    "Expected memory word m0..m3",
                ));
            };
            let TokKind::Ident(ref name) = tok.kind else {
                return Err(JanusError::new(
                    tok.span.line,
                    tok.span.col,
                    tok.span.len,
                    "Expected memory word m0..m3 or '[v0, v1, v2, v3]'",
                ));
            };
            let slot = parse_mem_name(name).ok_or_else(|| {
                JanusError::new(
                    tok.span.line,
                    tok.span.col,
                    tok.span.len,
                    format!("Unknown SRAM word '{name}' (expected m0, m1, m2, or m3)"),
                )
            })?;
            let _ = self.expect_tok(&TokKind::Eq, "'='")?;
            let (val, _) = self.parse_u4()?;
            mem[slot] = val;
            if matches!(self.peek_kind(), Some(TokKind::Comma)) {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_procedure(&mut self) -> Result<JanusProc, JanusError> {
        let _ = self.expect_kw("procedure")?;
        let Some(name_tok) = self.next() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                "Expected procedure name",
            ));
        };
        let TokKind::Ident(name) = name_tok.kind else {
            return Err(JanusError::new(
                name_tok.span.line,
                name_tok.span.col,
                name_tok.span.len,
                "Expected identifier for procedure name",
            ));
        };
        if matches!(self.peek_kind(), Some(TokKind::LParen)) {
            self.pos += 1;
            let _ = self.expect_tok(&TokKind::RParen, "')'")?;
        }
        let _ = self.expect_tok(&TokKind::LBrace, "'{'")?;
        let mut body = Vec::new();
        self.skip_semis();
        while !matches!(self.peek_kind(), Some(TokKind::RBrace) | None) {
            body.push(self.parse_stmt()?);
            self.skip_semis();
        }
        let _ = self.expect_tok(&TokKind::RBrace, "'}'")?;
        Ok(JanusProc {
            name,
            span: name_tok.span,
            body,
        })
    }

    fn parse_stmt(&mut self) -> Result<JanusStmt, JanusError> {
        let Some(tok) = self.peek().cloned() else {
            let sp = self.last_span();
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                "Unexpected end of file while parsing statement",
            ));
        };

        let TokKind::Ident(ref kw) = tok.kind else {
            return Err(JanusError::new(
                tok.span.line,
                tok.span.col,
                tok.span.len,
                "Expected Janus statement",
            ));
        };

        let lower = kw.to_ascii_lowercase();
        match lower.as_str() {
            "skip" => {
                self.pos += 1;
                Ok(JanusStmt::Skip { span: tok.span })
            }
            "rotl" | "rotr" => {
                self.pos += 1;
                let has_paren = matches!(self.peek_kind(), Some(TokKind::LParen));
                if has_paren {
                    self.pos += 1;
                }
                let (rd, _) = self.parse_reg()?;
                if has_paren {
                    let _ = self.expect_tok(&TokKind::RParen, "')'")?;
                }
                if lower == "rotl" {
                    Ok(JanusStmt::Rotl { rd, span: tok.span })
                } else {
                    Ok(JanusStmt::Rotr { rd, span: tok.span })
                }
            }
            "call" | "uncall" => {
                self.pos += 1;
                let Some(proc_tok) = self.next() else {
                    return Err(JanusError::new(
                        tok.span.line,
                        tok.span.col,
                        tok.span.len,
                        format!("Expected procedure name after '{lower}'"),
                    ));
                };
                let TokKind::Ident(proc_name) = proc_tok.kind else {
                    return Err(JanusError::new(
                        proc_tok.span.line,
                        proc_tok.span.col,
                        proc_tok.span.len,
                        "Expected procedure name identifier",
                    ));
                };
                if matches!(self.peek_kind(), Some(TokKind::LParen)) {
                    self.pos += 1;
                    let _ = self.expect_tok(&TokKind::RParen, "')'")?;
                }
                if lower == "call" {
                    Ok(JanusStmt::Call {
                        name: proc_name,
                        span: proc_tok.span,
                    })
                } else {
                    Ok(JanusStmt::Uncall {
                        name: proc_name,
                        span: proc_tok.span,
                    })
                }
            }
            "local" => {
                self.pos += 1;
                let (reg, _) = self.parse_reg()?;
                let _ = self.expect_tok(&TokKind::Eq, "'='")?;
                let (init_val, val_sp) = self.parse_u4()?;
                if init_val != 0 {
                    return Err(JanusError::new(
                        val_sp.line,
                        val_sp.col,
                        val_sp.len,
                        "Pendulum 4-bit ISA has no immediate load; 'local' scratch register must assert '= 0'",
                    ));
                }
                Ok(JanusStmt::Local {
                    reg,
                    init_val,
                    span: tok.span,
                })
            }
            "delocal" => {
                self.pos += 1;
                let (reg, _) = self.parse_reg()?;
                let _ = self.expect_tok(&TokKind::Eq, "'='")?;
                let (exit_val, val_sp) = self.parse_u4()?;
                if exit_val != 0 {
                    return Err(JanusError::new(
                        val_sp.line,
                        val_sp.col,
                        val_sp.len,
                        "Pendulum 4-bit ISA requires 'delocal' scratch register assertion to uncompute back to '= 0'",
                    ));
                }
                Ok(JanusStmt::Delocal {
                    reg,
                    exit_val,
                    span: tok.span,
                })
            }
            "if" => self.parse_if(),
            "from" => self.parse_from_loop(),
            "m" => {
                // `m[rA] <=> rD`
                self.pos += 1;
                let ra = self.parse_mem_index()?;
                let _ = self.expect_tok(&TokKind::SwapOp, "'<=>'")?;
                let (rd, rd_sp) = self.parse_reg()?;
                if rd == ra {
                    return Err(JanusError::new(
                        rd_sp.line,
                        rd_sp.col,
                        rd_sp.len,
                        format!(
                            "m[r{ra}] <=> r{rd} is not bijective (data and address registers must differ)"
                        ),
                    ));
                }
                Ok(JanusStmt::Exch {
                    rd,
                    ra,
                    span: tok.span,
                })
            }
            _ => {
                // Must start with a register `rD` followed by `+=`, `-=`, `^=`, or `<=>`
                let (rd, rd_sp) = self.parse_reg()?;
                let Some(op_tok) = self.next() else {
                    return Err(JanusError::new(
                        rd_sp.line,
                        rd_sp.col,
                        rd_sp.len,
                        "Expected reversible operator ('+=', '-=', '^=', or '<=>')",
                    ));
                };
                match op_tok.kind {
                    TokKind::PlusEq | TokKind::MinusEq => {
                        let (rs, rs_sp) = self.parse_reg()?;
                        if rd == rs {
                            return Err(JanusError::new(
                                rs_sp.line,
                                rs_sp.col,
                                rs_sp.len,
                                format!(
                                    "Reversible update on r{rd} cannot use r{rs} as its own right-hand side (violates bijectivity)"
                                ),
                            ));
                        }
                        if op_tok.kind == TokKind::PlusEq {
                            Ok(JanusStmt::Add {
                                rd,
                                rs,
                                span: rd_sp,
                            })
                        } else {
                            Ok(JanusStmt::Sub {
                                rd,
                                rs,
                                span: rd_sp,
                            })
                        }
                    }
                    TokKind::CaretEq => {
                        if self.is_kw("m") {
                            self.pos += 1;
                            let ra = self.parse_mem_index()?;
                            if rd == ra {
                                return Err(JanusError::new(
                                    rd_sp.line,
                                    rd_sp.col,
                                    rd_sp.len,
                                    format!(
                                        "r{rd} ^= m[r{ra}] is not bijective (destination and address registers must differ)"
                                    ),
                                ));
                            }
                            Ok(JanusStmt::XorLoad {
                                rd,
                                ra,
                                span: rd_sp,
                            })
                        } else {
                            let (rs, rs_sp) = self.parse_reg()?;
                            if rd == rs {
                                return Err(JanusError::new(
                                    rs_sp.line,
                                    rs_sp.col,
                                    rs_sp.len,
                                    format!(
                                        "r{rd} ^= r{rs} erases r{rd} to 0 (violates Landauer/Janus bijectivity)"
                                    ),
                                ));
                            }
                            Ok(JanusStmt::Xor {
                                rd,
                                rs,
                                span: rd_sp,
                            })
                        }
                    }
                    TokKind::SwapOp => {
                        if self.is_kw("m") {
                            self.pos += 1;
                            let ra = self.parse_mem_index()?;
                            if rd == ra {
                                return Err(JanusError::new(
                                    rd_sp.line,
                                    rd_sp.col,
                                    rd_sp.len,
                                    format!(
                                        "r{rd} <=> m[r{ra}] is not bijective (data and address registers must differ)"
                                    ),
                                ));
                            }
                            Ok(JanusStmt::Exch {
                                rd,
                                ra,
                                span: rd_sp,
                            })
                        } else {
                            let (rb, rb_sp) = self.parse_reg()?;
                            if rd == rb {
                                return Err(JanusError::new(
                                    rb_sp.line,
                                    rb_sp.col,
                                    rb_sp.len,
                                    format!(
                                        "r{rd} <=> r{rb} swaps a register with itself (use 'skip' instead)"
                                    ),
                                ));
                            }
                            Ok(JanusStmt::Swap {
                                ra: rd,
                                rb,
                                span: rd_sp,
                            })
                        }
                    }
                    _ => Err(JanusError::new(
                        op_tok.span.line,
                        op_tok.span.col,
                        op_tok.span.len,
                        "Expected reversible update operator ('+=', '-=', '^=', or '<=>'); destructive '=' assignment is forbidden in Janus",
                    )),
                }
            }
        }
    }

    fn parse_mem_index(&mut self) -> Result<usize, JanusError> {
        let _ = self.expect_tok(&TokKind::LBracket, "'['")?;
        let (ra, _) = self.parse_reg()?;
        let _ = self.expect_tok(&TokKind::RBracket, "']'")?;
        Ok(ra)
    }

    fn parse_zero_predicate(&mut self, context: &str) -> Result<(usize, Span), JanusError> {
        let (reg, sp) = self.parse_reg()?;
        match self.peek_kind() {
            Some(TokKind::EqEq) => {
                self.pos += 1;
            }
            Some(TokKind::BangEq) => {
                let op_sp = self.peek().map_or(sp, |t| t.span);
                return Err(JanusError::new(
                    op_sp.line,
                    op_sp.col,
                    op_sp.len,
                    format!(
                        "{context} predicate must test 'rC == 0' (Pendulum BNEZ/COMEFROM guards zero-entry/zero-exit directly)"
                    ),
                ));
            }
            _ => {
                let err_sp = self.peek().map_or(sp, |t| t.span);
                return Err(JanusError::new(
                    err_sp.line,
                    err_sp.col,
                    err_sp.len,
                    format!("Expected '== 0' in {context} predicate"),
                ));
            }
        }
        let (val, val_sp) = self.parse_u4()?;
        if val != 0 {
            return Err(JanusError::new(
                val_sp.line,
                val_sp.col,
                val_sp.len,
                format!("{context} predicate must compare against 0 (got '== {val}')"),
            ));
        }
        Ok((reg, sp))
    }

    fn parse_if(&mut self) -> Result<JanusStmt, JanusError> {
        let if_sp = self.expect_kw("if")?;
        let (cond_reg, _) = self.parse_zero_predicate("if")?;
        let _ = self.expect_kw("then")?;
        let mut then_body = Vec::new();
        self.skip_semis();
        while self.peek().is_some() && !self.is_kw("fi") && !self.is_kw("else") {
            then_body.push(self.parse_stmt()?);
            self.skip_semis();
        }
        if self.is_kw("else") {
            let sp = self.peek().map_or(if_sp, |t| t.span);
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                "Pendulum 4-bit ISA supports single-branch 'if rC == 0 then ... fi rC == 0' (paired BNEZ/COMEFROM without BEQZ); omit 'else'",
            ));
        }
        let _ = self.expect_kw("fi")?;
        let (fi_reg, fi_sp) = self.parse_zero_predicate("fi")?;
        if fi_reg != cond_reg {
            return Err(JanusError::new(
                fi_sp.line,
                fi_sp.col,
                fi_sp.len,
                format!(
                    "Mismatched fi assertion 'r{fi_reg} == 0': must match opening 'if r{cond_reg} == 0' so BR uncomputes cleanly"
                ),
            ));
        }
        if then_body.is_empty() {
            then_body.push(JanusStmt::Skip { span: if_sp });
        }
        Ok(JanusStmt::IfZero {
            cond_reg,
            then_body,
            span: if_sp,
        })
    }

    fn parse_from_loop(&mut self) -> Result<JanusStmt, JanusError> {
        let from_sp = self.expect_kw("from")?;
        let (entry_reg, _) = self.parse_zero_predicate("from")?;
        let _ = self.expect_kw("do")?;
        let mut do_body = Vec::new();
        self.skip_semis();
        while self.peek().is_some() && !self.is_kw("until") && !self.is_kw("loop") {
            do_body.push(self.parse_stmt()?);
            self.skip_semis();
        }
        if self.is_kw("loop") {
            let loop_sp = self.expect_kw("loop")?;
            let mut loop_body = Vec::new();
            self.skip_semis();
            while self.peek().is_some() && !self.is_kw("until") {
                loop_body.push(self.parse_stmt()?);
                self.skip_semis();
            }
            if !do_body.is_empty() && !loop_body.is_empty() {
                return Err(JanusError::new(
                    loop_sp.line,
                    loop_sp.col,
                    loop_sp.len,
                    "Pendulum BNEZ/COMEFROM loops execute one body per iteration: place loop statements inside 'from rC == 0 do ... until rC == 0'",
                ));
            }
            if do_body.is_empty() {
                do_body = loop_body;
            }
        }
        let _ = self.expect_kw("until")?;
        let (exit_reg, exit_sp) = self.parse_zero_predicate("until")?;
        if exit_reg != entry_reg {
            return Err(JanusError::new(
                exit_sp.line,
                exit_sp.col,
                exit_sp.len,
                format!(
                    "Mismatched loop exit 'until r{exit_reg} == 0': must match 'from r{entry_reg} == 0' for zero-history COMEFROM/BNEZ pairing"
                ),
            ));
        }
        if do_body.is_empty() {
            return Err(JanusError::new(
                from_sp.line,
                from_sp.col,
                from_sp.len,
                "Reversible 'from ... do ... until' loop body cannot be empty",
            ));
        }
        Ok(JanusStmt::FromUntilZero {
            cond_reg: entry_reg,
            body: do_body,
            span: from_sp,
        })
    }
}

fn parse_reg_name(s: &str) -> Option<usize> {
    match s.to_ascii_lowercase().as_str() {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        _ => None,
    }
}

fn parse_mem_name(s: &str) -> Option<usize> {
    match s.to_ascii_lowercase().as_str() {
        "m0" => Some(0),
        "m1" => Some(1),
        "m2" => Some(2),
        "m3" => Some(3),
        _ => None,
    }
}

// =============================================================================
// Static Verification + Lowering to Symbolic Pendulum ASM
// =============================================================================

struct LowerCtx<'a> {
    procs: HashMap<String, &'a JanusProc>,
    call_stack: HashSet<String>,
    label_counter: usize,
    lines: Vec<String>,
    instr_source_lines: Vec<usize>,
    ends_with_branch: bool,
}

impl<'a> LowerCtx<'a> {
    fn emit_instr(&mut self, asm: String, src_line: usize) {
        self.lines.push(asm);
        self.instr_source_lines.push(src_line.max(1));
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.label_counter;
        self.label_counter += 1;
        format!("{prefix}_{id}")
    }

    fn lower_block(&mut self, stmts: &[JanusStmt]) -> Result<(), JanusError> {
        let mut active_locals: Vec<(usize, Span)> = Vec::new();
        for stmt in stmts {
            match stmt {
                JanusStmt::Local { reg, span, .. } => {
                    if active_locals.iter().any(|(r, _)| r == reg) {
                        return Err(JanusError::new(
                            span.line,
                            span.col,
                            span.len,
                            format!("Register r{reg} is already declared local in this block"),
                        ));
                    }
                    active_locals.push((*reg, *span));
                }
                JanusStmt::Delocal { reg, span, .. } => {
                    if let Some(pos) = active_locals.iter().rposition(|(r, _)| r == reg) {
                        active_locals.remove(pos);
                    } else {
                        return Err(JanusError::new(
                            span.line,
                            span.col,
                            span.len,
                            format!(
                                "'delocal r{reg}' has no matching 'local r{reg}' in this block"
                            ),
                        ));
                    }
                }
                _ => self.lower_stmt(stmt)?,
            }
        }
        if let Some((reg, sp)) = active_locals.first() {
            return Err(JanusError::new(
                sp.line,
                sp.col,
                sp.len,
                format!("'local r{reg} = 0' is missing a matching 'delocal r{reg} = 0'"),
            ));
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &JanusStmt) -> Result<(), JanusError> {
        match stmt {
            JanusStmt::Add { rd, rs, span } => {
                self.emit_instr(format!("ADD  R{rd}, R{rs}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Sub { rd, rs, span } => {
                self.emit_instr(format!("SUB  R{rd}, R{rs}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Xor { rd, rs, span } => {
                self.emit_instr(format!("XOR  R{rd}, R{rs}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Swap { ra, rb, span } => {
                self.emit_instr(format!("SWAP R{ra}, R{rb}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Exch { rd, ra, span } => {
                self.emit_instr(format!("EXCH R{rd}, [R{ra}]"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::XorLoad { rd, ra, span } => {
                self.emit_instr(format!("XORL R{rd}, [R{ra}]"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Rotl { rd, span } => {
                self.emit_instr(format!("ROTL R{rd}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Rotr { rd, span } => {
                self.emit_instr(format!("ROTR R{rd}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Skip { span } => {
                self.emit_instr("NOP".to_owned(), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::Local { .. } | JanusStmt::Delocal { .. } => {}
            JanusStmt::Call { name, span } => {
                let key = name.to_ascii_lowercase();
                let Some(&proc_ast) = self.procs.get(&key) else {
                    return Err(JanusError::new(
                        span.line,
                        span.col,
                        span.len,
                        format!("Undefined procedure '{name}'"),
                    ));
                };
                if !self.call_stack.insert(key.clone()) {
                    return Err(JanusError::new(
                        span.line,
                        span.col,
                        span.len,
                        format!(
                            "Recursive call to '{name}' is not supported (compile-time inlining requires acyclic call graph)"
                        ),
                    ));
                }
                self.lower_block(&proc_ast.body)?;
                self.call_stack.remove(&key);
            }
            JanusStmt::Uncall { name, span } => {
                let key = name.to_ascii_lowercase();
                let Some(&proc_ast) = self.procs.get(&key) else {
                    return Err(JanusError::new(
                        span.line,
                        span.col,
                        span.len,
                        format!("Undefined procedure '{name}'"),
                    ));
                };
                if !self.call_stack.insert(key.clone()) {
                    return Err(JanusError::new(
                        span.line,
                        span.col,
                        span.len,
                        format!(
                            "Recursive uncall to '{name}' is not supported (compile-time inlining requires acyclic call graph)"
                        ),
                    ));
                }
                let inverted = invert_block(&proc_ast.body);
                self.lower_block(&inverted)?;
                self.call_stack.remove(&key);
            }
            JanusStmt::IfZero {
                cond_reg,
                then_body,
                span,
            } => {
                let top_lbl = self.fresh_label("if_top");
                let end_lbl = self.fresh_label("if_end");
                self.lines.push(format!("{top_lbl}:"));
                self.emit_instr(format!("BNEZ R{cond_reg}, {end_lbl}"), span.line);
                self.lower_block(then_body)?;
                self.lines.push(format!("{end_lbl}:"));
                self.emit_instr(format!("COMEFROM R{cond_reg}, {top_lbl}"), span.line);
                self.ends_with_branch = false;
            }
            JanusStmt::FromUntilZero {
                cond_reg,
                body,
                span,
            } => {
                let top_lbl = self.fresh_label("loop_top");
                let bot_lbl = self.fresh_label("loop_bot");
                self.lines.push(format!("{top_lbl}:"));
                self.emit_instr(format!("COMEFROM R{cond_reg}, {bot_lbl}"), span.line);
                self.lower_block(body)?;
                self.lines.push(format!("{bot_lbl}:"));
                self.emit_instr(format!("BNEZ R{cond_reg}, {top_lbl}"), span.line);
                self.ends_with_branch = true;
            }
        }
        Ok(())
    }
}

/// Compiles a **Janus** structured reversible program into canonical Pendulum assembly and a
/// validated [`PendulumProgram`] ready for both architectural and autonomous 8-phase 3D execution.
///
/// # Errors
/// Returns [`JanusError`] with exact 1-based `(line, col, len)` on syntax, bijectivity, scope,
/// recursion, or 4-bit ROM capacity (`<= 16` instructions) errors.
pub fn compile_janus(source: &str) -> Result<CompiledJanus, JanusError> {
    let tokens = lex_janus(source)?;
    let mut parser = Parser::new(tokens);
    let ast = parser.parse_program()?;

    let mut proc_map: HashMap<String, &JanusProc> = HashMap::new();
    for p in &ast.procs {
        let key = p.name.to_ascii_lowercase();
        if proc_map.insert(key, p).is_some() {
            return Err(JanusError::new(
                p.span.line,
                p.span.col,
                p.span.len,
                format!("Duplicate procedure '{name}'", name = p.name),
            ));
        }
    }

    let entry = proc_map.get("main").copied().unwrap_or(&ast.procs[0]);

    let mut ctx = LowerCtx {
        procs: proc_map,
        call_stack: HashSet::new(),
        label_counter: 0,
        lines: Vec::new(),
        instr_source_lines: Vec::new(),
        ends_with_branch: false,
    };

    ctx.call_stack.insert(entry.name.to_ascii_lowercase());
    ctx.lower_block(&entry.body)?;
    ctx.call_stack.remove(&entry.name.to_ascii_lowercase());

    // If a program ends directly on a loop-closing `BNEZ`, emit a clean trailing `NOP` exit slot
    // so the loop exits onto a deterministic idle PC rather than wrapping straight back to PC=0.
    if ctx.ends_with_branch {
        let last_line = ctx
            .instr_source_lines
            .last()
            .copied()
            .unwrap_or(entry.span.line);
        ctx.emit_instr("NOP".to_owned(), last_line);
    }
    if ctx.lines.is_empty() {
        ctx.emit_instr("NOP".to_owned(), entry.span.line);
    }

    let mut asm = String::new();
    asm.push_str("; Compiled from Janus structured reversible source\n");
    asm.push_str(&format!(
        ".init R0={}, R1={}, R2={}, R3={}\n",
        ast.initial_regs[0], ast.initial_regs[1], ast.initial_regs[2], ast.initial_regs[3]
    ));
    if ast.initial_mem.iter().any(|&w| w != 0) {
        asm.push_str(&format!(
            ".mem  M0={}, M1={}, M2={}, M3={}\n",
            ast.initial_mem[0], ast.initial_mem[1], ast.initial_mem[2], ast.initial_mem[3]
        ));
    }
    asm.push('\n');
    for line in &ctx.lines {
        asm.push_str(line);
        asm.push('\n');
    }

    let program = assemble_pendulum(&asm).map_err(|e| {
        JanusError::new(
            entry.span.line,
            entry.span.col,
            entry.span.len,
            format!("Lowering to Pendulum ASM failed: {}", e.message),
        )
    })?;

    Ok(CompiledJanus {
        program,
        assembly: asm,
        source_lines: ctx.instr_source_lines,
        proc_count: ast.procs.len(),
        entry_proc: entry.name.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_janus_templates_compile_and_reverse_bijectively() {
        for tmpl in JANUS_TEMPLATES {
            let compiled = compile_janus(tmpl.source)
                .unwrap_or_else(|e| panic!("Janus template '{}' failed: {e}", tmpl.name));
            assert!(
                !compiled.program.instructions.is_empty(),
                "template '{}' produced empty program",
                tmpl.name
            );
            assert_eq!(
                compiled.source_lines.len(),
                compiled.program.instructions.len(),
                "template '{}' source_lines must map 1:1 to instructions",
                tmpl.name
            );
            let padded = compiled.program.pad_to_rom_len(
                compiled
                    .program
                    .instructions
                    .len()
                    .next_power_of_two()
                    .clamp(4, 16),
            );
            let init = padded.initial_state();
            let mut state = init;
            let steps = 20usize;
            for _ in 0..steps {
                state.step_arch(&padded.instructions);
            }
            state.flip_direction();
            for _ in 0..steps {
                state.step_arch(&padded.instructions);
            }
            state.flip_direction();
            assert_eq!(
                state, init,
                "Janus template '{}' failed exact forward/reverse bijection!\nASM:\n{}",
                tmpl.name, compiled.assembly
            );
        }
    }

    #[test]
    fn janus_fibonacci_loop_computes_exact_4_iterations_and_exits_cleanly() {
        let compiled = compile_janus(JANUS_TEMPLATES[0].source).unwrap();
        let mut st = compiled.program.initial_state();
        // 4 iterations × 5 loop steps = 20 steps:
        // (0,1) -> (1,1) -> (1,2) -> (2,3) -> (3,5), r3 returns to 0, PC lands on exit NOP (5).
        for _ in 0..20 {
            st.step_arch(&compiled.program.instructions);
        }
        assert_eq!(st.regs, [3, 5, 4, 0]);
        assert_eq!(st.br, 0);
        assert_eq!(st.pc, 5);
        st.flip_direction();
        for _ in 0..20 {
            st.step_arch(&compiled.program.instructions);
        }
        st.flip_direction();
        assert_eq!(st, compiled.program.initial_state());
    }

    #[test]
    fn janus_bennett_call_and_uncall_restores_inputs_exactly() {
        let compiled = compile_janus(JANUS_TEMPLATES[2].source).unwrap();
        let mut st = compiled.program.initial_state();
        let n = compiled.program.instructions.len();
        for _ in 0..n {
            st.step_arch(&compiled.program.instructions);
        }
        // r0, r1, r2 MUST be restored to exact initial values [5, 3, 1], while r3 holds extracted cipher output!
        assert_eq!(st.regs[0], 5);
        assert_eq!(st.regs[1], 3);
        assert_eq!(st.regs[2], 1);
        assert_ne!(
            st.regs[3], 0,
            "Bennett copy-out register r3 should capture non-zero result"
        );
    }

    #[test]
    fn janus_local_delocal_and_bijectivity_diagnostics_report_exact_lines() {
        // Valid local/delocal compiles cleanly
        let ok_src = "\
            init r0 = 2, r1 = 3, r2 = 0, r3 = 0\n\
            procedure main() {\n\
                local r3 = 0\n\
                r3 ^= r0\n\
                r1 += r3\n\
                r3 ^= r0\n\
                delocal r3 = 0\n\
            }\n";
        assert!(compile_janus(ok_src).is_ok());

        // Self-XOR violates bijectivity
        let bad_xor = "procedure main() {\n  r0 ^= r0\n}\n";
        let err = compile_janus(bad_xor).unwrap_err();
        assert_eq!(err.line, 2);
        assert!(err.message.contains("bijectivity"));

        // Destructive assignment `=` forbidden
        let bad_assign = "procedure main() {\n  r0 = r1\n}\n";
        let err2 = compile_janus(bad_assign).unwrap_err();
        assert_eq!(err2.line, 2);
        assert!(err2.message.contains("destructive '='"));

        // Mismatched if/fi assertion caught
        let bad_if = "procedure main() {\n  if r3 == 0 then\n    r0 += r1\n  fi r2 == 0\n}\n";
        let err3 = compile_janus(bad_if).unwrap_err();
        assert_eq!(err3.line, 4);
        assert!(err3.message.contains("Mismatched fi"));

        // Recursive call caught
        let bad_rec = "procedure f() {\n  call f()\n}\n";
        let err4 = compile_janus(bad_rec).unwrap_err();
        assert_eq!(err4.line, 2);
        assert!(err4.message.contains("Recursive"));
    }
}
