//! Pendulum bijective assembly language, assembler, starter programs, and 4-register
//! programmable 2-Tier 3D Mirror physical execution core (`steric-eda`).
//!
//! Supported ISA (strictly 1-to-1 reversible, zero branch history):
//! - `ADD rd, rs` — `rd <- (rd + rs) mod 16` (`rd != rs`, inverse `SUB`)
//! - `SUB rd, rs` — `rd <- (rd - rs) mod 16` (`rd != rs`, inverse `ADD`)
//! - `XOR rd, rs` — `rd <- rd ^ rs` (`rd != rs`, self-inverse)
//! - `ROTL rd` — 1-bit circular rotate left (inverse `ROTR`)
//! - `ROTR rd` — 1-bit circular rotate right (inverse `ROTL`)
//! - `SWAP rd, rs` — conservative Fredkin swap `rd <-> rs` (`rd != rs`, self-inverse)
//! - `BNEZ rs, target` — if `R[rs] != 0`, `BR <- BR ^ offset`
//! - `COMEFROM rs, source` — paired landing target: if `R[rs] != 0`, `BR <- BR ^ offset`
//! - `EXCH rd, [ra]` — bijective memory exchange `R[rd] <-> Mem[R[ra] & 3]` (`rd != ra`, self-inverse)
//! - `XORL rd, [ra]` — bijective XOR-load `R[rd] <- R[rd] ^ Mem[R[ra] & 3]` (`rd != ra`, self-inverse)
//! - `NOP` — identity
//!
//! Optional directives: `.init R0=0, R1=1, R2=0, R3=0` and `.mem M0=3, M1=5, M2=2, M3=4`
//! (4-bit values `0..=15`, decimal/hex/binary).
//! Symbolic labels (`loop_top:`) resolve modular branch offsets automatically for both forward
//! skips and backward loops.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use steric_sim::{MaterialPreset, SimWorld};
use thiserror::Error;

use crate::mirror_pnr::{MirrorLayout, MirrorPnrOptions, place_and_route_mirror};
use crate::pdk::Pdk0Rules;
use crate::reversible_cpu::{PendulumInstr, PendulumState};
use crate::reversible_synth::{
    RevGate, RevNetlist, RevSynthError, WireRole, WireSpec, lower_rev_netlist,
};
use crate::sequential::SequentialPdk;

/// Maximum instruction count addressed by the 4-bit Pendulum program counter (`PC in 0..16`).
pub const MAX_PENDULUM_PROGRAM_LEN: usize = 16;

/// Starter Pendulum reversible assembly program shipped with `steric`.
#[derive(Debug, Clone, Copy)]
pub struct PendulumTemplate {
    /// Human-readable display name.
    pub name: &'static str,
    /// Short one-line description.
    pub summary: &'static str,
    /// Complete Pendulum assembly source code.
    pub source: &'static str,
}

/// Built-in starter Pendulum reversible assembly programs for the Studio drawer & tests.
pub const PENDULUM_TEMPLATES: &[PendulumTemplate] = &[
    PendulumTemplate {
        name: "Fibonacci (Bijective)",
        summary: "Alternating ADD R0,R1 / ADD R1,R0 — reverses cleanly back to (0, 1)",
        source: "; Bijective Fibonacci sequence (4-bit mod 16)\n\
                 ; Step forward N cycles, then flip Reverse (-1) to un-execute!\n\
                 .init R0=0, R1=1, R2=0, R3=0\n\n\
                 ADD  R0, R1    ; R0 <- (R0 + R1) mod 16\n\
                 ADD  R1, R0    ; R1 <- (R1 + R0) mod 16\n",
    },
    PendulumTemplate {
        name: "XOR-Swap & Rotate Cipher",
        summary: "In-place 3-XOR swap, circular rotations, modular mix, and Fredkin SWAP",
        source: "; Reversible In-Place XOR Swap & Bit-Rotation Cipher\n\
                 ; Every instruction is a 1-to-1 bijection over (R0..R3).\n\
                 .init R0=5, R1=11, R2=3, R3=9\n\n\
                 XOR  R0, R1    ; 3-XOR in-place swap step 1\n\
                 XOR  R1, R0    ; 3-XOR in-place swap step 2\n\
                 XOR  R0, R1    ; 3-XOR in-place swap step 3 (R0 <-> R1)\n\
                 ROTL R2        ; Circular 1-bit rotate left\n\
                 ADD  R3, R2    ; Reversible modular mix\n\
                 SWAP R2, R3    ; Conservative Fredkin register swap\n\
                 ROTR R0        ; Circular 1-bit rotate right\n",
    },
    PendulumTemplate {
        name: "Conditional Branch (BNEZ / COMEFROM)",
        summary: "Zero-history paired BNEZ + COMEFROM branch that uncomputes BR cleanly",
        source: "; Reversible Conditional Branch with paired COMEFROM landing\n\
                 ; BNEZ sets BR ^= offset; COMEFROM clears BR -> 0 with zero history!\n\
                 .init R0=1, R1=2, R2=0, R3=1\n\n\
                 ADD  R0, R1\n\
                 XOR  R2, R0\n\
                 ROTL R2\n\
                 branch_src:\n\
                 BNEZ R3, landing         ; Skip NOP when R3 != 0\n\
                 NOP                      ; Skipped when R3 != 0\n\
                 landing:\n\
                 COMEFROM R3, branch_src  ; Paired landing clears BR -> 0\n\
                 SWAP R0, R1\n\
                 SUB  R1, R3\n",
    },
    PendulumTemplate {
        name: "Reversible 4-Iteration Loop",
        summary: "Vieri/Pendulum bijective loop using R3 mod-16 wrap and COMEFROM entry",
        source: "; Bijective 4-Iteration Fibonacci Loop (zero branch history)\n\
                 ; R3 starts 0 (COMEFROM idle on entry), steps +4 mod 16: 4, 8, 12, 0.\n\
                 .init R0=0, R1=1, R2=4, R3=0\n\n\
                 loop_top:\n\
                 COMEFROM R3, loop_back   ; Idle on entry (R3==0), catches back-edge\n\
                 ADD  R3, R2              ; R3 <- (R3 + 4) mod 16\n\
                 ADD  R0, R1              ; Fibonacci accumulate\n\
                 SWAP R0, R1              ; Rotate Fibonacci pair\n\
                 loop_back:\n\
                 BNEZ R3, loop_top        ; Repeat while R3 != 0\n\
                 NOP                      ; Loop exit (R3 == 0)\n",
    },
    PendulumTemplate {
        name: "SRAM Array Accumulator (EXCH / XORL)",
        summary: "In-memory reversible array accumulation & increment across M0..M3 via EXCH and XORL",
        source: "; Reversible In-Memory Array Accumulator (Unified CPU + rev_sram)\n\
                 ; XOR-loads M[R2] into R0, increments M[R2] in-place via EXCH/ADD/EXCH,\n\
                 ; and reverses cleanly back to exact initial R0..R3 AND M0..M3!\n\
                 .init R0=0, R1=1, R2=0, R3=0\n\
                 .mem  M0=3, M1=5, M2=2, M3=4\n\n\
                 XORL R0, [R2]   ; R0 <- R0 ^ M[R2]\n\
                 EXCH R3, [R2]   ; R3 <-> M[R2] (bijective Fredkin swap)\n\
                 ADD  R3, R1     ; R3 <- (R3 + 1) mod 16\n\
                 EXCH R3, [R2]   ; R3 <-> M[R2] (write-back to SRAM)\n\
                 ADD  R2, R1     ; R2 <- (R2 + 1) mod 16 (next SRAM slot)\n",
    },
];

/// Assembly parse or validation error with exact 1-based source location for inline diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Line {line}, col {col}: {message}")]
pub struct PendulumAsmError {
    /// 1-based source line number.
    pub line: usize,
    /// 1-based byte column offset on `line`.
    pub col: usize,
    /// Approximate offending token length in bytes (`>= 1`).
    pub len: usize,
    /// Human-readable error explanation.
    pub message: String,
}

impl PendulumAsmError {
    /// Constructs a new [`PendulumAsmError`].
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

/// Assembled Pendulum bijective program ready for architectural or physical 3D execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendulumProgram {
    /// Sequence of bijective Pendulum instructions (`1..=16`).
    pub instructions: Vec<PendulumInstr>,
    /// 1-based source line number corresponding to each instruction.
    pub source_lines: Vec<usize>,
    /// Power-on initial values of `R0..R3` (4-bit values `0..=15`).
    pub initial_regs: [u8; 4],
    /// Power-on initial values of coupled SRAM words `M0..M3` (4-bit values `0..=15`).
    #[serde(default)]
    pub initial_mem: [u8; 4],
    /// Declared symbolic labels `(name, instruction_index)`.
    pub labels: Vec<(String, usize)>,
}

impl PendulumProgram {
    /// Returns the clean power-on architectural reset state (`PC = 0, BR = 0, DIR = +1`).
    #[must_use]
    pub const fn initial_state(&self) -> PendulumState {
        PendulumState {
            regs: self.initial_regs,
            mem: self.initial_mem,
            pc: 0,
            br: 0,
            dir: 1,
        }
    }

    /// Returns the instruction that will execute on the next step from `state` (taking `DIR` and
    /// `BR` into account, returning the inverse instruction when `state.dir < 0`).
    #[must_use]
    pub fn next_effective_instr(&self, state: &PendulumState) -> Option<(usize, PendulumInstr)> {
        if self.instructions.is_empty() {
            return None;
        }
        let len = self.instructions.len() as i32;
        if state.dir >= 0 {
            let idx = (state.pc as usize) % self.instructions.len();
            Some((idx, self.instructions[idx]))
        } else {
            let stride = if state.br == 0 {
                1
            } else {
                i32::from(state.br)
            };
            let prev_pc = (i32::from(state.pc) - stride).rem_euclid(len) as usize;
            Some((prev_pc, self.instructions[prev_pc].inverse()))
        }
    }

    /// Pads this program with trailing `NOP` instructions up to `rom_len` (typically a power of
    /// two in `{4, 8, 16}` for autonomous on-fabric `pc_bits`-bit modular `PC` wrap-around) and
    /// remaps all `BNEZ` / `COMEFROM` modular branch offsets so every branch lands on the exact
    /// same instruction index modulo `rom_len` in both forward and reverse execution.
    #[must_use]
    pub fn pad_to_rom_len(&self, rom_len: usize) -> Self {
        let orig_len = self.instructions.len().max(1);
        let target_len = rom_len.max(orig_len).min(MAX_PENDULUM_PROGRAM_LEN);
        let orig_i = orig_len as i32;
        let targ_i = target_len as i32;

        let mut instructions = Vec::with_capacity(target_len);
        for (idx, &instr) in self.instructions.iter().enumerate() {
            let here = idx as i32;
            let mapped = match instr {
                PendulumInstr::Bnez { rs, offset } => {
                    let target_pc = (here + i32::from(offset)).rem_euclid(orig_i);
                    let new_off = (target_pc - here).rem_euclid(targ_i) as u8;
                    PendulumInstr::Bnez {
                        rs,
                        offset: new_off & 0xF,
                    }
                }
                PendulumInstr::ComeFrom { rs, offset } => {
                    let source_pc = (here - i32::from(offset)).rem_euclid(orig_i);
                    let new_off = (here - source_pc).rem_euclid(targ_i) as u8;
                    PendulumInstr::ComeFrom {
                        rs,
                        offset: new_off & 0xF,
                    }
                }
                other => other,
            };
            instructions.push(mapped);
        }
        let mut source_lines = self.source_lines.clone();
        while instructions.len() < target_len {
            instructions.push(PendulumInstr::Nop);
            source_lines.push(0);
        }
        Self {
            instructions,
            source_lines,
            initial_regs: self.initial_regs,
            initial_mem: self.initial_mem,
            labels: self.labels.clone(),
        }
    }
}

/// Formats a [`PendulumInstr`] into canonical uppercase Pendulum assembly syntax.
#[must_use]
pub fn disassemble_pendulum_instr(instr: PendulumInstr) -> String {
    match instr {
        PendulumInstr::Add { rd, rs } => format!("ADD R{rd}, R{rs}"),
        PendulumInstr::Sub { rd, rs } => format!("SUB R{rd}, R{rs}"),
        PendulumInstr::Xor { rd, rs } => format!("XOR R{rd}, R{rs}"),
        PendulumInstr::Rotl { rd } => format!("ROTL R{rd}"),
        PendulumInstr::Rotr { rd } => format!("ROTR R{rd}"),
        PendulumInstr::Swap { rd, rs } => format!("SWAP R{rd}, R{rs}"),
        PendulumInstr::Bnez { rs, offset } => format!("BNEZ R{rs}, {offset}"),
        PendulumInstr::ComeFrom { rs, offset } => format!("COMEFROM R{rs}, {offset}"),
        PendulumInstr::Exch { rd, ra } => format!("EXCH R{rd}, [R{ra}]"),
        PendulumInstr::XorLoad { rd, ra } => format!("XORL R{rd}, [R{ra}]"),
        PendulumInstr::Nop => "NOP".to_owned(),
    }
}

#[derive(Debug, Clone)]
enum PendingTarget {
    Label {
        name: String,
        line: usize,
        col: usize,
        len: usize,
    },
    Numeric {
        offset: i32,
        line: usize,
        col: usize,
        len: usize,
    },
}

#[derive(Debug, Clone)]
enum PendingInstr {
    Concrete(PendulumInstr),
    Bnez { rs: usize, target: PendingTarget },
    ComeFrom { rs: usize, target: PendingTarget },
}

/// Parses and validates a Pendulum reversible assembly source string into a [`PendulumProgram`].
///
/// Enforces bijectivity invariants (`rd != rs` for `ADD`/`SUB`/`XOR`/`SWAP`, valid `R0..R3`,
/// non-zero modular branch offsets, and `1..=16` instruction capacity for the 4-bit `PC`).
///
/// # Errors
/// Returns [`PendulumAsmError`] with exact 1-based `(line, col, len)` on syntax, label, or
/// reversibility errors.
pub fn assemble_pendulum(source: &str) -> Result<PendulumProgram, PendulumAsmError> {
    let mut initial_regs = [0u8, 1u8, 0u8, 0u8];
    let mut initial_mem = [0u8; 4];
    let mut labels_map: HashMap<String, usize> = HashMap::new();
    let mut labels_vec: Vec<(String, usize)> = Vec::new();
    let mut pending: Vec<(usize, PendingInstr)> = Vec::new();

    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_no = line_idx + 1;
        let code = strip_comment(raw_line);
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut rest_offset = leading_ws_len(code);
        let mut rest = &code[rest_offset..];

        // Handle optional `.init R0=...` and `.mem M0=...` directives.
        if rest.starts_with('.') {
            parse_directive(
                rest,
                line_no,
                rest_offset + 1,
                &mut initial_regs,
                &mut initial_mem,
            )?;
            continue;
        }

        // Peel any leading labels `foo:` (multiple labels or label + instruction on one line).
        while let Some(colon_pos) = find_label_colon(rest) {
            let label_raw = rest[..colon_pos].trim();
            if label_raw.is_empty() || !is_valid_label(label_raw) {
                return Err(PendulumAsmError::new(
                    line_no,
                    rest_offset + 1,
                    colon_pos.max(1),
                    format!("Invalid label '{label_raw}'"),
                ));
            }
            let key = label_raw.to_ascii_lowercase();
            let target_idx = pending.len();
            if labels_map.insert(key, target_idx).is_some() {
                return Err(PendulumAsmError::new(
                    line_no,
                    rest_offset + 1,
                    label_raw.len(),
                    format!("Duplicate label '{label_raw}'"),
                ));
            }
            labels_vec.push((label_raw.to_owned(), target_idx));
            let advance = colon_pos + 1;
            rest_offset += advance;
            rest = &code[rest_offset..];
            let ws = leading_ws_len(rest);
            rest_offset += ws;
            rest = &code[rest_offset..];
        }

        if rest.trim().is_empty() {
            continue;
        }

        let instr = parse_instruction_line(rest, line_no, rest_offset)?;
        pending.push((line_no, instr));
    }

    if pending.is_empty() {
        return Err(PendulumAsmError::new(
            1,
            1,
            1,
            "Program has no instructions (add at least one Pendulum opcode)",
        ));
    }
    if pending.len() > MAX_PENDULUM_PROGRAM_LEN {
        let overflow_line = pending[MAX_PENDULUM_PROGRAM_LEN].0;
        return Err(PendulumAsmError::new(
            overflow_line,
            1,
            1,
            format!(
                "Program has {} instructions; 4-bit PC supports at most {MAX_PENDULUM_PROGRAM_LEN}",
                pending.len()
            ),
        ));
    }

    let len = pending.len() as i32;
    let mut instructions = Vec::with_capacity(pending.len());
    let mut source_lines = Vec::with_capacity(pending.len());

    for (idx, (line_no, item)) in pending.into_iter().enumerate() {
        let here = idx as i32;
        let resolved = match item {
            PendingInstr::Concrete(i) => i,
            PendingInstr::Bnez { rs, target } => {
                let offset = resolve_branch_offset(&target, &labels_map, here, len, true)?;
                PendulumInstr::Bnez { rs, offset }
            }
            PendingInstr::ComeFrom { rs, target } => {
                let offset = resolve_branch_offset(&target, &labels_map, here, len, false)?;
                PendulumInstr::ComeFrom { rs, offset }
            }
        };
        instructions.push(resolved);
        source_lines.push(line_no);
    }

    Ok(PendulumProgram {
        instructions,
        source_lines,
        initial_regs,
        initial_mem,
        labels: labels_vec,
    })
}

fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b';'
            || bytes[i] == b'#'
            || (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
        {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn leading_ws_len(s: &str) -> usize {
    s.len() - s.trim_start().len()
}

fn find_label_colon(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' {
            return Some(i);
        }
        if b.is_ascii_whitespace() || b == b',' {
            return None;
        }
    }
    None
}

fn is_valid_label(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_directive(
    rest: &str,
    line_no: usize,
    col_start: usize,
    initial_regs: &mut [u8; 4],
    initial_mem: &mut [u8; 4],
) -> Result<(), PendulumAsmError> {
    let mut parts = rest.split_whitespace();
    let dir = parts.next().unwrap_or("");
    let is_init = dir.eq_ignore_ascii_case(".init");
    let is_mem = dir.eq_ignore_ascii_case(".mem");
    if !is_init && !is_mem {
        return Err(PendulumAsmError::new(
            line_no,
            col_start,
            dir.len().max(1),
            format!("Unknown directive '{dir}' (expected '.init R0=...' or '.mem M0=...')"),
        ));
    }
    let body = rest[dir.len()..].trim();
    if body.is_empty() {
        return Err(PendulumAsmError::new(
            line_no,
            col_start,
            dir.len(),
            if is_init {
                "Expected register assignments after '.init' (e.g. '.init R0=0, R1=1')"
            } else {
                "Expected SRAM word assignments after '.mem' (e.g. '.mem M0=3, M1=5, M2=2, M3=4')"
            },
        ));
    }
    for (pos_idx, assign) in body.split(',').enumerate() {
        let assign_trim = assign.trim();
        if assign_trim.is_empty() {
            continue;
        }
        let col = col_start + rest.find(assign_trim).unwrap_or(0);
        if is_init {
            let Some((lhs, rhs)) = assign_trim.split_once('=') else {
                return Err(PendulumAsmError::new(
                    line_no,
                    col,
                    assign_trim.len(),
                    format!("Expected 'Rn=value' in .init, got '{assign_trim}'"),
                ));
            };
            let reg = parse_register(lhs.trim(), line_no, col)?;
            let val = parse_u4_literal(rhs.trim(), line_no, col + lhs.len() + 1)?;
            initial_regs[reg] = val;
        } else if let Some((lhs, rhs)) = assign_trim.split_once('=') {
            let slot = parse_mem_slot(lhs.trim(), line_no, col)?;
            let val = parse_u4_literal(rhs.trim(), line_no, col + lhs.len() + 1)?;
            initial_mem[slot] = val;
        } else {
            if pos_idx >= 4 {
                return Err(PendulumAsmError::new(
                    line_no,
                    col,
                    assign_trim.len(),
                    "Too many positional words in '.mem' (at most 4 words M0..M3)",
                ));
            }
            let val = parse_u4_literal(assign_trim, line_no, col)?;
            initial_mem[pos_idx] = val;
        }
    }
    Ok(())
}

fn parse_mem_slot(tok: &str, line_no: usize, col: usize) -> Result<usize, PendulumAsmError> {
    let upper = tok.to_ascii_uppercase();
    match upper.as_str() {
        "M0" => Ok(0),
        "M1" => Ok(1),
        "M2" => Ok(2),
        "M3" => Ok(3),
        _ => Err(PendulumAsmError::new(
            line_no,
            col,
            tok.len().max(1),
            format!("Unknown SRAM word '{tok}' (expected M0, M1, M2, or M3)"),
        )),
    }
}

fn parse_mem_operand(tok: &str, line_no: usize, col: usize) -> Result<usize, PendulumAsmError> {
    let trimmed = tok.trim();
    let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Err(PendulumAsmError::new(
            line_no,
            col,
            trimmed.len().max(1),
            format!("Expected memory address operand '[Ra]' (e.g. '[R2]'), got '{trimmed}'"),
        ));
    };
    parse_register(inner.trim(), line_no, col + 1)
}

fn parse_register(tok: &str, line_no: usize, col: usize) -> Result<usize, PendulumAsmError> {
    let upper = tok.to_ascii_uppercase();
    match upper.as_str() {
        "R0" => Ok(0),
        "R1" => Ok(1),
        "R2" => Ok(2),
        "R3" => Ok(3),
        _ => Err(PendulumAsmError::new(
            line_no,
            col,
            tok.len().max(1),
            format!("Unknown register '{tok}' (expected R0, R1, R2, or R3)"),
        )),
    }
}

fn parse_u4_literal(tok: &str, line_no: usize, col: usize) -> Result<u8, PendulumAsmError> {
    let parsed = parse_int_literal(tok).ok_or_else(|| {
        PendulumAsmError::new(
            line_no,
            col,
            tok.len().max(1),
            format!("Invalid 4-bit literal '{tok}' (expected 0..15, 0x0..0xF, or 0b0..0b1111)"),
        )
    })?;
    if !(0..=15).contains(&parsed) {
        return Err(PendulumAsmError::new(
            line_no,
            col,
            tok.len().max(1),
            format!("Value '{tok}' out of 4-bit range (0..=15)"),
        ));
    }
    Ok(parsed as u8)
}

fn parse_int_literal(tok: &str) -> Option<i32> {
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

fn split_operands(args: &str, base_col: usize) -> Vec<(&str, usize)> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for part in args.split(',') {
        let trimmed = part.trim();
        let lead = leading_ws_len(part);
        if !trimmed.is_empty() {
            out.push((trimmed, base_col + offset + lead));
        }
        offset += part.len() + 1;
    }
    out
}

fn parse_instruction_line(
    rest: &str,
    line_no: usize,
    rest_offset: usize,
) -> Result<PendingInstr, PendulumAsmError> {
    let opcode_end = rest
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(rest.len());
    let opcode_raw = &rest[..opcode_end];
    let opcode_col = rest_offset + 1;
    let opcode = opcode_raw.to_ascii_uppercase();

    let after_op = &rest[opcode_end..];
    let args_ws = leading_ws_len(after_op);
    let args_str = &after_op[args_ws..];
    let args_col = rest_offset + opcode_end + args_ws + 1;
    let ops = split_operands(args_str, args_col);

    match opcode.as_str() {
        "NOP" => {
            if !ops.is_empty() {
                return Err(PendulumAsmError::new(
                    line_no,
                    ops[0].1,
                    ops[0].0.len(),
                    "NOP takes no operands",
                ));
            }
            Ok(PendingInstr::Concrete(PendulumInstr::Nop))
        }
        "ROTL" | "ROTR" => {
            if ops.len() != 1 {
                return Err(PendulumAsmError::new(
                    line_no,
                    opcode_col,
                    opcode_raw.len(),
                    format!("{opcode} requires 1 operand: '{opcode} Rd'"),
                ));
            }
            let rd = parse_register(ops[0].0, line_no, ops[0].1)?;
            let instr = if opcode == "ROTL" {
                PendulumInstr::Rotl { rd }
            } else {
                PendulumInstr::Rotr { rd }
            };
            Ok(PendingInstr::Concrete(instr))
        }
        "ADD" | "SUB" | "XOR" | "SWAP" => {
            if ops.len() != 2 {
                return Err(PendulumAsmError::new(
                    line_no,
                    opcode_col,
                    opcode_raw.len(),
                    format!("{opcode} requires 2 operands: '{opcode} Rd, Rs'"),
                ));
            }
            let rd = parse_register(ops[0].0, line_no, ops[0].1)?;
            let rs = parse_register(ops[1].0, line_no, ops[1].1)?;
            if rd == rs {
                return Err(PendulumAsmError::new(
                    line_no,
                    ops[1].1,
                    ops[1].0.len(),
                    format!(
                        "{opcode} R{rd}, R{rs} is not bijective (destination and source registers must differ)"
                    ),
                ));
            }
            let instr = match opcode.as_str() {
                "ADD" => PendulumInstr::Add { rd, rs },
                "SUB" => PendulumInstr::Sub { rd, rs },
                "XOR" => PendulumInstr::Xor { rd, rs },
                _ => PendulumInstr::Swap { rd, rs },
            };
            Ok(PendingInstr::Concrete(instr))
        }
        "EXCH" | "XORL" => {
            if ops.len() != 2 {
                return Err(PendulumAsmError::new(
                    line_no,
                    opcode_col,
                    opcode_raw.len(),
                    format!("{opcode} requires 2 operands: '{opcode} Rd, [Ra]'"),
                ));
            }
            let rd = parse_register(ops[0].0, line_no, ops[0].1)?;
            let ra = parse_mem_operand(ops[1].0, line_no, ops[1].1)?;
            if rd == ra {
                return Err(PendulumAsmError::new(
                    line_no,
                    ops[1].1,
                    ops[1].0.len(),
                    format!(
                        "{opcode} R{rd}, [R{ra}] is not bijective (data and address registers must differ)"
                    ),
                ));
            }
            let instr = if opcode == "EXCH" {
                PendulumInstr::Exch { rd, ra }
            } else {
                PendulumInstr::XorLoad { rd, ra }
            };
            Ok(PendingInstr::Concrete(instr))
        }
        "BNEZ" | "COMEFROM" => {
            if ops.len() != 2 {
                return Err(PendulumAsmError::new(
                    line_no,
                    opcode_col,
                    opcode_raw.len(),
                    format!("{opcode} requires 2 operands: '{opcode} Rs, label_or_offset'"),
                ));
            }
            let rs = parse_register(ops[0].0, line_no, ops[0].1)?;
            let target_tok = ops[1].0;
            let target_col = ops[1].1;
            let target = if let Some(num) = parse_int_literal(target_tok) {
                PendingTarget::Numeric {
                    offset: num,
                    line: line_no,
                    col: target_col,
                    len: target_tok.len(),
                }
            } else if is_valid_label(target_tok) {
                PendingTarget::Label {
                    name: target_tok.to_owned(),
                    line: line_no,
                    col: target_col,
                    len: target_tok.len(),
                }
            } else {
                return Err(PendulumAsmError::new(
                    line_no,
                    target_col,
                    target_tok.len(),
                    format!("Expected label or integer offset, got '{target_tok}'"),
                ));
            };
            if opcode == "BNEZ" {
                Ok(PendingInstr::Bnez { rs, target })
            } else {
                Ok(PendingInstr::ComeFrom { rs, target })
            }
        }
        _ => Err(PendulumAsmError::new(
            line_no,
            opcode_col,
            opcode_raw.len(),
            format!(
                "Unknown opcode '{opcode_raw}' (expected ADD, SUB, XOR, ROTL, ROTR, SWAP, BNEZ, COMEFROM, or NOP)"
            ),
        )),
    }
}

fn resolve_branch_offset(
    target: &PendingTarget,
    labels: &HashMap<String, usize>,
    here: i32,
    program_len: i32,
    is_bnez: bool,
) -> Result<u8, PendulumAsmError> {
    match target {
        PendingTarget::Label {
            name,
            line,
            col,
            len,
        } => {
            let key = name.to_ascii_lowercase();
            let Some(&label_idx) = labels.get(&key) else {
                return Err(PendulumAsmError::new(
                    *line,
                    *col,
                    *len,
                    format!("Undefined label '{name}'"),
                ));
            };
            let target_pc = (label_idx as i32) % program_len;
            let raw_delta = if is_bnez {
                target_pc - here
            } else {
                here - target_pc
            };
            let offset = raw_delta.rem_euclid(program_len);
            if offset == 0 {
                return Err(PendulumAsmError::new(
                    *line,
                    *col,
                    *len,
                    "Branch offset resolves to 0 (cannot branch to the same instruction)",
                ));
            }
            Ok((offset & 0xF) as u8)
        }
        PendingTarget::Numeric {
            offset,
            line,
            col,
            len,
        } => {
            let wrapped = offset.rem_euclid(program_len);
            if wrapped == 0 || *offset == 0 || *offset > 15 || *offset < -15 {
                return Err(PendulumAsmError::new(
                    *line,
                    *col,
                    *len,
                    format!(
                        "Branch offset {offset} must be non-zero and fit in 4 bits (1..{})",
                        program_len.min(15)
                    ),
                ));
            }
            Ok((wrapped & 0xF) as u8)
        }
    }
}

// =============================================================================
// Universal 4-Register Programmable Pendulum 2-Tier 3D Mirror Core (`rev_risc4_prog`)
// =============================================================================

/// Decoded one-hot mechanical control signals driving the programmable 4-register Pendulum core
/// for a single bijective instruction cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PendulumCoreControl {
    /// Route `R1 <-> R0` so `R1` occupies active slot 0.
    pub sel_rd1: bool,
    /// Route `R2 <-> R0` so `R2` occupies active slot 0.
    pub sel_rd2: bool,
    /// Route `R3 <-> R0` so `R3` occupies active slot 0.
    pub sel_rd3: bool,
    /// Route `R2 <-> R1` so the source register occupies active slot 1.
    pub sel_rs2: bool,
    /// Route `R3 <-> R1` so the source register occupies active slot 1.
    pub sel_rs3: bool,
    /// Enable Cuccaro modular arithmetic (`ADD` or `SUB`).
    pub en_arith: bool,
    /// Complement target around Cuccaro so arithmetic computes `SUB` (`(R0 - R1) mod 16`).
    pub en_sub: bool,
    /// Enable bitwise `XOR` (`R0 <- R0 ^ R1`).
    pub en_xor: bool,
    /// Enable 1-bit circular rotate left (`ROTL`).
    pub en_rotl: bool,
    /// Enable 1-bit circular rotate right (`ROTR`).
    pub en_rotr: bool,
    /// Enable conservative Fredkin register swap (`SWAP`).
    pub en_swap: bool,
    /// Enable reversible branch offset XOR (`BNEZ` / `COMEFROM`: if `R0 != 0`, `BR ^= imm`).
    pub en_br: bool,
    /// Enable bijective SRAM memory exchange (`EXCH Rd, [Ra]`).
    pub en_exch: bool,
    /// Enable bijective SRAM XOR-load (`XORL Rd, [Ra]`).
    pub en_xorl: bool,
    /// 4-bit branch offset immediate (`0..=15`).
    pub imm: u8,
}

impl PendulumCoreControl {
    /// Decodes a [`PendulumInstr`] into exact routing and execution control bits.
    #[must_use]
    pub const fn decode(instr: PendulumInstr) -> Self {
        let mut c = Self {
            sel_rd1: false,
            sel_rd2: false,
            sel_rd3: false,
            sel_rs2: false,
            sel_rs3: false,
            en_arith: false,
            en_sub: false,
            en_xor: false,
            en_rotl: false,
            en_rotr: false,
            en_swap: false,
            en_br: false,
            en_exch: false,
            en_xorl: false,
            imm: 0,
        };
        match instr {
            PendulumInstr::Add { rd, rs } => {
                c.set_binary_routing(rd, rs);
                c.en_arith = true;
            }
            PendulumInstr::Sub { rd, rs } => {
                c.set_binary_routing(rd, rs);
                c.en_arith = true;
                c.en_sub = true;
            }
            PendulumInstr::Xor { rd, rs } => {
                c.set_binary_routing(rd, rs);
                c.en_xor = true;
            }
            PendulumInstr::Swap { rd, rs } => {
                c.set_binary_routing(rd, rs);
                c.en_swap = true;
            }
            PendulumInstr::Rotl { rd } => {
                c.set_unary_routing(rd);
                c.en_rotl = true;
            }
            PendulumInstr::Rotr { rd } => {
                c.set_unary_routing(rd);
                c.en_rotr = true;
            }
            PendulumInstr::Bnez { rs, offset } | PendulumInstr::ComeFrom { rs, offset } => {
                c.set_unary_routing(rs);
                c.en_br = true;
                c.imm = offset & 0xF;
            }
            PendulumInstr::Exch { rd, ra } => {
                c.set_binary_routing(rd, ra);
                c.en_exch = true;
            }
            PendulumInstr::XorLoad { rd, ra } => {
                c.set_binary_routing(rd, ra);
                c.en_xorl = true;
            }
            PendulumInstr::Nop => {}
        }
        c
    }

    const fn set_unary_routing(&mut self, rd: usize) {
        match rd & 3 {
            1 => self.sel_rd1 = true,
            2 => self.sel_rd2 = true,
            3 => self.sel_rd3 = true,
            _ => {}
        }
    }

    const fn set_binary_routing(&mut self, rd: usize, rs: usize) {
        let rd4 = rd & 3;
        let rs4 = rs & 3;
        self.set_unary_routing(rd4);
        // After swapping slot 0 <-> slot rd4, if rs was originally 0 it moved to slot rd4.
        let rs_slot = if rs4 == 0 { rd4 } else { rs4 };
        match rs_slot {
            2 => self.sel_rs2 = true,
            3 => self.sel_rs3 = true,
            _ => {}
        }
    }

    /// Applies both architectural register state `(R0..R3, BR)` and decoded instruction controls
    /// onto a [`MirrorLayout`]'s initial input rail specification.
    pub fn apply_to_layout(&self, layout: &mut MirrorLayout, state: &PendulumState) {
        for (r_idx, &reg_val) in state.regs.iter().enumerate() {
            for bit in 0..4 {
                layout.set_input_in_spec(&format!("r{r_idx}_{bit}"), ((reg_val >> bit) & 1) == 1);
            }
        }
        for bit in 0..4 {
            layout.set_input_in_spec(&format!("br_{bit}"), ((state.br >> bit) & 1) == 1);
            layout.set_input_in_spec(&format!("imm_{bit}"), ((self.imm >> bit) & 1) == 1);
        }
        layout.set_input_in_spec("sel_rd1", self.sel_rd1);
        layout.set_input_in_spec("sel_rd2", self.sel_rd2);
        layout.set_input_in_spec("sel_rd3", self.sel_rd3);
        layout.set_input_in_spec("sel_rs2", self.sel_rs2);
        layout.set_input_in_spec("sel_rs3", self.sel_rs3);
        layout.set_input_in_spec("en_arith", self.en_arith);
        layout.set_input_in_spec("en_sub", self.en_sub);
        layout.set_input_in_spec("en_xor", self.en_xor);
        layout.set_input_in_spec("en_rotl", self.en_rotl);
        layout.set_input_in_spec("en_rotr", self.en_rotr);
        layout.set_input_in_spec("en_swap", self.en_swap);
        layout.set_input_in_spec("en_br", self.en_br);
    }
}

impl fmt::Display for PendulumCoreControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "rd=({},{},{}) rs=({},{}) arith={} sub={} xor={} rotl={} rotr={} swap={} br={} imm={}",
            u8::from(self.sel_rd1),
            u8::from(self.sel_rd2),
            u8::from(self.sel_rd3),
            u8::from(self.sel_rs2),
            u8::from(self.sel_rs3),
            u8::from(self.en_arith),
            u8::from(self.en_sub),
            u8::from(self.en_xor),
            u8::from(self.en_rotl),
            u8::from(self.en_rotr),
            u8::from(self.en_swap),
            u8::from(self.en_br),
            self.imm,
        )
    }
}

/// Builds a program-specialized 2-Tier 3D Mirror reversible Pendulum core containing every
/// register route and functional unit (plus its exact inverse for `DIR = -1`) required by
/// `program`, eliminating unused hardware units for compact layout and fast simulation.
#[must_use]
pub fn build_pendulum_program_core_rev(program: &PendulumProgram) -> RevNetlist {
    let mut use_r2 = false;
    let mut use_r3 = false;
    let mut use_arith = false;
    let mut use_xor = false;
    let mut use_rot = false;
    let mut use_swap = false;
    let mut use_br = false;

    for &instr in &program.instructions {
        let mut touch = |r: usize| match r & 3 {
            2 => use_r2 = true,
            3 => use_r3 = true,
            _ => {}
        };
        match instr {
            PendulumInstr::Add { rd, rs } | PendulumInstr::Sub { rd, rs } => {
                touch(rd);
                touch(rs);
                use_arith = true;
            }
            PendulumInstr::Xor { rd, rs } => {
                touch(rd);
                touch(rs);
                use_xor = true;
            }
            PendulumInstr::Rotl { rd } | PendulumInstr::Rotr { rd } => {
                touch(rd);
                use_rot = true;
            }
            PendulumInstr::Swap { rd, rs } => {
                touch(rd);
                touch(rs);
                use_swap = true;
            }
            PendulumInstr::Bnez { rs, .. } | PendulumInstr::ComeFrom { rs, .. } => {
                touch(rs);
                use_br = true;
            }
            PendulumInstr::Exch { rd, ra } | PendulumInstr::XorLoad { rd, ra } => {
                touch(rd);
                touch(ra);
            }
            PendulumInstr::Nop => {}
        }
    }

    build_pendulum_core_with_units(
        "rev_risc4_prog",
        use_r2,
        use_r3,
        use_arith,
        use_xor,
        use_rot,
        use_swap,
        use_br,
    )
}

/// Builds the universal **4-Register Programmable Pendulum Core (`rev_risc4_prog`)** as a strictly
/// zero-garbage [`RevNetlist`] executing all 9 Pendulum opcodes (`ADD`, `SUB`, `XOR`, `ROTL`,
/// `ROTR`, `SWAP`, `BNEZ`, `COMEFROM`, `NOP`) across `R0..R3` and `BR`.
///
/// Every one of the 9 scratchpad ancillas (`cin`, `r1_eff[0..3]`, `z_lo`, `z_hi`, `is_zero`,
/// `br_fire`) is algebraically guaranteed to return to `0` for all $2^{36}$ input vectors.
#[must_use]
pub fn build_pendulum_programmable_core_rev() -> RevNetlist {
    build_pendulum_core_with_units("rev_risc4_prog", true, true, true, true, true, true, true)
}

#[allow(clippy::too_many_arguments)]
fn build_pendulum_core_with_units(
    name: &str,
    use_r2: bool,
    use_r3: bool,
    use_arith: bool,
    use_xor: bool,
    use_rot: bool,
    use_swap: bool,
    use_br: bool,
) -> RevNetlist {
    let mut wires: Vec<WireSpec> = Vec::with_capacity(45);
    let mut reg_wires = [[0usize; 4]; 4];
    for (r_idx, reg_slot) in reg_wires.iter_mut().enumerate() {
        for (bit, w_slot) in reg_slot.iter_mut().enumerate() {
            *w_slot = wires.len();
            wires.push(WireSpec {
                name: format!("r{r_idx}_{bit}"),
                role: WireRole::InputOutput,
                initial_value: r_idx == 1 && bit == 0,
            });
        }
    }
    let mut br = [0usize; 4];
    for (bit, slot) in br.iter_mut().enumerate() {
        *slot = wires.len();
        wires.push(WireSpec {
            name: format!("br_{bit}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }

    let mut add_input = |wname: &str| -> usize {
        let idx = wires.len();
        wires.push(WireSpec {
            name: wname.to_owned(),
            role: WireRole::Input,
            initial_value: false,
        });
        idx
    };
    let sel_rd1 = add_input("sel_rd1");
    let sel_rd2 = add_input("sel_rd2");
    let sel_rd3 = add_input("sel_rd3");
    let sel_rs2 = add_input("sel_rs2");
    let sel_rs3 = add_input("sel_rs3");
    let en_arith = add_input("en_arith");
    let en_sub = add_input("en_sub");
    let en_xor = add_input("en_xor");
    let en_rotl = add_input("en_rotl");
    let en_rotr = add_input("en_rotr");
    let en_swap = add_input("en_swap");
    let en_br = add_input("en_br");
    let mut imm = [0usize; 4];
    for (bit, slot) in imm.iter_mut().enumerate() {
        *slot = add_input(&format!("imm_{bit}"));
    }

    let mut add_ancilla = |wname: &str| -> usize {
        let idx = wires.len();
        wires.push(WireSpec {
            name: wname.to_owned(),
            role: WireRole::Ancilla,
            initial_value: false,
        });
        idx
    };
    let cin = if use_arith {
        Some(add_ancilla("cin"))
    } else {
        None
    };
    let r1_eff = if use_arith {
        Some([
            add_ancilla("r1_eff_0"),
            add_ancilla("r1_eff_1"),
            add_ancilla("r1_eff_2"),
            add_ancilla("r1_eff_3"),
        ])
    } else {
        None
    };
    let br_anc = if use_br {
        Some((
            add_ancilla("z_lo"),
            add_ancilla("z_hi"),
            add_ancilla("is_zero"),
            add_ancilla("br_fire"),
        ))
    } else {
        None
    };

    let r0 = reg_wires[0];
    let r1 = reg_wires[1];
    let r2 = reg_wires[2];
    let r3 = reg_wires[3];

    let mut gates: Vec<RevGate> = Vec::with_capacity(128);

    // --- Tier 0: Fredkin Register Routing + Gated Cuccaro MAJ ---
    for i in 0..4 {
        gates.push(RevGate::Fredkin {
            control: sel_rd1,
            a: r0[i],
            b: r1[i],
        });
    }
    if use_r2 {
        for i in 0..4 {
            gates.push(RevGate::Fredkin {
                control: sel_rd2,
                a: r0[i],
                b: r2[i],
            });
        }
    }
    if use_r3 {
        for i in 0..4 {
            gates.push(RevGate::Fredkin {
                control: sel_rd3,
                a: r0[i],
                b: r3[i],
            });
        }
    }
    if use_r2 {
        for i in 0..4 {
            gates.push(RevGate::Fredkin {
                control: sel_rs2,
                a: r1[i],
                b: r2[i],
            });
        }
    }
    if use_r3 {
        for i in 0..4 {
            gates.push(RevGate::Fredkin {
                control: sel_rs3,
                a: r1[i],
                b: r3[i],
            });
        }
    }

    if let (Some(cin), Some(r1_eff)) = (cin, r1_eff) {
        for i in 0..4 {
            gates.push(RevGate::Toffoli {
                control_a: en_arith,
                control_b: r1[i],
                target: r1_eff[i],
            });
        }
        for &r0i in &r0 {
            gates.push(RevGate::Cnot {
                control: en_sub,
                target: r0i,
            });
        }
        for i in 0..4 {
            let c_in_i = if i == 0 { cin } else { r1_eff[i - 1] };
            gates.push(RevGate::Cnot {
                control: r1_eff[i],
                target: r0[i],
            });
            gates.push(RevGate::Cnot {
                control: r1_eff[i],
                target: c_in_i,
            });
            gates.push(RevGate::Toffoli {
                control_a: c_in_i,
                control_b: r0[i],
                target: r1_eff[i],
            });
        }
    }

    let split_index = gates.len();

    // --- Tier 1: Mirror Cuccaro UMA + Logic/Rotate/Swap/Branch + Un-Route ---
    if let (Some(cin), Some(r1_eff)) = (cin, r1_eff) {
        for i in (0..4).rev() {
            let c_in_i = if i == 0 { cin } else { r1_eff[i - 1] };
            gates.push(RevGate::Toffoli {
                control_a: c_in_i,
                control_b: r0[i],
                target: r1_eff[i],
            });
            gates.push(RevGate::Cnot {
                control: r1_eff[i],
                target: c_in_i,
            });
            gates.push(RevGate::Cnot {
                control: c_in_i,
                target: r0[i],
            });
        }
        for &r0i in &r0 {
            gates.push(RevGate::Cnot {
                control: en_sub,
                target: r0i,
            });
        }
        for i in (0..4).rev() {
            gates.push(RevGate::Toffoli {
                control_a: en_arith,
                control_b: r1[i],
                target: r1_eff[i],
            });
        }
    }

    if use_xor {
        for i in 0..4 {
            gates.push(RevGate::Toffoli {
                control_a: en_xor,
                control_b: r1[i],
                target: r0[i],
            });
        }
    }

    if use_rot {
        gates.push(RevGate::Fredkin {
            control: en_rotl,
            a: r0[3],
            b: r0[2],
        });
        gates.push(RevGate::Fredkin {
            control: en_rotl,
            a: r0[2],
            b: r0[1],
        });
        gates.push(RevGate::Fredkin {
            control: en_rotl,
            a: r0[1],
            b: r0[0],
        });
        gates.push(RevGate::Fredkin {
            control: en_rotr,
            a: r0[1],
            b: r0[0],
        });
        gates.push(RevGate::Fredkin {
            control: en_rotr,
            a: r0[2],
            b: r0[1],
        });
        gates.push(RevGate::Fredkin {
            control: en_rotr,
            a: r0[3],
            b: r0[2],
        });
    }

    if use_swap {
        for i in 0..4 {
            gates.push(RevGate::Fredkin {
                control: en_swap,
                a: r0[i],
                b: r1[i],
            });
        }
    }

    if let Some((z_lo, z_hi, is_zero, br_fire)) = br_anc {
        for &r0i in &r0 {
            gates.push(RevGate::Not { target: r0i });
        }
        gates.push(RevGate::Toffoli {
            control_a: r0[0],
            control_b: r0[1],
            target: z_lo,
        });
        gates.push(RevGate::Toffoli {
            control_a: r0[2],
            control_b: r0[3],
            target: z_hi,
        });
        gates.push(RevGate::Toffoli {
            control_a: z_lo,
            control_b: z_hi,
            target: is_zero,
        });
        gates.push(RevGate::Not { target: is_zero });
        gates.push(RevGate::Toffoli {
            control_a: en_br,
            control_b: is_zero,
            target: br_fire,
        });
        for i in 0..4 {
            gates.push(RevGate::Toffoli {
                control_a: br_fire,
                control_b: imm[i],
                target: br[i],
            });
        }
        gates.push(RevGate::Toffoli {
            control_a: en_br,
            control_b: is_zero,
            target: br_fire,
        });
        gates.push(RevGate::Not { target: is_zero });
        gates.push(RevGate::Toffoli {
            control_a: z_lo,
            control_b: z_hi,
            target: is_zero,
        });
        gates.push(RevGate::Toffoli {
            control_a: r0[2],
            control_b: r0[3],
            target: z_hi,
        });
        gates.push(RevGate::Toffoli {
            control_a: r0[0],
            control_b: r0[1],
            target: z_lo,
        });
        for &r0i in &r0 {
            gates.push(RevGate::Not { target: r0i });
        }
    }

    if use_r3 {
        for i in (0..4).rev() {
            gates.push(RevGate::Fredkin {
                control: sel_rs3,
                a: r1[i],
                b: r3[i],
            });
        }
    }
    if use_r2 {
        for i in (0..4).rev() {
            gates.push(RevGate::Fredkin {
                control: sel_rs2,
                a: r1[i],
                b: r2[i],
            });
        }
    }
    if use_r3 {
        for i in (0..4).rev() {
            gates.push(RevGate::Fredkin {
                control: sel_rd3,
                a: r0[i],
                b: r3[i],
            });
        }
    }
    if use_r2 {
        for i in (0..4).rev() {
            gates.push(RevGate::Fredkin {
                control: sel_rd2,
                a: r0[i],
                b: r2[i],
            });
        }
    }
    for i in (0..4).rev() {
        gates.push(RevGate::Fredkin {
            control: sel_rd1,
            a: r0[i],
            b: r1[i],
        });
    }

    RevNetlist {
        name: name.to_owned(),
        wires,
        gates,
        split_index,
    }
}

/// Synthesizes a program-specialized 2-Tier 3D Mirror Pendulum core for `program` onto `PDK-0`
/// or `PDK-1`, retaining only the functional units and register routes exercised by `program`.
///
/// # Errors
/// Returns [`RevSynthError`] only if internal lowering fails.
pub fn synthesize_pendulum_program_core(
    program: &PendulumProgram,
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_pendulum_program_core_rev(program);
    let graph = lower_rev_netlist(&rev)?;
    let options = match pdk {
        SequentialPdk::Pdk0Linear => MirrorPnrOptions::retractile_pdk0(period_reduced),
        SequentialPdk::Pdk1Rotary => MirrorPnrOptions::retractile_pdk1(period_reduced),
    };
    Ok(place_and_route_mirror(
        &graph,
        Pdk0Rules::for_material(material),
        options,
    ))
}

/// Synthesizes the universal 4-register programmable Pendulum core (`rev_risc4_prog`) onto a
/// 2-Tier 3D Mirror fabric (`PDK-0` linear or `PDK-1` Merkle rotary 4-bar linkages).
///
/// # Errors
/// Returns [`RevSynthError`] only if internal lowering fails.
pub fn synthesize_pendulum_programmable_core(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_pendulum_programmable_core_rev();
    let graph = lower_rev_netlist(&rev)?;
    let options = match pdk {
        SequentialPdk::Pdk0Linear => MirrorPnrOptions::retractile_pdk0(period_reduced),
        SequentialPdk::Pdk1Rotary => MirrorPnrOptions::retractile_pdk1(period_reduced),
    };
    Ok(place_and_route_mirror(
        &graph,
        Pdk0Rules::for_material(material),
        options,
    ))
}

/// Executes ONE complete physical 3D retractile cycle of a custom [`PendulumProgram`] step on the
/// 2-Tier 3D Mirror programmable core inside [`SimWorld`], returning
/// `(next_state, max_ancilla_hold_q, max_end_q)`.
///
/// # Errors
/// Returns an error string if the program is empty, `SimWorld` creation fails, or any output
/// dual-rail pair is indeterminate at the 180° hold point.
pub fn run_pendulum_program_physical_step(
    layout: &MirrorLayout,
    program: &PendulumProgram,
    state: &PendulumState,
    seed: u64,
) -> Result<(PendulumState, f64, f64), String> {
    let Some((exec_pc, eff_instr)) = program.next_effective_instr(state) else {
        return Err("Pendulum program has no instructions".to_owned());
    };
    let len = program.instructions.len() as i32;
    let ctrl = PendulumCoreControl::decode(eff_instr);

    let mut step_layout = layout.clone();
    ctrl.apply_to_layout(&mut step_layout, state);

    let mut world = SimWorld::new(step_layout.spec.clone(), seed)
        .map_err(|e| format!("SimWorld build failed: {e}"))?;
    world.set_trace_recording(0, 1);

    let period = step_layout.spec.clock.period_reduced;
    let half_steps = (0.50 * period / world.dt_reduced()).round() as u64;
    world.step_n(half_steps);

    let mut next_regs = [0u8; 4];
    for (r_idx, reg_out) in next_regs.iter_mut().enumerate() {
        for bit in 0..4 {
            let v = step_layout
                .read_output(&world, &format!("r{r_idx}_{bit}"))
                .ok_or_else(|| format!("indeterminate r{r_idx}_{bit}"))?;
            if v {
                *reg_out |= 1 << bit;
            }
        }
    }
    let mut next_br = 0u8;
    for bit in 0..4 {
        let v = step_layout
            .read_output(&world, &format!("br_{bit}"))
            .ok_or_else(|| format!("indeterminate br_{bit}"))?;
        if v {
            next_br |= 1 << bit;
        }
    }
    let max_anc_hold = step_layout.max_ancilla_pos_q(&world);

    world.step_n(half_steps);
    let max_end_q = step_layout.max_non_input_q(&world);

    let next_pc = if state.dir >= 0 {
        let stride = if next_br == 0 { 1 } else { i32::from(next_br) };
        (i32::from(state.pc) + stride).rem_euclid(len) as u8
    } else {
        exec_pc as u8
    };

    Ok((
        PendulumState {
            regs: next_regs,
            mem: state.mem,
            pc: next_pc,
            br: next_br,
            dir: state.dir,
        },
        max_anc_hold,
        max_end_q,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::run_reversible_drc;

    #[test]
    fn all_starter_pendulum_templates_assemble_and_reverse_to_exact_initial_state() {
        for tpl in PENDULUM_TEMPLATES {
            let prog = assemble_pendulum(tpl.source)
                .unwrap_or_else(|e| panic!("template '{}' failed to assemble: {e}", tpl.name));
            let initial = prog.initial_state();
            let mut st = initial;
            let steps = 20;
            for _ in 0..steps {
                st.step_arch(&prog.instructions);
            }
            assert_ne!(
                (st.regs, st.pc, st.br),
                (initial.regs, initial.pc, initial.br),
                "template '{}' did not change state after {steps} steps",
                tpl.name
            );
            st.flip_direction();
            for _ in 0..steps {
                st.step_arch(&prog.instructions);
            }
            assert_eq!(
                (st.regs, st.pc, st.br),
                (initial.regs, initial.pc, initial.br),
                "template '{}' failed exact reverse un-execution back to reset",
                tpl.name
            );
        }
    }

    #[test]
    fn assembler_rejects_non_bijective_and_invalid_programs_with_line_diagnostics() {
        let err = assemble_pendulum("ADD R1, R1").unwrap_err();
        assert_eq!(err.line, 1);
        assert!(err.message.contains("not bijective"));

        let err = assemble_pendulum("BNEZ R0, missing_lbl").unwrap_err();
        assert_eq!(err.line, 1);
        assert!(err.message.contains("Undefined label"));

        let err = assemble_pendulum(".init R0=16\nNOP").unwrap_err();
        assert_eq!(err.line, 1);
        assert!(err.message.contains("out of 4-bit range"));

        let err = assemble_pendulum("self_lbl:\nBNEZ R1, self_lbl").unwrap_err();
        assert_eq!(err.line, 2);
        assert!(err.message.contains("resolves to 0"));
    }

    #[test]
    fn programmable_pendulum_core_verifies_every_opcode_and_uncomputes_all_ancillas() {
        let rev = build_pendulum_programmable_core_rev();
        assert!(rev.validate().is_ok());
        assert!(
            rev.verify_ancillas_uncomputed(),
            "programmable Pendulum core failed algebraic ancilla uncomputation"
        );

        let all_ops = [
            PendulumInstr::Add { rd: 0, rs: 1 },
            PendulumInstr::Add { rd: 3, rs: 0 },
            PendulumInstr::Sub { rd: 2, rs: 3 },
            PendulumInstr::Sub { rd: 1, rs: 0 },
            PendulumInstr::Xor { rd: 2, rs: 1 },
            PendulumInstr::Rotl { rd: 3 },
            PendulumInstr::Rotr { rd: 3 },
            PendulumInstr::Swap { rd: 0, rs: 2 },
            PendulumInstr::Swap { rd: 1, rs: 3 },
            PendulumInstr::Bnez { rs: 2, offset: 5 },
            PendulumInstr::ComeFrom { rs: 2, offset: 5 },
            PendulumInstr::Bnez { rs: 0, offset: 3 },
            PendulumInstr::Nop,
        ];

        let test_regs = [0u8, 5u8, 11u8, 9u8];
        let test_br = 3u8;

        for instr in all_ops {
            let ctrl = PendulumCoreControl::decode(instr);
            let mut inputs = Vec::with_capacity(36);
            for &rv in &test_regs {
                for bit in 0..4 {
                    inputs.push(((rv >> bit) & 1) == 1);
                }
            }
            for bit in 0..4 {
                inputs.push(((test_br >> bit) & 1) == 1);
            }
            inputs.extend_from_slice(&[
                ctrl.sel_rd1,
                ctrl.sel_rd2,
                ctrl.sel_rd3,
                ctrl.sel_rs2,
                ctrl.sel_rs3,
                ctrl.en_arith,
                ctrl.en_sub,
                ctrl.en_xor,
                ctrl.en_rotl,
                ctrl.en_rotr,
                ctrl.en_swap,
                ctrl.en_br,
            ]);
            for bit in 0..4 {
                inputs.push(((ctrl.imm >> bit) & 1) == 1);
            }

            let out = rev.eval_inputs(&inputs);
            // All 9 ancillas (wires 36..45) must return to false!
            for (anc_idx, &v) in out.iter().enumerate().skip(36) {
                assert!(!v, "ancilla #{anc_idx} dirty for {instr:?}");
            }

            // Compare against architectural PendulumState!
            let mut expected = PendulumState {
                regs: test_regs,
                mem: [0; 4],
                pc: 0,
                br: test_br,
                dir: 1,
            };
            expected.step_arch(&[instr]);

            let mut got_regs = [0u8; 4];
            for r in 0..4 {
                for bit in 0..4 {
                    if out[r * 4 + bit] {
                        got_regs[r] |= 1 << bit;
                    }
                }
            }
            let mut got_br = 0u8;
            for bit in 0..4 {
                if out[16 + bit] {
                    got_br |= 1 << bit;
                }
            }
            assert_eq!(
                (got_regs, got_br),
                (expected.regs, expected.br),
                "programmable Pendulum core mismatch for {instr:?}"
            );
        }
    }

    #[test]
    fn p1_gate_custom_pendulum_program_executes_physically_forward_and_reverse_to_reset() {
        // Multi-instruction custom program using XOR, ROTL, ADD, SWAP, BNEZ, COMEFROM!
        let src = "\
            .init R0=1, R1=2, R2=0, R3=1\n\
            XOR R2, R0\n\
            branch_src:\n\
            BNEZ R3, landing\n\
            NOP\n\
            landing:\n\
            COMEFROM R3, branch_src\n\
            SWAP R0, R1\n";
        let prog = assemble_pendulum(src).unwrap();

        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period = 1800.0;
        let layout = synthesize_pendulum_program_core(
            &prog,
            MaterialPreset::DiamondNm,
            period,
            SequentialPdk::Pdk1Rotary,
        )
        .unwrap();

        let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
        assert!(
            issues.is_empty(),
            "programmable Pendulum core failed reversible DRC: {issues:#?}"
        );

        let initial = prog.initial_state();
        let mut phys_st = initial;
        let mut arch_st = initial;
        let steps = 4usize;

        for step in 0..steps {
            arch_st.step_arch(&prog.instructions);
            let (next_st, anc_hold, end_q) =
                run_pendulum_program_physical_step(&layout, &prog, &phys_st, 500 + step as u64)
                    .unwrap();
            assert_eq!(
                next_st, arch_st,
                "physical forward step #{step} diverged from architectural Pendulum model"
            );
            assert!(
                anc_hold < 0.05 && end_q < 0.05,
                "forward step #{step} ancilla/reset residual too high (anc={anc_hold:.4}, end={end_q:.4})"
            );
            phys_st = next_st;
        }
        assert_ne!((phys_st.regs, phys_st.pc), (initial.regs, initial.pc));

        // Flip direction DIR = -1 and physically un-execute 4 steps back to exact initial state!
        phys_st.flip_direction();
        arch_st.flip_direction();
        for step in 0..steps {
            arch_st.step_arch(&prog.instructions);
            let (next_st, anc_hold, end_q) =
                run_pendulum_program_physical_step(&layout, &prog, &phys_st, 600 + step as u64)
                    .unwrap();
            assert_eq!(
                next_st, arch_st,
                "physical reverse step #{step} diverged from architectural Pendulum model"
            );
            assert!(
                anc_hold < 0.05 && end_q < 0.05,
                "reverse step #{step} ancilla/reset residual too high (anc={anc_hold:.4}, end={end_q:.4})"
            );
            phys_st = next_st;
        }

        assert_eq!(
            (phys_st.regs, phys_st.pc, phys_st.br),
            (initial.regs, initial.pc, initial.br),
            "physical reverse execution failed to recover exact initial (R0..R3, PC, BR)"
        );
    }
}
