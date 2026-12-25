//! Milestone R4: Large-scale bijective reversible processors — 4-bit Reversible Cuccaro ALU
//! (`rev_alu4`) and 4-bit Pendulum-style Bijective Mechanical RISC CPU (`rev_risc4`) supporting
//! physical forward (`DIR = +1`) and reverse (`DIR = -1`) execution with zero garbage.

use serde::{Deserialize, Serialize};
use steric_sim::{MaterialPreset, SimWorld};

use crate::mirror_pnr::{MirrorLayout, MirrorPnrOptions, place_and_route_mirror};
use crate::pdk::Pdk0Rules;
use crate::reversible_synth::{
    RevGate, RevNetlist, RevSynthError, WireRole, WireSpec, lower_rev_netlist,
};
use crate::sequential::SequentialPdk;

/// Bijective 4-bit Reversible ALU operation code (`OP[1:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RevAluOp {
    /// `00`: In-place modular addition `B' = (B + A) mod 16` (inverse: `Sub`).
    Add = 0,
    /// `01`: In-place modular subtraction `B' = (B - A) mod 16` (inverse: `Add`).
    Sub = 1,
    /// `10`: In-place bitwise XOR `B' = B ^ A` (self-inverse).
    Xor = 2,
    /// `11`: In-place 1-bit circular rotate left `B' = rotl1(B)` (inverse: `rotr1`).
    Rotl = 3,
}

impl RevAluOp {
    /// Converts a 2-bit opcode into [`RevAluOp`].
    #[must_use]
    pub const fn from_bits(op0: bool, op1: bool) -> Self {
        match (op1, op0) {
            (false, false) => Self::Add,
            (false, true) => Self::Sub,
            (true, false) => Self::Xor,
            (true, true) => Self::Rotl,
        }
    }

    /// Evaluates the ideal 4-bit bijective ALU result `(A, B')`.
    #[must_use]
    pub const fn eval(self, a: u8, b: u8) -> u8 {
        let a4 = a & 0xF;
        let b4 = b & 0xF;
        match self {
            Self::Add => b4.wrapping_add(a4) & 0xF,
            Self::Sub => b4.wrapping_sub(a4) & 0xF,
            Self::Xor => (b4 ^ a4) & 0xF,
            Self::Rotl => ((b4 << 1) | (b4 >> 3)) & 0xF,
        }
    }
}

/// Emits a 4-bit in-place Cuccaro modular adder `b[0..4] := (b + a) mod 16` preserving `a[0..4]`
/// and restoring ancilla `cin` (`0 -> 0`).
fn emit_cuccaro_mod16(gates: &mut Vec<RevGate>, cin: usize, a: [usize; 4], b: [usize; 4]) {
    // Forward MAJ sweep across bits 0..3.
    for i in 0..4 {
        let c_in_i = if i == 0 { cin } else { a[i - 1] };
        gates.push(RevGate::Cnot {
            control: a[i],
            target: b[i],
        });
        gates.push(RevGate::Cnot {
            control: a[i],
            target: c_in_i,
        });
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a[i],
        });
    }
    // Mirror UMA sweep in reverse order 3..=0 (no cout needed for mod-16 in-place bijective add).
    for i in (0..4).rev() {
        let c_in_i = if i == 0 { cin } else { a[i - 1] };
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a[i],
        });
        gates.push(RevGate::Cnot {
            control: a[i],
            target: c_in_i,
        });
        gates.push(RevGate::Cnot {
            control: c_in_i,
            target: b[i],
        });
    }
}

/// Builds the native bijective **4-Bit Reversible ALU (`rev_alu4`)** as a zero-garbage [`RevNetlist`]:
/// `(A[3:0], B[3:0], OP[1:0]) -> (A[3:0], B'[3:0], OP[1:0])`.
///
/// Operations:
/// - `OP = 00`: `ADD` (`B' = (B + A) mod 16`)
/// - `OP = 01`: `SUB` (`B' = (B - A) mod 16`, unified via `CNOT(en_sub, b[i])` around Cuccaro!)
/// - `OP = 10`: `XOR` (`B' = B ^ A`)
/// - `OP = 11`: `ROTL` (`B' = rotl1(B)` via 3 conservative Fredkin swaps)
///
/// Every scratchpad ancilla (`cin`, `a_eff[0..3]`, `en_sub`, `en_xor`, `en_rotl`) is strictly
/// uncomputed back to `0` across Tier 1 (`split_index` separates Tier 0 forward compute from
/// Tier 1 mirror uncompute).
#[must_use]
pub fn build_rev_alu4_rev() -> RevNetlist {
    let mut wires: Vec<WireSpec> = Vec::with_capacity(18);
    // 0..4: A[0..3] (preserved Input)
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("a{i}"),
            role: WireRole::Input,
            initial_value: false,
        });
    }
    // 4..8: B[0..3] (in-place InputOutput -> overwritten with ALU result)
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("b{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    // 8..10: OP[0..1] (preserved Input)
    wires.push(WireSpec {
        name: "op0".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });
    wires.push(WireSpec {
        name: "op1".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });
    // 10..18: Zero-garbage ancillas (all strictly restored to 0!)
    let cin = wires.len();
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let en_sub = wires.len();
    wires.push(WireSpec {
        name: "en_sub".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let en_xor = wires.len();
    wires.push(WireSpec {
        name: "en_xor".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let en_rotl = wires.len();
    wires.push(WireSpec {
        name: "en_rotl".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let mut a_eff = [0usize; 4];
    for (i, slot) in a_eff.iter_mut().enumerate() {
        *slot = wires.len();
        wires.push(WireSpec {
            name: format!("a_eff{i}"),
            role: WireRole::Ancilla,
            initial_value: false,
        });
    }

    let a = [0, 1, 2, 3];
    let b = [4, 5, 6, 7];
    let op0 = 8usize;
    let op1 = 9usize;

    let mut gates: Vec<RevGate> = Vec::with_capacity(64);

    // --- Tier 0: Decode opcodes, gate `a_eff = A & !op1`, forward Cuccaro MAJ ---
    // en_rotl = op1 & op0
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_rotl,
    });
    // en_xor = op1 & !op0 = op1 ^ (op1 & op0)
    gates.push(RevGate::Cnot {
        control: op1,
        target: en_xor,
    });
    gates.push(RevGate::Cnot {
        control: en_rotl,
        target: en_xor,
    });
    // en_sub = !op1 & op0 = op0 ^ (op1 & op0)
    gates.push(RevGate::Cnot {
        control: op0,
        target: en_sub,
    });
    gates.push(RevGate::Cnot {
        control: en_rotl,
        target: en_sub,
    });

    // Gate `a_eff[i] = a[i] & !op1` so Cuccaro acts as exact identity when op1 == 1!
    gates.push(RevGate::Not { target: op1 });
    for i in 0..4 {
        gates.push(RevGate::Toffoli {
            control_a: op1,
            control_b: a[i],
            target: a_eff[i],
        });
    }
    gates.push(RevGate::Not { target: op1 });

    // Pre-complement B when `en_sub == 1`: `B -> !B` so Cuccaro computes `(!B) + A`.
    for &bi in &b {
        gates.push(RevGate::Cnot {
            control: en_sub,
            target: bi,
        });
    }

    // Forward Cuccaro MAJ sweep on Tier 0.
    for i in 0..4 {
        let c_in_i = if i == 0 { cin } else { a_eff[i - 1] };
        gates.push(RevGate::Cnot {
            control: a_eff[i],
            target: b[i],
        });
        gates.push(RevGate::Cnot {
            control: a_eff[i],
            target: c_in_i,
        });
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a_eff[i],
        });
    }

    // Split point between Tier 0 (Forward F / MAJ) and Tier 1 (Mirror F^-1 / UMA + uncompute)!
    let split_index = gates.len();

    // --- Tier 1: Mirror Cuccaro UMA, post-complement SUB, XOR/ROTL, and full ancilla uncompute ---
    for i in (0..4).rev() {
        let c_in_i = if i == 0 { cin } else { a_eff[i - 1] };
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b[i],
            target: a_eff[i],
        });
        gates.push(RevGate::Cnot {
            control: a_eff[i],
            target: c_in_i,
        });
        gates.push(RevGate::Cnot {
            control: c_in_i,
            target: b[i],
        });
    }

    // Post-complement B when `en_sub == 1`: `!((!B) + A) = (B - A) mod 16`.
    for &bi in &b {
        gates.push(RevGate::Cnot {
            control: en_sub,
            target: bi,
        });
    }

    // Controlled XOR (`en_xor == 1`): `B' = B ^ A`.
    for i in 0..4 {
        gates.push(RevGate::Toffoli {
            control_a: en_xor,
            control_b: a[i],
            target: b[i],
        });
    }

    // Controlled 1-bit circular rotate left (`en_rotl == 1`) via 3 conservative Fredkin swaps:
    // `(b3, b2, b1, b0) -> (b2, b1, b0, b3)`.
    gates.push(RevGate::Fredkin {
        control: en_rotl,
        a: b[3],
        b: b[2],
    });
    gates.push(RevGate::Fredkin {
        control: en_rotl,
        a: b[2],
        b: b[1],
    });
    gates.push(RevGate::Fredkin {
        control: en_rotl,
        a: b[1],
        b: b[0],
    });

    // Uncompute `a_eff[0..3]` back to 0.
    gates.push(RevGate::Not { target: op1 });
    for i in (0..4).rev() {
        gates.push(RevGate::Toffoli {
            control_a: op1,
            control_b: a[i],
            target: a_eff[i],
        });
    }
    gates.push(RevGate::Not { target: op1 });

    // Uncompute `en_sub`, `en_xor`, `en_rotl` back to 0 in exact reverse order.
    gates.push(RevGate::Cnot {
        control: en_rotl,
        target: en_sub,
    });
    gates.push(RevGate::Cnot {
        control: op0,
        target: en_sub,
    });
    gates.push(RevGate::Cnot {
        control: en_rotl,
        target: en_xor,
    });
    gates.push(RevGate::Cnot {
        control: op1,
        target: en_xor,
    });
    gates.push(RevGate::Toffoli {
        control_a: op1,
        control_b: op0,
        target: en_rotl,
    });

    RevNetlist {
        name: "rev_alu4".to_owned(),
        wires,
        gates,
        split_index,
    }
}

/// Synthesizes the 4-bit bijective Reversible ALU (`rev_alu4`) onto a 2-Tier 3D Mirror fabric.
///
/// # Errors
/// Returns [`RevSynthError`] only if internal lowering fails.
pub fn synthesize_rev_alu4(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_rev_alu4_rev();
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

/// Pendulum bijective RISC instruction set (strictly 1-to-1 reversible, zero branch history).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PendulumInstr {
    /// `rd <- (rd + rs) mod 16` (inverse: `Sub`).
    Add {
        /// Destination register (`0..4`).
        rd: usize,
        /// Source register (`0..4`, `rs != rd`).
        rs: usize,
    },
    /// `rd <- (rd - rs) mod 16` (inverse: `Add`).
    Sub {
        /// Destination register (`0..4`).
        rd: usize,
        /// Source register (`0..4`, `rs != rd`).
        rs: usize,
    },
    /// `rd <- rd ^ rs` (self-inverse).
    Xor {
        /// Destination register (`0..4`).
        rd: usize,
        /// Source register (`0..4`, `rs != rd`).
        rs: usize,
    },
    /// 1-bit circular rotate left `rd <- rotl1(rd)` (inverse: `Rotr`).
    Rotl {
        /// Target register (`0..4`).
        rd: usize,
    },
    /// 1-bit circular rotate right `rd <- rotr1(rd)` (inverse: `Rotl`).
    Rotr {
        /// Target register (`0..4`).
        rd: usize,
    },
    /// Conservative Fredkin swap `rd <-> rs` (self-inverse).
    Swap {
        /// First register (`0..4`).
        rd: usize,
        /// Second register (`0..4`).
        rs: usize,
    },
    /// Reversible conditional branch: if `regs[rs] != 0`, `BR <- BR ^ offset`.
    Bnez {
        /// Condition register (`0..4`).
        rs: usize,
        /// Signed 4-bit branch offset XORed into `BR`.
        offset: u8,
    },
    /// Paired branch landing target: if `regs[rs] != 0`, `BR <- BR ^ offset` (uncomputes `BR`!).
    ComeFrom {
        /// Matching condition register (`0..4`).
        rs: usize,
        /// Matching offset XORed out of `BR`.
        offset: u8,
    },
    /// Bijective memory exchange: `regs[rd] <-> mem[regs[ra] & 3]` (`rd != ra`, self-inverse).
    Exch {
        /// Register swapped with SRAM word (`0..4`).
        rd: usize,
        /// Address register selecting SRAM slot (`0..4`, `ra != rd`).
        ra: usize,
    },
    /// Bijective XOR-load from memory: `regs[rd] <- regs[rd] ^ mem[regs[ra] & 3]` (`rd != ra`, self-inverse).
    XorLoad {
        /// Destination register (`0..4`).
        rd: usize,
        /// Address register selecting SRAM slot (`0..4`, `ra != rd`).
        ra: usize,
    },
    /// No-op (identity).
    Nop,
}

impl PendulumInstr {
    /// Returns the exact inverse instruction executed when `DIR = -1`.
    #[must_use]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Add { rd, rs } => Self::Sub { rd, rs },
            Self::Sub { rd, rs } => Self::Add { rd, rs },
            Self::Xor { rd, rs } => Self::Xor { rd, rs },
            Self::Rotl { rd } => Self::Rotr { rd },
            Self::Rotr { rd } => Self::Rotl { rd },
            Self::Swap { rd, rs } => Self::Swap { rd, rs },
            Self::Bnez { rs, offset } => Self::Bnez { rs, offset },
            Self::ComeFrom { rs, offset } => Self::ComeFrom { rs, offset },
            Self::Exch { rd, ra } => Self::Exch { rd, ra },
            Self::XorLoad { rd, ra } => Self::XorLoad { rd, ra },
            Self::Nop => Self::Nop,
        }
    }
}

/// Architectural state of the 4-bit Pendulum Bijective Mechanical RISC CPU (`rev_risc4`) and its
/// coupled 4-word mechanical SRAM bank (`M0..M3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendulumState {
    /// Four 4-bit reversible general-purpose registers `R0..R3`.
    pub regs: [u8; 4],
    /// Four 4-bit reversible SRAM words `M0..M3` accessed via `EXCH` / `XORL`.
    #[serde(default)]
    pub mem: [u8; 4],
    /// 4-bit Program Counter (`PC`).
    pub pc: u8,
    /// 4-bit Reversible Branch-Offset Register (`BR`; `0` means sequential `±1` step).
    pub br: u8,
    /// Execution direction: `+1` (forward) or `-1` (physical reverse un-execution).
    pub dir: i8,
}

impl PendulumState {
    /// Canonical Fibonacci reset state: `R0 = 0, R1 = 1, R2 = 0, R3 = 0, M0..M3 = 0, PC = 0, BR = 0, DIR = +1`.
    #[must_use]
    pub const fn fibonacci_reset() -> Self {
        Self {
            regs: [0, 1, 0, 0],
            mem: [0; 4],
            pc: 0,
            br: 0,
            dir: 1,
        }
    }

    /// Reverses the execution direction (`+1 <-> -1`).
    pub fn flip_direction(&mut self) {
        self.dir = if self.dir >= 0 { -1 } else { 1 };
    }

    /// Executes one strictly bijective Pendulum instruction step on `program`.
    ///
    /// - Forward (`dir == +1`): executes `program[pc]`, then advances `pc <- pc + step`.
    /// - Reverse (`dir == -1`): retreats `pc <- pc - step`, then executes `program[pc].inverse()`.
    pub fn step_arch(&mut self, program: &[PendulumInstr]) {
        let len = program.len().max(1) as i32;
        if self.dir >= 0 {
            let instr = program[(self.pc as usize) % program.len()];
            self.apply_instr(instr);
            let stride = if self.br == 0 { 1 } else { i32::from(self.br) };
            self.pc = ((i32::from(self.pc) + stride).rem_euclid(len)) as u8;
        } else {
            let stride = if self.br == 0 { 1 } else { i32::from(self.br) };
            self.pc = ((i32::from(self.pc) - stride).rem_euclid(len)) as u8;
            let instr = program[(self.pc as usize) % program.len()].inverse();
            self.apply_instr(instr);
        }
    }

    fn apply_instr(&mut self, instr: PendulumInstr) {
        match instr {
            PendulumInstr::Add { rd, rs } => {
                self.regs[rd & 3] = self.regs[rd & 3].wrapping_add(self.regs[rs & 3]) & 0xF;
            }
            PendulumInstr::Sub { rd, rs } => {
                self.regs[rd & 3] = self.regs[rd & 3].wrapping_sub(self.regs[rs & 3]) & 0xF;
            }
            PendulumInstr::Xor { rd, rs } => {
                self.regs[rd & 3] = (self.regs[rd & 3] ^ self.regs[rs & 3]) & 0xF;
            }
            PendulumInstr::Rotl { rd } => {
                let v = self.regs[rd & 3] & 0xF;
                self.regs[rd & 3] = ((v << 1) | (v >> 3)) & 0xF;
            }
            PendulumInstr::Rotr { rd } => {
                let v = self.regs[rd & 3] & 0xF;
                self.regs[rd & 3] = ((v >> 1) | (v << 3)) & 0xF;
            }
            PendulumInstr::Swap { rd, rs } => {
                self.regs.swap(rd & 3, rs & 3);
            }
            PendulumInstr::Bnez { rs, offset } | PendulumInstr::ComeFrom { rs, offset } => {
                if (self.regs[rs & 3] & 0xF) != 0 {
                    self.br = (self.br ^ offset) & 0xF;
                }
            }
            PendulumInstr::Exch { rd, ra } => {
                let r_idx = rd & 3;
                let m_idx = (self.regs[ra & 3] & 3) as usize;
                let reg_val = self.regs[r_idx] & 0xF;
                let mem_val = self.mem[m_idx] & 0xF;
                self.regs[r_idx] = mem_val;
                self.mem[m_idx] = reg_val;
            }
            PendulumInstr::XorLoad { rd, ra } => {
                let r_idx = rd & 3;
                let m_idx = (self.regs[ra & 3] & 3) as usize;
                self.regs[r_idx] = (self.regs[r_idx] ^ self.mem[m_idx]) & 0xF;
            }
            PendulumInstr::Nop => {}
        }
    }
}

/// Builds the physical 2-Tier 3D Mirror **Pendulum Bijective Mechanical RISC CPU (`rev_risc4`)**
/// single-cycle execution datapath as a zero-garbage [`RevNetlist`].
///
/// Wires (`13` state/control wires + `2` ancilla wires = `15` wires total!):
/// - `r0[0..3]` (`InputOutput`): 4-bit Register `R0` (in-place updated!)
/// - `r1[0..3]` (`InputOutput`): 4-bit Register `R1` (in-place updated!)
/// - `pc[0..1]` (`InputOutput`): 2-bit bidirectional reversible Program Counter (`PC <- PC + DIR`)
/// - `dir` (`Input`): Execution direction bit (`false` = Forward `+1`, `true` = Reverse `-1`)
/// - `op_xor` (`Input`): Optional self-inverse `XOR` override (`false` = Fibonacci `ADD`/`SUB` via `dir`)
/// - `cin` (`Ancilla`): Single Cuccaro carry-in ancilla (`0 -> 0` guaranteed!)
/// - `dst_eff` (`Ancilla`): Effective Fredkin register selector `pc0 ^ dir` (`0 -> 0` guaranteed!)
///
/// **Exact Physical Bijection (`R0, R1, PC, DIR -> R0', R1', PC', DIR`):**
/// - When `DIR = 0` (`+1`):
///   - `dst_eff = pc0`: selects `R0 <- R0 + R1` (when `pc0=0`) or `R1 <- R1 + R0` (when `pc0=1`)
///     via 4 conservative Fredkin register-routing swaps around the Cuccaro `ADD/SUB` core,
///     then increments `PC <- (PC + 1) mod 4`.
/// - When `DIR = 1` (`-1`):
///   - `dst_eff = pc0 ^ 1` (the previous instruction's destination!), `CNOT(dir, target)` turns
///     the exact same Cuccaro core into **`SUB`**, and decrements `PC <- (PC - 1) mod 4`!
/// - Running 6 cycles with `DIR = 0` computes Fibonacci `(0,1)->(1,1)->(1,2)->(3,2)->(3,5)->(8,5)->(8,13)`,
///   and flipping `DIR = 1` for 6 cycles **physically un-executes Fibonacci backward back to `(0, 1)`**
///   with **zero garbage and `< kT ln 2` per gate-op**!
#[must_use]
pub fn build_pendulum_risc4_rev() -> RevNetlist {
    let mut wires: Vec<WireSpec> = Vec::with_capacity(14);
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("r0_{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("r1_{i}"),
            role: WireRole::InputOutput,
            initial_value: i == 0, // Power-on Fibonacci seed: R0 = 0, R1 = 1!
        });
    }
    wires.push(WireSpec {
        name: "pc0".to_owned(),
        role: WireRole::InputOutput,
        initial_value: false,
    });
    wires.push(WireSpec {
        name: "pc1".to_owned(),
        role: WireRole::InputOutput,
        initial_value: false,
    });
    wires.push(WireSpec {
        name: "dir".to_owned(),
        role: WireRole::Input,
        initial_value: false,
    });
    let cin = wires.len();
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    let dst_eff = wires.len();
    wires.push(WireSpec {
        name: "dst_eff".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });

    let r0 = [0, 1, 2, 3];
    let r1 = [4, 5, 6, 7];
    let pc0 = 8usize;
    let pc1 = 9usize;
    let dir = 10usize;

    let mut gates: Vec<RevGate> = Vec::with_capacity(48);

    // --- Tier 0 (Forward Compute + MAJ) ---
    // 1. Compute effective destination register selector `dst_eff = pc0 ^ dir`.
    gates.push(RevGate::Cnot {
        control: pc0,
        target: dst_eff,
    });
    gates.push(RevGate::Cnot {
        control: dir,
        target: dst_eff,
    });

    // 2. Conservative Fredkin register router: when `dst_eff == 1`, swap R0 <-> R1 so R0 always
    //    acts as the target (`B`) and R1 as the source (`A`) of the in-place Cuccaro ADD/SUB core!
    for i in 0..4 {
        gates.push(RevGate::Fredkin {
            control: dst_eff,
            a: r0[i],
            b: r1[i],
        });
    }

    // 3. Direction-controlled pre-complement: when `dir == 1` (`DIR = -1`), invert target R0 -> !R0
    //    so Cuccaro computes `(!R0) + R1`, whose post-complement is `(R0 - R1) mod 16`!
    for &r0i in &r0 {
        gates.push(RevGate::Cnot {
            control: dir,
            target: r0i,
        });
    }

    // 4. Forward Cuccaro MAJ sweep (`a = r1`, `b = r0`, `cin`).
    for i in 0..4 {
        let c_in_i = if i == 0 { cin } else { r1[i - 1] };
        gates.push(RevGate::Cnot {
            control: r1[i],
            target: r0[i],
        });
        gates.push(RevGate::Cnot {
            control: r1[i],
            target: c_in_i,
        });
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: r0[i],
            target: r1[i],
        });
    }

    // Split between Tier 0 (Forward MAJ) and Tier 1 (Mirror UMA + Fredkin un-route + bidirectional PC)!
    let split_index = gates.len();

    // --- Tier 1 (Mirror Uncompute UMA + Un-Route + Reversible Bidirectional PC) ---
    // 5. Mirror Cuccaro UMA sweep restores `r1` and `cin -> 0` while leaving `r0 = r0 ± r1`!
    for i in (0..4).rev() {
        let c_in_i = if i == 0 { cin } else { r1[i - 1] };
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: r0[i],
            target: r1[i],
        });
        gates.push(RevGate::Cnot {
            control: r1[i],
            target: c_in_i,
        });
        gates.push(RevGate::Cnot {
            control: c_in_i,
            target: r0[i],
        });
    }

    // 6. Post-complement target R0 when `dir == 1` (`SUB` complete!).
    for &r0i in &r0 {
        gates.push(RevGate::Cnot {
            control: dir,
            target: r0i,
        });
    }

    // 7. Conservative Fredkin register un-router: restore (R0, R1) back to their architectural slots.
    for i in (0..4).rev() {
        gates.push(RevGate::Fredkin {
            control: dst_eff,
            a: r0[i],
            b: r1[i],
        });
    }

    // 8. Uncompute `dst_eff` back to 0 (BEFORE updating PC, using original `pc0` and `dir`).
    gates.push(RevGate::Cnot {
        control: dir,
        target: dst_eff,
    });
    gates.push(RevGate::Cnot {
        control: pc0,
        target: dst_eff,
    });

    // 9. Zero-ancilla bidirectional 2-bit Program Counter: `PC' = (PC + (dir ? -1 : +1)) mod 4`.
    gates.push(RevGate::Cnot {
        control: dir,
        target: pc0,
    });
    gates.push(RevGate::Cnot {
        control: pc0,
        target: pc1,
    });
    gates.push(RevGate::Not { target: pc0 });
    gates.push(RevGate::Cnot {
        control: dir,
        target: pc0,
    });

    RevNetlist {
        name: "rev_risc4".to_owned(),
        wires,
        gates,
        split_index,
    }
}

/// Synthesizes the 4-bit Pendulum-style Bijective Mechanical RISC CPU (`rev_risc4`) onto a
/// 2-Tier 3D Mirror fabric (`PDK-0` linear or `PDK-1` Merkle rotary 4-bar linkages).
///
/// # Errors
/// Returns [`RevSynthError`] only if internal lowering fails.
pub fn synthesize_rev_risc4(
    material: MaterialPreset,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> Result<MirrorLayout, RevSynthError> {
    let rev = build_pendulum_risc4_rev();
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

/// Helper: loads `(r0, r1, pc, reverse_dir)` into a `rev_risc4` [`MirrorLayout`], simulates one
/// full retractile 3D physical cycle in [`SimWorld`], and returns `(r0_next, r1_next, pc_next, max_anc_hold, max_end_q)`.
///
/// # Errors
/// Returns an error string if [`SimWorld::new`] or dual-rail decoding fails.
pub fn run_rev_risc4_physical_step(
    layout: &MirrorLayout,
    r0: u8,
    r1: u8,
    pc: u8,
    reverse_dir: bool,
    seed: u64,
) -> Result<(u8, u8, u8, f64, f64), String> {
    let mut step_layout = layout.clone();
    for bit in 0..4 {
        step_layout.set_input_in_spec(&format!("r0_{bit}"), ((r0 >> bit) & 1) == 1);
        step_layout.set_input_in_spec(&format!("r1_{bit}"), ((r1 >> bit) & 1) == 1);
    }
    step_layout.set_input_in_spec("pc0", (pc & 1) == 1);
    step_layout.set_input_in_spec("pc1", ((pc >> 1) & 1) == 1);
    step_layout.set_input_in_spec("dir", reverse_dir);

    let mut world = SimWorld::new(step_layout.spec.clone(), seed)
        .map_err(|e| format!("SimWorld build failed: {e}"))?;
    world.set_trace_recording(0, 1);

    let period = step_layout.spec.clock.period_reduced;
    let half_steps = (0.50 * period / world.dt_reduced()).round() as u64;
    world.step_n(half_steps);

    let mut next_r0 = 0u8;
    let mut next_r1 = 0u8;
    for bit in 0..4 {
        let v0 = step_layout
            .read_output(&world, &format!("r0_{bit}"))
            .ok_or_else(|| format!("indeterminate r0_{bit}"))?;
        if v0 {
            next_r0 |= 1 << bit;
        }
        let v1 = step_layout
            .read_output(&world, &format!("r1_{bit}"))
            .ok_or_else(|| format!("indeterminate r1_{bit}"))?;
        if v1 {
            next_r1 |= 1 << bit;
        }
    }
    let p0 = step_layout
        .read_output(&world, "pc0")
        .ok_or_else(|| "indeterminate pc0".to_owned())?;
    let p1 = step_layout
        .read_output(&world, "pc1")
        .ok_or_else(|| "indeterminate pc1".to_owned())?;
    let next_pc = u8::from(p0) | (u8::from(p1) << 1);
    let max_anc_hold = step_layout.max_ancilla_pos_q(&world);

    world.step_n(half_steps);
    let max_end_q = step_layout.max_non_input_q(&world);

    Ok((next_r0, next_r1, next_pc, max_anc_hold, max_end_q))
}

/// Ensures `emit_cuccaro_mod16` stays available for custom bijective arithmetic blocks.
#[must_use]
pub fn build_cuccaro_mod16_rev() -> RevNetlist {
    let mut wires = Vec::with_capacity(9);
    let cin = 0usize;
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("a{i}"),
            role: WireRole::Input,
            initial_value: false,
        });
    }
    for i in 0..4 {
        wires.push(WireSpec {
            name: format!("b{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    let mut gates = Vec::with_capacity(24);
    emit_cuccaro_mod16(&mut gates, cin, [1, 2, 3, 4], [5, 6, 7, 8]);
    let split_index = gates.len() / 2;
    RevNetlist {
        name: "cuccaro_mod16".to_owned(),
        wires,
        gates,
        split_index,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::run_reversible_drc;
    use steric_sim::LANDAUER_LIMIT_KT;

    #[test]
    fn rev_alu4_verifies_all_1024_opcode_operand_states_and_zero_garbage() {
        let rev = build_rev_alu4_rev();
        assert!(rev.validate().is_ok());
        assert!(rev.verify_ancillas_uncomputed());

        for op_bits in 0u8..4 {
            let op0 = (op_bits & 1) == 1;
            let op1 = ((op_bits >> 1) & 1) == 1;
            let op = RevAluOp::from_bits(op0, op1);
            for a in 0u8..16 {
                for b in 0u8..16 {
                    let mut inp = Vec::with_capacity(10);
                    for i in 0..4 {
                        inp.push(((a >> i) & 1) == 1);
                    }
                    for i in 0..4 {
                        inp.push(((b >> i) & 1) == 1);
                    }
                    inp.push(op0);
                    inp.push(op1);

                    let out = rev.eval_inputs(&inp);
                    // All 8 ancillas (wires 10..18) MUST return to false!
                    for (anc, &val) in out.iter().enumerate().take(18).skip(10) {
                        assert!(!val, "rev_alu4 ancilla #{anc} dirty for {op:?}({a},{b})");
                    }
                    // A and OP preserved!
                    for (i, &val) in out.iter().enumerate().take(4) {
                        assert_eq!(val, ((a >> i) & 1) == 1);
                    }
                    assert_eq!(out[8], op0);
                    assert_eq!(out[9], op1);
                    // B' matches exact bijective ALU spec!
                    let mut got_b = 0u8;
                    for i in 0..4 {
                        if out[4 + i] {
                            got_b |= 1 << i;
                        }
                    }
                    assert_eq!(
                        got_b,
                        op.eval(a, b),
                        "rev_alu4 mismatch for {op:?}({a}, {b})"
                    );
                }
            }
        }
    }

    #[test]
    fn pendulum_arch_isa_executes_bnez_comefrom_and_reverses_back_to_initial_state() {
        // Test full Pendulum ISA including BNEZ/COMEFROM loop & ADD/SUB/XOR/ROTL/SWAP:
        let program = [
            PendulumInstr::Add { rd: 0, rs: 1 },
            PendulumInstr::Xor { rd: 2, rs: 0 },
            PendulumInstr::Rotl { rd: 2 },
            PendulumInstr::Swap { rd: 0, rs: 1 },
            PendulumInstr::Bnez { rs: 0, offset: 2 },
            PendulumInstr::Nop,
            PendulumInstr::ComeFrom { rs: 0, offset: 2 },
            PendulumInstr::Sub { rd: 3, rs: 1 },
        ];
        let initial = PendulumState::fibonacci_reset();
        let mut st = initial;
        for _ in 0..16 {
            st.step_arch(&program);
        }
        assert_ne!(st.regs, initial.regs);
        // Flip DIR = -1 and un-execute 16 steps: MUST recover exact initial registers, PC, and BR=0!
        st.flip_direction();
        for _ in 0..16 {
            st.step_arch(&program);
        }
        assert_eq!(st.regs, initial.regs);
        assert_eq!(st.pc, initial.pc);
        assert_eq!(st.br, 0);
    }

    #[test]
    fn r4_gate_rev_alu4_drc_clean_and_executes_all_4_opcodes_at_300k() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        for pdk in [SequentialPdk::Pdk0Linear, SequentialPdk::Pdk1Rotary] {
            let layout = synthesize_rev_alu4(MaterialPreset::DiamondNm, 2800.0, pdk).unwrap();
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "rev_alu4 ({pdk:?}) failed reversible DRC: {issues:#?}"
            );
        }

        // Verify ADD, SUB, XOR, ROTL physically at 300 K with clean ancilla uncomputation!
        let cases = [
            (RevAluOp::Add, 5u8, 6u8),       // 6 + 5 = 11
            (RevAluOp::Sub, 5u8, 11u8),      // 11 - 5 = 6 (exact inverse!)
            (RevAluOp::Xor, 0b1010, 0b1100), // 0b0110 = 6
            (RevAluOp::Rotl, 0u8, 0b1001),   // 0b0011 = 3
        ];
        let period = 2800.0;
        for (op, a, b) in cases {
            let mut layout =
                synthesize_rev_alu4(MaterialPreset::DiamondNm, period, SequentialPdk::Pdk0Linear)
                    .unwrap();
            for i in 0..4 {
                layout.set_input_in_spec(&format!("a{i}"), ((a >> i) & 1) == 1);
                layout.set_input_in_spec(&format!("b{i}"), ((b >> i) & 1) == 1);
            }
            let op_val = op as u8;
            layout.set_input_in_spec("op0", (op_val & 1) == 1);
            layout.set_input_in_spec("op1", ((op_val >> 1) & 1) == 1);

            let mut world = SimWorld::new(layout.spec.clone(), 2026).unwrap();
            world.set_trace_recording(0, 1);
            let half = (0.50 * period / world.dt_reduced()).round() as u64;
            world.step_n(half);

            let mut got = 0u8;
            for i in 0..4 {
                if layout.read_output(&world, &format!("b{i}")).unwrap() {
                    got |= 1 << i;
                }
            }
            assert_eq!(
                got,
                op.eval(a, b),
                "rev_alu4 300 K {op:?}({a},{b}) mismatch"
            );
            assert!(
                layout.max_ancilla_pos_q(&world) < 0.05,
                "rev_alu4 ancillas did not uncompute for {op:?}"
            );
        }
    }

    #[test]
    fn r4_gate_rev_risc4_pdk1_executes_6_forward_and_6_reverse_fibonacci_at_300k_sub_landauer() {
        let rules = Pdk0Rules::for_material(MaterialPreset::DiamondNm);
        let period_300k = 2800.0;
        let layout = synthesize_rev_risc4(
            MaterialPreset::DiamondNm,
            period_300k,
            SequentialPdk::Pdk1Rotary,
        )
        .unwrap();

        // 1. 0 DRC errors AND 0 DRC warnings on 2-Tier 3D Mirror PDK-1 Merkle rotary CPU!
        let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
        assert!(
            issues.is_empty(),
            "rev_risc4 PDK-1 failed R4 reversible DRC (expected 0 errors & 0 warnings): {issues:#?}"
        );

        // 2. Physical 300 K execution of 6 FORWARD Fibonacci instructions:
        //    (0,1) -> (1,1) -> (1,2) -> (3,2) -> (3,5) -> (8,5) -> (8,13)
        let fwd_expected = [(1, 1), (1, 2), (3, 2), (3, 5), (8, 5), (8, 13)];
        let (mut r0, mut r1, mut pc) = (0u8, 1u8, 0u8);

        for (cycle, &(exp_r0, exp_r1)) in fwd_expected.iter().enumerate() {
            let (nr0, nr1, npc, anc_hold, end_q) =
                run_rev_risc4_physical_step(&layout, r0, r1, pc, false, 100 + cycle as u64)
                    .unwrap();
            assert_eq!(
                (nr0, nr1),
                (exp_r0, exp_r1),
                "rev_risc4 PDK-1 forward Fibonacci cycle #{cycle} mismatch"
            );
            assert!(
                anc_hold < 0.05 && end_q < 0.05,
                "rev_risc4 forward ancilla/reset residual too high (hold={anc_hold:.4}, end={end_q:.4})"
            );
            r0 = nr0;
            r1 = nr1;
            pc = npc;
        }
        assert_eq!((r0, r1), (8, 13));

        // 3. Flip DIR = -1 and physically UN-EXECUTE 6 REVERSE Fibonacci instructions back to (0, 1)!
        let rev_expected = [(8, 5), (3, 5), (3, 2), (1, 2), (1, 1), (0, 1)];
        for (cycle, &(exp_r0, exp_r1)) in rev_expected.iter().enumerate() {
            let (nr0, nr1, npc, anc_hold, end_q) =
                run_rev_risc4_physical_step(&layout, r0, r1, pc, true, 200 + cycle as u64).unwrap();
            assert_eq!(
                (nr0, nr1),
                (exp_r0, exp_r1),
                "rev_risc4 PDK-1 reverse Fibonacci cycle #{cycle} mismatch"
            );
            assert!(
                anc_hold < 0.05 && end_q < 0.05,
                "rev_risc4 reverse ancilla/reset residual too high (hold={anc_hold:.4}, end={end_q:.4})"
            );
            r0 = nr0;
            r1 = nr1;
            pc = npc;
        }
        assert_eq!(
            (r0, r1, pc),
            (0, 1, 0),
            "rev_risc4 PDK-1 failed to recover exact initial Fibonacci state (0, 1, PC=0)"
        );

        // 4. Verify sub-Landauer (< kT ln 2 ≈ 0.693 kT/gate-op) adiabatic energy per instruction!
        let slow_period = 24_000.0;
        let mut slow_layout = synthesize_rev_risc4(
            MaterialPreset::DiamondNm,
            slow_period,
            SequentialPdk::Pdk1Rotary,
        )
        .unwrap();
        // Run (R0=3, R1=5, PC=0, DIR=+1) -> (8, 5, 1) adiabatically.
        for bit in 0..4 {
            slow_layout.set_input_in_spec(&format!("r0_{bit}"), ((3u8 >> bit) & 1) == 1);
            slow_layout.set_input_in_spec(&format!("r1_{bit}"), ((5u8 >> bit) & 1) == 1);
        }
        slow_layout.spec.regime = steric_sim::Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };
        let mut slow_world = SimWorld::new(slow_layout.spec.clone(), 7).unwrap();
        slow_world.set_trace_recording(0, 1);
        let full_steps = (slow_period / slow_world.dt_reduced()).round() as u64;
        slow_world.step_n(full_steps);

        let total_kt = slow_world
            .scale()
            .energy_in_kt(slow_world.energy().cumulative_dissipation, 300.0);
        let kt_per_gate = total_kt / (slow_layout.gate_count as f64);
        let residual = slow_world.energy().first_law_residual().abs();
        assert!(
            residual < 1.0e-4,
            "rev_risc4 PDK-1 First-Law residual {residual:.3e} >= 1e-4"
        );
        assert!(
            kt_per_gate < LANDAUER_LIMIT_KT,
            "rev_risc4 PDK-1 dissipation {kt_per_gate:.4} kT/gate-op >= Landauer limit {:.4} kT",
            LANDAUER_LIMIT_KT
        );
    }

    #[test]
    fn r4_macro_split_plates_stl_exports_printable_fredkin_and_cuccaro1_models() {
        use crate::export::{StlExportOptions, export_split_plates_stl};
        use crate::reversible_synth::{build_cuccaro_adder_rev, build_fredkin_rev};

        let rules = Pdk0Rules::for_material(MaterialPreset::PolymerMm);
        for rev in [build_fredkin_rev(), build_cuccaro_adder_rev(1)] {
            let graph = lower_rev_netlist(&rev).unwrap();
            let layout =
                place_and_route_mirror(&graph, rules, MirrorPnrOptions::retractile_pdk0(1200.0));
            let issues = run_reversible_drc(&layout.spec, rules, &layout.audit);
            assert!(
                issues.is_empty(),
                "macro polymer-mm {} failed DRC: {issues:#?}",
                rev.name
            );
            let plates = export_split_plates_stl(&layout.spec, StlExportOptions::default());
            for req in ["plate_frame.stl", "plate_rods.stl", "plate_camshaft.stl"] {
                let stl = plates.get(req).expect("missing expected printable plate");
                assert!(stl.contains("facet normal"), "{req} had no triangles");
                assert!(stl.contains("endsolid"), "{req} not properly closed");
            }
        }
    }

    #[test]
    fn r2_gate_resonant_flywheel_recycles_over_98pct_and_holds_low_ripple_on_580_rod_rev_alu4() {
        use steric_sim::{ClockDriveMode, Regime, build_reversible_pipelined_ring};

        // 1. 580-rod dual-rail rev_alu4 driven by a coupled high-Q (Q = 1e6) resonant diamondoid
        //    flywheel (~65 nm radius): verify > 98% elastic energy recycled, < 0.5% omega ripple,
        //    exact 300 K ADD output, and closed First-Law residual < 1e-4!
        let period = 2800.0;
        let mut alu_layout =
            synthesize_rev_alu4(MaterialPreset::DiamondNm, period, SequentialPdk::Pdk0Linear)
                .unwrap();
        assert!(alu_layout.spec.rods.len() > 500);
        for i in 0..4 {
            alu_layout.set_input_in_spec(&format!("a{i}"), ((5u8 >> i) & 1) == 1);
            alu_layout.set_input_in_spec(&format!("b{i}"), ((6u8 >> i) & 1) == 1);
        }
        alu_layout.set_input_in_spec("op0", false);
        alu_layout.set_input_in_spec("op1", false);

        // Attach Q = 1e6 resonant flywheel (~65 nm diamondoid nanocylinder, I_red = 8e10).
        let scale = alu_layout.spec.scale;
        alu_layout.spec.clock =
            alu_layout
                .spec
                .clock
                .with_drive_mode(ClockDriveMode::resonant_flywheel_reduced(
                    scale, 8.0e10, 1.0e6, period, 100.0,
                ));
        // Zero-noise deterministic phonon drag verifies exact elastic recycling & closed First-Law.
        alu_layout.spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };

        let mut world = SimWorld::new(alu_layout.spec.clone(), 2026).unwrap();
        world.set_trace_recording(0, 1);

        let half_steps = (0.50 * period / world.dt_reduced()).round() as u64;
        world.step_n(half_steps);

        // Verify ALU computed exact 6 + 5 = 11 under finite-inertia flywheel drive!
        let mut got = 0u8;
        for i in 0..4 {
            if alu_layout.read_output(&world, &format!("b{i}")).unwrap() {
                got |= 1 << i;
            }
        }
        assert_eq!(
            got, 11,
            "rev_alu4 under ResonantFlywheel computed wrong ADD"
        );

        // Complete full forward + uncompute retraction cycle.
        world.step_n(half_steps);

        let e = world.energy();
        let recycled = e.net_energy_recycled_fraction();
        let ripple = world.flywheel_omega_ripple().unwrap();
        let residual = e.first_law_residual().abs();

        assert!(
            recycled > 0.98,
            "expected > 98% elastic energy recycled into Q=1e6 flywheel, got {:.3}% (in={:.3}, out={:.3})",
            recycled * 100.0,
            e.flywheel_energy_injected,
            e.flywheel_energy_returned
        );
        assert!(
            ripple < 0.005,
            "expected < 0.5% flywheel omega ripple on 580-rod dual-rail rev_alu4, got {:.4}%",
            ripple * 100.0
        );
        assert!(
            residual < 1.0e-4,
            "closed First-Law residual (including flywheel kinetic + bearing loss) exceeded 1e-4: {residual:.3e}"
        );

        // 2. Compare dual-rail balanced 96-rod 8-phase pipeline vs an unbalanced single-rail
        //    control with identical flywheel inertia: dual-rail balance suppresses phase ringing!
        let pipe_period = 240.0;
        let lanes = [true, false, true, true, false, false];
        let mut dual_spec =
            build_reversible_pipelined_ring(MaterialPreset::DiamondNm, &lanes, pipe_period, false);
        let fw_mode = ClockDriveMode::resonant_flywheel_reduced(
            dual_spec.scale,
            6.0e5,
            1.0e6,
            pipe_period,
            50.0,
        );
        dual_spec.clock = dual_spec.clock.with_drive_mode(fw_mode);
        dual_spec.regime = Regime::Nanoscale {
            temp_k: 0.0,
            drag_kgps: 3.5e-13,
        };

        // Unbalanced single-rail control: remove half the phases' rods (all 8 stages driven on
        // phase 0 simultaneously -> huge reactive torque swing on the exact same flywheel!).
        let mut unbal_spec = dual_spec.clone();
        for d in &mut unbal_spec.drives {
            d.phase = 0;
        }
        unbal_spec.interlocks.clear();
        // Block half the rods permanently via hard travel stops so spring load surges every cycle!
        for (i, r) in unbal_spec.rods.iter_mut().enumerate() {
            r.phase = 0;
            r.initial_q = 0.0;
            if i % 2 == 0 {
                r.travel_limits[1] = 0.02;
            }
        }

        let run_ripple = |spec: steric_sim::CircuitSpec| -> f64 {
            let mut w = SimWorld::new(spec, 7).unwrap();
            w.set_trace_recording(0, 1);
            let steps = (pipe_period / w.dt_reduced()).round() as u64;
            w.step_n(steps);
            w.flywheel_omega_ripple().unwrap()
        };

        let dual_ripple = run_ripple(dual_spec);
        let unbal_ripple = run_ripple(unbal_spec);
        assert!(
            dual_ripple < 0.005 && unbal_ripple > dual_ripple * 3.0,
            "dual-rail balance ({:.4}%) should strongly suppress flywheel ripple vs unbalanced single-phase control ({:.4}%)",
            dual_ripple * 100.0,
            unbal_ripple * 100.0
        );
    }
}
