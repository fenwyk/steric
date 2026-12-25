//! Reversible synthesis frontends: Automated Bennett Compute–Copy–Uncompute (`Yosys JSON` /
//! [`Netlist`] → [`RevNetlist`]) and native bijective gate IR ([`RevNetlist`] with
//! `CNOT`, `Toffoli`, `Fredkin`, `Peres`, `Swap` and `.real` RevLib parsing).
//!
//! Both frontends lower into a uniform dual-rail, pure-`BlockOnOne`, 2-tier reversible steric
//! graph ([`RevStericGraph`]) ready for 2-Tier 3D Mirror Place & Route ([`crate::mirror_pnr`]).

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::netlist::{LogicGateKind, Netlist, NetlistError};

/// Errors produced while parsing, validating, or lowering a reversible netlist.
#[derive(Debug, Error)]
pub enum RevSynthError {
    /// Underlying Boolean netlist error (e.g. cycle or undriven net).
    #[error("boolean netlist error: {0}")]
    Netlist(#[from] NetlistError),
    /// Malformed `.real` RevLib file.
    #[error("failed to parse .real file at line {line}: {message}")]
    RealParse {
        /// 1-based source line number.
        line: usize,
        /// Human-readable diagnostic.
        message: String,
    },
    /// Invalid gate wire index or duplicate wire operands.
    #[error("invalid reversible gate #{gate_index}: {message}")]
    InvalidGate {
        /// 0-based gate index.
        gate_index: usize,
        /// Explanation of the violation.
        message: String,
    },
    /// Sequential flip-flops are not directly accepted by combinational Bennett compilation.
    #[error(
        "combinational Bennett synthesis does not accept sequential flip-flops; lower combinational cones separately"
    )]
    SequentialNotSupported,
}

/// Role of a logical wire inside a [`RevNetlist`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WireRole {
    /// Primary input wire (held constant or preserved across the computation).
    Input,
    /// Primary output wire (initialized to `0`, XOR-copied from computed value).
    Output,
    /// In-place bijective wire carrying both an initial input and a final output (e.g. Cuccaro `b[i]`).
    InputOutput,
    /// Reversible scratchpad ancilla wire (initialized to `0` and uncomputed back to `0`).
    Ancilla,
}

/// Metadata for one logical wire in a [`RevNetlist`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireSpec {
    /// Human-readable wire name (e.g. `"a0"`, `"b0"`, `"cin"`, `"anc_0"`).
    pub name: String,
    /// Logical role of this wire.
    pub role: WireRole,
    /// Default initial Boolean value (`false` for ancillas and zeroed outputs).
    pub initial_value: bool,
}

/// Native bijective reversible gate primitive (explicit enum, zero dynamic dispatch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RevGate {
    /// Controlled-NOT: `(c, t) -> (c, t ^ c)`. Self-inverse.
    Cnot {
        /// Control wire index.
        control: usize,
        /// Target wire index.
        target: usize,
    },
    /// Doubly-controlled NOT (Toffoli / CCNOT): `(a, b, t) -> (a, b, t ^ (a & b))`. Self-inverse.
    Toffoli {
        /// First control wire index.
        control_a: usize,
        /// Second control wire index.
        control_b: usize,
        /// Target wire index.
        target: usize,
    },
    /// Controlled-SWAP (Fredkin / CSWAP): `(c, a, b) -> (c, c ? b : a, c ? a : b)`. Self-inverse.
    Fredkin {
        /// Control wire index.
        control: usize,
        /// First swapped wire index.
        a: usize,
        /// Second swapped wire index.
        b: usize,
    },
    /// Peres half-adder gate: `(a, b, c) -> (a, a ^ b, c ^ (a & b))`.
    Peres {
        /// Control wire index.
        a: usize,
        /// XOR target wire index.
        b: usize,
        /// AND-XOR target wire index.
        c: usize,
    },
    /// Inverse Peres gate: `(a, b, c) -> (a, a ^ b, c ^ (a & (a ^ b)))`.
    PeresInv {
        /// Control wire index.
        a: usize,
        /// XOR target wire index.
        b: usize,
        /// AND-XOR target wire index.
        c: usize,
    },
    /// Unconditional wire swap: `(a, b) -> (b, a)`. Self-inverse.
    Swap {
        /// First wire index.
        a: usize,
        /// Second wire index.
        b: usize,
    },
    /// Unconditional NOT (Pauli-X): `t -> !t`. Self-inverse.
    Not {
        /// Target wire index.
        target: usize,
    },
}

impl RevGate {
    /// Returns the exact mathematical inverse of this bijective gate.
    #[must_use]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Cnot { .. }
            | Self::Toffoli { .. }
            | Self::Fredkin { .. }
            | Self::Swap { .. }
            | Self::Not { .. } => self,
            Self::Peres { a, b, c } => Self::PeresInv { a, b, c },
            Self::PeresInv { a, b, c } => Self::Peres { a, b, c },
        }
    }

    /// Evaluates this gate in-place on a Boolean wire state vector.
    pub fn apply(self, state: &mut [bool]) {
        match self {
            Self::Not { target } => {
                if let Some(t) = state.get_mut(target) {
                    *t = !*t;
                }
            }
            Self::Cnot { control, target } => {
                let c = state.get(control).copied().unwrap_or(false);
                if let Some(t) = state.get_mut(target) {
                    *t ^= c;
                }
            }
            Self::Toffoli {
                control_a,
                control_b,
                target,
            } => {
                let ca = state.get(control_a).copied().unwrap_or(false);
                let cb = state.get(control_b).copied().unwrap_or(false);
                if let Some(t) = state.get_mut(target) {
                    *t ^= ca && cb;
                }
            }
            Self::Fredkin { control, a, b } => {
                let c = state.get(control).copied().unwrap_or(false);
                if c && a < state.len() && b < state.len() {
                    state.swap(a, b);
                }
            }
            Self::Peres { a, b, c } => {
                let va = state.get(a).copied().unwrap_or(false);
                let vb = state.get(b).copied().unwrap_or(false);
                if let Some(sb) = state.get_mut(b) {
                    *sb = va ^ vb;
                }
                if let Some(sc) = state.get_mut(c) {
                    *sc ^= va && vb;
                }
            }
            Self::PeresInv { a, b, c } => {
                let va = state.get(a).copied().unwrap_or(false);
                let vb_in = state.get(b).copied().unwrap_or(false);
                let vb_orig = va ^ vb_in;
                if let Some(sc) = state.get_mut(c) {
                    *sc ^= va && vb_orig;
                }
                if let Some(sb) = state.get_mut(b) {
                    *sb = vb_orig;
                }
            }
            Self::Swap { a, b } => {
                if a < state.len() && b < state.len() {
                    state.swap(a, b);
                }
            }
        }
    }

    /// Returns all wires touched by this gate (controls + targets).
    #[must_use]
    pub fn touched_wires(self) -> Vec<usize> {
        match self {
            Self::Not { target } => vec![target],
            Self::Cnot { control, target } => vec![control, target],
            Self::Toffoli {
                control_a,
                control_b,
                target,
            } => vec![control_a, control_b, target],
            Self::Fredkin { control, a, b } => vec![control, a, b],
            Self::Peres { a, b, c } | Self::PeresInv { a, b, c } => vec![a, b, c],
            Self::Swap { a, b } => vec![a, b],
        }
    }

    /// Returns the wires whose values are written (modified) by this gate.
    #[must_use]
    pub fn written_wires(self) -> Vec<usize> {
        match self {
            Self::Not { target } | Self::Cnot { target, .. } | Self::Toffoli { target, .. } => {
                vec![target]
            }
            Self::Fredkin { a, b, .. } | Self::Swap { a, b } => vec![a, b],
            Self::Peres { b, c, .. } | Self::PeresInv { b, c, .. } => vec![b, c],
        }
    }

    /// Validates that all wire indices are in bounds and distinct.
    fn validate(self, num_wires: usize, gate_index: usize) -> Result<(), RevSynthError> {
        let wires = self.touched_wires();
        for (i, &w) in wires.iter().enumerate() {
            if w >= num_wires {
                return Err(RevSynthError::InvalidGate {
                    gate_index,
                    message: format!("wire index {w} out of bounds (num_wires={num_wires})"),
                });
            }
            for &other in &wires[(i + 1)..] {
                if w == other {
                    return Err(RevSynthError::InvalidGate {
                        gate_index,
                        message: format!("duplicate operand wire {w} in {self:?}"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Complete bijective reversible circuit IR (`RevNetlist`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevNetlist {
    /// Circuit name.
    pub name: String,
    /// Ordered wire table (`0..wires.len()`).
    pub wires: Vec<WireSpec>,
    /// Ordered sequence of bijective gates.
    pub gates: Vec<RevGate>,
    /// Gate index partitioning Tier 0 Forward Compute (`0..split_index`) from Tier 1 Mirror
    /// Uncompute (`split_index..gates.len()`).
    pub split_index: usize,
}

impl RevNetlist {
    /// Validates every gate operand in the netlist.
    ///
    /// # Errors
    /// Returns [`RevSynthError::InvalidGate`] if any gate has out-of-bounds or duplicate wires.
    pub fn validate(&self) -> Result<(), RevSynthError> {
        for (idx, &g) in self.gates.iter().enumerate() {
            g.validate(self.wires.len(), idx)?;
        }
        Ok(())
    }

    /// Evaluates the reversible circuit on a full wire initial-state vector.
    #[must_use]
    pub fn eval_all_wires(&self, initial_state: &[bool]) -> Vec<bool> {
        let mut state: Vec<bool> = self
            .wires
            .iter()
            .enumerate()
            .map(|(i, w)| initial_state.get(i).copied().unwrap_or(w.initial_value))
            .collect();
        for &g in &self.gates {
            g.apply(&mut state);
        }
        state
    }

    /// Evaluates the reversible circuit given values for all `Input` and `InputOutput` wires
    /// (in wire-table order), keeping `Output` and `Ancilla` wires at their declared `initial_value`.
    #[must_use]
    pub fn eval_inputs(&self, input_values: &[bool]) -> Vec<bool> {
        let mut state: Vec<bool> = self.wires.iter().map(|w| w.initial_value).collect();
        let mut cursor = 0usize;
        for (i, w) in self.wires.iter().enumerate() {
            if matches!(w.role, WireRole::Input | WireRole::InputOutput) {
                if let Some(&v) = input_values.get(cursor) {
                    state[i] = v;
                }
                cursor += 1;
            }
        }
        for &g in &self.gates {
            g.apply(&mut state);
        }
        state
    }

    /// Returns the exact inverse [`RevNetlist`] (gates reversed and inverted).
    #[must_use]
    pub fn inverse(&self) -> Self {
        let inv_gates: Vec<RevGate> = self.gates.iter().rev().map(|g| g.inverse()).collect();
        let split_index = self.gates.len().saturating_sub(self.split_index);
        Self {
            name: format!("{}_inv", self.name),
            wires: self.wires.clone(),
            gates: inv_gates,
            split_index,
        }
    }

    /// Returns the indices of all wires marked [`WireRole::Ancilla`].
    #[must_use]
    pub fn ancilla_indices(&self) -> Vec<usize> {
        self.wires
            .iter()
            .enumerate()
            .filter_map(|(i, w)| (w.role == WireRole::Ancilla).then_some(i))
            .collect()
    }

    /// Exhaustively (up to `max_input_bits <= 12`) or deterministically checks that every
    /// [`WireRole::Ancilla`] wire returns to its `initial_value` (`false`) after execution.
    #[must_use]
    pub fn verify_ancillas_uncomputed(&self) -> bool {
        let input_count = self
            .wires
            .iter()
            .filter(|w| matches!(w.role, WireRole::Input | WireRole::InputOutput))
            .count();
        let ancillas = self.ancilla_indices();
        if ancillas.is_empty() {
            return true;
        }
        let sample_vectors: Vec<Vec<bool>> = if input_count <= 10 {
            let total = 1usize << input_count;
            (0..total)
                .map(|mask| (0..input_count).map(|b| ((mask >> b) & 1) == 1).collect())
                .collect()
        } else {
            // Deterministic pseudo-random sample of 256 vectors including all-0 and all-1.
            let mut vecs = Vec::with_capacity(256);
            vecs.push(vec![false; input_count]);
            vecs.push(vec![true; input_count]);
            let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
            for _ in 0..254 {
                let mut v = Vec::with_capacity(input_count);
                for _ in 0..input_count {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    v.push((seed & 1) == 1);
                }
                vecs.push(v);
            }
            vecs
        };

        for inputs in &sample_vectors {
            let out = self.eval_inputs(inputs);
            for &anc in &ancillas {
                if out[anc] != self.wires[anc].initial_value {
                    return false;
                }
            }
        }
        true
    }

    /// Exports this [`RevNetlist`] in standard RevLib `.real` format.
    #[must_use]
    pub fn to_real_revlib(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("# Generated by steric-eda ({})\n", self.name));
        s.push_str(".version 2.0\n");
        s.push_str(&format!(".numvars {}\n", self.wires.len()));
        s.push_str(".variables");
        for w in &self.wires {
            s.push(' ');
            s.push_str(&w.name);
        }
        s.push('\n');
        s.push_str(".constants ");
        for w in &self.wires {
            let ch = match w.role {
                WireRole::Input | WireRole::InputOutput => '-',
                WireRole::Output | WireRole::Ancilla => {
                    if w.initial_value {
                        '1'
                    } else {
                        '0'
                    }
                }
            };
            s.push(ch);
        }
        s.push('\n');
        s.push_str(".garbage ");
        for w in &self.wires {
            let ch = match w.role {
                WireRole::Input | WireRole::Output | WireRole::InputOutput | WireRole::Ancilla => {
                    '-'
                }
            };
            s.push(ch);
        }
        s.push('\n');
        s.push_str(".begin\n");
        for &g in &self.gates {
            match g {
                RevGate::Not { target } => {
                    s.push_str(&format!("t1 {}\n", self.wires[target].name));
                }
                RevGate::Cnot { control, target } => {
                    s.push_str(&format!(
                        "t2 {} {}\n",
                        self.wires[control].name, self.wires[target].name
                    ));
                }
                RevGate::Toffoli {
                    control_a,
                    control_b,
                    target,
                } => {
                    s.push_str(&format!(
                        "t3 {} {} {}\n",
                        self.wires[control_a].name,
                        self.wires[control_b].name,
                        self.wires[target].name
                    ));
                }
                RevGate::Fredkin { control, a, b } => {
                    s.push_str(&format!(
                        "f3 {} {} {}\n",
                        self.wires[control].name, self.wires[a].name, self.wires[b].name
                    ));
                }
                RevGate::Peres { a, b, c } => {
                    s.push_str(&format!(
                        "p3 {} {} {}\n",
                        self.wires[a].name, self.wires[b].name, self.wires[c].name
                    ));
                }
                RevGate::PeresInv { a, b, c } => {
                    s.push_str(&format!(
                        "pi3 {} {} {}\n",
                        self.wires[a].name, self.wires[b].name, self.wires[c].name
                    ));
                }
                RevGate::Swap { a, b } => {
                    s.push_str(&format!(
                        "f2 {} {}\n",
                        self.wires[a].name, self.wires[b].name
                    ));
                }
            }
        }
        s.push_str(".end\n");
        s
    }
}

/// Parses a standard RevLib `.real` reversible circuit specification into a [`RevNetlist`].
///
/// Supports `t1` (`Not`), `t2` (`Cnot`), `t3` (`Toffoli`), `f2` (`Swap`), `f3` (`Fredkin`),
/// `p3` (`Peres`), and `pi3` (`PeresInv`), along with `.variables`, `.inputs`, `.outputs`,
/// and `.constants` directives.
///
/// # Errors
/// Returns [`RevSynthError::RealParse`] on syntax errors or unknown wire names.
pub fn parse_real_revlib(
    name: impl Into<String>,
    source: &str,
) -> Result<RevNetlist, RevSynthError> {
    let mut var_names: Vec<String> = Vec::new();
    let mut var_index: HashMap<String, usize> = HashMap::new();
    let mut constants: Vec<char> = Vec::new();
    let mut outputs_set: BTreeMap<String, bool> = BTreeMap::new();
    let mut in_body = false;
    let mut gates: Vec<RevGate> = Vec::new();

    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let head = tokens[0];
        if !in_body {
            match head {
                ".version" | ".numvars" | ".inputs" | ".garbage" => {}
                ".variables" => {
                    var_names.clear();
                    var_index.clear();
                    for &tok in &tokens[1..] {
                        let id = var_names.len();
                        var_names.push(tok.to_owned());
                        var_index.insert(tok.to_owned(), id);
                    }
                }
                ".outputs" => {
                    for &tok in &tokens[1..] {
                        outputs_set.insert(tok.to_owned(), true);
                    }
                }
                ".constants" => {
                    if let Some(&spec) = tokens.get(1) {
                        constants = spec.chars().collect();
                    }
                }
                ".begin" => {
                    in_body = true;
                }
                _ => {
                    return Err(RevSynthError::RealParse {
                        line: line_no,
                        message: format!("unexpected header directive '{head}'"),
                    });
                }
            }
        } else {
            if head == ".end" {
                break;
            }
            let lookup = |tok: &str| -> Result<usize, RevSynthError> {
                var_index
                    .get(tok)
                    .copied()
                    .ok_or_else(|| RevSynthError::RealParse {
                        line: line_no,
                        message: format!("unknown variable '{tok}'"),
                    })
            };
            let gate = match head {
                "t1" if tokens.len() == 2 => RevGate::Not {
                    target: lookup(tokens[1])?,
                },
                "t2" if tokens.len() == 3 => RevGate::Cnot {
                    control: lookup(tokens[1])?,
                    target: lookup(tokens[2])?,
                },
                "t3" if tokens.len() == 4 => RevGate::Toffoli {
                    control_a: lookup(tokens[1])?,
                    control_b: lookup(tokens[2])?,
                    target: lookup(tokens[3])?,
                },
                "f2" if tokens.len() == 3 => RevGate::Swap {
                    a: lookup(tokens[1])?,
                    b: lookup(tokens[2])?,
                },
                "f3" if tokens.len() == 4 => RevGate::Fredkin {
                    control: lookup(tokens[1])?,
                    a: lookup(tokens[2])?,
                    b: lookup(tokens[3])?,
                },
                "p3" if tokens.len() == 4 => RevGate::Peres {
                    a: lookup(tokens[1])?,
                    b: lookup(tokens[2])?,
                    c: lookup(tokens[3])?,
                },
                "pi3" if tokens.len() == 4 => RevGate::PeresInv {
                    a: lookup(tokens[1])?,
                    b: lookup(tokens[2])?,
                    c: lookup(tokens[3])?,
                },
                _ => {
                    return Err(RevSynthError::RealParse {
                        line: line_no,
                        message: format!("unsupported gate or wrong arity: '{line}'"),
                    });
                }
            };
            gates.push(gate);
        }
    }

    let wires: Vec<WireSpec> = var_names
        .into_iter()
        .enumerate()
        .map(|(i, wname)| {
            let c = constants.get(i).copied().unwrap_or('-');
            let is_const = c == '0' || c == '1';
            let is_out = outputs_set.contains_key(&wname);
            let role = if is_const {
                if is_out {
                    WireRole::Output
                } else {
                    WireRole::Ancilla
                }
            } else {
                WireRole::InputOutput
            };
            WireSpec {
                name: wname,
                role,
                initial_value: c == '1',
            }
        })
        .collect();

    let split_index = gates.len() / 2;
    let nl = RevNetlist {
        name: name.into(),
        wires,
        gates,
        split_index,
    };
    nl.validate()?;
    Ok(nl)
}

/// Pebbling schedule for Automated Bennett Compute–Copy–Uncompute synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PebbleSchedule {
    /// Standard linear-space Bennett compute `F` -> copy `C` -> mirror uncompute `F^-1`.
    Linear,
    /// Hierarchical logarithmic-space pebbling that checkpoints every `checkpoints` intermediate
    /// stages and uncomputes local scratchpad ancillas early to bound peak live ancilla count.
    LogSpace {
        /// Number of intermediate checkpoint partitions (`>= 2`).
        checkpoints: usize,
    },
}

/// Frontend A: Compiles any combinational Boolean [`Netlist`] (including Yosys JSON) into a
/// zero-garbage bijective [`RevNetlist`] via Automated Bennett Compute–Copy–Uncompute.
///
/// Every internal gate is computed reversibly onto an ancilla wire (`q_init = 0`), every primary
/// output is XOR-copied onto a dedicated [`WireRole::Output`] wire, and the mirror inverse
/// sequence uncomputes every ancilla wire back to `0`.
///
/// # Errors
/// Returns [`RevSynthError`] if the netlist contains sequential flip-flops, cycles, or undriven nets.
pub fn bennett_compile_netlist(
    netlist: &Netlist,
    schedule: PebbleSchedule,
) -> Result<RevNetlist, RevSynthError> {
    if netlist.is_sequential() {
        return Err(RevSynthError::SequentialNotSupported);
    }

    // 1. Topological sort of the combinational DAG.
    let mut driver_of_net: HashMap<usize, Option<usize>> = HashMap::new();
    for &(_, net) in &netlist.inputs {
        driver_of_net.insert(net, None);
    }
    for (idx, g) in netlist.gates.iter().enumerate() {
        driver_of_net.insert(g.output, Some(idx));
    }

    let mut in_deg = vec![0usize; netlist.gates.len()];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); netlist.gates.len()];
    for (idx, g) in netlist.gates.iter().enumerate() {
        for &in_net in &g.inputs {
            match driver_of_net.get(&in_net) {
                Some(Some(src)) => {
                    in_deg[idx] += 1;
                    consumers[*src].push(idx);
                }
                Some(None) => {}
                None => return Err(RevSynthError::Netlist(NetlistError::UndrivenNet(in_net))),
            }
        }
    }

    let mut queue = VecDeque::new();
    for (idx, &d) in in_deg.iter().enumerate() {
        if d == 0 {
            queue.push_back(idx);
        }
    }
    let mut topo_order = Vec::with_capacity(netlist.gates.len());
    while let Some(u) = queue.pop_front() {
        topo_order.push(u);
        for &v in &consumers[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if topo_order.len() != netlist.gates.len() {
        return Err(RevSynthError::Netlist(NetlistError::CycleDetected));
    }

    // 2. Allocate primary Input and Output wires.
    let mut wires: Vec<WireSpec> = Vec::new();
    let mut net_to_wire: HashMap<usize, usize> = HashMap::new();

    for (name, net) in &netlist.inputs {
        let w = wires.len();
        wires.push(WireSpec {
            name: name.clone(),
            role: WireRole::Input,
            initial_value: false,
        });
        net_to_wire.insert(*net, w);
    }

    let mut output_wires: Vec<(usize, usize)> = Vec::with_capacity(netlist.outputs.len());
    for (name, net) in &netlist.outputs {
        let w = wires.len();
        wires.push(WireSpec {
            name: name.clone(),
            role: WireRole::Output,
            initial_value: false,
        });
        output_wires.push((*net, w));
    }

    // Helper: emits reversible gates computing `target ^= gate(inputs)` assuming `target == 0`.
    let emit_gate_compute =
        |kind: LogicGateKind, in_wires: &[usize], target: usize, out_gates: &mut Vec<RevGate>| {
            match kind {
                LogicGateKind::Buf => {
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                }
                LogicGateKind::Not => {
                    out_gates.push(RevGate::Not { target });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                }
                LogicGateKind::And2 => {
                    out_gates.push(RevGate::Toffoli {
                        control_a: in_wires[0],
                        control_b: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::Nand2 => {
                    out_gates.push(RevGate::Not { target });
                    out_gates.push(RevGate::Toffoli {
                        control_a: in_wires[0],
                        control_b: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::Xor2 => {
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::Xnor2 => {
                    out_gates.push(RevGate::Not { target });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::Or2 => {
                    // a | b = a ^ b ^ (a & b)
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[1],
                        target,
                    });
                    out_gates.push(RevGate::Toffoli {
                        control_a: in_wires[0],
                        control_b: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::Nor2 => {
                    // !(a | b) = 1 ^ a ^ b ^ (a & b)
                    out_gates.push(RevGate::Not { target });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[1],
                        target,
                    });
                    out_gates.push(RevGate::Toffoli {
                        control_a: in_wires[0],
                        control_b: in_wires[1],
                        target,
                    });
                }
                LogicGateKind::AndNot2 => {
                    // a & !b = a ^ (a & b)
                    out_gates.push(RevGate::Cnot {
                        control: in_wires[0],
                        target,
                    });
                    out_gates.push(RevGate::Toffoli {
                        control_a: in_wires[0],
                        control_b: in_wires[1],
                        target,
                    });
                }
            }
        };

    // 3. Build forward compute, output copy, and mirror uncompute under chosen PebbleSchedule.
    let mut gates: Vec<RevGate> = Vec::new();
    let split_index: usize;

    match schedule {
        PebbleSchedule::Linear => {
            let mut forward_gates: Vec<RevGate> = Vec::new();
            for &g_idx in &topo_order {
                let g = &netlist.gates[g_idx];
                let anc = wires.len();
                wires.push(WireSpec {
                    name: format!("anc_{}", g.name),
                    role: WireRole::Ancilla,
                    initial_value: false,
                });
                let in_wires: Vec<usize> = g.inputs.iter().map(|n| net_to_wire[n]).collect();
                emit_gate_compute(g.kind, &in_wires, anc, &mut forward_gates);
                net_to_wire.insert(g.output, anc);
            }

            gates.extend_from_slice(&forward_gates);
            // Non-destructive output copy bridge (`out ^= net_wire`).
            for &(src_net, out_w) in &output_wires {
                let src_w = net_to_wire[&src_net];
                gates.push(RevGate::Cnot {
                    control: src_w,
                    target: out_w,
                });
            }
            split_index = gates.len();
            // Exact mirror uncompute (`F^-1`) restores every ancilla to 0.
            for &g in forward_gates.iter().rev() {
                gates.push(g.inverse());
            }
        }
        PebbleSchedule::LogSpace { checkpoints } => {
            // Partition topological order into `k` balanced pebbles. Within each segment,
            // internal non-boundary ancillas are allocated from a reusable scratch pool and
            // uncomputed immediately after checkpointing live boundary wires, bounding peak
            // ancilla count to O(live_cut + segment_len).
            let k = checkpoints.max(2).min(topo_order.len().max(1));
            let seg_len = topo_order.len().div_ceil(k).max(1);

            // Compute last-use segment index for every net so we know which nets must be
            // checkpointed across segment boundaries.
            let mut net_segment: HashMap<usize, usize> = HashMap::new();
            for (pos, &g_idx) in topo_order.iter().enumerate() {
                net_segment.insert(netlist.gates[g_idx].output, pos / seg_len);
            }
            let mut net_last_seg: HashMap<usize, usize> = HashMap::new();
            for (pos, &g_idx) in topo_order.iter().enumerate() {
                let seg = pos / seg_len;
                for &in_net in &netlist.gates[g_idx].inputs {
                    net_last_seg
                        .entry(in_net)
                        .and_modify(|s| *s = (*s).max(seg))
                        .or_insert(seg);
                }
            }
            let total_segs = topo_order.len().div_ceil(seg_len);
            for &(src_net, _) in &output_wires {
                net_last_seg.insert(src_net, total_segs);
            }

            let mut free_scratch: Vec<usize> = Vec::new();
            let mut segment_logs: Vec<Vec<RevGate>> = Vec::with_capacity(total_segs);

            for seg in 0..total_segs {
                let start = seg * seg_len;
                let end = ((seg + 1) * seg_len).min(topo_order.len());
                let mut seg_forward: Vec<RevGate> = Vec::new();
                let mut local_scratch: Vec<usize> = Vec::new();
                let mut boundary_copies: Vec<(usize, usize)> = Vec::new();

                for &g_idx in &topo_order[start..end] {
                    let g = &netlist.gates[g_idx];
                    let needs_checkpoint =
                        net_last_seg.get(&g.output).copied().unwrap_or(seg) > seg;
                    let w = if needs_checkpoint {
                        let cw = wires.len();
                        wires.push(WireSpec {
                            name: format!("ckpt_s{seg}_{}", g.name),
                            role: WireRole::Ancilla,
                            initial_value: false,
                        });
                        cw
                    } else if let Some(reused) = free_scratch.pop() {
                        local_scratch.push(reused);
                        reused
                    } else {
                        let sw = wires.len();
                        wires.push(WireSpec {
                            name: format!("scratch_{sw}"),
                            role: WireRole::Ancilla,
                            initial_value: false,
                        });
                        local_scratch.push(sw);
                        sw
                    };
                    let in_wires: Vec<usize> = g.inputs.iter().map(|n| net_to_wire[n]).collect();
                    if needs_checkpoint {
                        // Compute into scratch first if we have local scratch, or directly into ckpt.
                        emit_gate_compute(g.kind, &in_wires, w, &mut seg_forward);
                        boundary_copies.push((g.output, w));
                    } else {
                        emit_gate_compute(g.kind, &in_wires, w, &mut seg_forward);
                    }
                    net_to_wire.insert(g.output, w);
                }

                // Emit segment forward compute; if there were local scratch wires, uncompute ONLY
                // the non-checkpoint local scratch gates immediately after checkpointing!
                let mut seg_total: Vec<RevGate> = Vec::new();
                if local_scratch.is_empty() {
                    seg_total.extend_from_slice(&seg_forward);
                } else {
                    // Copy checkpointed nets to clean persistent checkpoint wires, then uncompute
                    // the entire local cone so all local scratch wires return to 0 and can be reused!
                    let mut final_ckpts: Vec<(usize, usize)> = Vec::new();
                    seg_total.extend_from_slice(&seg_forward);
                    for &(net_id, tmp_w) in &boundary_copies {
                        let persist_w = wires.len();
                        wires.push(WireSpec {
                            name: format!("pebble_s{seg}_n{net_id}"),
                            role: WireRole::Ancilla,
                            initial_value: false,
                        });
                        seg_total.push(RevGate::Cnot {
                            control: tmp_w,
                            target: persist_w,
                        });
                        final_ckpts.push((net_id, persist_w));
                    }
                    for &g in seg_forward.iter().rev() {
                        seg_total.push(g.inverse());
                    }
                    // All tmp_w (both scratch and temp boundary) are now back at 0 -> return to pool!
                    for &(_, tmp_w) in &boundary_copies {
                        free_scratch.push(tmp_w);
                    }
                    for sw in local_scratch {
                        free_scratch.push(sw);
                    }
                    for (net_id, persist_w) in final_ckpts {
                        net_to_wire.insert(net_id, persist_w);
                    }
                }
                gates.extend_from_slice(&seg_total);
                segment_logs.push(seg_total);
            }

            // Copy primary outputs at turnaround bridge.
            for &(src_net, out_w) in &output_wires {
                let src_w = net_to_wire[&src_net];
                gates.push(RevGate::Cnot {
                    control: src_w,
                    target: out_w,
                });
            }
            split_index = gates.len();

            // Exact mirror uncompute of all checkpointed segments in reverse order.
            for seg_gates in segment_logs.iter().rev() {
                for &g in seg_gates.iter().rev() {
                    gates.push(g.inverse());
                }
            }
        }
    }

    let rev = RevNetlist {
        name: format!("{}_bennett", netlist.name),
        wires,
        gates,
        split_index,
    };
    rev.validate()?;
    Ok(rev)
}

/// Builds a native bijective **N-Bit Cuccaro Ripple-Carry Reversible Adder** (`RevNetlist`)
/// requiring **only 1 ancilla carry-in wire** for any bit width `N >= 1`.
///
/// Wire layout (`2*N + 2` wires total):
/// - `0`: `cin` ([`WireRole::Ancilla`], `initial_value = false`, restored to `0` at output)
/// - `1..=N`: `a[0..N]` ([`WireRole::Input`], preserved unchanged)
/// - `N+1..=2*N`: `b[0..N]` ([`WireRole::InputOutput`], overwritten in-place with `Sum[0..N]`)
/// - `2*N+1`: `cout` ([`WireRole::Output`], initialized to `0`, overwritten with carry-out)
///
/// Tier 0 (`0..split_index`) holds the forward `MAJ` sweep + `cout` bridge; Tier 1
/// (`split_index..`) holds the mirror `UMA` uncompute-and-add sweep.
#[must_use]
pub fn build_cuccaro_adder_rev(bits: usize) -> RevNetlist {
    let n = bits.max(1);
    let mut wires = Vec::with_capacity(2 * n + 2);
    wires.push(WireSpec {
        name: "cin".to_owned(),
        role: WireRole::Ancilla,
        initial_value: false,
    });
    for i in 0..n {
        wires.push(WireSpec {
            name: format!("a{i}"),
            role: WireRole::Input,
            initial_value: false,
        });
    }
    for i in 0..n {
        wires.push(WireSpec {
            name: format!("b{i}"),
            role: WireRole::InputOutput,
            initial_value: false,
        });
    }
    wires.push(WireSpec {
        name: "cout".to_owned(),
        role: WireRole::Output,
        initial_value: false,
    });

    let cin = 0usize;
    let a = |i: usize| 1 + i;
    let b = |i: usize| 1 + n + i;
    let cout = 1 + 2 * n;

    let mut gates = Vec::with_capacity(6 * n + 1);

    // Tier 0: Forward MAJ sweep (i = 0..n).
    for i in 0..n {
        let c_in_i = if i == 0 { cin } else { a(i - 1) };
        gates.push(RevGate::Cnot {
            control: a(i),
            target: b(i),
        });
        gates.push(RevGate::Cnot {
            control: a(i),
            target: c_in_i,
        });
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b(i),
            target: a(i),
        });
    }

    // Turnaround bridge: copy carry-out from MSB `a[n-1]` into `cout`.
    gates.push(RevGate::Cnot {
        control: a(n - 1),
        target: cout,
    });
    let split_index = gates.len();

    // Tier 1: Mirror UMA sweep in reverse order (i = n-1..=0).
    for i in (0..n).rev() {
        let c_in_i = if i == 0 { cin } else { a(i - 1) };
        gates.push(RevGate::Toffoli {
            control_a: c_in_i,
            control_b: b(i),
            target: a(i),
        });
        gates.push(RevGate::Cnot {
            control: a(i),
            target: c_in_i,
        });
        gates.push(RevGate::Cnot {
            control: c_in_i,
            target: b(i),
        });
    }

    RevNetlist {
        name: format!("cuccaro_adder_{n}bit"),
        wires,
        gates,
        split_index,
    }
}

/// Builds a native bijective 3-bit **Fredkin (Controlled-Swap)** gate as a [`RevNetlist`].
#[must_use]
pub fn build_fredkin_rev() -> RevNetlist {
    RevNetlist {
        name: "fredkin_rev".to_owned(),
        wires: vec![
            WireSpec {
                name: "c".to_owned(),
                role: WireRole::InputOutput,
                initial_value: false,
            },
            WireSpec {
                name: "a".to_owned(),
                role: WireRole::InputOutput,
                initial_value: false,
            },
            WireSpec {
                name: "b".to_owned(),
                role: WireRole::InputOutput,
                initial_value: false,
            },
        ],
        gates: vec![RevGate::Fredkin {
            control: 0,
            a: 1,
            b: 2,
        }],
        split_index: 1,
    }
}

/// Which physical 3D deck a node belongs to in the 2-Tier 3D Mirror Floorplan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirrorTier {
    /// Bottom deck (`z = 0.0` X-rods, `z = 0.52` Y-rods): Forward Compute `F`.
    ForwardTier0,
    /// Vertical turnaround bridge coupling Tier 0 Y-rods (`z = 0.52`) to Tier 1 X-rods (`z = 1.60`).
    ZBridge,
    /// Upper deck (`z = 1.60` X-rods, `z = 2.12` Y-rods): Mirror Uncompute `F^-1`.
    MirrorTier1,
}

/// Node role in the lowered dual-rail reversible steric graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RevNodeKind {
    /// Constant primary/ancilla input rail (X-rod on Tier 0).
    InputRail,
    /// Intermediate minterm NOR rod (Y-rod on Tier 0 or Tier 1, or Z-bridge Y-rod).
    MintermY,
    /// Dual-rail signal wire output rod (X-rod on Tier 0 or Tier 1).
    SignalX,
}

/// Single dual-rail rod node inside a lowered [`RevStericGraph`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevStericNode {
    /// Unique node index.
    pub id: usize,
    /// Human-readable rod name.
    pub name: String,
    /// Logical wire index in the source [`RevNetlist`] (`None` for internal minterm rods).
    pub wire_idx: Option<usize>,
    /// True if positive rail (`+`), false if negative complement rail (`-`).
    pub is_positive_rail: bool,
    /// Physical deck assignment (`ForwardTier0`, `ZBridge`, or `MirrorTier1`).
    pub tier: MirrorTier,
    /// Geometric orientation / role.
    pub kind: RevNodeKind,
    /// Retractile / pipeline phase index (`0` for primary inputs, strictly increasing along edges).
    pub phase: usize,
    /// Logical gate layer index (used for compact X-column placement).
    pub gate_col: usize,
    /// Initial `q` position (nonzero only on `InputRail` initialized to `true`).
    pub initial_q: f64,
    /// Upstream `BlockOnOne` lock drivers (`node_id`s that block this rod when high).
    pub blockers: Vec<usize>,
}

/// Dual-rail lowered reversible graph ready for 2-Tier 3D Mirror Place & Route.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevStericGraph {
    /// Circuit name.
    pub name: String,
    /// All dual-rail rod nodes across Tier 0, Z-Bridge, and Tier 1.
    pub nodes: Vec<RevStericNode>,
    /// Source wire metadata from [`RevNetlist`].
    pub wires: Vec<WireSpec>,
    /// Primary input / InputOutput `(wire_name, pos_node, neg_node)` initial rail tuples.
    pub input_rails: Vec<(String, usize, usize)>,
    /// Primary output / InputOutput `(wire_name, pos_node, neg_node)` final rail tuples.
    pub output_rails: Vec<(String, usize, usize)>,
    /// Ancilla `(wire_name, pos_node, neg_node)` final rail tuples (must uncompute to `pos=0, neg=1`).
    pub ancilla_rails: Vec<(String, usize, usize)>,
    /// Total number of source bijective gates (`RevGate` count).
    pub gate_count: usize,
    /// Maximum phase index across all active nodes (`num_phases = max_phase + 1`).
    pub max_phase: usize,
    /// Whether the source [`RevNetlist`] passed algebraic ancilla-uncompute verification.
    pub ancillas_verified_clean: bool,
}

/// Lowers any bijective [`RevNetlist`] into a pure-`BlockOnOne` dual-rail [`RevStericGraph`]
/// partitioned across Tier 0 (Forward `F`), vertical Z-coupler Bridge, and Tier 1 (Mirror `F^-1`).
///
/// Automatically splits fan-out whenever any rail would exceed `max_fanout` (`5`), guaranteeing
/// zero `fanout-budget` DRC warnings on arbitrary circuits.
///
/// # Errors
/// Returns [`RevSynthError`] if [`RevNetlist::validate`] fails.
pub fn lower_rev_netlist(rev: &RevNetlist) -> Result<RevStericGraph, RevSynthError> {
    rev.validate()?;
    let ancillas_verified_clean = rev.verify_ancillas_uncomputed();

    let mut nodes: Vec<RevStericNode> = Vec::new();
    let mut fanout_count: Vec<usize> = Vec::new();
    let max_safe_fanout = 5usize;

    let add_node = |nodes: &mut Vec<RevStericNode>,
                    fanout_count: &mut Vec<usize>,
                    name: String,
                    wire_idx: Option<usize>,
                    is_pos: bool,
                    tier: MirrorTier,
                    kind: RevNodeKind,
                    phase: usize,
                    gate_col: usize,
                    initial_q: f64,
                    blockers: Vec<usize>|
     -> usize {
        for &b in &blockers {
            if let Some(c) = fanout_count.get_mut(b) {
                *c += 1;
            }
        }
        let id = nodes.len();
        nodes.push(RevStericNode {
            id,
            name,
            wire_idx,
            is_positive_rail: is_pos,
            tier,
            kind,
            phase,
            gate_col,
            initial_q,
            blockers,
        });
        fanout_count.push(0);
        id
    };

    // 1. Allocate dual-rail InputRail pairs on Tier 0 for every wire.
    let mut live_rails: Vec<(usize, usize)> = Vec::with_capacity(rev.wires.len());
    let mut input_rails: Vec<(String, usize, usize)> = Vec::new();

    for (w_idx, w) in rev.wires.iter().enumerate() {
        let qp = if w.initial_value { 1.0 } else { 0.0 };
        let qn = 1.0 - qp;
        let p_id = add_node(
            &mut nodes,
            &mut fanout_count,
            format!("{}_in_p", w.name),
            Some(w_idx),
            true,
            MirrorTier::ForwardTier0,
            RevNodeKind::InputRail,
            0,
            0,
            qp,
            Vec::new(),
        );
        let n_id = add_node(
            &mut nodes,
            &mut fanout_count,
            format!("{}_in_n", w.name),
            Some(w_idx),
            false,
            MirrorTier::ForwardTier0,
            RevNodeKind::InputRail,
            0,
            0,
            qn,
            Vec::new(),
        );
        live_rails.push((p_id, n_id));
        if matches!(w.role, WireRole::Input | WireRole::InputOutput) {
            input_rails.push((w.name.clone(), p_id, n_id));
        }
    }

    let mut next_col = 1usize;

    // Helper: if a wire's current rail pair is near fanout ceiling, insert a 2-phase dual-rail
    // clone buffer on the same tier so fanout never exceeds `max_safe_fanout`.
    let ensure_fanout_headroom = |wire_idx: usize,
                                  needed: usize,
                                  tier: MirrorTier,
                                  live_rails: &mut [(usize, usize)],
                                  nodes: &mut Vec<RevStericNode>,
                                  fanout_count: &mut Vec<usize>,
                                  next_col: &mut usize| {
        let (p, n) = live_rails[wire_idx];
        if fanout_count[p] + needed <= max_safe_fanout
            && fanout_count[n] + needed <= max_safe_fanout
        {
            return;
        }
        let col = *next_col;
        *next_col += 1;
        let base_p = nodes[p].phase.max(nodes[n].phase);
        let mp = add_node(
            nodes,
            fanout_count,
            format!("fo_w{wire_idx}_c{col}_mp"),
            None,
            false,
            tier,
            RevNodeKind::MintermY,
            base_p + 1,
            col,
            0.0,
            vec![p],
        );
        let mn = add_node(
            nodes,
            fanout_count,
            format!("fo_w{wire_idx}_c{col}_mn"),
            None,
            true,
            tier,
            RevNodeKind::MintermY,
            base_p + 1,
            col,
            0.0,
            vec![n],
        );
        let np = add_node(
            nodes,
            fanout_count,
            format!("fo_w{wire_idx}_c{col}_p"),
            Some(wire_idx),
            true,
            tier,
            RevNodeKind::SignalX,
            base_p + 2,
            col,
            0.0,
            vec![mp],
        );
        let nn = add_node(
            nodes,
            fanout_count,
            format!("fo_w{wire_idx}_c{col}_n"),
            Some(wire_idx),
            false,
            tier,
            RevNodeKind::SignalX,
            base_p + 2,
            col,
            0.0,
            vec![mn],
        );
        live_rails[wire_idx] = (np, nn);
    };

    // Helper: emit a single RevGate on `tier` using exact 2-phase pure-`BlockOnOne` dual-rail macros.
    let emit_rev_gate = |gate_idx: usize,
                         gate: RevGate,
                         tier: MirrorTier,
                         live_rails: &mut [(usize, usize)],
                         nodes: &mut Vec<RevStericNode>,
                         fanout_count: &mut Vec<usize>,
                         next_col: &mut usize| {
        match gate {
            RevGate::Not { target } => {
                // Zero-cost dual-rail inversion: swap `(pos, neg)` handles!
                let (p, n) = live_rails[target];
                live_rails[target] = (n, p);
            }
            RevGate::Swap { a, b } => {
                // Zero-cost wire swap!
                live_rails.swap(a, b);
            }
            RevGate::Cnot { control, target } => {
                ensure_fanout_headroom(control, 2, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(target, 2, tier, live_rails, nodes, fanout_count, next_col);
                let col = *next_col;
                *next_col += 1;
                let (cp, cn) = live_rails[control];
                let (tp, tn) = live_rails[target];
                let p0 = nodes[cp]
                    .phase
                    .max(nodes[cn].phase)
                    .max(nodes[tp].phase)
                    .max(nodes[tn].phase);

                // Phase p0+1: 4 disjoint XOR minterms on Y-layer.
                let m10 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_m10"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, tp],
                );
                let m01 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_m01"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, tn],
                );
                let m11 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_m11"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, tn],
                );
                let m00 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_m00"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, tp],
                );

                // Phase p0+2: dual-rail XOR outputs on X-layer.
                let out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{target}_n"),
                    Some(target),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m10, m01],
                );
                let out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{target}_p"),
                    Some(target),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m11, m00],
                );
                live_rails[target] = (out_p, out_n);
            }
            RevGate::Toffoli {
                control_a,
                control_b,
                target,
            } => {
                ensure_fanout_headroom(
                    control_a,
                    2,
                    tier,
                    live_rails,
                    nodes,
                    fanout_count,
                    next_col,
                );
                ensure_fanout_headroom(
                    control_b,
                    2,
                    tier,
                    live_rails,
                    nodes,
                    fanout_count,
                    next_col,
                );
                ensure_fanout_headroom(target, 3, tier, live_rails, nodes, fanout_count, next_col);
                let col = *next_col;
                *next_col += 1;
                let (ap, an) = live_rails[control_a];
                let (bp, bn) = live_rails[control_b];
                let (tp, tn) = live_rails[target];
                let p0 = nodes[ap]
                    .phase
                    .max(nodes[an].phase)
                    .max(nodes[bp].phase)
                    .max(nodes[bn].phase)
                    .max(nodes[tp].phase)
                    .max(nodes[tn].phase);

                // Phase p0+1: 6 Toffoli minterms covering `t' = 1` and `t' = 0`.
                let m_ab_t0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_abt0"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn, tp],
                );
                let m_na_t1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, tn],
                );
                let m_nb_t1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nbt1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bp, tn],
                );

                let m_ab_t1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_abt1"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn, tn],
                );
                let m_na_t0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, tp],
                );
                let m_nb_t0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nbt0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bp, tp],
                );

                // Phase p0+2: dual-rail outputs on X-layer.
                let out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{target}_n"),
                    Some(target),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_ab_t0, m_na_t1, m_nb_t1],
                );
                let out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{target}_p"),
                    Some(target),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_ab_t1, m_na_t0, m_nb_t0],
                );
                live_rails[target] = (out_p, out_n);
            }
            RevGate::Fredkin { control, a, b } => {
                ensure_fanout_headroom(control, 4, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(a, 2, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(b, 2, tier, live_rails, nodes, fanout_count, next_col);
                let col = *next_col;
                *next_col += 1;
                let (cp, cn) = live_rails[control];
                let (ap, an) = live_rails[a];
                let (bp, bn) = live_rails[b];
                let p0 = nodes[cp]
                    .phase
                    .max(nodes[cn].phase)
                    .max(nodes[ap].phase)
                    .max(nodes[an].phase)
                    .max(nodes[bp].phase)
                    .max(nodes[bn].phase);

                let m_c_bp = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_cbp"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, bn],
                );
                let m_nc_ap = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_ncap"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, an],
                );
                let m_c_bn = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_cbn"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, bp],
                );
                let m_nc_an = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_ncan"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, ap],
                );

                let m_c_ap = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_cap"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, an],
                );
                let m_nc_bp = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_ncbp"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, bn],
                );
                let m_c_an = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_can"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cn, ap],
                );
                let m_nc_bn = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_ncbn"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![cp, bp],
                );

                let a_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{a}_n"),
                    Some(a),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_c_bp, m_nc_ap],
                );
                let a_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{a}_p"),
                    Some(a),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_c_bn, m_nc_an],
                );
                let b_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_n"),
                    Some(b),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_c_ap, m_nc_bp],
                );
                let b_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_p"),
                    Some(b),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![m_c_an, m_nc_bn],
                );
                live_rails[a] = (a_out_p, a_out_n);
                live_rails[b] = (b_out_p, b_out_n);
            }
            RevGate::Peres { a, b, c } => {
                // Parallel CNOT(a, b) + Toffoli(a, b, c) reading original `(a, b, c)`.
                ensure_fanout_headroom(a, 4, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(b, 4, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(c, 3, tier, live_rails, nodes, fanout_count, next_col);
                let col = *next_col;
                *next_col += 1;
                let (ap, an) = live_rails[a];
                let (bp, bn) = live_rails[b];
                let (cp, cn) = live_rails[c];
                let p0 = nodes[ap]
                    .phase
                    .max(nodes[an].phase)
                    .max(nodes[bp].phase)
                    .max(nodes[bn].phase)
                    .max(nodes[cp].phase)
                    .max(nodes[cn].phase);

                // b' = a ^ b
                let xb10 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb10"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bp],
                );
                let xb01 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb01"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, bn],
                );
                let xb11 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb11"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn],
                );
                let xb00 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb00"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, bp],
                );
                // c' = c ^ (a & b)
                let tc_abt0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_abt0"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn, cp],
                );
                let tc_nat1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, cn],
                );
                let tc_nbt1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nbt1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bp, cn],
                );
                let tc_abt1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_abt1"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn, cn],
                );
                let tc_nat0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, cp],
                );
                let tc_nbt0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nbt0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bp, cp],
                );

                let b_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_n"),
                    Some(b),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![xb10, xb01],
                );
                let b_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_p"),
                    Some(b),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![xb11, xb00],
                );
                let c_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{c}_n"),
                    Some(c),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![tc_abt0, tc_nat1, tc_nbt1],
                );
                let c_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{c}_p"),
                    Some(c),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![tc_abt1, tc_nat0, tc_nbt0],
                );
                live_rails[b] = (b_out_p, b_out_n);
                live_rails[c] = (c_out_p, c_out_n);
            }
            RevGate::PeresInv { a, b, c } => {
                // Exact inverse: `b' = a ^ b`, `c' = c ^ (a & (a ^ b)) = c ^ (a & !b)`.
                ensure_fanout_headroom(a, 4, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(b, 4, tier, live_rails, nodes, fanout_count, next_col);
                ensure_fanout_headroom(c, 3, tier, live_rails, nodes, fanout_count, next_col);
                let col = *next_col;
                *next_col += 1;
                let (ap, an) = live_rails[a];
                let (bp, bn) = live_rails[b];
                let (cp, cn) = live_rails[c];
                let p0 = nodes[ap]
                    .phase
                    .max(nodes[an].phase)
                    .max(nodes[bp].phase)
                    .max(nodes[bn].phase)
                    .max(nodes[cp].phase)
                    .max(nodes[cn].phase);

                let xb10 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb10"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bp],
                );
                let xb01 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb01"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, bn],
                );
                let xb11 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb11"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bn],
                );
                let xb00 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_xb00"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, bp],
                );
                // c' = c ^ (a & !b): flip bp <-> bn relative to Toffoli!
                let tc_abt0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_anbt0"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bp, cp],
                );
                let tc_nat1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, cn],
                );
                let tc_bt1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_bt1"),
                    None,
                    true,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bn, cn],
                );
                let tc_abt1 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_anbt1"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![an, bp, cn],
                );
                let tc_nat0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_nat0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![ap, cp],
                );
                let tc_bt0 = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_bt0"),
                    None,
                    false,
                    tier,
                    RevNodeKind::MintermY,
                    p0 + 1,
                    col,
                    0.0,
                    vec![bn, cp],
                );

                let b_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_n"),
                    Some(b),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![xb10, xb01],
                );
                let b_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{b}_p"),
                    Some(b),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![xb11, xb00],
                );
                let c_out_n = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{c}_n"),
                    Some(c),
                    false,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![tc_abt0, tc_nat1, tc_bt1],
                );
                let c_out_p = add_node(
                    nodes,
                    fanout_count,
                    format!("g{gate_idx}_w{c}_p"),
                    Some(c),
                    true,
                    tier,
                    RevNodeKind::SignalX,
                    p0 + 2,
                    col,
                    0.0,
                    vec![tc_abt1, tc_nat0, tc_bt0],
                );
                live_rails[b] = (b_out_p, b_out_n);
                live_rails[c] = (c_out_p, c_out_n);
            }
        }
    };

    // 2. Emit Tier 0 (Forward Compute F: gates `0..split`).
    let split = rev.split_index.min(rev.gates.len());
    for (g_idx, &gate) in rev.gates.iter().enumerate().take(split) {
        emit_rev_gate(
            g_idx,
            gate,
            MirrorTier::ForwardTier0,
            &mut live_rails,
            &mut nodes,
            &mut fanout_count,
            &mut next_col,
        );
    }

    // 3. Emit Vertical Z-Coupler Turnaround Bridge transferring every wire touched by Tier 1
    //    (from Tier 0 X-rod z=0.0 -> ZBridge Y-rod z=0.52 -> vertical pin z=1.06 -> Tier 1 X-rod z=1.60).
    let mut tier1_wires = vec![false; rev.wires.len()];
    for &gate in &rev.gates[split..] {
        for w in gate.touched_wires() {
            if let Some(slot) = tier1_wires.get_mut(w) {
                *slot = true;
            }
        }
    }

    if split < rev.gates.len() {
        for (w_idx, &used) in tier1_wires.iter().enumerate() {
            if !used {
                continue;
            }
            ensure_fanout_headroom(
                w_idx,
                1,
                MirrorTier::ForwardTier0,
                &mut live_rails,
                &mut nodes,
                &mut fanout_count,
                &mut next_col,
            );
        }
        let bridge_col = next_col;
        next_col += 1;
        for (w_idx, &used) in tier1_wires.iter().enumerate() {
            if !used {
                continue;
            }
            let (p0_id, n0_id) = live_rails[w_idx];
            let p_phase = nodes[p0_id].phase.max(nodes[n0_id].phase);

            // ZBridge Y-rods sit on Tier 0 Y-plane (`z = 0.52`) and carry upward Z-coupler pins.
            let zp_inv = add_node(
                &mut nodes,
                &mut fanout_count,
                format!("zbridge_w{w_idx}_inv_p"),
                None,
                false,
                MirrorTier::ZBridge,
                RevNodeKind::MintermY,
                p_phase + 1,
                bridge_col,
                0.0,
                vec![p0_id],
            );
            let zn_inv = add_node(
                &mut nodes,
                &mut fanout_count,
                format!("zbridge_w{w_idx}_inv_n"),
                None,
                true,
                MirrorTier::ZBridge,
                RevNodeKind::MintermY,
                p_phase + 1,
                bridge_col,
                0.0,
                vec![n0_id],
            );

            // Tier 1 receiving X-rods (`z = 1.60`) carry downward Z-coupler pins meeting at `z = 1.06`.
            let t1_p = add_node(
                &mut nodes,
                &mut fanout_count,
                format!("t1_w{w_idx}_in_p"),
                Some(w_idx),
                true,
                MirrorTier::MirrorTier1,
                RevNodeKind::SignalX,
                p_phase + 2,
                bridge_col,
                0.0,
                vec![zp_inv],
            );
            let t1_n = add_node(
                &mut nodes,
                &mut fanout_count,
                format!("t1_w{w_idx}_in_n"),
                Some(w_idx),
                false,
                MirrorTier::MirrorTier1,
                RevNodeKind::SignalX,
                p_phase + 2,
                bridge_col,
                0.0,
                vec![zn_inv],
            );
            live_rails[w_idx] = (t1_p, t1_n);
        }
    }

    // 4. Emit Tier 1 (Mirror Uncompute F^-1: gates `split..`).
    for (offset, &gate) in rev.gates[split..].iter().enumerate() {
        emit_rev_gate(
            split + offset,
            gate,
            MirrorTier::MirrorTier1,
            &mut live_rails,
            &mut nodes,
            &mut fanout_count,
            &mut next_col,
        );
    }

    // 5. Collect final output & ancilla dual-rail handles.
    let mut output_rails = Vec::new();
    let mut ancilla_rails = Vec::new();
    for (w_idx, w) in rev.wires.iter().enumerate() {
        let (p, n) = live_rails[w_idx];
        match w.role {
            WireRole::Output | WireRole::InputOutput => {
                output_rails.push((w.name.clone(), p, n));
            }
            WireRole::Ancilla => {
                ancilla_rails.push((w.name.clone(), p, n));
            }
            WireRole::Input => {}
        }
    }

    let max_phase = nodes.iter().map(|n| n.phase).max().unwrap_or(0);

    Ok(RevStericGraph {
        name: rev.name.clone(),
        nodes,
        wires: rev.wires.clone(),
        input_rails,
        output_rails,
        ancilla_rails,
        gate_count: rev.gates.len(),
        max_phase,
        ancillas_verified_clean,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netlist::build_full_adder_netlist;

    #[test]
    fn cuccaro_4bit_adder_verifies_all_256_sums_and_clean_ancilla() {
        let rev = build_cuccaro_adder_rev(4);
        assert!(rev.validate().is_ok());
        assert!(rev.verify_ancillas_uncomputed());

        for a in 0u8..16 {
            for b in 0u8..16 {
                let mut inputs = Vec::with_capacity(8);
                for bit in 0..4 {
                    inputs.push(((a >> bit) & 1) == 1);
                }
                for bit in 0..4 {
                    inputs.push(((b >> bit) & 1) == 1);
                }
                let out = rev.eval_inputs(&inputs);
                // Wire 0 = cin (ancilla -> must return to false!)
                assert!(!out[0], "Cuccaro cin ancilla not uncomputed for {a}+{b}");
                // Wires 1..=4 = a (preserved!)
                for bit in 0..4 {
                    assert_eq!(out[1 + bit], ((a >> bit) & 1) == 1);
                }
                // Wires 5..=8 = sum[0..4], wire 9 = cout
                let mut sum = 0u8;
                for bit in 0..4 {
                    if out[5 + bit] {
                        sum |= 1 << bit;
                    }
                }
                if out[9] {
                    sum |= 1 << 4;
                }
                assert_eq!(sum, a + b, "Cuccaro sum mismatch for {a} + {b}");
            }
        }
    }

    #[test]
    fn bennett_linear_and_logspace_preserve_full_adder_and_uncompute_all_ancillas() {
        let nl = build_full_adder_netlist();
        for sched in [
            PebbleSchedule::Linear,
            PebbleSchedule::LogSpace { checkpoints: 2 },
        ] {
            let rev = bennett_compile_netlist(&nl, sched).unwrap();
            assert!(rev.verify_ancillas_uncomputed());
            for a in [false, true] {
                for b in [false, true] {
                    for cin in [false, true] {
                        let out = rev.eval_inputs(&[a, b, cin]);
                        let sum_idx = rev.wires.iter().position(|w| w.name == "sum").unwrap();
                        let cout_idx = rev.wires.iter().position(|w| w.name == "cout").unwrap();
                        assert_eq!(out[sum_idx], a ^ b ^ cin);
                        assert_eq!(out[cout_idx], (a && b) || (cin && (a ^ b)));
                    }
                }
            }
        }
    }

    #[test]
    fn real_revlib_roundtrip_parses_cuccaro_and_peres_inverses() {
        let cuccaro = build_cuccaro_adder_rev(2);
        let text = cuccaro.to_real_revlib();
        let parsed = parse_real_revlib("parsed_cuccaro", &text).unwrap();
        assert_eq!(parsed.gates, cuccaro.gates);
        assert_eq!(parsed.wires.len(), cuccaro.wires.len());

        // Verify Peres * PeresInv == Identity across all 8 input states.
        let p = RevGate::Peres { a: 0, b: 1, c: 2 };
        let pi = p.inverse();
        for mask in 0u8..8 {
            let init = [(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0];
            let mut s = init;
            p.apply(&mut s);
            pi.apply(&mut s);
            assert_eq!(s, init);
        }
    }
}
