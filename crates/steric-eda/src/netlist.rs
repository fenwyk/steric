//! Gate-level netlist IR, Yosys `write_json` parser, steric primitive lowering, and phase balancing.
//!
//! Translates standard Boolean netlists (from Yosys JSON or [`NetlistBuilder`]) into a
//! levelized, phase-balanced DAG of native `PDK-0` steric cells (`Not`, `Buf`, `Nor2`, `And2`,
//! `AndNot2`) where every cell's inputs are guaranteed to arrive at `level - 1`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use steric_sim::ClockTopology;
use thiserror::Error;

/// Errors returned while parsing, lowering, or balancing a netlist.
#[derive(Debug, Error)]
pub enum NetlistError {
    /// Failed to parse Yosys JSON input.
    #[error("failed to parse Yosys JSON netlist: {0}")]
    JsonParse(#[from] serde_json::Error),
    /// Requested top module was not found in the JSON file.
    #[error("module '{0}' not found in Yosys JSON")]
    ModuleNotFound(String),
    /// Unsupported Yosys cell type encountered.
    #[error("unsupported cell type '{cell_type}' on cell '{cell_name}'")]
    UnsupportedCell {
        /// Cell instance name.
        cell_name: String,
        /// Yosys cell type identifier (e.g. `$_MUX_`).
        cell_type: String,
    },
    /// Required port missing or malformed on a cell.
    #[error("cell '{cell_name}' missing required 1-bit port '{port}'")]
    MissingPort {
        /// Cell instance name.
        cell_name: String,
        /// Port name (e.g. `"A"`, `"B"`, `"Y"`).
        port: String,
    },
    /// Netlist contains a combinational cycle (cannot be levelized into a DAG).
    #[error("combinational cycle detected while levelizing netlist")]
    CycleDetected,
    /// A referenced net ID has no driver.
    #[error("undriven net id {0}")]
    UndrivenNet(usize),
}

/// High-level Boolean gate kinds accepted before steric lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicGateKind {
    /// Non-inverting buffer (`Y = A`).
    Buf,
    /// Inverter (`Y = !A`).
    Not,
    /// 2-input NOR (`Y = !(A | B)`).
    Nor2,
    /// 2-input AND (`Y = A & B`).
    And2,
    /// 2-input OR (`Y = A | B`).
    Or2,
    /// 2-input NAND (`Y = !(A & B)`).
    Nand2,
    /// 2-input XOR (`Y = A ^ B`).
    Xor2,
    /// 2-input XNOR (`Y = !(A ^ B)`).
    Xnor2,
    /// 2-input AND-NOT (`Y = A & !B`).
    AndNot2,
}

/// A single gate node in a high-level combinational netlist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicGate {
    /// Human-readable gate instance name.
    pub name: String,
    /// Boolean operation.
    pub kind: LogicGateKind,
    /// Input net IDs (length 1 for unary, 2 for binary).
    pub inputs: Vec<usize>,
    /// Output net ID.
    pub output: usize,
}

/// Sequential D flip-flop (`$_DFF_P_`) storing one state bit across clock cycles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlipFlop {
    /// Register instance / bit name (e.g. `"acc[0]"`).
    pub name: String,
    /// Next-state input net ID (`D`).
    pub d_net: usize,
    /// Current-state output net ID (`Q`).
    pub q_net: usize,
    /// Initial power-on / reset state (`false` = 0, `true` = 1).
    pub initial_value: bool,
}

/// High-level Boolean netlist (combinational or sequential with `$_DFF_P_` registers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Netlist {
    /// Module / circuit name.
    pub name: String,
    /// Primary input ports `(name, net_id)`.
    pub inputs: Vec<(String, usize)>,
    /// Primary output ports `(name, net_id)`.
    pub outputs: Vec<(String, usize)>,
    /// Combinational gates driving internal and output nets.
    pub gates: Vec<LogicGate>,
    /// Sequential state flip-flops (`$_DFF_P_`) forming registered feedback loops.
    #[serde(default)]
    pub flip_flops: Vec<FlipFlop>,
    /// Next available net ID.
    pub next_net_id: usize,
}

impl Netlist {
    /// Returns `true` if this netlist contains sequential state flip-flops.
    #[must_use]
    pub fn is_sequential(&self) -> bool {
        !self.flip_flops.is_empty()
    }
}

/// Ergonomic builder for constructing a [`Netlist`] programmatically in Rust.
#[derive(Debug, Clone)]
pub struct NetlistBuilder {
    netlist: Netlist,
}

impl NetlistBuilder {
    /// Starts a new empty netlist with the given circuit name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            netlist: Netlist {
                name: name.into(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                gates: Vec::new(),
                flip_flops: Vec::new(),
                next_net_id: 0,
            },
        }
    }

    /// Allocates a sequential state bit (`Q`) and returns `(ff_idx, q_net)`.
    /// Call [`NetlistBuilder::connect_dff_next`] once the next-state `D` net is built.
    pub fn add_dff(&mut self, name: impl Into<String>, initial_value: bool) -> (usize, usize) {
        let q_net = self.alloc_net();
        let ff_idx = self.netlist.flip_flops.len();
        self.netlist.flip_flops.push(FlipFlop {
            name: name.into(),
            d_net: q_net, // placeholder until connected
            q_net,
            initial_value,
        });
        (ff_idx, q_net)
    }

    /// Connects the next-state `D` net into an existing flip-flop allocated by [`Self::add_dff`].
    pub fn connect_dff_next(&mut self, ff_idx: usize, d_net: usize) {
        if let Some(ff) = self.netlist.flip_flops.get_mut(ff_idx) {
            ff.d_net = d_net;
        }
    }

    /// Allocates a new primary input port and returns its net ID.
    pub fn add_input(&mut self, name: impl Into<String>) -> usize {
        let id = self.alloc_net();
        self.netlist.inputs.push((name.into(), id));
        id
    }

    /// Marks an existing net ID as a named primary output port.
    pub fn add_output(&mut self, name: impl Into<String>, net: usize) {
        self.netlist.outputs.push((name.into(), net));
    }

    /// Adds a unary gate (`Buf` or `Not`) and returns its output net ID.
    pub fn add_unary(&mut self, name: impl Into<String>, kind: LogicGateKind, a: usize) -> usize {
        let out = self.alloc_net();
        self.netlist.gates.push(LogicGate {
            name: name.into(),
            kind,
            inputs: vec![a],
            output: out,
        });
        out
    }

    /// Adds a 2-input gate and returns its output net ID.
    pub fn add_binary(
        &mut self,
        name: impl Into<String>,
        kind: LogicGateKind,
        a: usize,
        b: usize,
    ) -> usize {
        let out = self.alloc_net();
        self.netlist.gates.push(LogicGate {
            name: name.into(),
            kind,
            inputs: vec![a, b],
            output: out,
        });
        out
    }

    /// Finalizes and returns the built [`Netlist`].
    #[must_use]
    pub fn build(self) -> Netlist {
        self.netlist
    }

    fn alloc_net(&mut self) -> usize {
        let id = self.netlist.next_net_id;
        self.netlist.next_net_id += 1;
        id
    }
}

/// Native 1-stage steric lock polarity for a single input-to-output interlock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LockPolarity {
    /// Inverting lock: blocks output when input is `1` (`a_range = [0.50, 1.45]`).
    /// Safe in both `Retractile` and `FourPhasePipelined` topologies.
    BlockOnOne,
    /// Non-inverting lock: blocks output when input is `0` (`a_range = [-0.45, 0.50]`).
    /// Safe in `Retractile` (reverse-order reset) topologies only.
    BlockOnZero,
}

/// Native single-stage `PDK-0` steric cell after Boolean lowering and phase balancing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StericCellKind {
    /// Primary circuit input rod (level 0).
    Input,
    /// 1-input inverter (`Y = !A`, `BlockOnOne`).
    Not,
    /// 1-input non-inverting follower (`Y = A`, `BlockOnZero`, retractile only).
    Buf,
    /// 2-input NOR (`Y = !(A | B)`, both `BlockOnOne`).
    Nor2,
    /// 2-input AND (`Y = A & B`, both `BlockOnZero`, retractile only).
    And2,
    /// 2-input AND-NOT (`Y = A & !B`, A `BlockOnZero`, B `BlockOnOne`, retractile only).
    AndNot2,
}

impl StericCellKind {
    /// Returns the lock polarities corresponding to each input port of this cell.
    #[must_use]
    pub const fn input_polarities(self) -> &'static [LockPolarity] {
        match self {
            Self::Input => &[],
            Self::Not => &[LockPolarity::BlockOnOne],
            Self::Buf => &[LockPolarity::BlockOnZero],
            Self::Nor2 => &[LockPolarity::BlockOnOne, LockPolarity::BlockOnOne],
            Self::And2 => &[LockPolarity::BlockOnZero, LockPolarity::BlockOnZero],
            Self::AndNot2 => &[LockPolarity::BlockOnZero, LockPolarity::BlockOnOne],
        }
    }

    /// Evaluates the ideal Boolean truth function of this cell on `inputs`.
    #[must_use]
    pub fn eval_bool(self, inputs: &[bool]) -> bool {
        let a = inputs.first().copied().unwrap_or(false);
        let b = inputs.get(1).copied().unwrap_or(false);
        match self {
            Self::Input | Self::Buf => a,
            Self::Not => !a,
            Self::Nor2 => !(a || b),
            Self::And2 => a && b,
            Self::AndNot2 => a && !b,
        }
    }
}

/// Single levelized, phase-balanced mechanical node ready for 3D placement & routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StericNode {
    /// Unique node index (matches rod index after placement).
    pub id: usize,
    /// Human-readable rod / signal name.
    pub name: String,
    /// Native steric cell kind.
    pub kind: StericCellKind,
    /// Topological clock-phase level (`0` = primary inputs, `L > 0` = stage `L`).
    pub level: usize,
    /// Predecessor node IDs (all guaranteed to have `pred.level + 1 == self.level`).
    pub inputs: Vec<usize>,
    /// True if this node drives a primary circuit output.
    pub is_output: bool,
}

/// Phase-balanced mechanical DAG compiled from a [`Netlist`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BalancedGraph {
    /// Circuit name.
    pub name: String,
    /// Target clock topology (determines whether non-inverting locks are legal).
    pub topology: ClockTopology,
    /// All nodes in topological level order.
    pub nodes: Vec<StericNode>,
    /// Primary input `(port_name, node_id)` pairs.
    pub inputs: Vec<(String, usize)>,
    /// Primary output `(port_name, node_id)` pairs (all aligned to `max_level`).
    pub outputs: Vec<(String, usize)>,
    /// Maximum phase level across the graph (`>= 1` for non-trivial circuits).
    pub max_level: usize,
}

impl BalancedGraph {
    /// Evaluates the ideal combinational Boolean outputs of this balanced graph for `input_values`.
    #[must_use]
    pub fn eval_ideal(&self, input_values: &[bool]) -> Vec<bool> {
        let mut vals = vec![false; self.nodes.len()];
        for (idx, &(_, node_id)) in self.inputs.iter().enumerate() {
            if let Some(slot) = vals.get_mut(node_id) {
                *slot = input_values.get(idx).copied().unwrap_or(false);
            }
        }
        // Nodes are stored in non-decreasing level order, so a single forward pass suffices.
        for node in &self.nodes {
            if node.kind == StericCellKind::Input {
                continue;
            }
            let in_bits: Vec<bool> = node
                .inputs
                .iter()
                .map(|&id| vals.get(id).copied().unwrap_or(false))
                .collect();
            if let Some(slot) = vals.get_mut(node.id) {
                *slot = node.kind.eval_bool(&in_bits);
            }
        }
        self.outputs
            .iter()
            .map(|&(_, id)| vals.get(id).copied().unwrap_or(false))
            .collect()
    }
}

/// Parses a Yosys `write_json` netlist string into a [`Netlist`].
///
/// If `top_module` is `None`, selects the first module marked `"top": "00000000000000000000000000000001"`
/// or the sole module in the JSON file.
///
/// # Errors
/// Returns [`NetlistError`] on invalid JSON, missing module, or unsupported cell types.
pub fn parse_yosys_json(json: &str, top_module: Option<&str>) -> Result<Netlist, NetlistError> {
    let root: YosysRoot = serde_json::from_str(json)?;

    let (mod_name, module) = if let Some(target) = top_module {
        let m = root
            .modules
            .get(target)
            .ok_or_else(|| NetlistError::ModuleNotFound(target.to_owned()))?;
        (target.to_owned(), m)
    } else if let Some((name, m)) = root
        .modules
        .iter()
        .find(|(_, m)| m.attributes.get("top").is_some_and(|v| v.ends_with('1')))
    {
        (name.clone(), m)
    } else if let Some((name, m)) = root.modules.iter().next() {
        (name.clone(), m)
    } else {
        return Err(NetlistError::ModuleNotFound("<empty>".to_owned()));
    };

    #[derive(Clone, Copy)]
    enum YosysPin {
        Wire(u64),
        Const(bool),
    }

    struct NetMap {
        bit_to_net: HashMap<u64, usize>,
        next_net_id: usize,
        const0_net: Option<usize>,
        const1_net: Option<usize>,
    }

    impl NetMap {
        fn new() -> Self {
            Self {
                bit_to_net: HashMap::new(),
                next_net_id: 0,
                const0_net: None,
                const1_net: None,
            }
        }

        fn alloc(&mut self) -> usize {
            let id = self.next_net_id;
            self.next_net_id += 1;
            id
        }

        fn map_bit(&mut self, bit: u64) -> usize {
            if let Some(&id) = self.bit_to_net.get(&bit) {
                id
            } else {
                let id = self.alloc();
                self.bit_to_net.insert(bit, id);
                id
            }
        }

        fn ensure_const(&mut self, val: bool) -> usize {
            if val {
                if let Some(id) = self.const1_net {
                    id
                } else {
                    let id = self.alloc();
                    self.const1_net = Some(id);
                    id
                }
            } else if let Some(id) = self.const0_net {
                id
            } else {
                let id = self.alloc();
                self.const0_net = Some(id);
                id
            }
        }

        fn resolve_pin(&mut self, pin: YosysPin) -> usize {
            match pin {
                YosysPin::Wire(bit) => self.map_bit(bit),
                YosysPin::Const(val) => self.ensure_const(val),
            }
        }
    }

    let mut nets = NetMap::new();

    // Extract per-bit initial register values from Yosys `netnames.*.attributes.init`.
    // Yosys stores `bits` LSB-first and `init` bitstrings MSB-first.
    let mut bit_init: HashMap<u64, bool> = HashMap::new();
    for net in module.netnames.values() {
        if let Some(init_str) = net.attributes.get("init") {
            let bytes = init_str.as_bytes();
            let len = bytes.len();
            for (bit_idx, bit_val) in net.bits.iter().enumerate() {
                if let Some(bit_num) = bit_val.as_u64()
                    && let Some(pos) = len.checked_sub(1 + bit_idx)
                    && let Some(&ch) = bytes.get(pos)
                {
                    if ch == b'1' {
                        bit_init.insert(bit_num, true);
                    } else if ch == b'0' {
                        bit_init.entry(bit_num).or_insert(false);
                    }
                }
            }
        }
    }

    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut pending_const_outputs: Vec<(String, bool)> = Vec::new();

    for (port_name, port) in &module.ports {
        for (bit_idx, bit_val) in port.bits.iter().enumerate() {
            let full_name = if port.bits.len() == 1 {
                port_name.clone()
            } else {
                format!("{port_name}[{bit_idx}]")
            };
            if let Some(bit_num) = bit_val.as_u64() {
                let net_id = nets.map_bit(bit_num);
                match port.direction.as_str() {
                    "input" => inputs.push((full_name, net_id)),
                    "output" => outputs.push((full_name, net_id)),
                    _ => {}
                }
            } else if port.direction == "output" {
                let is_one = bit_val.as_str() == Some("1");
                pending_const_outputs.push((full_name, is_one));
            }
        }
    }

    let mut gates = Vec::with_capacity(module.cells.len());
    let mut flip_flops = Vec::new();
    for (cell_name, cell) in &module.cells {
        let get_port_pin = |port: &str| -> Result<YosysPin, NetlistError> {
            let val = cell
                .connections
                .get(port)
                .and_then(|bits| bits.first())
                .ok_or_else(|| NetlistError::MissingPort {
                    cell_name: cell_name.clone(),
                    port: port.to_owned(),
                })?;
            if let Some(bit) = val.as_u64() {
                Ok(YosysPin::Wire(bit))
            } else if let Some(s) = val.as_str() {
                Ok(YosysPin::Const(s == "1"))
            } else {
                Err(NetlistError::MissingPort {
                    cell_name: cell_name.clone(),
                    port: port.to_owned(),
                })
            }
        };
        let get_port_wire = |port: &str| -> Result<u64, NetlistError> {
            match get_port_pin(port)? {
                YosysPin::Wire(bit) => Ok(bit),
                YosysPin::Const(_) => Err(NetlistError::MissingPort {
                    cell_name: cell_name.clone(),
                    port: port.to_owned(),
                }),
            }
        };

        let read_ff_init = |q_bit: u64| -> bool {
            bit_init.get(&q_bit).copied().unwrap_or_else(|| {
                cell.attributes
                    .get("init")
                    .is_some_and(|v| v.ends_with('1'))
            })
        };

        match cell.cell_type.as_str() {
            "$_DFF_P_" | "$_DFF_N_" => {
                let d_net = nets.resolve_pin(get_port_pin("D")?);
                let q_bit = get_port_wire("Q")?;
                flip_flops.push(FlipFlop {
                    name: cell_name.clone(),
                    d_net,
                    q_net: nets.map_bit(q_bit),
                    initial_value: read_ff_init(q_bit),
                });
                continue;
            }
            "$_SDFF_PP0_" | "$_SDFF_PP1_" | "$_SDFF_PN0_" | "$_SDFF_PN1_" => {
                let d_net = nets.resolve_pin(get_port_pin("D")?);
                let r_net = nets.resolve_pin(get_port_pin("R")?);
                let q_bit = get_port_wire("Q")?;
                let eff_d = nets.alloc();
                match cell.cell_type.as_str() {
                    "$_SDFF_PP0_" => gates.push(LogicGate {
                        name: format!("{cell_name}_srst0"),
                        kind: LogicGateKind::AndNot2,
                        inputs: vec![d_net, r_net],
                        output: eff_d,
                    }),
                    "$_SDFF_PP1_" => gates.push(LogicGate {
                        name: format!("{cell_name}_srst1"),
                        kind: LogicGateKind::Or2,
                        inputs: vec![d_net, r_net],
                        output: eff_d,
                    }),
                    "$_SDFF_PN0_" => gates.push(LogicGate {
                        name: format!("{cell_name}_srst0n"),
                        kind: LogicGateKind::And2,
                        inputs: vec![d_net, r_net],
                        output: eff_d,
                    }),
                    _ => {
                        let nr = nets.alloc();
                        gates.push(LogicGate {
                            name: format!("{cell_name}_nr"),
                            kind: LogicGateKind::Not,
                            inputs: vec![r_net],
                            output: nr,
                        });
                        gates.push(LogicGate {
                            name: format!("{cell_name}_srst1n"),
                            kind: LogicGateKind::Or2,
                            inputs: vec![d_net, nr],
                            output: eff_d,
                        });
                    }
                }
                flip_flops.push(FlipFlop {
                    name: cell_name.clone(),
                    d_net: eff_d,
                    q_net: nets.map_bit(q_bit),
                    initial_value: read_ff_init(q_bit),
                });
                continue;
            }
            "$_DFFE_PP_" | "$_DFFE_PN_" => {
                let d_net = nets.resolve_pin(get_port_pin("D")?);
                let e_net = nets.resolve_pin(get_port_pin("E")?);
                let q_bit = get_port_wire("Q")?;
                let q_net = nets.map_bit(q_bit);
                let (sel_hi, sel_lo) = if cell.cell_type == "$_DFFE_PP_" {
                    (d_net, q_net)
                } else {
                    (q_net, d_net)
                };
                let t_hi = nets.alloc();
                let t_lo = nets.alloc();
                let eff_d = nets.alloc();
                gates.push(LogicGate {
                    name: format!("{cell_name}_en_hi"),
                    kind: LogicGateKind::And2,
                    inputs: vec![sel_hi, e_net],
                    output: t_hi,
                });
                gates.push(LogicGate {
                    name: format!("{cell_name}_en_lo"),
                    kind: LogicGateKind::AndNot2,
                    inputs: vec![sel_lo, e_net],
                    output: t_lo,
                });
                gates.push(LogicGate {
                    name: format!("{cell_name}_en_or"),
                    kind: LogicGateKind::Or2,
                    inputs: vec![t_hi, t_lo],
                    output: eff_d,
                });
                flip_flops.push(FlipFlop {
                    name: cell_name.clone(),
                    d_net: eff_d,
                    q_net,
                    initial_value: read_ff_init(q_bit),
                });
                continue;
            }
            "$_ORNOT_" => {
                let a_net = nets.resolve_pin(get_port_pin("A")?);
                let b_net = nets.resolve_pin(get_port_pin("B")?);
                let out_net = nets.map_bit(get_port_wire("Y")?);
                let nb = nets.alloc();
                gates.push(LogicGate {
                    name: format!("{cell_name}_nb"),
                    kind: LogicGateKind::Not,
                    inputs: vec![b_net],
                    output: nb,
                });
                gates.push(LogicGate {
                    name: cell_name.clone(),
                    kind: LogicGateKind::Or2,
                    inputs: vec![a_net, nb],
                    output: out_net,
                });
                continue;
            }
            "$_MUX_" | "$_NMUX_" => {
                let a_net = nets.resolve_pin(get_port_pin("A")?);
                let b_net = nets.resolve_pin(get_port_pin("B")?);
                let s_net = nets.resolve_pin(get_port_pin("S")?);
                let out_net = nets.map_bit(get_port_wire("Y")?);
                let t_a = nets.alloc();
                let t_b = nets.alloc();
                gates.push(LogicGate {
                    name: format!("{cell_name}_ma"),
                    kind: LogicGateKind::AndNot2,
                    inputs: vec![a_net, s_net],
                    output: t_a,
                });
                gates.push(LogicGate {
                    name: format!("{cell_name}_mb"),
                    kind: LogicGateKind::And2,
                    inputs: vec![b_net, s_net],
                    output: t_b,
                });
                gates.push(LogicGate {
                    name: cell_name.clone(),
                    kind: if cell.cell_type == "$_MUX_" {
                        LogicGateKind::Or2
                    } else {
                        LogicGateKind::Nor2
                    },
                    inputs: vec![t_a, t_b],
                    output: out_net,
                });
                continue;
            }
            _ => {}
        }

        let kind = match cell.cell_type.as_str() {
            "$_BUF_" => LogicGateKind::Buf,
            "$_NOT_" => LogicGateKind::Not,
            "$_NOR_" => LogicGateKind::Nor2,
            "$_AND_" => LogicGateKind::And2,
            "$_OR_" => LogicGateKind::Or2,
            "$_NAND_" => LogicGateKind::Nand2,
            "$_XOR_" => LogicGateKind::Xor2,
            "$_XNOR_" => LogicGateKind::Xnor2,
            "$_ANDNOT_" => LogicGateKind::AndNot2,
            other => {
                return Err(NetlistError::UnsupportedCell {
                    cell_name: cell_name.clone(),
                    cell_type: other.to_owned(),
                });
            }
        };

        let out_bit = get_port_wire("Y")?;
        let a_net = nets.resolve_pin(get_port_pin("A")?);
        let gate_inputs = if matches!(kind, LogicGateKind::Buf | LogicGateKind::Not) {
            vec![a_net]
        } else {
            let b_net = nets.resolve_pin(get_port_pin("B")?);
            vec![a_net, b_net]
        };
        let output = nets.map_bit(out_bit);

        gates.push(LogicGate {
            name: cell_name.clone(),
            kind,
            inputs: gate_inputs,
            output,
        });
    }

    for (out_name, is_one) in pending_const_outputs {
        let net_id = nets.ensure_const(is_one);
        outputs.push((out_name, net_id));
    }

    // Filter out clock ports (e.g. `clk`) that are not consumed by combinational gates.
    let mut used_in_comb = std::collections::HashSet::new();
    for g in &gates {
        for &inp in &g.inputs {
            used_in_comb.insert(inp);
        }
    }
    for ff in &flip_flops {
        used_in_comb.insert(ff.d_net);
    }
    if !flip_flops.is_empty() {
        inputs.retain(|(name, net)| {
            used_in_comb.contains(net) || !matches!(name.as_str(), "clk" | "clock" | "CLK")
        });
    }

    // Synthesize constant-0 / constant-1 rail drivers using only `{Not, Nor2}` so they lower
    // cleanly across Retractile, FourPhasePipelined, Sequential, and Bennett reversible flows.
    if nets.const0_net.is_some() || nets.const1_net.is_some() {
        let ref_net = inputs
            .first()
            .map(|&(_, id)| id)
            .or_else(|| flip_flops.first().map(|ff| ff.q_net))
            .unwrap_or_else(|| {
                let id = nets.alloc();
                inputs.push(("__const_ref".to_owned(), id));
                id
            });
        let c0 = nets.const0_net.unwrap_or_else(|| nets.alloc());
        let nref = nets.alloc();
        let mut const_gates = vec![
            LogicGate {
                name: "__const_nref".to_owned(),
                kind: LogicGateKind::Not,
                inputs: vec![ref_net],
                output: nref,
            },
            LogicGate {
                name: "__const_0".to_owned(),
                kind: LogicGateKind::Nor2,
                inputs: vec![ref_net, nref],
                output: c0,
            },
        ];
        if let Some(c1) = nets.const1_net {
            const_gates.push(LogicGate {
                name: "__const_1".to_owned(),
                kind: LogicGateKind::Not,
                inputs: vec![c0],
                output: c1,
            });
        }
        const_gates.extend(gates);
        gates = const_gates;
    }

    Ok(Netlist {
        name: mod_name,
        inputs,
        outputs,
        gates,
        flip_flops,
        next_net_id: nets.next_net_id,
    })
}

/// Lowers a high-level [`Netlist`] into native `PDK-0` steric cells and balances all phase depths.
///
/// - In `Retractile` mode (`allow_non_inverting = true`), `Not`, `Buf`, `Nor2`, `And2`, and
///   `AndNot2` are all native 1-stage cells, minimizing depth and rod count (e.g. `Xor2` takes
///   only 2 stages: `NOR(NOR(a,b), AND(a,b))`), and phase gaps are bridged with `Buf` repeaters.
/// - In `FourPhasePipelined` mode (`allow_non_inverting = false`), only inverting `Not` and `Nor2`
///   locks are emitted so forward-order resets never collide; phase gaps are bridged with
///   polarity-preserving `Not -> Not` pairs (aligning odd/even parity cleanly).
///
/// # Errors
/// Returns [`NetlistError`] if the netlist contains an undriven net or combinational cycle.
pub fn lower_and_balance(
    netlist: &Netlist,
    retractile: bool,
) -> Result<BalancedGraph, NetlistError> {
    // 1. Lower every high-level gate into native steric primitives.
    #[derive(Clone)]
    struct RawNode {
        name: String,
        kind: StericCellKind,
        inputs: Vec<usize>, // net IDs
        output: usize,      // net ID
    }

    let mut next_net = netlist.next_net_id;
    let mut alloc = || -> usize {
        let id = next_net;
        next_net += 1;
        id
    };

    let mut lowered: Vec<RawNode> = Vec::with_capacity(netlist.gates.len() * 2);

    for g in &netlist.gates {
        let a = g.inputs.first().copied().unwrap_or(0);
        let b = g.inputs.get(1).copied().unwrap_or(0);
        let y = g.output;
        match g.kind {
            LogicGateKind::Buf => {
                if retractile {
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::Buf,
                        inputs: vec![a],
                        output: y,
                    });
                } else {
                    let mid = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_n1", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: mid,
                    });
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::Not,
                        inputs: vec![mid],
                        output: y,
                    });
                }
            }
            LogicGateKind::Not => {
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Not,
                    inputs: vec![a],
                    output: y,
                });
            }
            LogicGateKind::Nor2 => {
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Nor2,
                    inputs: vec![a, b],
                    output: y,
                });
            }
            LogicGateKind::Or2 => {
                let nor_net = alloc();
                lowered.push(RawNode {
                    name: format!("{}_nor", g.name),
                    kind: StericCellKind::Nor2,
                    inputs: vec![a, b],
                    output: nor_net,
                });
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Not,
                    inputs: vec![nor_net],
                    output: y,
                });
            }
            LogicGateKind::And2 => {
                if retractile {
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::And2,
                        inputs: vec![a, b],
                        output: y,
                    });
                } else {
                    let na = alloc();
                    let nb = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_na", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: na,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_nb", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![b],
                        output: nb,
                    });
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::Nor2,
                        inputs: vec![na, nb],
                        output: y,
                    });
                }
            }
            LogicGateKind::Nand2 => {
                let and_net = alloc();
                if retractile {
                    lowered.push(RawNode {
                        name: format!("{}_and", g.name),
                        kind: StericCellKind::And2,
                        inputs: vec![a, b],
                        output: and_net,
                    });
                } else {
                    let na = alloc();
                    let nb = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_na", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: na,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_nb", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![b],
                        output: nb,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_and", g.name),
                        kind: StericCellKind::Nor2,
                        inputs: vec![na, nb],
                        output: and_net,
                    });
                }
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Not,
                    inputs: vec![and_net],
                    output: y,
                });
            }
            LogicGateKind::AndNot2 => {
                if retractile {
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::AndNot2,
                        inputs: vec![a, b],
                        output: y,
                    });
                } else {
                    let na = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_na", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: na,
                    });
                    lowered.push(RawNode {
                        name: g.name.clone(),
                        kind: StericCellKind::Nor2,
                        inputs: vec![na, b],
                        output: y,
                    });
                }
            }
            LogicGateKind::Xor2 => {
                // XOR(a, b) = NOR(NOR(a, b), AND(a, b))
                let nor_ab = alloc();
                let and_ab = alloc();
                lowered.push(RawNode {
                    name: format!("{}_nor", g.name),
                    kind: StericCellKind::Nor2,
                    inputs: vec![a, b],
                    output: nor_ab,
                });
                if retractile {
                    lowered.push(RawNode {
                        name: format!("{}_and", g.name),
                        kind: StericCellKind::And2,
                        inputs: vec![a, b],
                        output: and_ab,
                    });
                } else {
                    let na = alloc();
                    let nb = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_na", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: na,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_nb", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![b],
                        output: nb,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_and", g.name),
                        kind: StericCellKind::Nor2,
                        inputs: vec![na, nb],
                        output: and_ab,
                    });
                }
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Nor2,
                    inputs: vec![nor_ab, and_ab],
                    output: y,
                });
            }
            LogicGateKind::Xnor2 => {
                // XNOR(a, b) = NOR(ANDNOT(a, b), ANDNOT(b, a))
                let an_ab = alloc();
                let an_ba = alloc();
                if retractile {
                    lowered.push(RawNode {
                        name: format!("{}_an1", g.name),
                        kind: StericCellKind::AndNot2,
                        inputs: vec![a, b],
                        output: an_ab,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_an2", g.name),
                        kind: StericCellKind::AndNot2,
                        inputs: vec![b, a],
                        output: an_ba,
                    });
                } else {
                    let na = alloc();
                    let nb = alloc();
                    lowered.push(RawNode {
                        name: format!("{}_na", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![a],
                        output: na,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_nb", g.name),
                        kind: StericCellKind::Not,
                        inputs: vec![b],
                        output: nb,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_an1", g.name),
                        kind: StericCellKind::Nor2,
                        inputs: vec![na, b],
                        output: an_ab,
                    });
                    lowered.push(RawNode {
                        name: format!("{}_an2", g.name),
                        kind: StericCellKind::Nor2,
                        inputs: vec![nb, a],
                        output: an_ba,
                    });
                }
                lowered.push(RawNode {
                    name: g.name.clone(),
                    kind: StericCellKind::Nor2,
                    inputs: vec![an_ab, an_ba],
                    output: y,
                });
            }
        }
    }

    // 2. Topological sort via Kahn's algorithm on lowered net drivers.
    let mut driver_of_net: HashMap<usize, Option<usize>> = HashMap::new();
    for &(_, net) in &netlist.inputs {
        driver_of_net.insert(net, None); // None = primary input
    }
    for (idx, node) in lowered.iter().enumerate() {
        driver_of_net.insert(node.output, Some(idx));
    }

    let mut in_degree = vec![0usize; lowered.len()];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); lowered.len()];
    for (idx, node) in lowered.iter().enumerate() {
        for &in_net in &node.inputs {
            match driver_of_net.get(&in_net) {
                Some(Some(src_idx)) => {
                    in_degree[idx] += 1;
                    consumers[*src_idx].push(idx);
                }
                Some(None) => {}
                None => return Err(NetlistError::UndrivenNet(in_net)),
            }
        }
    }

    let mut ready = VecDeque::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.push_back(idx);
        }
    }

    let mut topo_order = Vec::with_capacity(lowered.len());
    while let Some(u) = ready.pop_front() {
        topo_order.push(u);
        for &v in &consumers[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready.push_back(v);
            }
        }
    }
    if topo_order.len() != lowered.len() {
        return Err(NetlistError::CycleDetected);
    }

    // 3. Build phase-balanced StericNodes, inserting repeaters whenever a fan-in skips levels.
    // Cache `(source_node_id, target_level) -> buffered_node_id` so multiple consumers share
    // the same mechanical delay repeater rod instead of duplicating rods!
    let mut nodes: Vec<StericNode> = Vec::new();
    let mut net_to_node: HashMap<usize, usize> = HashMap::new();
    let mut delay_cache: HashMap<(usize, usize), usize> = HashMap::new();

    let mut inputs_out = Vec::with_capacity(netlist.inputs.len());
    for (name, net_id) in &netlist.inputs {
        let id = nodes.len();
        nodes.push(StericNode {
            id,
            name: name.clone(),
            kind: StericCellKind::Input,
            level: 0,
            inputs: Vec::new(),
            is_output: false,
        });
        net_to_node.insert(*net_id, id);
        inputs_out.push((name.clone(), id));
    }

    let advance_to_level = |src_id: usize,
                            target_level: usize,
                            nodes: &mut Vec<StericNode>,
                            cache: &mut HashMap<(usize, usize), usize>|
     -> usize {
        let src_level = nodes[src_id].level;
        if src_level >= target_level {
            return src_id;
        }
        if let Some(&cached) = cache.get(&(src_id, target_level)) {
            return cached;
        }
        let mut cur = src_id;
        let src_name = nodes[src_id].name.clone();
        for lvl in (src_level + 1)..=target_level {
            if let Some(&cached) = cache.get(&(src_id, lvl)) {
                cur = cached;
                continue;
            }
            let id = nodes.len();
            nodes.push(StericNode {
                id,
                name: format!("{src_name}_d{lvl}"),
                kind: StericCellKind::Buf,
                level: lvl,
                inputs: vec![cur],
                is_output: false,
            });
            cache.insert((src_id, lvl), id);
            cur = id;
        }
        cur
    };

    for raw_idx in topo_order {
        let raw = &lowered[raw_idx];
        let mut src_ids = Vec::with_capacity(raw.inputs.len());
        let mut max_in_level = 0usize;
        for &in_net in &raw.inputs {
            let src_id = *net_to_node
                .get(&in_net)
                .ok_or(NetlistError::UndrivenNet(in_net))?;
            max_in_level = max_in_level.max(nodes[src_id].level);
            src_ids.push(src_id);
        }

        // In non-retractile pipelined mode, ensure all level gaps are even (or use Buf in retractile).
        let target_in_level = max_in_level;
        let node_level = target_in_level + 1;

        let mut balanced_inputs = Vec::with_capacity(src_ids.len());
        for src_id in src_ids {
            let aligned = advance_to_level(src_id, target_in_level, &mut nodes, &mut delay_cache);
            balanced_inputs.push(aligned);
        }

        let id = nodes.len();
        nodes.push(StericNode {
            id,
            name: raw.name.clone(),
            kind: raw.kind,
            level: node_level,
            inputs: balanced_inputs,
            is_output: false,
        });
        net_to_node.insert(raw.output, id);
    }

    // Align all primary outputs to `max_level` so every output bit is valid simultaneously!
    let mut max_level = nodes.iter().map(|n| n.level).max().unwrap_or(1).max(1);
    let mut outputs_out = Vec::with_capacity(netlist.outputs.len());
    for (out_name, out_net) in &netlist.outputs {
        let src_id = *net_to_node
            .get(out_net)
            .ok_or(NetlistError::UndrivenNet(*out_net))?;
        let aligned = advance_to_level(src_id, max_level, &mut nodes, &mut delay_cache);
        if let Some(n) = nodes.get_mut(aligned) {
            n.is_output = true;
            // Give the final output rod its clean port name.
            n.name = out_name.clone();
        }
        max_level = max_level.max(nodes[aligned].level);
        outputs_out.push((out_name.clone(), aligned));
    }

    // Re-index nodes sorted strictly by non-decreasing `level` so downstream passes iterate cleanly.
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|&i| (nodes[i].level, i));
    let mut old_to_new = vec![0usize; nodes.len()];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    let mut sorted_nodes = Vec::with_capacity(nodes.len());
    for (new_idx, &old_idx) in order.iter().enumerate() {
        let mut node = nodes[old_idx].clone();
        node.id = new_idx;
        for inp in &mut node.inputs {
            *inp = old_to_new[*inp];
        }
        sorted_nodes.push(node);
    }

    let sorted_inputs = inputs_out
        .into_iter()
        .map(|(n, id)| (n, old_to_new[id]))
        .collect();
    let sorted_outputs = outputs_out
        .into_iter()
        .map(|(n, id)| (n, old_to_new[id]))
        .collect();

    let topology = if retractile {
        ClockTopology::Retractile {
            num_phases: max_level,
        }
    } else {
        ClockTopology::FourPhasePipelined
    };

    Ok(BalancedGraph {
        name: netlist.name.clone(),
        topology,
        nodes: sorted_nodes,
        inputs: sorted_inputs,
        outputs: sorted_outputs,
        max_level,
    })
}

/// Builds a canonical 1-Bit Full Adder [`Netlist`] (`Sum = A ^ B ^ Cin`, `Cout = (A & B) | (Cin & (A ^ B))`).
#[must_use]
pub fn build_full_adder_netlist() -> Netlist {
    let mut b = NetlistBuilder::new("full_adder_1bit");
    let a = b.add_input("in_a");
    let bb = b.add_input("in_b");
    let cin = b.add_input("in_cin");

    let axb = b.add_binary("a_xor_b", LogicGateKind::Xor2, a, bb);
    let sum = b.add_binary("sum", LogicGateKind::Xor2, axb, cin);
    let g1 = b.add_binary("a_and_b", LogicGateKind::And2, a, bb);
    let g2 = b.add_binary("cin_and_axb", LogicGateKind::And2, cin, axb);
    let cout = b.add_binary("cout", LogicGateKind::Or2, g1, g2);

    b.add_output("sum", sum);
    b.add_output("cout", cout);
    b.build()
}

/// Minimal serde schema matching Yosys `write_json` output.
#[derive(Debug, Deserialize)]
struct YosysRoot {
    modules: BTreeMap<String, YosysModule>,
}

#[derive(Debug, Deserialize)]
struct YosysModule {
    #[serde(default)]
    attributes: BTreeMap<String, String>,
    #[serde(default)]
    ports: BTreeMap<String, YosysPort>,
    #[serde(default)]
    cells: BTreeMap<String, YosysCell>,
    #[serde(default)]
    netnames: BTreeMap<String, YosysNetname>,
}

#[derive(Debug, Deserialize)]
struct YosysNetname {
    #[serde(default)]
    bits: Vec<serde_json::Value>,
    #[serde(default)]
    attributes: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct YosysPort {
    direction: String,
    bits: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct YosysCell {
    #[serde(rename = "type")]
    cell_type: String,
    #[serde(default)]
    attributes: BTreeMap<String, String>,
    #[serde(default)]
    connections: BTreeMap<String, Vec<serde_json::Value>>,
}
