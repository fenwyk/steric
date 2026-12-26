//! Automatic I/O pin & multi-bit bus discovery for any [`CircuitSpec`].
//!
//! Scans `RodRole::Input`, `RodRole::Output`, and sequential Level-0 dual-rail state registers
//! so any loaded JSON circuit or live-compiled Verilog module immediately gets interactive
//! input toggles and live decoded output bus readouts with zero hardcoded preset wiring.

use std::collections::{BTreeMap, HashMap, HashSet};

use steric_sim::{CircuitSpec, RodRole, RodSnapshot, SimWorld};

/// Physical rod binding for a single logical bit (either single-rail or dual-rail with fan-out).
#[derive(Debug, Clone)]
pub struct LogicalBit {
    /// Clean logical pin name (e.g. `"in_a"`, `"imm0"`, `"q2"`).
    pub name: String,
    /// Bit index within its bus (`0` for scalars).
    pub bit_index: usize,
    /// Positive-rail rod indices (1 for normal pins, >1 when fan-out clones exist).
    pub pos_rods: Vec<usize>,
    /// Complement negative-rail rod indices (empty for single-rail pins).
    pub neg_rods: Vec<usize>,
}

impl LogicalBit {
    /// Current live Boolean value decoded from rod snapshots (`None` if transitioning/resetting).
    pub fn decode(&self, snap_at: &impl Fn(usize) -> Option<RodSnapshot>) -> Option<bool> {
        let pos_idx = *self.pos_rods.first()?;
        let qp = snap_at(pos_idx)?.q;
        if let Some(&neg_idx) = self.neg_rods.first() {
            let qn = snap_at(neg_idx)?.q;
            if qp > 0.6 && qn < 0.4 {
                Some(true)
            } else if qp < 0.4 && qn > 0.6 {
                Some(false)
            } else {
                None
            }
        } else if qp > 0.75 {
            Some(true)
        } else if qp < 0.25 {
            Some(false)
        } else {
            None
        }
    }

    /// Reads the initial logical value from a [`CircuitSpec`].
    pub fn initial_value(&self, spec: &CircuitSpec) -> bool {
        self.pos_rods
            .first()
            .and_then(|&i| spec.rods.get(i))
            .is_some_and(|r| r.initial_q > 0.5)
    }

    /// Drives this logical input bit live in a running [`SimWorld`].
    ///
    /// When the coupled 6-DOF hexapod actuator is enabled on `world`, queues physical steric push
    /// toggles for each rail rod; otherwise updates direct `ConstantTarget` springs immediately.
    pub fn set_live(&self, world: &mut SimWorld, value: bool) {
        let q_pos = if value { 1.0 } else { 0.0 };
        for &pi in &self.pos_rods {
            world.queue_hexapod_rod_toggle(pi, q_pos);
        }
        for &ni in &self.neg_rods {
            world.queue_hexapod_rod_toggle(ni, 1.0 - q_pos);
        }
    }

    /// Applies this logical input bit directly to a [`CircuitSpec`] before building `SimWorld`.
    pub fn apply_to_spec(&self, spec: &mut CircuitSpec, value: bool) {
        let q_pos = if value { 1.0 } else { 0.0 };
        for &pi in &self.pos_rods {
            if let Some(r) = spec.rods.get_mut(pi) {
                r.initial_q = q_pos;
            }
            for d in &mut spec.drives {
                if d.rod == pi {
                    d.constant_target = q_pos;
                }
            }
        }
        for &ni in &self.neg_rods {
            if let Some(r) = spec.rods.get_mut(ni) {
                r.initial_q = 1.0 - q_pos;
            }
            for d in &mut spec.drives {
                if d.rod == ni {
                    d.constant_target = 1.0 - q_pos;
                }
            }
        }
    }
}

/// A logical port or grouped multi-bit bus (`width == 1` for scalars, `width > 1` for buses).
#[derive(Debug, Clone)]
pub struct PinBus {
    /// Clean bus name (`"imm"`, `"op"`, `"q"`, `"in_a"`, `"sum"`).
    pub name: String,
    /// Bits ordered LSB-first (`bits[0]` = bit 0, `bits[width - 1]` = MSB).
    pub bits: Vec<LogicalBit>,
}

impl PinBus {
    /// Width of the bus in bits.
    #[must_use]
    pub fn width(&self) -> usize {
        self.bits.len()
    }

    /// Display header such as `"imm[3:0]"` or `"in_a"`.
    #[must_use]
    pub fn display_name(&self) -> String {
        if self.bits.len() > 1 {
            format!("{}[{}:0]", self.name, self.bits.len() - 1)
        } else {
            self.name.clone()
        }
    }

    /// Decodes the full bus unsigned value if every bit is settled (`None` if any bit is mid-transition).
    pub fn decode_u64(&self, snap_at: &impl Fn(usize) -> Option<RodSnapshot>) -> Option<u64> {
        let mut val = 0u64;
        for (i, bit) in self.bits.iter().enumerate() {
            if bit.decode(snap_at)? && i < 64 {
                val |= 1u64 << i;
            }
        }
        Some(val)
    }
}

/// Complete discovered input and output bus map for the active [`CircuitSpec`].
#[derive(Debug, Clone, Default)]
pub struct CircuitPinMap {
    /// Discovered interactive input buses & scalars.
    pub inputs: Vec<PinBus>,
    /// Discovered live output buses & scalars (including sequential state registers).
    pub outputs: Vec<PinBus>,
    /// Current user-selected logical values for each input bit keyed by `LogicalBit::name`.
    pub input_values: HashMap<String, bool>,
}

impl CircuitPinMap {
    /// Inspects `spec` and automatically discovers all logical inputs and outputs.
    #[must_use]
    pub fn from_spec(spec: &CircuitSpec) -> Self {
        let inputs = discover_inputs(spec);
        let outputs = discover_outputs(spec);
        let mut input_values = HashMap::new();
        for bus in &inputs {
            for bit in &bus.bits {
                input_values.insert(bit.name.clone(), bit.initial_value(spec));
            }
        }
        Self {
            inputs,
            outputs,
            input_values,
        }
    }

    /// Toggles an input bit by logical pin name and drives it live in `world`.
    pub fn toggle_input_live(&mut self, world: &mut SimWorld, pin_name: &str) -> Option<bool> {
        let next = !self.input_values.get(pin_name).copied().unwrap_or(false);
        self.set_input_live(world, pin_name, next);
        Some(next)
    }

    /// Sets an input bit by logical pin name and drives it live in `world`.
    pub fn set_input_live(&mut self, world: &mut SimWorld, pin_name: &str, value: bool) {
        self.input_values.insert(pin_name.to_owned(), value);
        for bus in &self.inputs {
            for bit in &bus.bits {
                if bit.name == pin_name {
                    bit.set_live(world, value);
                }
            }
        }
    }

    /// Sets all bits of a multi-bit input bus atomically from an unsigned integer value and
    /// drives every underlying rod live in `world`.
    pub fn set_bus_value_live(&mut self, world: &mut SimWorld, bus_name: &str, value: u64) {
        let mut updates: Vec<(String, bool)> = Vec::new();
        for bus in &self.inputs {
            if bus.name != bus_name {
                continue;
            }
            for bit in &bus.bits {
                let on = bit.bit_index < 64 && ((value >> bit.bit_index) & 1) != 0;
                bit.set_live(world, on);
                updates.push((bit.name.clone(), on));
            }
        }
        for (name, on) in updates {
            self.input_values.insert(name, on);
        }
    }

    /// Reads the current value of an input bit.
    #[must_use]
    pub fn input_value(&self, pin_name: &str) -> bool {
        self.input_values.get(pin_name).copied().unwrap_or(false)
    }
}

/// Strips dual-rail `_p` / `_n` and fan-out `_fo<N>` suffixes, returning `(base_name, is_neg, is_dual_rail)`.
fn strip_rail_suffix(raw: &str) -> (&str, bool, bool) {
    // Handle fan-out clones like `op0_p_fo1` or `imm2_n_fo0`
    let trimmed = if let Some(fo_pos) = raw.rfind("_fo") {
        let after = &raw[fo_pos + 3..];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_digit()) {
            &raw[..fo_pos]
        } else {
            raw
        }
    } else {
        raw
    };

    if let Some(base) = trimmed.strip_suffix("_p") {
        (base, false, true)
    } else if let Some(base) = trimmed.strip_suffix("_n") {
        (base, true, true)
    } else {
        (trimmed, false, false)
    }
}

/// Splits a pin name like `"imm3"`, `"q0"`, or `"r0_2"` into `(bus_prefix, bit_index)`.
/// Returns `None` for scalar names without a trailing bit index (e.g. `"in_a"`, `"sum"`, `"b0_p0"`).
fn split_bus_index(name: &str) -> Option<(String, usize)> {
    // Avoid misclassifying shift-register stage names like `b0_p0` as a `b0_p` bus.
    if name.contains("_p") {
        return None;
    }
    let digit_start = name
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    if digit_start == 0 || digit_start >= name.len() {
        return None;
    }
    let prefix = name[..digit_start].trim_end_matches('_');
    if prefix.is_empty() {
        return None;
    }
    let bit_idx: usize = name[digit_start..].parse().ok()?;
    if bit_idx >= 32 {
        return None;
    }
    Some((prefix.to_owned(), bit_idx))
}

fn discover_inputs(spec: &CircuitSpec) -> Vec<PinBus> {
    let mut order: Vec<String> = Vec::new();
    let mut rails: HashMap<String, (Vec<usize>, Vec<usize>)> = HashMap::new();

    for (idx, rod) in spec.rods.iter().enumerate() {
        if rod.role != RodRole::Input {
            continue;
        }
        let (base, is_neg, _) = strip_rail_suffix(&rod.name);
        if !rails.contains_key(base) {
            order.push(base.to_owned());
        }
        let entry = rails.entry(base.to_owned()).or_default();
        if is_neg {
            entry.1.push(idx);
        } else {
            entry.0.push(idx);
        }
    }

    group_bits_into_buses(&order, &rails)
}

fn is_synthesized_gate_temp(name: &str) -> bool {
    let base = name
        .strip_suffix("_p")
        .or_else(|| name.strip_suffix("_n"))
        .unwrap_or(name);
    for prefix in ["not_", "and_", "or_", "xor_", "nand_", "nor_", "xnor_"] {
        if let Some(rest) = base.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

fn discover_outputs(spec: &CircuitSpec) -> Vec<PinBus> {
    let mut order: Vec<String> = Vec::new();
    let mut rails: HashMap<String, (Vec<usize>, Vec<usize>)> = HashMap::new();
    let mut seen_bases: HashSet<String> = HashSet::new();

    // 1. Explicit `RodRole::Output` pins (combinational outputs, shift register taps, etc.).
    let mut neg_lookup: HashMap<&str, usize> = HashMap::new();
    for (idx, rod) in spec.rods.iter().enumerate() {
        if let Some(base) = rod.name.strip_suffix("_n")
            && !base.contains("_fo")
        {
            neg_lookup.entry(base).or_insert(idx);
        }
    }

    for (idx, rod) in spec.rods.iter().enumerate() {
        if rod.role != RodRole::Output || rod.name.starts_with("zbridge_") {
            continue;
        }
        let (base, is_neg, _) = strip_rail_suffix(&rod.name);
        if seen_bases.insert(base.to_owned()) {
            order.push(base.to_owned());
        }
        let entry = rails.entry(base.to_owned()).or_default();
        if is_neg {
            entry.1.push(idx);
        } else {
            entry.0.push(idx);
            if entry.1.is_empty()
                && let Some(&neg_idx) = neg_lookup.get(base)
            {
                entry.1.push(neg_idx);
            }
        }
    }

    // 2. Sequential Level-0 dual-rail state registers (`<name>_p` + `<name>_n` at phase 0)
    //    such as `q0..q3`, `acc0..acc3`, `r0_0..r0_3`, `r1_0..r1_3` in sequential PDK-0/PDK-1 layouts.
    let mut pos_by_base: HashMap<String, usize> = HashMap::new();
    let mut neg_by_base: HashMap<String, usize> = HashMap::new();
    let mut state_order: Vec<String> = Vec::new();

    for (idx, rod) in spec.rods.iter().enumerate() {
        if rod.role != RodRole::Logic || rod.phase != 0 {
            continue;
        }
        // Skip internal delay/gate/fan-out/2-tier Z-bridge/Verilog temp gate helper rods.
        if rod.name.contains("_fo")
            || is_synthesized_gate_temp(&rod.name)
            || rod.name.starts_with("zbridge_")
            || rod.name.starts_with("d1_")
            || rod.name.starts_with("d2_")
            || rod.name.starts_with("d3_")
            || rod.name.starts_with("t_")
            || rod.name.starts_with("g_")
            || rod.name.starts_with("add_")
            || rod.name.starts_with("sub_")
            || rod.name.starts_with("m_")
            || rod.name.starts_with("c_")
        {
            continue;
        }
        if let Some(base) = rod.name.strip_suffix("_p") {
            if !pos_by_base.contains_key(base) {
                state_order.push(base.to_owned());
            }
            pos_by_base.insert(base.to_owned(), idx);
        } else if let Some(base) = rod.name.strip_suffix("_n") {
            neg_by_base.insert(base.to_owned(), idx);
        }
    }

    for base in state_order {
        if seen_bases.contains(&base) {
            continue;
        }
        if let (Some(&pi), Some(&ni)) = (pos_by_base.get(&base), neg_by_base.get(&base)) {
            seen_bases.insert(base.clone());
            order.push(base.clone());
            rails.insert(base, (vec![pi], vec![ni]));
        }
    }

    group_bits_into_buses(&order, &rails)
}

fn group_bits_into_buses(
    order: &[String],
    rails: &HashMap<String, (Vec<usize>, Vec<usize>)>,
) -> Vec<PinBus> {
    // First pass: check which prefixes have >= 2 distinct contiguous bits starting at 0.
    let mut candidates: HashMap<String, BTreeMap<usize, String>> = HashMap::new();
    for name in order {
        if let Some((prefix, bit_idx)) = split_bus_index(name) {
            candidates
                .entry(prefix)
                .or_default()
                .insert(bit_idx, name.clone());
        }
    }

    let valid_buses: HashSet<String> = candidates
        .iter()
        .filter(|(_, bits)| bits.len() >= 2 && bits.contains_key(&0))
        .map(|(prefix, _)| prefix.clone())
        .collect();

    let mut emitted_buses: HashSet<String> = HashSet::new();
    let mut result: Vec<PinBus> = Vec::new();

    for name in order {
        if let Some((prefix, _)) = split_bus_index(name)
            && valid_buses.contains(&prefix)
        {
            if emitted_buses.insert(prefix.clone())
                && let Some(bit_map) = candidates.get(&prefix)
            {
                let mut bits = Vec::with_capacity(bit_map.len());
                for (&bit_idx, pin_name) in bit_map {
                    if let Some((pos_rods, neg_rods)) = rails.get(pin_name) {
                        bits.push(LogicalBit {
                            name: pin_name.clone(),
                            bit_index: bit_idx,
                            pos_rods: pos_rods.clone(),
                            neg_rods: neg_rods.clone(),
                        });
                    }
                }
                if !bits.is_empty() {
                    result.push(PinBus { name: prefix, bits });
                }
            }
            continue;
        }

        if let Some((pos_rods, neg_rods)) = rails.get(name) {
            result.push(PinBus {
                name: name.clone(),
                bits: vec![LogicalBit {
                    name: name.clone(),
                    bit_index: 0,
                    pos_rods: pos_rods.clone(),
                    neg_rods: neg_rods.clone(),
                }],
            });
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_eda::{
        SequentialPdk, VERILOG_TEMPLATES, VerilogCompileOptions, compile_verilog_to_circuit,
        synthesize_alu_cpu_4bit, synthesize_mini_risc_4bit,
    };
    use steric_sim::{MaterialPreset, PresetCircuit, build_preset_circuit};

    #[test]
    fn discovers_scalar_pins_on_nor_gate() {
        let spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let pins = CircuitPinMap::from_spec(&spec);
        let in_names: Vec<&str> = pins.inputs.iter().map(|b| b.name.as_str()).collect();
        let out_names: Vec<&str> = pins.outputs.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(in_names, vec!["in_a", "in_b"]);
        assert_eq!(out_names, vec!["out_y"]);
    }

    #[test]
    fn discovers_dual_rail_buses_on_4bit_alu_cpu() {
        let layout =
            synthesize_alu_cpu_4bit(MaterialPreset::DiamondNm, 200.0, SequentialPdk::Pdk1Rotary)
                .unwrap_or_else(|e| unreachable!("alu synth failed: {e}"));
        let pins = CircuitPinMap::from_spec(&layout.spec);
        let in_buses: Vec<(String, usize)> = pins
            .inputs
            .iter()
            .map(|b| (b.name.clone(), b.width()))
            .collect();
        assert!(in_buses.contains(&("op".to_owned(), 2)), "{in_buses:?}");
        assert!(in_buses.contains(&("imm".to_owned(), 4)), "{in_buses:?}");
        assert!(
            pins.outputs.iter().any(|b| b.width() == 4),
            "expected 4-bit output bus, got {:?}",
            pins.outputs
        );
    }

    #[test]
    fn discovers_buses_on_mini_risc_and_compiled_verilog() {
        let risc =
            synthesize_mini_risc_4bit(MaterialPreset::DiamondNm, 200.0, SequentialPdk::Pdk1Rotary)
                .unwrap_or_else(|e| unreachable!("risc synth failed: {e}"));
        let risc_pins = CircuitPinMap::from_spec(&risc.spec);
        assert!(
            !risc_pins.outputs.is_empty(),
            "expected discovered output/register buses on mini_risc"
        );

        // Compiled 4-bit accumulator Verilog template (`inc[3:0]` -> `q[3:0]`).
        let acc_tpl = &VERILOG_TEMPLATES[3];
        let compiled = compile_verilog_to_circuit(acc_tpl.source, VerilogCompileOptions::default())
            .unwrap_or_else(|e| unreachable!("verilog synth failed: {e}"));
        let acc_pins = CircuitPinMap::from_spec(&compiled.spec);
        assert!(
            acc_pins
                .inputs
                .iter()
                .any(|b| b.name == "inc" && b.width() == 4),
            "expected inc[3:0] input bus, got {:?}",
            acc_pins.inputs
        );
        assert!(
            acc_pins
                .outputs
                .iter()
                .any(|b| b.name == "q" && b.width() == 4),
            "expected q[3:0] output bus, got {:?}",
            acc_pins.outputs
        );
    }
}
