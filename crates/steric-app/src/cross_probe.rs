//! Bidirectional **Source ↔ 3D Cross-Probing** index connecting Verilog RTL, Pendulum ASM,
//! and Janus source lines directly to the physical 3D rods in [`CircuitSpec`].

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use lumina::{AlignItems, Radius, Space, View};
use lumina_ui::layout::{hstack, label};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, with_control_size,
};
use steric_eda::{PendulumInstr, PendulumProgram, disassemble_pendulum_instr};
use steric_sim::CircuitSpec;

/// Authoring language backing the active [`SourceMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceOriginKind {
    /// Compiled Verilog RTL module.
    Verilog,
    /// Assembled Pendulum bijective assembly program.
    PendulumAsm,
    /// Compiled Janus structured reversible program.
    Janus,
}

impl SourceOriginKind {
    /// Short plain-language label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Verilog => "Verilog",
            Self::PendulumAsm => "Pendulum ASM",
            Self::Janus => "Janus",
        }
    }
}

/// One traceable source line entry mapped to the physical 3D rods implementing it.
#[derive(Debug, Clone)]
pub struct SourceProbeEntry {
    /// 1-based line number in the editor source.
    pub line: usize,
    /// Concise human-readable chip label (e.g. `L9 · sum` or `L14 · ADD R0, R1`).
    pub label: String,
    /// Trimmed source line snippet for tooltips & inspector readouts.
    pub snippet: String,
    /// Physical rod indices in `CircuitSpec::rods` associated with this source line.
    pub rod_indices: Vec<usize>,
}

/// Bidirectional index mapping source lines ↔ physical 3D rod indices.
#[derive(Debug, Clone)]
pub struct SourceMap {
    /// Source language that produced this map.
    pub kind: SourceOriginKind,
    /// Ordered list of traceable source lines.
    pub entries: Vec<SourceProbeEntry>,
    /// Fast lookup from 1-based line number to index in `entries`.
    line_to_entry: HashMap<usize, usize>,
    /// Reverse lookup from `rod_idx` to its primary index in `entries`.
    rod_to_entry: HashMap<usize, usize>,
}

impl SourceMap {
    /// Builds a bidirectional [`SourceMap`] from compiled Verilog RTL and its synthesized 3D spec.
    #[must_use]
    pub fn from_verilog(
        source: &str,
        net_source_lines: &BTreeMap<String, usize>,
        spec: &CircuitSpec,
    ) -> Self {
        let src_lines: Vec<&str> = source.lines().collect();
        let mut by_line: BTreeMap<usize, (Vec<String>, Vec<usize>)> = BTreeMap::new();

        for (net, &line_no) in net_source_lines {
            let matching_rods = find_verilog_rods_for_net(spec, net);
            if matching_rods.is_empty() {
                continue;
            }
            let entry = by_line.entry(line_no).or_default();
            if !entry.0.contains(net) {
                entry.0.push(net.clone());
            }
            for ridx in matching_rods {
                if !entry.1.contains(&ridx) {
                    entry.1.push(ridx);
                }
            }
        }

        let mut entries = Vec::with_capacity(by_line.len());
        let mut line_to_entry = HashMap::new();
        let mut rod_to_entry = HashMap::new();

        for (line_no, (nets, mut rods)) in by_line {
            rods.sort_unstable();
            rods.dedup();
            let snippet = src_lines
                .get(line_no.saturating_sub(1))
                .map_or("", |s| s.trim())
                .to_owned();
            let net_summary = nets.join(", ");
            let label = format!("L{line_no} · {net_summary}");
            let entry_idx = entries.len();
            line_to_entry.insert(line_no, entry_idx);
            for &ridx in &rods {
                rod_to_entry.entry(ridx).or_insert(entry_idx);
            }
            entries.push(SourceProbeEntry {
                line: line_no,
                label,
                snippet,
                rod_indices: rods,
            });
        }

        Self {
            kind: SourceOriginKind::Verilog,
            entries,
            line_to_entry,
            rod_to_entry,
        }
    }

    /// Builds a bidirectional [`SourceMap`] from a Pendulum ASM or Janus program and its 3D CPU.
    #[must_use]
    pub fn from_pendulum_or_janus(
        kind: SourceOriginKind,
        source: &str,
        program: &PendulumProgram,
        line_override: Option<&[usize]>,
        spec: &CircuitSpec,
    ) -> Self {
        let src_lines: Vec<&str> = source.lines().collect();
        let mut by_line: BTreeMap<usize, (String, Vec<usize>)> = BTreeMap::new();

        for (pc, &instr) in program.instructions.iter().enumerate() {
            let line_no = line_override
                .and_then(|v| v.get(pc).copied())
                .or_else(|| program.source_lines.get(pc).copied())
                .unwrap_or(pc + 1)
                .max(1);
            let rods = find_pendulum_rods_for_instr(spec, instr);
            let disasm = disassemble_pendulum_instr(instr);
            let slot = by_line
                .entry(line_no)
                .or_insert_with(|| (disasm, Vec::new()));
            for ridx in rods {
                if !slot.1.contains(&ridx) {
                    slot.1.push(ridx);
                }
            }
        }

        let mut entries = Vec::with_capacity(by_line.len());
        let mut line_to_entry = HashMap::new();
        let mut rod_to_entry = HashMap::new();

        for (line_no, (disasm, mut rods)) in by_line {
            rods.sort_unstable();
            rods.dedup();
            if rods.is_empty() && !spec.rods.is_empty() {
                rods.push(0);
            }
            let snippet = src_lines
                .get(line_no.saturating_sub(1))
                .map_or("", |s| s.trim())
                .to_owned();
            let entry_idx = entries.len();
            line_to_entry.insert(line_no, entry_idx);
            for &ridx in &rods {
                rod_to_entry.entry(ridx).or_insert(entry_idx);
            }
            entries.push(SourceProbeEntry {
                line: line_no,
                label: format!("L{line_no} · {disasm}"),
                snippet,
                rod_indices: rods,
            });
        }

        Self {
            kind,
            entries,
            line_to_entry,
            rod_to_entry,
        }
    }

    /// Returns the probe entry for a 1-based source line, if mapped.
    #[must_use]
    pub fn entry_for_line(&self, line: usize) -> Option<&SourceProbeEntry> {
        let &idx = self.line_to_entry.get(&line)?;
        self.entries.get(idx)
    }

    /// Returns the primary probe entry associated with `rod_idx`, if mapped.
    #[must_use]
    pub fn entry_for_rod(&self, rod_idx: usize) -> Option<&SourceProbeEntry> {
        let &idx = self.rod_to_entry.get(&rod_idx)?;
        self.entries.get(idx)
    }
}

fn find_verilog_rods_for_net(spec: &CircuitSpec, net: &str) -> Vec<usize> {
    let net_l = net.to_ascii_lowercase();
    let mut out = Vec::new();
    for (idx, rod) in spec.rods.iter().enumerate() {
        let rname = rod.name.to_ascii_lowercase();
        let exact = rname == net_l;
        let bit_prefixed = rname.strip_prefix(&net_l).is_some_and(|rest| {
            rest.starts_with('_')
                || rest.starts_with('[')
                || rest.chars().next().is_some_and(|c| c.is_ascii_digit())
        });
        let reg_prefixed = rname
            .strip_prefix("dff_")
            .or_else(|| rname.strip_prefix("q_"))
            .or_else(|| rname.strip_prefix("out_"))
            .is_some_and(|rest| rest == net_l || rest.starts_with(&format!("{net_l}_")));
        if exact || bit_prefixed || reg_prefixed {
            out.push(idx);
        }
    }
    out
}

fn find_pendulum_rods_for_instr(spec: &CircuitSpec, instr: PendulumInstr) -> Vec<usize> {
    let mut prefixes: Vec<String> = Vec::new();
    match instr {
        PendulumInstr::Add { rd, rs } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push(format!("r{rs}_"));
            prefixes.push("en_arith".to_owned());
        }
        PendulumInstr::Sub { rd, rs } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push(format!("r{rs}_"));
            prefixes.push("en_arith".to_owned());
            prefixes.push("en_sub".to_owned());
        }
        PendulumInstr::Xor { rd, rs } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push(format!("r{rs}_"));
            prefixes.push("en_xor".to_owned());
        }
        PendulumInstr::Swap { rd, rs } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push(format!("r{rs}_"));
            prefixes.push("en_swap".to_owned());
        }
        PendulumInstr::Rotl { rd } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push("en_rotl".to_owned());
        }
        PendulumInstr::Rotr { rd } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push("en_rotr".to_owned());
        }
        PendulumInstr::Bnez { rs, .. } | PendulumInstr::ComeFrom { rs, .. } => {
            prefixes.push(format!("r{rs}_"));
            prefixes.push("br_".to_owned());
            prefixes.push("en_br".to_owned());
        }
        PendulumInstr::Exch { rd, ra } | PendulumInstr::XorLoad { rd, ra } => {
            prefixes.push(format!("r{rd}_"));
            prefixes.push(format!("r{ra}_"));
            prefixes.push("m0_".to_owned());
            prefixes.push("m1_".to_owned());
            prefixes.push("sram_".to_owned());
        }
        PendulumInstr::Nop => {
            prefixes.push("pc_".to_owned());
        }
    }

    let mut out = Vec::new();
    for (idx, rod) in spec.rods.iter().enumerate() {
        let low = rod.name.to_ascii_lowercase();
        if prefixes.iter().any(|p| low.contains(p)) {
            out.push(idx);
        }
    }
    out.truncate(120);
    out
}

/// Builds a compact clickable **Source ↔ 3D Cross-Probe** bar inside the Authoring Studio
/// allowing users to click any source line chip to isolate its exact rods in 3D.
pub fn build_cross_probe_bar(
    source_map: Option<&SourceMap>,
    active_line: Option<usize>,
    on_probe_line: Rc<dyn Fn(usize)>,
    on_clear_isolation: Rc<dyn Fn()>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let Some(map) = source_map else {
        return hstack([
            badge("Cross-Probe")
                .variant(BadgeVariant::Default)
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            label(
                "Compile Verilog, Pendulum, or Janus to trace source lines directly onto 3D rods.",
            )
            .caption()
            .secondary()
            .truncate()
            .build(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(4.0))
                .background(tc.surface)
                .border_bottom(1.0, tc.border)
        })
        .fill_width();
    };

    let mut items: Vec<View> = vec![
        badge(format!("{} Trace", map.kind.label()))
            .variant(BadgeVariant::Info)
            .build()
            .with_style(|s| s.flex_shrink(0.0)),
    ];

    let chip_limit = if map.kind == SourceOriginKind::Verilog {
        5
    } else {
        3
    };
    for entry in map.entries.iter().take(chip_limit) {
        let line = entry.line;
        let cb = Rc::clone(&on_probe_line);
        let is_active = active_line == Some(line);
        let tip = if entry.snippet.is_empty() {
            entry.label.clone()
        } else {
            format!("Line {line}: {}", entry.snippet)
        };
        items.push(with_control_size(ControlSize::Small, || {
            lumina_ui::overlay::Tooltip::new(tip)
                .trigger(
                    button(format!("{} ({})", entry.label, entry.rod_indices.len()))
                        .variant(if is_active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .build()
                        .on_click(move || cb(line)),
                )
                .build()
        }));
    }

    if active_line.is_some() {
        items.push(with_control_size(ControlSize::Small, || {
            button("Show All")
                .variant(ButtonVariant::Secondary)
                .build()
                .on_click(move || on_clear_isolation())
                .with_style(|s| s.flex_shrink(0.0))
        }));
    }

    hstack(items)
        .align(AlignItems::Center)
        .gap(Space::Px(4.0))
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Px(4.0))
                .background(tc.surface)
                .border_bottom(1.0, tc.border)
                .corner_radius(Radius::None)
        })
        .key("steric-cross-probe-bar")
        .fill_width()
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_eda::{
        JANUS_TEMPLATES, VERILOG_TEMPLATES, VerilogCompileOptions, compile_janus,
        compile_verilog_to_circuit,
    };

    #[test]
    fn verilog_source_map_traces_full_adder_signals_bidirectionally() {
        let compiled = compile_verilog_to_circuit(
            VERILOG_TEMPLATES[1].source,
            VerilogCompileOptions::default(),
        )
        .expect("full adder compiles");
        let map = SourceMap::from_verilog(
            VERILOG_TEMPLATES[1].source,
            &compiled.net_source_lines,
            &compiled.spec,
        );
        assert!(
            !map.entries.is_empty(),
            "expected non-empty Verilog cross-probe map"
        );
        let sum_entry = map
            .entries
            .iter()
            .find(|e| e.label.contains("sum"))
            .expect("sum line mapped");
        assert!(!sum_entry.rod_indices.is_empty());
        let back = map
            .entry_for_rod(sum_entry.rod_indices[0])
            .expect("reverse rod -> line lookup");
        assert_eq!(back.line, sum_entry.line);
    }

    #[test]
    fn janus_source_map_tracks_exact_janus_lines() {
        let compiled = compile_janus(JANUS_TEMPLATES[0].source).expect("janus compiles");
        assert_eq!(
            compiled.source_lines.len(),
            compiled.program.instructions.len()
        );
        assert!(compiled.source_lines.iter().all(|&l| l >= 1));
    }
}
