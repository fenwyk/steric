//! Interactive **Truth-Table & Vector Physics Testbench** for `steric-app`.
//!
//! Exercises any active [`CircuitSpec`] across exhaustive (or representative) input vectors using
//! real `SimWorld` BAOAB physics, compares measured physical rod displacements against an exact
//! Boolean [`Netlist`] oracle when available (e.g. compiled Verilog RTL), and allows driving any
//! failing or interesting row straight into the live 3D viewport.

use std::rc::Rc;

use lumina::{AlignItems, JustifyContent, Radius, Space, View};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::theme::{ThemeContext, accessible_ink};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, ScrollController, badge, button, scroll_view,
    with_control_size,
};
use steric_eda::{Netlist, lower_and_balance};
use steric_sim::{CircuitSpec, ClockTopology, DriveKind, RodRole, SimWorld, format_force_si};

use crate::icons;

/// Input vector assignment slice `(rod_name, bit_value)` driven into 3D from a testbench row.
pub type TestbenchVectorCallback = Rc<dyn Fn(Vec<(String, bool)>)>;

/// Measured physical state of one output rod in a [`TestbenchRow`].
#[derive(Debug, Clone)]
pub struct TestbenchOutputBit {
    /// Output rod name.
    pub name: String,
    /// Measured discrete logic level (`None` = metastable / mid-stroke `X`).
    pub measured: Option<bool>,
    /// Physical displacement `q` in stroke units.
    pub measured_q: f64,
    /// Exact ideal Boolean oracle expectation, if available.
    pub expected: Option<bool>,
    /// `true` when `measured` is settled and agrees with `expected` (when present).
    pub matches: bool,
}

/// One simulated input vector row in a [`TestbenchReport`].
#[derive(Debug, Clone)]
pub struct TestbenchRow {
    /// Zero-based row index.
    pub row_idx: usize,
    /// Input rod assignments `(rod_name, bit_value)`.
    pub inputs: Vec<(String, bool)>,
    /// Measured output rod states.
    pub outputs: Vec<TestbenchOutputBit>,
    /// Peak steric contact force observed at the sample instant in SI newtons.
    pub peak_steric_force_si: f64,
    /// Cumulative thermal dissipation during the vector evaluation in `k_B T` (300 K).
    pub dissipation_kt: f64,
    /// `true` when every output settled cleanly and matched the oracle (if any).
    pub passed: bool,
}

/// Complete verification report produced by [`run_physics_testbench`].
#[derive(Debug, Clone)]
pub struct TestbenchReport {
    /// Verified circuit name.
    pub circuit_name: String,
    /// `true` when rows were checked against a mathematical Boolean `Netlist` oracle.
    pub has_oracle: bool,
    /// Primary input rod names evaluated.
    pub input_names: Vec<String>,
    /// Primary output rod names evaluated.
    pub output_names: Vec<String>,
    /// Simulated truth-table / vector rows.
    pub rows: Vec<TestbenchRow>,
}

impl TestbenchReport {
    /// Number of passing rows.
    #[must_use]
    pub fn passed_count(&self) -> usize {
        self.rows.iter().filter(|r| r.passed).count()
    }

    /// Total simulated rows.
    #[must_use]
    pub fn total_count(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` when at least one row ran and all rows passed.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        !self.rows.is_empty() && self.passed_count() == self.total_count()
    }
}

/// Runs a real physical `SimWorld` truth-table / vector testbench across `spec`.
///
/// When `oracle_netlist` is `Some` and combinational, every physical output rod is checked
/// directly against `BalancedGraph::eval_ideal`. Otherwise, verifies deterministic physical
/// settling (`logic_level.is_some()`) across all tested vectors.
#[must_use]
pub fn run_physics_testbench(
    spec: &CircuitSpec,
    oracle_netlist: Option<&Netlist>,
) -> TestbenchReport {
    // Discover primary scalar inputs and outputs (ignoring dual-rail `_n` complements & internal zbridges).
    let input_rods: Vec<(usize, String)> = spec
        .rods
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.role == RodRole::Input
                && !r.name.starts_with("zbridge_")
                && !r.name.ends_with("_n")
                && !r.name.ends_with("_neg")
        })
        .take(8)
        .map(|(i, r)| (i, r.name.clone()))
        .collect();

    let output_rods: Vec<(usize, String)> = spec
        .rods
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.role == RodRole::Output
                && !r.name.starts_with("zbridge_")
                && !r.name.ends_with("_n")
                && !r.name.ends_with("_neg")
        })
        .take(8)
        .map(|(i, r)| (i, r.name.clone()))
        .collect();

    let oracle_graph = oracle_netlist
        .filter(|nl| !nl.is_sequential())
        .and_then(|nl| lower_and_balance(nl, true).ok());

    // Build test vectors: exhaustive 2^N for <= 4 inputs, curated 8-vector suite for wider buses.
    let n_in = input_rods.len();
    let vectors: Vec<Vec<bool>> = if n_in == 0 {
        vec![Vec::new()]
    } else if n_in <= 4 {
        let total = 1usize << n_in;
        (0..total)
            .map(|mask| (0..n_in).map(|b| ((mask >> b) & 1) == 1).collect())
            .collect()
    } else {
        let mut vs = vec![
            vec![false; n_in],
            vec![true; n_in],
            (0..n_in).map(|i| i % 2 == 0).collect(),
            (0..n_in).map(|i| i % 2 == 1).collect(),
        ];
        for b in 0..n_in.min(4) {
            let mut one_hot = vec![false; n_in];
            one_hot[b] = true;
            vs.push(one_hot);
        }
        vs
    };

    // Determine clean physical sample point along the clock cycle.
    let sample_frac = match spec.clock.topology {
        ClockTopology::Retractile { num_phases } => {
            let n = num_phases.max(1) as f64;
            let ramp_total = 0.35_f64.min(0.45);
            let hold_mid = ramp_total + 0.5 * (1.0 - 2.0 * ramp_total);
            if n <= 1.0 {
                0.50
            } else {
                hold_mid.clamp(0.46, 0.56)
            }
        }
        ClockTopology::FourPhasePipelined => 1.25,
        ClockTopology::ReversiblePipelined => 1.50,
    };

    let mut rows = Vec::with_capacity(vectors.len());
    for (row_idx, vec_bits) in vectors.into_iter().enumerate() {
        let mut run_spec = spec.clone();
        // Set each primary input (and any dual-rail `_n` complement matching its base name).
        for ((rod_idx, name), &bit) in input_rods.iter().zip(vec_bits.iter()) {
            let q_val = if bit { 1.0 } else { 0.0 };
            set_input_in_spec(&mut run_spec, *rod_idx, q_val);
            let neg_name = format!("{name}_n");
            if let Some(neg_idx) = run_spec.rods.iter().position(|r| r.name == neg_name) {
                set_input_in_spec(&mut run_spec, neg_idx, 1.0 - q_val);
            }
        }

        // Compute ideal oracle expected outputs if available.
        let oracle_out_map: Option<Vec<(String, bool)>> = oracle_graph.as_ref().map(|g| {
            let ordered_in: Vec<bool> = g
                .inputs
                .iter()
                .map(|(iname, _)| {
                    input_rods
                        .iter()
                        .zip(vec_bits.iter())
                        .find(|((_, rname), _)| rname == iname)
                        .is_some_and(|(_, &b)| b)
                })
                .collect();
            let evals = g.eval_ideal(&ordered_in);
            g.outputs
                .iter()
                .zip(evals)
                .map(|((oname, _), val)| (oname.clone(), val))
                .collect()
        });

        let (outputs, peak_force_si, diss_kt) = if let Ok(mut world) = SimWorld::new(run_spec, 2026)
        {
            world.set_trace_recording(0, 1);
            let period = world.clock().period_reduced.max(10.0);
            let steps = ((sample_frac * period) / world.dt_reduced())
                .round()
                .clamp(200.0, 60_000.0) as u64;
            world.step_n(steps);

            let scale = world.scale();
            let diss_kt = scale.energy_in_kt(world.energy().cumulative_dissipation, 300.0);
            let mut peak_f = 0.0_f64;
            let mut out_bits = Vec::with_capacity(output_rods.len());
            for (o_idx, o_name) in &output_rods {
                let snap = world.rod_snapshot(*o_idx);
                let (measured, measured_q, sf) = snap.map_or((None, 0.0, 0.0), |s| {
                    (s.logic_level, s.q, scale.force_to_si(s.steric_force))
                });
                peak_f = peak_f.max(sf);
                let expected = oracle_out_map.as_ref().and_then(|om| {
                    om.iter()
                        .find(|(n, _)| n == o_name || format!("out_{n}") == *o_name)
                        .map(|(_, v)| *v)
                });
                let matches = match (measured, expected) {
                    (Some(m), Some(e)) => m == e,
                    (Some(_), None) => true,
                    (None, _) => false,
                };
                out_bits.push(TestbenchOutputBit {
                    name: o_name.clone(),
                    measured,
                    measured_q,
                    expected,
                    matches,
                });
            }
            (out_bits, peak_f, diss_kt)
        } else {
            (Vec::new(), 0.0, 0.0)
        };

        let passed = !outputs.is_empty() && outputs.iter().all(|o| o.matches);
        let inputs_pairs: Vec<(String, bool)> = input_rods
            .iter()
            .zip(vec_bits)
            .map(|((_, n), b)| (n.clone(), b))
            .collect();

        rows.push(TestbenchRow {
            row_idx,
            inputs: inputs_pairs,
            outputs,
            peak_steric_force_si: peak_force_si,
            dissipation_kt: diss_kt,
            passed,
        });
    }

    TestbenchReport {
        circuit_name: spec.name.clone(),
        has_oracle: oracle_graph.is_some(),
        input_names: input_rods.into_iter().map(|(_, n)| n).collect(),
        output_names: output_rods.into_iter().map(|(_, n)| n).collect(),
        rows,
    }
}

fn set_input_in_spec(spec: &mut CircuitSpec, rod_idx: usize, q_val: f64) {
    if let Some(rod) = spec.rods.get_mut(rod_idx) {
        rod.initial_q = q_val;
    }
    for d in &mut spec.drives {
        if d.rod == rod_idx && d.kind == DriveKind::ConstantTarget {
            d.constant_target = q_val;
        }
    }
}

/// Builds the interactive **Truth-Table & Vector Testbench** view inside the Authoring Studio.
pub fn build_testbench_panel(
    report: Option<&TestbenchReport>,
    scroll: &ScrollController,
    on_run: Rc<dyn Fn()>,
    on_drive_row: TestbenchVectorCallback,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let summary_badge = match report {
        None => badge("Not yet verified")
            .variant(BadgeVariant::Default)
            .build(),
        Some(rep) if rep.all_passed() => badge(format!(
            "{} / {} PASS",
            rep.passed_count(),
            rep.total_count()
        ))
        .variant(BadgeVariant::Success)
        .build(),
        Some(rep) => badge(format!(
            "{} / {} PASS · {} FAIL",
            rep.passed_count(),
            rep.total_count(),
            rep.total_count().saturating_sub(rep.passed_count())
        ))
        .variant(BadgeVariant::Error)
        .build(),
    };

    let oracle_badge = match report {
        Some(rep) if rep.has_oracle => badge("Boolean Oracle").variant(BadgeVariant::Info).build(),
        Some(_) => badge("Physical Settle Check")
            .variant(BadgeVariant::Default)
            .build(),
        None => View::new(),
    };

    let circuit_tag = report
        .map(|r| {
            label(&r.circuit_name)
                .caption()
                .secondary()
                .truncate()
                .build()
        })
        .unwrap_or_default();

    let header = with_control_size(ControlSize::Small, || {
        hstack([
            button("Run Physics Testbench")
                .variant(ButtonVariant::Primary)
                .icon(icons::PLAY)
                .build()
                .on_click(move || on_run()),
            summary_badge,
            oracle_badge,
            spacer().into(),
            circuit_tag,
        ])
        .align(AlignItems::Center)
        .gap(Space::Xs)
        .build()
        .with_style(move |s| {
            s.padding_inline(Space::Sm)
                .padding_block(Space::Xs)
                .background(tc.surface)
                .border_bottom(1.0, tc.border)
        })
        .fill_width()
    });

    let body = match report {
        None => vstack([
            label("Verify Physical Truth Table & Vectors").subheading().build(),
            label(
                "Runs exhaustive input combinations through real SimWorld BAOAB physics, checks outputs against the Verilog Boolean oracle when available, and lets you drive any row straight into 3D.",
            )
            .caption()
            .secondary()
            .build(),
        ])
        .align(AlignItems::Center)
        .justify(JustifyContent::Center)
        .gap(Space::Sm)
        .padding(Space::Lg)
        .build()
        .fill_width()
        .fill_height(),
        Some(rep) => {
            let mut rows_ui: Vec<View> = Vec::with_capacity(rep.rows.len() + 2);
            let in_hdr = if rep.input_names.is_empty() {
                "Inputs (—)".to_owned()
            } else {
                format!("Inputs ({})", rep.input_names.join(", "))
            };
            let out_hdr = if rep.output_names.is_empty() {
                "Outputs (—)".to_owned()
            } else {
                format!("Outputs ({})", rep.output_names.join(", "))
            };
            rows_ui.push(
                hstack([
                    label("#").caption().secondary().build().with_style(|s| s.width(24.0)),
                    label(in_hdr)
                        .caption()
                        .secondary()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex(0.85).min_width(0.0)),
                    label(out_hdr)
                        .caption()
                        .secondary()
                        .truncate()
                        .build()
                        .with_style(|s| s.flex(1.3).min_width(0.0)),
                    label("Heat / Force")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(136.0)),
                    label("Action")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(74.0)),
                ])
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
            rows_ui.push(divider().build());

            let pass_ink = accessible_ink(tc.success, tc.surface_elevated, 4.5);
            let fail_ink = accessible_ink(tc.error, tc.surface_elevated, 4.5);

            for row in &rep.rows {
                let in_bits: String = if row.inputs.is_empty() {
                    "—".to_owned()
                } else {
                    row.inputs
                        .iter()
                        .map(|(_, b)| if *b { '1' } else { '0' })
                        .collect::<Vec<_>>()
                        .into_iter()
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let out_summary: String = if row.outputs.is_empty() {
                    "No outputs".to_owned()
                } else {
                    row.outputs
                        .iter()
                        .map(|o| {
                            let m = match o.measured {
                                Some(true) => "1",
                                Some(false) => "0",
                                None => "X",
                            };
                            match o.expected {
                                Some(e) if !o.matches => {
                                    format!("{}={m}(exp {}, q={:.2})", o.name, u8::from(e), o.measured_q)
                                }
                                _ => format!("{}={m}", o.name),
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let status_txt = if row.passed { "PASS" } else { "FAIL" };
                let status_ink = if row.passed { pass_ink } else { fail_ink };
                let drive_cb = Rc::clone(&on_drive_row);
                let drive_inputs = row.inputs.clone();

                let row_view = with_control_size(ControlSize::Small, || {
                    hstack([
                        label(format!("{}", row.row_idx))
                            .caption()
                            .monospace()
                            .secondary()
                            .build()
                            .with_style(|s| s.width(24.0)),
                        label(in_bits)
                            .caption()
                            .monospace()
                            .build()
                            .with_style(|s| s.flex(0.85).min_width(0.0)),
                        hstack([
                            label(status_txt)
                                .caption()
                                .color(status_ink)
                                .build()
                                .with_style(|s| s.flex_shrink(0.0)),
                            label(out_summary)
                                .caption()
                                .monospace()
                                .truncate()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        ])
                        .align(AlignItems::Center)
                        .gap(Space::Xs)
                        .build()
                        .with_style(|s| s.flex(1.3).min_width(0.0)),
                        label(format!(
                            "{:.1}kT · {}",
                            row.dissipation_kt,
                            format_force_si(row.peak_steric_force_si)
                        ))
                        .caption()
                        .monospace()
                        .secondary()
                        .truncate()
                        .build()
                        .with_style(|s| s.width(136.0)),
                        button("Drive 3D")
                            .variant(ButtonVariant::Secondary)
                            .build()
                            .on_click(move || drive_cb(drive_inputs.clone()))
                            .with_style(|s| s.width(74.0)),
                    ])
                    .align(AlignItems::Center)
                    .gap(Space::Xs)
                    .build()
                    .with_style(move |s| {
                        s.padding_inline(Space::Xs)
                            .padding_block(Space::Px(4.0))
                            .background(tc.surface_elevated)
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
                    .fill_width()
                });
                rows_ui.push(row_view);
            }

            let list = vstack(rows_ui)
                .gap(Space::Xs)
                .padding(Space::Sm)
                .build()
                .fill_width();

            scroll_view(list)
                .controller(scroll)
                .key_prefix("steric-testbench-scroll")
                .fill()
                .build()
        }
    };

    vstack([header, body])
        .gap(Space::None)
        .build()
        .key("steric-testbench-panel")
        .fill_width()
        .fill_height()
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_eda::{VERILOG_TEMPLATES, VerilogCompileOptions, compile_verilog_to_circuit};

    #[test]
    fn physics_testbench_verifies_compiled_verilog_full_adder_all_8_rows() {
        let compiled = compile_verilog_to_circuit(
            VERILOG_TEMPLATES[1].source,
            VerilogCompileOptions::default(),
        )
        .expect("full adder compiles");
        let report = run_physics_testbench(&compiled.spec, Some(&compiled.netlist));
        assert!(report.has_oracle);
        assert_eq!(report.total_count(), 8);
        assert_eq!(
            report.passed_count(),
            8,
            "expected 8/8 full-adder truth-table rows passing in real physics: {:#?}",
            report.rows
        );
    }
}
