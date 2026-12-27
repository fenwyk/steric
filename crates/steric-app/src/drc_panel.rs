//! Interactive **Design Rules (DRC)** diagnostic panel with click-to-focus offending rods and
//! contextual one-click remediation actions.

use std::rc::Rc;

use lumina::{AlignItems, Radius, Role, Space, View};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    AlertVariant, BadgeVariant, ButtonVariant, ControlSize, alert, badge, button,
    interactive_surface, with_control_size,
};
use steric_eda::{DrcIssue, DrcSeverity};
use steric_sim::CircuitSpec;

use crate::icons;

/// Contextual one-click auto-fix action offered on actionable DRC rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrcQuickFix {
    /// Switch the active scale/regime to `PDK-2` Silicon MEMS (`µm`).
    SwitchToMems,
    /// Apply the calibrated anharmonic diamond profile to tighten physical clearances.
    ApplyCalibratedMaterial,
    /// Double the clock period to reduce inertial/dynamic switching stress.
    RelaxClockPeriod,
}

impl DrcQuickFix {
    /// Short plain-language button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SwitchToMems => "Use MEMS",
            Self::ApplyCalibratedMaterial => "Calibrate",
            Self::RelaxClockPeriod => "Slow Clock",
        }
    }
}

/// Attempts to locate the primary offending rod index mentioned inside a [`DrcIssue`] message.
#[must_use]
pub fn find_rod_index_for_issue(spec: &CircuitSpec, issue: &DrcIssue) -> Option<usize> {
    // Look for single-quoted rod names like `'rod_a'` first.
    let mut rest = issue.message.as_str();
    while let Some(start) = rest.find('\'') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('\'') else {
            break;
        };
        let candidate = &after[..end];
        if let Some(idx) = spec.rods.iter().position(|r| r.name == candidate) {
            return Some(idx);
        }
        rest = &after[end + 1..];
    }
    // Fallback: look for `#<idx>` token.
    for token in issue.message.split_whitespace() {
        if let Some(num_str) = token.strip_prefix('#') {
            let digits: String = num_str.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(idx) = digits.parse::<usize>()
                && idx < spec.rods.len()
            {
                return Some(idx);
            }
        }
    }
    None
}

/// Suggests an optional one-click remediation for `issue` based on its rule family.
#[must_use]
pub fn suggested_fix_for_issue(issue: &DrcIssue) -> Option<DrcQuickFix> {
    let r = issue.rule.as_str();
    if r.contains("mems") || r.contains("flexure") || r.contains("guide") {
        Some(DrcQuickFix::SwitchToMems)
    } else if r.contains("fanout") || r.contains("buckling") || r.contains("slenderness") {
        Some(DrcQuickFix::ApplyCalibratedMaterial)
    } else if r.contains("reset") || r.contains("phase") || r.contains("imbalance") {
        Some(DrcQuickFix::RelaxClockPeriod)
    } else {
        None
    }
}

/// Builds the expandable Design Rules (DRC) body inside the Right Inspector.
pub fn build_drc_findings_body(
    spec: &CircuitSpec,
    issues: &[DrcIssue],
    on_focus_rod: Rc<dyn Fn(usize)>,
    on_quick_fix: Rc<dyn Fn(DrcQuickFix)>,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    if issues.is_empty() {
        return alert("All mechanical design rules pass (0 errors, 0 warnings).")
            .variant(AlertVariant::Success)
            .compact()
            .build();
    }

    let mut rows: Vec<View> = Vec::with_capacity(issues.len().min(12) + 1);
    for (idx, issue) in issues.iter().take(12).enumerate() {
        let rod_idx = find_rod_index_for_issue(spec, issue);
        let fix = suggested_fix_for_issue(issue);
        let sev_badge = match issue.severity {
            DrcSeverity::Error => badge("Error").variant(BadgeVariant::Error).build(),
            DrcSeverity::Warning => badge("Warn").variant(BadgeVariant::Warning).build(),
        };

        let mut header_items = vec![
            sev_badge,
            label(&issue.rule)
                .caption()
                .monospace()
                .truncate()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ];
        if let Some(fix_kind) = fix {
            let cb = Rc::clone(&on_quick_fix);
            header_items.push(with_control_size(ControlSize::Small, || {
                button(fix_kind.label())
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::SPARKLES)
                    .build()
                    .on_click(move || cb(fix_kind))
            }));
        }

        let card_inner = vstack([
            hstack(header_items)
                .align(AlignItems::Center)
                .gap(Space::Xs)
                .build()
                .fill_width(),
            label(&issue.message).caption().secondary().build(),
        ])
        .gap(Space::Px(3.0))
        .build()
        .fill_width();

        if let Some(r_idx) = rod_idx {
            let cb = Rc::clone(&on_focus_rod);
            let rod_name = spec.rods.get(r_idx).map_or("rod", |r| r.name.as_str());
            let clickable = interactive_surface(card_inner)
                .key(format!("drc-finding-{idx}"))
                .role(Role::Button)
                .label(format!(
                    "Focus rod {rod_name} for DRC finding {}",
                    issue.rule
                ))
                .padding_vh(Space::Xs, Space::Sm)
                .corner_radius(Radius::Sm)
                .on_click(move || cb(r_idx))
                .build()
                .with_style(|s| s.border(1.0, tc.border).background(tc.background))
                .fill_width();
            rows.push(clickable);
        } else {
            rows.push(
                card_inner
                    .with_style(|s| {
                        s.padding_inline(Space::Sm)
                            .padding_block(Space::Xs)
                            .background(tc.background)
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
                    .fill_width(),
            );
        }
    }

    if issues.len() > 12 {
        rows.push(
            hstack([
                spacer().into(),
                label(format!(
                    "+{} additional findings (export Review Package for full list)",
                    issues.len() - 12
                ))
                .caption()
                .secondary()
                .build(),
            ])
            .build()
            .fill_width(),
        );
    }

    vstack(rows).gap(Space::Xs).build().fill_width()
}

#[cfg(test)]
mod tests {
    use super::*;
    use steric_sim::{MaterialPreset, PresetCircuit, build_preset_circuit};

    #[test]
    fn resolves_quoted_rod_names_in_drc_messages() {
        let spec = build_preset_circuit(PresetCircuit::NorGate, MaterialPreset::DiamondNm);
        let first_name = spec.rods[0].name.clone();
        let issue = DrcIssue {
            severity: DrcSeverity::Error,
            rule: "knob-rod-collision".to_owned(),
            message: format!("knob on '{first_name}' clips neighbor"),
        };
        assert_eq!(find_rod_index_for_issue(&spec, &issue), Some(0));
    }
}
