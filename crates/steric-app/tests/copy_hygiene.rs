//! Mechanical UI copy-hygiene guardrail for `steric-app` (modeled on `eutactic` / `lumina-builder`).
//!
//! Scans user-facing UI string literals in `crates/steric-app/src/` (`label`, `button`,
//! `badge`, `alert`, `checkbox`, `toggle`, `icon_button`, `Tooltip::new`, `.placeholder(...)`,
//! `.subtitle(...)`, `.toasts.*`, `dialog_shell`) outside `#[cfg(test)]` items and fails if any
//! literal leaks:
//! - raw Rust `{:?}` / `{:#?}` debug formatting
//! - literal Markdown backticks (`` `...` ``)
//! - Unicode emoji or icon fallback glyphs (`🎉`, `🚀`, `🔥`, `⚠`, `✅`, `❌`, `🔧`, `⚙`, `⚡`, `▶`, `⏸`, `⏹`, `🔗`, `✕`, `●`, `☰`)
//!
//! Add `// copy-hygiene: allow` on the same line for an intentional exception.

#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq, Eq)]
struct Violation {
    file: String,
    line: usize,
    rule: &'static str,
    literal: String,
}

const UI_CALL_MARKERS: &[&str] = &[
    "label(",
    "button(",
    "badge(",
    "alert(",
    "checkbox(",
    "toggle(",
    "icon_button(",
    "Tooltip::new(",
    ".placeholder(",
    ".subtitle(",
    "toasts.success(",
    "toasts.error(",
    "toasts.warning(",
    "toasts.info(",
    "dialog_shell(",
];

const BANNED_EMOJI_GLYPHS: &[char] = &[
    '🎉', '🚀', '🔥', '⚠', '✅', '❌', '🔧', '⚙', '⚡', '▶', '⏸', '⏹', '🔗', '✕', '●', '☰',
];

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn strip_cfg_test_items(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    let skip_string_or_comment = |pos: usize| -> Option<usize> {
        if pos >= n {
            return None;
        }
        let b = bytes[pos];
        if b == b'/' && pos + 1 < n && bytes[pos + 1] == b'/' {
            let mut j = pos + 2;
            while j < n && bytes[j] != b'\n' {
                j += 1;
            }
            return Some(j);
        }
        if b == b'/' && pos + 1 < n && bytes[pos + 1] == b'*' {
            let mut depth = 1usize;
            let mut j = pos + 2;
            while j < n && depth > 0 {
                if bytes[j] == b'/' && j + 1 < n && bytes[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                } else if bytes[j] == b'*' && j + 1 < n && bytes[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            return Some(j);
        }
        if b == b'"' {
            let mut j = pos + 1;
            while j < n {
                if bytes[j] == b'\\' {
                    j += 2;
                } else if bytes[j] == b'"' {
                    return Some(j + 1);
                } else {
                    j += 1;
                }
            }
            return Some(n);
        }
        None
    };

    while i < n {
        if let Some(next_i) = skip_string_or_comment(i) {
            out.push_str(&src[i..next_i]);
            i = next_i;
            continue;
        }
        if src[i..].starts_with("#[cfg(test)]") || src[i..].starts_with("#[cfg(all(test") {
            let item_start = i;
            let mut j = i;
            loop {
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j + 1 < n && bytes[j] == b'#' && bytes[j + 1] == b'[' {
                    let mut adepth = 1usize;
                    j += 2;
                    while j < n && adepth > 0 {
                        if let Some(nx) = skip_string_or_comment(j) {
                            j = nx;
                            continue;
                        }
                        match bytes[j] {
                            b'[' => adepth += 1,
                            b']' => adepth -= 1,
                            _ => {}
                        }
                        j += 1;
                    }
                    continue;
                }
                break;
            }
            let mut bdepth = 0usize;
            while j < n {
                if let Some(nx) = skip_string_or_comment(j) {
                    j = nx;
                    continue;
                }
                match bytes[j] {
                    b'{' => {
                        bdepth += 1;
                        j += 1;
                    }
                    b'}' => {
                        bdepth = bdepth.saturating_sub(1);
                        j += 1;
                        if bdepth == 0 {
                            break;
                        }
                    }
                    b';' if bdepth == 0 => {
                        j += 1;
                        break;
                    }
                    _ => j += 1,
                }
            }
            for ch in src[item_start..j].chars() {
                out.push(if ch == '\n' { '\n' } else { ' ' });
            }
            i = j;
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_quoted_literals(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            break;
        }
        if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    out.push(line[start..i].to_string());
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

fn scan_source(file: &str, src: &str) -> Vec<Violation> {
    let prod = strip_cfg_test_items(src);
    let mut violations = Vec::new();
    let lines: Vec<&str> = prod.lines().collect();

    for (idx, line) in lines.iter().enumerate() {
        if line.contains("copy-hygiene: allow") {
            continue;
        }
        let prev = idx
            .checked_sub(1)
            .and_then(|p| lines.get(p))
            .copied()
            .unwrap_or("");
        let in_ui_call = UI_CALL_MARKERS
            .iter()
            .any(|m| line.contains(m) || prev.contains(m));
        if !in_ui_call {
            continue;
        }
        for lit in extract_quoted_literals(line) {
            if lit.contains(":?}") || lit.contains(":#?}") {
                violations.push(Violation {
                    file: file.to_string(),
                    line: idx + 1,
                    rule: "debug-format-leak",
                    literal: lit.clone(),
                });
            }
            if lit.contains('`') {
                violations.push(Violation {
                    file: file.to_string(),
                    line: idx + 1,
                    rule: "markdown-backtick-leak",
                    literal: lit.clone(),
                });
            }
            if lit.chars().any(|c| BANNED_EMOJI_GLYPHS.contains(&c)) {
                violations.push(Violation {
                    file: file.to_string(),
                    line: idx + 1,
                    rule: "emoji-or-glyph-fallback",
                    literal: lit.clone(),
                });
            }
        }
    }
    violations
}

#[test]
fn steric_ui_copy_hygiene_audit() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files);
    files.sort();

    let mut all_violations = Vec::new();
    for path in files {
        if path.file_name().and_then(|n| n.to_str()) == Some("workflow_e2e.rs") {
            continue;
        }
        let rel = path
            .strip_prefix(manifest_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        all_violations.extend(scan_source(&rel, &src));
    }

    if !all_violations.is_empty() {
        let mut msg = String::from("UI copy-hygiene violations found in steric-app/src:\n");
        for v in &all_violations {
            msg.push_str(&format!(
                "  {}:{} [{}]: {:?}\n",
                v.file, v.line, v.rule, v.literal
            ));
        }
        panic!("{msg}");
    }
}

#[test]
fn copy_hygiene_scanner_catches_regressions() {
    let sample = r#"
fn view() {
    let _ = label(format!("Error: {err:?}"));
    let _ = Tooltip::new("Edit `file.toml` directly");
    let _ = button("▶ Play");
    let _ = label("Clean plain English label");
    let _ = label("Allowed `code`"); // copy-hygiene: allow
}
"#;
    let found = scan_source("sample.rs", sample);
    assert_eq!(found.len(), 3, "expected 3 violations, got {found:#?}");
}
