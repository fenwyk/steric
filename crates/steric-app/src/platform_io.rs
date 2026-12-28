//! Cross-platform file open and export helpers for `steric-app`.
//!
//! Uses native `rfd` dialogs + `std::fs` on desktop targets, and HTML `<input type="file">`,
//! `FileReader`, and `Blob` download anchors on `wasm32-unknown-unknown` (packaging multi-plate
//! split STL exports into a single standard uncompressed `.zip` archive so browsers never block
//! rapid multi-file downloads).

/// Opens a `.json` circuit file and delivers `Ok((filename, raw_json))` or `Err(message)` to
/// `on_result`. Calling on cancel does not invoke `on_result`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_json_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Open steric Circuit JSON")
        .add_filter("steric Circuit JSON", &["json"])
        .pick_file()
    {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("circuit.json")
            .to_owned();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((fname, raw))),
            Err(err) => on_result(Err(err.to_string())),
        }
    }
}

/// Opens a browser `<input type="file" accept=".json">` picker and invokes `on_result` once the
/// selected file finishes reading asynchronously via `FileReader`.
#[cfg(target_arch = "wasm32")]
pub fn open_json_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(window) = web_sys::window() else {
        on_result(Err("Browser window unavailable".to_owned()));
        return;
    };
    let Some(document) = window.document() else {
        on_result(Err("Browser document unavailable".to_owned()));
        return;
    };
    let Ok(el) = document.create_element("input") else {
        on_result(Err("Could not create file input".to_owned()));
        return;
    };
    let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() else {
        on_result(Err("Unexpected element type".to_owned()));
        return;
    };
    input.set_type("file");
    input.set_accept(".json,application/json");
    let _ = input.set_attribute("style", "display:none");

    let cb_slot: Rc<RefCell<Option<Box<dyn FnOnce(Result<(String, String), String>)>>>> =
        Rc::new(RefCell::new(Some(Box::new(on_result))));

    let input_for_change = input.clone();
    let on_change = Closure::<dyn FnMut()>::new(move || {
        let Some(files) = input_for_change.files() else {
            return;
        };
        let Some(file) = files.get(0) else {
            return;
        };
        let fname = file.name();
        let Ok(reader) = web_sys::FileReader::new() else {
            if let Some(cb) = cb_slot.borrow_mut().take() {
                cb(Err("FileReader unavailable".to_owned()));
            }
            return;
        };
        let reader_clone = reader.clone();
        let cb_inner = Rc::clone(&cb_slot);
        let on_load = Closure::<dyn FnMut()>::new(move || {
            let Some(cb) = cb_inner.borrow_mut().take() else {
                return;
            };
            match reader_clone.result() {
                Ok(val) => {
                    if let Some(text) = val.as_string() {
                        cb(Ok((fname.clone(), text)));
                    } else {
                        cb(Err(
                            "Selected file could not be decoded as UTF-8 text".to_owned()
                        ));
                    }
                }
                Err(_) => cb(Err("Failed reading selected file".to_owned())),
            }
        });
        reader.set_onloadend(Some(on_load.as_ref().unchecked_ref()));
        on_load.forget();
        let _ = reader.read_as_text(&file);
        input_for_change.remove();
    });

    input.set_onchange(Some(on_change.as_ref().unchecked_ref()));
    on_change.forget();

    if let Some(body) = document.body() {
        let _ = body.append_child(&input);
    }
    input.click();
}

/// Saves a binary file (e.g. `.gds`) to disk on desktop or triggers a browser Blob download on
/// `wasm32`. Returns `Ok(Some(saved_label))` on save, `Ok(None)` if cancelled.
///
/// # Errors
/// Returns an error string if writing or creating the browser download fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_binary_file(
    title: &str,
    default_name: &str,
    filter_label: &str,
    ext: &str,
    _mime: &str,
    bytes: &[u8],
) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(default_name)
        .add_filter(filter_label, &[ext])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok(Some(name))
}

/// Triggers a browser Blob download of raw binary `bytes` with filename `default_name`.
///
/// # Errors
/// Returns an error string if browser DOM/Blob APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn save_binary_file(
    _title: &str,
    default_name: &str,
    _filter_label: &str,
    _ext: &str,
    mime: &str,
    bytes: &[u8],
) -> Result<Option<String>, String> {
    trigger_browser_download(default_name, mime, bytes)?;
    Ok(Some(default_name.to_owned()))
}

/// Saves a text document (`.stl`, `.csv`, `.json`, `.svg`) to disk on desktop or triggers a browser Blob
/// download on `wasm32`. Returns `Ok(Some(saved_label))` on save, `Ok(None)` if cancelled.
///
/// # Errors
/// Returns an error string if writing or creating the browser download fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_text_file(
    title: &str,
    default_name: &str,
    filter_label: &str,
    ext: &str,
    _mime: &str,
    content: &str,
) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(default_name)
        .add_filter(filter_label, &[ext])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok(Some(name))
}

/// Triggers a browser Blob download of `content` with filename `default_name`.
///
/// # Errors
/// Returns an error string if browser DOM/Blob APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn save_text_file(
    _title: &str,
    default_name: &str,
    _filter_label: &str,
    _ext: &str,
    mime: &str,
    content: &str,
) -> Result<Option<String>, String> {
    trigger_browser_download(default_name, mime, content.as_bytes())?;
    Ok(Some(default_name.to_owned()))
}

/// Saves a set of flat-bed split STL plates: writes individual `.stl` files to a chosen folder on
/// desktop, or downloads a single clean `.zip` archive containing all plates on `wasm32`.
///
/// # Errors
/// Returns an error string if writing or browser download fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_split_plates(
    _base_name: &str,
    plates: &[(String, String)],
) -> Result<Option<String>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Choose Folder for Flat-Bed Split-Plate STLs")
        .pick_folder()
    else {
        return Ok(None);
    };
    let mut written = 0usize;
    for (fname, content) in plates {
        let path = dir.join(fname);
        std::fs::write(&path, content).map_err(|e| format!("Failed writing {fname}: {e}"))?;
        written += 1;
    }
    Ok(Some(format!("{written} flat-bed STL plates")))
}

/// Opens a `.steric` project file (delivering `(path_opt, filename, raw_json)`).
#[cfg(not(target_arch = "wasm32"))]
pub fn open_project_file(
    on_result: impl FnOnce(Result<(Option<std::path::PathBuf>, String, String), String>) + 'static,
) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Open steric Project (.steric)")
        .add_filter("steric Project", &["steric", "json"])
        .pick_file()
    {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("project.steric")
            .to_owned();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((Some(path), fname, raw))),
            Err(err) => on_result(Err(err.to_string())),
        }
    }
}

/// Opens a `.steric` project file via browser `<input type="file">`.
#[cfg(target_arch = "wasm32")]
pub fn open_project_file(
    on_result: impl FnOnce(Result<(Option<std::path::PathBuf>, String, String), String>) + 'static,
) {
    open_json_file(move |res| match res {
        Ok((name, raw)) => on_result(Ok((None, name, raw))),
        Err(e) => on_result(Err(e)),
    });
}

/// Saves a `.steric` project JSON file, returning `(path_opt, filename)` on desktop or triggering
/// a browser download on `wasm32`.
///
/// # Errors
/// Returns an error string if writing or creating the browser download fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_project_file(
    default_name: &str,
    content: &str,
) -> Result<Option<(Option<std::path::PathBuf>, String)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Save steric Project (.steric)")
        .set_file_name(default_name)
        .add_filter("steric Project", &["steric"])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok(Some((Some(path), name)))
}

/// Triggers a browser download of a `.steric` project JSON bundle on `wasm32`.
///
/// # Errors
/// Returns an error string if browser DOM/Blob APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn save_project_file(
    default_name: &str,
    content: &str,
) -> Result<Option<(Option<std::path::PathBuf>, String)>, String> {
    trigger_browser_download(default_name, "application/json", content.as_bytes())?;
    Ok(Some((None, default_name.to_owned())))
}

/// Opens an HDL or reversible program source file (`.v`, `.janus`, `.pasm`, `.txt`).
#[cfg(not(target_arch = "wasm32"))]
pub fn open_source_file(
    title: &str,
    exts: &[&str],
    on_result: impl FnOnce(Result<(String, String), String>) + 'static,
) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Source File", exts)
        .pick_file()
    {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("source.txt")
            .to_owned();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((fname, raw))),
            Err(err) => on_result(Err(err.to_string())),
        }
    }
}

/// Opens a source text file via browser `<input type="file">`.
#[cfg(target_arch = "wasm32")]
pub fn open_source_file(
    _title: &str,
    _exts: &[&str],
    on_result: impl FnOnce(Result<(String, String), String>) + 'static,
) {
    open_json_file(on_result);
}

/// Opens a custom Lumina theme file (`.toml` or `.json`), returning `(display_or_path, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Load Custom Theme File")
        .add_filter("Lumina Theme (TOML / JSON)", &["toml", "json"])
        .pick_file()
    {
        let display_path = path.display().to_string();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((display_path, raw))),
            Err(err) => on_result(Err(format!("Could not read theme file: {err}"))),
        }
    }
}

/// Opens a custom Lumina theme file via browser `<input type="file">` on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(window) = web_sys::window() else {
        on_result(Err("Browser window unavailable".to_owned()));
        return;
    };
    let Some(document) = window.document() else {
        on_result(Err("Browser document unavailable".to_owned()));
        return;
    };
    let Ok(el) = document.create_element("input") else {
        on_result(Err("Could not create file input".to_owned()));
        return;
    };
    let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() else {
        on_result(Err("Unexpected element type".to_owned()));
        return;
    };
    input.set_type("file");
    input.set_accept(".toml,.json,application/json,text/plain");
    let _ = input.set_attribute("style", "display:none");

    let cb_slot: Rc<RefCell<Option<Box<dyn FnOnce(Result<(String, String), String>)>>>> =
        Rc::new(RefCell::new(Some(Box::new(on_result))));

    let input_for_change = input.clone();
    let on_change = Closure::<dyn FnMut()>::new(move || {
        let Some(files) = input_for_change.files() else {
            return;
        };
        let Some(file) = files.get(0) else {
            return;
        };
        let fname = file.name();
        let Ok(reader) = web_sys::FileReader::new() else {
            if let Some(cb) = cb_slot.borrow_mut().take() {
                cb(Err("FileReader unavailable".to_owned()));
            }
            return;
        };
        let reader_clone = reader.clone();
        let cb_inner = Rc::clone(&cb_slot);
        let on_load = Closure::<dyn FnMut()>::new(move || {
            let Some(cb) = cb_inner.borrow_mut().take() else {
                return;
            };
            match reader_clone.result() {
                Ok(val) => {
                    if let Some(text) = val.as_string() {
                        cb(Ok((fname.clone(), text)));
                    } else {
                        cb(Err(
                            "Selected theme file could not be decoded as UTF-8 text".to_owned(),
                        ));
                    }
                }
                Err(_) => cb(Err("Failed reading selected theme file".to_owned())),
            }
        });
        reader.set_onloadend(Some(on_load.as_ref().unchecked_ref()));
        on_load.forget();
        let _ = reader.read_as_text(&file);
        input_for_change.remove();
    });

    input.set_onchange(Some(on_change.as_ref().unchecked_ref()));
    on_change.forget();

    if let Some(body) = document.body() {
        let _ = body.append_child(&input);
    }
    input.click();
}

/// Saves the active theme as a `.theme.toml` or `.theme.json` starter file.
///
/// # Errors
/// Returns a plain-language error string if serialization or writing fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_theme_file(
    default_name: &str,
    toml_content: &str,
    json_content: &str,
) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export Current Theme")
        .set_file_name(default_name)
        .add_filter("Lumina Theme (TOML)", &["toml"])
        .add_filter("Lumina Theme (JSON)", &["json"])
        .save_file()
    else {
        return Ok(None);
    };
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let body = if is_json { json_content } else { toml_content };
    std::fs::write(&path, body).map_err(|e| format!("Could not write theme file: {e}"))?;
    let name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok(Some(name))
}

/// Triggers a browser download of the active theme as TOML on `wasm32`.
///
/// # Errors
/// Returns an error string if browser download APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn save_theme_file(
    default_name: &str,
    toml_content: &str,
    _json_content: &str,
) -> Result<Option<String>, String> {
    trigger_browser_download(
        default_name,
        "text/plain;charset=utf-8",
        toml_content.as_bytes(),
    )?;
    Ok(Some(default_name.to_owned()))
}

/// Picks a destination directory for an Engineering Review Package on desktop (`None` on cancel).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn pick_review_package_dir() -> Option<std::path::PathBuf> {
    rfd::FileDialog::new()
        .set_title("Choose Folder for Engineering Review Package")
        .pick_folder()
}

/// Downloads a self-contained `.zip` Engineering Review Package on `wasm32`.
///
/// # Errors
/// Returns an error string if browser download APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn download_review_package_zip(
    base_name: &str,
    entries: &[(String, String)],
) -> Result<String, String> {
    let zip_bytes = build_store_zip(entries);
    let zip_name = format!("{base_name}_review_package.zip");
    trigger_browser_download(&zip_name, "application/zip", &zip_bytes)?;
    Ok(zip_name)
}

/// Bundles flat-bed split STL plates into a single Store-mode `.zip` archive and downloads it.
///
/// # Errors
/// Returns an error string if browser download APIs fail.
#[cfg(target_arch = "wasm32")]
pub fn save_split_plates(
    base_name: &str,
    plates: &[(String, String)],
) -> Result<Option<String>, String> {
    let zip_bytes = build_store_zip(plates);
    let zip_name = format!("{base_name}_split_plates.zip");
    trigger_browser_download(&zip_name, "application/zip", &zip_bytes)?;
    Ok(Some(format!("{zip_name} ({} plates)", plates.len())))
}

#[cfg(target_arch = "wasm32")]
fn trigger_browser_download(filename: &str, mime: &str, bytes: &[u8]) -> Result<(), String> {
    use wasm_bindgen::JsCast;

    let window = web_sys::window().ok_or_else(|| "Browser window unavailable".to_owned())?;
    let document = window
        .document()
        .ok_or_else(|| "Browser document unavailable".to_owned())?;

    let u8_arr = js_sys::Uint8Array::from(bytes);
    let parts = js_sys::Array::new();
    parts.push(&u8_arr.buffer());

    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type(mime);
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts)
        .map_err(|_| "Failed creating Blob".to_owned())?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|_| "Failed creating Blob URL".to_owned())?;

    let el = document
        .create_element("a")
        .map_err(|_| "Failed creating download link".to_owned())?;
    let anchor = el
        .dyn_into::<web_sys::HtmlAnchorElement>()
        .map_err(|_| "Unexpected anchor element".to_owned())?;
    anchor.set_href(&url);
    anchor.set_download(filename);
    let _ = anchor.set_attribute("style", "display:none");
    if let Some(body) = document.body() {
        let _ = body.append_child(&anchor);
    }
    anchor.click();
    anchor.remove();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}

/// Builds a standards-compliant uncompressed (Store, method 0) ZIP archive in pure Rust with
/// IEEE 802.3 CRC-32 checksums. Used for single-click browser split-plate STL downloads.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub fn build_store_zip(entries: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for (name, content) in entries {
        let name_bytes = name.as_bytes();
        let data = content.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let local_offset = out.len() as u32;

        // Local file header (PK\x03\x04)
        out.extend_from_slice(&0x0403_4B50_u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression: 0 (store)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header (PK\x01\x02)
        central_dir.extend_from_slice(&0x0201_4B50_u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // flags
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // compression: store
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    out.extend_from_slice(&central_dir);

    // End of central directory record (PK\x05\x06)
    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4B50_u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk num
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    out
}

#[cfg(any(target_arch = "wasm32", test))]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn store_zip_produces_valid_headers_and_eocd() {
        let entries = vec![
            (
                "plate_frame.stl".to_owned(),
                "solid a\nendsolid a\n".to_owned(),
            ),
            (
                "plate_rods.stl".to_owned(),
                "solid b\nendsolid b\n".to_owned(),
            ),
        ];
        let zip = build_store_zip(&entries);
        assert_eq!(&zip[0..4], &[0x50, 0x4B, 0x03, 0x04]);
        let eocd_pos = zip.len() - 22;
        assert_eq!(&zip[eocd_pos..eocd_pos + 4], &[0x50, 0x4B, 0x05, 0x06]);
        let entry_count = u16::from_le_bytes([zip[eocd_pos + 8], zip[eocd_pos + 9]]);
        assert_eq!(entry_count, 2);
    }
}
