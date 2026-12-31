//! Raises the Windows main-thread stack reserve from the 1 MiB default to 8 MiB
//! (matching Linux and macOS) so unoptimized debug builds do not overflow at startup.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        println!("cargo::rustc-link-arg-bin=steric-app=/STACK:8388608");
    } else if target_env == "gnu" {
        println!("cargo::rustc-link-arg-bin=steric-app=-Wl,--stack,8388608");
    }
}
