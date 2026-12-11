//! 给本 crate 的产物加 rpath（链接 `rart-core` 的 `arpack/superlu` 动态库）。
//!
//! `[踩过]` `cargo:rustc-link-arg` **不会从依赖传下来**（只有 `rustc-link-search` 会），
//! 不自己加就会「链接成功、一运行 `dyld: Library not loaded` → SIGABRT」。

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=RART_CORE_DIR");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let core = std::env::var("RART_CORE_DIR").ok().map(PathBuf::from).or_else(|| {
        ["../261211-rart-core", "vendor/rart-core", "../rart-core"]
            .iter().map(|c| manifest.join(c)).find(|p| p.join("Cargo.toml").exists())
    });
    let Some(core) = core else {
        println!("cargo:warning=找不到 rart-core 源码树（设 RART_CORE_DIR）");
        return;
    };
    for sub in ["arpack", "superlu"] {
        let dir = core.join("tools").join(sub).join("dist");
        if dir.exists() { println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display()) }
    }
}
