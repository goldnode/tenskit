//! THIRD-PARTY-LICENSES.txt: the licences of the Rust crates compiled into tenskit's binaries, checked against what
//! `cargo metadata` names; `TENSKIT_WRITE_THIRD_PARTY=1 cargo test --test third_party` writes it.
//!
//! The binary holds the code of every crate tenskit depends on. Their licences (MIT, Apache-2.0, ISC, the BSD licences,
//! Zlib, and CDLA-Permissive-2.0 for the web's root certificates, which the site of an address is checked against: all of
//! which let the code and data be passed on) ask that their notices go with copies, compiled ones included. So this file
//! goes out with the binaries, in the archives and the packages of each release.
//!
//! Which crates: those `cargo metadata` reaches from this one through normal dependencies, for any platform and with
//! every feature. Build dependencies and procedural macros are left out, since they run while compiling and leave no code
//! in the binary.
//! Of a crate under a choice of licences the MIT text is taken where it has one (it names the copyright holders, and
//! is short), and a NOTICE file is added where a crate has one. A test, so that it runs wherever `cargo test` does,
//! with nothing else installed.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The licence file of a crate, most wanted first.
const NAMES: [&str; 7] =
    ["LICENSE-MIT", "LICENSE-MIT.md", "LICENSE-MIT.txt", "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"];
const NOTICES: [&str; 3] = ["NOTICE", "NOTICE.md", "NOTICE.txt"];

/// Crates whose licence file only names other files: those files, which are taken as well.
const MORE: [(&str, &[&str]); 1] = [(
    "ring",
    &["LICENSE-other-bits", "LICENSE-BoringSSL", "third_party/fiat/LICENSE", "src/polyfill/once_cell/LICENSE-MIT"],
)];

fn text() -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::process::Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--locked", "--all-features"])
        .current_dir(root)
        .output()
        .expect("cargo metadata runs");
    assert!(out.status.success(), "cargo metadata: {}", String::from_utf8_lossy(&out.stderr));
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).expect("cargo metadata's JSON");
    let packages: HashMap<&str, &serde_json::Value> =
        meta["packages"].as_array().unwrap().iter().map(|p| (p["id"].as_str().unwrap(), p)).collect();
    let nodes: HashMap<&str, &serde_json::Value> =
        meta["resolve"]["nodes"].as_array().unwrap().iter().map(|n| (n["id"].as_str().unwrap(), n)).collect();
    let root_id = meta["resolve"]["root"].as_str().unwrap();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut todo = vec![root_id];
    while let Some(id) = todo.pop() {
        if !seen.insert(id) {
            continue;
        }
        for dep in nodes[id]["deps"].as_array().unwrap() {
            let normal = dep["dep_kinds"].as_array().unwrap().iter().any(|k| k["kind"].is_null());
            let target = packages[dep["pkg"].as_str().unwrap()];
            let macro_crate = target["targets"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["kind"].as_array().unwrap().iter().any(|k| k == "proc-macro"));
            if normal && !macro_crate {
                todo.push(dep["pkg"].as_str().unwrap());
            }
        }
    }
    seen.remove(root_id);
    // By name and version, in order.
    let crates: BTreeMap<(String, String), &serde_json::Value> = seen
        .iter()
        .map(|id| {
            let p = packages[id];
            ((p["name"].as_str().unwrap().to_string(), p["version"].as_str().unwrap().to_string()), p)
        })
        .collect();
    let mut parts = vec![
        "The licences of the Rust crates compiled into tenskit's binaries.\n\
         tenskit itself is under the MIT licence or the Apache License 2.0, at your option\n\
         (LICENSE-MIT, LICENSE-APACHE). The Rust standard library, compiled in as well, is under the MIT licence or the\n\
         Apache License 2.0 (https://www.rust-lang.org/policies/licenses). Written by tests/third_party.rs.\n"
            .to_string(),
    ];
    let rule = "=".repeat(100);
    for ((name, version), p) in &crates {
        let dir = PathBuf::from(p["manifest_path"].as_str().unwrap()).parent().unwrap().to_path_buf();
        let repository = p["repository"].as_str().unwrap_or("");
        // Nothing goes out without its licence by mistake: not for want of a file, nor because it is in another one.
        let file = NAMES.iter().find_map(|n| named(&dir, n));
        let file = file.unwrap_or_else(|| panic!("{name} {version} has no licence file in {}", dir.display()));
        let mut licence = read(&file);
        let more = MORE.iter().find(|(of, _)| of == name).map_or(&[][..], |(_, files)| files);
        assert!(
            !more.is_empty() || licence.len() > 1000 || !licence.contains("LICENSE-"),
            "the licence file of {name} {version} names another file, which must be in MORE"
        );
        for other in more {
            licence.push_str(&format!("\n\n{}\n{name}'s {other}\n{0}\n\n{}", "-".repeat(100), read(&dir.join(other))));
        }
        let mut head = format!("{rule}\n{name} {version}\nlicence: {}", p["license"].as_str().unwrap_or("?"));
        if !repository.is_empty() {
            head.push_str(&format!("\n{repository}"));
        }
        parts.push(format!("{head}\n{rule}\n\n{licence}\n"));
        for notice in NOTICES {
            if let Some(file) = named(&dir, notice) {
                let body = read(&file);
                let dashes = "-".repeat(100);
                parts.push(format!("{dashes}\n{name}'s {notice}\n{dashes}\n\n{body}\n"));
            }
        }
    }
    parts.join("\n")
}

/// The text of a file, with the line endings of Unix and no empty lines around it.
fn read(file: &Path) -> String {
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    text.replace("\r\n", "\n").trim().to_string()
}

/// The file of `dir` called `name`, whatever the case of its letters (windows-rs's crates carry `license-mit`): read
/// from the directory's listing, so that Linux, whose file names keep case, and macOS and Windows, whose do not, find
/// the same file.
fn named(dir: &Path, name: &str) -> Option<PathBuf> {
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    files.into_iter().rev().find(|f| f.eq_ignore_ascii_case(name)).map(|f| dir.join(f))
}

#[test]
fn third_party_licences_are_what_cargo_metadata_names() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("THIRD-PARTY-LICENSES.txt");
    let wanted = text();
    if std::env::var_os("TENSKIT_WRITE_THIRD_PARTY").is_some() {
        std::fs::write(&file, &wanted).expect("THIRD-PARTY-LICENSES.txt written");
        return;
    }
    let found = std::fs::read_to_string(&file).unwrap_or_default();
    assert!(
        found == wanted,
        "THIRD-PARTY-LICENSES.txt is not what tests/third_party.rs writes: run \
         TENSKIT_WRITE_THIRD_PARTY=1 cargo test --test third_party, and commit the file"
    );
}
