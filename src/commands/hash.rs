//! # `tenskit hash`
//!
//! Prints a hash of each tensor, or one of all of them, and compares a model with hashes printed earlier.
//!
//! The hash of a tensor is the SHA-256 of a line that says what it is, and its data:
//!
//! ```text
//!   Q4_K 2048x2048\n<the data, as it is in the file>
//! ```
//!
//! So it is the same wherever the tensor is kept: in another file, under other metadata, in GGUF or in safetensors. The
//! hash of all the tensors is that of the lines this command prints for them, sorted by name. Both can be worked out
//! with `sha256sum` alone, and must never change: people keep the hashes.

use std::collections::HashMap;
use std::io::Read;

use serde_json::json;
use sha2::{Digest, Sha256};

use super::JSON_FORMAT;
use crate::cli::HashArgs;
use crate::hash::{hex, is_hash};
use crate::model::{Model, Tensor};
use crate::out::{Answer, Out, Trouble, warn};
use crate::progress::Progress;
use crate::select::Selector;
use crate::text::{clean, item};
use crate::weights::{Reader, each};

/// Runs the command.
pub fn run(args: &HashArgs) -> Result<Answer, Trouble> {
    let selector = Selector::new(&args.patterns, &args.selecting).map_err(Trouble::Said)?;
    let list = args.check.as_deref().map(read_list).transpose().map_err(Trouble::Said)?;
    let model = Model::open(&args.model, &args.reading).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    let showing = args.showing();
    let mut out = Out::new(&showing);
    if let Some(list) = list {
        return compare(&model, &list, &mut out, showing.quiet);
    }
    let tensors: Vec<&Tensor> = model.tensors.iter().filter(|t| selector.takes(t)).collect();
    if tensors.is_empty() {
        warn(&format!("{}: no tensor matches", args.model));
        return Ok(Answer::No);
    }
    let hashes = hashes(&model, &tensors, !showing.quiet).map_err(Trouble::Said)?;
    if args.json {
        let list: Vec<_> = tensors.iter().zip(&hashes).map(|(t, h)| json!({"name": t.name, "sha256": h})).collect();
        out.json(&json!({
            "format": JSON_FORMAT,
            "model": model.path.to_string_lossy(),
            "total": total(&tensors, &hashes),
            "tensors": list,
        }))?;
    } else if args.total {
        out.line(&format!("{}  {}", total(&tensors, &hashes), clean(&args.model)))?;
    } else {
        for (t, hash) in tensors.iter().zip(&hashes) {
            out.line(&line(hash, &t.name))?;
        }
    }
    out.finish()?;
    Ok(Answer::Yes)
}

/// A line of the list. A line break in a name is written `\n` and a backslash `\\`, so that no two names look alike.
fn line(hash: &str, name: &str) -> String {
    format!("{hash}  {}", item(name))
}

/// The hash of all the tensors together, whatever order the file has them in.
fn total(tensors: &[&Tensor], hashes: &[String]) -> String {
    let mut lines: Vec<(String, &String)> = tensors.iter().map(|t| item(&t.name)).zip(hashes).collect();
    lines.sort_unstable();
    let mut all = Sha256::new();
    for (name, hash) in lines {
        all.update(format!("{hash}  {name}\n"));
    }
    hex(&all.finalize())
}

/// The hash of each tensor.
fn hashes(model: &Model, tensors: &[&Tensor], progress: bool) -> Result<Vec<String>, String> {
    const STEP: u64 = 1 << 20;
    let progress = Progress::new(tensors.iter().map(|t| t.bytes.unwrap_or(0)).sum(), progress);
    each(tensors, |reader: &mut Reader, t| {
        let mut hash = Sha256::new_with_prefix(format!("{} {}\n", t.type_name(), t.shape_text()));
        let bytes = t.bytes.ok_or_else(|| format!("{}: its size is not known", t.name))?;
        let mut at = 0;
        while at < bytes {
            let length = STEP.min(bytes - at);
            hash.update(reader.read(&model.files[t.file], t.offset + at, length as usize)?);
            progress.add(length);
            at += length;
        }
        Ok(hex(&hash.finalize()))
    })
}

/// Reads a list this command printed: a name, as printed, with its hash.
fn read_list(path: &str) -> Result<Vec<(String, String)>, String> {
    let text = if path == "-" {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text).map(|_| text)
    } else {
        std::fs::read_to_string(path)
    }
    .map_err(|e| format!("{path}: {e}"))?;
    let mut list = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, line)| !line.is_empty()) {
        match line.split_once("  ") {
            Some((hash, name)) if hash.len() == 64 && is_hash(hash) => {
                list.push((name.to_string(), hash.to_lowercase()));
            }
            _ => return Err(format!("{path}: line {} is not one that tenskit hash prints", i + 1)),
        }
    }
    if list.is_empty() { Err(format!("{path}: there are no hashes in it")) } else { Ok(list) }
}

/// Compares the tensors with a list, in the words `sha256sum -c` uses.
fn compare(model: &Model, list: &[(String, String)], out: &mut Out, quiet: bool) -> Result<Answer, Trouble> {
    let places: HashMap<String, &Tensor> = model.tensors.iter().map(|t| (item(&t.name), t)).collect();
    let listed: Vec<Option<&Tensor>> = list.iter().map(|(name, _)| places.get(name).copied()).collect();
    let there: Vec<&Tensor> = listed.iter().copied().flatten().collect();
    let mut found = hashes(model, &there, !quiet).map_err(Trouble::Said)?.into_iter();
    let (mut missing, mut failed) = (0, 0);
    for ((name, wanted), tensor) in list.iter().zip(&listed) {
        // There is a hash for each tensor that is there, in the same order.
        let word = match tensor.and_then(|_| found.next()) {
            None => {
                missing += 1;
                "MISSING"
            }
            Some(hash) if hash == *wanted => "OK",
            Some(_) => {
                failed += 1;
                "FAILED"
            }
        };
        out.line(&format!("{}: {word}", clean(name)))?;
    }
    out.finish()?;
    let names: std::collections::HashSet<&String> = list.iter().map(|(name, _)| name).collect();
    let others = places.keys().filter(|name| !names.contains(name)).count();
    if !quiet {
        if failed > 0 {
            warn(&format!("{failed} of {} tensors differ from the list", there.len()));
        }
        if missing > 0 {
            warn(&format!("{missing} of the {} tensors listed are not in the model", list.len()));
        }
        if others > 0 {
            warn(&format!("the model also has {others} tensors that are not in the list"));
        }
    }
    Ok(if failed + missing > 0 { Answer::No } else { Answer::Yes })
}
