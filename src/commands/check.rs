//! # `tenskit check`
//!
//! Says whether files are sound: whole, laid out as their format asks, with every part there and, when asked, with the
//! contents that were downloaded and no broken numbers among the weights.
//!
//! ```text
//!   FILE: ok
//!   FILE: error: RULE: what is wrong
//!   FILE: warning: RULE: what is odd
//! ```
//!
//! Every fault that can be found in one reading is reported, not only the first. A file that cannot be looked at (there is
//! none, or its kind is not supported) is not called broken: that is an error of the command, with exit code 2.
//!
//! Not here: whether the weights are any good. A sound file can hold a poor model.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};
use tensformats::canonical::CanonicalFile;
use tensformats::header::{self, HeaderStart};
use tensformats::hf_dir::{HfDirectory, ShardIndex};
use tensformats::rules::OnFail;
use tensformats::{Error, gguf};

use super::JSON_FORMAT;
use crate::cli::CheckArgs;
use crate::model::{CutOff, Tensor, locate, not_a_model, options, part_paths, plain_message, start_of};
use crate::out::{Answer, Out, Trouble, warn};
use crate::scan::scan;
use crate::text::clean;
use crate::{hash, rules};

/// How many findings of one rule are shown for a file: a mistake in every tensor is one mistake to the reader.
const FEW: usize = 3;

/// How much of a file with a broken header is read to see whether it was cut off. Real headers are shorter: the longest in
/// 400 public models has 18 MiB.
const LONGEST_HEADER: u64 = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Warning,
    Error,
}

struct Finding {
    level: Level,
    rule: &'static str,
    text: String,
}

fn error(rule: &'static str, text: impl Into<String>) -> Finding {
    Finding { level: Level::Error, rule, text: text.into() }
}

fn warning(rule: &'static str, text: impl Into<String>) -> Finding {
    Finding { level: Level::Warning, rule, text: text.into() }
}

/// What was found about one file or directory.
#[derive(Default)]
struct Report {
    findings: Vec<Finding>,
    /// Whether its contents were compared with a hash and are the same.
    same: bool,
    /// Whether its weights were read.
    read: bool,
}

/// The state of one run.
struct Check<'a> {
    args: &'a CheckArgs,
    out: Out,
    /// The files already looked at: a shell's `*.gguf` names the parts of a split model that its first part leads to.
    seen: HashSet<PathBuf>,
    reports: Vec<Json>,
    faults: bool,
    failed: bool,
}

/// Runs the command.
pub fn run(args: &CheckArgs) -> Result<Answer, Trouble> {
    if let Some(id) = &args.explain {
        let text = rules::explain(id)
            .ok_or_else(|| Trouble::Said(format!("there is no rule {id}; see tenskit help check")))?;
        let mut out = Out::new(&args.showing);
        out.text(&text)?;
        out.finish()?;
        return Ok(Answer::Yes);
    }
    if let Some(wanted) = &args.sha256 {
        if wanted.len() != 64 || !hash::is_hash(wanted) {
            return Err(Trouble::Said("--sha256: a SHA-256 has 64 digits, 0-9 and a-f".into()));
        }
        if args.models.len() != 1 {
            return Err(Trouble::Said("--sha256: give one file".into()));
        }
    }
    let mut check = Check {
        args,
        out: Out::new(&args.showing),
        seen: HashSet::new(),
        reports: Vec::new(),
        faults: false,
        failed: false,
    };
    for name in &args.models {
        match locate(name) {
            Ok((path, parts)) => check.model(&path, &parts)?,
            Err(message) => check.cannot(&message),
        }
    }
    if args.showing.json {
        let document = json!({"format": JSON_FORMAT, "files": check.reports});
        check.out.json(&document)?;
    }
    check.out.finish()?;
    if check.failed {
        // What could not be checked has been said already.
        return Ok(Answer::Failed);
    }
    Ok(if check.faults { Answer::No } else { Answer::Yes })
}

impl Check<'_> {
    /// Says that something could not be checked, and goes on with the rest.
    fn cannot(&mut self, message: &str) {
        self.failed = true;
        warn(message);
    }

    /// Prints what was found about a file.
    fn report(&mut self, path: &Path, report: Report) -> Result<(), Trouble> {
        let shown = clean(&path.to_string_lossy()).into_owned();
        let bad = |f: &Finding| f.level == Level::Error || self.args.strict;
        let ok = !report.findings.iter().any(bad);
        self.faults |= !ok;
        if self.args.showing.json {
            let findings =
                report.findings.iter().map(|f| json!({"level": f.level.name(), "rule": f.rule, "text": f.text}));
            self.reports.push(json!({
                "path": path.to_string_lossy(),
                "ok": ok,
                "weights_read": report.read,
                "contents_compared": report.same || report.findings.iter().any(|f| f.rule == "hash-differs"),
                "findings": findings.collect::<Vec<_>>(),
            }));
            return Ok(());
        }
        if report.findings.is_empty() {
            let read = if report.read { ", with no broken values" } else { "" };
            let same = if report.same { ", and the contents match the hash" } else { "" };
            self.out.line(&format!("{shown}: ok{read}{same}"))?;
        }
        let mut told: HashMap<&str, usize> = HashMap::new();
        for f in &report.findings {
            let count = told.entry(f.rule).or_default();
            *count += 1;
            if *count > FEW && !self.args.verbose {
                continue;
            }
            self.out.line(&format!("{shown}: {}: {}: {}", f.level.name(), f.rule, clean(&f.text)))?;
        }
        for (rule, count) in told.into_iter().filter(|(_, count)| *count > FEW && !self.args.verbose) {
            warn(&format!("{shown}: {} more of {rule}; -v shows them", count - FEW));
        }
        // Each file is shown as soon as it is done: reading a large one takes a while.
        self.out.finish()
    }

    fn model(&mut self, path: &Path, parts: &[PathBuf]) -> Result<(), Trouble> {
        if path.is_dir() || path.to_string_lossy().ends_with(".safetensors.index.json") {
            if self.args.sha256.is_some() {
                self.cannot(&format!("{}: --sha256 is for one file", path.display()));
                return Ok(());
            }
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            return self.directory(if path.is_dir() { path } else { parent });
        }
        let Some(first) = self.file(path)? else { return Ok(()) };
        if self.args.single || self.args.sha256.is_some() {
            return Ok(());
        }
        self.other_parts(path, first, parts)
    }

    /// Checks one file and prints the result. Gives the file if it could be read.
    fn file(&mut self, path: &Path) -> Result<Option<CanonicalFile>, Trouble> {
        if !self.seen.insert(path.to_path_buf()) {
            return Ok(None);
        }
        let mut report = Report::default();
        let file = match look(path, &mut report) {
            Ok(file) => file,
            Err(message) => {
                self.cannot(&message);
                return Ok(None);
            }
        };
        if let Some(file) = file.as_ref().filter(|_| self.args.data || self.args.all) {
            self.weights(path, file, &mut report);
        }
        self.contents(path, &mut report);
        self.report(path, report)?;
        Ok(file)
    }

    /// Reads the weights and notes what no weight should be.
    fn weights(&mut self, path: &Path, file: &CanonicalFile, report: &mut Report) {
        let tensors: Vec<Tensor> = file.tensors.iter().map(|t| Tensor::new(t, 0)).collect();
        match scan(path, &tensors, !self.args.showing.quiet) {
            Ok(faults) => {
                report.read = true;
                report.findings.extend(faults.into_iter().map(|(rule, text)| match rule {
                    "nan-values" | "infinite-values" => error(rule, text),
                    _ => warning(rule, text),
                }));
            }
            Err(message) => self.cannot(&message),
        }
    }

    /// Compares the contents with a hash, if that was asked for.
    fn contents(&mut self, path: &Path, report: &mut Report) {
        let wanted = match &self.args.sha256 {
            Some(hash) => hash.to_lowercase(),
            None if self.args.hash || self.args.all => match hash::recorded(path) {
                Some(hash) => hash,
                None => {
                    report.findings.push(warning(
                        "no-recorded-hash",
                        "no hash was recorded for this file, so its contents were not compared",
                    ));
                    return;
                }
            },
            None => return,
        };
        match hash::differs(path, &wanted, !self.args.showing.quiet) {
            Ok(None) => report.same = true,
            Ok(Some(found)) => {
                let text = format!("the contents have the hash {found}, and should have {wanted}");
                report.findings.push(error("hash-differs", text));
            }
            Err(e) => self.cannot(&format!("{}: {e}", path.display())),
        }
    }

    /// Checks the other parts of a split model, and that they fit together, given its first part. Another part than the
    /// first is checked alone.
    fn other_parts(&mut self, path: &Path, first: CanonicalFile, parts: &[PathBuf]) -> Result<(), Trouble> {
        let is_gguf = first.provenance.format_id == "gguf";
        let number = |key: &str| first.metadata.get(key).and_then(|v| v.as_u64());
        let paths = if !parts.is_empty() { parts.to_vec() } else { part_paths(path).unwrap_or_default() };
        let is_first = paths.first().is_some_and(|p| p == path);
        let split = if is_gguf { number("split.count").unwrap_or(1) > 1 } else { paths.len() > 1 };
        if !split || !is_first {
            return Ok(());
        }
        let mut whole = true;
        for part in &paths[1..] {
            if part.is_file() {
                whole &= self.file(part)?.is_some();
            } else if self.seen.insert(part.clone()) {
                whole = false;
                let text = format!("this part of {} is not there", path.display());
                self.report(part, Report { findings: vec![error("missing-part", text)], ..Report::default() })?;
            }
        }
        if whole
            && is_gguf
            && let Err(e) = gguf::join_parts(first, path, parts, &options())
        {
            let text = plain_message(&e);
            self.report(path, Report { findings: vec![error("parts-do-not-fit", text)], ..Report::default() })?;
        }
        Ok(())
    }

    fn directory(&mut self, root: &Path) -> Result<(), Trouble> {
        let mut names: Vec<PathBuf> = match std::fs::read_dir(root) {
            Ok(entries) => entries.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.is_file()).collect(),
            Err(e) => {
                self.cannot(&format!("{}: {e}", root.display()));
                return Ok(());
            }
        };
        names.sort();
        let ends = |path: &Path, end: &str| path.to_string_lossy().ends_with(end);

        let mut findings = Vec::new();
        for path in names.iter().filter(|p| ends(p, ".json")) {
            if let Err(e) = read_json(path) {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                findings.push(error("bad-json", format!("{name}: {e}")));
            }
        }
        // The files the model says it has, and any other weights beside them.
        let index = match names.iter().find(|p| ends(p, ".safetensors.index.json")).map(|p| ShardIndex::read(p)) {
            Some(Ok(index)) => Some(index),
            // A mistake in its JSON has been reported above.
            Some(Err(Error::Json { .. })) | None => None,
            Some(Err(e)) => {
                findings.push(error("bad-json", plain_message(&e)));
                None
            }
        };
        let mut weights: Vec<PathBuf> =
            names.iter().filter(|p| ends(p, ".safetensors") || ends(p, ".gguf")).cloned().collect();
        if let Some(index) = &index {
            weights.extend(index.weight_map.values().map(|name| root.join(name)));
            weights.sort();
            weights.dedup();
        }
        if weights.is_empty() {
            let message = match HfDirectory::open(root) {
                Err(Error::Unsupported { detail, .. }) => detail,
                _ => "there are no GGUF or safetensors files in this directory".into(),
            };
            self.cannot(&format!("{}: {message}", root.display()));
            return Ok(());
        }

        // With no weights at all the directory was fetched for its settings, or its download never began: one fault, and
        // not one for each file.
        if weights.len() > 1 && !weights.iter().any(|path| path.exists()) {
            let first = weights[0].file_name().unwrap_or_default().to_string_lossy();
            let text = format!("none of the {} files the index names is there, such as {first}", weights.len());
            findings.push(error("missing-part", text));
            weights.clear();
        }

        let mut places: HashMap<String, String> = HashMap::new();
        let mut whole = true;
        for path in &weights {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if !path.is_file() {
                whole = false;
                if self.seen.insert(path.clone()) {
                    let text = "the index of the directory names this file, and it is not there";
                    self.report(path, Report { findings: vec![error("missing-part", text)], ..Report::default() })?;
                }
                continue;
            }
            match self.file(path)? {
                Some(file) => {
                    places.extend(file.tensors.iter().map(|t| (t.name.clone(), name.clone())));
                    // Without an index only the names of the files say which parts there should be.
                    if index.is_none() {
                        self.other_parts(path, file, &[])?;
                    }
                }
                None => whole = false,
            }
        }
        if let Some(index) = index.filter(|_| whole && !weights.is_empty()) {
            findings.extend(compare_index(&index, &places));
        }
        if self.args.hash || self.args.all {
            // The small files too: a damaged tokenizer spoils a model as surely as damaged weights.
            for path in names.iter().filter(|p| !weights.contains(p)) {
                if hash::recorded(path).is_some() && self.seen.insert(path.clone()) {
                    let mut report = Report::default();
                    self.contents(path, &mut report);
                    self.report(path, report)?;
                }
            }
        }
        if !findings.is_empty() {
            self.report(root, Report { findings, ..Report::default() })?;
        }
        Ok(())
    }
}

impl Level {
    fn name(self) -> &'static str {
        match self {
            Level::Warning => "warning",
            Level::Error => "error",
        }
    }
}

/// Reads a file's header and notes what is wrong with it. Gives the file if it could be read.
///
/// # Errors
///
/// A message when the file cannot be looked at, which says nothing about whether it is sound.
fn look(path: &Path, report: &mut Report) -> Result<Option<CanonicalFile>, String> {
    let findings = &mut report.findings;
    for end in ["aria2", "part", "partial", "incomplete", "crdownload"] {
        let mut beside = path.as_os_str().to_os_string();
        beside.push(format!(".{end}"));
        if Path::new(&beside).exists() {
            let name = Path::new(&beside).file_name().unwrap_or_default().to_string_lossy().into_owned();
            findings.push(warning(
                "unfinished-download",
                format!("{name} is beside it, so its download may not have finished"),
            ));
        }
    }
    let length = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let file = match tensformats::read_file(path, &options()) {
        Ok(file) => file,
        Err(Error::UnknownFormat { .. }) => {
            findings.push(match not_a_model(&start_of(path)) {
                Some(why) => error("not-a-model", why),
                // A safetensors file is only known by its whole header.
                None => cut_off(path, length)
                    .unwrap_or_else(|| error("not-a-model", "this is not a GGUF or safetensors file")),
            });
            return Ok(None);
        }
        Err(Error::RuleViolation { rule, detail, .. }) => {
            findings.push(cut_off(path, length).unwrap_or_else(|| error(rule.id, detail)));
            return Ok(None);
        }
        Err(e) => {
            let Some(finding) = cut_off(path, length) else {
                return Err(format!("{}: {}", path.display(), plain_message(&e)));
            };
            findings.push(finding);
            return Ok(None);
        }
    };
    // A later part of a split model holds no general keys: they are the first part's.
    let later = file.metadata.get("split.no").and_then(|v| v.as_u64()).is_some_and(|n| n > 0);
    for w in &file.provenance.warnings {
        let text = w.message.replace(" (accepted because the read is lenient)", "");
        match w.rule.and_then(tensformats::rules::by_id) {
            Some(rule) if rule.id == "gguf-general-keys" && later => {}
            Some(rule) if rule.on_fail == OnFail::Reject => findings.push(error(rule.id, text)),
            Some(rule) => findings.push(warning(rule.id, text)),
            None => findings.push(warning(rules::UNUSUAL, text)),
        }
    }
    let end = file.tensors.iter().map(|t| (t.data.offset() + t.data.len()) as u64).max();
    if let Some(end) = end.filter(|_| file.provenance.format_id == "gguf") {
        let alignment =
            file.metadata.get("general.alignment").and_then(|v| v.as_u64()).filter(|a| *a > 0).unwrap_or(32);
        let extra = length.saturating_sub(end.next_multiple_of(alignment));
        if extra > 0 {
            findings.push(warning("extra-data", format!("{extra} bytes follow the last tensor")));
        }
    }
    Ok(Some(file))
}

/// The finding for a file shorter than its header says, if that is what is wrong with it.
fn cut_off(path: &Path, length: u64) -> Option<Finding> {
    if let Ok(header) = header::read_file(path, &options()) {
        return CutOff::of(&header, length).map(|cut| error("cut-off", cut.to_string()));
    }
    // Not even the header is whole, or it is damaged. Read as the start of a longer file, it says how much it needs; more
    // than any header has is a damaged length, for which the format library's own words are better.
    let mut start = Vec::new();
    std::fs::File::open(path).ok()?.take(LONGEST_HEADER).read_to_end(&mut start).ok()?;
    match header::read_start(&start, None, path, &options()) {
        Ok(HeaderStart::NeedsMore { at_least }) if (length + 1..=LONGEST_HEADER).contains(&at_least) => Some(error(
            "cut-off",
            format!(
                "the file ends inside its header, which needs at least {at_least} bytes, and it has {length}: it is cut \
                 off, or the header is damaged"
            ),
        )),
        _ => None,
    }
}

fn read_json(path: &Path) -> Result<(), String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    serde_json::from_reader::<_, serde::de::IgnoredAny>(std::io::BufReader::new(file))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Compares the index of a model directory with where its tensors are.
fn compare_index(index: &ShardIndex, places: &HashMap<String, String>) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut tell = |level: Level, rule: &'static str, mut names: Vec<&String>, what: &str| {
        names.sort();
        if let Some(first) = names.first() {
            let more = if names.len() > 1 { format!(" and {} more", names.len() - 1) } else { String::new() };
            findings.push(Finding { level, rule, text: format!("{first}{more}: {what}") });
        }
    };
    let listed = &index.weight_map;
    let missing = listed.keys().filter(|name| !places.contains_key(*name)).collect();
    tell(Level::Error, "missing-tensor", missing, "the index lists it, and no file has it");
    let moved =
        listed.iter().filter(|(name, file)| places.get(*name).is_some_and(|p| p != *file)).map(|(n, _)| n).collect();
    tell(Level::Error, "index-differs", moved, "it is in another file than the index says");
    let shards: HashSet<&String> = listed.values().collect();
    let unlisted = places
        .iter()
        .filter(|(name, file)| shards.contains(file) && !listed.contains_key(*name))
        .map(|(n, _)| n)
        .collect();
    tell(Level::Warning, "index-differs", unlisted, "it is in a file, and the index does not list it");
    findings
}
