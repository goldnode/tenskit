//! # `tenskit diff`
//!
//! Says what differs between two models: first in a sentence, then a line for each difference.
//!
//! ```text
//!   --header     names, formats, shapes and metadata: only the headers are read
//!   (none)       also whether the data of each tensor is the same, byte for byte
//!   --values     how far apart the numbers are, unpacking quantized formats; metadata is left out
//! ```
//!
//! Tensors are matched by name. The order in a file, and how a model is split, make no difference. The tensors of a
//! Hugging Face model compared with a GGUF file are first described as a conversion would write them ([`crate::convert`]).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value as Json, json};
use tensmath::dtype::DTypeKind;

use super::JSON_FORMAT;
use super::ls::compare_names;
use crate::cli::{DiffArgs, DiffKey, Reading};
use crate::convert::{Converted, Source, align, as_gguf};
use crate::fold::fold;
use crate::model::{Kind, Model, Tensor};
use crate::out::{Answer, Cell, Out, Table, Trouble, share, warn};
use crate::progress::Progress;
use crate::select::{Selector, shell_pattern};
use crate::text::{clean, cut};
use crate::value::Value;
use crate::weights::{Reader, each, pieces};

/// The keys that say how a model is split, which is no difference between models.
const SPLIT_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];

/// The most characters of a metadata value that are shown.
const LONG: usize = 60;

/// Which side has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Change {
    Added,
    Removed,
    Changed,
}

impl Change {
    fn sign(self) -> &'static str {
        match self {
            Change::Added => "+",
            Change::Removed => "-",
            Change::Changed => "~",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Change::Added => "added",
            Change::Removed => "removed",
            Change::Changed => "changed",
        }
    }
}

/// A metadata key that is not the same in both.
struct KeyChange<'a> {
    change: Change,
    key: &'a str,
    a: Option<Value<'a>>,
    b: Option<Value<'a>>,
}

/// How two tensors, or two parts of them, compare: sums from which the error is made.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Sums {
    /// Whether any byte differs.
    differ: bool,
    /// The sums of the squares of the difference, of A and of B, and of the products of A and B.
    difference: f64,
    a: f64,
    b: f64,
    product: f64,
    /// The largest difference.
    largest: f64,
    /// How many places have a number on one side, and on the other something that is none, or another infinity.
    broken: u64,
    /// Whether the values were not measured, being complex numbers. Then only `differ` says anything.
    unmeasured: bool,
}

impl Sums {
    fn add(&mut self, x: &[f32], y: &[f32]) {
        for (x, y) in x.chunks(4096).zip(y.chunks(4096)) {
            let part = Sums::of(x, y);
            // The squares of any finite f32 values fit an f64, so a sum that is not finite comes from a value that is
            // not.
            if (part.a + part.b).is_finite() {
                self.merge(&part);
                continue;
            }
            for (&x, &y) in x.iter().zip(y) {
                if x.is_finite() && y.is_finite() {
                    self.merge(&Sums::of(&[x], &[y]));
                } else if x != y && !(x.is_nan() && y.is_nan()) {
                    self.broken += 1;
                }
            }
        }
    }

    fn of(x: &[f32], y: &[f32]) -> Sums {
        /// Added side by side, so that the compiler can use vector instructions.
        const LANES: usize = 4;
        let mut sums = [[0f64; LANES]; 5];
        let mut take = |x: &[f32], y: &[f32]| {
            for (lane, (&x, &y)) in x.iter().zip(y).enumerate() {
                let (x, y) = (f64::from(x), f64::from(y));
                let d = x - y;
                sums[0][lane] += d * d;
                sums[1][lane] += x * x;
                sums[2][lane] += y * y;
                sums[3][lane] += x * y;
                sums[4][lane] = if d.abs() > sums[4][lane] { d.abs() } else { sums[4][lane] };
            }
        };
        let ((xs, x_rest), (ys, y_rest)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
        for (x, y) in xs.iter().zip(ys) {
            take(x, y);
        }
        take(x_rest, y_rest);
        let sum = |i: usize| sums[i].iter().sum();
        Sums {
            differ: false,
            difference: sum(0),
            a: sum(1),
            b: sum(2),
            product: sum(3),
            largest: sums[4].iter().fold(0.0, |m, v| m.max(*v)),
            broken: 0,
            unmeasured: false,
        }
    }

    fn merge(&mut self, other: &Sums) {
        self.differ |= other.differ;
        self.difference += other.difference;
        self.a += other.a;
        self.b += other.b;
        self.product += other.product;
        self.largest = self.largest.max(other.largest);
        self.broken += other.broken;
        self.unmeasured |= other.unmeasured;
    }

    /// The root-mean-square of the difference divided by that of A. Infinite when a number became none, or when A is
    /// zero throughout and B is not, or when they were not measured and are not the same.
    fn error(&self) -> f64 {
        if self.broken > 0 || (self.unmeasured && self.differ) {
            f64::INFINITY
        } else if self.difference == 0.0 {
            0.0
        } else {
            (self.difference / self.a).sqrt()
        }
    }

    fn largest(&self) -> f64 {
        if self.broken > 0 || (self.unmeasured && self.differ) { f64::INFINITY } else { self.largest }
    }

    fn cosine(&self) -> Option<f64> {
        let lengths = (self.a * self.b).sqrt();
        (self.broken == 0 && lengths > 0.0).then(|| self.product / lengths)
    }
}

/// A tensor of either model, or of both.
struct Pair<'a> {
    a: Option<&'a Source>,
    b: Option<&'a Source>,
    /// How the data compares, if it was looked at.
    sums: Option<Sums>,
}

impl Pair<'_> {
    fn tensors(&self) -> (Option<&Tensor>, Option<&Tensor>) {
        (self.a.map(|s| &s.tensor), self.b.map(|s| &s.tensor))
    }

    fn name(&self) -> &str {
        let (a, b) = self.tensors();
        a.or(b).map_or("", |t| &t.name)
    }

    fn change(&self) -> Change {
        match (self.a, self.b) {
            (None, _) => Change::Added,
            (_, None) => Change::Removed,
            _ => Change::Changed,
        }
    }

    /// The two tensors, when both are there and have the same shape.
    fn alike(&self) -> Option<(&Tensor, &Tensor)> {
        let (a, b) = self.tensors();
        a.zip(b).filter(|(a, b)| a.shape == b.shape)
    }

    fn same_type(&self) -> bool {
        self.alike().is_some_and(|(a, b)| a.format == b.format)
    }

    /// Whether the two count as the same.
    fn same(&self, tolerance: Option<f64>) -> bool {
        let Some(sums) = self.sums else { return self.same_type() };
        (self.same_type() && !sums.differ) || tolerance.is_some_and(|t| sums.error() <= t)
    }

    /// What is shown for A and for B.
    fn sides(&self, values: bool) -> (String, String) {
        let short = values && self.alike().is_some();
        let show = |t: Option<&Tensor>| match t {
            None => "-".into(),
            Some(t) if short => clean(t.type_name()).into_owned(),
            Some(t) => format!("{} {}", clean(t.type_name()), t.shape_text()),
        };
        let (a, b) = self.tensors();
        let (a, mut b) = (show(a), show(b));
        if !values && self.same_type() {
            b.push_str(", other values");
        }
        (a, b)
    }
}

/// A line about tensors.
struct Line {
    change: Change,
    name: String,
    a: String,
    b: String,
    sums: Option<Sums>,
    count: usize,
}

/// Runs the command.
pub fn run(args: &DiffArgs) -> Result<Answer, Trouble> {
    let selector = Selector::new(&args.patterns, &args.selecting).map_err(Trouble::Said)?;
    let ignored = args
        .ignore_key
        .iter()
        .map(|p| shell_pattern(p, false))
        .collect::<Result<Vec<_>, _>>()
        .map_err(Trouble::Said)?;
    let tolerance = args.tolerance;
    if tolerance.is_some_and(|t| t.is_nan() || t < 0.0) {
        return Err(Trouble::Said("--tolerance: give a fraction, such as 0.01 for one per cent".into()));
    }
    if !args.values && matches!(args.sort, Some(DiffKey::Error | DiffKey::Max)) {
        return Err(Trouble::Said("--sort error and --sort max need --values".into()));
    }
    let open = |name: &str, reading: &Reading| {
        if args.header { Model::look(name, reading, &args.going) } else { Model::open(name, reading) }
    };
    let a = open(&args.a, &args.reading).map_err(Trouble::Said)?;
    let b = open(&args.b, &args.reading).map_err(Trouble::Said)?;
    a.show_warnings(args.reading.verbose);
    b.show_warnings(args.reading.verbose);

    let matched = Matched::new(&a, &b);
    let mut pairs = match_tensors(&matched, &selector);
    let chosen = !args.patterns.is_empty() || args.selecting.given();
    if chosen && pairs.is_empty() {
        return Err(Trouble::Said("no tensor of either model matches".into()));
    }
    if !args.header {
        compare_data(&a, &b, &mut pairs, args.values, !args.showing.quiet).map_err(Trouble::Said)?;
    }
    // Someone who asks for numbers or for certain tensors is not asking about the settings.
    let comparable =
        (a.kind == Kind::Gguf) == (b.kind == Kind::Gguf) && (a.kind == Kind::Directory) == (b.kind == Kind::Directory);
    let keys = if args.values || chosen {
        Vec::new()
    } else if !comparable {
        if !args.showing.quiet {
            warn("the metadata was not compared: the two formats keep different settings");
        }
        Vec::new()
    } else {
        compare_keys(&a, &b, |key| SPLIT_KEYS.contains(&key) || ignored.iter().any(|p| p.is_match(key)))
    };

    let both = pairs.iter().filter(|p| p.a.is_some() && p.b.is_some()).count();
    let changed: Vec<&Pair> = pairs.iter().filter(|p| !p.same(tolerance)).collect();
    let same = changed.is_empty() && keys.is_empty();
    let verdict = verdict(&changed, both, keys.len(), args, chosen, comparable);
    let mut out = Out::new(&args.showing);
    if args.showing.json {
        let mut document = document(&a, &b, &keys, &changed, pairs.len(), args, same, &verdict);
        document["matched_as"] = json!(matched.kind);
        document["left_out"] = json!(matched.left_out);
        out.json(&document)?;
    } else {
        out.line(&verdict)?;
        // When no name is in both, a list of them all says nothing more.
        let shown = if both == 0 { Vec::new() } else { lines(&changed, args) };
        if !keys.is_empty() || !shown.is_empty() {
            out.table(&table(&keys, shown, args))?;
        }
    }
    if !args.showing.quiet && !args.showing.json {
        out.finish()?;
        matched.explain(both);
    }
    out.finish()?;
    Ok(if same { Answer::Yes } else { Answer::No })
}

/// The tensors of both models, under names that can be compared.
struct Matched {
    a: Vec<Source>,
    b: Vec<Source>,
    /// The kind of model, when one side is described as its conversion to GGUF.
    kind: Option<&'static str>,
    /// Tensors that are not compared, since a conversion adds them or leaves them out.
    left_out: Vec<String>,
    /// Why a Hugging Face model could not be described so.
    unmatched: Option<String>,
    /// How many tensors of B were given the names A has, which begin in another way.
    renamed: usize,
}

impl Matched {
    fn new(a: &Model, b: &Model) -> Matched {
        let plain = |m: &Model| m.tensors.iter().map(Source::plain).collect::<Vec<_>>();
        let mut matched =
            Matched { a: plain(a), b: plain(b), kind: None, left_out: Vec::new(), unmatched: None, renamed: 0 };
        let converted = match (a.kind == Kind::Gguf, b.kind == Kind::Gguf) {
            (true, true) => return matched,
            (false, false) => {
                matched.renamed = align(&matched.a, &mut matched.b);
                return matched;
            }
            (false, true) => as_gguf(a, b).map(|c| (c, true)),
            (true, false) => as_gguf(b, a).map(|c| (c, false)),
        };
        // Files that have the same names already, as when a tool keeps them, are compared as they are.
        let names: HashSet<&str> = a.tensors.iter().map(|t| t.name.as_str()).collect();
        if b.tensors.iter().any(|t| names.contains(t.name.as_str())) {
            return matched;
        }
        match converted {
            Err(why) => matched.unmatched = Some(why),
            Ok((Converted { sources, kind, left_out }, is_a)) => {
                let (own, other) =
                    if is_a { (&mut matched.a, &mut matched.b) } else { (&mut matched.b, &mut matched.a) };
                *own = sources;
                other.retain(|s| !left_out.contains(&s.tensor.name));
                (matched.kind, matched.left_out) = (Some(kind), left_out);
            }
        }
        matched
    }

    /// Says on standard error how the tensors were matched, if not simply by their names.
    fn explain(&self, both: usize) {
        if self.kind.is_some() {
            warn("the tensors were matched by the names a conversion to GGUF gives them");
        }
        match self.left_out.as_slice() {
            [] => {}
            [one] => warn(&format!("not compared, since a conversion adds it or leaves it out: {}", clean(one))),
            [one, more @ ..] => warn(&format!(
                "not compared, since a conversion adds them or leaves them out: {} and {} more",
                clean(one),
                more.len()
            )),
        }
        if self.renamed > 0 {
            warn(&format!("{} tensors were matched although their names begin in another way", self.renamed));
        }
        if let Some(why) = self.unmatched.as_ref().filter(|_| both == 0) {
            warn(&format!("a conversion to GGUF gives the tensors other names, and tenskit cannot match {why}"));
        }
    }
}

/// The tensors of both models by name: those of A in its order, then those only B has.
fn match_tensors<'a>(matched: &'a Matched, selector: &Selector) -> Vec<Pair<'a>> {
    let there: HashMap<&str, &Source> = matched.b.iter().rev().map(|s| (s.tensor.name.as_str(), s)).collect();
    let here: HashSet<&str> = matched.a.iter().map(|s| s.tensor.name.as_str()).collect();
    let pair = |s: &'a Source| Pair { a: Some(s), b: there.get(s.tensor.name.as_str()).copied(), sums: None };
    let rest = matched.b.iter().filter(|s| !here.contains(s.tensor.name.as_str()));
    let first = matched.a.iter().map(pair);
    first
        .chain(rest.map(|s| Pair { a: None, b: Some(s), sums: None }))
        // By format, a tensor is chosen if it has the format on either side.
        .filter(|p| [p.a, p.b].into_iter().flatten().any(|s| selector.takes(&s.tensor)))
        .collect()
}

/// Reads the data of the tensors that can be compared, and fills in their sums.
fn compare_data(a: &Model, b: &Model, pairs: &mut [Pair], values: bool, progress: bool) -> Result<(), String> {
    // The same file under two names (a shard two models share in the Hugging Face cache) need not be read.
    let real = |m: &Model| -> Vec<_> { m.files.iter().map(|f| f.canonicalize().ok()).collect() };
    let (real_a, real_b) = (real(a), real(b));
    let mut jobs = Vec::new();
    for (i, pair) in pairs.iter_mut().enumerate() {
        let Some((from_a, from_b)) = pair.a.zip(pair.b) else { continue };
        let (x, y) = (&from_a.tensor, &from_b.tensor);
        if x.shape != y.shape {
            continue;
        }
        let plain = from_a.is_plain() && from_b.is_plain();
        let one = plain && x.format == y.format && x.offset == y.offset && real_a[x.file] == real_b[y.file];
        // Complex numbers are not measured, and are compared byte for byte.
        let measured = values && [x, y].iter().all(|t| t.number_kind() != Some(DTypeKind::Complex));
        if one && real_a[x.file].is_some() {
            pair.sums = Some(Sums::default());
        } else if measured || x.format == y.format {
            jobs.push((i, from_a, from_b, measured));
        }
    }
    let progress =
        Progress::new(jobs.iter().flat_map(|(_, x, y, _)| [x, y]).filter_map(|s| s.tensor.bytes).sum(), progress);
    let pieces = pieces(jobs.iter().map(|(_, x, ..)| &x.tensor));
    // Without --values, one difference settles a tensor and the rest of it need not be read.
    let settled: Vec<AtomicBool> = jobs.iter().map(|_| AtomicBool::new(false)).collect();
    let sums = each(&pieces, |(left, right): &mut (Reader, Reader), piece| {
        let (_, x, y, measured) = jobs[piece.tensor];
        let mut sums = Sums { unmeasured: values && !measured, ..Sums::default() };
        if !values && settled[piece.tensor].load(Ordering::Relaxed) {
            return Ok(sums);
        }
        x.read(left, &a.files, piece)?;
        y.read(right, &b.files, piece)?;
        progress.add((left.bytes().len() + right.bytes().len()) as u64);
        let same_type = x.tensor.format == y.tensor.format;
        let named = |e: String| format!("{}: {e}", x.tensor.name);
        if same_type && (x.is_changed() || y.is_changed()) {
            let ours = x.numbers(left, piece).map_err(named)?;
            let theirs = y.numbers(right, piece).map_err(named)?;
            let rounded = x.is_rounded() || y.is_rounded();
            let same = |x: f32, y: f32| x.to_bits().abs_diff(y.to_bits()) <= u32::from(rounded);
            sums.differ = !ours.iter().zip(theirs).all(|(x, y)| same(*x, *y));
        } else {
            sums.differ = !same_type || left.bytes() != right.bytes();
        }
        if measured {
            let ours = x.numbers(left, piece).map_err(named)?;
            // Equal bytes need not be unpacked twice.
            let theirs = if sums.differ { y.numbers(right, piece).map_err(named)? } else { ours };
            sums.add(ours, theirs);
        } else if sums.differ {
            settled[piece.tensor].store(true, Ordering::Relaxed);
        }
        Ok(sums)
    })?;
    for (i, ..) in &jobs {
        pairs[*i].sums = Some(Sums::default());
    }
    for (piece, sums) in pieces.iter().zip(&sums) {
        if let Some(all) = &mut pairs[jobs[piece.tensor].0].sums {
            all.merge(sums);
        }
    }
    Ok(())
}

/// The keys that are not the same in both: those of A in its order, then those only B has.
fn compare_keys<'a>(a: &'a Model, b: &'a Model, ignored: impl Fn(&str) -> bool) -> Vec<KeyChange<'a>> {
    let mut changes = Vec::new();
    for (key, x) in a.keys().filter(|(key, _)| !ignored(key)) {
        match b.get(key) {
            None => changes.push(KeyChange { change: Change::Removed, key, a: Some(x), b: None }),
            // Compared as they are written: a NaN is then the same as itself.
            Some(y) if x.type_name() != y.type_name() || x.json() != y.json() => {
                changes.push(KeyChange { change: Change::Changed, key, a: Some(x), b: Some(y) });
            }
            Some(_) => {}
        }
    }
    let only_b = b.keys().filter(|(key, _)| !ignored(key) && a.get(key).is_none());
    changes.extend(only_b.map(|(key, y)| KeyChange { change: Change::Added, key, a: None, b: Some(y) }));
    changes
}

/// What is shown for a key in A and in B. For long values it is what differs, not the values.
fn show_values(a: Option<Value>, b: Option<Value>) -> (String, String) {
    let line = |v: Value| cut(&v.line(), LONG);
    let (Some(a), Some(b)) = (a, b) else { return (a.map_or("-".into(), line), b.map_or("-".into(), line)) };
    if let (Some(x), Some(y)) = (a.as_str(), b.as_str())
        && (x.contains('\n') || y.contains('\n') || line(a) == line(b))
    {
        let equal = x.split('\n').zip(y.split('\n')).take_while(|(x, y)| x == y).count();
        let text = |s: &str| format!("text of {} characters", s.chars().count());
        return (text(x), format!("{}, other from line {} on", text(y), equal + 1));
    }
    if let (Some(x), Some(y)) = (a.items(), b.items())
        && (a.line() == b.line() || x.len().max(y.len()) > 8)
        && let Some(first) = (0..x.len().max(y.len())).find(|&i| x.get(i) != y.get(i))
    {
        let count = (0..x.len().max(y.len())).filter(|&i| x.get(i) != y.get(i)).count();
        return (line(a), format!("{}, {count} differ, the first at {first}", line(b)));
    }
    let (x, y) = (line(a), line(b));
    if x == y {
        return (format!("{x} ({})", a.type_name()), format!("{y} ({})", b.type_name()));
    }
    (x, y)
}

/// The sentence that says how the models differ. `comparable` is whether their metadata could be compared.
fn verdict(changed: &[&Pair], both: usize, keys: usize, args: &DiffArgs, chosen: bool, comparable: bool) -> String {
    let only = |change: Change| changed.iter().filter(|p| p.change() == change).count();
    let (only_a, only_b, differ) = (only(Change::Removed), only(Change::Added), only(Change::Changed));
    if both == 0 && !changed.is_empty() {
        return format!("No tensor name is in both models: A has {only_a} tensors and B has {only_b}.");
    }
    if changed.is_empty() {
        let what = if chosen { "The chosen tensors are" } else { "The weights are" };
        return match (keys, args.header, args.tolerance) {
            (0, true, _) if chosen => {
                "The headers of the chosen tensors are the same; the weights were not compared.".into()
            }
            (0, true, _) => "The headers are the same; the weights were not compared.".into(),
            (_, true, _) => "Only metadata differs; the weights were not compared.".into(),
            (_, _, Some(t)) if args.values => format!("{what} the same to within {}.", share(t, true)),
            (0, ..) if args.values || chosen || !comparable => format!("{what} the same."),
            (0, ..) => "The models are the same.".into(),
            _ => "Only metadata differs: the weights are the same.".into(),
        };
    }
    let converted = changed.iter().filter(|p| p.alike().is_some() && !p.same_type()).count();
    let mut text = if converted == changed.len() {
        format!("Same tensors in other number formats: {converted} of {both} converted")
    } else {
        let mut parts = Vec::new();
        if differ > 0 {
            parts.push(format!("{differ} of {both} tensors differ"));
        }
        if only_a > 0 {
            parts.push(format!("{only_a} only in A"));
        }
        if only_b > 0 {
            parts.push(format!("{only_b} only in B"));
        }
        if differ == 0 {
            parts.insert(0, "The tensors in both models are the same".into());
        }
        parts.join(", ")
    };
    if keys > 0 {
        text.push_str("; metadata differs too");
    }
    if args.header {
        text.push_str("; the weights were not compared");
    }
    text + "."
}

/// The lines about tensors: folded and sorted as asked.
fn lines(changed: &[&Pair], args: &DiffArgs) -> Vec<Line> {
    let make = |name: String, members: &[usize]| {
        let first = changed[members[0]];
        let (a, b) = first.sides(args.values);
        let sums = first.sums.map(|_| {
            let mut all = Sums::default();
            members.iter().filter_map(|i| changed[*i].sums).for_each(|s| all.merge(&s));
            all
        });
        Line { change: first.change(), name, a, b, sums, count: members.len() }
    };
    let mut lines: Vec<Line> = if args.fold {
        let names: Vec<&str> = changed.iter().map(|p| p.name()).collect();
        let alike = |i: usize| (changed[i].change(), changed[i].sides(args.values));
        fold(&names, alike).into_iter().map(|line| make(line.name, &line.members)).collect()
    } else {
        changed.iter().enumerate().map(|(i, p)| make(p.name().to_string(), &[i])).collect()
    };
    let number = |line: &Line, of: fn(&Sums) -> f64| line.sums.as_ref().map_or(-1.0, of);
    match args.sort {
        None => {}
        Some(DiffKey::Name) => lines.sort_by(|x, y| compare_names(&x.name, &y.name)),
        Some(DiffKey::Error) => {
            lines.sort_by(|x, y| number(x, Sums::error).total_cmp(&number(y, Sums::error)));
        }
        Some(DiffKey::Max) => {
            lines.sort_by(|x, y| number(x, Sums::largest).total_cmp(&number(y, Sums::largest)));
        }
    }
    if args.reverse {
        lines.reverse();
    }
    lines
}

fn table(keys: &[KeyChange], lines: Vec<Line>, args: &DiffArgs) -> Table {
    let text = |t: &str| Cell::Text(clean(t).into_owned());
    let mut head = vec!["", "WHAT", "NAME", "A", "B"];
    if args.values {
        head = vec!["", "NAME", "A", "B", "ERROR", "MAX DIFF"];
    }
    head.extend(args.fold.then_some("COUNT"));
    let mut rows = Vec::new();
    for k in keys {
        let (a, b) = show_values(k.a, k.b);
        let mut row = vec![text(k.change.sign()), text("key"), text(k.key), text(&a), text(&b)];
        row.extend(args.fold.then(|| Cell::Number("1".into())));
        rows.push(row);
    }
    for line in lines {
        let mut row = vec![text(line.change.sign())];
        row.extend((!args.values).then(|| text("tensor")));
        row.extend([text(&line.name), text(&line.a), text(&line.b)]);
        if args.values {
            let sums = line.sums.filter(|s| !s.unmeasured);
            row.push(Cell::Share(sums.map(|s| s.error())));
            row.push(Cell::Real(sums.map(|s| s.largest())));
        }
        row.extend(args.fold.then(|| Cell::Number(line.count.to_string())));
        rows.push(row);
    }
    Table { head, rows }
}

/// The result for `--json`.
#[allow(clippy::too_many_arguments)] // each is one field of the document
fn document(
    a: &Model,
    b: &Model,
    keys: &[KeyChange],
    changed: &[&Pair],
    tensors: usize,
    args: &DiffArgs,
    same: bool,
    verdict: &str,
) -> Json {
    let side = |t: Option<&Tensor>| t.map(|t| json!({"type": t.type_name(), "shape": t.shape, "bytes": t.bytes}));
    let compared = if args.header {
        "header"
    } else if args.values {
        "values"
    } else {
        "contents"
    };
    let metadata = keys.iter().map(
        |k| json!({"change": k.change.name(), "key": k.key, "a": k.a.map(Value::json), "b": k.b.map(Value::json)}),
    );
    let list = changed.iter().map(|p| {
        let (a, b) = p.tensors();
        let mut entry = json!({"change": p.change().name(), "name": p.name(), "a": side(a), "b": side(b)});
        if let Some(sums) = p.sums.filter(|s| args.values && !s.unmeasured) {
            // JSON has no infinity: it is given as text, as in metadata.
            let number = |v: f64| if v.is_finite() { json!(v) } else { json!(format!("{v:?}")) };
            entry["error"] = number(sums.error());
            entry["max_difference"] = number(sums.largest());
            entry["cosine"] = json!(sums.cosine());
            entry["not_comparable"] = json!(sums.broken);
        }
        entry
    });
    json!({
        "format": JSON_FORMAT,
        "a": a.path.to_string_lossy(),
        "b": b.path.to_string_lossy(),
        "same": same,
        "verdict": verdict,
        "compared": compared,
        "metadata": metadata.collect::<Vec<_>>(),
        "tensors": list.collect::<Vec<_>>(),
        "tensors_the_same": tensors - changed.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_is_relative_to_a() {
        let mut sums = Sums::default();
        sums.add(&[3.0, 4.0, 0.0, 0.0, 0.0], &[3.0, 4.0, 0.0, 0.0, 0.5]);
        assert_eq!(sums.error(), 0.1);
        assert_eq!(sums.largest(), 0.5);
        assert!((sums.cosine().unwrap() - 25.0 / (25.0f64 * 25.25).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn what_is_no_number_is_the_same_only_as_itself() {
        let mut sums = Sums::default();
        sums.add(&[f32::NAN, f32::INFINITY, 1.0], &[f32::NAN, f32::INFINITY, 1.0]);
        assert_eq!((sums.error(), sums.broken), (0.0, 0));
        sums.add(&[1.0, f32::INFINITY], &[f32::NAN, f32::NEG_INFINITY]);
        assert_eq!((sums.error(), sums.broken, sums.cosine()), (f64::INFINITY, 2, None));
        let mut from_zero = Sums::default();
        from_zero.add(&[0.0], &[1.0]);
        assert_eq!(from_zero.error(), f64::INFINITY);
    }
}
