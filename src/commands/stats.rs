//! # `tenskit stats`
//!
//! Prints the smallest, largest and average value of each tensor, how far its values spread, and how many are zero or
//! broken.
//!
//! ```text
//!   pieces of a tensor --Stats::of, 4096 values at a time--> parts --then--> the tensor --then--> a folded line
//! ```
//!
//! Not here: judging whether the figures are good ones. `tenskit check --data` names values that cannot be right.

use std::cmp::Ordering;

use serde_json::{Value as Json, json};
use tensmath::dtype::DTypeKind;

use super::JSON_FORMAT;
use super::ls::compare_names;
use crate::cli::{StatsArgs, StatsKey};
use crate::fold::fold;
use crate::model::{Model, Tensor};
use crate::out::{Answer, Cell, Out, Table, Trouble, warn};
use crate::progress::Progress;
use crate::select::Selector;
use crate::text::clean;
use crate::weights::{Reader, each, is_wide, pieces};

/// The values taken at a time. Their sum is exact when they are all the same `f32`, so the spread is then exactly 0.
const CHUNK: usize = 4096;

/// The figures of some values.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Stats {
    /// How many are numbers and finite. Only these count for the least, the most, the mean and the spread.
    finite: u64,
    nan: u64,
    infinite: u64,
    zeros: u64,
    least: f64,
    most: f64,
    mean: f64,
    /// The sum of the squares of each value's distance from the mean.
    spread: f64,
}

impl Default for Stats {
    fn default() -> Stats {
        Stats {
            finite: 0,
            nan: 0,
            infinite: 0,
            zeros: 0,
            least: f64::INFINITY,
            most: f64::NEG_INFINITY,
            mean: 0.0,
            spread: 0.0,
        }
    }
}

impl Stats {
    /// The figures of values that are all finite.
    fn of(values: &[f64]) -> Stats {
        /// Added side by side, so that the compiler can use vector instructions.
        const LANES: usize = 4;
        let (whole, rest) = values.as_chunks::<LANES>();
        let (mut sum, mut least, mut most) = ([0.0; LANES], [f64::INFINITY; LANES], [f64::NEG_INFINITY; LANES]);
        let mut zeros = [0u64; LANES];
        let mut take = |values: &[f64]| {
            for (lane, &v) in values.iter().enumerate() {
                sum[lane] += v;
                least[lane] = if v < least[lane] { v } else { least[lane] };
                most[lane] = if v > most[lane] { v } else { most[lane] };
                zeros[lane] += u64::from(v == 0.0);
            }
        };
        whole.iter().for_each(|v| take(v));
        take(rest);
        let mean = sum.iter().sum::<f64>() / values.len().max(1) as f64;
        // A second time over: the squares of the values less the square of the mean would lose the digits that matter
        // when the values are close together.
        let mut spread = [0.0; LANES];
        let mut take = |values: &[f64]| {
            for (lane, &v) in values.iter().enumerate() {
                spread[lane] += (v - mean) * (v - mean);
            }
        };
        whole.iter().for_each(|v| take(v));
        take(rest);
        Stats {
            finite: values.len() as u64,
            nan: 0,
            infinite: 0,
            zeros: zeros.iter().sum(),
            least: least.iter().fold(f64::INFINITY, |a, b| a.min(*b)),
            most: most.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)),
            mean,
            spread: spread.iter().sum(),
        }
    }

    /// Adds values of any kind, at most [`CHUNK`] of them for the figures to be exact as said there.
    fn add(&mut self, values: &[f64]) {
        if values.iter().fold(true, |all, v| all & v.is_finite()) {
            return self.then(&Stats::of(values));
        }
        let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        self.then(&Stats::of(&finite));
        let nan = values.iter().filter(|v| v.is_nan()).count();
        self.nan += nan as u64;
        self.infinite += (values.len() - finite.len() - nan) as u64;
    }

    /// Adds the figures of other values.
    fn then(&mut self, next: &Stats) {
        self.nan += next.nan;
        self.infinite += next.infinite;
        self.zeros += next.zeros;
        if next.finite == 0 {
            return;
        }
        let (a, b) = (self.finite as f64, next.finite as f64);
        let apart = next.mean - self.mean;
        self.spread += next.spread + apart * apart * a * b / (a + b);
        self.mean += apart * b / (a + b);
        self.finite += next.finite;
        self.least = self.least.min(next.least);
        self.most = self.most.max(next.most);
    }

    fn broken(&self) -> u64 {
        self.nan + self.infinite
    }

    /// A figure of the finite values; `None` when there are none.
    fn figure(&self, value: f64) -> Option<f64> {
        (self.finite > 0).then_some(value)
    }

    fn least(&self) -> Option<f64> {
        self.figure(self.least)
    }

    fn most(&self) -> Option<f64> {
        self.figure(self.most)
    }

    fn mean(&self) -> Option<f64> {
        self.figure(self.mean)
    }

    /// The standard deviation of the values themselves (divided by their number, not by one less).
    fn deviation(&self) -> Option<f64> {
        self.figure((self.spread / self.finite as f64).sqrt())
    }

    fn zeros(&self) -> Option<f64> {
        let all = self.finite + self.broken();
        (all > 0).then(|| self.zeros as f64 / all as f64)
    }
}

/// A line of the listing.
struct Line {
    name: String,
    type_name: String,
    /// `None` for a format whose values are not single numbers.
    stats: Option<Stats>,
    count: usize,
}

/// Runs the command.
pub fn run(args: &StatsArgs) -> Result<Answer, Trouble> {
    let selector = Selector::new(&args.patterns, &args.selecting).map_err(Trouble::Said)?;
    let model = Model::open(&args.model, &args.reading).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    let tensors: Vec<&Tensor> = model.tensors.iter().filter(|t| selector.takes(t)).collect();
    if tensors.is_empty() {
        warn(&format!("{}: no tensor matches", args.model));
        return Ok(Answer::No);
    }
    let stats = measure(&model, &tensors, !args.showing.quiet).map_err(Trouble::Said)?;
    let mut out = Out::new(&args.showing);
    if args.showing.json {
        let mut both: Vec<(&&Tensor, &Option<Stats>)> = tensors.iter().zip(&stats).collect();
        if let Some(key) = args.sort {
            both.sort_by(|a, b| compare(key, (&a.0.name, a.1.as_ref()), (&b.0.name, b.1.as_ref())));
        }
        if args.reverse {
            both.reverse();
        }
        let list: Vec<Json> = both.iter().map(|(t, s)| describe(t, s.as_ref())).collect();
        out.json(&json!({"format": JSON_FORMAT, "model": model.path.to_string_lossy(), "tensors": list}))?;
    } else {
        let mut lines = lines(&tensors, &stats, args.fold);
        if let Some(key) = args.sort {
            lines.sort_by(|a, b| compare(key, (&a.name, a.stats.as_ref()), (&b.name, b.stats.as_ref())));
        }
        if args.reverse {
            lines.reverse();
        }
        out.table(&table(&lines, args.fold))?;
    }
    out.finish()?;
    Ok(Answer::Yes)
}

/// Reads the tensors and gives the figures of each.
fn measure(model: &Model, tensors: &[&Tensor], progress: bool) -> Result<Vec<Option<Stats>>, String> {
    let has_numbers = |t: &Tensor| t.number_kind() != Some(DTypeKind::Complex);
    let progress =
        Progress::new(tensors.iter().filter(|t| has_numbers(t)).map(|t| t.bytes.unwrap_or(0)).sum(), progress);
    let mut pieces = pieces(tensors.iter().copied());
    pieces.retain(|piece| has_numbers(tensors[piece.tensor]));
    let parts = each(&pieces, |reader: &mut Reader, piece| {
        let t = tensors[piece.tensor];
        progress.add(reader.piece(&model.files[t.file], t, piece)?.len() as u64);
        let named = |e: String| format!("{}: {e}", t.name);
        let dtype = t.dtype()?;
        let mut stats = Stats::default();
        let mut chunk = Vec::with_capacity(CHUNK);
        if is_wide(dtype) {
            for values in reader.exact(dtype, piece.values).map_err(named)?.chunks(CHUNK) {
                chunk.clear();
                chunk.extend(values.iter().map(|v| v.value()));
                stats.add(&chunk);
            }
        } else {
            for values in reader.numbers(dtype, piece.values).map_err(named)?.chunks(CHUNK) {
                chunk.clear();
                chunk.extend(values.iter().map(|v| f64::from(*v)));
                stats.add(&chunk);
            }
        }
        Ok(stats)
    })?;
    let mut whole: Vec<Option<Stats>> = tensors.iter().map(|t| has_numbers(t).then(Stats::default)).collect();
    for (piece, part) in pieces.iter().zip(&parts) {
        if let Some(stats) = &mut whole[piece.tensor] {
            stats.then(part);
        }
    }
    Ok(whole)
}

/// The lines, folded if asked. Tensors of one number format are folded, and measured as if they were one.
fn lines(tensors: &[&Tensor], stats: &[Option<Stats>], folded: bool) -> Vec<Line> {
    let line = |name: String, members: &[usize]| {
        let mut all = stats[members[0]];
        for more in members[1..].iter().filter_map(|i| stats[*i].as_ref()) {
            if let Some(all) = &mut all {
                all.then(more);
            }
        }
        Line { name, type_name: tensors[members[0]].type_name().to_string(), stats: all, count: members.len() }
    };
    if folded {
        let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
        fold(&names, |i| tensors[i].type_name()).into_iter().map(|f| line(f.name, &f.members)).collect()
    } else {
        tensors.iter().enumerate().map(|(i, t)| line(t.name.clone(), &[i])).collect()
    }
}

/// A tensor's name, or a folded one, and its figures.
type Entry<'a> = (&'a str, Option<&'a Stats>);

/// Which comes first. One without the figure sorted by comes before all others.
fn compare(key: StatsKey, a: Entry, b: Entry) -> Ordering {
    let figure = |s: &Stats| match key {
        StatsKey::Name => None,
        StatsKey::Min => s.least(),
        StatsKey::Max => s.most(),
        StatsKey::Mean => s.mean(),
        StatsKey::Std => s.deviation(),
        StatsKey::Zeros => s.zeros(),
        StatsKey::Broken => Some(s.broken() as f64),
    };
    if key == StatsKey::Name {
        return compare_names(a.0, b.0);
    }
    let of = |entry: Entry| entry.1.and_then(figure).unwrap_or(f64::NEG_INFINITY);
    of(a).total_cmp(&of(b))
}

fn table(lines: &[Line], folded: bool) -> Table {
    let mut head = vec!["NAME", "TYPE", "MIN", "MAX", "MEAN", "STD", "ZEROS", "BROKEN"];
    head.extend(folded.then_some("COUNT"));
    let row = |line: &Line| {
        let s = line.stats.as_ref();
        let mut row = vec![
            Cell::Text(clean(&line.name).into_owned()),
            Cell::Text(line.type_name.clone()),
            Cell::Real(s.and_then(Stats::least)),
            Cell::Real(s.and_then(Stats::most)),
            Cell::Real(s.and_then(Stats::mean)),
            Cell::Real(s.and_then(Stats::deviation)),
            Cell::Share(s.and_then(Stats::zeros)),
            Cell::Number(s.map_or("-".into(), |s| s.broken().to_string())),
        ];
        row.extend(folded.then(|| Cell::Number(line.count.to_string())));
        row
    };
    Table { head, rows: lines.iter().map(row).collect() }
}

/// One tensor for `--json`.
fn describe(t: &Tensor, stats: Option<&Stats>) -> Json {
    // JSON has no infinity: the spread of very large F64 values is given as text, as in metadata.
    let number = |v: Option<f64>| match v {
        Some(v) if !v.is_finite() => json!(format!("{v:?}")),
        v => json!(v),
    };
    json!({
        "name": t.name,
        "type": t.type_name(),
        "shape": t.shape,
        "params": t.params,
        "min": number(stats.and_then(Stats::least)),
        "max": number(stats.and_then(Stats::most)),
        "mean": number(stats.and_then(Stats::mean)),
        "std": number(stats.and_then(Stats::deviation)),
        "zeros": stats.map(|s| s.zeros),
        "nan": stats.map(|s| s.nan),
        "infinite": stats.map(|s| s.infinite),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_figures_do_not_depend_on_how_values_are_cut() {
        let values: Vec<f64> = (0..1000).map(|n| f64::from(n % 10) - 2.0).collect();
        let whole = Stats::of(&values);
        assert_eq!((whole.least, whole.most, whole.zeros, whole.mean), (-2.0, 7.0, 100, 2.5));
        assert!((whole.deviation().unwrap() - 8.25f64.sqrt()).abs() < 1e-12);
        for size in [1, 3, 7, 400] {
            let mut parts = Stats::default();
            values.chunks(size).for_each(|v| parts.add(v));
            assert!((parts.mean - whole.mean).abs() < 1e-12 && (parts.spread - whole.spread).abs() < 1e-8, "{size}");
            assert_eq!((parts.finite, parts.zeros, parts.least, parts.most), (1000, 100, -2.0, 7.0));
        }
    }

    #[test]
    fn equal_values_have_no_spread() {
        let mut stats = Stats::default();
        vec![f64::from(0.1f32); 3 * CHUNK + 5].chunks(CHUNK).for_each(|v| stats.add(v));
        assert_eq!((stats.mean, stats.spread), (f64::from(0.1f32), 0.0));
    }

    #[test]
    fn broken_values_are_counted_and_left_out() {
        let mut stats = Stats::default();
        stats.add(&[1.0, f64::NAN, 3.0, f64::NEG_INFINITY, 0.0, f64::INFINITY]);
        assert_eq!((stats.finite, stats.nan, stats.infinite), (3, 1, 2));
        assert_eq!((stats.least(), stats.most(), stats.zeros()), (Some(0.0), Some(3.0), Some(1.0 / 6.0)));
        let mut none = Stats::default();
        none.add(&[f64::NAN]);
        assert_eq!((none.least(), none.mean(), none.deviation(), none.zeros()), (None, None, None, Some(0.0)));
    }
}
