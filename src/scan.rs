//! # Looking for faults in the weights
//!
//! Reads every value of a file and notes what a trained weight should not be: not a number, infinite, or the same
//! everywhere. A long run of zero bytes is noted too, since that is what a download leaves where a piece never came.
//!
//! Not here: whether the weights are good ones. Only running the model shows that.

use std::path::Path;

use tensmath::dtype::DTypeKind;

use crate::model::Tensor;
use crate::progress::Progress;
use crate::text::size;
use crate::weights::{Reader, each, pieces};

/// The shortest run of zero bytes that is reported. Programs that download in pieces use pieces of this size and more.
const GAP: u64 = 1 << 20;

/// Zeros are looked for in steps of this many bytes. A piece is a whole number of them in every format.
const STEP: usize = 64;

/// What was seen in a part of a tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Seen {
    values: u64,
    nan: u64,
    infinite: u64,
    least: f32,
    most: f32,
    /// How many bytes it has, and how many of them are zeros at its start, at its end, and in the longest run.
    bytes: u64,
    first: u64,
    last: u64,
    longest: u64,
}

impl Default for Seen {
    fn default() -> Seen {
        Seen {
            values: 0,
            nan: 0,
            infinite: 0,
            least: f32::INFINITY,
            most: f32::NEG_INFINITY,
            bytes: 0,
            first: 0,
            last: 0,
            longest: 0,
        }
    }
}

impl Seen {
    fn numbers(&mut self, values: &[f32]) {
        self.values += values.len() as u64;
        for chunk in values.chunks(4096) {
            // Simple sums, which the compiler turns into vector instructions. A comparison with NaN is false.
            let (mut nan, mut infinite, mut least, mut most) = (0u32, 0u32, self.least, self.most);
            for &v in chunk {
                nan += u32::from(v.is_nan());
                infinite += u32::from(v.is_infinite());
                least = if v < least { v } else { least };
                most = if v > most { v } else { most };
            }
            self.nan += u64::from(nan);
            self.infinite += u64::from(infinite);
            (self.least, self.most) = (least, most);
        }
    }

    fn zeros(&mut self, bytes: &[u8]) {
        for step in bytes.chunks(STEP) {
            let length = step.len() as u64;
            let zero = step.iter().fold(0, |all, b| all | b) == 0;
            let run = if zero { length } else { 0 };
            self.then(&Seen { bytes: length, first: run, last: run, longest: run, ..Seen::default() });
        }
    }

    /// Adds the part that follows.
    fn then(&mut self, next: &Seen) {
        self.values += next.values;
        self.nan += next.nan;
        self.infinite += next.infinite;
        self.least = self.least.min(next.least);
        self.most = self.most.max(next.most);
        self.longest = self.longest.max(next.longest).max(self.last + next.first);
        if self.first == self.bytes {
            self.first += next.first;
        }
        self.last = if next.last == next.bytes { self.last + next.last } else { next.last };
        self.bytes += next.bytes;
    }
}

/// A fault: the rule it breaks (`crate::rules`), and what was found.
pub type Fault = (&'static str, String);

/// Reads the weights in the file at `path` and gives the faults found, in the order of its tensors.
///
/// # Errors
///
/// A message when the file cannot be read.
pub fn scan(path: &Path, tensors: &[Tensor], progress: bool) -> Result<Vec<Fault>, String> {
    let progress = Progress::new(tensors.iter().map(|t| t.bytes.unwrap_or(0)).sum(), progress);
    let pieces = pieces(tensors);
    let seen = each(&pieces, |reader: &mut Reader, piece| {
        let tensor = &tensors[piece.tensor];
        let mut seen = Seen::default();
        seen.zeros(reader.piece(path, tensor, piece)?);
        // Whole numbers have neither fault, and are often the same throughout for a reason.
        if matches!(tensor.number_kind(), Some(DTypeKind::Float | DTypeKind::Block)) {
            seen.numbers(reader.numbers(tensor.dtype()?, piece.values)?);
        }
        progress.add(seen.bytes);
        Ok(seen)
    })?;
    let mut whole = vec![Seen::default(); tensors.len()];
    for (piece, seen) in pieces.iter().zip(&seen) {
        whole[piece.tensor].then(seen);
    }
    Ok(tensors.iter().zip(&whole).flat_map(|(tensor, seen)| judge(tensor, seen)).collect())
}

fn judge(tensor: &Tensor, seen: &Seen) -> Vec<Fault> {
    let mut faults = Vec::new();
    let name = &tensor.name;
    if seen.nan > 0 {
        faults.push(("nan-values", format!("{name}: {} of {} values are not numbers (NaN)", seen.nan, seen.values)));
    }
    if seen.infinite > 0 {
        faults.push(("infinite-values", format!("{name}: {} of {} values are infinite", seen.infinite, seen.values)));
    }
    // DECISION: only matrices. A bias of zeros and a norm of ones are what many models begin with and some keep.
    let matrix = tensor.shape.iter().filter(|n| **n > 1).count() > 1;
    if matrix && seen.values > 0 && seen.nan == 0 && seen.least == seen.most {
        faults.push(("constant-tensor", format!("{name}: every value is {:?}", seen.least)));
    } else if seen.longest >= GAP {
        let of = size(seen.bytes);
        faults.push(("zero-gap", format!("{name}: {} of zeros in a row, of {of}", size(seen.longest))));
    }
    faults
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_of_zeros_is_found_across_pieces() {
        let mut bytes = vec![1u8; STEP * 10];
        bytes[STEP * 3..STEP * 7].fill(0);
        for cut in 0..=10 {
            let mut seen = Seen::default();
            for part in [&bytes[..STEP * cut], &bytes[STEP * cut..]] {
                let mut next = Seen::default();
                next.zeros(part);
                seen.then(&next);
            }
            assert_eq!((seen.first, seen.longest, seen.last), (0, STEP as u64 * 4, 0), "cut at {cut}");
        }
        let mut all = Seen::default();
        all.zeros(&[0; STEP * 5]);
        assert_eq!((all.first, all.longest, all.last), (320, 320, 320));
    }

    #[test]
    fn values_that_are_no_weights_are_counted() {
        let mut seen = Seen::default();
        seen.numbers(&[1.0, f32::NAN, f32::NEG_INFINITY, 3.0]);
        assert_eq!((seen.values, seen.nan, seen.infinite), (4, 1, 1));
        assert_eq!((seen.least, seen.most), (f32::NEG_INFINITY, 3.0));
    }
}
