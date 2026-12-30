//! # `tenskit cat`
//!
//! Prints the values of one tensor, or hands them to another program.
//!
//! ```text
//!   a pipe or a file    a line for each row, a tab between values, every digit
//!   a terminal          the first rows, or the first values when there is one row, cut to fit
//!   --npy, --binary     the values as bytes, with or without the heading that tells NumPy the format and shape
//! ```
//!
//! A *row* is what the last dimension holds. Rows are numbered from 0 through all the other dimensions.

use std::fmt::Write;
use std::path::Path;

use tensmath::DTypeId;
use tensmath::dtype::DTypeKind;

use crate::cli::CatArgs;
use crate::model::{Model, Tensor};
use crate::out::{Answer, Out, Trouble, real, warn};
use crate::select::{is_pattern, near, ranges, shell_pattern};
use crate::text::clean;
use crate::weights::{Number, Piece, Reader, piece_with};

/// The rows shown on a terminal when no number is given, and the lines when there is only one row.
const LINES: u64 = 10;

/// The values a line on a terminal has room for.
const ACROSS: u64 = 6;

/// Runs the command.
pub fn run(args: &CatArgs) -> Result<Answer, Trouble> {
    let wanted = args.rows.as_deref().map(|list| ranges(list).map_err(|_| not_rows(list))).transpose();
    let wanted = wanted.map_err(Trouble::Said)?;
    let mut out = Out::new(&args.showing());
    let for_programs = args.npy || args.binary;
    if for_programs && out.terminal {
        return Err(Trouble::Said("a terminal cannot show this; send it to a file (> FILE) or another program".into()));
    }
    let model = Model::open(&args.model, &args.reading).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    let Some(tensor) = find(&model, args)? else { return Ok(Answer::No) };
    let dtype = tensor.dtype().map_err(Trouble::Said)?;
    if dtype.info().kind == DTypeKind::Complex {
        let name = clean(&tensor.name);
        return Err(Trouble::Said(format!("{name}: {} values are not single numbers", tensor.type_name())));
    }

    let width = tensor.shape.last().copied().unwrap_or(1);
    let count = tensor.params.checked_div(width).unwrap_or(0);
    let mut rows: Vec<(u64, u64)> = match (&wanted, args.lines) {
        (Some(list), _) => list.clone(),
        (None, lines) => vec![(0, lines.unwrap_or(count).min(count))],
    };
    if let Some(list) = &wanted {
        if let Some((_, beyond)) = list.iter().find(|(_, to)| *to >= count) {
            let has = if count == 1 { "1 row, number 0".into() } else { format!("{count} rows, numbered from 0") };
            warn(&format!("{}: no row {beyond}; it has {has}", clean(&tensor.name)));
            return Ok(Answer::No);
        }
        // From here on the end is the row after the last.
        rows.iter_mut().for_each(|(_, to)| *to += 1);
    }

    let chosen = rows.iter().fold(0u64, |n, (from, to)| n.saturating_add(to - from));
    let mut source = Source::new(&model.files[tensor.file], tensor);
    if for_programs {
        if args.npy {
            let whole = wanted.is_none() && args.lines.is_none();
            let shape = if whole { tensor.shape.clone() } else { vec![chosen, width] };
            out.data(&npy_heading(dtype, &shape))?;
        }
        for (from, to) in rows {
            source.bytes(from * width, to * width, |bytes| out.data(bytes))?;
        }
    } else if out.table && !args.all {
        let shown = if wanted.is_none() && args.lines.is_none() { LINES } else { u64::MAX };
        picture(&mut source, &rows, chosen, width, shown, &mut out)?;
    } else {
        for row in rows.iter().flat_map(|&(from, to)| from..to) {
            line(&mut source, row, width, &mut out)?;
        }
    }
    out.finish()?;
    Ok(Answer::Yes)
}

fn not_rows(list: &str) -> String {
    format!("{list:?} is not a list of rows; write numbers and ranges, such as 0-3,7")
}

/// The tensor asked for. `None`, said already, when there is no such one.
fn find<'a>(model: &'a Model, args: &CatArgs) -> Result<Option<&'a Tensor>, Trouble> {
    let wanted = &args.tensor;
    // A name that is written exactly so comes first, even if it could be read as a pattern.
    if let Some(tensor) = model.tensors.iter().find(|t| t.name == *wanted) {
        return Ok(Some(tensor));
    }
    if is_pattern(wanted) {
        let pattern = shell_pattern(wanted, false).map_err(Trouble::Said)?;
        let found: Vec<&Tensor> = model.tensors.iter().filter(|t| pattern.is_match(&t.name)).collect();
        match found.as_slice() {
            [] => {}
            [one] => return Ok(Some(one)),
            [first, second, ..] => {
                let names = format!("{}, {}", clean(&first.name), clean(&second.name));
                return Err(Trouble::Said(format!("{} tensors match, and cat takes one: {names} ...", found.len())));
            }
        }
    }
    let names = model.tensors.iter().map(|t| t.name.as_str());
    warn(&format!("{}: no tensor {}{}", args.model, clean(wanted), near(names, wanted)));
    Ok(None)
}

/// The values of a tensor, read a piece at a time.
struct Source<'a> {
    path: &'a Path,
    tensor: &'a Tensor,
    reader: Reader,
    /// The piece whose bytes the reader holds.
    held: Option<Piece>,
    /// Its values, once asked for.
    values: Vec<Number>,
}

impl<'a> Source<'a> {
    fn new(path: &'a Path, tensor: &'a Tensor) -> Source<'a> {
        Source { path, tensor, reader: Reader::default(), held: None, values: Vec::new() }
    }

    /// Goes through the pieces that hold the values `from..to`. `use_piece` is given each with the places in it of the
    /// first of those values and of the one after the last.
    fn walk(
        &mut self,
        from: u64,
        to: u64,
        mut use_piece: impl FnMut(&mut Self, Piece, usize, usize) -> Result<(), Trouble>,
    ) -> Result<(), Trouble> {
        let mut at = from;
        while at < to {
            let piece = piece_with(self.tensor, at);
            if self.held.is_none_or(|held| held.start != piece.start) {
                self.held = None;
                self.values.clear();
                self.reader.piece(self.path, self.tensor, &piece).map_err(Trouble::Said)?;
                self.held = Some(piece);
            }
            let end = to.min(piece.start + piece.values);
            use_piece(self, piece, (at - piece.start) as usize, (end - piece.start) as usize)?;
            at = end;
        }
        Ok(())
    }

    /// Gives the values `from..to` to `take`, in one or more parts.
    fn numbers(
        &mut self,
        from: u64,
        to: u64,
        mut take: impl FnMut(&[Number]) -> Result<(), Trouble>,
    ) -> Result<(), Trouble> {
        self.walk(from, to, |own, piece, first, end| {
            if own.values.is_empty() {
                own.values =
                    own.tensor.dtype().and_then(|d| own.reader.exact(d, piece.values)).map_err(Trouble::Said)?;
            }
            take(&own.values[first..end])
        })
    }

    /// Gives the values `from..to` to `take` as little-endian bytes, in the format [`own_format`] names, or as F32.
    fn bytes(&mut self, from: u64, to: u64, mut take: impl FnMut(&[u8]) -> Result<(), Trouble>) -> Result<(), Trouble> {
        self.walk(from, to, |own, piece, first, end| {
            let dtype = own.tensor.dtype().map_err(Trouble::Said)?;
            if let Some((_, size)) = own_format(dtype) {
                return take(&own.reader.bytes()[first * size..end * size]);
            }
            let values = own.reader.numbers(dtype, piece.values).map_err(Trouble::Said)?;
            let bytes: Vec<u8> = values[first..end].iter().flat_map(|v| v.to_le_bytes()).collect();
            take(&bytes)
        })
    }
}

/// The formats handed over as they are, with NumPy's name and the bytes of a value: whole numbers, F32 and F64.
/// Any other is unpacked to 32-bit floats, which hold all its values.
fn own_format(dtype: DTypeId) -> Option<(&'static str, usize)> {
    Some(match dtype {
        DTypeId::Bool => ("|b1", 1),
        DTypeId::Int8 => ("|i1", 1),
        DTypeId::Uint8 => ("|u1", 1),
        DTypeId::Int16 => ("<i2", 2),
        DTypeId::Uint16 => ("<u2", 2),
        DTypeId::Int32 => ("<i4", 4),
        DTypeId::Uint32 => ("<u4", 4),
        DTypeId::Int64 => ("<i8", 8),
        DTypeId::Uint64 => ("<u8", 8),
        DTypeId::Float32 => ("<f4", 4),
        DTypeId::Float64 => ("<f8", 8),
        _ => return None,
    })
}

/// The start of a NumPy file: version 1.0 of the format, whose heading is a Python dictionary in ASCII, filled up with
/// spaces so that the values begin at a multiple of 64 bytes.
fn npy_heading(dtype: DTypeId, shape: &[u64]) -> Vec<u8> {
    let format = own_format(dtype).map_or("<f4", |(name, _)| name);
    // A tuple of one needs its comma.
    let shape: String = shape.iter().map(|n| format!("{n}, ")).collect();
    let shape = if shape.matches(',').count() == 1 { shape.trim_end() } else { shape.trim_end_matches(", ") };
    let mut heading = format!("{{'descr': '{format}', 'fortran_order': False, 'shape': ({shape}), }}");
    // Ten bytes come before it, and a line break ends it.
    while !(10 + heading.len() + 1).is_multiple_of(64) {
        heading.push(' ');
    }
    heading.push('\n');
    [b"\x93NUMPY\x01\x00", &(heading.len() as u16).to_le_bytes()[..], heading.as_bytes()].concat()
}

/// Writes one row in full.
fn line(source: &mut Source, row: u64, width: u64, out: &mut Out) -> Result<(), Trouble> {
    let mut text = String::new();
    let mut first = true;
    source.numbers(row * width, (row + 1) * width, |values| {
        text.clear();
        for value in values {
            if !std::mem::take(&mut first) {
                text.push('\t');
            }
            // Writing to a string cannot fail.
            let _ = write!(text, "{value}");
        }
        out.text(&text)
    })?;
    out.line("")
}

/// Writes what fits a terminal: a heading, and at most `shown` rows, each with its number, cut in the middle. One row
/// alone is written over several lines instead, each with the place of its first value.
fn picture(
    source: &mut Source,
    rows: &[(u64, u64)],
    chosen: u64,
    width: u64,
    shown: u64,
    out: &mut Out,
) -> Result<(), Trouble> {
    let t = source.tensor;
    let heading = format!("{}  {}  {}", clean(&t.name), t.type_name(), t.shape_text());
    let heading = out.strong(&heading);
    out.line(&heading)?;
    let show = |n: Number| match n {
        Number::Whole(n) => n.to_string(),
        n => real(n.value(), true),
    };
    let mut some = |from: u64, to: u64| {
        let mut cells = String::new();
        source.numbers(from, to, |values| {
            for value in values {
                let _ = write!(cells, "  {:>9}", show(*value));
            }
            Ok(())
        })?;
        Ok::<_, Trouble>(cells)
    };
    if chosen == 1 && width > ACROSS {
        let start = rows.iter().find(|(from, to)| from < to).map_or(0, |(from, _)| from * width);
        let end = width.min(ACROSS * LINES);
        let digits = (end - 1).to_string().len();
        for at in (0..end).step_by(ACROSS as usize) {
            let cells = some(start + at, start + end.min(at + ACROSS))?;
            out.line(&format!("{at:>digits$}{cells}"))?;
        }
        return if end < width { out.line(&format!("... {} more values", width - end)) } else { Ok(()) };
    }
    let rows: Vec<u64> = rows.iter().flat_map(|&(from, to)| from..to).take(shown.min(chosen) as usize).collect();
    let digits = rows.iter().max().map_or(0, |n| n.to_string().len());
    for row in &rows {
        let (from, to) = (row * width, (row + 1) * width);
        let cells = if width > ACROSS {
            format!("{}  ...{}", some(from, from + ACROSS / 2)?, some(to - ACROSS / 2, to)?)
        } else {
            some(from, to)?
        };
        out.line(&format!("{row:>digits$}{cells}"))?;
    }
    let left = chosen - rows.len() as u64;
    if left > 0 { out.line(&format!("... {left} more rows")) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_headings() {
        let text = |shape: &[u64]| {
            let bytes = npy_heading(DTypeId::Float16, shape);
            assert_eq!((bytes.len() % 64, bytes.last()), (0, Some(&b'\n')));
            assert_eq!(usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), bytes.len() - 10);
            String::from_utf8(bytes[10..].to_vec()).unwrap().trim_end().to_string()
        };
        assert_eq!(text(&[2, 3]), "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }");
        assert_eq!(text(&[7]), "{'descr': '<f4', 'fortran_order': False, 'shape': (7,), }");
        assert_eq!(text(&[]), "{'descr': '<f4', 'fortran_order': False, 'shape': (), }");
    }

    /// What is not handed over as it is must fit an `f32`.
    #[test]
    fn no_format_is_rounded_for_numpy() {
        for dtype in DTypeId::ALL.into_iter().filter(|d| crate::weights::is_wide(*d)) {
            assert!(own_format(dtype).is_some(), "{}", dtype.name());
        }
    }
}
