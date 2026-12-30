//! # Reading the weights
//!
//! Everything else in tenskit looks at headers; this reads the tensors' data, for the commands that compare it, hash it
//! or look for faults in it.
//!
//! ```text
//!   tensors --pieces--> pieces of 2^18 values --each--> threads, each with a Reader --> one result for each piece,
//!                                                                                       in the order of the pieces
//! ```
//!
//! A piece is small, so a model larger than memory can be read, and one huge tensor is shared between the threads.
//! Results come back in order, so that sums of them are the same in every run.
//!
//! The files are read, not mapped: a mapped file that is cut short by another program while it is read ends this one.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tensmath::DTypeId;
use tensmath::dtype::DTypeKind;

use crate::model::Tensor;

/// The number of values in a piece. A whole number of blocks in every number format, and of bytes in those with
/// values smaller than a byte (a test checks this), so a piece can be unpacked by itself.
const PIECE: u64 = 1 << 18;

/// A part of a tensor.
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    /// The place of its tensor in the list the pieces were made from.
    pub tensor: usize,
    /// Its first value, counted from the start of the tensor.
    pub start: u64,
    /// How many values it has.
    pub values: u64,
}

/// Cuts tensors into pieces, in order.
pub fn pieces<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> Vec<Piece> {
    let cut = |(tensor, t): (usize, &Tensor)| {
        let params = t.params;
        (0..params.div_ceil(PIECE)).map(move |i| {
            let start = i * PIECE;
            Piece { tensor, start, values: PIECE.min(params - start) }
        })
    };
    tensors.into_iter().enumerate().flat_map(cut).collect()
}

/// The piece of a tensor that holds its value number `value`.
pub fn piece_with(tensor: &Tensor, value: u64) -> Piece {
    let start = value / PIECE * PIECE;
    Piece { tensor: 0, start, values: PIECE.min(tensor.params - start) }
}

/// One value, exactly as its number format holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Number {
    /// Of any format whose values all fit an `f32`: the floats of 32 bits and fewer, and the quantized formats.
    Single(f32),
    /// Of F64.
    Double(f64),
    /// Of a format of whole numbers, or of true (1) and false (0).
    Whole(i128),
}

impl Number {
    /// The nearest `f64`.
    pub fn value(self) -> f64 {
        match self {
            Number::Single(v) => v.into(),
            Number::Double(v) => v,
            Number::Whole(v) => v as f64,
        }
    }
}

impl std::fmt::Display for Number {
    /// In as few digits as give the same number when they are read back into its format.
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Number::Single(v) => write!(f, "{v:?}"),
            Number::Double(v) => write!(f, "{v:?}"),
            Number::Whole(v) => write!(f, "{v}"),
        }
    }
}

/// Whether some values of the format do not fit an `f32`, so that [`Reader::numbers`] rounds them.
pub fn is_wide(dtype: DTypeId) -> bool {
    use DTypeId::{Float64, Int32, Int64, Uint32, Uint64};
    matches!(dtype, Float64 | Int32 | Int64 | Uint32 | Uint64)
}

/// Does `work` for each job, on as many threads as the machine runs at once. The results are in the order of the jobs.
///
/// Every thread has a `T` of its own, for its open files and buffers.
///
/// # Errors
///
/// The first error of a job. The jobs not yet begun are then left undone.
pub fn each<J: Sync, T: Default, R: Send>(
    jobs: &[J],
    work: impl Fn(&mut T, &J) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(jobs.len());
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let run = || {
        let mut own = T::default();
        let mut done = Vec::new();
        while !stop.load(Ordering::Relaxed) {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(at) else { break };
            let result = work(&mut own, job);
            if result.is_err() {
                stop.store(true, Ordering::Relaxed);
            }
            done.push((at, result));
        }
        done
    };
    let mut done: Vec<(usize, Result<R, String>)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(run)).collect();
        // A thread that panicked is a fault of the program; the panic goes on here.
        let join = |t: std::thread::ScopedJoinHandle<'_, _>| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
        threads.into_iter().flat_map(join).collect()
    });
    done.sort_unstable_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, result)| result).collect()
}

/// Reads parts of files into a buffer that is used again. It keeps the last file open.
#[derive(Default)]
pub struct Reader {
    file: Option<(PathBuf, File)>,
    bytes: Vec<u8>,
    values: Vec<f32>,
    /// A stretch of a file from which runs are taken ([`Reader::gather`]).
    stretch: Vec<u8>,
}

impl Reader {
    /// Reads `length` bytes from `offset` on.
    ///
    /// # Errors
    ///
    /// A message for the person when the file cannot be read, or ends too soon.
    pub fn read(&mut self, path: &Path, offset: u64, length: usize) -> Result<&[u8], String> {
        self.gather([(path, offset, length)])?;
        Ok(&self.bytes)
    }

    /// Reads several runs of bytes, each a file, an offset and a length, and puts them one after the other.
    ///
    /// # Errors
    ///
    /// As [`Reader::read`].
    pub fn gather<'p>(&mut self, runs: impl IntoIterator<Item = (&'p Path, u64, usize)>) -> Result<(), String> {
        let runs: Vec<(&Path, u64, usize)> = runs.into_iter().collect();
        let length: usize = runs.iter().map(|(.., length)| length).sum();
        // What is there already is written over, so it need not be cleared.
        self.bytes.resize(length, 0);
        // Many short runs from one stretch of a file, as when columns change places: the stretch is read once.
        if let [(path, ..), _, ..] = runs[..] {
            let first = runs.iter().map(|(_, offset, _)| *offset).min().unwrap_or(0);
            let end = runs.iter().map(|(_, offset, length)| offset + *length as u64).max().unwrap_or(0);
            if runs.iter().all(|(other, ..)| *other == path) && end - first <= 2 * length as u64 {
                self.stretch.resize((end - first) as usize, 0);
                fill(&mut self.file, path, first, &mut self.stretch)?;
                let mut rest = &mut self.bytes[..];
                for (_, offset, length) in runs {
                    let at = (offset - first) as usize;
                    let (part, more) = rest.split_at_mut(length);
                    part.copy_from_slice(&self.stretch[at..at + length]);
                    rest = more;
                }
                return Ok(());
            }
        }
        let mut rest = &mut self.bytes[..];
        for (path, offset, length) in runs {
            let (part, more) = rest.split_at_mut(length);
            fill(&mut self.file, path, offset, part)?;
            rest = more;
        }
        Ok(())
    }

    /// Reads the bytes of a piece of a tensor that is in the file at `path`.
    ///
    /// # Errors
    ///
    /// As [`Reader::read`].
    pub fn piece(&mut self, path: &Path, tensor: &Tensor, piece: &Piece) -> Result<&[u8], String> {
        let dtype = tensor.dtype()?;
        let size = |values: u64| {
            usize::try_from(values)
                .ok()
                .and_then(|n| dtype.bytes_for(n))
                .ok_or_else(|| format!("{}: {} does not hold whole blocks", path.display(), tensor.name))
        };
        self.read(path, tensor.offset + size(piece.start)? as u64, size(piece.values)?)
    }

    /// The bytes last read.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The bytes last read, as the `values` numbers of the format `dtype` they hold.
    ///
    /// # Errors
    ///
    /// A message when the format has no such numbers (the complex ones).
    pub fn numbers(&mut self, dtype: DTypeId, values: u64) -> Result<&[f32], String> {
        // The last byte of a packed format can hold more values than the tensor has.
        let held = dtype.values_in(self.bytes.len()).unwrap_or(0);
        self.values.resize(held, 0.0);
        tensmath::dtype::to_f32_into(dtype, &self.bytes, &mut self.values).map_err(|e| e.to_string())?;
        Ok(&self.values[..held.min(values as usize)])
    }

    /// As [`Reader::numbers`], to be changed before they are compared.
    ///
    /// # Errors
    ///
    /// As [`Reader::numbers`].
    pub fn numbers_mut(&mut self, dtype: DTypeId, values: u64) -> Result<&mut [f32], String> {
        let count = self.numbers(dtype, values)?.len();
        Ok(&mut self.values[..count])
    }

    /// As [`Reader::numbers`], but no value is rounded, and whole numbers are given as such.
    ///
    /// # Errors
    ///
    /// As [`Reader::numbers`].
    pub fn exact(&mut self, dtype: DTypeId, values: u64) -> Result<Vec<Number>, String> {
        /// Takes the bytes apart into values of `N` bytes.
        fn split<const N: usize>(bytes: &[u8], make: impl Fn([u8; N]) -> Number) -> Vec<Number> {
            bytes.as_chunks::<N>().0.iter().map(|b| make(*b)).collect()
        }
        let bytes = &self.bytes;
        Ok(match dtype {
            DTypeId::Float64 => split(bytes, |b| Number::Double(f64::from_le_bytes(b))),
            DTypeId::Int32 => split(bytes, |b| Number::Whole(i32::from_le_bytes(b).into())),
            DTypeId::Uint32 => split(bytes, |b| Number::Whole(u32::from_le_bytes(b).into())),
            DTypeId::Int64 => split(bytes, |b| Number::Whole(i64::from_le_bytes(b).into())),
            DTypeId::Uint64 => split(bytes, |b| Number::Whole(u64::from_le_bytes(b).into())),
            _ => {
                let whole = matches!(dtype.info().kind, DTypeKind::Int | DTypeKind::Uint | DTypeKind::Bool);
                let make = |v: &f32| if whole { Number::Whole(*v as i128) } else { Number::Single(*v) };
                self.numbers(dtype, values)?.iter().map(make).collect()
            }
        })
    }
}

/// Fills `to` with what the file at `path` has from `offset` on. `open` is the file last read, which is kept open.
fn fill(open: &mut Option<(PathBuf, File)>, path: &Path, offset: u64, to: &mut [u8]) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    if open.as_ref().is_none_or(|(before, _)| before != path) {
        *open = Some((path.to_path_buf(), File::open(path).map_err(fail)?));
    }
    if let Some((_, file)) = open {
        file.seek(SeekFrom::Start(offset)).map_err(fail)?;
        file.read_exact(to).map_err(fail)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_is_whole_in_every_format() {
        for dtype in DTypeId::ALL {
            assert!(dtype.bytes_for(PIECE as usize).is_some(), "{}", dtype.name());
            assert!((PIECE as f64 * dtype.info().bits) % 8.0 == 0.0, "{}", dtype.name());
        }
    }

    /// The formats said to be wide are those whose largest whole numbers, or most precise floats, an `f32` rounds.
    #[test]
    fn wide_formats_are_read_exactly() {
        for dtype in DTypeId::ALL {
            let info = dtype.info();
            let digits = match info.kind {
                DTypeKind::Int | DTypeKind::Uint => info.bits as u32,
                DTypeKind::Float => info.float_layout.map_or(0, |l| l.mantissa_bits),
                _ => 0,
            };
            assert_eq!(is_wide(dtype), digits > 24, "{}", dtype.name());
        }
        let read = |dtype, bytes: &[u8]| {
            let mut reader = Reader { bytes: bytes.to_vec(), ..Reader::default() };
            let values = reader.exact(dtype, 1).unwrap();
            assert_eq!(values.len(), 1);
            values[0].to_string()
        };
        assert_eq!(read(DTypeId::Int64, &i64::MIN.to_le_bytes()), i64::MIN.to_string());
        assert_eq!(read(DTypeId::Uint64, &u64::MAX.to_le_bytes()), u64::MAX.to_string());
        assert_eq!(read(DTypeId::Uint32, &16_777_217u32.to_le_bytes()), "16777217");
        assert_eq!(read(DTypeId::Int8, &[0xff]), "-1");
        assert_eq!(read(DTypeId::Bool, &[1]), "1");
        assert_eq!(read(DTypeId::Float64, &0.1f64.to_le_bytes()), "0.1");
        assert_eq!(read(DTypeId::Float32, &0.1f32.to_le_bytes()), "0.1");
        assert!(Reader::default().exact(DTypeId::Complex64, 0).is_err());
    }

    #[test]
    fn results_are_in_order_and_the_first_error_is_given() {
        let jobs: Vec<u64> = (0..1000).collect();
        let doubled = each(&jobs, |(): &mut (), n| Ok(n * 2)).unwrap();
        assert_eq!(doubled, jobs.iter().map(|n| n * 2).collect::<Vec<_>>());
        let failed = each(&jobs, |(): &mut (), n| if *n == 500 { Err(n.to_string()) } else { Ok(()) });
        assert_eq!(failed, Err("500".into()));
        assert_eq!(each(&[] as &[u64], |(): &mut (), _| Ok(())), Ok(Vec::new()));
    }
}
