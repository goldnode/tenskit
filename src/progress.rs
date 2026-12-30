//! # How far a long read is
//!
//! Reading the weights of a large model takes minutes. A line on standard error says how far it is, when that is a
//! terminal; it is wiped when the reading ends. Small reads show nothing.

use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicU64, Ordering};

/// A second or so of reading: less than this shows nothing.
const WORTH_SHOWING: u64 = 1 << 30;

/// Counts the bytes read. Several threads may add to it.
pub struct Progress {
    total: u64,
    done: AtomicU64,
    /// The percentage last shown.
    shown: AtomicU64,
    show: bool,
}

impl Progress {
    /// Begins to read `total` bytes. Nothing is ever shown if not `wanted`.
    pub fn new(total: u64, wanted: bool) -> Progress {
        let show = wanted && total > WORTH_SHOWING && io::stderr().is_terminal();
        Progress { total, done: AtomicU64::new(0), shown: AtomicU64::new(0), show }
    }

    /// Notes that `bytes` more have been read.
    pub fn add(&self, bytes: u64) {
        if !self.show {
            return;
        }
        let done = self.done.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
        let percent = (done as f64 / self.total as f64 * 100.0).min(100.0) as u64;
        // Only the thread that raises the number writes it.
        if self.shown.fetch_max(percent, Ordering::Relaxed) < percent {
            let _ = write!(io::stderr(), "\rreading: {percent}% ");
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        if self.show {
            let _ = write!(io::stderr(), "\r               \r");
        }
    }
}
