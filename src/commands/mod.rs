//! # The commands
//!
//! One module for each command. Each has a `run` that takes the command's options and gives the exit code's meaning.

pub mod cat;
pub mod check;
pub mod config;
pub mod diff;
pub mod get;
pub mod hash;
pub mod help;
pub mod info;
pub mod ls;
pub mod recipe;
pub mod stats;

/// The number of the JSON output's format. Fields may be added under the same number; a field that is renamed, removed
/// or given another meaning raises it.
pub const JSON_FORMAT: u32 = 1;
