//! # tenskit
//!
//! Command-line tools for looking into tensor files: GGUF, safetensors and Hugging Face model directories.
//!
//! ```text
//!   command line --cli--> a command (commands/) --model--> the headers of the model's files (and `weights`, their data)
//!                              |
//!                              +--out--> a table, plain lines or JSON on standard output
//! ```
//!
//! The commands are in `commands/`, one file each. They share how a model is opened (`model`), how tensors are chosen
//! (`select`) and folded (`fold`), how a Hugging Face model is matched with its GGUF conversion (`convert`), how metadata
//! is shown (`value`, `text`), how weights are read (`weights`), what the person has decided (`settings`), whether tenskit
//! may go online (`online`), how the start of a file there is read (`fetch`) and how results are written (`out`).
//!
//! The exit code is 0 for done or yes, 1 when the answer is no (nothing matched, they differ), 2 when something went wrong.
//!
//! Not here: running a model, and making quantized files.

mod cli;
mod commands;
mod convert;
mod fetch;
mod file_types;
mod fold;
mod hash;
mod model;
mod online;
mod out;
mod progress;
mod rules;
mod scan;
mod select;
mod settings;
mod text;
mod value;
mod weights;

use std::process::ExitCode;

use clap::Parser;

use cli::{Cli, Command};
use out::{Answer, Trouble};

fn main() -> ExitCode {
    // clap ends the program itself for --help and --version (0) and for a mistake in the command line (2).
    let cli = Cli::parse_from(cli::expand_link(std::env::args_os().collect()));
    let result = match &cli.command {
        Command::Info(args) => commands::info::run(args),
        Command::Check(args) => commands::check::run(args),
        Command::Diff(args) => commands::diff::run(args),
        Command::Hash(args) => commands::hash::run(args),
        Command::Stats(args) => commands::stats::run(args),
        Command::Cat(args) => commands::cat::run(args),
        Command::Ls(args) => commands::ls::run(args),
        Command::Get(args) => commands::get::run(args),
        Command::Recipe(args) => commands::recipe::run(args),
        Command::Config(args) => commands::config::run(args),
        Command::Completions(args) => commands::help::completions(args),
        Command::Help(args) => commands::help::run(args),
    };
    match result {
        Ok(Answer::Yes) | Err(Trouble::Closed) => ExitCode::SUCCESS,
        Ok(Answer::No) => ExitCode::from(1),
        Ok(Answer::Failed) => ExitCode::from(2),
        Err(Trouble::Said(message)) => {
            out::warn(&message);
            ExitCode::from(2)
        }
    }
}
