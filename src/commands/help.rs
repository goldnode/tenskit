//! # `tenskit help` and `tenskit completions`
//!
//! `help` opens the manual page when there is one to open, and otherwise prints the long help.

use std::io::IsTerminal;
use std::process::{Command as Process, Stdio};

use clap::CommandFactory;

use crate::cli::{Cli, CompletionsArgs, HelpArgs};
use crate::out::{Answer, Trouble};

/// Shows the manual page of a command, or of tenskit.
pub fn run(args: &HelpArgs) -> Result<Answer, Trouble> {
    let mut cli = Cli::command();
    cli.build();
    let command = match &args.command {
        None => &mut cli,
        Some(name) => cli
            .find_subcommand_mut(name)
            .ok_or_else(|| Trouble::Said(format!("there is no command {name}; tenskit --help lists them")))?,
    };
    let page = args.command.as_ref().map_or("tenskit".to_string(), |name| format!("tenskit-{name}"));
    // `man -w` prints where a page is, and fails when there is none.
    let has_page = std::io::stdout().is_terminal()
        && Process::new("man")
            .args(["-w", "1", &page])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
    if has_page && Process::new("man").args(["1", &page]).status().is_ok_and(|s| s.success()) {
        return Ok(Answer::Yes);
    }
    command.print_long_help()?;
    Ok(Answer::Yes)
}

/// Prints a completion script.
pub fn completions(args: &CompletionsArgs) -> Result<Answer, Trouble> {
    let mut script = Vec::new();
    clap_complete::generate(args.shell, &mut Cli::command(), "tenskit", &mut script);
    std::io::Write::write_all(&mut std::io::stdout(), &script)?;
    Ok(Answer::Yes)
}
