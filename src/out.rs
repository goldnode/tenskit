//! # Output
//!
//! Where a command's results go, and in what form.
//!
//! ```text
//!   a terminal (or --table)    columns lined up under a heading, sizes such as "762 MiB"
//!   a pipe or a file           a tab between columns, no heading, exact numbers: for cut, awk and sort
//! ```
//!
//! Results go to standard output; warnings and errors to standard error, by [`warn`]. A reader that stops early, as
//! `head` does, ends the program quietly ([`Trouble::Closed`]).

use std::io::{self, BufWriter, IsTerminal, Stdout, Write};

use crate::cli::{Color, Showing};

/// What a command found, which becomes the exit code: as `grep` and `diff`, 0 for yes and 1 for no.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Done, or yes.
    Yes,
    /// The answer is no: nothing matched, or a fault was found.
    No,
    /// Something went wrong, and has been said already: exit code 2.
    Failed,
}

/// Why a command could not finish: exit code 2.
#[derive(Debug)]
pub enum Trouble {
    /// Whoever was reading the output has stopped. Not a fault: nothing is said, and the exit code is 0.
    Closed,
    /// Something to tell the person.
    Said(String),
}

impl From<io::Error> for Trouble {
    /// An error from writing the output, the only input or output commands do themselves without saying more.
    fn from(e: io::Error) -> Self {
        match e.kind() {
            io::ErrorKind::BrokenPipe => Trouble::Closed,
            _ => Trouble::Said(format!("cannot write the output: {e}")),
        }
    }
}

/// Writes a line to standard error, beginning with the program's name as Unix tools do.
pub fn warn(message: &str) {
    // Nothing useful can be done when standard error is closed.
    let _ = writeln!(io::stderr(), "tenskit: {message}");
}

/// Standard output, with the person's choices about it.
pub struct Out {
    to: BufWriter<Stdout>,
    quiet: bool,
    /// Whether standard output is a terminal. (Not the same as `table`: `--table` lays out for a person in a pipe.)
    pub terminal: bool,
    /// Whether to lay out for a person.
    pub table: bool,
    /// Whether sizes are readable or exact.
    pub human: bool,
    bold: bool,
}

impl Out {
    /// The output the options ask for.
    pub fn new(showing: &Showing) -> Out {
        let terminal = io::stdout().is_terminal();
        let table = terminal || showing.table;
        let set = |name| std::env::var_os(name).is_some_and(|v| !v.is_empty());
        let bold = match showing.color {
            Color::Always => true,
            Color::Never => false,
            // DECISION: none on Windows unless asked for, since older consoles there print the codes as text.
            Color::Auto => {
                terminal && !set("NO_COLOR") && !std::env::var("TERM").is_ok_and(|t| t == "dumb") && !cfg!(windows)
            }
        };
        Out {
            to: BufWriter::new(io::stdout()),
            quiet: showing.quiet,
            terminal,
            table,
            human: showing.human || (table && !showing.bytes),
            bold,
        }
    }

    /// Writes text as it is. It must already be safe to show ([`crate::text`]).
    pub fn text(&mut self, text: &str) -> Result<(), Trouble> {
        if !self.quiet {
            self.to.write_all(text.as_bytes())?;
        }
        Ok(())
    }

    /// Writes data for another program.
    pub fn data(&mut self, bytes: &[u8]) -> Result<(), Trouble> {
        Ok(self.to.write_all(bytes)?)
    }

    /// Writes one line.
    pub fn line(&mut self, text: &str) -> Result<(), Trouble> {
        self.text(text)?;
        self.text("\n")
    }

    /// Writes a JSON document.
    pub fn json(&mut self, value: &serde_json::Value) -> Result<(), Trouble> {
        // Control characters are escaped by JSON itself; the marks that turn text round are not, and are harmless to a
        // program that reads it.
        self.line(&format!("{value:#}"))
    }

    /// Writes a table.
    pub fn table(&mut self, table: &Table) -> Result<(), Trouble> {
        let text = table.render(self.table, self.human, self.bold);
        self.text(&text)
    }

    /// A heading or label in bold, where that is wanted.
    pub fn strong(&self, text: &str) -> String {
        strong(text, self.bold)
    }

    /// Sends what is still held back. To be called at the end, so that an error in writing is not missed.
    pub fn finish(&mut self) -> Result<(), Trouble> {
        Ok(self.to.flush()?)
    }
}

fn strong(text: &str, bold: bool) -> String {
    if bold { format!("\x1b[1m{text}\x1b[0m") } else { text.to_string() }
}

/// One entry of a table.
#[derive(Debug, Clone)]
pub enum Cell {
    /// Text, at the left of its column.
    Text(String),
    /// A number of bytes: readable or exact.
    Size(u64),
    /// A count such as a number of parameters: readable or exact.
    Count(u64),
    /// A number that is shown the same way everywhere, at the right of its column.
    Number(String),
    /// A fraction: a percentage for a person, and exact otherwise. `-` when there is none.
    Share(Option<f64>),
    /// A number with many digits: three of them for a person, and exact otherwise. `-` when there is none.
    Real(Option<f64>),
}

/// A fraction as a percentage for a person, or exact.
pub fn share(value: f64, human: bool) -> String {
    let percent = value * 100.0;
    if !human || !value.is_finite() {
        format!("{value:?}")
    } else if percent > 0.0 && percent < 0.01 {
        "<0.01%".into()
    } else if percent < 9.995 {
        format!("{percent:.2}%")
    } else {
        format!("{percent:.1}%")
    }
}

/// Three figures of a number for a person, or all of them.
pub fn real(value: f64, human: bool) -> String {
    let size = value.abs();
    if !human || !value.is_finite() || value == 0.0 {
        format!("{value:?}")
    } else if (1e-4..1e5).contains(&size) {
        let after = (2 - size.log10().floor() as i32).max(0) as usize;
        format!("{value:.after$}")
    } else {
        format!("{value:.2e}")
    }
}

impl Cell {
    fn show(&self, human: bool) -> String {
        match self {
            Cell::Text(t) | Cell::Number(t) => t.clone(),
            Cell::Share(v) => v.map_or("-".into(), |v| share(v, human)),
            Cell::Real(v) => v.map_or("-".into(), |v| real(v, human)),
            Cell::Size(n) if human => crate::text::size(*n),
            Cell::Count(n) if human => crate::text::count(*n),
            Cell::Size(n) | Cell::Count(n) => n.to_string(),
        }
    }
}

/// Rows of cells under headings.
#[derive(Debug, Default)]
pub struct Table {
    /// The headings.
    pub head: Vec<&'static str>,
    /// The rows, each with as many cells as there are headings.
    pub rows: Vec<Vec<Cell>>,
}

impl Table {
    /// The table as text, laid out for a person or for a program.
    fn render(&self, table: bool, human: bool, bold: bool) -> String {
        let rows: Vec<Vec<String>> =
            self.rows.iter().map(|row| row.iter().map(|cell| cell.show(human)).collect()).collect();
        let mut out = String::new();
        if !table {
            for row in rows {
                out.push_str(&row.join("\t"));
                out.push('\n');
            }
            return out;
        }
        let width = |text: &str| text.chars().count();
        let widths: Vec<usize> = (0..self.head.len())
            .map(|c| rows.iter().map(|row| width(&row[c])).chain([width(self.head[c])]).max().unwrap_or(0))
            .collect();
        // A column is set to the right when its entries are numbers.
        let right: Vec<bool> = (0..self.head.len())
            .map(|c| self.rows.first().is_some_and(|row| !matches!(row[c], Cell::Text(_))))
            .collect();
        let lay = |cells: Vec<&str>| {
            let mut line = String::new();
            for (c, cell) in cells.iter().enumerate() {
                let gap = " ".repeat(widths[c] - width(cell));
                if c > 0 {
                    line.push_str("  ");
                }
                if right[c] {
                    line.push_str(&gap);
                    line.push_str(cell);
                } else {
                    line.push_str(cell);
                    line.push_str(&gap);
                }
            }
            line.trim_end().to_string()
        };
        out.push_str(&strong(&lay(self.head.clone()), bold));
        out.push('\n');
        for row in &rows {
            out.push_str(&lay(row.iter().map(String::as_str).collect()));
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractions_and_long_numbers() {
        assert_eq!(share(0.081, true), "8.10%");
        assert_eq!(share(0.081, false), "0.081");
        assert_eq!(share(1e-9, true), "<0.01%");
        assert_eq!(share(0.0, true), "0.00%");
        assert_eq!(share(f64::INFINITY, true), "inf");
        assert_eq!(real(0.0312345, true), "0.0312");
        assert_eq!(real(123.456, true), "123");
        assert_eq!(real(1.5e-7, true), "1.50e-7");
        assert_eq!(real(0.25, false), "0.25");
    }

    #[test]
    fn a_table_for_people_and_for_programs() {
        let table = Table {
            head: vec!["NAME", "SIZE"],
            rows: vec![
                vec![Cell::Text("a.weight".into()), Cell::Size(2048)],
                vec![Cell::Text("b".into()), Cell::Size(10)],
            ],
        };
        assert_eq!(table.render(true, true, false), "NAME          SIZE\na.weight  2.00 KiB\nb             10 B\n");
        assert_eq!(table.render(false, false, false), "a.weight\t2048\nb\t10\n");
        assert!(table.render(true, true, true).starts_with("\x1b[1mNAME          SIZE\x1b[0m\n"));
    }
}
