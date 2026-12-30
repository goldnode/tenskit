//! # The command line
//!
//! The commands, their options and their help. `-h` gives a line for each option; `--help` explains more. The man pages
//! in `man/` say the same at length, and a test here checks that they list the same options.

use std::ffi::OsString;
use std::path::Path;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::settings::Network;

/// Look into tensor files: GGUF, safetensors and Hugging Face model directories.
#[derive(Debug, Parser)]
#[command(
    name = "tenskit",
    version,
    propagate_version = true,
    disable_help_subcommand = true,
    arg_required_else_help = true,
    after_help = "A MODEL is a file, a model directory, or the name of a model on this machine.\n\
                  The exit code is 0 for done or yes, 1 for no (nothing matched, they differ), 2 for an error."
)]
pub struct Cli {
    /// The command.
    #[command(subcommand)]
    pub command: Command,
}

/// The commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Say what a model is: its size, kind, number formats and settings
    Info(InfoArgs),
    /// List a model's tensors
    Ls(LsArgs),
    /// Print a metadata value, or the chat template
    Get(GetArgs),
    /// Print the mix of number formats in a GGUF file as a recipe
    Recipe(RecipeArgs),
    /// Say whether files are sound: whole, well formed, and as downloaded
    Check(CheckArgs),
    /// Say what differs between two models
    Diff(DiffArgs),
    /// Print a hash of each tensor, whatever file it is in
    Hash(HashArgs),
    /// Print the smallest, largest and average value of each tensor
    Stats(StatsArgs),
    /// Print the values of a tensor, or hand them to another program
    Cat(CatArgs),
    /// Show or change what tenskit remembers between runs
    Config(ConfigArgs),
    /// Print a completion script for a shell
    Completions(CompletionsArgs),
    /// Show the manual page of a command
    Help(HelpArgs),
}

/// `tenskit info`.
#[derive(Debug, Args)]
#[command(long_about = "Say what a model is: its size, kind, number formats and settings.\n\n\
    A line is left out when the model does not say. Only the start of each file is read.")]
pub struct InfoArgs {
    /// The models: files, directories or names
    #[arg(required = true, value_name = "MODEL")]
    pub models: Vec<String>,
    /// One line for each model
    #[arg(short = '1', long, conflicts_with = "metadata")]
    pub oneline: bool,
    /// Also list the metadata, long values cut
    #[arg(short, long)]
    pub metadata: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub going: Going,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// `tenskit ls`.
#[derive(Debug, Args)]
#[command(long_about = "List a model's tensors: name, number format, shape and size.\n\n\
    A PATTERN is a shell pattern for the whole name, such as 'blk.*.attn_q.weight'; quote it. {0-15} in one stands for \
    the numbers 0 to 15. Shapes have the outermost dimension first, the reverse of what GGUF tools print.")]
pub struct LsArgs {
    /// The model: a file, a directory or a name
    pub model: String,
    /// Only tensors whose name matches one of these
    #[arg(value_name = "PATTERN")]
    pub patterns: Vec<String>,
    /// Also show parameters, bits per weight, offset and file
    #[arg(short, long, conflicts_with = "columns")]
    pub long: bool,
    /// Show repeated layers as one line, with a count
    #[arg(short, long, conflicts_with = "json")]
    pub fold: bool,
    /// The columns to show, separated by commas
    #[arg(long, value_enum, value_name = "LIST", value_delimiter = ',')]
    pub columns: Vec<Column>,
    /// What to sort by; the order of the file if not given
    #[arg(long, value_enum, value_name = "KEY")]
    pub sort: Option<SortKey>,
    /// Reverse the order
    #[arg(short, long)]
    pub reverse: bool,
    /// Add a last line with the totals
    #[arg(long, conflicts_with = "json")]
    pub total: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub selecting: Selecting,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub going: Going,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// `tenskit get`.
#[derive(Debug, Args)]
#[command(long_about = "Print a metadata value, whole and by itself, or list all of them.\n\n\
    With no KEY, every key is listed with its type, and long values are cut. With one, only its value is printed; a \
    list has one item on each line. A KEY can be a shell pattern: then each line begins with the key.\n\n\
    For a model directory the keys are those of config.json, with dots for nesting: text_config.hidden_size.")]
pub struct GetArgs {
    /// The model: a file, a directory or a name
    pub model: String,
    /// The keys to print
    #[arg(value_name = "KEY")]
    pub keys: Vec<String>,
    /// Print the chat template, wherever the model keeps it
    #[arg(
        long,
        value_name = "NAME",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "default",
        conflicts_with = "keys"
    )]
    pub chat_template: Option<String>,
    /// Print the text exactly: nothing escaped, no line break added
    #[arg(long, conflicts_with = "json")]
    pub raw: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub going: Going,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// `tenskit recipe`.
#[derive(Debug, Args)]
#[command(long_about = "Print the mix of number formats in a GGUF file as a recipe.\n\n\
    A recipe is a short text that says which format each kind of tensor has, layer by layer. tenspile makes GGUF \
    files by it. It holds the mix and nothing else: the same recipe with other weights, or without the importance matrix, gives another file.")]
pub struct RecipeArgs {
    /// The GGUF file, or the name of a model
    pub model: String,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub going: Going,
}

/// `tenskit check`.
#[derive(Debug, Args)]
#[command(long_about = "Say whether files are sound: whole, well formed, and as downloaded.\n\n\
    Prints a line for each file, \"FILE: ok\", or one for each fault. Only the start of each file is read unless \
    --data, --hash or --sha256 is given, so damage in the weights themselves is not seen.")]
pub struct CheckArgs {
    /// The models: files, directories or names
    #[arg(required_unless_present = "explain", value_name = "MODEL")]
    pub models: Vec<String>,
    /// Read the weights and look for values that are not numbers, and for gaps
    #[arg(long)]
    pub data: bool,
    /// Compare the contents with the hash recorded at the download
    #[arg(long, conflicts_with = "sha256")]
    pub hash: bool,
    /// Compare the contents of one file with this SHA-256
    #[arg(long, value_name = "HEX")]
    pub sha256: Option<String>,
    /// Both --data and --hash
    #[arg(short, long, conflicts_with = "sha256")]
    pub all: bool,
    /// Count warnings as faults
    #[arg(long)]
    pub strict: bool,
    /// Check only the file given, not the other parts of a split model
    #[arg(long)]
    pub single: bool,
    /// Show every fault, not only the first few of a kind
    #[arg(short, long)]
    pub verbose: bool,
    /// Say what a rule means and what to do, and check nothing
    #[arg(long, value_name = "RULE", conflicts_with_all = ["models", "data", "hash", "sha256", "all"])]
    pub explain: Option<String>,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// `tenskit diff`.
#[derive(Debug, Args)]
#[command(long_about = "Say what differs between two models: their metadata, their tensors and their weights.\n\n\
    The first line says it in words. A line follows for each difference: + is only in B, - is only in A, and ~ is in both \
    but not the same. Weights of the same number format are compared byte for byte.\n\n\
    With a PATTERN, only tensors whose whole name matches it are compared, and no metadata. The exit code is 0 when \
    they are the same and 1 when they differ.")]
pub struct DiffArgs {
    /// The first model: a file, a directory or a name
    #[arg(value_name = "A")]
    pub a: String,
    /// The second model
    #[arg(value_name = "B")]
    pub b: String,
    /// Only tensors whose name matches one of these
    #[arg(value_name = "PATTERN")]
    pub patterns: Vec<String>,
    /// Compare names, formats, shapes and metadata, and do not read the weights
    #[arg(long, conflicts_with = "values")]
    pub header: bool,
    /// Show how far apart the numbers are, also between number formats
    #[arg(long)]
    pub values: bool,
    /// With --values, count tensors with at most this error as the same (0.01 is 1%)
    #[arg(long, value_name = "X", requires = "values")]
    pub tolerance: Option<f64>,
    /// What to sort the tensors by; the order of the file if not given
    #[arg(long, value_enum, value_name = "KEY")]
    pub sort: Option<DiffKey>,
    /// Reverse the order
    #[arg(short, long)]
    pub reverse: bool,
    /// Show layers that differ in the same way as one line, with a count
    #[arg(short, long, conflicts_with = "json")]
    pub fold: bool,
    /// Leave out metadata keys that match (may be repeated)
    #[arg(long, value_name = "PATTERN")]
    pub ignore_key: Vec<String>,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub selecting: Selecting,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub going: Going,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// What `tenskit diff` can sort by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DiffKey {
    /// By name, with layer 2 before layer 10
    Name,
    /// By error (needs --values)
    Error,
    /// By largest difference (needs --values)
    Max,
}

/// `tenskit hash`.
#[derive(Debug, Args)]
#[command(long_about = "Print a SHA-256 hash of each tensor: its number format, its shape and its data.\n\n\
    The metadata, the order of the tensors, how the model is split and whether it is GGUF or safetensors make no \
    difference. For the hash of a file as a whole, use sha256sum.")]
pub struct HashArgs {
    /// The model: a file, a directory or a name
    pub model: String,
    /// Only tensors whose name matches one of these
    #[arg(value_name = "PATTERN")]
    pub patterns: Vec<String>,
    /// Print one hash for all the tensors together
    #[arg(long, conflicts_with = "json")]
    pub total: bool,
    /// Compare the model with the hashes in FILE, printed earlier (- for standard input)
    #[arg(short, long, value_name = "FILE",
        conflicts_with_all = ["patterns", "total", "json", "blocks", "types", "regex"])]
    pub check: Option<String>,
    /// Print one JSON document
    #[arg(long)]
    pub json: bool,
    /// Print no results; only set the exit code
    #[arg(short, long)]
    pub quiet: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub selecting: Selecting,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
}

impl HashArgs {
    /// Its few output options as the common ones: the lines are the same on a terminal and in a pipe.
    pub fn showing(&self) -> Showing {
        Showing { json: self.json, quiet: self.quiet, ..Showing::default() }
    }
}

/// `tenskit stats`.
#[derive(Debug, Args)]
#[command(long_about = "Print the smallest, largest and average value of each tensor, and how far they spread.\n\n\
    Quantized formats are unpacked first. MEAN is the average and STD the standard deviation; ZEROS is the share of \
    values that are zero. BROKEN counts those that are infinite or not numbers (NaN), which the other columns leave \
    out.")]
pub struct StatsArgs {
    /// The model: a file, a directory or a name
    pub model: String,
    /// Only tensors whose name matches one of these
    #[arg(value_name = "PATTERN")]
    pub patterns: Vec<String>,
    /// Show repeated layers as one line, with the figures of all of them together
    #[arg(short, long, conflicts_with = "json")]
    pub fold: bool,
    /// What to sort by; the order of the file if not given
    #[arg(long, value_enum, value_name = "KEY")]
    pub sort: Option<StatsKey>,
    /// Reverse the order
    #[arg(short, long)]
    pub reverse: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub selecting: Selecting,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub showing: Showing,
}

/// What `tenskit stats` can sort by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StatsKey {
    /// By name, with layer 2 before layer 10
    Name,
    /// By smallest value
    Min,
    /// By largest value
    Max,
    /// By average
    Mean,
    /// By standard deviation
    Std,
    /// By share of zeros
    Zeros,
    /// By number of values that are infinite or not numbers
    Broken,
}

/// `tenskit cat`.
#[derive(Debug, Args)]
#[command(long_about = "Print the values of a tensor, one row on each line, with a tab between them.\n\n\
    A row is what the last dimension of the shape holds: a tensor of shape 8x2048 has 8 rows of 2048 values. Quantized \
    formats are unpacked. On a terminal only a part is shown, unless --all is given.\n\n\
    --npy and --binary are for other programs, and need a file or a pipe to write to.")]
pub struct CatArgs {
    /// The model: a file, a directory or a name
    pub model: String,
    /// The tensor: its name, or a pattern that only one name matches
    pub tensor: String,
    /// Only the first COUNT rows
    #[arg(short = 'n', long, value_name = "COUNT", conflicts_with = "rows")]
    pub lines: Option<u64>,
    /// Only these rows, such as 0-3,7; the first is 0
    #[arg(long, value_name = "LIST")]
    pub rows: Option<String>,
    /// Print every value, also on a terminal
    #[arg(short, long, conflicts_with = "table")]
    pub all: bool,
    /// Write a NumPy file, which numpy.load reads with its shape
    #[arg(long, conflicts_with_all = ["binary", "all", "table"])]
    pub npy: bool,
    /// Write the bare values, little-endian: 32-bit floats, or the tensor's own format if that is a wider or whole number
    #[arg(long, conflicts_with_all = ["all", "table"])]
    pub binary: bool,
    /// Lay out as for a terminal, even in a pipe
    #[arg(long)]
    pub table: bool,
    #[command(flatten)]
    #[allow(missing_docs)]
    pub reading: Reading,
}

impl CatArgs {
    /// Its one output option as the common ones.
    pub fn showing(&self) -> Showing {
        Showing { table: self.table, ..Showing::default() }
    }
}

/// `tenskit config`.
#[derive(Debug, Args)]
#[command(long_about = "Show or change what tenskit remembers between runs.\n\n\
    With no SETTING, all of them are shown, with the file they are kept in. With one, only its value is printed; the \
    exit code is 1 when it is not set. With a VALUE as well, it is changed.\n\n\
    The one setting is \"network\": whether tenskit may go online. It does so only for an address you give.")]
pub struct ConfigArgs {
    /// The setting to show or change
    #[arg(value_enum)]
    pub setting: Option<Setting>,
    /// What to change it to
    #[arg(value_enum, conflicts_with = "json")]
    pub value: Option<Network>,
    /// Take the setting out of the file, as if nothing had been decided
    #[arg(long, requires = "setting", conflicts_with_all = ["value", "json"])]
    pub unset: bool,
    /// Print one JSON document
    #[arg(long)]
    pub json: bool,
}

impl ConfigArgs {
    /// Its one output option as the common ones.
    pub fn showing(&self) -> Showing {
        Showing { json: self.json, ..Showing::default() }
    }
}

/// The settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Setting {
    /// Whether tenskit may go online
    Network,
}

/// `tenskit completions`.
#[derive(Debug, Args)]
pub struct CompletionsArgs {
    /// The shell
    #[arg(value_enum)]
    pub shell: clap_complete::Shell,
}

/// `tenskit help`.
#[derive(Debug, Args)]
pub struct HelpArgs {
    /// The command to explain
    pub command: Option<String>,
}

/// Which tensors.
#[derive(Debug, Default, Args)]
pub struct Selecting {
    /// Only these layers, such as 0-3,31
    #[arg(long, value_name = "LIST")]
    pub blocks: Option<String>,
    /// Only these number formats, such as 'Q4*' (may be repeated)
    #[arg(long = "type", value_name = "PATTERN")]
    pub types: Vec<String>,
    /// Patterns are regular expressions, matched anywhere in the name
    #[arg(short = 'E', long)]
    pub regex: bool,
}

impl Selecting {
    /// Whether any of them was given.
    pub fn given(&self) -> bool {
        self.blocks.is_some() || !self.types.is_empty()
    }
}

/// How to read the model.
#[derive(Debug, Default, Args)]
pub struct Reading {
    /// Read only this file, not the other parts of a split model
    #[arg(long)]
    pub single: bool,
    /// Show every warning, not only the first few
    #[arg(short, long)]
    pub verbose: bool,
}

/// Whether to go online, for the commands that need only the start of a file.
#[derive(Debug, Default, Args)]
pub struct Going {
    /// Allow going online for this run, to read the start of a file at an address
    #[arg(long, conflicts_with = "offline")]
    pub online: bool,
    /// Do not go online in this run
    #[arg(long)]
    pub offline: bool,
}

/// How to show the result.
#[derive(Debug, Default, Args)]
pub struct Showing {
    /// Print one JSON document
    #[arg(long, conflicts_with_all = ["human", "bytes", "table"])]
    pub json: bool,
    /// Readable sizes, even in a pipe
    #[arg(long, conflicts_with = "bytes")]
    pub human: bool,
    /// Exact sizes, even on a terminal
    #[arg(long)]
    pub bytes: bool,
    /// Lay out as for a terminal, even in a pipe (for less)
    #[arg(long)]
    pub table: bool,
    /// Whether to use bold text
    #[arg(long, value_enum, value_name = "WHEN", default_value = "auto")]
    pub color: Color,
    /// Print no results; only set the exit code
    #[arg(short, long)]
    pub quiet: bool,
}

/// When to use bold text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum Color {
    /// On a terminal, unless NO_COLOR is set
    #[default]
    Auto,
    /// Always
    Always,
    /// Never
    Never,
}

/// The columns of `tenskit ls`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Column {
    /// The tensor's name
    Name,
    /// Its number format
    Type,
    /// Its shape, outermost dimension first
    Shape,
    /// Its size in the file
    Size,
    /// How many values it holds
    Params,
    /// Bits per weight
    Bits,
    /// Where its data begins in the file
    Offset,
    /// The file it is in
    File,
}

/// What `tenskit ls` can sort by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SortKey {
    /// By name, with layer 2 before layer 10
    Name,
    /// By size in the file
    Size,
    /// By number format
    Type,
    /// By place in the file
    Offset,
}

/// The short names the packages install as links, each with the command it runs.
const LINKS: [(&str, &str); 4] = [("tenscheck", "check"), ("tensdiff", "diff"), ("tensinfo", "info"), ("tensls", "ls")];

/// The arguments with the command put in when the program was started by one of its short names: `tensls x` becomes
/// `tenskit ls x`.
///
/// Windows may start it as `TensLs.EXE`, so case and `.exe` do not matter.
pub fn expand_link(mut args: Vec<OsString>) -> Vec<OsString> {
    let name = args.first().and_then(|a| Path::new(a).file_name()).map(|n| n.to_string_lossy().to_lowercase());
    let name = name.as_deref().map(|n| n.strip_suffix(".exe").unwrap_or(n));
    if let Some((_, command)) = LINKS.iter().find(|(link, _)| Some(*link) == name) {
        args.insert(1, command.into());
    }
    args
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_definition_holds_together() {
        Cli::command().debug_assert();
    }

    #[test]
    fn links_run_their_command() {
        let run = |args: &[&str]| -> Vec<String> {
            let args = expand_link(args.iter().map(OsString::from).collect());
            args.iter().map(|a| a.to_string_lossy().into_owned()).collect()
        };
        assert_eq!(run(&["/usr/bin/tensls", "x"]), ["/usr/bin/tensls", "ls", "x"]);
        assert_eq!(run(&["TensInfo.EXE"]), ["TensInfo.EXE", "info"]);
        assert_eq!(run(&["tenskit", "ls"]), ["tenskit", "ls"]);
        assert_eq!(run(&[]), [""; 0]);
    }

    /// Each man page lists the options its command takes, and no others.
    #[test]
    fn the_man_pages_list_the_options() {
        let pages = [
            ("info", include_str!("../man/tenskit-info.1")),
            ("ls", include_str!("../man/tenskit-ls.1")),
            ("get", include_str!("../man/tenskit-get.1")),
            ("check", include_str!("../man/tenskit-check.1")),
            ("diff", include_str!("../man/tenskit-diff.1")),
            ("hash", include_str!("../man/tenskit-hash.1")),
            ("stats", include_str!("../man/tenskit-stats.1")),
            ("cat", include_str!("../man/tenskit-cat.1")),
            ("recipe", include_str!("../man/tenskit-recipe.1")),
            ("config", include_str!("../man/tenskit-config.1")),
        ];
        let mut cli = Cli::command();
        cli.build();
        for (name, page) in pages {
            let command = cli.find_subcommand(name).unwrap();
            let mut takes = BTreeSet::new();
            for arg in command.get_arguments().filter(|a| !a.is_positional()) {
                takes.extend(arg.get_short().map(|c| format!("-{c}")));
                takes.extend(arg.get_long().map(|l| format!("--{l}")));
            }
            // An option is described by the line after .TP in the section OPTIONS.
            let section = page.split(".SH OPTIONS").nth(1).unwrap().split("\n.SH ").next().unwrap();
            let mut lists = BTreeSet::new();
            for entry in section.split("\n.TP\n").skip(1) {
                let tag = entry.lines().next().unwrap().replace("\\-", "-").replace("\\fR", " ").replace('"', " ");
                let words = tag.split([' ', ',', '=', '[']).filter(|w| w.starts_with('-') && w.len() > 1);
                lists.extend(words.map(str::to_string));
            }
            assert_eq!(lists, takes, "man/tenskit-{name}.1 (left) and the program (right) differ");
        }
        let page = include_str!("../man/tenskit-checks.7").replace("\\-", "-");
        let library = tensformats::rules::ALL.iter().map(|rule| (rule.id, rule.text));
        for (id, text) in crate::rules::OWN.iter().map(|rule| (rule.id, rule.text)).chain(library) {
            assert!(page.contains(&format!("\n.B {id}\n")), "man/tenskit-checks.7 does not have {id}");
            assert!(page.contains(&text[1..]), "man/tenskit-checks.7 has another text for {id}");
        }
        let page = include_str!("../man/tenskit.1");
        for command in cli.get_subcommands() {
            let name = command.get_name();
            assert!(page.contains(&format!("tenskit {name}")), "man/tenskit.1 does not name {name}");
        }
        for (link, command) in LINKS {
            let page = pages.iter().find(|(name, _)| *name == command).unwrap().1;
            assert!(page.contains(link), "the page of {command} does not name {link}");
        }
    }
}
