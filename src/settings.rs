//! # The settings file
//!
//! What the person has decided once and for all, in `tenskit/config.toml` where settings are kept:
//!
//! ```text
//!   Windows           %APPDATA%
//!   anywhere else     $XDG_CONFIG_HOME, or ~/.config
//!
//!   network = "ask"   whether tenskit may go online: "never", "ask" or "always"
//! ```
//!
//! No file, or no such line, means that nothing has been decided. A file that cannot be understood is an error and is
//! never taken for that: it may hold a "never".
//!
//! A change touches its own line only, so comments and whatever else is in the file stay.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::ValueEnum;

use crate::text::clean;

/// Whether tenskit may go online.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Network {
    /// Not at all, not even with --online
    Never,
    /// Ask each time an address is given
    Ask,
    /// Whenever an address is given, without asking
    Always,
}

impl Network {
    /// Its name in the file.
    pub fn name(self) -> &'static str {
        match self {
            Network::Never => "never",
            Network::Ask => "ask",
            Network::Always => "always",
        }
    }

    fn named(name: &str) -> Option<Network> {
        [Network::Never, Network::Ask, Network::Always].into_iter().find(|n| n.name() == name)
    }
}

/// The settings, as the file has them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// The file, whether or not it is there.
    pub path: PathBuf,
    /// Whether tenskit may go online; `None` when that has not been decided.
    pub network: Option<Network>,
    /// Names in the file that mean nothing to tenskit.
    pub unknown: Vec<String>,
}

impl Settings {
    /// Reads the file.
    ///
    /// # Errors
    ///
    /// A message for the person when it is there and cannot be read or understood.
    pub fn read() -> Result<Settings, String> {
        Settings::read_from(file()?)
    }

    fn read_from(path: PathBuf) -> Result<Settings, String> {
        let text = text_of(&path)?;
        let (network, unknown) = parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Settings { path, network, unknown })
    }

    /// Writes the choice about going online, or takes it out of the file.
    ///
    /// # Errors
    ///
    /// A message for the person when the file cannot be understood or written. It is then as it was.
    pub fn set_network(&mut self, network: Option<Network>) -> Result<(), String> {
        let fail = |e: String| format!("{}: {e}", self.path.display());
        let old = text_of(&self.path)?;
        let new = with_network(&old, network);
        // The line may have been written in a way that is not looked for. Better no change than a wrong one.
        if parse(&new).map_err(fail)?.0 != network {
            return Err(fail("the setting network could not be changed here; change it with an editor".into()));
        }
        if new != old {
            replace(&self.path, &new).map_err(|e| fail(e.to_string()))?;
        }
        self.network = network;
        Ok(())
    }
}

/// Where the settings file is.
fn file() -> Result<PathBuf, String> {
    let set = |name| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    // DECISION: on Windows, HOME and XDG_CONFIG_HOME are not looked at. Some shells there set HOME and others do not, and a
    // "never" given in one must hold in the other.
    let folder = if cfg!(windows) {
        set("APPDATA")
    } else {
        set("XDG_CONFIG_HOME").or_else(|| Some(std::env::home_dir().filter(|p| p.is_absolute())?.join(".config")))
    };
    let folder = folder.ok_or("there is no home directory to keep settings in")?;
    Ok(folder.join("tenskit").join("config.toml"))
}

/// The text of the file; none if it is not there.
fn text_of(path: &Path) -> Result<String, String> {
    match fs::read_to_string(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        other => other.map_err(|e| format!("{}: {e}", path.display())),
    }
}

/// What the text says of going online, and the names in it that are not known.
fn parse(text: &str) -> Result<(Option<Network>, Vec<String>), String> {
    let table: toml::Table = text.parse().map_err(|e: toml::de::Error| {
        let line = e.span().map(|span| text[..span.start].matches('\n').count() + 1);
        format!("line {}: {}", line.unwrap_or(1), clean(e.message()))
    })?;
    let network = match table.get("network") {
        None => None,
        Some(value) => Some(value.as_str().and_then(Network::named).ok_or_else(|| {
            format!("network is {}, and can be \"never\", \"ask\" or \"always\"", clean(&value.to_string()))
        })?),
    };
    Ok((network, table.keys().filter(|key| *key != "network").cloned().collect()))
}

/// The text with the line about going online changed, put in or taken out.
fn with_network(text: &str, network: Option<Network>) -> String {
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_string).collect();
    // What comes after the first heading in brackets belongs to that.
    let end = lines.iter().position(|line| line.trim_start().starts_with('[')).unwrap_or(lines.len());
    let is_it = |line: &String| line.split_once('=').is_some_and(|(key, _)| key.trim() == "network");
    let at = lines[..end].iter().position(is_it);
    let wanted = network.map(|n| format!("network = \"{}\"", n.name()));
    match (at, wanted) {
        (Some(at), Some(wanted)) => {
            let line = &lines[at];
            let ending = &line[line.trim_end_matches(['\r', '\n']).len()..];
            // No value the setting can have holds a #.
            let comment = line.trim_end().split_once('#').map(|(_, c)| format!("  #{c}")).unwrap_or_default();
            lines[at] = format!("{wanted}{comment}{ending}");
        }
        (Some(at), None) => {
            lines.remove(at);
        }
        (None, Some(wanted)) if text.is_empty() => {
            lines.push(format!("# The settings of tenskit; \"tenskit help config\" explains them.\n{wanted}\n"));
        }
        (None, Some(wanted)) => {
            if end > 0 && !lines[end - 1].ends_with('\n') {
                lines[end - 1].push('\n');
            }
            lines.insert(end, format!("{wanted}\n"));
        }
        (None, None) => {}
    }
    lines.concat()
}

/// Puts a file with this text in the place of the one at `path`, all at once: whoever reads it meanwhile sees the old one
/// or the new one.
fn replace(path: &Path, text: &str) -> io::Result<()> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    // People keep their settings elsewhere, with a link here: the link stays.
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let beside = path.with_extension(format!("toml.{}", std::process::id()));
    let write = || {
        let mut file = fs::File::create_new(&beside)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        if let Ok(old) = fs::metadata(&path) {
            fs::set_permissions(&beside, old.permissions())?;
        }
        fs::rename(&beside, &path)
    };
    let done = write();
    if done.as_ref().is_err_and(|e| e.kind() != io::ErrorKind::AlreadyExists) {
        let _ = fs::remove_file(&beside);
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_file_says() {
        assert_eq!(parse(""), Ok((None, vec![])));
        assert_eq!(parse("# nothing\nnetwork = 'never' # no\n"), Ok((Some(Network::Never), vec![])));
        assert_eq!(parse("netwrok = \"never\"\n"), Ok((None, vec!["netwrok".into()])));
        // Anything that could have been meant as "never" is an error, not "undecided".
        for bad in ["network = never", "network = \"no\"", "network = false", "network = \"Never\"", "network"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(parse("\n\nnetwork = never").unwrap_err().starts_with("line 3: "));
    }

    #[test]
    fn a_change_leaves_the_rest_alone() {
        let ask = Some(Network::Ask);
        let change = |text: &str, to| with_network(text, to);
        assert_eq!(
            change("a = 1\nnetwork='never'   # mine\nb = 2\n", ask),
            "a = 1\nnetwork = \"ask\"  # mine\nb = 2\n"
        );
        assert_eq!(change("network = \"never\"\r\nb = 2\r\n", ask), "network = \"ask\"\r\nb = 2\r\n");
        assert_eq!(change("a = 1", ask), "a = 1\nnetwork = \"ask\"\n");
        // A name under a heading is another setting.
        assert_eq!(change("[x]\nnetwork = 1\n", ask), "network = \"ask\"\n[x]\nnetwork = 1\n");
        assert_eq!(change("a = 1\nnetwork = \"ask\"\n[x]\n", None), "a = 1\n[x]\n");
        assert_eq!(change("a = 1\n", None), "a = 1\n");
        for to in [None, ask, Some(Network::Never), Some(Network::Always)] {
            assert_eq!(parse(&change("", to)).unwrap().0, to);
        }
    }

    #[test]
    fn a_line_that_is_not_recognized_is_left_as_it_is() {
        let folder = std::env::temp_dir().join(format!("tenskit-settings-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("config.toml");
        fs::write(&path, "\"network\" = \"never\"\n").unwrap();
        let mut settings = Settings::read_from(path.clone()).unwrap();
        assert_eq!(settings.network, Some(Network::Never));
        assert!(settings.set_network(Some(Network::Always)).is_err());
        assert_eq!(settings.network, Some(Network::Never));
        assert_eq!(fs::read_to_string(&path).unwrap(), "\"network\" = \"never\"\n");
        fs::remove_dir_all(&folder).unwrap();
    }
}
