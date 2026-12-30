//! # `tenskit config`
//!
//! Shows and changes the settings (`crate::settings`), in the manner of `git config`: a name shows a setting, a name and a
//! value change it, and nothing is printed when that is done.

use serde_json::json;

use super::JSON_FORMAT;
use crate::cli::{ConfigArgs, Setting};
use crate::out::{Answer, Cell, Out, Table, Trouble, warn};
use crate::settings::{Network, Settings};
use crate::text::clean;

/// Runs the command.
pub fn run(args: &ConfigArgs) -> Result<Answer, Trouble> {
    let mut settings = Settings::read().map_err(Trouble::Said)?;
    for name in &settings.unknown {
        warn(&format!("warning: {}: there is no setting {}", settings.path.display(), clean(name)));
    }
    if args.unset || args.value.is_some() {
        settings.set_network(args.value).map_err(Trouble::Said)?;
        return Ok(Answer::Yes);
    }
    let network = settings.network.map(Network::name);
    let mut out = Out::new(&args.showing());
    if args.json {
        out.json(&json!({
            "format": JSON_FORMAT,
            "file": settings.path.to_string_lossy(),
            "settings": {"network": network},
        }))?;
    } else {
        match (args.setting, network) {
            (Some(Setting::Network), Some(value)) => out.line(value)?,
            (Some(Setting::Network), None) => {
                warn("network is not set: nothing has been decided about going online");
                return Ok(Answer::No);
            }
            (None, value) => out.table(&Table {
                head: vec!["SETTING", "VALUE", "FILE"],
                rows: vec![vec![
                    Cell::Text("network".into()),
                    Cell::Text(value.unwrap_or("-").into()),
                    Cell::Text(clean(&settings.path.to_string_lossy()).into_owned()),
                ]],
            })?,
        }
    }
    out.finish()?;
    Ok(Answer::Yes)
}
