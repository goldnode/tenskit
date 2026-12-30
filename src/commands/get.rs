//! # `tenskit get`
//!
//! Prints metadata: every key, chosen keys, or the chat template.
//!
//! A *chat template* is the text that says how a conversation is written out for a model. Each kind of model keeps it
//! somewhere else, so it has an option of its own ([`templates`]).

use std::path::Path;

use serde_json::{Map, Value as Json, json};
use tensformats::hf_dir::{MAX_CONFIG_BYTES, read_json};

use super::JSON_FORMAT;
use crate::cli::GetArgs;
use crate::model::{Kind, Model};
use crate::out::{Answer, Cell, Out, Table, Trouble, warn};
use crate::select::{is_pattern, near, shell_pattern};
use crate::text::{clean, cut, visible};
use crate::value::Value;

/// How much of a value a listing on a terminal shows.
const VALUE_WIDTH: usize = 80;

/// Runs the command.
pub fn run(args: &GetArgs) -> Result<Answer, Trouble> {
    let model = Model::look(&args.model, &args.reading, &args.going).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    let mut out = Out::new(&args.showing);
    let answer = if let Some(name) = &args.chat_template {
        template(&model, name, args, &mut out)?
    } else if args.keys.is_empty() {
        list(&model, args, &mut out)?
    } else {
        values(&model, args, &mut out)?
    };
    out.finish()?;
    Ok(answer)
}

fn list(model: &Model, args: &GetArgs, out: &mut Out) -> Result<Answer, Trouble> {
    if args.showing.json {
        document(model, model.keys().collect(), out)?;
    } else {
        let table = key_table(model, out);
        out.table(&table)?;
    }
    if model.keys().next().is_none() {
        warn(&format!("{}: it has no metadata", args.model));
        return Ok(Answer::No);
    }
    Ok(Answer::Yes)
}

/// Every key with its type and value on one line, for `get` and `info -m`.
pub fn key_table(model: &Model, out: &Out) -> Table {
    let line = |value: Value| if out.table { cut(&value.line(), VALUE_WIDTH) } else { value.line() };
    let rows = model.keys().map(|(key, value)| {
        vec![Cell::Text(clean(key).into_owned()), Cell::Text(value.type_name()), Cell::Text(line(value))]
    });
    Table { head: vec!["KEY", "TYPE", "VALUE"], rows: rows.collect() }
}

fn document(model: &Model, keys: Vec<(&str, Value)>, out: &mut Out) -> Result<(), Trouble> {
    let metadata: Map<String, Json> = keys.into_iter().map(|(k, v)| (k.to_string(), v.json())).collect();
    out.json(&json!({"format": JSON_FORMAT, "model": model.path.to_string_lossy(), "metadata": metadata}))
}

fn values(model: &Model, args: &GetArgs, out: &mut Out) -> Result<Answer, Trouble> {
    let mut found: Vec<(&str, Value)> = Vec::new();
    let mut answer = Answer::Yes;
    for wanted in &args.keys {
        // A key that is written exactly so comes first, even if it could be read as a pattern.
        if let Some((key, value)) = model.keys().find(|(key, _)| key == wanted) {
            found.push((key, value));
            continue;
        }
        let before = found.len();
        if is_pattern(wanted) {
            let pattern = shell_pattern(wanted, false).map_err(Trouble::Said)?;
            found.extend(model.keys().filter(|(key, _)| pattern.is_match(key)));
        }
        if found.len() == before {
            answer = Answer::No;
            warn(&format!("{}: no key {wanted}{}", args.model, suggestion(model, wanted)));
        }
    }
    if args.showing.json {
        document(model, found, out)?;
        return Ok(answer);
    }
    // One key by its name: the value alone. Otherwise each line says which key it is.
    if let ([wanted], [(key, value)]) = (args.keys.as_slice(), found.as_slice())
        && wanted == key
    {
        match (value.as_str(), value.items()) {
            (Some(text), _) => write_text(text, args.raw, true, out)?,
            (None, Some(items)) => {
                for item in items {
                    out.line(&item)?;
                }
            }
            (None, None) => out.line(&value.line())?,
        }
        return Ok(answer);
    }
    for (key, value) in found {
        out.line(&format!("{}\t{}", clean(key), value.line()))?;
    }
    Ok(answer)
}

/// Keys that hold the last word of the one asked for, for a mistyped or shortened key.
fn suggestion(model: &Model, wanted: &str) -> String {
    near(model.keys().map(|(key, _)| key), wanted.rsplit('.').next().unwrap_or(wanted))
}

/// Writes one text value. On a terminal, control characters are shown and not obeyed.
fn write_text(text: &str, raw: bool, end_line: bool, out: &mut Out) -> Result<(), Trouble> {
    if raw {
        return out.text(text);
    }
    if out.terminal {
        out.text(&visible(text))?
    } else {
        out.text(text)?
    }
    if end_line || (out.terminal && !text.ends_with('\n')) {
        out.text("\n")?;
    }
    Ok(())
}

fn template(model: &Model, name: &str, args: &GetArgs, out: &mut Out) -> Result<Answer, Trouble> {
    let mut templates = templates(model).map_err(Trouble::Said)?;
    let Some(at) = templates.iter().position(|(n, _)| n == name) else {
        let message = if templates.is_empty() {
            format!("{}: it has no chat template", args.model)
        } else {
            let names: Vec<&str> = templates.iter().map(|(n, _)| n.as_str()).collect();
            format!("{}: no chat template named {name}; there is {}", args.model, clean(&names.join(", ")))
        };
        warn(&message);
        return Ok(Answer::No);
    };
    let (name, text) = templates.swap_remove(at);
    if args.showing.json {
        let path = model.path.to_string_lossy();
        out.json(&json!({"format": JSON_FORMAT, "model": path, "name": name, "chat_template": text}))?;
    } else {
        // DECISION: no line break is added in a pipe or a file. A template is copied to be put into another model, and
        // one more line break at its end would change what that model reads.
        write_text(&text, args.raw, false, out)?;
    }
    Ok(Answer::Yes)
}

/// The model's chat templates, each with its name; the usual one is `default`.
///
/// # Errors
///
/// A message when a file of the model directory cannot be read.
pub fn templates(model: &Model) -> Result<Vec<(String, String)>, String> {
    if model.kind == Kind::Directory {
        return directory_templates(&model.path);
    }
    // UPSTREAM llama.cpp 6a1e889f728c gguf-py/gguf/constants.py: CHAT_TEMPLATE and CHAT_TEMPLATE_N
    const KEY: &str = "tokenizer.chat_template";
    Ok(model
        .keys()
        .filter_map(|(key, value)| {
            let name = match key.strip_prefix(KEY)? {
                "" => "default",
                rest => rest.strip_prefix('.')?,
            };
            Some((name.to_string(), value.as_str()?.to_string()))
        })
        .collect())
}

/// The templates of a model directory: those in files of their own, and only when there are none those written in
/// `tokenizer_config.json`, as transformers chooses them.
// UPSTREAM transformers a46090524300 src/transformers/tokenization_utils_base.py `_from_pretrained`, and utils/hub.py for
// the names CHAT_TEMPLATE_FILE and CHAT_TEMPLATE_DIR
fn directory_templates(root: &Path) -> Result<Vec<(String, String)>, String> {
    let read = |path: &Path| -> Result<String, String> {
        let size = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        if size > MAX_CONFIG_BYTES {
            return Err(format!("{}: too large for a chat template", path.display()));
        }
        std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let mut found = Vec::new();
    let usual = root.join("chat_template.jinja");
    if usual.is_file() {
        found.push(("default".to_string(), read(&usual)?));
    }
    let mut more: Vec<_> = std::fs::read_dir(root.join("additional_chat_templates"))
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "jinja") && path.is_file())
        .collect();
    more.sort();
    for path in more {
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        found.push((name, read(&path)?));
    }
    let config = root.join("tokenizer_config.json");
    if found.is_empty() && config.is_file() {
        let config = read_json(&config, MAX_CONFIG_BYTES).map_err(|e| e.to_string())?;
        match &config["chat_template"] {
            Json::String(text) => found.push(("default".into(), text.clone())),
            // Several templates: a list of objects, each with a name and a template.
            Json::Array(list) => found.extend(list.iter().filter_map(|entry| {
                Some((entry["name"].as_str()?.to_string(), entry["template"].as_str()?.to_string()))
            })),
            _ => {}
        }
    }
    Ok(found)
}
