//! # `tenskit info`
//!
//! Says what a model is, in a few lines or in one line for each model.
//!
//! Everything shown is read from the files. What a model does not say is left out, and nothing is guessed from a file's
//! name.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value as Json, json};
use tensmath::dtype::DTypeKind;

use super::JSON_FORMAT;
use super::get::{key_table, templates};
use crate::cli::InfoArgs;
use crate::file_types;
use crate::model::{Kind, Model, base_name, part_paths};
use crate::out::{Answer, Cell, Out, Table, Trouble, warn};
use crate::text::{clean, count, cut, size};
use crate::value::Value;

/// How much of a name or a licence is shown.
const TEXT_WIDTH: usize = 100;

/// Runs the command. A model that cannot be read does not stop the others.
pub fn run(args: &InfoArgs) -> Result<Answer, Trouble> {
    let mut out = Out::new(&args.showing);
    let mut failed = Vec::new();
    let mut models = Vec::new();
    // `info -1 *.gguf` names every part of a split model; those read with their first part are not models of their own.
    let first_parts = |name: &String| part_paths(Path::new(name)).filter(|paths| paths[0] == Path::new(name));
    let later: HashSet<PathBuf> =
        args.models.iter().filter_map(first_parts).flat_map(|p| p.into_iter().skip(1)).collect();
    for name in args.models.iter().filter(|name| args.reading.single || !later.contains(Path::new(name.as_str()))) {
        match Model::look(name, &args.reading, &args.going) {
            Ok(model) => {
                model.show_warnings(args.reading.verbose);
                models.push(model);
            }
            Err(message) => failed.push(message),
        }
    }
    if args.showing.json {
        let models: Vec<Json> = models.iter().map(|m| describe(m, args.metadata)).collect();
        out.json(&json!({"format": JSON_FORMAT, "models": models}))?;
    } else if args.oneline {
        if !models.is_empty() {
            out.table(&overview(&models))?;
        }
    } else {
        for (i, model) in models.iter().enumerate() {
            if i > 0 {
                out.line("")?;
            }
            summary(model, &mut out)?;
            if args.metadata {
                out.line("")?;
                let table = key_table(model, &out);
                out.table(&table)?;
            }
        }
    }
    out.finish()?;
    // The errors come last, so that they are not lost above a long table.
    match failed.pop() {
        None => Ok(Answer::Yes),
        Some(last) => {
            failed.iter().for_each(|message| warn(message));
            Err(Trouble::Said(last))
        }
    }
}

/// One number format of a model.
struct TypeShare<'a> {
    name: &'a str,
    tensors: u64,
    params: u64,
    /// The size of its tensors; `None` if that of one is not known.
    bytes: Option<u64>,
    block: bool,
}

/// The number formats of a model, the one with the most bytes first; with the most values, if not every size is known.
fn types(model: &Model) -> Vec<TypeShare<'_>> {
    let mut places: HashMap<&str, usize> = HashMap::new();
    let mut shares: Vec<TypeShare> = Vec::new();
    for t in &model.tensors {
        let at = *places.entry(t.type_name()).or_insert_with(|| {
            let block = t.number_kind() == Some(DTypeKind::Block);
            shares.push(TypeShare { name: t.type_name(), tensors: 0, params: 0, bytes: Some(0), block });
            shares.len() - 1
        });
        let share = &mut shares[at];
        share.tensors += 1;
        share.params = share.params.saturating_add(t.params);
        share.bytes = share.bytes.zip(t.bytes).map(|(sum, more)| sum.saturating_add(more));
    }
    if shares.iter().all(|share| share.bytes.is_some()) {
        shares.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(b.name)));
    } else {
        shares.sort_by(|a, b| b.params.cmp(&a.params).then(a.name.cmp(b.name)));
    }
    shares
}

/// The average number of bits a weight takes, over the whole model.
fn bits(model: &Model) -> Option<f64> {
    let params = model.params();
    let bytes = model.tensor_bytes().filter(|_| params > 0 && model.packed().is_none())?;
    Some(bytes as f64 * 8.0 / params as f64)
}

/// What a model says about itself, whatever kind of file says it.
#[derive(Default)]
struct Facts {
    name: Option<String>,
    architecture: Option<String>,
    layers: Option<u64>,
    context: Option<u64>,
    vocabulary: Option<u64>,
    tokenizer: Option<String>,
    licence: Option<String>,
    file_type: Option<&'static str>,
    matrix_chunks: Option<u64>,
    matrix: bool,
}

fn facts(model: &Model) -> Facts {
    let text = |key: &str| model.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    let number = |key: &str| model.get(key).and_then(Value::as_u64);
    match model.kind {
        Kind::Gguf => {
            let architecture = text("general.architecture");
            let of_model = |key: &str| number(&format!("{}.{key}", architecture.as_deref()?));
            // UPSTREAM llama.cpp 6a1e889f728c gguf-py/gguf/constants.py for the general.* and tokenizer.* keys, and
            // tools/quantize/quantize.cpp for quantize.imatrix.*
            Facts {
                name: text("general.name"),
                layers: of_model("block_count"),
                context: of_model("context_length"),
                vocabulary: model.get("tokenizer.ggml.tokens").and_then(Value::len).map(|n| n as u64),
                tokenizer: text("tokenizer.ggml.model"),
                licence: text("general.license"),
                file_type: number("general.file_type").and_then(file_types::name),
                matrix_chunks: number("quantize.imatrix.chunks_count"),
                matrix: model.keys().any(|(key, _)| key.starts_with("quantize.imatrix.")),
                architecture,
            }
        }
        Kind::Directory => {
            // A model that also takes pictures or sound keeps its language model's settings in text_config.
            let setting = |key: &str| number(key).or_else(|| number(&format!("text_config.{key}")));
            let class = model.get("architectures").and_then(Value::items).and_then(|items| items.into_iter().next());
            Facts {
                name: Some(base_name(&model.path.canonicalize().unwrap_or_else(|_| model.path.clone()))),
                architecture: class.or_else(|| text("model_type")),
                layers: setting("num_hidden_layers"),
                context: setting("max_position_embeddings"),
                vocabulary: setting("vocab_size"),
                ..Facts::default()
            }
        }
        // A safetensors file says nothing about the model, but may name it in its free text.
        Kind::Safetensors => Facts {
            name: text("modelspec.title").or_else(|| text("ss_output_name")),
            architecture: text("modelspec.architecture"),
            licence: text("modelspec.license"),
            ..Facts::default()
        },
    }
}

/// The summary: a label and its value on each line.
fn summary(model: &Model, out: &mut Out) -> Result<(), Trouble> {
    let facts = facts(model);
    let bytes = |n: u64| if out.human { size(n) } else { format!("{n} bytes") };
    let mut lines: Vec<(&str, String)> = Vec::new();

    let files = match model.files.len() {
        1 => String::new(),
        n => format!(" in {n} files"),
    };
    let place = clean(&model.path.to_string_lossy()).into_owned();
    lines.push(("File", format!("{place} ({}{files}, {})", bytes(model.file_bytes), model.format_name())));
    if let Some(name) = facts.name.filter(|_| model.kind != Kind::Directory) {
        lines.push(("Name", cut(&clean(&name), TEXT_WIDTH)));
    }
    let mut architecture: Vec<String> = Vec::new();
    architecture.extend(facts.architecture.map(|a| cut(&clean(&a), TEXT_WIDTH)));
    architecture.extend(facts.layers.map(|n| format!("{n} layers")));
    architecture.extend(facts.context.map(|n| format!("context {n}")));
    if !architecture.is_empty() {
        lines.push(("Architecture", architecture.join(", ")));
    }
    let params = model.params();
    let shown = if out.human { count(params) } else { params.to_string() };
    let tensors = model.tensors.len();
    match model.packed() {
        // Several weights share one stored value, and only the packing method can say how many.
        Some(method) => {
            lines.push(("Tensors", format!("{tensors}, holding {shown} stored values (not the number of weights)")));
            lines.push(("Packed with", clean(&method).into_owned()));
        }
        None => lines.push(("Parameters", format!("{shown} in {tensors} tensors"))),
    }
    let total = model.tensor_bytes();
    let share = |t: &TypeShare| match t.bytes.zip(total) {
        Some((bytes, total)) => format!("{} {}", clean(t.name), percent(bytes, total)),
        None => format!("{} in {} tensors", clean(t.name), t.tensors),
    };
    let types: Vec<String> = types(model).iter().map(share).collect();
    if !types.is_empty() {
        let bits = bits(model).map(|b| format!("; {b:.2} bits per weight")).unwrap_or_default();
        lines.push(("Types", format!("{}{bits}", types.join(", "))));
    }
    if let Some(name) = facts.file_type {
        lines.push(("File type", format!("{name}, as the file says")));
    }
    match (facts.tokenizer, facts.vocabulary) {
        (Some(kind), Some(n)) => lines.push(("Tokenizer", format!("{}, {n} tokens", clean(&kind)))),
        (Some(kind), None) => lines.push(("Tokenizer", clean(&kind).into_owned())),
        (None, Some(n)) => lines.push(("Vocabulary", format!("{n} tokens"))),
        (None, None) => {}
    }
    match templates(model) {
        Ok(templates) => {
            let shown: Vec<String> = templates
                .iter()
                .map(|(name, text)| {
                    let tools = if text.contains("tool") { ", mentions tools" } else { "" };
                    format!("{} ({}{tools})", clean(name), bytes(text.len() as u64))
                })
                .collect();
            if !shown.is_empty() {
                lines.push(("Chat template", shown.join(", ")));
            }
        }
        Err(message) => warn(&format!("warning: {message}")),
    }
    if let Some(licence) = facts.licence {
        lines.push(("Licence", cut(&clean(&licence), TEXT_WIDTH)));
    }
    if facts.matrix {
        let chunks = facts.matrix_chunks.map(|n| format!(", {n} chunks")).unwrap_or_default();
        lines.push(("Made with", format!("an importance matrix{chunks}")));
    }

    let width = lines.iter().map(|(label, _)| label.len()).max().unwrap_or(0);
    for (label, value) in lines {
        if out.table {
            let gap = " ".repeat(width - label.len() + 2);
            out.line(&format!("{}{gap}{value}", out.strong(label)))?;
        } else {
            out.line(&format!("{label}\t{value}"))?;
        }
    }
    Ok(())
}

/// A share in whole per cent, never rounded to none or all of it when it is not.
fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        return "0%".into();
    }
    let share = part as f64 * 100.0 / whole as f64;
    if part > 0 && share < 0.5 {
        "<1%".into()
    } else if part < whole && share >= 99.5 {
        ">99%".into()
    } else {
        format!("{share:.0}%")
    }
}

/// The table of `--oneline`.
fn overview(models: &[Model]) -> Table {
    let or_dash = |text: Option<String>| Cell::Text(text.map_or("-".into(), |t| cut(&clean(&t), 40)));
    let rows = models.iter().map(|model| {
        let facts = facts(model);
        let main = types(model).first().map(|t| t.name.to_string());
        vec![
            Cell::Text(clean(&model.path.to_string_lossy()).into_owned()),
            or_dash(facts.architecture),
            Cell::Count(model.params()),
            or_dash(facts.file_type.map(str::to_string).or(model.packed()).or(main)),
            Cell::Number(bits(model).map_or("-".into(), |b| format!("{b:.2}"))),
            Cell::Size(model.file_bytes),
        ]
    });
    Table { head: vec!["MODEL", "ARCHITECTURE", "PARAMS", "TYPE", "BITS", "SIZE"], rows: rows.collect() }
}

/// One model for `--json`.
fn describe(model: &Model, metadata: bool) -> Json {
    let facts = facts(model);
    let types: Vec<Json> = types(model)
        .iter()
        .map(|t| {
            json!({"type": t.name, "tensors": t.tensors, "params": t.params, "bytes": t.bytes, "quantized": t.block})
        })
        .collect();
    let templates: Vec<String> = templates(model).unwrap_or_default().into_iter().map(|(name, _)| name).collect();
    let mut value = json!({
        "path": model.path.to_string_lossy(),
        "kind": match model.kind {
            Kind::Gguf => "gguf",
            Kind::Safetensors => "safetensors",
            Kind::Directory => "directory",
        },
        "version": model.version,
        "files": model.files.iter().map(|p| base_name(p)).collect::<Vec<_>>(),
        "file_bytes": model.file_bytes,
        "name": facts.name,
        "architecture": facts.architecture,
        "layers": facts.layers,
        "context_length": facts.context,
        "tokenizer": facts.tokenizer,
        "vocabulary": facts.vocabulary,
        "tensors": model.tensors.len(),
        "params": model.params(),
        "tensor_bytes": model.tensor_bytes(),
        "bits_per_weight": bits(model),
        "types": types,
        "file_type": facts.file_type,
        "packed_with": model.packed(),
        "importance_matrix": facts.matrix,
        "chat_templates": templates,
        "license": facts.licence,
        "warnings": model.warnings,
    });
    if metadata {
        let keys: Map<String, Json> = model.keys().map(|(k, v)| (k.to_string(), v.json())).collect();
        value["metadata"] = Json::Object(keys);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_are_not_rounded_away() {
        assert_eq!(percent(1, 1_000_000), "<1%");
        assert_eq!(percent(999_999, 1_000_000), ">99%");
        assert_eq!(percent(5, 5), "100%");
        assert_eq!(percent(1, 3), "33%");
        assert_eq!(percent(0, 0), "0%");
    }
}
