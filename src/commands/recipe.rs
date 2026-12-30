//! # `tenskit recipe`
//!
//! Prints the mix of number formats in a GGUF file as a *recipe*: a short text that says which format each kind of
//! tensor has.
//!
//! ```text
//!   default = Q4_K                      every matrix no rule names
//!   attn_v = Q6_K                       a kind of tensor in every layer
//!   ffn_down @ 0-1,14-15 = Q6_K         a kind in some layers
//!   token_embd = Q6_K                   a tensor outside the layers
//!   file_type = Q4_K_M                  what the file calls its mix
//! ```
//!
//! A tensor's *kind* is its name without `blk.N.` in front and `.weight` at the end. The first rule that names a tensor
//! decides. Tensors of one dimension (norms, biases) are left out: they stay in F32 whatever the mix.
//!
//! The form is that of tenspile, which makes GGUF files by recipe.
//!
//! A recipe that is quietly wrong is worse than none, so a tensor that no rule can describe is an error.

use std::collections::BTreeMap;

use crate::cli::RecipeArgs;
use crate::file_types;
use crate::model::{Kind, Model, Tensor, base_name};
use crate::out::{Answer, Out, Trouble};
use crate::select::{join_ranges, number, show_ranges};
use crate::text::clean;
use crate::value::Value;

/// Runs the command.
pub fn run(args: &RecipeArgs) -> Result<Answer, Trouble> {
    let model = Model::look(&args.model, &args.reading, &args.going).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    if model.kind != Kind::Gguf {
        return Err(Trouble::Said(format!("{}: a recipe describes a GGUF file", args.model)));
    }
    let matrices: Vec<&Tensor> = model.tensors.iter().filter(|t| t.shape.len() > 1).collect();
    if let Some(e) = matrices.iter().find_map(|t| t.dtype().err()) {
        return Err(Trouble::Said(format!("{}: {e}, and a recipe cannot ask for it", args.model)));
    }
    let matrices: Vec<(&str, &str)> = matrices.iter().map(|t| (t.name.as_str(), t.type_name())).collect();
    let rules = recipe(&matrices).map_err(|e| Trouble::Said(format!("{}: {e}", args.model)))?;

    let mut out = Out::new(&Default::default());
    let file = clean(&base_name(&model.path)).into_owned();
    out.line(&format!("# The mix of {file}, read by tenskit {}", env!("CARGO_PKG_VERSION")))?;
    if model.keys().any(|(key, _)| key.starts_with("quantize.imatrix.")) {
        let chunks = model.get("quantize.imatrix.chunks_count").and_then(Value::as_u64);
        let chunks = chunks.map(|n| format!(" ({n} chunks)")).unwrap_or_default();
        out.line(&format!("# Made with an importance matrix{chunks}, which a recipe does not hold"))?;
    }
    for rule in rules {
        out.line(&rule)?;
    }
    if let Some(name) = model.get("general.file_type").and_then(Value::as_u64).and_then(file_types::name) {
        out.line(&format!("file_type = {name}"))?;
    }
    out.finish()?;
    Ok(Answer::Yes)
}

/// The layer of a tensor, if it is in one, and its kind.
fn split(name: &str) -> (Option<u64>, &str) {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    match stem.strip_prefix("blk.").and_then(|rest| rest.split_once('.')) {
        Some((layer, kind)) if number(layer).is_some() => (number(layer), kind),
        _ => (None, stem),
    }
}

/// The lines of the recipe for matrices given by name and format.
///
/// # Errors
///
/// A message naming the tensor when a recipe cannot describe one.
fn recipe(matrices: &[(&str, &str)]) -> Result<Vec<String>, String> {
    // The formats of each kind, by layer; and the kinds in the order of the file.
    let mut kinds: Vec<(&str, BTreeMap<Option<u64>, &str>)> = Vec::new();
    let mut places = std::collections::HashMap::new();
    let mut totals: BTreeMap<&str, usize> = BTreeMap::new();
    for &(name, format) in matrices {
        let (layer, kind) = split(name);
        let named = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
        if kind.is_empty() || !kind.chars().all(named) || ["default", "file_type"].contains(&kind) {
            return Err(format!("the tensor {name:?} has a name a recipe cannot hold"));
        }
        if ["I8", "I16", "I32", "I64", "F64"].contains(&format) {
            return Err(format!("the tensor {name:?} is in {format}, which a recipe cannot ask for"));
        }
        let at = *places.entry(kind).or_insert_with(|| {
            kinds.push((kind, BTreeMap::new()));
            kinds.len() - 1
        });
        if kinds[at].1.insert(layer, format).is_some_and(|other| other != format) {
            return Err(format!("two tensors of the kind {kind:?} in one layer have different formats"));
        }
        *totals.entry(format).or_default() += 1;
    }
    let default = most(&totals).ok_or("it has no matrices")?;

    let mut lines = vec![format!("default = {default}")];
    for (kind, formats) in &kinds {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        formats.values().for_each(|format| *counts.entry(format).or_default() += 1);
        // One format of the kind is given by a rule without layers, or by no rule at all if it is the default, which is
        // shortest. A tensor outside the layers can only be named by such a rule, so its format goes first.
        let usual = match formats.get(&None) {
            Some(format) => format,
            None if counts.contains_key(default) => default,
            None => most(&counts).unwrap_or(default),
        };
        for format in counts.keys().filter(|format| **format != usual) {
            let layers: Vec<u64> =
                formats.iter().filter(|(_, f)| *f == format).filter_map(|(layer, _)| *layer).collect();
            lines.push(format!(
                "{kind} @ {} = {format}",
                show_ranges(&join_ranges(layers.into_iter().map(|n| (n, n)).collect()))
            ));
        }
        if usual != default {
            lines.push(format!("{kind} = {usual}"));
        }
    }
    Ok(lines)
}

/// The entry counted most often; the first by name if several are.
fn most<'a>(counts: &BTreeMap<&'a str, usize>) -> Option<&'a str> {
    let largest = counts.values().max()?;
    counts.iter().find(|(_, n)| *n == largest).map(|(format, _)| *format)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The format a recipe gives a tensor, read the way the format's description says.
    fn given<'a>(lines: &'a [String], name: &str) -> &'a str {
        let (layer, kind) = split(name);
        let mut default = "";
        for line in lines {
            let (left, format) = line.split_once(" = ").unwrap();
            if left == "default" {
                default = format;
                continue;
            }
            let (named, layers) = left.split_once(" @ ").map_or((left, None), |(k, l)| (k, Some(l)));
            let within = |list: &str| {
                let ranges = crate::select::ranges(list).unwrap();
                layer.is_some_and(|n| ranges.iter().any(|&(from, to)| from <= n && n <= to))
            };
            if named == kind && layers.is_none_or(within) {
                return format;
            }
        }
        default
    }

    fn check(matrices: &[(&str, &str)]) -> Vec<String> {
        let lines = recipe(matrices).unwrap();
        for (name, format) in matrices {
            assert_eq!(given(&lines, name), *format, "{name} by {lines:#?}");
        }
        lines
    }

    #[test]
    fn a_mix_in_a_few_lines() {
        let layers: Vec<(String, &str)> = (0..16)
            .flat_map(|n| {
                let down = if !(2..14).contains(&n) { "Q6_K" } else { "Q4_K" };
                [("attn_q", "Q4_K"), ("attn_v", "Q6_K"), ("ffn_down", down)]
                    .map(|(kind, format)| (format!("blk.{n}.{kind}.weight"), format))
            })
            .collect();
        let mut matrices = vec![("token_embd.weight", "Q6_K")];
        matrices.extend(layers.iter().map(|(name, format)| (name.as_str(), *format)));
        assert_eq!(
            check(&matrices),
            ["default = Q4_K", "token_embd = Q6_K", "attn_v = Q6_K", "ffn_down @ 0-1,14-15 = Q6_K"]
        );
    }

    #[test]
    fn every_tensor_gets_its_format_back() {
        // A kind both in the layers and outside them, one with three formats, and one without ".weight".
        check(&[
            ("w.weight", "F16"),
            ("blk.0.w.weight", "Q4_K"),
            ("blk.1.w.weight", "Q5_K"),
            ("blk.2.w.weight", "F16"),
            ("blk.0.x", "Q4_K"),
            ("blk.1.x", "Q4_K"),
            ("blk.2.x", "Q8_0"),
            ("blk.10.x", "Q8_0"),
            ("blk.3.exps.0.w.weight", "Q3_K"),
        ]);
    }

    #[test]
    fn what_a_recipe_cannot_hold_is_refused() {
        assert!(recipe(&[]).is_err());
        assert!(recipe(&[("a b.weight", "Q4_K")]).is_err());
        assert!(recipe(&[("default.weight", "Q4_K")]).is_err());
        assert!(recipe(&[("a.weight", "I32")]).is_err());
        assert!(recipe(&[("blk.0.a.weight", "Q4_K"), ("blk.0.a", "Q8_0")]).is_err());
    }
}
