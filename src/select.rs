//! # Choosing tensors
//!
//! Which tensors a command works on: by name, by layer and by number format.
//!
//! A pattern is a shell pattern matched to the whole name, with one addition: `{0-15}` matches a number in that range.
//! Folded listings write repeated layers that way (`blk.{0-15}.attn_q.weight`), so a name copied from one is a
//! pattern for the tensors it stands for.

use regex::Regex;

use crate::cli::Selecting;
use crate::model::Tensor;
use crate::text::clean;

/// The largest range a pattern may hold: far above any real number of layers or experts, and small enough that the
/// expression made from it stays small.
const MAX_RANGE: u64 = 10_000;

/// Which tensors to take.
#[derive(Debug, Default)]
pub struct Selector {
    names: Vec<Regex>,
    types: Vec<Regex>,
    blocks: Option<Vec<(u64, u64)>>,
}

impl Selector {
    /// The choice the options make.
    ///
    /// # Errors
    ///
    /// A message for the person when a pattern or a list of layers cannot be understood.
    pub fn new(patterns: &[String], options: &Selecting) -> Result<Selector, String> {
        let name = |p: &String| {
            if options.regex {
                Regex::new(p).map_err(|e| format!("the regular expression {p:?}: {e}"))
            } else {
                shell_pattern(p, false)
            }
        };
        Ok(Selector {
            names: patterns.iter().map(name).collect::<Result<_, _>>()?,
            types: options.types.iter().map(|p| shell_pattern(p, true)).collect::<Result<_, _>>()?,
            blocks: options.blocks.as_deref().map(ranges).transpose()?,
        })
    }

    /// Whether the tensor is one of those chosen.
    pub fn takes(&self, tensor: &Tensor) -> bool {
        let any = |list: &[Regex], text: &str| list.is_empty() || list.iter().any(|r| r.is_match(text));
        any(&self.names, &tensor.name)
            && any(&self.types, tensor.type_name())
            && self.blocks.as_ref().is_none_or(|ranges| {
                block(&tensor.name).is_some_and(|b| ranges.iter().any(|&(from, to)| from <= b && b <= to))
            })
    }
}

/// The layer a tensor belongs to: the first part of its name that is a number (`blk.7.attn_q.weight`,
/// `model.layers.7.self_attn.q_proj.weight`).
pub fn block(name: &str) -> Option<u64> {
    name.split('.').find_map(number)
}

/// A part of a name that is a number, written as numbers are: `7`, and not `07` or `+7`.
pub fn number(part: &str) -> Option<u64> {
    let plain = part.bytes().all(|b| b.is_ascii_digit()) && (part == "0" || !part.starts_with('0'));
    if plain { part.parse().ok() } else { None }
}

/// A list of numbers and ranges, such as `0-3,31`.
///
/// # Errors
///
/// A message when it is not one.
pub fn ranges(list: &str) -> Result<Vec<(u64, u64)>, String> {
    list.split(',')
        .map(|part| range(part.trim()))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{list:?} is not a list of layers; write numbers and ranges, such as 0-3,31"))
}

fn range(part: &str) -> Option<(u64, u64)> {
    let (from, to) = part.split_once('-').unwrap_or((part, part));
    let (from, to) = (number(from)?, number(to)?);
    (from <= to).then_some((from, to))
}

/// Ranges in ascending order, those that touch joined into one.
pub fn join_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (from, to) in ranges {
        match joined.last_mut() {
            Some((_, end)) if from <= end.saturating_add(1) => *end = to.max(*end),
            _ => joined.push((from, to)),
        }
    }
    joined
}

/// Ranges as they are written on the command line: `0-3,7`.
pub fn show_ranges(ranges: &[(u64, u64)]) -> String {
    let one = |&(from, to): &(u64, u64)| if from == to { from.to_string() } else { format!("{from}-{to}") };
    ranges.iter().map(one).collect::<Vec<_>>().join(",")
}

/// The end of a message that there is no such name: a few of those that hold `word`, or nothing.
pub fn near<'a>(names: impl Iterator<Item = &'a str>, word: &str) -> String {
    const SHOWN: usize = 3;
    let word = word.to_lowercase();
    if word.is_empty() || is_pattern(&word) {
        return String::new();
    }
    let near: Vec<&str> = names.filter(|name| name.to_lowercase().contains(&word)).take(SHOWN).collect();
    if near.is_empty() { String::new() } else { format!("; there is {}", clean(&near.join(", "))) }
}

/// True if a name on the command line is a pattern rather than a plain name.
pub fn is_pattern(text: &str) -> bool {
    text.contains(['*', '?', '[', '{'])
}

/// A shell pattern as a regular expression for the whole text.
///
/// # Errors
///
/// A message when a bracket is not closed, or a range is too large.
pub fn shell_pattern(pattern: &str, any_case: bool) -> Result<Regex, String> {
    let bad = |why: &str| format!("the pattern {pattern:?}: {why}");
    let mut out = String::from(if any_case { "(?is)^" } else { "(?s)^" });
    let mut rest = pattern.chars();
    while let Some(c) = rest.next() {
        match c {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '\\' => out.push_str(&regex::escape(&rest.next().unwrap_or('\\').to_string())),
            '[' => {
                let (set, after) = rest.as_str().split_once(']').ok_or_else(|| bad("a [ without its ]"))?;
                let (not, set) = match set.strip_prefix(['!', '^']) {
                    Some(set) => ("^", set),
                    None => ("", set),
                };
                // Within a set only the range sign keeps its meaning.
                let inner: String =
                    set.chars().map(|c| if c == '-' { "-".into() } else { regex::escape(&c.to_string()) }).collect();
                out.push_str(&format!("[{not}{inner}]"));
                rest = after.chars();
            }
            '{' => {
                let (list, after) = rest.as_str().split_once('}').ok_or_else(|| bad("a { without its }"))?;
                let mut choices = Vec::new();
                for part in list.split(',') {
                    match range(part) {
                        Some((from, to)) if to - from >= MAX_RANGE => return Err(bad("the range is too large")),
                        Some((from, to)) => choices.extend((from..=to).map(|n| n.to_string())),
                        None => choices.push(regex::escape(part)),
                    }
                }
                out.push_str(&format!("(?:{})", choices.join("|")));
                rest = after.chars();
            }
            c => out.push_str(&regex::escape(&c.to_string())),
        }
    }
    out.push('$');
    Regex::new(&out).map_err(|_| bad("it cannot be understood"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(pattern: &str, text: &str) -> bool {
        shell_pattern(pattern, false).unwrap().is_match(text)
    }

    #[test]
    fn shell_patterns() {
        assert!(matches("blk.*.attn_q.weight", "blk.12.attn_q.weight"));
        assert!(!matches("blk.*.attn_q", "blk.12.attn_q.weight"), "the whole name must match");
        assert!(!matches("blk.1", "blkx1"), "a dot is a dot");
        assert!(matches("blk.?.x", "blk.3.x") && !matches("blk.?.x", "blk.13.x"));
        assert!(matches("a[0-3]", "a2") && !matches("a[!0-3]", "a2") && matches("a[!0-3]", "a9"));
        assert!(matches("blk.{0-15}.x", "blk.15.x") && !matches("blk.{0-15}.x", "blk.16.x"));
        assert!(matches("{token_embd,output}.weight", "output.weight"));
        assert!(matches("a\\*b", "a*b") && !matches("a\\*b", "axb"));
        assert!(shell_pattern("a[b", false).is_err() && shell_pattern("a{b", false).is_err());
        assert!(shell_pattern("{0-99999999}", false).is_err());
        assert!(shell_pattern("q4*", true).unwrap().is_match("Q4_K"));
    }

    #[test]
    fn layers() {
        assert_eq!(block("blk.7.attn_q.weight"), Some(7));
        assert_eq!(block("model.layers.31.mlp.experts.5.w"), Some(31));
        assert_eq!(block("token_embd.weight"), None);
        assert_eq!(block("x.07.y"), None);
        assert_eq!(ranges("0-3, 31"), Ok(vec![(0, 3), (31, 31)]));
        assert!(ranges("3-1").is_err() && ranges("").is_err() && ranges("a").is_err());
    }
}
