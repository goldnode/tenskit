//! # Folding repeated layers
//!
//! A model repeats the same tensors in every layer, so a plain listing is hundreds of lines that say little. Folding
//! writes those that differ only in a number as one line:
//!
//! ```text
//!   blk.0.attn_q.weight   Q4_K  2048x2048
//!   blk.1.attn_q.weight   Q4_K  2048x2048   ->   blk.{0-2}.attn_q.weight  Q4_K  2048x2048  (3 tensors)
//!   blk.2.attn_q.weight   Q4_K  2048x2048
//! ```
//!
//! Layers that are not next to each other are listed, `{0-3,7}`, so a folded line says exactly which tensors there are. A
//! name with two numbers, such as an expert in a layer, is folded over both.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::select::number;

/// One part of a name between dots.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Part {
    Text(String),
    /// Numbers, as ranges in ascending order.
    Numbers(Vec<(u64, u64)>),
}

/// A line of a folded listing: the tensors it stands for, first to last.
#[derive(Debug, PartialEq, Eq)]
pub struct Folded {
    /// The name, with the numbers written as `{0-15}` or `{0-3,7}`.
    pub name: String,
    /// Where its tensors are in the list that was folded, in ascending order. There is at least one.
    pub members: Vec<usize>,
}

struct Line {
    parts: Vec<Part>,
    members: Vec<usize>,
}

/// Folds a list of names. `alike` gives, for the place of a name in the list, everything else a line shows: only
/// tensors for which it is equal are folded together. A line stands where the first of its tensors stood.
pub fn fold<K: std::hash::Hash + Eq>(names: &[&str], alike: impl Fn(usize) -> K) -> Vec<Folded> {
    let part = |part: &str| number(part).map_or_else(|| Part::Text(part.into()), |n| Part::Numbers(vec![(n, n)]));
    let mut lines: Vec<Line> = names
        .iter()
        .enumerate()
        .map(|(at, name)| Line { parts: name.split('.').map(part).collect(), members: vec![at] })
        .collect();
    let longest = lines.iter().map(|line| line.parts.len()).max().unwrap_or(0);
    // The last number first: the experts of each layer become one line, and then the layers can be alike.
    for at in (0..longest).rev() {
        lines = fold_part(lines, at, &alike);
    }
    let mut lines: Vec<Folded> = lines
        .into_iter()
        .map(|mut line| {
            line.members.sort_unstable();
            let parts: Vec<String> = line.parts.into_iter().map(show).collect();
            Folded { name: parts.join("."), members: line.members }
        })
        .collect();
    lines.sort_by_key(|line| line.members[0]);
    lines
}

fn show(part: Part) -> String {
    match part {
        Part::Text(text) => text,
        Part::Numbers(ranges) => match ranges.as_slice() {
            [(from, to)] if from == to => from.to_string(),
            many => format!("{{{}}}", crate::select::show_ranges(many)),
        },
    }
}

/// Folds the lines that differ only in the number at one place of the name.
fn fold_part<K: std::hash::Hash + Eq>(lines: Vec<Line>, at: usize, alike: &impl Fn(usize) -> K) -> Vec<Line> {
    let mut done: Vec<Line> = Vec::new();
    // Where in `done` the line is that others like it are folded into.
    let mut places: HashMap<(Vec<Part>, K), usize> = HashMap::new();
    for line in lines {
        let Some(Part::Numbers(numbers)) = line.parts.get(at) else {
            done.push(line);
            continue;
        };
        let mut others = line.parts.clone();
        others.remove(at);
        match places.entry((others, alike(line.members[0]))) {
            Entry::Vacant(place) => {
                place.insert(done.len());
                done.push(line);
            }
            Entry::Occupied(place) => {
                let into = &mut done[*place.get()];
                if let Part::Numbers(all) = &mut into.parts[at] {
                    all.extend(numbers);
                }
                into.members.extend(line.members);
            }
        }
    }
    for &place in places.values() {
        if let Part::Numbers(ranges) = &mut done[place].parts[at] {
            *ranges = crate::select::join_ranges(std::mem::take(ranges));
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<(String, u64)> {
        fold(list, |_| ()).into_iter().map(|f| (f.name, f.members.len() as u64)).collect()
    }

    #[test]
    fn layers_become_one_line_where_the_first_stood() {
        let list = ["embd", "blk.0.a", "blk.0.b", "blk.1.a", "blk.1.b", "blk.2.a", "blk.10.a", "out"];
        let want = [("embd", 1), ("blk.{0-2,10}.a", 4), ("blk.{0-1}.b", 2), ("out", 1)];
        assert_eq!(names(&list), want.map(|(n, c)| (n.to_string(), c)));
    }

    #[test]
    fn experts_are_folded_within_layers() {
        let list: Vec<String> = (0..3).flat_map(|l| (0..4).map(move |e| format!("layers.{l}.experts.{e}.w"))).collect();
        let list: Vec<&str> = list.iter().map(String::as_str).collect();
        assert_eq!(names(&list), [("layers.{0-2}.experts.{0-3}.w".to_string(), 12)]);
        // One expert fewer in the last layer: that layer is a line of its own.
        assert_eq!(
            names(&list[..11]),
            [("layers.{0-1}.experts.{0-3}.w".to_string(), 8), ("layers.2.experts.{0-2}.w".to_string(), 3)]
        );
    }

    #[test]
    fn only_lines_alike_are_folded() {
        let types = ["Q6_K", "Q4_K", "Q4_K"];
        let folded = fold(&["blk.0.w", "blk.1.w", "blk.2.w"], |i| types[i]);
        let got: Vec<&str> = folded.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(got, ["blk.0.w", "blk.{1-2}.w"]);
    }

    #[test]
    fn the_largest_number_does_not_overflow() {
        let largest = format!("a.{}", u64::MAX);
        assert_eq!(names(&["a.0", &largest]), [(format!("a.{{0,{}}}", u64::MAX), 2)]);
    }
}
