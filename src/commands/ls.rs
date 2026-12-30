//! # `tenskit ls`
//!
//! Lists a model's tensors.

use std::cmp::Ordering;

use serde_json::json;

use super::JSON_FORMAT;
use crate::cli::{Column, LsArgs, SortKey};
use crate::fold::fold;
use crate::model::{Model, Tensor};
use crate::out::{Answer, Cell, Out, Table, Trouble, warn};
use crate::select::{Selector, number};
use crate::text::clean;

/// Runs the command.
pub fn run(args: &LsArgs) -> Result<Answer, Trouble> {
    let selector = Selector::new(&args.patterns, &args.selecting).map_err(Trouble::Said)?;
    if args.fold && args.columns.contains(&Column::Offset) {
        return Err(Trouble::Said("--fold and the column offset: every layer has its own offset".into()));
    }
    let model = Model::look(&args.model, &args.reading, &args.going).map_err(Trouble::Said)?;
    model.show_warnings(args.reading.verbose);
    let mut tensors: Vec<&Tensor> = model.tensors.iter().filter(|t| selector.takes(t)).collect();
    if let Some(key) = args.sort {
        tensors.sort_by(|a, b| compare(key, a, b));
    }
    if args.reverse {
        tensors.reverse();
    }
    let mut out = Out::new(&args.showing);
    if args.showing.json {
        let tensors: Vec<_> = tensors.iter().map(|t| describe(&model, t)).collect();
        out.json(&json!({"format": JSON_FORMAT, "model": model.path.to_string_lossy(), "tensors": tensors}))?;
    } else {
        out.table(&table(&model, &tensors, args))?;
        if args.total {
            let (count, params, bytes) = tensors.iter().fold((0u64, 0u64, Some(0u64)), |(n, p, b), t| {
                (n + 1, p.saturating_add(t.params), b.zip(t.bytes).map(|(b, more)| b.saturating_add(more)))
            });
            let total = Table {
                head: vec!["TOTAL", "TENSORS", "PARAMS", "SIZE"],
                rows: vec![vec![
                    Cell::Text("total".into()),
                    Cell::Number(count.to_string()),
                    Cell::Count(params),
                    size_cell(bytes),
                ]],
            };
            if out.table {
                out.line("")?;
            }
            out.table(&total)?;
        }
    }
    out.finish()?;
    if tensors.is_empty() {
        warn(&format!("{}: no tensor matches", args.model));
        return Ok(Answer::No);
    }
    Ok(Answer::Yes)
}

/// One tensor for `--json`.
fn describe(model: &Model, t: &Tensor) -> serde_json::Value {
    json!({
        "name": t.name,
        "type": t.type_name(),
        "shape": t.shape,
        "params": t.params,
        "bytes": t.bytes,
        "offset": t.offset,
        "file": model.file_name(t),
    })
}

fn table(model: &Model, tensors: &[&Tensor], args: &LsArgs) -> Table {
    let split = model.files.len() > 1;
    let columns = if !args.columns.is_empty() {
        args.columns.clone()
    } else if args.long {
        use Column::*;
        let mut columns = vec![Name, Type, Shape, Size, Params, Bits];
        // Folded lines stand for tensors in many places, so there is no offset to show.
        columns.extend((!args.fold).then_some(Offset));
        columns.extend(split.then_some(File));
        columns
    } else {
        vec![Column::Name, Column::Type, Column::Shape, Column::Size]
    };
    let cell = |column: Column, name: &str, t: &Tensor| match column {
        Column::Name => Cell::Text(clean(name).into_owned()),
        Column::Type => Cell::Text(clean(t.type_name()).into_owned()),
        Column::Shape => Cell::Text(t.shape_text()),
        Column::Size => size_cell(t.bytes),
        Column::Params => Cell::Count(t.params),
        Column::Bits => Cell::Number(t.bits().map_or("-".into(), |b| format!("{b:.2}"))),
        Column::Offset => Cell::Number(t.offset.to_string()),
        Column::File => Cell::Text(clean(&model.file_name(t)).into_owned()),
    };
    let mut head: Vec<&str> = columns.iter().map(|c| heading(*c)).collect();
    let rows = if args.fold {
        head.push("COUNT");
        let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
        // Tensors are folded when they are alike in every column shown, the name aside.
        let file = columns.contains(&Column::File);
        let alike = |i: usize| {
            let t = tensors[i];
            (t.type_name(), t.shape.clone(), t.bytes, file.then_some(t.file))
        };
        fold(&names, alike)
            .into_iter()
            .map(|line| {
                let mut row: Vec<Cell> =
                    columns.iter().map(|c| cell(*c, &line.name, tensors[line.members[0]])).collect();
                row.push(Cell::Number(line.members.len().to_string()));
                row
            })
            .collect()
    } else {
        tensors.iter().map(|t| columns.iter().map(|c| cell(*c, &t.name, t)).collect()).collect()
    };
    Table { head, rows }
}

/// A size, or `-` where it is not known.
fn size_cell(bytes: Option<u64>) -> Cell {
    bytes.map_or_else(|| Cell::Number("-".into()), Cell::Size)
}

fn heading(column: Column) -> &'static str {
    match column {
        Column::Name => "NAME",
        Column::Type => "TYPE",
        Column::Shape => "SHAPE",
        Column::Size => "SIZE",
        Column::Params => "PARAMS",
        Column::Bits => "BITS",
        Column::Offset => "OFFSET",
        Column::File => "FILE",
    }
}

fn compare(key: SortKey, a: &Tensor, b: &Tensor) -> Ordering {
    match key {
        SortKey::Name => compare_names(&a.name, &b.name),
        SortKey::Size => a.bytes.cmp(&b.bytes),
        SortKey::Type => a.type_name().cmp(b.type_name()),
        SortKey::Offset => (a.file, a.offset).cmp(&(b.file, b.offset)),
    }
}

/// Compares names part by part, numbers by their value: layer 2 comes before layer 10.
pub fn compare_names(a: &str, b: &str) -> Ordering {
    let part = |a: &str, b: &str| match (number(a), number(b)) {
        (Some(a), Some(b)) => a.cmp(&b),
        _ => a.cmp(b),
    };
    let (mut left, mut right) = (a.split('.'), b.split('.'));
    loop {
        match (left.next(), right.next()) {
            (Some(a), Some(b)) => match part(a, b) {
                Ordering::Equal => {}
                other => return other,
            },
            (a, b) => return a.is_some().cmp(&b.is_some()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_sort_by_layer() {
        let mut names = ["blk.10.a", "blk.2.b", "blk.2.a", "blk.2", "a"];
        names.sort_by(|a, b| compare_names(a, b));
        assert_eq!(names, ["a", "blk.2", "blk.2.a", "blk.2.b", "blk.10.a"]);
    }
}
