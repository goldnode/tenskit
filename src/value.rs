//! # Metadata values
//!
//! One view of the two kinds of metadata tenskit meets: the typed values of a GGUF or safetensors file, and the JSON of
//! a model directory's `config.json`. Each value can be shown on one line, item by item, or as JSON.

use serde_json::Value as Json;
use tensformats::canonical::{ArrayValue, TypedValue};

use crate::text;

/// A metadata value, borrowed from the model.
#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    /// From a GGUF or safetensors file.
    Typed(&'a TypedValue),
    /// From `config.json`.
    Json(&'a Json),
}

/// Does the same with the `Vec` of an [`ArrayValue`], whatever its elements are.
macro_rules! each_array {
    ($array:expr, $v:ident => $do:expr) => {
        match $array {
            ArrayValue::Bool($v) => $do,
            ArrayValue::U8($v) => $do,
            ArrayValue::I8($v) => $do,
            ArrayValue::U16($v) => $do,
            ArrayValue::I16($v) => $do,
            ArrayValue::U32($v) => $do,
            ArrayValue::I32($v) => $do,
            ArrayValue::U64($v) => $do,
            ArrayValue::I64($v) => $do,
            ArrayValue::F32($v) => $do,
            ArrayValue::F64($v) => $do,
            ArrayValue::String($v) => $do,
            ArrayValue::Array($v) => $do,
        }
    };
}

/// A value that can be one item of a list.
trait Item {
    fn plain(&self) -> String;
    fn json(&self) -> Json;
}

macro_rules! items {
    ($($t:ty),*) => { $(impl Item for $t {
        fn plain(&self) -> String { self.to_string() }
        fn json(&self) -> Json { Json::from(*self) }
    })* };
}
items!(bool, u8, i8, u16, i16, u32, i32, u64, i64);

/// A float the shortest way that reads back as the same number, so that an f32 of 0.1 is not 0.10000000149. JSON has no
/// infinity and no NaN: those are written as text.
macro_rules! floats {
    ($($t:ty),*) => { $(impl Item for $t {
        fn plain(&self) -> String { format!("{self:?}") }
        fn json(&self) -> Json {
            let short = format!("{self:?}");
            match short.parse::<f64>() {
                Ok(v) if v.is_finite() => Json::from(v),
                _ => Json::from(short),
            }
        }
    })* };
}
floats!(f32, f64);

impl Item for String {
    fn plain(&self) -> String {
        text::item(self)
    }
    fn json(&self) -> Json {
        Json::from(self.as_str())
    }
}

impl Item for ArrayValue {
    fn plain(&self) -> String {
        self.json().to_string()
    }
    fn json(&self) -> Json {
        each_array!(self, v => Json::Array(v.iter().map(Item::json).collect()))
    }
}

impl<'a> Value<'a> {
    /// The name of its type, as `ls` and `get` show it.
    pub fn type_name(self) -> String {
        match self {
            Value::Typed(v) => v.type_name(),
            Value::Json(v) => match v {
                Json::Null => "null",
                Json::Bool(_) => "bool",
                Json::Number(n) if n.is_f64() => "float",
                Json::Number(_) => "int",
                Json::String(_) => "string",
                Json::Array(_) => "array",
                Json::Object(_) => "object",
            }
            .into(),
        }
    }

    /// The text, if it is one.
    pub fn as_str(self) -> Option<&'a str> {
        match self {
            Value::Typed(v) => v.as_str(),
            Value::Json(v) => v.as_str(),
        }
    }

    /// The number, if it is a whole one that is not negative.
    pub fn as_u64(self) -> Option<u64> {
        match self {
            Value::Typed(v) => v.as_u64(),
            Value::Json(v) => v.as_u64(),
        }
    }

    /// How many items it has, if it is a list.
    pub fn len(self) -> Option<usize> {
        match self {
            Value::Typed(v) => v.as_array().map(ArrayValue::len),
            Value::Json(v) => v.as_array().map(Vec::len),
        }
    }

    /// The items of a list, each on one line; `None` if it is not a list.
    pub fn items(self) -> Option<Vec<String>> {
        match self {
            Value::Typed(v) => Some(each_array!(v.as_array()?, v => v.iter().map(Item::plain).collect())),
            Value::Json(v) => Some(v.as_array()?.iter().map(json_line).collect()),
        }
    }

    /// The value on one line. A list is shown by its length and type unless it is short.
    pub fn line(self) -> String {
        /// The longest list written out.
        const SHORT: usize = 8;
        match self.len() {
            Some(n) if n > SHORT => match self {
                Value::Typed(v) => format!("[{n} x {}]", v.as_array().map_or("", ArrayValue::element_type_name)),
                Value::Json(_) => format!("[{n} items]"),
            },
            Some(_) => text::clean(&self.json().to_string()).into_owned(),
            None => match self {
                Value::Typed(TypedValue::String(s)) => text::clean(s).into_owned(),
                Value::Json(Json::String(s)) => text::clean(s).into_owned(),
                Value::Typed(TypedValue::F32(v)) => v.plain(),
                Value::Typed(TypedValue::F64(v)) => v.plain(),
                Value::Typed(v) => text::clean(&v.to_string()).into_owned(),
                Value::Json(v) => text::clean(&v.to_string()).into_owned(),
            },
        }
    }

    /// The value as JSON.
    pub fn json(self) -> Json {
        match self {
            Value::Json(v) => v.clone(),
            Value::Typed(v) => typed_json(v),
        }
    }
}

fn typed_json(value: &TypedValue) -> Json {
    match value {
        TypedValue::Bool(v) => v.json(),
        TypedValue::U8(v) => v.json(),
        TypedValue::I8(v) => v.json(),
        TypedValue::U16(v) => v.json(),
        TypedValue::I16(v) => v.json(),
        TypedValue::U32(v) => v.json(),
        TypedValue::I32(v) => v.json(),
        TypedValue::U64(v) => v.json(),
        TypedValue::I64(v) => v.json(),
        TypedValue::F32(v) => v.json(),
        TypedValue::F64(v) => v.json(),
        TypedValue::String(v) => v.json(),
        TypedValue::Bytes(v) => Json::Array(v.iter().map(Item::json).collect()),
        TypedValue::Array(v) => v.json(),
        TypedValue::Map(v) => Json::Object(v.iter().map(|(k, v)| (k.clone(), typed_json(v))).collect()),
        TypedValue::Null => Json::Null,
    }
}

fn json_line(value: &Json) -> String {
    match value {
        Json::String(s) => text::item(s),
        other => other.to_string(),
    }
}

/// The settings of a JSON object as keys with dots: `{"a": {"b": 1}}` has the key `a.b`. An empty object is a value.
pub fn flatten(object: &Json) -> Vec<(String, Json)> {
    fn walk(prefix: &str, value: &Json, out: &mut Vec<(String, Json)>) {
        match value {
            Json::Object(map) if !map.is_empty() => {
                for (key, value) in map {
                    let key = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
                    walk(&key, value, out);
                }
            }
            other => out.push((prefix.to_string(), other.clone())),
        }
    }
    let mut out = Vec::new();
    walk("", object, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_are_short_and_exact() {
        let v = TypedValue::F32(0.1);
        assert_eq!(Value::Typed(&v).line(), "0.1");
        assert_eq!(Value::Typed(&v).json().to_string(), "0.1");
        let v = TypedValue::F32(1e-5);
        assert_eq!(Value::Typed(&v).line(), "1e-5");
        let v = TypedValue::F64(f64::NAN);
        assert_eq!(Value::Typed(&v).json(), Json::from("NaN"));
    }

    #[test]
    fn lists_have_one_item_on_each_line() {
        let v = TypedValue::Array(ArrayValue::String(vec!["a\nb".into(), "\\n".into()]));
        assert_eq!(Value::Typed(&v).items().unwrap(), ["a\\nb", "\\\\n"]);
        assert_eq!(Value::Typed(&v).line(), r#"["a\nb","\\n"]"#);
        let v = TypedValue::Array(ArrayValue::I32(vec![0; 100]));
        assert_eq!(Value::Typed(&v).line(), "[100 x int32]");
    }

    #[test]
    fn nested_settings_get_keys_with_dots() {
        let config = serde_json::json!({"a": 1, "b": {"c": [1, 2], "d": {}}});
        let keys: Vec<String> = flatten(&config).into_iter().map(|(k, _)| k).collect();
        assert_eq!(keys, ["a", "b.c", "b.d"]);
    }
}
