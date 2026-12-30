//! # Matching a Hugging Face model with its conversion to GGUF
//!
//! A conversion to GGUF gives the tensors other names, and changes some of them without changing the model:
//!
//! ```text
//!   model.layers.0.self_attn.q_proj.weight   ->  blk.0.attn_q.weight       every model
//!   the rows of Q and K                          in another order          llama
//!   the heads of V, and what is one for each     in another order          qwen35, qwen35moe
//!   the weights of the norms                     1 added to each           gemma3, qwen35, qwen35moe
//!   linear_attn.A_log                            -exp(x) of each           qwen35, qwen35moe
//!   model.layers.0.mlp.experts.0-127...      ->  blk.0.ffn_up_exps.weight  one tensor for all experts
//!   ...mlp.experts.gate_up_proj              ->  two tensors, or the same  as the GGUF file has it
//! ```
//!
//! [`as_gguf`] describes the tensors of a Hugging Face model as the conversion would write them. Nothing is converted
//! or held in memory: a [`Source`] knows where in the files each part of such a tensor is, and what to do with it when
//! it is read.
//!
//! What it needs to know about the model it takes from the GGUF file, so that a safetensors file without its
//! `config.json` will do.
//!
//! Not here: other kinds of model than those of [`KINDS`]. For them it says so: a change it does not know of
//! would look like a difference between the models. Nor the picture part of a model, which goes to a GGUF file of its own.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use tensmath::DTypeId;
use tensmath::dtype::DTypeKind;

use crate::model::{Model, Tensor};
use crate::select::number;
use crate::value::Value;
use crate::weights::{Piece, Reader};

/// The kinds of model whose conversion is known, by their `general.architecture`.
const KINDS: [&str; 12] = [
    "llama",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "qwen3vl",
    "qwen35",
    "qwen35moe",
    "gemma3",
    "gemma4",
    "phi3",
    "lfm2",
    "lfm2moe",
];

/// Tensors a conversion works out from the settings, so that only the GGUF file has them.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py and conversion/phi.py `generate_extra_tensors`
const MADE: [&str; 3] = ["rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"];

/// What the names of the parts for pictures and sound begin with.
const PICTURES: [&str; 7] = [
    "visual.",
    "vision_tower.",
    "vision_model.",
    "multi_modal_projector.",
    "embed_vision.",
    "audio_tower.",
    "embed_audio.",
];

/// The names of a layer's tensors in Hugging Face models, and in GGUF.
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/tensor_mapping.py `block_mappings_cfg`, the names that these models use
const IN_LAYER: [(&str, &str); 14] = [
    ("input_layernorm", "attn_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.qkv_proj", "attn_qkv"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.gate_up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("mlp.gate", "ffn_gate_inp"),
    ("post_attention_layernorm", "ffn_norm"),
];

/// Where they are other ones in gemma3 and gemma4, which have a norm on either side of both halves of a layer.
const IN_GEMMA_LAYER: [(&str, &str); 12] = [
    ("post_attention_layernorm", "post_attention_norm"),
    ("pre_feedforward_layernorm", "ffn_norm"),
    ("post_feedforward_layernorm", "post_ffw_norm"),
    // From here on gemma4 alone.
    ("post_feedforward_layernorm_1", "post_ffw_norm_1"),
    ("post_feedforward_layernorm_2", "post_ffw_norm_2"),
    ("pre_feedforward_layernorm_2", "pre_ffw_norm_2"),
    ("per_layer_input_gate", "inp_gate"),
    ("per_layer_projection", "proj"),
    ("post_per_layer_input_norm", "post_norm"),
    ("router.proj", "ffn_gate_inp"),
    ("experts.down_proj", "ffn_down_exps"),
    ("experts.gate_up_proj", "ffn_gate_up_exps"),
];

/// And in qwen35 and qwen35moe.
const IN_QWEN35_LAYER: [(&str, &str); 15] = [
    ("post_attention_layernorm", "post_attention_norm"),
    ("linear_attn.in_proj_qkv", "attn_qkv"),
    ("linear_attn.in_proj_z", "attn_gate"),
    ("linear_attn.in_proj_a", "ssm_alpha"),
    ("linear_attn.in_proj_b", "ssm_beta"),
    ("linear_attn.out_proj", "ssm_out"),
    ("linear_attn.conv1d", "ssm_conv1d"),
    ("linear_attn.norm", "ssm_norm"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    ("mlp.experts.down_proj", "ffn_down_exps"),
    ("mlp.experts.gate_up_proj", "ffn_gate_up_exps"),
    ("mlp.gate", "ffn_gate_inp"),
];

/// And in lfm2 and lfm2moe.
const IN_LFM2_LAYER: [(&str, &str); 12] = [
    ("operator_norm", "attn_norm"),
    ("ffn_norm", "ffn_norm"),
    ("self_attn.out_proj", "attn_output"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w2", "ffn_down"),
    ("feed_forward.w3", "ffn_up"),
    ("feed_forward.gate", "ffn_gate_inp"),
    ("conv.conv", "shortconv.conv"),
    ("conv.in_proj", "shortconv.in_proj"),
    ("conv.out_proj", "shortconv.out_proj"),
];

/// The names in a layer that do not end in `.weight` or `.bias`, or get another ending.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py `Gemma4Model`, conversion/qwen.py `Qwen3NextModel` and conversion/lfm2.py
// `LFM2MoeModel`, their `filter_tensors` and `modify_tensors`
const WHOLE_IN_LAYER: [(&str, &str); 10] = [
    ("layer_scalar", "layer_output_scale.weight"),
    ("router.scale", "ffn_gate_inp.scale"),
    ("router.per_expert_scale", "ffn_down_exps.scale"),
    ("experts.down_proj", "ffn_down_exps.weight"),
    ("experts.gate_up_proj", "ffn_gate_up_exps.weight"),
    ("mlp.experts.down_proj", "ffn_down_exps.weight"),
    ("mlp.experts.gate_up_proj", "ffn_gate_up_exps.weight"),
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("feed_forward.expert_bias", "exp_probs_b.bias"),
];

/// Pairs of tensors that some conversions write as one, the second after the first.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `Qwen3_5TextModel._SHARED_INPUT_MERGES`
const JOINED: [(&str, [&str; 2]); 2] = [
    ("attn_qkv_gate.weight", ["attn_qkv.weight", "attn_gate.weight"]),
    ("ssm_beta_alpha.weight", ["ssm_beta.weight", "ssm_alpha.weight"]),
];

/// A tensor to compare, and how to read it.
#[derive(Debug, Clone)]
pub struct Source {
    /// The tensor under the name, and in the shape, it is compared in.
    pub tensor: Tensor,
    /// Where its data is, one part after the other.
    parts: Vec<Part>,
    /// What is done to each value.
    change: Change,
}

/// Values that are together in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Part {
    file: usize,
    offset: u64,
    values: u64,
    /// How they are put in GGUF's order, if they are not in it.
    order: Option<Order>,
}

/// What a conversion does to each value.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Change {
    Nothing,
    Add(f32),
    /// `-exp(x)`.
    MinusExp,
}

/// Another order of the values of a part: the first `skip` stay, and after them every `cycle` units of `unit` values
/// change places among themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Order {
    skip: u64,
    unit: u64,
    cycle: u64,
    turn: Turn,
}

/// Which unit of a cycle comes to a place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Turn {
    /// The first half and the second by turns: `a0 a1 b0 b1` becomes `a0 b0 a1 b1`.
    ///
    /// The units are the rows of a head of Q or K. The position of a word turns pairs of values; a Hugging Face model keeps
    /// the two of a pair half a head apart, and GGUF side by side.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py `LlamaModel.permute`
    Halves,
    /// The first of each of so many groups, then the second of each: `a0 a1 b0 b1` becomes `a0 b0 a1 b1` for two groups, and
    /// `a0 a1 a2 b0 b1 b2` becomes `a0 b0 a1 b1 a2 b2`.
    ///
    /// The units are the heads of V, of which there are several for each head of K: a Hugging Face model has those of one K
    /// together.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `_LinearAttentionVReorderBase._reorder_v_heads`
    Groups(u64),
}

impl Order {
    /// The order, if a part of `values` values can have it: whatever a damaged file says of its heads, nothing is read from
    /// outside the part.
    fn fitting(skip: Option<u64>, unit: Option<u64>, cycle: u64, turn: Turn, values: u64) -> Option<Order> {
        let (skip, unit) = (skip?, unit?);
        let groups = match turn {
            Turn::Halves => 2,
            Turn::Groups(n) => n,
        };
        let whole = unit.checked_mul(cycle).filter(|n| *n > 0)?;
        let fits = groups > 0 && cycle.is_multiple_of(groups) && values.checked_sub(skip)?.is_multiple_of(whole);
        fits.then_some(Order { skip, unit, cycle, turn })
    }

    /// Where the value for the place `at` is, and how many that follow it are for the places that follow.
    fn before(&self, at: u64) -> (u64, u64) {
        let Some(at) = at.checked_sub(self.skip) else { return (at, self.skip - at) };
        let (unit, within) = (at / self.unit, at % self.unit);
        let place = unit % self.cycle;
        let groups = match self.turn {
            Turn::Halves => 2,
            Turn::Groups(n) => n,
        };
        let from = place % groups * (self.cycle / groups) + place / groups;
        (self.skip + (unit - place + from) * self.unit + within, self.unit - within)
    }
}

impl Source {
    /// A tensor as it is in its file.
    pub fn plain(tensor: &Tensor) -> Source {
        let part = Part { file: tensor.file, offset: tensor.offset, values: tensor.params, order: None };
        Source { tensor: tensor.clone(), parts: vec![part], change: Change::Nothing }
    }

    /// Whether its data is in one place and needs no change.
    pub fn is_plain(&self) -> bool {
        matches!(&self.parts[..], [Part { order: None, .. }]) && !self.is_changed()
    }

    /// Whether its values are not those in the file, so that its bytes are not to be compared.
    pub fn is_changed(&self) -> bool {
        self.change != Change::Nothing
    }

    /// Whether the last bit of its values says nothing: the conversion works them out with a function that math libraries round
    /// each in their own way.
    pub fn is_rounded(&self) -> bool {
        self.change == Change::MinusExp
    }

    /// Reads the bytes of a piece, in the order they are compared in.
    ///
    /// # Errors
    ///
    /// As [`Reader::read`].
    pub fn read(&self, reader: &mut Reader, files: &[PathBuf], piece: &Piece) -> Result<(), String> {
        if self.is_plain() {
            return reader.piece(&files[self.tensor.file], &self.tensor, piece).map(|_| ());
        }
        // Only formats of whole bytes come here (`as_gguf`).
        let size = self.tensor.dtype()?.info().bits as u64 / 8;
        let runs = self.runs(piece.start, piece.values, size);
        reader.gather(runs.iter().map(|&(file, at, n)| (files[file].as_path(), at, (n * size) as usize)))
    }

    /// The numbers of the piece last read.
    ///
    /// # Errors
    ///
    /// As [`Reader::numbers`].
    pub fn numbers<'r>(&self, reader: &'r mut Reader, piece: &Piece) -> Result<&'r [f32], String> {
        let numbers = reader.numbers_mut(self.tensor.dtype()?, piece.values)?;
        match self.change {
            Change::Nothing => {}
            Change::Add(more) => numbers.iter_mut().for_each(|v| *v += more),
            Change::MinusExp => numbers.iter_mut().for_each(|v| *v = -v.exp()),
        }
        Ok(numbers)
    }

    /// Where the values from `start` on are, each of `size` bytes: a file, an offset and a number of values for each run of
    /// them.
    fn runs(&self, start: u64, values: u64, size: u64) -> Vec<(usize, u64, u64)> {
        let mut runs: Vec<(usize, u64, u64)> = Vec::new();
        let (mut at, end) = (start, start + values);
        let mut first = 0;
        for part in &self.parts {
            let next = first + part.values;
            while at < end.min(next) {
                let (from, together) = part.order.map_or((at - first, next - at), |order| order.before(at - first));
                let count = together.min(end.min(next) - at);
                let place = part.offset + from * size;
                match runs.last_mut() {
                    Some((f, o, n)) if *f == part.file && *o + *n * size == place => *n += count,
                    _ => runs.push((part.file, place, count)),
                }
                at += count;
            }
            first = next;
        }
        runs
    }

    /// Puts its values in another order, if it is of one part that can have it.
    fn reorder(&mut self, skip: Option<u64>, unit: Option<u64>, cycle: u64, turn: Turn) {
        if let [part] = &mut self.parts[..] {
            part.order = Order::fitting(skip, unit, cycle, turn, part.values);
        }
    }
}

/// The tensors of a Hugging Face model as a conversion would write them.
#[derive(Debug)]
pub struct Converted {
    /// The tensors, in the order of the files. One with a name that is not known keeps it.
    pub sources: Vec<Source>,
    /// The kind of model.
    pub kind: &'static str,
    /// The names of those that are not compared, since a conversion does not write them, or writes them elsewhere.
    pub left_out: Vec<String>,
}

/// What becomes of a name.
#[derive(Debug, PartialEq, Eq)]
enum Named {
    /// It gets this one. Of an expert, the number too.
    As(String, Option<u64>),
    LeftOut,
    Unknown,
}

/// Describes the tensors of `model`, a Hugging Face model, as a conversion would write them to `gguf`.
///
/// # Errors
///
/// A message, to follow "tenskit cannot match ", when this kind of model or of weights is not known.
pub fn as_gguf(model: &Model, gguf: &Model) -> Result<Converted, String> {
    let architecture = gguf.get("general.architecture");
    let architecture = architecture.and_then(|v| v.as_str()).unwrap_or("unnamed");
    let kind = KINDS.into_iter().find(|kind| *kind == architecture);
    let kind = kind.ok_or_else(|| format!("those of the architecture {}", crate::text::clean(architecture)))?;
    let setting = |key: &str| gguf.get(&format!("{kind}.attention.{key}")).and_then(Value::as_u64).filter(|n| *n > 0);
    let heads = setting("head_count");
    // Layers after the last that guess at the words to come: how many GGUF has, and the number of the first.
    let of_kind = |key: &str| gguf.get(&format!("{kind}.{key}")).and_then(Value::as_u64);
    let extra = of_kind("nextn_predict_layers").filter(|n| *n > 0);
    let extra = extra.and_then(|n| of_kind("block_count")?.checked_sub(n));
    let v_heads = VHeads::of(of_kind);
    let there: HashMap<&str, &Tensor> = gguf.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

    let mut sources = Vec::new();
    let mut left_out = Vec::new();
    // By the name of the stack: the place in `sources` where it goes, and its experts by number.
    let mut experts: BTreeMap<String, (usize, BTreeMap<u64, &Tensor>)> = BTreeMap::new();
    for tensor in &model.tensors {
        let (name, expert) = match rename(&tensor.name, kind, extra) {
            Named::As(name, expert) => (name, expert),
            Named::LeftOut => {
                left_out.push(tensor.name.clone());
                continue;
            }
            Named::Unknown => {
                sources.push(Source::plain(tensor));
                continue;
            }
        };
        let is_float = |dtype: DTypeId| dtype.info().kind == DTypeKind::Float && dtype.info().bits >= 16.0;
        if !tensor.dtype().is_ok_and(is_float) {
            return Err(format!("a model packed in {}", crate::text::clean(tensor.type_name())));
        }
        if let Some(number) = expert {
            experts.entry(name).or_insert_with(|| (sources.len(), BTreeMap::new())).1.insert(number, tensor);
            continue;
        }
        let mut source = Source::plain(tensor);
        if kind == "llama" {
            let q = name.contains(".attn_q.");
            let turned = if q { heads } else { setting("head_count_kv").or(heads) };
            let turned = turned.filter(|_| q || name.contains(".attn_k."));
            if let (Some(heads), Some(&rows)) = (turned, tensor.shape.first()) {
                let row = tensor.params.checked_div(rows);
                source.reorder(Some(0), row, rows / heads, Turn::Halves);
            }
        }
        if let Some(heads) = &v_heads {
            heads.reorder(&mut source, &name);
        }
        if ["qwen35", "qwen35moe"].contains(&kind) {
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `Qwen3NextModel.modify_tensors`
            if name.ends_with("norm.weight") && !name.ends_with(".ssm_norm.weight") {
                source.change = Change::Add(1.0);
            } else if name.ends_with(".ssm_a") {
                source.change = Change::MinusExp;
            }
        }
        if ["gemma3", "gemma4"].contains(&kind) {
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py `Gemma3Model.norm_shift`: these models multiply by one
            // more than the weight, and GGUF's have the one in it.
            if kind == "gemma3" && name.ends_with("norm.weight") {
                source.change = Change::Add(1.0);
            }
            // UPSTREAM as above, `modify_tensors`: rows of the embedding that no token uses are cut off.
            if name == "token_embd.weight"
                && let (&[rows, width], Some([kept, _])) = (&tensor.shape[..], there.get(&*name).map(|t| &t.shape[..]))
                && *kept < rows
            {
                source.tensor.bytes = source.tensor.bytes.map(|n| n / rows * kept);
                source.tensor.shape = vec![*kept, width];
                source.tensor.params = kept * width;
                source.parts[0].values = kept * width;
            }
        }
        // Dimensions of 1 are left out, or put in.
        if let Some(same) = there.get(&*name)
            && same.shape.iter().filter(|n| **n != 1).eq(tensor.shape.iter().filter(|n| **n != 1))
        {
            source.tensor.shape = same.shape.clone();
        }
        if let Some(layer) = name.strip_suffix("ffn_gate_up_exps.weight").filter(|_| !there.contains_key(&*name))
            && let Some(halves) = halves(tensor, layer)
        {
            sources.extend(halves);
            continue;
        }
        source.tensor.name = name;
        sources.push(source);
    }
    // From the last on, so that the places of the others stay right.
    let mut experts: Vec<_> = experts.into_iter().collect();
    experts.sort_by_key(|(_, (at, _))| std::cmp::Reverse(*at));
    for (name, (at, all)) in experts {
        match stack(name, &all) {
            Some(source) => sources.insert(at, source),
            None => sources.extend(all.values().map(|t| Source::plain(t))),
        }
    }
    for name in there.keys() {
        if let Some((one, two)) = JOINED.iter().find_map(|(whole, two)| Some((name.strip_suffix(whole)?, two))) {
            join(&mut sources, name, two.map(|part| format!("{one}{part}")));
        }
    }
    // A model whose output is its embedding has it once; some conversions write it twice.
    if there.contains_key("output.weight")
        && !sources.iter().any(|s| s.tensor.name == "output.weight")
        && let Some(embedding) = sources.iter().find(|s| s.tensor.name == "token_embd.weight")
    {
        let mut output = embedding.clone();
        output.tensor.name = "output.weight".into();
        sources.push(output);
    }
    // The other way round: a copy of the embedding that the model says it does not use.
    let tied = ["tie_word_embeddings", "text_config.tie_word_embeddings"]
        .iter()
        .any(|key| model.get(key).is_some_and(|v| v.json() == serde_json::Value::Bool(true)));
    if tied && !there.contains_key("output.weight") {
        sources.retain(|s| s.tensor.name != "output.weight");
        left_out.extend(model.tensors.iter().map(|t| &t.name).filter(|n| bare(n) == "lm_head.weight").cloned());
    }
    let named: HashSet<&str> = sources.iter().map(|s| s.tensor.name.as_str()).collect();
    left_out.extend(MADE.iter().filter(|m| there.contains_key(*m) && !named.contains(*m)).map(|m| m.to_string()));
    Ok(Converted { sources, kind, left_out })
}

/// The experts of a layer as one tensor, if they are all there and alike.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `Qwen2MoeModel.modify_tensors`
fn stack(name: String, experts: &BTreeMap<u64, &Tensor>) -> Option<Source> {
    let count = experts.len() as u64;
    let first = *experts.get(&0)?;
    let whole = experts.keys().copied().eq(0..count)
        && first.params > 0
        && experts.values().all(|t| t.shape == first.shape && t.format == first.format);
    whole.then(|| Source {
        tensor: Tensor {
            name,
            shape: [&[count], &first.shape[..]].concat(),
            params: first.params * count,
            bytes: first.bytes.map(|n| n * count),
            ..first.clone()
        },
        parts: experts.values().flat_map(|t| Source::plain(t).parts).collect(),
        change: Change::Nothing,
    })
}

/// The two tensors that `gate_up_proj`, one tensor of all the experts of a layer, holds: of each expert, first the rows of
/// the one and then those of the other. `layer` is what their names begin with.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `Qwen2MoeModel.modify_tensors`
fn halves(tensor: &Tensor, layer: &str) -> Option<[Source; 2]> {
    let &[experts, rows, width] = &tensor.shape[..] else { return None };
    let bytes = tensor.bytes.filter(|_| rows % 2 == 0 && tensor.params > 0)?;
    // The bytes of one half of one expert.
    let step = bytes / experts / 2;
    let half = |second: u64, name: &str| Source {
        tensor: Tensor {
            name: format!("{layer}{name}"),
            shape: vec![experts, rows / 2, width],
            params: tensor.params / 2,
            bytes: Some(bytes / 2),
            ..tensor.clone()
        },
        parts: (0..experts)
            .map(|expert| Part {
                file: tensor.file,
                offset: tensor.offset + (2 * expert + second) * step,
                values: rows / 2 * width,
                order: None,
            })
            .collect(),
        change: Change::Nothing,
    };
    Some([half(0, "ffn_gate_exps.weight"), half(1, "ffn_up_exps.weight")])
}

/// Puts the tensors called `two` together as the one called `name`, if they are both there and alike but for their rows.
fn join(sources: &mut Vec<Source>, name: &str, two: [String; 2]) {
    let [Some(a), Some(b)] = two.map(|name| sources.iter().position(|s| s.tensor.name == name)) else { return };
    let (one, other) = (&sources[a], &sources[b]);
    let ([rows, rest @ ..], [more, others @ ..]) = (&one.tensor.shape[..], &other.tensor.shape[..]) else { return };
    if rest != others || one.tensor.format != other.tensor.format || one.change != other.change {
        return;
    }
    let mut whole = one.clone();
    whole.tensor.name = name.to_string();
    whole.tensor.shape = [&[rows + more], rest].concat();
    whole.tensor.params += other.tensor.params;
    whole.tensor.bytes = whole.tensor.bytes.zip(other.tensor.bytes).map(|(a, b)| a + b);
    whole.parts.extend(other.parts.iter().cloned());
    sources[a] = whole;
    sources.remove(b);
}

/// The heads of V in the layers of qwen35 that are not attention, where there are several for each of K.
struct VHeads {
    /// How many heads K has, and how many V.
    of_k: u64,
    of_v: u64,
    /// The rows of a head.
    k_rows: u64,
    v_rows: u64,
}

impl VHeads {
    /// What the GGUF file says of them; `None` where there is one for each of K, or it does not say.
    fn of(setting: impl Fn(&str) -> Option<u64>) -> Option<VHeads> {
        let (of_k, of_v) = (setting("ssm.group_count")?, setting("ssm.time_step_rank")?);
        let v_rows = setting("ssm.inner_size")?.checked_div(of_v)?;
        (of_k != of_v).then_some(VHeads { of_k, of_v, k_rows: setting("ssm.state_size")?, v_rows })
    }

    /// Puts a tensor in GGUF's order.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `_LinearAttentionVReorderBase.modify_tensors`
    fn reorder(&self, source: &mut Source, name: &str) {
        // The values that go with one row.
        let width = source.tensor.params.checked_div(source.tensor.shape.first().copied().unwrap_or(1));
        let times = |rows: u64| width?.checked_mul(rows);
        let before_v = || times(self.k_rows.checked_mul(self.of_k)?.checked_mul(2)?);
        let (skip, unit) = match name.split_once('.').and_then(|(_, rest)| rest.split_once('.')).map(|(_, part)| part) {
            Some("attn_qkv.weight" | "ssm_conv1d.weight") => (before_v(), times(self.v_rows)),
            Some("attn_gate.weight") => (Some(0), times(self.v_rows)),
            Some("ssm_alpha.weight" | "ssm_beta.weight" | "ssm_a" | "ssm_dt.bias") => (Some(0), width),
            // Here the heads are the columns.
            Some("ssm_out.weight") => (Some(0), Some(self.v_rows)),
            _ => return,
        };
        source.reorder(skip, unit, self.of_v, Turn::Groups(self.of_k));
    }
}

/// The GGUF name of a Hugging Face model's tensor. `extra` is the number of the first layer that GGUF keeps the `mtp` ones as,
/// if it has them.
fn rename(name: &str, kind: &str, extra: Option<u64>) -> Named {
    let name = bare(name);
    if PICTURES.iter().any(|p| name.starts_with(p)) || name.ends_with("rotary_emb.inv_freq") {
        return Named::LeftOut;
    }
    if let Some(rest) = name.strip_prefix("mtp.").filter(|_| kind.starts_with("qwen35")) {
        return extra.map_or(Named::LeftOut, |first| rename_extra(rest, kind, first));
    }
    let whole = |new: &str, ending: &str| Named::As(format!("{new}.{ending}"), None);
    let of_model = name.rsplit_once('.').filter(|(_, e)| ["weight", "bias"].contains(e));
    if let Some((base, ending)) = of_model {
        let new = match base {
            "embed_tokens" => "token_embd",
            // UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/constants.py TOKEN_EMBD_NORM: it is the norm at the end all the same.
            "embedding_norm" if kind.starts_with("lfm2") => "token_embd_norm",
            "embed_tokens_per_layer" if kind == "gemma4" => "per_layer_token_embd",
            "per_layer_model_projection" if kind == "gemma4" => "per_layer_model_proj",
            "per_layer_projection_norm" if kind == "gemma4" => "per_layer_proj_norm",
            "norm" => "output_norm",
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py: the output of these models is their embedding.
            "lm_head" if kind.starts_with("gemma") => return Named::LeftOut,
            "lm_head" => "output",
            _ => "",
        };
        if !new.is_empty() {
            return whole(new, ending);
        }
    }
    let layer = name.strip_prefix("layers.").and_then(|rest| rest.split_once('.'));
    let Some((layer, part)) = layer.and_then(|(n, part)| Some((number(n)?, part))) else { return Named::Unknown };
    in_layer(layer, part, kind)
}

/// The GGUF name of a tensor of a layer.
fn in_layer(layer: u64, part: &str, kind: &str) -> Named {
    if let Some((_, new)) = WHOLE_IN_LAYER.iter().find(|(from, _)| *from == part) {
        return Named::As(format!("blk.{layer}.{new}"), None);
    }
    let Some((base, ending)) = part.rsplit_once('.').filter(|(_, e)| ["weight", "bias"].contains(e)) else {
        return Named::Unknown;
    };
    let (experts, parts): (&str, &[(&str, &str)]) = match kind {
        "qwen3moe" | "qwen35moe" => {
            ("mlp.experts.", &[("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")])
        }
        "lfm2moe" => ("feed_forward.experts.", &[("w1", "gate"), ("w3", "up"), ("w2", "down")]),
        _ => ("", &[]),
    };
    if let Some((expert, from)) = base.strip_prefix(experts).and_then(|rest| rest.split_once('.'))
        && let Some(expert) = number(expert)
        && let Some((_, part)) = parts.iter().find(|(name, _)| *name == from)
    {
        return Named::As(format!("blk.{layer}.ffn_{part}_exps.{ending}"), Some(expert));
    }
    let own: &[(&str, &str)] = match kind {
        "gemma3" | "gemma4" => &IN_GEMMA_LAYER,
        "qwen35" | "qwen35moe" => &IN_QWEN35_LAYER,
        "lfm2" | "lfm2moe" => &IN_LFM2_LAYER,
        _ => &[],
    };
    match own.iter().chain(&IN_LAYER).find(|(from, _)| *from == base) {
        Some((_, new)) => Named::As(format!("blk.{layer}.{new}.{ending}"), None),
        None => Named::Unknown,
    }
}

/// The GGUF name of a tensor of the layers that guess at the words to come. `name` is without `mtp.`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py `_QwenMtpMixin.filter_tensors`
fn rename_extra(name: &str, kind: &str, first: u64) -> Named {
    let new = match name {
        "fc.weight" => "eh_proj.weight",
        "pre_fc_norm_embedding.weight" => "enorm.weight",
        "pre_fc_norm_hidden.weight" => "hnorm.weight",
        "norm.weight" => "shared_head_norm.weight",
        _ => {
            let layer = name.strip_prefix("layers.").and_then(|rest| rest.split_once('.'));
            let layer = layer.and_then(|(n, part)| Some((number(n)?.checked_add(first)?, part)));
            return layer.map_or(Named::Unknown, |(layer, part)| in_layer(layer, part, kind));
        }
    };
    Named::As(format!("blk.{first}.nextn.{new}"), None)
}

/// A name without what says that it is the language part of a model: the same weights are found with and without it.
fn bare(name: &str) -> &str {
    ["model.", "language_model.", "model."].iter().fold(name, |name, start| name.strip_prefix(start).unwrap_or(name))
}

/// Gives the tensors of `b` the names those of `a` have, where they differ only in how they begin ([`bare`]), and says how
/// many. Nothing is done unless that matches at least twice as many as the names as they are.
pub fn align(a: &[Source], b: &mut [Source]) -> usize {
    let names: HashSet<&str> = a.iter().map(|s| s.tensor.name.as_str()).collect();
    let bare_names: HashMap<&str, &str> = names.iter().map(|name| (bare(name), *name)).collect();
    let as_they_are = b.iter().filter(|s| names.contains(&*s.tensor.name)).count();
    let new: Vec<(usize, &str)> =
        b.iter().enumerate().filter_map(|(i, s)| Some((i, *bare_names.get(bare(&s.tensor.name))?))).collect();
    // Two names that are the same without their beginning cannot be told apart.
    let clear =
        bare_names.len() == names.len() && new.iter().map(|(_, n)| n).collect::<HashSet<_>>().len() == new.len();
    if !clear || new.len() < (2 * as_they_are).max(1) {
        return 0;
    }
    let mut changed = 0;
    for (i, name) in new {
        if b[i].tensor.name != name {
            b[i].tensor.name = name.to_string();
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_a_conversion() {
        let named = |name: &str, kind: &str| match rename(name, kind, Some(24)) {
            Named::As(name, None) => name,
            Named::As(name, Some(expert)) => format!("{name} {expert}"),
            other => format!("{other:?}"),
        };
        assert_eq!(named("model.embed_tokens.weight", "llama"), "token_embd.weight");
        assert_eq!(named("lm_head.weight", "llama"), "output.weight");
        assert_eq!(named("lm_head.weight", "gemma3"), "LeftOut");
        assert_eq!(named("layers.3.self_attn.q_proj.bias", "qwen2"), "blk.3.attn_q.bias");
        assert_eq!(named("model.language_model.norm.weight", "qwen3vl"), "output_norm.weight");
        assert_eq!(named("model.layers.0.post_attention_layernorm.weight", "llama"), "blk.0.ffn_norm.weight");
        assert_eq!(
            named("language_model.model.layers.0.post_attention_layernorm.weight", "gemma3"),
            "blk.0.post_attention_norm.weight"
        );
        assert_eq!(named("model.layers.7.mlp.experts.12.up_proj.weight", "qwen3moe"), "blk.7.ffn_up_exps.weight 12");
        assert_eq!(named("model.visual.blocks.0.norm1.weight", "qwen3vl"), "LeftOut");
        assert_eq!(named("model.layers.0.self_attn.rotary_emb.inv_freq", "llama"), "LeftOut");
        assert_eq!(named("model.layers.x.input_layernorm.weight", "llama"), "Unknown");
    }

    #[test]
    fn names_of_newer_models() {
        let named = |name: &str, kind: &str, extra| match rename(name, kind, extra) {
            Named::As(name, None) => name,
            Named::As(name, Some(expert)) => format!("{name} {expert}"),
            other => format!("{other:?}"),
        };
        for (name, kind, new) in [
            ("model.language_model.layers.3.linear_attn.A_log", "qwen35", "blk.3.ssm_a"),
            ("model.language_model.layers.3.linear_attn.dt_bias", "qwen35", "blk.3.ssm_dt.bias"),
            ("model.language_model.layers.3.linear_attn.norm.weight", "qwen35", "blk.3.ssm_norm.weight"),
            ("model.language_model.layers.3.self_attn.o_proj.weight", "qwen35", "blk.3.attn_output.weight"),
            ("model.language_model.layers.3.mlp.experts.gate_up_proj", "qwen35moe", "blk.3.ffn_gate_up_exps.weight"),
            ("mtp.layers.0.mlp.experts.7.up_proj.weight", "qwen35moe", "blk.24.ffn_up_exps.weight 7"),
            ("mtp.pre_fc_norm_hidden.weight", "qwen35", "blk.24.nextn.hnorm.weight"),
            ("model.language_model.layers.3.layer_scalar", "gemma4", "blk.3.layer_output_scale.weight"),
            ("model.language_model.layers.3.router.per_expert_scale", "gemma4", "blk.3.ffn_down_exps.scale"),
            ("model.language_model.embed_tokens_per_layer.weight", "gemma4", "per_layer_token_embd.weight"),
            ("model.audio_tower.layers.0.norm_out.weight", "gemma4", "LeftOut"),
            ("model.embedding_norm.weight", "lfm2", "token_embd_norm.weight"),
            ("model.layers.3.conv.conv.weight", "lfm2", "blk.3.shortconv.conv.weight"),
            ("model.layers.3.feed_forward.expert_bias", "lfm2moe", "blk.3.exp_probs_b.bias"),
            ("model.layers.3.feed_forward.experts.31.w2.weight", "lfm2moe", "blk.3.ffn_down_exps.weight 31"),
        ] {
            assert_eq!(named(name, kind, Some(24)), new, "{name}");
        }
        assert_eq!(named("mtp.norm.weight", "qwen35", None), "LeftOut");
    }

    /// The order in which `values` numbered values come out.
    fn put(order: Order, values: u64) -> Vec<u64> {
        let part = Part { file: 0, offset: 0, values, order: Some(order) };
        let tensor = Tensor {
            name: "x".into(),
            format: tensformats::header::TensorFormat::Known(DTypeId::Uint8),
            shape: vec![values],
            params: values,
            bytes: Some(values),
            offset: 0,
            file: 0,
        };
        let source = Source { tensor, parts: vec![part], change: Change::Nothing };
        let all = |runs: Vec<(usize, u64, u64)>| runs.into_iter().flat_map(|(_, at, n)| at..at + n).collect::<Vec<_>>();
        let whole = all(source.runs(0, values, 1));
        // However it is cut, the same comes out.
        for cut in 0..=values {
            assert_eq!([all(source.runs(0, cut, 1)), all(source.runs(cut, values - cut, 1))].concat(), whole);
        }
        whole
    }

    #[test]
    fn values_are_put_in_another_order() {
        // Rows of one value; two heads of six rows.
        let order = Order::fitting(Some(0), Some(1), 6, Turn::Halves, 12).unwrap();
        assert_eq!(put(order, 12), [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
        // One value that stays, then two groups of three heads, each of two values.
        let order = Order::fitting(Some(1), Some(2), 6, Turn::Groups(2), 13).unwrap();
        assert_eq!(put(order, 13), [0, 1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12]);
        // What a damaged file says cannot lead out of the tensor.
        for (skip, unit, cycle, turn) in [
            (0, 1, 5, Turn::Halves),
            (0, 1, 24, Turn::Halves),
            (13, 1, 2, Turn::Halves),
            (0, 0, 2, Turn::Halves),
            (0, u64::MAX, 2, Turn::Halves),
            (0, 1, 0, Turn::Groups(1)),
            (0, 1, 4, Turn::Groups(0)),
            (0, 1, 4, Turn::Groups(3)),
        ] {
            assert_eq!(Order::fitting(Some(skip), Some(unit), cycle, turn, 12), None, "{skip} {unit} {cycle} {turn:?}");
        }
    }
}
