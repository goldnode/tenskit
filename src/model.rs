//! # Opening a model
//!
//! Turns what the person typed into a [`Model`]: its tensors, its metadata and its files.
//!
//! ```text
//!   an existing file        read by its contents (the extension is not looked at); the other parts of a split model
//!                           are found beside it, unless only this file is wanted
//!   an existing directory   a Hugging Face model directory: config.json and its safetensors files
//!   anything else           the name of a model on this machine, looked up by tenstag
//! ```
//!
//! Only headers are read: the weights stay in the files. A file that breaks its format's rules in a way that still lets
//! it be read is read, with warnings, because the person looking may be trying to find out what is wrong with it.
//!
//! How much must be there depends on the command:
//!
//! ```text
//!   Model::look    the header: a file that was cut off, or has tensors in a format that is not known, will do
//!   Model::open    the whole file, so that every tensor can be read
//! ```
//!
//! Not here: going online, and judging whether a file is sound.

use std::path::{Path, PathBuf};

use serde_json::Value as Json;
use tensformats::canonical::{CanonicalFile, CanonicalTensor, Metadata, Warning};
use tensformats::header::{self, FileHeader, TensorFormat, TensorHeader};
use tensformats::hf_dir::HfDirectory;
use tensformats::policy::{ReadOptions, ReadPolicy};
use tensformats::{Detected, Error, gguf};
use tensmath::DTypeId;
use tensmath::dtype::DTypeKind;

use crate::cli::{Going, Reading};
use crate::text::{self, clean};
use crate::value::{Value, flatten};
use crate::{fetch, online};

/// What a model is stored as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    /// A GGUF file, or the parts of one.
    Gguf,
    /// A safetensors file, or the parts of one.
    Safetensors,
    /// A Hugging Face model directory.
    Directory,
}

/// One tensor, as its file describes it.
#[derive(Debug, Clone)]
pub struct Tensor {
    /// Its name.
    pub name: String,
    /// Its number format. Every one is known in a model opened by [`Model::open`].
    pub format: TensorFormat,
    /// Its shape, outermost dimension first.
    pub shape: Vec<u64>,
    /// How many values it holds.
    pub params: u64,
    /// The size of its data; `None` where its format is not known and the file does not say.
    pub bytes: Option<u64>,
    /// Where its data begins in its file.
    pub offset: u64,
    /// Which of the model's files it is in.
    pub file: usize,
}

/// A model, opened.
#[derive(Debug)]
pub struct Model {
    /// What it is stored as.
    pub kind: Kind,
    /// The version of the format, where it has one.
    pub version: Option<u32>,
    /// The file or directory opened.
    pub path: PathBuf,
    /// Its weight files.
    pub files: Vec<PathBuf>,
    /// The size of its weight files together.
    pub file_bytes: u64,
    /// Its tensors, in the order of the files.
    pub tensors: Vec<Tensor>,
    /// What the readers found odd.
    pub warnings: Vec<String>,
    metadata: Metadata,
    config: Vec<(String, Json)>,
}

impl Tensor {
    /// The tensor the format library read from the file with that place in the model's list.
    pub fn new(tensor: &CanonicalTensor, file: usize) -> Tensor {
        Tensor {
            name: tensor.name.clone(),
            format: TensorFormat::Known(tensor.dtype),
            shape: tensor.shape.clone(),
            params: tensor.element_count(),
            bytes: Some(tensor.data.len() as u64),
            offset: tensor.data.offset() as u64,
            file,
        }
    }

    /// The tensor a file's header describes.
    fn from_header(tensor: &TensorHeader, file: usize) -> Tensor {
        Tensor {
            name: tensor.name.clone(),
            format: tensor.format.clone(),
            shape: tensor.shape.clone(),
            params: tensor.shape.iter().fold(1, |n, d| n.saturating_mul(*d)),
            bytes: tensor.len,
            offset: tensor.offset,
            file,
        }
    }

    /// The name of its number format as model files write it: `Q4_K`, `F16`, `BF16`. That of a format which is not known
    /// can come from the file, and is to be shown with care as its other text is.
    pub fn type_name(&self) -> &str {
        match &self.format {
            TensorFormat::Known(dtype) => type_name(*dtype),
            TensorFormat::Unknown { name, .. } => name,
        }
    }

    /// Its number format, to read its data with.
    ///
    /// # Errors
    ///
    /// A message when it is not known, which it is in every model opened by [`Model::open`].
    pub fn dtype(&self) -> Result<DTypeId, String> {
        match &self.format {
            TensorFormat::Known(dtype) => Ok(*dtype),
            TensorFormat::Unknown { name, .. } => {
                Err(format!("{}: the format {} is not known", text::clean(&self.name), text::clean(name)))
            }
        }
    }

    /// What kind of numbers it holds, if its format is known.
    pub fn number_kind(&self) -> Option<DTypeKind> {
        self.dtype().ok().map(|dtype| dtype.info().kind)
    }

    /// Its shape as `128256x2048`; `-` for a single value that has no dimensions.
    pub fn shape_text(&self) -> String {
        if self.shape.is_empty() {
            return "-".into();
        }
        self.shape.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
    }

    /// The average number of bits its values take; `None` when it has none, or its size is not known.
    pub fn bits(&self) -> Option<f64> {
        self.bytes.filter(|_| self.params > 0).map(|bytes| bytes as f64 * 8.0 / self.params as f64)
    }
}

/// The name a number format has in model files.
fn type_name(dtype: DTypeId) -> &'static str {
    dtype.ggml_type().map(|t| t.name).or_else(|| dtype.safetensors_name()).unwrap_or(dtype.info().name)
}

impl Model {
    /// Opens the model `name` names, to read its tensors.
    ///
    /// # Errors
    ///
    /// A message for the person when there is no such model, or it cannot be read, or not all of it.
    pub fn open(name: &str, reading: &Reading) -> Result<Model, String> {
        let (path, parts) = locate(name)?;
        Model::open_path(&path, &parts, reading, false)
    }

    /// Opens the model `name` names, to say what it holds. Of a single file only the header has to be there, and its tensors
    /// may be in formats that are not known.
    ///
    /// # Errors
    ///
    /// A message for the person when there is no such model, or its header cannot be read.
    pub fn look(name: &str, reading: &Reading, going: &Going) -> Result<Model, String> {
        // A file that is there is one, whatever its name looks like.
        if !Path::new(name).exists()
            && let Some(address) = online::address(name)
        {
            let address = address.map_err(|e| format!("{}: {e}", shown(name)))?;
            online::permit(&address, going).map_err(|e| format!("{}: {e}", clean(&address.file)))?;
            let path = PathBuf::from(shown(name));
            let (header, length) = fetch::header(&address, &path)?;
            let part = if reading.single { None } else { part_of(&header, &path) };
            let mut model = Model::from_header(&path, header, length);
            if let Some((number, count)) = part {
                let words = format!("this is part {number} of {count} of a split model, and only this part is shown");
                model.warnings.insert(0, words);
            }
            return Ok(model);
        }
        let (path, parts) = locate(name)?;
        Model::open_path(&path, &parts, reading, true)
    }

    /// Opens the file or directory at `path`. `parts` are the files of a split GGUF model whose names do not say so.
    fn open_path(path: &Path, parts: &[PathBuf], reading: &Reading, look: bool) -> Result<Model, String> {
        if path.is_dir() {
            return Model::open_directory(path);
        }
        if path.to_string_lossy().ends_with(".safetensors.index.json") {
            let directory = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            return Model::open_directory(directory);
        }
        // The parts of a split model are read whole: the rules by which they are joined ask for it. Most are known by their
        // names, which saves reading the first one's header twice.
        let named_part = !parts.is_empty() || part_paths(path).is_some_and(|paths| paths.len() > 1);
        if look && (reading.single || !named_part) {
            let header = header::read_file(path, &options()).map_err(|e| explain(path, e, &start_of(path)))?;
            let count = header.metadata.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1);
            if reading.single || count <= 1 {
                let length = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
                return Ok(Model::from_header(path, header, length));
            }
        }
        let first = tensformats::read_file(path, &options()).map_err(|e| explain(path, e, &start_of(path)))?;
        match tensformats::detect(path) {
            Ok(Detected::Gguf) => Model::from_gguf(path, first, parts, reading),
            _ => Model::from_safetensors(path, first, reading),
        }
    }

    fn from_gguf(path: &Path, first: CanonicalFile, parts: &[PathBuf], reading: &Reading) -> Result<Model, String> {
        let count = first.metadata.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1);
        if count <= 1 || reading.single {
            return Model::from_files(Kind::Gguf, path, vec![path.to_path_buf()], vec![first]);
        }
        if let Some(number) = first.metadata.get("split.no").and_then(|v| v.as_u64()).filter(|n| *n > 0) {
            let start = part_paths(path).map(|paths| format!(", {}", paths[0].display())).unwrap_or_default();
            let number = number + 1;
            return Err(format!(
                "{}: this is part {number} of {count} of a split model; give the first part{start}, or read just this \
                 file with --single",
                path.display()
            ));
        }
        // The library joins the parts and checks that they make one model.
        let (joined, counts) = gguf::join_parts_counted(first, path, parts, &options())
            .map_err(|e| format!("{}; --single reads just this file", explain(path, e, &start_of(path))))?;
        let paths = if parts.is_empty() { part_paths(path).unwrap_or_default() } else { parts.to_vec() };
        let mut model = Model::from_files(Kind::Gguf, path, paths, vec![joined])?;
        // The tensors are in the order of the parts.
        let files = counts.iter().enumerate().flat_map(|(file, count)| std::iter::repeat_n(file, *count));
        for (tensor, file) in model.tensors.iter_mut().zip(files) {
            tensor.file = file;
        }
        Ok(model)
    }

    /// The model a header describes, of a file `file_bytes` long.
    fn from_header(path: &Path, header: FileHeader, file_bytes: u64) -> Model {
        let mut warnings = messages(&header.warnings);
        if let Some(cut) = CutOff::of(&header, file_bytes) {
            warnings.insert(0, format!("{cut}; what it says of itself is still shown"));
        }
        Model {
            kind: if header.format_id == "gguf" { Kind::Gguf } else { Kind::Safetensors },
            version: header.version,
            path: path.to_path_buf(),
            files: vec![path.to_path_buf()],
            file_bytes,
            tensors: header.tensors.iter().map(|t| Tensor::from_header(t, 0)).collect(),
            warnings,
            metadata: header.metadata,
            config: Vec::new(),
        }
    }

    fn from_safetensors(path: &Path, first: CanonicalFile, reading: &Reading) -> Result<Model, String> {
        let paths = part_paths(path).unwrap_or_default();
        if paths.len() <= 1 || reading.single {
            return Model::from_files(Kind::Safetensors, path, vec![path.to_path_buf()], vec![first]);
        }
        if paths[0] != path {
            return Err(format!(
                "{}: this is one part of a split model; give the directory or the first part, {}, or read just this \
                 file with --single",
                path.display(),
                paths[0].display()
            ));
        }
        let mut files = vec![first];
        for part in &paths[1..] {
            if !part.is_file() {
                return Err(format!(
                    "{}: this part of the split model is missing; --single reads just the file given",
                    part.display()
                ));
            }
            files.push(tensformats::read_file(part, &options()).map_err(|e| explain(part, e, &start_of(part)))?);
        }
        Model::from_files(Kind::Safetensors, path, paths, files)
    }

    fn open_directory(path: &Path) -> Result<Model, String> {
        if !path.join("config.json").is_file() {
            return Err(no_config(path));
        }
        let directory = HfDirectory::open(path).map_err(|e| e.to_string())?;
        let weights = directory.read_weights(&options()).map_err(|e| e.to_string())?;
        let mut model = Model::from_files(Kind::Directory, path, directory.weight_files, weights.files)?;
        model.warnings.extend(messages(&weights.warnings));
        model.metadata = Metadata::new();
        model.config = flatten(&directory.config);
        Ok(model)
    }

    fn from_files(kind: Kind, path: &Path, paths: Vec<PathBuf>, files: Vec<CanonicalFile>) -> Result<Model, String> {
        let mut file_bytes = 0;
        for path in &paths {
            file_bytes += std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        }
        let tensors =
            files.iter().enumerate().flat_map(|(i, file)| file.tensors.iter().map(move |t| Tensor::new(t, i)));
        Ok(Model {
            kind,
            version: files[0].provenance.version,
            path: path.to_path_buf(),
            file_bytes,
            tensors: tensors.collect(),
            warnings: files.iter().flat_map(|f| messages(&f.provenance.warnings)).collect(),
            metadata: files.into_iter().next().map(|f| f.metadata).unwrap_or_default(),
            files: paths,
            config: Vec::new(),
        })
    }

    /// Its metadata, in the order of the file.
    pub fn keys(&self) -> impl Iterator<Item = (&str, Value<'_>)> {
        let typed = self.metadata.iter().map(|(k, v)| (k, Value::Typed(v)));
        typed.chain(self.config.iter().map(|(k, v)| (k.as_str(), Value::Json(v))))
    }

    /// The value of one key.
    pub fn get(&self, key: &str) -> Option<Value<'_>> {
        if let Some(value) = self.metadata.get(key) {
            return Some(Value::Typed(value));
        }
        self.config.iter().find(|(k, _)| k == key).map(|(_, v)| Value::Json(v))
    }

    /// The name of the format, as `GGUF 3`.
    pub fn format_name(&self) -> String {
        match (&self.kind, self.version) {
            (Kind::Gguf, Some(version)) => format!("GGUF {version}"),
            (Kind::Gguf, None) => "GGUF".into(),
            (Kind::Safetensors, _) => "safetensors".into(),
            (Kind::Directory, _) => "model directory".into(),
        }
    }

    /// The name of the file a tensor is in, without its directory.
    pub fn file_name(&self, tensor: &Tensor) -> String {
        base_name(&self.files[tensor.file])
    }

    /// How many values its tensors hold together.
    pub fn params(&self) -> u64 {
        self.tensors.iter().map(|t| t.params).fold(0, u64::saturating_add)
    }

    /// The size of its tensors together, if that of each is known.
    pub fn tensor_bytes(&self) -> Option<u64> {
        self.tensors.iter().try_fold(0u64, |sum, t| Some(sum.saturating_add(t.bytes?)))
    }

    /// The method by which its weights were packed (`gptq`, `bitsandbytes`, ...), when `config.json` names one. Such
    /// tensors do not hold one weight in each value.
    pub fn packed(&self) -> Option<String> {
        let method = ["quantization_config.quant_method", "text_config.quantization_config.quant_method"];
        method.iter().find_map(|key| self.get(key)?.as_str()).map(str::to_string)
    }

    /// Prints the readers' warnings to standard error: the first few, or all.
    pub fn show_warnings(&self, all: bool) {
        const FEW: usize = 3;
        let shown = if all { self.warnings.len() } else { FEW };
        for warning in self.warnings.iter().take(shown) {
            crate::out::warn(&format!("warning: {}: {}", self.path.display(), text::clean(warning)));
        }
        if self.warnings.len() > shown {
            crate::out::warn(&format!("{} more warnings; -v shows them", self.warnings.len() - shown));
        }
    }
}

/// What is missing from a file that is shorter than its header says.
pub struct CutOff {
    length: u64,
    needed: u64,
    lost: usize,
    tensors: usize,
    first: String,
}

impl CutOff {
    /// What a file of `length` bytes with this header has lost; `None` if nothing.
    pub fn of(header: &FileHeader, length: u64) -> Option<CutOff> {
        // Of a tensor whose size is not known, at least the beginning must be there.
        let end = |t: &TensorHeader| t.end().unwrap_or(t.offset);
        let lost: Vec<&TensorHeader> = header.tensors.iter().filter(|t| end(t) > length).collect();
        let first = lost.iter().min_by_key(|t| end(t))?.name.clone();
        Some(CutOff { length, needed: header.file_len(), lost: lost.len(), tensors: header.tensors.len(), first })
    }
}

impl std::fmt::Display for CutOff {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let CutOff { length, needed, lost, tensors, first } = self;
        let missing = text::size(needed - length);
        write!(
            f,
            "the file is cut off: it has {length} bytes and needs {needed}, so {missing} are missing; {lost} of {tensors} \
             tensors are lost, from {first} on"
        )
    }
}

/// The last part of a path, or all of it if it has none.
pub fn base_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// Reads what can be read, with warnings for the rest.
pub fn options() -> ReadOptions {
    ReadOptions { policy: ReadPolicy::Lenient, ..ReadOptions::default() }
}

fn messages(warnings: &[Warning]) -> Vec<String> {
    // The library says that a rule was let pass because the read is lenient; here every read is.
    warnings.iter().map(|w| w.message.replace(" (accepted because the read is lenient)", "")).collect()
}

/// The files of a split model whose name has the form `<prefix>-00001-of-00003<suffix>`, in order; `None` for any other
/// name.
pub fn part_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let name = path.file_name()?.to_str()?;
    let (stem, suffix) = name.rsplit_once('.')?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (prefix, number) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(number) || !digits(count) {
        return None;
    }
    // Five digits, so adding 1 to it cannot overflow.
    let count: u32 = count.parse().ok()?;
    let part = |i: u32| path.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.{suffix}"));
    // Nearly every program numbers the parts from 1. Some models on Hugging Face have theirs numbered from 0, which only a
    // part 0 shows; and of those, some give the number of the last part and not how many there are (0, 1 and 2 "of 2").
    let from_zero = part(0).exists();
    let last = if from_zero && !part(count).exists() { count.checked_sub(1)? } else { count };
    Some((u32::from(!from_zero)..=last).map(part).collect())
}

/// The file or directory `name` stands for: a path, or the name of a model on this machine. The list is of its parts, when
/// it is split and the names of its files do not show it.
///
/// # Errors
///
/// A message for the person when there is none, or more than one.
pub fn locate(name: &str) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let path = Path::new(name);
    if path.exists() { Ok((path.to_path_buf(), Vec::new())) } else { find(name) }
}

/// What the format library says is wrong, on one line and without the path it begins with.
pub fn plain_message(error: &Error) -> String {
    match error {
        Error::Malformed { detail, .. } | Error::Unsupported { detail, .. } | Error::RuleViolation { detail, .. } => {
            detail.clone()
        }
        other => other.to_string(),
    }
}

/// An address as it is shown: without what follows a question mark, which can hold a key.
fn shown(address: &str) -> String {
    clean(address.split(['?', '#']).next().unwrap_or_default()).into_owned()
}

/// Finds a model on this machine by name: its file or directory, and its parts when their names do not show them.
fn find(name: &str) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let missing = || format!("{name}: no such file or directory");
    if name.contains("://") {
        return Err(format!(
            "{}: this needs the whole file, so download it first; only info, ls, get, recipe and diff --header read an \
             address",
            shown(name)
        ));
    }
    let lower = name.to_lowercase();
    let is_path = name.starts_with(['.', '/', '~', '\\']) || name.ends_with('/') || name.is_empty();
    if is_path || [".gguf", ".safetensors", ".json"].iter().any(|end| lower.ends_with(end)) {
        return Err(missing());
    }
    let mut library = tenstag::Library::open().map_err(|e| e.to_string())?;
    // A repository (ORG/NAME, with :QUANT or @REVISION) and a nickname from tenstag's settings have one meaning.
    let known = tenstag::HubRef::parse(name).is_some() || library.locations().names.contains_key(name);
    if known && let Ok(entry) = library.resolve(name) {
        return Ok((entry.path, entry.parts));
    }
    // DECISION: words are looked for in the models' names here, and not by tenstag's own search, which also looks at
    // tags: for that it reads part of every model on the machine and writes what it learns to its cache. Too much for a
    // command that only looks at one file.
    let words: Vec<String> = lower.split_whitespace().map(str::to_string).collect();
    let entries = library.entries();
    let exact: Vec<_> = entries.iter().filter(|e| e.id.eq_ignore_ascii_case(name)).collect();
    let found = if exact.is_empty() {
        entries.iter().filter(|e| words.iter().all(|w| e.id.to_lowercase().contains(w.as_str()))).collect()
    } else {
        exact
    };
    match found.as_slice() {
        [] => Err(format!("{}, and no model on this machine has that name", missing())),
        [entry] => Ok((entry.path.clone(), entry.parts.clone())),
        many => {
            const SHOWN: usize = 10;
            let mut message = format!("{name}: {} models on this machine match; give more of the name:", many.len());
            for entry in many.iter().take(SHOWN) {
                message.push_str(&format!("\n  {}", text::clean(&entry.id)));
            }
            if many.len() > SHOWN {
                message.push_str(&format!("\n  and {} more", many.len() - SHOWN));
            }
            Err(message)
        }
    }
}

/// The message for a file that could not be read. Files that are commonly taken for models by mistake are named.
///
/// `start` is how the file begins.
pub fn explain(path: &Path, error: Error, start: &[u8]) -> String {
    let shown = path.display();
    match &error {
        Error::UnknownFormat { .. } => match not_a_model(start) {
            Some(why) => format!("{shown}: {why}"),
            None => format!("{shown}: not a GGUF or safetensors file"),
        },
        Error::RuleViolation { rule, detail, .. }
            if ["gguf-data-in-file", "safetensors-data-tiles", "gguf-length-fits"].contains(&rule.id)
                // `check` needs the whole file.
                && !path.to_string_lossy().contains("://") =>
        {
            format!("{shown}: {}\n  the file may be cut off: tenskit check says more", text::clean(detail))
        }
        // A message may quote the file, but its own line breaks are the library's.
        _ => text::visible(&error.to_string()).into_owned(),
    }
}

/// The first bytes of the file at `path`, for [`not_a_model`].
pub fn start_of(path: &Path) -> Vec<u8> {
    use std::io::Read;
    let mut start = Vec::new();
    // A file that cannot be read has been said to be so already.
    let _ = std::fs::File::open(path).and_then(|file| file.take(512).read_to_end(&mut start));
    start
}

/// Which part of a split model a file is, and of how many: by what it says, or else by its name.
fn part_of(header: &FileHeader, path: &Path) -> Option<(u64, u64)> {
    let number = |key: &str| header.metadata.get(key).and_then(|v| v.as_u64());
    if let Some(count) = number("split.count").filter(|n| *n > 1) {
        return Some((number("split.no").unwrap_or(0).saturating_add(1), count));
    }
    let paths = part_paths(path).filter(|paths| paths.len() > 1)?;
    let at = paths.iter().position(|p| p == path)?;
    Some((at as u64 + 1, paths.len() as u64))
}

/// What a file that is no model probably is, told by how it begins.
pub fn not_a_model(start: &[u8]) -> Option<&'static str> {
    let head = &start[..start.len().min(512)];
    let start = String::from_utf8_lossy(head).trim_start().to_lowercase();
    if head.is_empty() {
        Some("the file is empty; the download may have failed")
    } else if start.starts_with("version https://git-lfs.github.com/") {
        Some("this is a Git LFS pointer, not the model itself; run \"git lfs pull\" where it was cloned")
    } else if start.starts_with("<!doctype") || start.starts_with("<html") || start.starts_with("<?xml") {
        Some("this is a web page, not a model; the download address may be wrong, or may need you to log in")
    } else if head.iter().all(|&b| b == 0) {
        Some("the file begins with zeros; the download may not have finished")
    } else {
        None
    }
}

/// The message for a directory without a `config.json`: which of its files could be given instead.
fn no_config(path: &Path) -> String {
    let mut names: Vec<String> = std::fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.ends_with(".gguf") || name.ends_with(".safetensors"))
        .collect();
    names.sort();
    let shown = path.display();
    if names.is_empty() {
        return format!("{shown}: this directory has no config.json and no model files");
    }
    const SHOWN: usize = 10;
    let mut message = format!("{shown}: this directory has no config.json; give one of its files:");
    for name in names.iter().take(SHOWN) {
        message.push_str(&format!("\n  {}", text::clean(name)));
    }
    if names.len() > SHOWN {
        message.push_str(&format!("\n  and {} more", names.len() - SHOWN));
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_of_a_split_model() {
        let parts = part_paths(Path::new("d/m-00002-of-00003.gguf")).unwrap();
        let want = ["d/m-00001-of-00003.gguf", "d/m-00002-of-00003.gguf", "d/m-00003-of-00003.gguf"];
        assert_eq!(parts, want.map(PathBuf::from));
        assert_eq!(part_paths(Path::new("model.safetensors")), None);
        assert_eq!(part_paths(Path::new("a-1-of-3.gguf")), None);
    }
}
