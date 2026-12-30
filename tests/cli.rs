//! # The program, run as a person would
//!
//! Each test makes the small files it needs, runs `tenskit` on them, and looks at its output and exit code. No model file
//! is needed.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The program under test: the one Cargo built, or the one TENSKIT names by its whole path, which is how a release's
/// builds are tried before they are published.
fn program() -> PathBuf {
    std::env::var_os("TENSKIT").map_or_else(|| env!("CARGO_BIN_EXE_tenskit").into(), PathBuf::from)
}

/// A directory of its own for one test, removed when the test ends.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = std::env::temp_dir().join(format!("tenskit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Dir(path)
    }

    fn file(&self, name: &str, bytes: impl AsRef<[u8]>) -> &Dir {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
        self
    }

    /// Runs tenskit in the directory, with a home of its own so that the models of this machine are not seen.
    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(program());
        command.args(args).current_dir(&self.0);
        for name in ["HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"] {
            command.env(name, self.0.join("home"));
        }
        for name in ["HF_HOME", "HF_HUB_CACHE", "LLAMA_CACHE", "OLLAMA_MODELS", "NO_COLOR"].into_iter().chain([
            "ALL_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "https_proxy",
        ]) {
            command.env_remove(name);
        }
        command
    }

    /// What it prints when it succeeds.
    fn out(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    }

    /// What it says on standard error when it ends with `code`.
    fn fails(&self, code: i32, args: &[&str]) -> String {
        let output = self.run(args);
        let said = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(code), "{args:?}: {said}");
        said
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes(), s.as_bytes()].concat()
}

/// A metadata value: GGUF's type code and its bytes.
enum Meta<'a> {
    U16(u16),
    U32(u32),
    I32(i32),
    Text(&'a str),
    Texts(&'a [&'a str]),
}

/// A GGUF file. Tensors are given by name, format code (0 is F32, 1 F16, 12 Q4_K) and shape, innermost dimension first.
fn gguf(keys: &[(&str, Meta)], tensors: &[(&str, u32, &[u64])]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((keys.len() as u64).to_le_bytes());
    for (key, value) in keys {
        out.extend(text(key));
        let (code, bytes) = match value {
            Meta::U16(v) => (2u32, v.to_le_bytes().to_vec()),
            Meta::U32(v) => (4, v.to_le_bytes().to_vec()),
            Meta::I32(v) => (5, v.to_le_bytes().to_vec()),
            Meta::Text(v) => (8, text(v)),
            Meta::Texts(v) => {
                let mut bytes = 8u32.to_le_bytes().to_vec();
                bytes.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|v| bytes.extend(text(v)));
                (9, bytes)
            }
        };
        out.extend(code.to_le_bytes());
        out.extend(bytes);
    }
    let mut offset = 0;
    for (name, format, shape) in tensors {
        out.extend(text(name));
        out.extend((shape.len() as u32).to_le_bytes());
        shape.iter().for_each(|n| out.extend(n.to_le_bytes()));
        out.extend(format.to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        let values = shape.iter().product::<u64>() as usize;
        let bytes = match format {
            0 => values * 4,
            1 => values * 2,
            12 => values / 256 * 144,
            other => panic!("no size for format {other}"),
        };
        offset += bytes.next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32) + offset, 0);
    out
}

/// A model of three layers whose middle layer is in F16.
fn small() -> Vec<u8> {
    gguf(
        &[
            ("general.architecture", Meta::Text("llama")),
            ("general.name", Meta::Text("Small")),
            ("general.quantization_version", Meta::U32(2)),
            ("general.file_type", Meta::U32(15)),
            ("llama.block_count", Meta::U32(3)),
            ("llama.context_length", Meta::U32(4096)),
            ("tokenizer.ggml.model", Meta::Text("gpt2")),
            ("tokenizer.ggml.tokens", Meta::Texts(&["a", "b\nc", "\\n"])),
            ("tokenizer.chat_template", Meta::Text("{{ messages }}\n{{ tools }}")),
            ("tokenizer.chat_template.rag", Meta::Text("other")),
        ],
        &[
            ("token_embd.weight", 1, &[256, 8]),
            ("blk.0.attn_q.weight", 12, &[256, 4]),
            ("blk.0.attn_norm.weight", 0, &[256]),
            ("blk.1.attn_q.weight", 1, &[256, 4]),
            ("blk.1.attn_norm.weight", 0, &[256]),
            ("blk.2.attn_q.weight", 12, &[256, 4]),
            ("blk.2.attn_norm.weight", 0, &[256]),
        ],
    )
}

fn safetensors(metadata: &str, tensors: &[(&str, &[u64])]) -> Vec<u8> {
    let mut header = format!("{{\"__metadata__\":{metadata}");
    let mut at = 0;
    for (name, shape) in tensors {
        let end = at + shape.iter().product::<u64>() * 4;
        header
            .push_str(&format!(",\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{at},{end}]}}"));
        at = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out.resize(out.len() + at as usize, 0);
    out
}

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn info_says_what_a_model_is() {
    let dir = Dir::new("info");
    dir.file("small.gguf", small());
    let out = dir.out(&["info", "--table", "small.gguf"]);
    for line in [
        "Name           Small",
        "Architecture   llama, 3 layers, context 4096",
        "Parameters     5.89K in 7 tensors",
        "File type      Q4_K_M, as the file says",
        "Tokenizer      gpt2, 3 tokens",
        "Chat template  default (26 B, mentions tools), rag (5 B)",
    ] {
        assert!(out.lines().any(|l| l == line), "no line {line:?} in\n{out}");
    }
    let line = dir.out(&["info", "-1", "small.gguf"]);
    let size = small().len();
    // 5888 values in 4096 + 1152 + 3072 + 2048 bytes.
    let bits = 10_368.0 * 8.0 / 5888.0;
    assert_eq!(line, format!("small.gguf\tllama\t5888\tQ4_K_M\t{bits:.2}\t{size}\n"));

    let value = json(&dir.out(&["info", "--json", "-m", "small.gguf"]));
    let model = &value["models"][0];
    assert_eq!((&value["format"], &model["params"], &model["context_length"]), (&1.into(), &5888.into(), &4096.into()));
    assert_eq!(model["chat_templates"], serde_json::json!(["default", "rag"]));
    assert_eq!(model["metadata"]["tokenizer.ggml.tokens"][1], "b\nc");
    assert_eq!(model["packed_with"], serde_json::Value::Null);
}

#[test]
fn one_bad_file_does_not_hide_the_others() {
    let dir = Dir::new("others");
    dir.file("a.gguf", b"").file("b.gguf", small());
    let output = dir.run(&["info", "-1", "a.gguf", "b.gguf", "c.gguf"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stdout).starts_with("b.gguf\tllama\t"));
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("a.gguf: the file is empty") && said.contains("c.gguf: no such file"), "{said}");
}

#[test]
fn ls_lists_chosen_tensors() {
    let dir = Dir::new("ls");
    dir.file("small.gguf", small());
    assert_eq!(dir.out(&["ls", "small.gguf"]).lines().count(), 7);
    assert_eq!(
        dir.out(&["ls", "small.gguf", "blk.*.attn_q.weight"]),
        "blk.0.attn_q.weight\tQ4_K\t4x256\t576\nblk.1.attn_q.weight\tF16\t4x256\t2048\nblk.2.attn_q.weight\tQ4_K\t4x256\t576\n"
    );
    assert_eq!(
        dir.out(&["ls", "--blocks", "1-2", "--type", "q4*", "--columns", "name", "small.gguf"]),
        "blk.2.attn_q.weight\n"
    );
    assert_eq!(dir.out(&["ls", "-E", "--columns", "name", "small.gguf", "0.*norm"]), "blk.0.attn_norm.weight\n");
    let largest = dir.out(&["ls", "--sort", "size", "-r", "--columns", "name,size", "small.gguf"]);
    assert!(largest.starts_with("token_embd.weight\t4096\nblk.1.attn_q.weight\t2048\n"), "{largest}");
    let long = json(&dir.out(&["ls", "--json", "small.gguf", "blk.1.attn_q.weight"]));
    let tensor = &long["tensors"][0];
    assert_eq!((&tensor["shape"], &tensor["bytes"]), (&serde_json::json!([4, 256]), &2048.into()));
    assert_eq!(dir.fails(1, &["ls", "small.gguf", "nothing"]), "tenskit: small.gguf: no tensor matches\n");
    dir.fails(2, &["ls", "small.gguf", "a[b"]);
    dir.fails(2, &["ls", "small.gguf", "--no-such-option"]);
}

/// A folded name, given back as a pattern, chooses the tensors it stands for.
#[test]
fn a_folded_name_is_a_pattern() {
    let dir = Dir::new("fold");
    dir.file("small.gguf", small());
    let folded = dir.out(&["ls", "-f", "--columns", "name,type", "small.gguf"]);
    assert_eq!(
        folded,
        "token_embd.weight\tF16\t1\nblk.{0,2}.attn_q.weight\tQ4_K\t2\nblk.{0-2}.attn_norm.weight\tF32\t3\nblk.1.attn_q.weight\tF16\t1\n"
    );
    for line in folded.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let listed = dir.out(&["ls", "small.gguf", fields[0]]);
        assert_eq!(listed.lines().count().to_string(), fields[2], "{line}");
    }
}

#[test]
fn get_prints_one_value_alone() {
    let dir = Dir::new("get");
    dir.file("small.gguf", small());
    assert_eq!(dir.out(&["get", "small.gguf", "llama.context_length"]), "4096\n");
    assert_eq!(dir.out(&["get", "small.gguf", "tokenizer.ggml.tokens"]), "a\nb\\nc\n\\\\n\n");
    assert_eq!(dir.out(&["get", "small.gguf", "llama.*"]), "llama.block_count\t3\nllama.context_length\t4096\n");
    assert_eq!(dir.out(&["get", "small.gguf"]).lines().count(), 10);
    let said = dir.fails(1, &["get", "small.gguf", "context_length"]);
    assert_eq!(said, "tenskit: small.gguf: no key context_length; there is llama.context_length\n");
    // What there is, is printed, and the exit code still says that something is missing.
    let output = dir.run(&["get", "small.gguf", "general.name", "nope"]);
    assert_eq!((output.status.code(), output.stdout.as_slice()), (Some(1), b"general.name\tSmall\n".as_slice()));
}

#[test]
fn the_chat_template_is_found_wherever_it_is() {
    let dir = Dir::new("template");
    dir.file("small.gguf", small());
    // Exactly the text, with no line break added.
    assert_eq!(dir.out(&["get", "--chat-template", "small.gguf"]), "{{ messages }}\n{{ tools }}");
    assert_eq!(dir.out(&["get", "--chat-template=rag", "small.gguf"]), "other");
    let said = dir.fails(1, &["get", "--chat-template=x", "small.gguf"]);
    assert!(said.ends_with("no chat template named x; there is default, rag\n"), "{said}");

    let weights = safetensors("{}", &[("w", &[2])]);
    dir.file("m/config.json", "{}").file("m/model.safetensors", weights);
    assert!(dir.fails(1, &["get", "--chat-template", "m"]).contains("it has no chat template"));
    dir.file("m/tokenizer_config.json", r#"{"chat_template": "old"}"#);
    assert_eq!(dir.out(&["get", "--chat-template", "m"]), "old");
    dir.file("m/tokenizer_config.json", r#"{"chat_template": [{"name": "tool_use", "template": "t"}]}"#);
    assert_eq!(dir.out(&["get", "--chat-template=tool_use", "m"]), "t");
    dir.file("m/chat_template.jinja", "new").file("m/additional_chat_templates/rag.jinja", "r");
    assert_eq!(dir.out(&["get", "--chat-template", "m"]), "new");
    assert_eq!(dir.out(&["get", "--chat-template=rag", "m"]), "r");
}

#[test]
fn model_directories_and_split_models() {
    let dir = Dir::new("directory");
    dir.file("m/config.json", r#"{"architectures": ["LlamaForCausalLM"], "text_config": {"num_hidden_layers": 2}}"#)
        .file("m/model-00001-of-00002.safetensors", safetensors("{}", &[("model.layers.0.w", &[2, 3])]))
        .file("m/model-00002-of-00002.safetensors", safetensors("{}", &[("model.layers.1.w", &[2, 3])]))
        .file(
            "m/model.safetensors.index.json",
            r#"{"weight_map": {"model.layers.0.w": "model-00001-of-00002.safetensors", "model.layers.1.w": "model-00002-of-00002.safetensors"}}"#,
        );
    let both = "model.layers.{0-1}.w\tF32\t2x3\t24\t2\n";
    assert_eq!(dir.out(&["ls", "-f", "m"]), both);
    assert_eq!(dir.out(&["ls", "-f", "m/model.safetensors.index.json"]), both);
    assert_eq!(dir.out(&["ls", "-f", "m/model-00001-of-00002.safetensors"]), both);
    assert_eq!(dir.out(&["ls", "--single", "m/model-00001-of-00002.safetensors"]).lines().count(), 1);
    let said = dir.fails(2, &["ls", "m/model-00002-of-00002.safetensors"]);
    assert!(said.contains("give the directory or the first part"), "{said}");
    assert_eq!(dir.out(&["get", "m", "text_config.num_hidden_layers"]), "2\n");
    assert!(dir.out(&["info", "--table", "m"]).contains("LlamaForCausalLM, 2 layers"));

    // A GGUF model whose first part holds only the metadata, as llama-gguf-split can write it.
    let part = |number: u16, tensors: &[(&str, u32, &[u64])]| {
        gguf(
            &[
                ("general.architecture", Meta::Text("llama")),
                ("split.no", Meta::U16(number)),
                ("split.count", Meta::U16(2)),
                ("split.tensors.count", Meta::I32(1)),
            ],
            tensors,
        )
    };
    dir.file("s-00001-of-00002.gguf", part(0, &[])).file("s-00002-of-00002.gguf", part(1, &[("w", 0, &[4])]));
    assert_eq!(dir.out(&["ls", "--columns", "name,file", "s-00001-of-00002.gguf"]), "w\ts-00002-of-00002.gguf\n");
    assert!(dir.fails(2, &["ls", "s-00002-of-00002.gguf"]).contains("this is part 2 of 2 of a split model"));
    // A shell's *.gguf names every part, and the model is shown once.
    assert_eq!(dir.out(&["info", "-1", "s-00001-of-00002.gguf", "s-00002-of-00002.gguf"]).lines().count(), 1);
    std::fs::remove_file(dir.0.join("s-00002-of-00002.gguf")).unwrap();
    assert!(dir.fails(2, &["ls", "s-00001-of-00002.gguf"]).contains("missing"));
}

#[test]
fn recipe_describes_the_mix() {
    let dir = Dir::new("recipe");
    dir.file("small.gguf", small()).file("w.safetensors", safetensors("{}", &[("w", &[2])]));
    let recipe = dir.out(&["recipe", "small.gguf"]);
    let rules: Vec<&str> = recipe.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(rules, ["default = F16", "attn_q @ 0,2 = Q4_K", "file_type = Q4_K_M"]);
    dir.fails(2, &["recipe", "w.safetensors"]);
}

#[test]
fn files_that_are_not_models_are_named() {
    let dir = Dir::new("not-models");
    dir.file("lfs.safetensors", "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 5\n")
        .file("page.gguf", "<!DOCTYPE html><html></html>")
        .file("zeros.gguf", [0; 64])
        .file("other.gguf", "some text")
        .file("folder/a.gguf", small());
    for (name, words) in [
        ("lfs.safetensors", "Git LFS pointer"),
        ("page.gguf", "web page"),
        ("zeros.gguf", "begins with zeros"),
        ("other.gguf", "not a GGUF or safetensors file"),
        ("folder", "give one of its files:\n  a.gguf"),
        ("missing.gguf", "no such file or directory"),
        ("https://example.com/a.gguf", "--online allows it"),
        ("no such model", "no model on this machine has that name"),
    ] {
        let said = dir.fails(2, &["info", name]);
        assert!(said.starts_with("tenskit: ") && said.contains(words), "{name}: {said}");
    }
}

/// A download that stopped can be looked into, and says so; its weights are not read.
#[test]
fn a_file_that_was_cut_off_still_says_what_it_is() {
    let dir = Dir::new("cut");
    let whole = small();
    dir.file("whole.gguf", &whole).file("cut.gguf", &whole[..whole.len() - 100]);
    for args in [&["info", "-m"][..], &["ls", "-l"], &["get"], &["recipe"]] {
        let run = |name: &str| {
            let output = dir.run(&[args, &[name]].concat());
            let said = String::from_utf8(output.stderr).unwrap();
            assert_eq!(output.status.code(), Some(0), "{args:?} {name}: {said}");
            let out = String::from_utf8(output.stdout).unwrap().replace("whole.gguf", "cut.gguf");
            (out.replace(&whole.len().to_string(), &(whole.len() - 100).to_string()), said)
        };
        let ((out, silent), (cut, said)) = (run("whole.gguf"), run("cut.gguf"));
        assert_eq!((&cut, silent.as_str()), (&out, ""), "{args:?}");
        assert!(
            said.contains("so 100 B are missing; 1 of 7 tensors are lost, from blk.2.attn_norm.weight on"),
            "{said}"
        );
    }
    assert!(dir.out(&["diff", "--header", "whole.gguf", "cut.gguf"]).contains("the same"));
    for args in [&["stats", "cut.gguf"][..], &["hash", "cut.gguf"], &["cat", "cut.gguf", "token_embd.weight"]] {
        let said = dir.fails(2, args);
        assert!(said.contains("the file may be cut off: tenskit check says more"), "{args:?}: {said}");
    }
    dir.fails(2, &["diff", "whole.gguf", "cut.gguf"]);
}

/// A tensor in a format that only a fork of llama.cpp writes does not hide the others.
#[test]
fn a_format_that_is_not_known_is_shown_as_such() {
    let dir = Dir::new("unknown");
    // 142 is a code that ggml does not have; the size is worked out as if it were F16.
    let known = [("general.architecture", Meta::Text("llama"))];
    let tensors: [(&str, u32, &[u64]); 2] =
        [("blk.0.attn_q.weight", 1, &[64, 64]), ("blk.0.attn_norm.weight", 0, &[64])];
    let mut bytes = gguf(&known, &tensors);
    let name = b"blk.0.attn_q.weight";
    let at = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4 + 16;
    bytes[at..at + 4].copy_from_slice(&142u32.to_le_bytes());
    dir.file("new.gguf", &bytes).file("known.gguf", gguf(&known, &tensors));

    let list = json(&dir.out(&["ls", "--json", "new.gguf"]));
    assert_eq!((&list["tensors"][0]["bytes"], &list["tensors"][1]["bytes"]), (&serde_json::Value::Null, &256.into()));
    let unknown = list["tensors"][0]["type"].as_str().unwrap().to_string();
    let total = dir.out(&["ls", "--total", "new.gguf"]);
    assert!(total.starts_with(&format!("blk.0.attn_q.weight\t{unknown}\t64x64\t-\n")), "{total}");
    assert!(total.ends_with("total\t2\t4160\t-\n"), "{total}");
    let info = dir.out(&["info", "new.gguf"]);
    assert!(info.contains(&format!("Types\t{unknown} in 1 tensors, F32 in 1 tensors\n")), "{info}");
    assert!(dir.out(&["info", "-1", "new.gguf"]).contains(&format!("\t{unknown}\t-\t")));
    dir.fails(1, &["diff", "--header", "new.gguf", "known.gguf"]);
    dir.out(&["diff", "--header", "new.gguf", "new.gguf"]);
    assert!(dir.fails(2, &["recipe", "new.gguf"]).contains("a recipe cannot ask for it"));
    dir.fails(2, &["stats", "new.gguf"]);
    let output = dir.run(&["check", "new.gguf"]);
    assert!(output.status.code() == Some(1) && String::from_utf8_lossy(&output.stdout).contains("gguf-tensor-type"));
}

/// Text in a file must not reach a terminal as a command, nor break the one item on each line.
#[test]
fn control_characters_are_shown_and_not_sent() {
    let dir = Dir::new("escapes");
    let keys = [("general.architecture", Meta::Text("llama")), ("general.name", Meta::Text("a\x1b]0;b\x07\tc\nd"))];
    dir.file("bad.gguf", gguf(&keys, &[("x\x1b[2J\ty", 0, &[4])]));
    for args in
        [&["info", "bad.gguf"][..], &["info", "-m", "--table", "bad.gguf"], &["ls", "bad.gguf"], &["get", "bad.gguf"]]
    {
        let out = dir.out(args);
        assert!(!out.contains('\x1b') && !out.contains('\x07'), "{args:?}: {out:?}");
    }
    assert_eq!(dir.out(&["ls", "bad.gguf"]).split('\t').count(), 4);
}

#[test]
fn a_model_is_found_by_name_and_nothing_is_written() {
    let dir = Dir::new("names");
    let snapshot =
        "home/.cache/huggingface/hub/models--org--small-GGUF/snapshots/0123456789012345678901234567890123456789";
    dir.file(&format!("{snapshot}/small-Q4_K_M.gguf"), small())
        .file(&format!("{snapshot}/small-F16.gguf"), small())
        .file(
            "home/.cache/huggingface/hub/models--org--small-GGUF/refs/main",
            "0123456789012345678901234567890123456789",
        );
    let list = |root: &Path| {
        let mut found = Vec::new();
        let mut open = vec![root.to_path_buf()];
        while let Some(path) = open.pop() {
            for entry in std::fs::read_dir(path).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    open.push(path.clone())
                }
                found.push(path);
            }
        }
        found.sort();
        found
    };
    let before = list(&dir.0);
    let cache = dir.0.join("home/.cache/huggingface");
    let run = |args: &[&str]| {
        let output = dir.command(args).env("HF_HOME", &cache).output().unwrap();
        (output.status.code(), String::from_utf8_lossy(&[output.stdout, output.stderr].concat()).into_owned())
    };
    let (code, said) = run(&["info", "-1", "org/small-GGUF:Q4_K_M"]);
    assert!(code == Some(0) && said.contains("small-Q4_K_M.gguf\tllama"), "{said}");
    let (code, said) = run(&["info", "-1", "small f16"]);
    assert!(code == Some(0) && said.contains("small-F16.gguf\tllama"), "{said}");
    let (code, said) = run(&["info", "-1", "small"]);
    assert!(code == Some(2) && said.contains("2 models on this machine match"), "{said}");
    assert_eq!(list(&dir.0), before, "looking a model up must write nothing");
}

/// `tenskit ls ... | head` ends without a complaint.
#[test]
fn a_reader_that_stops_early_is_no_error() {
    let dir = Dir::new("pipe");
    let names: Vec<String> = (0..20_000).map(|n| format!("blk.{n}.a_long_enough_name.weight")).collect();
    let tensors: Vec<(&str, u32, &[u64])> = names.iter().map(|n| (n.as_str(), 0, &[8u64][..])).collect();
    dir.file("many.gguf", gguf(&[("general.architecture", Meta::Text("llama"))], &tensors));
    let mut child = dir
        .command(&["ls", "many.gguf"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    assert_eq!((output.status.code(), output.stderr.as_slice()), (Some(0), b"".as_slice()));
}

#[test]
fn help_and_completions() {
    let dir = Dir::new("help");
    assert!(dir.out(&["help", "ls"]).contains("--fold"));
    assert!(dir.out(&["help"]).contains("recipe"));
    assert!(dir.out(&["completions", "bash"]).contains("--chat-template"));
    assert_eq!(dir.out(&["--version"]).trim(), concat!("tenskit ", env!("CARGO_PKG_VERSION")));
    dir.fails(2, &["help", "nothing"]);
    dir.fails(2, &["nothing"]);
}

#[test]
fn check_says_ok_or_what_is_wrong() {
    let dir = Dir::new("check");
    let whole = small();
    // The last tensor is 1024 bytes long, so both it and the one before it lose something.
    dir.file("ok.gguf", &whole)
        .file("cut.gguf", &whole[..whole.len() - 1100])
        .file("extra.gguf", [&whole[..], b"more"].concat())
        .file("lfs.gguf", "version https://git-lfs.github.com/spec/v1\n")
        .file("begun.gguf", &whole)
        .file("begun.gguf.aria2", "");
    assert_eq!(dir.out(&["check", "ok.gguf"]), "ok.gguf: ok\n");
    let said = |name: &str, code: i32| {
        let output = dir.run(&["check", name]);
        assert_eq!(output.status.code(), Some(code), "{name}");
        String::from_utf8(output.stdout).unwrap()
    };
    let length = whole.len();
    assert_eq!(
        said("cut.gguf", 1),
        format!(
            "cut.gguf: error: cut-off: the file is cut off: it has {} bytes and needs {length}, so 1.07 KiB are missing; 2 of \
             7 tensors are lost, from blk.2.attn_q.weight on\n",
            length - 1100
        )
    );
    assert_eq!(said("extra.gguf", 0), "extra.gguf: warning: extra-data: 4 bytes follow the last tensor\n");
    assert!(said("lfs.gguf", 1).starts_with("lfs.gguf: error: not-a-model: this is a Git LFS pointer"));
    assert!(said("begun.gguf", 0).contains("warning: unfinished-download: begun.gguf.aria2"));
    dir.fails(1, &["check", "--strict", "extra.gguf"]);
    // A file that is not there is not a broken one, and does not hide what is found about the others.
    let output = dir.run(&["check", "none.gguf", "lfs.gguf", "ok.gguf"]);
    assert_eq!((output.status.code(), String::from_utf8_lossy(&output.stdout).lines().count()), (Some(2), 2));
    let value = json(&String::from_utf8(dir.run(&["check", "--json", "cut.gguf", "ok.gguf"]).stdout).unwrap());
    assert_eq!(
        (&value["files"][0]["findings"][0]["rule"], &value["files"][1]["ok"]),
        (&"cut-off".into(), &true.into())
    );
    assert!(dir.out(&["check", "--explain", "cut-off"]).contains("What to do: "));
    dir.fails(2, &["check", "--explain", "nothing"]);

    let whole = safetensors("{}", &[("a", &[2]), ("b", &[2])]);
    dir.file("cut.safetensors", &whole[..whole.len() - 2]);
    assert!(said("cut.safetensors", 1).contains("so 2 B are missing; 1 of 2 tensors are lost, from b on"));
    // Not even the header is there.
    dir.file("begun.safetensors", &whole[..20])
        .file("begun20.gguf", &small()[..20])
        .file("begun200.gguf", &small()[..200]);
    for name in ["begun.safetensors", "begun20.gguf", "begun200.gguf"] {
        let said = said(name, 1);
        assert!(said.contains("error: cut-off: the file ends inside its header"), "{said}");
    }
}

/// Several faults in one file are told in one run.
#[test]
fn check_does_not_stop_at_the_first_fault() {
    let dir = Dir::new("faults");
    let long = "n".repeat(70);
    let names: Vec<String> = (0..5).map(|n| format!("{long}{n}")).collect();
    let mut tensors: Vec<(&str, u32, &[u64])> = names.iter().map(|n| (n.as_str(), 0, &[8u64][..])).collect();
    tensors.push(("x", 0, &[8]));
    tensors.push(("x", 0, &[8]));
    dir.file("bad.gguf", gguf(&[], &tensors));
    let output = dir.run(&["check", "bad.gguf"]);
    let out = String::from_utf8(output.stdout).unwrap();
    let count = |rule: &str| out.lines().filter(|l| l.contains(rule)).count();
    let found = (count("gguf-name-length"), count("gguf-unique-names"), count("gguf-general-keys"));
    assert_eq!(found, (3, 1, 1), "{out}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("2 more of gguf-name-length; -v shows them"));
    let all = String::from_utf8(dir.run(&["check", "-v", "bad.gguf"]).stdout).unwrap();
    assert_eq!(all.lines().filter(|l| l.contains("gguf-name-length")).count(), 5);
}

#[test]
fn check_looks_at_every_part() {
    let dir = Dir::new("parts");
    let part = |number: u16, tensors: &[(&str, u32, &[u64])]| {
        let mut keys =
            vec![("split.no", Meta::U16(number)), ("split.count", Meta::U16(2)), ("split.tensors.count", Meta::I32(2))];
        if number == 0 {
            keys.push(("general.architecture", Meta::Text("llama")));
        }
        gguf(&keys, tensors)
    };
    let (one, two) = ("s-00001-of-00002.gguf", "s-00002-of-00002.gguf");
    dir.file(one, part(0, &[("a", 0, &[8])])).file(two, part(1, &[("b", 0, &[8])]));
    assert_eq!(dir.out(&["check", one]), format!("{one}: ok\n{two}: ok\n"));
    assert_eq!(dir.out(&["check", one, two]), format!("{one}: ok\n{two}: ok\n"), "each part once");
    assert_eq!(dir.out(&["check", two]), format!("{two}: ok\n"), "a later part alone");
    dir.file(two, part(1, &[("a", 0, &[8])]));
    let output = dir.run(&["check", one]);
    assert!(String::from_utf8_lossy(&output.stdout).contains("error: parts-do-not-fit: "));
    std::fs::remove_file(dir.0.join(two)).unwrap();
    let output = dir.run(&["check", one]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stdout).contains(&format!("{two}: error: missing-part: ")));

    let index = |map: &str| format!(r#"{{"weight_map": {{{map}}}}}"#);
    dir.file("m/config.json", "{}")
        .file("m/a.safetensors", safetensors("{}", &[("x", &[2]), ("y", &[2])]))
        .file("m/model.safetensors.index.json", index(r#""x": "a.safetensors", "z": "a.safetensors""#));
    let out = String::from_utf8(dir.run(&["check", "m"]).stdout).unwrap();
    assert!(out.contains("error: missing-tensor: z: ") && out.contains("warning: index-differs: y: "), "{out}");
    dir.file("m/model.safetensors.index.json", index(r#""x": "a.safetensors", "y": "b.safetensors""#));
    let out = String::from_utf8(dir.run(&["check", "m"]).stdout).unwrap();
    assert!(out.contains("b.safetensors: error: missing-part: "), "{out}");
    dir.file("m/model.safetensors.index.json", index(r#""x": "a.safetensors", "y": "a.safetensors""#));
    assert_eq!(dir.out(&["check", "m"]).lines().count(), 1);
    dir.file("m/tokenizer.json", "{");
    let out = String::from_utf8(dir.run(&["check", "m"]).stdout).unwrap();
    assert!(out.contains("m: error: bad-json: tokenizer.json: "), "{out}");
}

#[test]
fn contents_are_compared_with_the_recorded_hash() {
    let dir = Dir::new("hash");
    // Both are of the text `{}`: its SHA-256, and what `git hash-object` gives for it.
    let sha256 = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a";
    let git = "9e26dfeeb6e641a33dae4961196235bdb965b21b";
    let record = |hash: &str| format!("0123456789012345678901234567890123456789\n{hash}\n1.5\n");
    dir.file("m/w.safetensors", safetensors("{}", &[("w", &[2])]))
        .file("m/config.json", "{}")
        .file("m/generation_config.json", "{}")
        .file("m/.cache/huggingface/download/config.json.metadata", record(git))
        .file("m/.cache/huggingface/download/generation_config.json.metadata", record(sha256));
    let out = dir.out(&["check", "--hash", "m"]);
    assert_eq!(out.matches("ok, and the contents match the hash").count(), 2, "{out}");
    assert!(out.contains("w.safetensors: warning: no-recorded-hash: "), "{out}");
    dir.fails(1, &["check", "--hash", "--strict", "m"]);
    dir.file("m/config.json", "{ }");
    let output = dir.run(&["check", "--hash", "m"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stdout).contains("config.json: error: hash-differs: "));
    assert_eq!(dir.run(&["check", "m"]).status.code(), Some(0), "only --hash compares");

    // An Ollama file is named by its hash. This one has another file's.
    dir.file(&format!("blobs/sha256-{sha256}"), small());
    let name = format!("blobs/sha256-{sha256}");
    assert_eq!(dir.run(&["check", "--hash", &name]).status.code(), Some(1));
    dir.file("a.gguf", small());
    assert_eq!(dir.run(&["check", "--sha256", sha256, "a.gguf"]).status.code(), Some(1));
    dir.fails(2, &["check", "--sha256", "12", "a.gguf"]);
}

/// Some models have their parts numbered from 0 and not from 1.
#[test]
fn parts_can_be_numbered_from_zero() {
    let dir = Dir::new("from-zero");
    let (zero, one) = ("w-00000-of-00002.safetensors", "w-00001-of-00002.safetensors");
    dir.file(zero, safetensors("{}", &[("a", &[2])])).file(one, safetensors("{}", &[("b", &[2])]));
    assert_eq!(dir.out(&["ls", "--columns", "name", zero]), "a\nb\n");
    assert!(dir.fails(2, &["ls", one]).contains(zero));
    assert_eq!(dir.out(&["check", zero]), format!("{zero}: ok\n{one}: ok\n"));
    assert_eq!(dir.out(&["check", "."]).lines().count(), 2);
    // And of these, some say "of 2" for the parts 0, 1 and 2.
    dir.file("w-00002-of-00002.safetensors", safetensors("{}", &[("c", &[2])]));
    assert_eq!(dir.out(&["ls", "--columns", "name", zero]), "a\nb\nc\n");
}

/// A safetensors file of the tensors named, each with its number format, shape and data.
fn with_data(tensors: &[(&str, &str, &[u64], Vec<u8>)]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend(bytes);
        let end = data.len();
        let comma = if start == 0 { "" } else { "," };
        header.push_str(&format!(
            "{comma}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// What it prints, with its exit code.
fn said(dir: &Dir, args: &[&str]) -> (i32, String) {
    let output = dir.run(args);
    (output.status.code().unwrap(), String::from_utf8(output.stdout).unwrap())
}

#[test]
fn diff_says_what_changed() {
    let dir = Dir::new("diff");
    let model = |name: &str, tokens: &[&str], last: u32| {
        gguf(
            &[
                ("general.architecture", Meta::Text("llama")),
                ("general.name", Meta::Text(name)),
                ("tokenizer.chat_template", Meta::Text(&format!("one\n{name}\n"))),
                ("tokenizer.ggml.tokens", Meta::Texts(tokens)),
            ],
            &[("blk.0.w", 1, &[256, 2]), ("blk.1.w", 1, &[256, 2]), ("out", last, &[256, 2])],
        )
    };
    let tokens = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
    let mut others = tokens;
    others[4] = "E";
    let a = model("A", &tokens, 1);
    let mut changed = a.clone();
    let end = changed.len();
    changed[end - 1] = 1;
    dir.file("a.gguf", &a)
        .file("same.gguf", &a)
        .file("b.gguf", model("B", &others, 1))
        .file("converted.gguf", model("A", &tokens, 12))
        .file("changed.gguf", changed);
    assert_eq!(said(&dir, &["diff", "a.gguf", "same.gguf"]), (0, "The models are the same.\n".into()));
    let keys = "Only metadata differs: the weights are the same.\n\
                ~\tkey\tgeneral.name\tA\tB\n\
                ~\tkey\ttokenizer.chat_template\ttext of 6 characters\ttext of 6 characters, other from line 2 on\n\
                ~\tkey\ttokenizer.ggml.tokens\t[9 x string]\t[9 x string], 1 differ, the first at 4\n";
    assert_eq!(said(&dir, &["diff", "a.gguf", "b.gguf"]), (1, keys.into()));
    let ignore = ["diff", "a.gguf", "b.gguf", "--ignore-key", "general.*", "--ignore-key", "tokenizer.*"];
    assert_eq!(said(&dir, &ignore).0, 0);
    let text = "1 of 3 tensors differ.\n~\ttensor\tout\tF16 2x256\tF16 2x256, other values\n";
    assert_eq!(said(&dir, &["diff", "a.gguf", "changed.gguf"]), (1, text.into()));
    let text = "The headers are the same; the weights were not compared.\n";
    assert_eq!(said(&dir, &["diff", "--header", "a.gguf", "changed.gguf"]), (0, text.into()));
    assert_eq!(
        said(&dir, &["diff", "a.gguf", "changed.gguf", "blk.*"]),
        (0, "The chosen tensors are the same.\n".into())
    );
    let text = "Same tensors in other number formats: 1 of 3 converted.\n~\ttensor\tout\tF16 2x256\tQ4_K 2x256\n";
    assert_eq!(said(&dir, &["diff", "a.gguf", "converted.gguf"]), (1, text.into()));
    assert_eq!(said(&dir, &["diff", "-q", "a.gguf", "changed.gguf"]), (1, String::new()));
    assert!(dir.fails(2, &["diff", "a.gguf", "b.gguf", "nothing"]).contains("no tensor of either model matches"));
    dir.fails(2, &["diff", "a.gguf", "none.gguf"]);
    dir.fails(2, &["diff", "a.gguf", "b.gguf", "--sort", "error"]);

    // A tensor on one side only, and models that have nothing in common.
    dir.file("x.safetensors", safetensors("{}", &[("a", &[2]), ("b", &[2])]))
        .file("y.safetensors", safetensors("{}", &[("b", &[2]), ("c", &[2]), ("d", &[2])]))
        .file("z.safetensors", safetensors("{}", &[("d", &[3])]));
    let text = "The tensors in both models are the same, 1 only in A, 2 only in B.\n\
                -\ttensor\ta\tF32 2\t-\n+\ttensor\tc\t-\tF32 2\n+\ttensor\td\t-\tF32 2\n";
    assert_eq!(said(&dir, &["diff", "x.safetensors", "y.safetensors"]), (1, text.into()));
    let text = "No tensor name is in both models: A has 2 tensors and B has 1.\n";
    assert_eq!(said(&dir, &["diff", "x.safetensors", "z.safetensors"]), (1, text.into()));
    let text = "1 of 1 tensors differ, 2 only in A.\n";
    assert!(said(&dir, &["diff", "y.safetensors", "z.safetensors"]).1.starts_with(text));
}

#[test]
fn diff_measures_how_far_apart_the_numbers_are() {
    let dir = Dir::new("values");
    let model = |zero: &[f32], one: &[f32]| {
        with_data(&[("l.0.w", "F32", &[2, 2], floats(zero)), ("l.1.w", "F32", &[2, 2], floats(one))])
    };
    dir.file("a.safetensors", model(&[3.0, 4.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]))
        .file("b.safetensors", model(&[3.0, 4.0, 0.0, 0.5], &[1.0, 0.0, 0.0, 0.25]))
        .file("nan.safetensors", model(&[3.0, 4.0, 0.0, 0.0], &[1.0, f32::NAN, 0.0, 0.0]));
    let run = |more: &[&str]| said(&dir, &[&["diff", "--values", "a.safetensors", "b.safetensors"], more].concat());
    let text = "2 of 2 tensors differ.\n~\tl.1.w\tF32\tF32\t0.25\t0.25\n~\tl.0.w\tF32\tF32\t0.1\t0.5\n";
    assert_eq!(run(&["--sort", "error", "-r"]), (1, text.into()));
    // Folded, the two are measured as one: the difference is of 0.3125 to 26 in squares.
    let (code, text) = run(&["--fold"]);
    let error: f64 = text.lines().nth(1).unwrap().split('\t').nth(4).unwrap().parse().unwrap();
    assert!(code == 1 && (error - (0.3125f64 / 26.0).sqrt()).abs() < 1e-12, "{text}");
    assert_eq!(run(&["--tolerance", "0.1"]).1.lines().count(), 2, "one is within it");
    assert_eq!(run(&["--tolerance", "0.25"]), (0, "The weights are the same to within 25.0%.\n".into()));
    dir.fails(2, &["diff", "a.safetensors", "b.safetensors", "--tolerance", "0.1"]);

    let value = json(&said(&dir, &["diff", "--values", "--json", "a.safetensors", "nan.safetensors"]).1);
    let tensor = &value["tensors"][0];
    assert_eq!((&tensor["error"], &tensor["not_comparable"]), (&"inf".into(), &1.into()));
    assert_eq!((&value["same"], &value["tensors_the_same"]), (&false.into(), &1.into()));
}

/// The hash is one that `sha256sum` gives too, so it can be checked without tenskit, and it stays with the tensor.
#[test]
fn hash_follows_the_tensor_and_not_the_file() {
    let dir = Dir::new("tensor-hash");
    dir.file("a.gguf", gguf(&[("general.name", Meta::Text("A"))], &[("w", 0, &[2, 2]), ("a.b", 0, &[8])]))
        .file("b.safetensors", safetensors("{}", &[("a.b", &[8]), ("w", &[2, 2])]));
    // printf 'F32 2x2\n' | cat - <(head -c 16 /dev/zero) | sha256sum
    let w = "9ad7d73d9b4bc902ba7d121d494e8454912703989b8cd92006737a7ab87f7ad4";
    let first = dir.out(&["hash", "a.gguf"]);
    assert!(first.starts_with(&format!("{w}  w\n")), "{first}");
    assert_eq!(dir.out(&["hash", "b.safetensors", "w"]), format!("{w}  w\n"));
    let total = |name: &str| dir.out(&["hash", "--total", name])[..64].to_string();
    assert_eq!(total("a.gguf"), total("b.safetensors"));
    assert!(dir.fails(1, &["hash", "a.gguf", "none"]).contains("a.gguf: no tensor matches"));

    dir.file("list", &first);
    assert_eq!(dir.out(&["hash", "-c", "list", "b.safetensors"]), "w: OK\na.b: OK\n");
    dir.file("c.safetensors", with_data(&[("w", "F32", &[2, 2], floats(&[0.0, 0.0, 0.0, 1.0]))]));
    assert_eq!(said(&dir, &["hash", "-c", "list", "c.safetensors"]), (1, "w: FAILED\na.b: MISSING\n".into()));
    dir.file("list", "not a hash\n");
    dir.fails(2, &["hash", "-c", "list", "a.gguf"]);
}

#[test]
fn check_finds_broken_values_and_gaps() {
    let dir = Dir::new("data");
    // Large enough for two pieces of a tensor, with the gap across them.
    let mut gap: Vec<f32> = (0..1024 * 512).map(|n| 1.0 + n as f32).collect();
    let good = with_data(&[("w", "F32", &[1024, 512], floats(&gap))]);
    gap[100_000..400_000].fill(0.0);
    let bad = with_data(&[
        ("w", "F32", &[1024, 512], floats(&gap)),
        ("nan", "F32", &[2, 2], floats(&[1.0, f32::NAN, f32::INFINITY, 2.0])),
        ("same", "F32", &[2, 2], floats(&[1.5; 4])),
        ("norm", "F32", &[4], floats(&[1.0; 4])),
        ("steps", "I64", &[2, 2], vec![0; 32]),
    ]);
    dir.file("good.safetensors", good).file("bad.safetensors", bad);
    let text = "good.safetensors: ok, with no broken values\n";
    assert_eq!(said(&dir, &["check", "--data", "good.safetensors"]), (0, text.into()));
    assert_eq!(said(&dir, &["check", "bad.safetensors"]).0, 0, "only --data looks");
    let text = "bad.safetensors: warning: zero-gap: w: 1.14 MiB of zeros in a row, of 2.00 MiB\n\
                bad.safetensors: error: nan-values: nan: 1 of 4 values are not numbers (NaN)\n\
                bad.safetensors: error: infinite-values: nan: 1 of 4 values are infinite\n\
                bad.safetensors: warning: constant-tensor: same: every value is 1.5\n";
    assert_eq!(said(&dir, &["check", "--data", "bad.safetensors"]), (1, text.into()));
    assert!(said(&dir, &["check", "--all", "good.safetensors"]).1.contains("no-recorded-hash"));
}

/// A GGUF file of F32 tensors, given by name, shape (innermost dimension first) and values. The number of values must be
/// a multiple of 8, so that there is no padding.
fn gguf_of(keys: &[(&str, Meta)], tensors: &[(&str, &[u64], Vec<f32>)]) -> Vec<u8> {
    let shapes: Vec<_> = tensors.iter().map(|(name, shape, _)| (*name, 0, *shape)).collect();
    let mut out = gguf(keys, &shapes);
    let mut data = Vec::new();
    for (.., values) in tensors {
        data.extend(floats(values));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    out.truncate(out.len() - data.len());
    out.extend(data);
    out
}

/// Rows of eight values that say which row they were.
fn rows(numbers: &[u16]) -> Vec<f32> {
    numbers.iter().flat_map(|row| (0..8u16).map(move |c| f32::from(row * 10 + c + 1))).collect()
}

/// A llama model as Hugging Face keeps it, and as a conversion writes it.
#[test]
fn a_model_is_matched_with_its_conversion() {
    let dir = Dir::new("convert");
    let all = [0, 1, 2, 3, 4, 5, 6, 7];
    let hf = |q: &[u16]| {
        with_data(&[
            ("model.embed_tokens.weight", "F32", &[4, 8], floats(&rows(&[9, 8, 7, 6]))),
            ("model.layers.0.input_layernorm.weight", "F32", &[8], floats(&rows(&[1]))),
            ("model.layers.0.self_attn.q_proj.weight", "F32", &[8, 8], floats(&rows(q))),
            ("model.layers.0.self_attn.k_proj.weight", "F32", &[4, 8], floats(&rows(&[0, 1, 2, 3]))),
            ("model.layers.0.self_attn.rotary_emb.inv_freq", "F32", &[4], floats(&[1.0; 4])),
            ("model.norm.weight", "F32", &[8], floats(&rows(&[2]))),
        ])
    };
    let keys = |architecture: &'static str| {
        [
            ("general.architecture", Meta::Text(architecture)),
            ("llama.attention.head_count", Meta::U32(2)),
            ("llama.attention.head_count_kv", Meta::U32(1)),
        ]
    };
    // Two heads of Q and one of K: in each, the two halves are put side by side. The output is the embedding again.
    let tensors: [(&str, &[u64], Vec<f32>); 7] = [
        ("rope_freqs.weight", &[8], vec![1.0; 8]),
        ("output.weight", &[8, 4], rows(&[9, 8, 7, 6])),
        ("token_embd.weight", &[8, 4], rows(&[9, 8, 7, 6])),
        ("blk.0.attn_norm.weight", &[8], rows(&[1])),
        ("blk.0.attn_q.weight", &[8, 8], rows(&[0, 2, 1, 3, 4, 6, 5, 7])),
        ("blk.0.attn_k.weight", &[8, 4], rows(&[0, 2, 1, 3])),
        ("output_norm.weight", &[8], rows(&[2])),
    ];
    let mut other = all;
    other.swap(1, 2);
    dir.file("hf.safetensors", hf(&all))
        .file("other.safetensors", hf(&other))
        .file("m.gguf", gguf_of(&keys("llama"), &tensors))
        .file("new.gguf", gguf_of(&keys("other"), &tensors));
    let same = "The weights are the same.\n";
    assert_eq!(said(&dir, &["diff", "hf.safetensors", "m.gguf"]), (0, same.into()));
    assert_eq!(said(&dir, &["diff", "--values", "m.gguf", "hf.safetensors"]), (0, same.into()));
    let text = "1 of 6 tensors differ.\n~\ttensor\tblk.0.attn_q.weight\tF32 8x8\tF32 8x8, other values\n";
    assert_eq!(said(&dir, &["diff", "other.safetensors", "m.gguf"]), (1, text.into()));
    let value = json(&said(&dir, &["diff", "--json", "hf.safetensors", "m.gguf"]).1);
    assert_eq!(value["matched_as"], "llama");
    let left_out = ["model.layers.0.self_attn.rotary_emb.inv_freq", "rope_freqs.weight"];
    assert_eq!(value["left_out"], serde_json::json!(left_out));
    let said = dir.fails(1, &["diff", "hf.safetensors", "new.gguf"]);
    assert!(said.contains("tenskit cannot match those of the architecture other"), "{said}");
}

/// What a conversion changes in Gemma 3 models, and how it puts experts together.
#[test]
fn changes_of_a_conversion_are_allowed_for() {
    let dir = Dir::new("convert-more");
    let plus_one = |values: Vec<f32>| values.iter().map(|v| v + 1.0).collect::<Vec<_>>();
    dir.file(
        "gemma.safetensors",
        with_data(&[
            ("language_model.model.embed_tokens.weight", "F32", &[4, 8], floats(&rows(&[1, 2, 3, 4]))),
            ("language_model.model.layers.0.pre_feedforward_layernorm.weight", "F32", &[8], floats(&rows(&[5]))),
            ("vision_tower.x.weight", "F32", &[2], floats(&[0.0; 2])),
        ]),
    );
    let gemma = |norm: Vec<f32>| {
        gguf_of(
            &[("general.architecture", Meta::Text("gemma3"))],
            &[("token_embd.weight", &[8, 3], rows(&[1, 2, 3])), ("blk.0.ffn_norm.weight", &[8], norm)],
        )
    };
    dir.file("gemma.gguf", gemma(plus_one(rows(&[5])))).file("wrong.gguf", gemma(rows(&[5])));
    assert_eq!(said(&dir, &["diff", "gemma.safetensors", "gemma.gguf"]).0, 0);
    assert_eq!(said(&dir, &["diff", "--values", "gemma.gguf", "gemma.safetensors"]).0, 0);
    assert_eq!(said(&dir, &["diff", "gemma.safetensors", "wrong.gguf", "*norm*"]).0, 1);

    let expert = |n: u64| format!("model.layers.3.mlp.experts.{n}.up_proj.weight");
    let (first, second, third) = (expert(0), expert(1), expert(2));
    let experts = |last: &str| {
        with_data(&[
            (&second, "F32", &[1, 8], floats(&rows(&[2]))),
            (&first, "F32", &[1, 8], floats(&rows(&[1]))),
            (last, "F32", &[1, 8], floats(&rows(&[3]))),
        ])
    };
    dir.file("moe.safetensors", experts(&third)).file("gap.safetensors", experts(&expert(7)));
    let stack: (&str, &[u64], Vec<f32>) = ("blk.3.ffn_up_exps.weight", &[8, 1, 3], rows(&[1, 2, 3]));
    dir.file("moe.gguf", gguf_of(&[("general.architecture", Meta::Text("qwen3moe"))], &[stack]));
    assert_eq!(said(&dir, &["diff", "moe.safetensors", "moe.gguf"]), (0, "The weights are the same.\n".into()));
    assert_eq!(said(&dir, &["diff", "gap.safetensors", "moe.gguf"]).0, 1, "an expert is missing");
}

#[test]
fn diff_sees_past_a_prefix_and_complex_numbers() {
    let dir = Dir::new("prefix");
    let model = |start: &str, last: f32| {
        let names = ["embed_tokens.weight", "layers.0.w"].map(|name| format!("{start}{name}"));
        with_data(&[
            (&names[0], "F32", &[2], floats(&[1.0, 2.0])),
            (&names[1], "F32", &[2], floats(&[3.0, last])),
            ("turn", "C64", &[1], floats(&[1.0, last])),
        ])
    };
    dir.file("a.safetensors", model("model.", 4.0))
        .file("b.safetensors", model("", 4.0))
        .file("c.safetensors", model("model.language_model.", 5.0));
    assert_eq!(said(&dir, &["diff", "a.safetensors", "b.safetensors"]), (0, "The models are the same.\n".into()));
    let text = "2 of 3 tensors differ.\n~\tmodel.layers.0.w\tF32\tF32\t0.2\t1.0\n~\tturn\tC64\tC64\t-\t-\n";
    assert_eq!(said(&dir, &["diff", "--values", "a.safetensors", "c.safetensors"]), (1, text.into()));
    assert_eq!(said(&dir, &["diff", "--values", "a.safetensors", "b.safetensors"]).0, 0);
}

/// How a model is split is not a difference.
#[test]
fn a_split_model_is_the_same_as_a_whole_one() {
    let dir = Dir::new("diff-split");
    let part = |number: u16, tensors: &[(&str, u32, &[u64])]| {
        let mut keys =
            vec![("split.no", Meta::U16(number)), ("split.count", Meta::U16(2)), ("split.tensors.count", Meta::I32(2))];
        if number == 0 {
            keys.push(("general.architecture", Meta::Text("llama")));
        }
        gguf(&keys, tensors)
    };
    dir.file("s-00001-of-00002.gguf", part(0, &[("a", 0, &[8])]))
        .file("s-00002-of-00002.gguf", part(1, &[("b", 0, &[8])]))
        .file("w.gguf", gguf(&[("general.architecture", Meta::Text("llama"))], &[("b", 0, &[8]), ("a", 0, &[8])]));
    let text = "The models are the same.\n";
    assert_eq!(said(&dir, &["diff", "s-00001-of-00002.gguf", "w.gguf"]), (0, text.into()));
    assert_eq!(said(&dir, &["diff", "w.gguf", "s-00001-of-00002.gguf"]), (0, text.into()));
}

#[test]
fn stats_gives_the_range_and_the_spread() {
    let dir = Dir::new("stats");
    dir.file(
        "m.safetensors",
        with_data(&[
            ("l.0.w", "F32", &[2, 2], floats(&[1.0, 2.0, 3.0, 0.0])),
            ("l.1.w", "F32", &[2], floats(&[-6.0, 0.0])),
            ("bad", "F32", &[4], floats(&[f32::NAN, 2.0, f32::INFINITY, 4.0])),
            // Whole numbers that 32-bit floats would round.
            ("long", "I64", &[2], [(1i64 << 53) - 1, (1 << 53) - 3].iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("pair", "C64", &[1], vec![0; 8]),
        ]),
    );
    let text = format!(
        "l.0.w\tF32\t0.0\t3.0\t1.5\t{:?}\t0.25\t0\n\
         l.1.w\tF32\t-6.0\t0.0\t-3.0\t3.0\t0.5\t0\n\
         bad\tF32\t2.0\t4.0\t3.0\t1.0\t0.0\t2\n\
         long\tI64\t9007199254740989.0\t9007199254740991.0\t9007199254740990.0\t1.0\t0.0\t0\n\
         pair\tC64\t-\t-\t-\t-\t-\t-\n",
        1.25f64.sqrt()
    );
    assert_eq!(dir.out(&["stats", "m.safetensors"]), text);
    // Folded, the two are measured as one: 1, 2, 3, 0, -6, 0.
    let folded = dir.out(&["stats", "-f", "m.safetensors", "l.*"]);
    let cells: Vec<&str> = folded.trim_end().split('\t').collect();
    assert_eq!([&cells[..4], &cells[7..]].concat(), ["l.{0-1}.w", "F32", "-6.0", "3.0", "0", "2"]);
    let number = |i: usize| cells[i].parse::<f64>().unwrap();
    assert!(number(4).abs() < 1e-12 && (number(5) - (50.0f64 / 6.0).sqrt()).abs() < 1e-12, "{folded}");

    let names = |args: &[&str]| {
        let text = dir.out(&[&["stats", "m.safetensors"], args].concat());
        text.lines().map(|l| l.split('\t').next().unwrap().to_string()).collect::<Vec<_>>().join(" ")
    };
    assert_eq!(names(&["--sort", "max", "-r"]), "long bad l.0.w l.1.w pair");
    assert_eq!(names(&["--sort", "broken", "-r", "--type", "F32"]), "bad l.1.w l.0.w");
    assert_eq!(names(&["--sort", "name"]), "bad l.0.w l.1.w long pair");
    let value = json(&dir.out(&["stats", "--json", "--sort", "std", "m.safetensors"]));
    let list = value["tensors"].as_array().unwrap();
    assert_eq!((&list[0]["name"], &list[0]["min"]), (&"pair".into(), &serde_json::Value::Null));
    let bad = list.iter().find(|t| t["name"] == "bad").unwrap();
    assert_eq!((&bad["nan"], &bad["infinite"], &bad["mean"]), (&1.into(), &1.into(), &3.0.into()));
    dir.fails(1, &["stats", "m.safetensors", "none"]);
}

#[test]
fn cat_prints_rows() {
    let dir = Dir::new("cat");
    let many: Vec<f32> = (0..8 * 12).map(|n| n as f32 / 10.0).collect();
    dir.file(
        "m.safetensors",
        with_data(&[
            ("w", "F32", &[2, 2, 2], floats(&[0.1, -2.0, 1e-9, 4.0, f32::NAN, 6.0, 7.0, f32::INFINITY])),
            ("half", "F16", &[2], vec![0x00, 0x3c, 0x00, 0xc0]),
            ("long", "I64", &[1, 1], i64::MIN.to_le_bytes().to_vec()),
            ("wide", "F32", &[12, 8], floats(&many)),
            ("one", "F32", &[], floats(&[5.0])),
            ("none", "F32", &[0, 3], Vec::new()),
            ("pair", "C64", &[1], vec![0; 8]),
        ]),
    );
    let cat = |args: &[&str]| dir.out(&[&["cat", "m.safetensors"], args].concat());
    assert_eq!(cat(&["w"]), "0.1\t-2.0\n1e-9\t4.0\nNaN\t6.0\n7.0\tinf\n");
    assert_eq!(cat(&["w", "-n", "1"]), "0.1\t-2.0\n");
    assert_eq!(cat(&["w", "--rows", "3,0-1"]), "7.0\tinf\n0.1\t-2.0\n1e-9\t4.0\n");
    assert_eq!(cat(&["ha*"]), "1.0\t-2.0\n");
    assert_eq!(cat(&["long"]), format!("{}\n", i64::MIN));
    assert_eq!(cat(&["one"]), "5.0\n");
    assert_eq!(cat(&["none"]), "");

    let table = cat(&["wide", "--table"]);
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!((lines.len(), lines[0], lines[11]), (12, "wide  F32  12x8", "... 2 more rows"));
    assert_eq!(
        lines[2].split_whitespace().collect::<Vec<_>>(),
        ["1", "0.800", "0.900", "1.00", "...", "1.30", "1.40", "1.50"]
    );
    let row = cat(&["wide", "--table", "--rows", "11"]);
    assert_eq!(row.lines().nth(2).unwrap().split_whitespace().collect::<Vec<_>>(), ["6", "9.40", "9.50"]);

    assert!(dir.fails(1, &["cat", "m.safetensors", "w", "--rows", "4"]).contains("no row 4; it has 4 rows"));
    assert!(dir.fails(1, &["cat", "m.safetensors", "HAL"]).contains("no tensor HAL; there is half"));
    assert!(dir.fails(2, &["cat", "m.safetensors", "*"]).contains("7 tensors match"));
    assert!(dir.fails(2, &["cat", "m.safetensors", "pair"]).contains("not single numbers"));
    dir.fails(2, &["cat", "m.safetensors", "w", "--rows", "x"]);
}

#[test]
fn cat_hands_values_to_programs() {
    let dir = Dir::new("npy");
    // Three rows that lie across two pieces of the file.
    let long: Vec<f32> = (0..3 * 100_000).map(|n| n as f32).collect();
    let small = [[1u8, 0, 0, 0], [2, 0, 0, 0]].concat();
    dir.file(
        "m.safetensors",
        with_data(&[
            ("long", "F32", &[3, 100_000], floats(&long)),
            ("half", "F16", &[2], vec![0x00, 0x3c, 0x00, 0xc0]),
            ("steps", "I32", &[2], small.clone()),
        ]),
    );
    let bytes = |args: &[&str]| {
        let output = dir.run(&[&["cat", "m.safetensors"], args].concat());
        assert_eq!(output.status.code(), Some(0), "{args:?}");
        output.stdout
    };
    assert_eq!(bytes(&["half", "--binary"]), floats(&[1.0, -2.0]));
    assert_eq!(bytes(&["steps", "--binary"]), small);
    assert_eq!(bytes(&["long", "--binary"]), floats(&long));
    assert_eq!(bytes(&["long", "--binary", "--rows", "2"]), floats(&long[200_000..]));
    let whole = bytes(&["long", "--npy"]);
    assert!(whole.starts_with(b"\x93NUMPY\x01\x00"));
    assert!(String::from_utf8_lossy(&whole[..128]).contains("'<f4', 'fortran_order': False, 'shape': (3, 100000), }"));
    assert_eq!(whole[128..], floats(&long));
    let part = bytes(&["steps", "--npy", "-n", "5"]);
    assert!(String::from_utf8_lossy(&part[..128]).contains("'<i4', 'fortran_order': False, 'shape': (1, 2), }"));
}

#[test]
fn a_setting_is_kept_and_a_broken_file_is_an_error() {
    let dir = Dir::new("config");
    let file = "home/tenskit/config.toml";
    let read = || std::fs::read_to_string(dir.0.join(file)).unwrap();
    assert!(dir.fails(1, &["config", "network"]).contains("not set"));
    assert!(dir.out(&["config"]).starts_with("network\t-\t"));
    assert!(!dir.0.join("home").exists(), "looking must write nothing");

    assert_eq!(dir.out(&["config", "network", "never"]), "");
    assert_eq!(dir.out(&["config", "network"]), "never\n");
    assert!(read().ends_with("network = \"never\"\n"));
    let shown = json(&dir.out(&["config", "--json"]));
    assert_eq!(shown["settings"]["network"], "never");
    dir.out(&["config", "--unset", "network"]);
    dir.fails(1, &["config", "network"]);
    assert_eq!(json(&dir.out(&["config", "--json"]))["settings"]["network"], serde_json::Value::Null);

    // A name with a mistake in it is said, and a value with one is no "not set"; neither file is changed.
    dir.file(file, "netwrok = \"never\"\n");
    assert!(dir.fails(1, &["config", "network"]).contains("there is no setting netwrok"));
    for text in ["network = never\n", "network = \"no\"\n"] {
        dir.file(file, text);
        for args in [&["config"][..], &["config", "network"], &["config", "network", "always"]] {
            assert!(dir.fails(2, args).contains("config.toml: "), "{args:?}");
        }
        assert_eq!(read(), text);
    }
    dir.fails(2, &["config", "network", "sometimes"]);
    dir.fails(2, &["config", "--unset"]);
    let left: Vec<_> = std::fs::read_dir(dir.0.join("home/tenskit")).unwrap().collect();
    assert_eq!(left.len(), 1, "a file was left behind: {left:?}");
}

/// People keep their settings in a repository of their own, with a link where programs look.
#[cfg(unix)]
#[test]
fn a_settings_file_that_is_a_link_stays_one() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("config-link");
    dir.file("dots/tenskit.toml", "# mine\nnetwork = \"ask\"\n").file("home/tenskit/x", "");
    let real = dir.0.join("dots/tenskit.toml");
    std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::os::unix::fs::symlink(&real, dir.0.join("home/tenskit/config.toml")).unwrap();
    dir.out(&["config", "network", "always"]);
    assert_eq!(std::fs::read_to_string(&real).unwrap(), "# mine\nnetwork = \"always\"\n");
    assert_eq!(std::fs::metadata(&real).unwrap().permissions().mode() & 0o777, 0o600);
    assert!(dir.0.join("home/tenskit/config.toml").is_symlink());
}

/// Without a person to ask, an address is refused unless that was allowed, and a "never" holds against everything.
#[test]
fn leave_to_go_online() {
    let dir = Dir::new("online");
    // Nothing listens there, so that a command with leave to go online fails, and the tests never leave this machine.
    let address = "https://127.0.0.1:1/m.gguf";
    let no_leave = |args: &[&str], words: &str| {
        let said = dir.fails(2, args);
        assert!(said.contains(words) && !said.contains("could not be read"), "{args:?}: {said}");
    };
    let leave = |args: &[&str]| {
        let said = dir.fails(2, args);
        assert!(said.contains("m.gguf: 127.0.0.1:1 could not be read"), "{args:?}: {said}");
    };
    no_leave(&["info", address], "you have not said whether tenskit may go online");
    for command in [&["info"][..], &["ls"], &["get"], &["recipe"], &["diff", "--header", address]] {
        leave(&[command, &["--online", address]].concat());
        no_leave(&[command, &["--offline", address]].concat(), "--offline");
    }
    assert!(!dir.0.join("home").exists(), "--online is for one run, and nothing is kept");

    dir.out(&["config", "network", "ask"]);
    no_leave(&["info", address], "to ask each time");
    leave(&["info", "--online", address]);
    dir.out(&["config", "network", "always"]);
    leave(&["info", address]);
    no_leave(&["info", "--offline", address], "--offline");
    dir.out(&["config", "network", "never"]);
    no_leave(&["info", address], "never to go online");
    no_leave(&["info", "--online", address], "never to go online");
    // A settings file that cannot be read may hold a "never".
    dir.file("home/tenskit/config.toml", "network = never\n");
    no_leave(&["info", "--online", address], "config.toml: line 1");

    // What needs the weights says so, and does not ask for leave it cannot use.
    for args in [&["check", address][..], &["hash", address], &["stats", address], &["diff", address, address]] {
        no_leave(args, "this needs the whole file");
    }
    dir.fails(2, &["info", "--online", "--offline", address]);
    // An address can hold a key, which is not to end up in a log.
    let said = dir.fails(2, &["check", "https://example.com/m.gguf?key=secret"]);
    assert!(said.contains("example.com/m.gguf") && !said.contains("secret"), "{said}");
    let said = dir.fails(2, &["info", "ftp://example.com/m.gguf?key=secret"]);
    assert!(said.contains("ftp://") && !said.contains("secret"), "{said}");
}

/// Qwen 3.5, whose layers without attention have more heads of V than of K: 2 of K here, and 4 of V with two rows each.
#[test]
fn a_model_with_heads_in_groups_is_matched() {
    let dir = Dir::new("convert-heads");
    let plus_one = |values: Vec<f32>| values.iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let layer = "model.language_model.layers.0";
    let name = |part: &str| format!("{layer}.{part}");
    let (qkv, z, a, b) = (
        name("linear_attn.in_proj_qkv.weight"),
        name("linear_attn.in_proj_z.weight"),
        name("linear_attn.in_proj_a.weight"),
        name("linear_attn.in_proj_b.weight"),
    );
    let (out, conv, log, norm, own_norm) = (
        name("linear_attn.out_proj.weight"),
        name("linear_attn.conv1d.weight"),
        name("linear_attn.A_log"),
        name("input_layernorm.weight"),
        name("linear_attn.norm.weight"),
    );
    // The numbers of the rows, or of the columns, as each file has them. The first four rows are Q's and K's.
    let in_hf: Vec<u16> = (0..12).collect();
    let in_gguf = [0, 1, 2, 3, 4, 5, 8, 9, 6, 7, 10, 11];
    let small = |order: &[u16]| order.iter().flat_map(|n| [f32::from(*n); 4]).collect::<Vec<_>>();
    let columns =
        |order: &[u16]| (0..3).flat_map(|r| order.iter().map(move |c| f32::from(r * 100 + c))).collect::<Vec<_>>();
    let logs = [0.5f32, 1.0, 1.5, 2.0];
    dir.file(
        "hf.safetensors",
        with_data(&[
            (&qkv, "F32", &[12, 8], floats(&rows(&in_hf))),
            (&z, "F32", &[8, 8], floats(&rows(&[20, 21, 22, 23, 24, 25, 26, 27]))),
            (&a, "F32", &[4, 8], floats(&rows(&[30, 31, 32, 33]))),
            (&b, "F32", &[4, 8], floats(&rows(&[40, 41, 42, 43]))),
            (&out, "F32", &[3, 8], floats(&columns(&[0, 1, 2, 3, 4, 5, 6, 7]))),
            (&conv, "F32", &[12, 1, 4], floats(&small(&in_hf))),
            (&log, "F32", &[4], floats(&logs)),
            (&norm, "F32", &[8], floats(&rows(&[5]))),
            (&own_norm, "F32", &[8], floats(&rows(&[6]))),
            ("mtp.norm.weight", "F32", &[8], floats(&rows(&[7]))),
        ]),
    );
    let keys = [
        ("general.architecture", Meta::Text("qwen35")),
        ("qwen35.block_count", Meta::U32(2)),
        ("qwen35.nextn_predict_layers", Meta::U32(1)),
        ("qwen35.ssm.state_size", Meta::U32(1)),
        ("qwen35.ssm.group_count", Meta::U32(2)),
        ("qwen35.ssm.time_step_rank", Meta::U32(4)),
        ("qwen35.ssm.inner_size", Meta::U32(8)),
    ];
    let gate = rows(&[20, 21, 24, 25, 22, 23, 26, 27]);
    let (alpha, beta) = (rows(&[30, 32, 31, 33]), rows(&[40, 42, 41, 43]));
    let rest: Vec<(&str, &[u64], Vec<f32>)> = vec![
        ("blk.0.ssm_out.weight", &[8, 3], columns(&[0, 1, 4, 5, 2, 3, 6, 7])),
        ("blk.0.ssm_conv1d.weight", &[4, 12], small(&in_gguf)),
        ("blk.0.ssm_a", &[4], [0, 2, 1, 3].map(|i: usize| -logs[i].exp()).to_vec()),
        ("blk.0.attn_norm.weight", &[8], plus_one(rows(&[5]))),
        ("blk.0.ssm_norm.weight", &[8], rows(&[6])),
        ("blk.1.nextn.shared_head_norm.weight", &[8], plus_one(rows(&[7]))),
    ];
    let apart = [
        ("blk.0.attn_qkv.weight", &[8, 12][..], rows(&in_gguf)),
        ("blk.0.attn_gate.weight", &[8, 8], gate.clone()),
        ("blk.0.ssm_alpha.weight", &[8, 4], alpha.clone()),
        ("blk.0.ssm_beta.weight", &[8, 4], beta.clone()),
    ];
    // Newer conversions put two and two together.
    let joined = [
        ("blk.0.attn_qkv_gate.weight", &[8, 20][..], [rows(&in_gguf), gate].concat()),
        ("blk.0.ssm_beta_alpha.weight", &[8, 8], [beta, alpha].concat()),
    ];
    dir.file("apart.gguf", gguf_of(&keys, &[&apart[..], &rest].concat()))
        .file("joined.gguf", gguf_of(&keys, &[&joined[..], &rest].concat()));
    for file in ["apart.gguf", "joined.gguf"] {
        for values in [&["diff"][..], &["diff", "--values"]] {
            let args = [values, &["hf.safetensors", file]].concat();
            assert_eq!(said(&dir, &args), (0, "The weights are the same.\n".into()), "{args:?}");
        }
    }
}

/// One tensor of the experts of a layer that holds two: some conversions take them apart, and some do not.
#[test]
fn experts_that_are_together_are_taken_apart() {
    let dir = Dir::new("convert-experts");
    let hf = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    // Two experts, of each the two rows of the gate and then two others.
    let both = rows(&[1, 2, 3, 4, 5, 6, 7, 8]);
    dir.file("hf.safetensors", with_data(&[(hf, "F32", &[2, 4, 8], floats(&both))]));
    let keys = [("general.architecture", Meta::Text("qwen35moe"))];
    dir.file("whole.gguf", gguf_of(&keys, &[("blk.0.ffn_gate_up_exps.weight", &[8, 4, 2], both)])).file(
        "apart.gguf",
        gguf_of(
            &keys,
            &[
                ("blk.0.ffn_gate_exps.weight", &[8, 2, 2], rows(&[1, 2, 5, 6])),
                ("blk.0.ffn_up_exps.weight", &[8, 2, 2], rows(&[3, 4, 7, 8])),
            ],
        ),
    );
    for file in ["whole.gguf", "apart.gguf"] {
        assert_eq!(said(&dir, &["diff", "hf.safetensors", file]), (0, "The weights are the same.\n".into()), "{file}");
    }
}

/// A link to a downloaded file has the hash that was recorded for the file.
#[cfg(unix)]
#[test]
fn the_recorded_hash_is_found_through_a_link() {
    let dir = Dir::new("hash-link");
    let file = small();
    let hash = "0".repeat(64);
    dir.file("models/m.gguf", &file)
        .file("models/.cache/huggingface/download/m.gguf.metadata", format!("commit\n{hash}\n1.0\n"))
        .file("other/x", "");
    std::os::unix::fs::symlink(dir.0.join("models/m.gguf"), dir.0.join("other/link.gguf")).unwrap();
    let (code, out) = said(&dir, &["check", "--hash", "other/link.gguf"]);
    assert!(code == 1 && out.contains("hash-differs") && out.contains(&hash), "{out}");
}
