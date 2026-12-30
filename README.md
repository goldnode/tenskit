# tenskit

Command-line tools for looking into the files language models come in: GGUF, safetensors and Hugging Face model
directories. One small program that never changes your files.

```text
$ tenskit info -1 *.gguf
MODEL                 ARCHITECTURE  PARAMS  TYPE    BITS      SIZE
llama-1b-iq3m.gguf    llama          1.24B  IQ3_M   4.20   627 MiB
qwen3-30b-q4km.gguf   qwen3moe       30.5B  Q4_K_M  4.86  17.3 GiB
smollm2-q4km.gguf     llama           135M  Q4_K_M  6.17   101 MiB
```

## Installing

On Linux, the easiest is apt, dnf or zypper, so that tenskit is updated with the rest of your system: add the repository
as [packages.goldnode.org](https://packages.goldnode.org/) shows, and install `tenskit`.

Or download the file for your system from the [releases page](https://github.com/goldnode/tenskit/releases), unpack it,
and put `tenskit` somewhere on your PATH. There are builds for Linux, Windows and Macs.

Or build it with [Rust](https://rustup.rs):

```bash
cargo install tenskit
```

The packages also install manual pages (`man tenskit`), completions for bash, zsh and fish, and the short names `tensinfo`,
`tensls`, `tenscheck` and `tensdiff`, which run `tenskit info`, `ls`, `check` and `diff`. The downloads for Linux and Macs
have these beside the program. `tenskit completions powershell` prints completions for PowerShell.

## What it does

| command | what it tells you |
|---|---|
| `tenskit info MODEL...` | what a model is: size, architecture, number formats, tokenizer, chat template, licence |
| `tenskit ls MODEL [PATTERN]...` | its tensors: name, format, shape and size |
| `tenskit get MODEL [KEY]...` | a metadata value by itself, or all of them |
| `tenskit get --chat-template MODEL` | the chat template, wherever this kind of model keeps it |
| `tenskit check MODEL...` | whether files are whole, well formed and, with `--hash`, as downloaded |
| `tenskit diff A B [PATTERN]...` | what differs between two models and, with `--values`, by how much |
| `tenskit hash MODEL [PATTERN]...` | a hash of each tensor, which stays the same when only the metadata changes |
| `tenskit stats MODEL [PATTERN]...` | the smallest, largest and average value of each tensor, their spread, and how many are zero |
| `tenskit cat MODEL TENSOR` | the values of a tensor, as text or, with `--npy`, as a file for NumPy |
| `tenskit recipe MODEL` | the mix of number formats in a GGUF file, in a few lines that [tenspile](https://github.com/goldnode/tenspile) can make another from |
| `tenskit config` | the one thing tenskit remembers between runs: whether it may go online |

A `MODEL` is a file, a model directory, the first part of a split model, or a name: `Qwen/Qwen3-0.6B-GGUF:Q8_0` is
found in the Hugging Face cache on your machine.

It can also be an address, such as `hf://ORG/NAME/FILE`: `info`, `ls`, `get`, `recipe` and `diff --header` read only the
start of a file, so you can look at a model before you download it. tenskit goes online only for an address you give, and
asks first; you can answer always or never.

## Some things to try

```bash
# What is in this folder?
tenskit info -1 ~/models/*.gguf

# What is this model? (Before downloading it; tenskit asks before it goes online.)
tenskit info hf://HuggingFaceTB/SmolLM2-135M/model.safetensors

# The ten largest tensors
tenskit ls --sort size -r model.gguf | head

# Which layers got more bits?
tenskit ls --fold model.gguf 'blk.*.ffn_down.weight'

# It will not load. Is the download broken?
tenskit check model.gguf

# Is it exactly what was downloaded? (Needs no network.)
tenskit check --hash Qwen/Qwen3-0.6B

# Are there NaNs in this checkpoint?
tenskit check --data checkpoint/

# What did they change in the new version?
tenskit diff old.gguf new.gguf

# Was this GGUF really made from that model? (Its norms should show no error.)
tenskit diff --values --fold Qwen/Qwen3-0.6B Qwen3-0.6B-Q8_0.gguf

# What did quantizing do to each kind of tensor?
tenskit diff --values --fold --sort error -r f16.gguf q4.gguf

# What range do the weights have, layer by layer?
tenskit stats model.gguf 'blk.*.ffn_down.weight'

# Make your own GGUF with the mix somebody else chose (tenspile makes it, from the original model)
tenskit recipe theirs.gguf > mix.recipe
tenspile make mix.recipe ORG/NAME mine.gguf

# Take a quantized tensor into Python, unpacked and with its shape: numpy.load("w.npy")
tenskit cat --npy model.gguf blk.0.attn_q.weight > w.npy

# How do the chat templates differ?
diff <(tenskit get --chat-template old.gguf) <(tenskit get --chat-template new.gguf)

# Every tensor's size in bytes, added up by format
tenskit ls model.gguf | awk '{ n[$2] += $4 } END { for (t in n) print t, n[t] }'
```

## Made for scripts

- In a pipe there is one item on each line, tabs between columns, no heading, and exact numbers. `--table` gives the
  layout of a terminal, for `less`.
- `--json` gives one JSON document.
- The exit code is 0 for done, 1 when nothing matched, a fault was found or two models differ, and 2 for an error, as with `grep`.
- Results go to standard output and everything else to standard error.
- Names and text from a file are shown with control characters escaped, so that a file cannot send commands to your
  terminal.

## What it does not do yet

- Online it shows one file at a time, so only one part of a split model, and it cannot sign in, so private models and those
  whose terms have to be accepted cannot be read there. On your own disk both work.
- `tenskit diff` matches a Hugging Face model with its GGUF conversion for Llama, Qwen 2 to 3.5, Gemma 3 and 4, Phi 3 and
  LFM2. For other kinds it says so. Two files of the same format can always be compared.
- It does not read PyTorch's `.bin` and `.pt` files.

Something wrong or missing? Please open an [issue](https://github.com/goldnode/tenskit/issues).

## Building it

It needs Rust 1.99 or newer and a C compiler.

```bash
git clone https://github.com/goldnode/tenskit && cd tenskit
make build        # target/release/tenskit
make install      # copies everything to ~/.local; or: sudo make install PREFIX=/usr/local
```

Without `make`, as on Windows: `cargo build --release`.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. [NOTICE.md](NOTICE.md) names what comes from other projects, and the licences of the libraries in the program
are in [THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
