# Commenting standard

How tenskit's code is commented.

The people who maintain this code may never have read a model file's format or another tool's source. Someone
who knows Rust should be able to understand the code from its comments: what each piece is for, why it is shaped the
way it is, and which outside documents it follows. The compiler checks some of these rules (see "Lints"
below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # Folding repeated layers
//!
//! Writes tensors that differ only in the number of their layer as one line.
//!
//! ```text
//!   blk.0.attn_q.weight
//!   blk.1.attn_q.weight   ->   blk.{0-2}.attn_q.weight
//!   blk.2.attn_q.weight
//! ```
```
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **What the caller must know**: what an option does, what is written, what a default is, and what is refused.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

Doc comments describe the program for its users and maintainers: its behaviour, in its own terms. Where the code follows
another project's source, that goes in a plain comment (rule 3).

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Outside sources are named, with their commit

When code follows another project's source, name it, pinned to a commit, in a plain `//` comment beside the code, so a
maintainer can open the same lines:

```rust
/// The codes and their names.
// UPSTREAM llama.cpp 6a1e889f728c include/llama.h `enum llama_ftype`
const FILE_TYPES: [(u64, &str); 38] = [ ... ];
```

State the behaviour itself in the doc comment as well: the reader should not need the source to know what the
program does.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: no line break is added in a pipe or a file. A template is copied to be put into another model, and one more
// line break at its end would change what that model reads.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The crate forbids `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`). A change that seems to need it is a
reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a tensor's *kind* is its name without its layer").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
