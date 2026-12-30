//! # What `check` can find
//!
//! The rules `tenskit check` names, with what each means and what to do. The rules of the file formats are the format
//! library's, with its names and its words; those of files as a whole (cut off, a part missing, not a model) are here.
//!
//! `tenskit check --explain` prints an entry, and `man/tenskit-checks.7` lists them all: a test compares the two.

/// A rule of tenskit's own.
pub struct Rule {
    /// Its name.
    pub id: &'static str,
    /// What it asks for.
    pub text: &'static str,
    /// What to do about a file that breaks it.
    pub advice: &'static str,
}

const AGAIN: &str = "Download the file again.";

/// tenskit's own rules.
pub const OWN: [Rule; 15] = [
    Rule {
        id: "not-a-model",
        text: "the file is a GGUF or safetensors file, whatever its name says",
        advice: "The message says what it probably is instead. A Git LFS pointer is fetched with \"git lfs pull\"; a web \
                 page often means that the site wanted you to log in.",
    },
    Rule {
        id: "cut-off",
        text: "the file is as long as its header says",
        advice: "The download stopped early. Download it again, or let the program that fetched it go on.",
    },
    Rule {
        id: "extra-data",
        text: "nothing follows the last tensor",
        advice: "Programs do not look at what follows, so the model may well work. Two downloads joined into one file can \
                 be the cause.",
    },
    Rule {
        id: "unfinished-download",
        text: "no download of the file is still under way",
        advice: "A download program keeps a file of its own beside this one until it has finished. Let it go on, or \
                 download the file again.",
    },
    Rule { id: "missing-part", text: "every part of a split model is there", advice: "Download the missing file." },
    Rule {
        id: "parts-do-not-fit",
        text: "the parts of a split model belong together",
        advice: "Files of different models or versions may have been mixed. Download all the parts again.",
    },
    Rule {
        id: "missing-tensor",
        text: "every tensor the index of a model directory lists is in one of its files",
        advice: "The index and the files are of different versions. Download the directory again.",
    },
    Rule {
        id: "index-differs",
        text: "the index of a model directory names the file each tensor is in",
        advice: "Some programs go by the index and will not find the tensor. Download the directory again.",
    },
    Rule { id: "bad-json", text: "the settings files of a model directory are JSON", advice: AGAIN },
    Rule {
        id: "hash-differs",
        text: "the contents are the ones the hash was made from",
        advice: "The file was damaged or changed after it was downloaded, or is another version. Download it again unless \
                 you changed it yourself.",
    },
    Rule {
        id: "no-recorded-hash",
        text: "--hash finds a hash that was recorded when the file was downloaded",
        advice: "The contents were not compared. Find the SHA-256 on the site the file came from, and give it with \
                 --sha256.",
    },
    Rule {
        id: "nan-values",
        text: "every weight is a number",
        advice: "A model with such a weight gives nonsense or nothing. If it was downloaded, compare its hash; if you made \
                 it, look for the step that divided by zero or ran out of range.",
    },
    Rule {
        id: "infinite-values",
        text: "every weight is finite",
        advice: "Converting large numbers to F16, which ends at 65504, is a common cause: BF16 has the range of F32. A \
                 tensor that is a mask and not a weight may hold infinities on purpose.",
    },
    Rule {
        id: "constant-tensor",
        text: "the values of a matrix are not all the same",
        advice: "Some models have an unused matrix of zeros on purpose. Otherwise a part of the file was never written: \
                 compare its hash.",
    },
    Rule {
        id: "zero-gap",
        text: "no tensor has a long run of zero bytes in it",
        advice: "A download that lost a piece looks like this: compare its hash. Unused rows of a token table, and models \
                 made sparse on purpose, look the same and are sound.",
    },
];

/// The name given to an oddity a reader reports without naming a rule.
pub const UNUSUAL: &str = "unusual";

/// The text of `--explain`, or `None` if there is no such rule.
pub fn explain(id: &str) -> Option<String> {
    if id == UNUSUAL {
        return Some(format!("{UNUSUAL}\n  The file holds something few files do. It breaks no rule.\n"));
    }
    if let Some(rule) = OWN.iter().find(|rule| rule.id == id) {
        return Some(format!("{id}\n  The rule: {}.\n  What to do: {}\n", rule.text, rule.advice));
    }
    let rule = tensformats::rules::by_id(id)?;
    let advice = match rule.on_fail {
        tensformats::rules::OnFail::Reject => {
            "Other programs may refuse the file. If its size is right, it was made wrongly or damaged: compare its hash, \
             then ask whoever made it."
        }
        _ => "Most programs read the file all the same. It can be left as it is.",
    };
    Some(format!("{id}\n  The rule: {}.\n  What to do: {advice}\n", rule.text))
}
