//! # Comparing a file with the hash recorded when it was downloaded
//!
//! Programs that download models keep the hash the site gave for each file. Three such places are known here:
//!
//! ```text
//!   the Hugging Face cache     snapshots/<commit>/<file> is a link to blobs/<hash>
//!   hf download --local-dir    <dir>/.cache/huggingface/download/<file>.metadata has it on its second line
//!   Ollama                     blobs/sha256-<hash>
//! ```
//!
//! On Hugging Face a large file is known by its SHA-256, and a small one by its Git hash: that of the text
//! `blob <length>`, a zero byte and the contents. Which it is shows in its length, and in one case only by trying both.
//!
//! A match says that the file is what was downloaded. It does not say that it is the newest version.
// UPSTREAM huggingface_hub, as read on 2026-12-28: src/huggingface_hub/_local_folder.py `write_download_metadata` for the
// three lines of a .metadata file, and file_download.py `_local_file_matches_sha256_etag` for the two kinds of 64 digits

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use sha1::{Digest, Sha1};
use sha2::Sha256;

use crate::progress::Progress;

/// Up to this length a file can be kept in Git itself, and so be known by its Git hash.
const GIT_FILE_LIMIT: u64 = 10 * 1024 * 1024;

/// The hash recorded for the file at `path`, in lower case, if one is found.
pub fn recorded(path: &Path) -> Option<String> {
    if let Ok(real) = path.canonicalize() {
        let name = real.file_name()?.to_str()?;
        if let Some(hash) = name.strip_prefix("sha256-").filter(|h| h.len() == 64 && is_hash(h)) {
            return Some(hash.to_lowercase());
        }
        if is_hash(name) && real.parent()?.file_name()? == "blobs" {
            return Some(name.to_lowercase());
        }
    }
    // Of a link, the record can be with the file it leads to.
    let real = path.canonicalize().ok();
    [std::path::absolute(path).ok(), real].into_iter().flatten().find_map(|full| in_metadata(&full))
}

/// The hash that `hf download --local-dir` recorded for the file at `full`, in the directory it is in or one above.
fn in_metadata(full: &Path) -> Option<String> {
    full.ancestors().skip(1).find_map(|root| {
        let within = full.strip_prefix(root).ok()?;
        let mut record = root.join(".cache/huggingface/download").join(within).into_os_string();
        record.push(".metadata");
        let mut text = String::new();
        File::open(record).ok()?.take(4096).read_to_string(&mut text).ok()?;
        text.lines().nth(1).map(str::trim).filter(|line| is_hash(line)).map(str::to_lowercase)
    })
}

/// Whether the text is a hash of a length used here: 64 digits for SHA-256, 40 for Git's usual one.
pub fn is_hash(text: &str) -> bool {
    [40, 64].contains(&text.len()) && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Reads the file and compares it with `wanted`, in lower case. `Ok(None)` if it matches, and otherwise the hash it has.
///
/// # Errors
///
/// When the file cannot be read.
pub fn differs(path: &Path, wanted: &str, progress: bool) -> io::Result<Option<String>> {
    let length = std::fs::metadata(path)?.len();
    let blob = format!("blob {length}\0");
    if wanted.len() == 40 {
        let mut hash = Sha1::new_with_prefix(&blob);
        feed(path, length, progress, |bytes| hash.update(bytes))?;
        let found = hex(&hash.finalize());
        return Ok((found != wanted).then_some(found));
    }
    let mut hash = Sha256::new();
    let mut git = (length <= GIT_FILE_LIMIT).then(|| Sha256::new_with_prefix(&blob));
    feed(path, length, progress, |bytes| {
        hash.update(bytes);
        if let Some(git) = &mut git {
            git.update(bytes);
        }
    })?;
    let found = hex(&hash.finalize());
    let same = found == wanted || git.is_some_and(|git| hex(&git.finalize()) == wanted);
    Ok((!same).then_some(found))
}

/// Reads the file piece by piece. With `progress`, how far it is shows on a terminal.
fn feed(path: &Path, length: u64, progress: bool, mut take: impl FnMut(&[u8])) -> io::Result<()> {
    let progress = Progress::new(length, progress);
    let mut file = File::open(path)?;
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = match file.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        take(&buffer[..n]);
        progress.add(n as u64);
    }
}

/// Bytes as digits, two for each, in lower case.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
