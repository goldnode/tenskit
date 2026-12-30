//! # Addresses, and leave to go online
//!
//! tenskit goes online only for an address the person typed, and only with their leave:
//!
//! ```text
//!   hf://ORG/NAME/FILE  --address-->  Address  --permit-->  Ok: go ahead
//!   https://HOST/PATH                                       Err: why not, and what would allow it
//! ```
//!
//! The leave comes from the settings file (`crate::settings`), from `--online` or `--offline`, or from a question at the
//! terminal, in this order: a "never" in the file holds whatever else is given; then the options; then the file's
//! "always"; then the question. Where nobody can answer a question, the answer is no.
//!
//! Not here: fetching anything.

use std::io::{self, BufRead, IsTerminal, Write};

use crate::cli::Going;
use crate::out::warn;
use crate::settings::{Network, Settings};
use crate::text::clean;

/// Where Hugging Face's files are.
const HUGGING_FACE: &str = "huggingface.co";

/// The address of a file on a web site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Address {
    /// The address itself, beginning with `https://`.
    pub url: String,
    /// The site's name.
    pub host: String,
    /// The file's name.
    pub file: String,
}

/// The address `name` is, if it is one and not a path or the name of a model.
///
/// # Errors
///
/// A message for the person when it is one that tenskit does not read.
pub fn address(name: &str) -> Option<Result<Address, String>> {
    let (scheme, rest) = name.split_once("://")?;
    // The whole address is not shown again: one that a site made for a person can hold a key.
    let found = match scheme.to_ascii_lowercase().as_str() {
        "hf" => hugging_face(rest),
        "https" => web(rest),
        "http" => Err("only https addresses are read: with http, others can see and change what is fetched".into()),
        "file" => Err("give the path of the file by itself, without file://".into()),
        other => Err(format!("{}:// is not a kind of address tenskit reads; give https:// or hf://", clean(other))),
    };
    Some(found)
}

/// `ORG/NAME/FILE` or `ORG/NAME@REVISION/FILE`, as Hugging Face's own tools write it. FILE can be in folders.
fn hugging_face(rest: &str) -> Result<Address, String> {
    const FORM: &str = "the address of a file on Hugging Face is hf://ORG/NAME/FILE, or hf://ORG/NAME@REVISION/FILE";
    let parts: Vec<&str> = rest.split('/').collect();
    let [org, name, file @ ..] = parts.as_slice() else { return Err(FORM.into()) };
    if ["datasets", "spaces", "buckets"].contains(org) {
        return Err(format!("this address is of Hugging Face's {org}, and tenskit reads files of models"));
    }
    let (name, revision) = name.split_once('@').unwrap_or((name, "main"));
    if file.is_empty() || file == [""] {
        return Err(format!("give one of the repository's files too; {FORM}"));
    }
    // A revision with a slash in it is written with %2F, so that it is not taken for a folder.
    let revision = revision.replace("%2F", "/").replace("%2f", "/");
    in_repository(org, name, &revision, file, FORM)
}

fn in_repository(org: &str, name: &str, revision: &str, file: &[&str], form: &str) -> Result<Address, String> {
    let good = |part: &&str| !["", ".", ".."].contains(part);
    let name_of_file = file.last().filter(|_| file.iter().all(good) && [org, name, revision].iter().all(good));
    let last = name_of_file.ok_or(form)?;
    let path: Vec<String> = file.iter().map(|part| encode(part, false)).collect();
    Ok(Address {
        url: format!(
            "https://{HUGGING_FACE}/{}/{}/resolve/{}/{}",
            encode(org, false),
            encode(name, false),
            encode(revision, false),
            path.join("/")
        ),
        host: HUGGING_FACE.into(),
        file: last.to_string(),
    })
}

/// What comes after `https://`.
fn web(rest: &str) -> Result<Address, String> {
    let rest = rest.split('#').next().unwrap_or_default();
    let end = rest.find(['/', '?']).unwrap_or(rest.len());
    let (host, after) = rest.split_at(end);
    if host.contains('@') {
        return Err("an address with a user name or password in it is not read".into());
    }
    // Letters of other alphabets can look like these, and make one site's name look like another's.
    let plain = |c: char| c.is_ascii_alphanumeric() || ".-:[]".contains(c);
    if host.is_empty() || !host.chars().all(plain) {
        return Err(format!("{:?} is not the name of a web site", clean(host)));
    }
    let host = host.to_ascii_lowercase();
    let (path, query) = after.split_once('?').map_or((after, None), |(path, query)| (path, Some(query)));
    let parts: Vec<&str> = path.split('/').skip(1).collect();
    if [HUGGING_FACE, "www.huggingface.co", "hf.co"].contains(&host.as_str()) {
        // The address of the page about a file, which a browser shows, does as well as that of the file. `raw` gives a large
        // file's Git LFS pointer, which nobody wants.
        let [org, name, "blob" | "resolve" | "raw", revision, file @ ..] = parts.as_slice() else {
            return Err(
                "this is a page of Hugging Face and not a file; open one of the files there and give its address, \
                        or give hf://ORG/NAME/FILE"
                    .into(),
            );
        };
        let decoded = |part: &str| decode(part).ok_or("the address has a % that means nothing");
        let file = file.iter().map(|part| decoded(part)).collect::<Result<Vec<_>, _>>()?;
        let file: Vec<&str> = file.iter().map(String::as_str).collect();
        return in_repository(org, name, &decoded(revision)?, &file, "the address does not end in the name of a file");
    }
    let file = parts.last().filter(|part| !part.is_empty()).ok_or("the address does not end in the name of a file")?;
    let query = query.map(|q| format!("?{}", encode(q, true))).unwrap_or_default();
    let path: Vec<String> = parts.iter().map(|part| encode(part, true)).collect();
    Ok(Address {
        url: format!("https://{host}/{}{query}", path.join("/")),
        file: decode(file).unwrap_or_else(|| file.to_string()),
        host,
    })
}

/// A part of an address with what may not stand there written as `%` and its number. `written` is for a part that is
/// written so already, as far as it needs to be: its own signs keep their meaning.
fn encode(part: &str, written: bool) -> String {
    let mut out = String::new();
    for byte in part.bytes() {
        let plain = byte.is_ascii_alphanumeric() || b"-._~".contains(&byte);
        if plain || (written && b"%!$&'()*+,;=:@/?[]|".contains(&byte)) {
            out.push(byte.into());
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// The text a part of an address stands for; `None` if it stands for none.
fn decode(part: &str) -> Option<String> {
    let mut out = Vec::new();
    let mut bytes = part.bytes();
    while let Some(byte) = bytes.next() {
        out.push(match byte {
            b'%' => {
                let mut digit = || char::from(bytes.next()?).to_digit(16);
                (digit()? * 16 + digit()?) as u8
            }
            other => other,
        });
    }
    String::from_utf8(out).ok()
}

/// What is to be done about an address, before anyone is asked.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Go,
    /// Not allowed: why, and what would allow it.
    Refuse(String),
    Ask,
}

fn step(settings: &Settings, going: &Going, terminal: bool) -> Step {
    let refuse = |text: &str| Step::Refuse(text.into());
    match settings.network {
        Some(Network::Never) => refuse("your setting is never to go online; \"tenskit config network ask\" changes it"),
        _ if going.offline => refuse("--offline was given, and this is an address"),
        _ if going.online => Step::Go,
        Some(Network::Always) => Step::Go,
        Some(Network::Ask) | None if terminal => Step::Ask,
        Some(Network::Ask) => {
            refuse("your setting is to ask each time, and there is nobody to ask; --online allows it")
        }
        None => refuse(
            "you have not said whether tenskit may go online, and there is nobody to ask; --online allows it for this \
             run, and \"tenskit config network always\" from now on",
        ),
    }
}

/// Gives leave to read the start of the file at `address`, asking the person if that is what they want.
///
/// # Errors
///
/// A message for the person when it is not given.
pub fn permit(address: &Address, going: &Going) -> Result<(), String> {
    let mut settings = Settings::read()?;
    for name in &settings.unknown {
        warn(&format!("warning: {}: there is no setting {}", settings.path.display(), clean(name)));
    }
    // The question is written to standard error, so that the results can go to a pipe, and the answer is read from standard
    // input. Both must be a person's: a list of files piped into a loop is no answer.
    let terminal = io::stdin().is_terminal() && io::stderr().is_terminal();
    let (mut input, mut output) = (io::stdin().lock(), io::stderr());
    let fail = |e: io::Error| format!("the question could not be asked: {e}");
    match step(&settings, going, terminal) {
        Step::Go => return Ok(()),
        Step::Refuse(why) => return Err(why),
        Step::Ask => {}
    }
    let reply = ask(address, &mut input, &mut output).map_err(fail)?;
    let decided = match reply {
        Reply::Always => Some((Network::Always, "an address you give is read without asking")),
        Reply::Never => Some((Network::Never, "tenskit will not go online")),
        Reply::Yes | Reply::No => None,
    };
    if let Some((choice, words)) = decided {
        match settings.set_network(Some(choice)) {
            Ok(()) => {
                warn(&format!("set to {}: {words}. To change this later: tenskit config network ask", choice.name()))
            }
            // The answer holds for this run all the same.
            Err(e) => warn(&format!("warning: your answer could not be kept, and you will be asked again: {e}")),
        }
    }
    match reply {
        Reply::Yes | Reply::Always => Ok(()),
        Reply::No | Reply::Never => Err("stopped: nothing was sent".into()),
    }
}

/// What the person answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reply {
    /// Yes, this time.
    Yes,
    /// No, not this time.
    No,
    /// Yes, from now on.
    Always,
    /// No, from now on.
    Never,
}

/// Asks whether to go online for this address. Enter, and the end of the input, are a no.
fn ask(address: &Address, input: &mut impl BufRead, output: &mut impl Write) -> io::Result<Reply> {
    let (file, host) = (clean(&address.file), clean(&address.host));
    write!(
        output,
        "tenskit would read the start of {file} from {host}.\n\
         The site will see your network address and which file you asked for.\n\
         \n\
         \x20 y  Yes, this time (and ask again next time)\n\
         \x20 n  No, not this time (and ask again next time)\n\
         \x20 a  Always, and don't ask again\n\
         \x20 v  Never, and don't ask again\n\
         \n"
    )?;
    loop {
        write!(output, "Go online? [y/N/a/v] ")?;
        output.flush()?;
        let mut line = Vec::new();
        if input.read_until(b'\n', &mut line)? == 0 {
            // The input was ended on the line of the question.
            writeln!(output)?;
        }
        match String::from_utf8_lossy(&line).trim().to_lowercase().as_str() {
            "y" | "yes" => return Ok(Reply::Yes),
            "" | "n" | "no" => return Ok(Reply::No),
            "a" | "always" => return Ok(Reply::Always),
            "v" | "never" => return Ok(Reply::Never),
            _ => writeln!(output, "Please type y, n, a or v.")?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str) -> Result<(String, String), String> {
        address(name).unwrap().map(|a| (a.url, a.file))
    }

    #[test]
    fn a_file_on_hugging_face() {
        let there = |tail: &str| format!("https://huggingface.co/org/name/resolve/{tail}");
        let is = |name: &str, url: String, file: &str| assert_eq!(read(name), Ok((url, file.into())), "{name}");
        is("hf://org/name/m-Q4_K_M.gguf", there("main/m-Q4_K_M.gguf"), "m-Q4_K_M.gguf");
        is("HF://org/name@v1.0/a/b c.gguf", there("v1.0/a/b%20c.gguf"), "b c.gguf");
        is("hf://org/name@refs%2Fpr%2F1/m.gguf", there("refs%2Fpr%2F1/m.gguf"), "m.gguf");
        // What can be copied from a browser: the page of a file, and the address of its download button.
        is("https://huggingface.co/org/name/blob/main/a/m.gguf", there("main/a/m.gguf"), "m.gguf");
        is(
            "https://HuggingFace.co/org/name/resolve/main/m%20n.gguf?download=true",
            there("main/m%20n.gguf"),
            "m n.gguf",
        );
        is("https://hf.co/org/name/raw/main/m.gguf#L1", there("main/m.gguf"), "m.gguf");
        for bad in [
            "hf://",
            "hf://org/name",
            "hf://org/name/",
            "hf://org//m.gguf",
            "hf://org/name/../../x",
            "hf://datasets/org/name/m.gguf",
            "hf://org/name@/m.gguf",
            "https://huggingface.co/org/name",
            "https://huggingface.co/org/name/tree/main",
            "https://huggingface.co/org/name/blob/main",
            "https://huggingface.co/org/name/blob/main/%2",
            "https://huggingface.co/org/name/blob/main/%2E%2E/x",
        ] {
            assert!(read(bad).is_err(), "{bad}: {:?}", read(bad));
        }
    }

    #[test]
    fn a_file_on_another_site() {
        let found = address("https://Example.com:8443/a%20b/m\u{e9}.gguf?key=a%2Fb&x=1#top").unwrap().unwrap();
        assert_eq!(found.url, "https://example.com:8443/a%20b/m%C3%A9.gguf?key=a%2Fb&x=1");
        assert_eq!((found.host.as_str(), found.file.as_str()), ("example.com:8443", "m\u{e9}.gguf"));
        for bad in [
            "http://example.com/m.gguf",
            "ftp://example.com/m.gguf",
            "file:///m.gguf",
            "https://",
            "https://example.com",
            "https://example.com/a/",
            "https://huggingface.co@example.com/m.gguf",
            "https://hugging\u{0430}ce.co/m.gguf",
            "https://exa mple.com/m.gguf",
        ] {
            assert!(read(bad).is_err(), "{bad}: {:?}", read(bad));
        }
        // No line break gets into a request.
        assert_eq!(read("https://example.com/a\r\nb").unwrap().0, "https://example.com/a%0D%0Ab");
        assert!(address("Qwen/Qwen3-0.6B-GGUF:Q8_0").is_none() && address("C:\\models\\m.gguf").is_none());
    }

    #[test]
    fn who_decides() {
        let ask = |network, online, offline, terminal| {
            let settings = Settings { path: "x".into(), network, unknown: Vec::new() };
            step(&settings, &Going { online, offline }, terminal)
        };
        for terminal in [true, false] {
            // Never means never.
            for (online, offline) in [(false, false), (true, false), (false, true)] {
                let never = ask(Some(Network::Never), online, offline, terminal);
                assert!(matches!(never, Step::Refuse(_)), "{online} {offline} {terminal}");
            }
            for network in [None, Some(Network::Ask), Some(Network::Always)] {
                assert_eq!(ask(network, true, false, terminal), Step::Go);
                assert!(matches!(ask(network, false, true, terminal), Step::Refuse(_)));
            }
            assert_eq!(ask(Some(Network::Always), false, false, terminal), Step::Go);
        }
        for network in [None, Some(Network::Ask)] {
            assert_eq!(ask(network, false, false, true), Step::Ask);
            assert!(matches!(ask(network, false, false, false), Step::Refuse(_)));
        }
    }

    #[test]
    fn the_question() {
        let address = Address { url: "https://x/m".into(), host: "x".into(), file: "m\x1b[2J.gguf".into() };
        let answer = |typed: &str| {
            let mut said = Vec::new();
            let reply = ask(&address, &mut typed.as_bytes(), &mut said).unwrap();
            (reply, String::from_utf8(said).unwrap())
        };
        for (typed, reply) in [
            ("y\n", Reply::Yes),
            (" YES \r\n", Reply::Yes),
            ("n\n", Reply::No),
            ("\n", Reply::No),
            ("", Reply::No),
            ("a\n", Reply::Always),
            ("always", Reply::Always),
            ("V\n", Reply::Never),
            ("never\n", Reply::Never),
            // Anything else is asked again, and is never a yes.
            ("yo\n", Reply::No),
            ("ask\nv\n", Reply::Never),
        ] {
            assert_eq!(answer(typed).0, reply, "{typed:?}");
        }
        let said = answer("x\ny\n").1;
        assert!(said.contains("Please type y, n, a or v.") && !said.contains('\x1b'), "{said:?}");
    }
}
