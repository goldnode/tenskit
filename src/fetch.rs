//! # Reading the start of a file on a web site
//!
//! Fetches as much of a file as its header takes, and no more than twice that:
//!
//! ```text
//!   the file     | header                 | the tensors' data ...            |
//!   first        |----------|                 1 MiB, or the whole file if it is smaller
//!   then         |          |-----------|     what the header says it still needs, at least as much again
//! ```
//!
//! Only parts of the file are asked for. A site that answers with the whole of a larger file is not listened to any
//! further. What arrives is as little to be trusted as any other file, and there is a limit to how much is kept.
//!
//! Every request goes over HTTPS, also after a site has passed it on to another one (Hugging Face keeps its files on other
//! servers). It names the file and the part, and says nothing about the person or their machine.
//!
//! Not here: whether tenskit may go online at all (`crate::online`), which must have been settled before.

use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tensformats::header::{FileHeader, HeaderStart, read_start};
use ureq::http::{HeaderMap, StatusCode, header};

use crate::model::{explain, options};
use crate::online::Address;
use crate::text::{clean, size};

/// How much is asked for first. Most safetensors headers fit, and so do GGUF headers with small vocabularies.
const FIRST: u64 = 1 << 20;

/// How much is fetched at most. Real headers are shorter: the longest in 400 public models has 18 MiB.
const MOST: u64 = 64 << 20;

/// How long to wait for a connection, and then for each piece of an answer.
const PATIENCE: Duration = Duration::from_secs(30);

/// Reads the header of the file at an address. Also gives the length of the file.
///
/// # Errors
///
/// A message for the person when the site does not give the file, or it is no model. `shown` stands for the file in it.
pub fn header(address: &Address, shown: &Path) -> Result<(FileHeader, u64), String> {
    let site = Site { agent: agent(true), url: &address.url, host: clean(&address.host).into_owned(), etag: None };
    site.header(shown)
        .map_err(|e| if e.starts_with(&*shown.to_string_lossy()) { e } else { format!("{}: {e}", shown.display()) })
}

/// The client that makes the requests; the tests' own site has no HTTPS.
fn agent(https_only: bool) -> ureq::Agent {
    // DECISION: ring's cryptography, as the tens libraries use. ureq's own choice, aws-lc-rs, needs CMake to build.
    // rustls marks ring's as deprecated since it has no post-quantum key exchange; to be looked at again before a rustls
    // that drops it.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(Arc::new(provider)).build();
    let config = ureq::Agent::config_builder()
        .tls_config(tls)
        .https_only(https_only)
        .max_redirects(5)
        .http_status_as_error(false)
        .timeout_connect(Some(PATIENCE))
        .timeout_recv_response(Some(PATIENCE))
        .timeout_per_read(Some(PATIENCE))
        .build();
    ureq::Agent::new_with_config(config)
}

/// A part of a file that a site gave.
struct Part {
    bytes: Vec<u8>,
    /// The length of the whole file.
    length: u64,
}

struct Site<'a> {
    agent: ureq::Agent,
    url: &'a str,
    /// Its name, safe to show.
    host: String,
    /// What the site called the version of the file it gave first.
    etag: Option<Vec<u8>>,
}

impl Site<'_> {
    fn header(mut self, shown: &Path) -> Result<(FileHeader, u64), String> {
        let Part { mut bytes, length } = self.part(0, FIRST)?;
        loop {
            let have = bytes.len() as u64;
            // With the length given, a header that claims more than the file has is an error and not a reason to go on.
            let needed = match read_start(&bytes, Some(length), shown, &options()) {
                Ok(HeaderStart::Whole(header)) => return Ok((header, length)),
                Ok(HeaderStart::NeedsMore { at_least }) => at_least,
                Err(e) => return Err(explain(shown, e, &bytes)),
            };
            if needed > MOST || needed <= have {
                return Err(format!("its header is damaged: it claims to be longer than {}", size(MOST)));
            }
            let end = needed.max(2 * have).min(MOST).min(length);
            let next = self.part(have, end)?;
            if next.length != length {
                return Err(changed());
            }
            bytes.extend(next.bytes);
        }
    }

    /// Fetches the bytes from `start` to before `end`, or to the end of the file if that comes first.
    fn part(&mut self, start: u64, end: u64) -> Result<Part, String> {
        let host = &self.host;
        let range = format!("bytes={start}-{}", end - 1);
        let answer = self.agent.get(self.url).header(header::RANGE, range).call();
        let mut answer = answer.map_err(|e| format!("{host} could not be read: {}", clean(&e.to_string())))?;
        let place = match answer.status() {
            StatusCode::PARTIAL_CONTENT => {
                let place = place(answer.headers()).filter(|(from, to, _)| *from == start && *to <= end);
                Some(place.ok_or_else(|| format!("{host} gave another part of the file than was asked for"))?)
            }
            // The whole file from its beginning, whatever was asked for.
            StatusCode::OK => None,
            other => return Err(refused(host, other)),
        };
        let etag = answer.headers().get(header::ETAG).map(|v| v.as_bytes().to_vec());
        if start == 0 {
            self.etag = etag;
        } else if self.etag != etag {
            return Err(changed());
        }
        // One byte more than was asked for shows that there is more.
        let mut bytes = Vec::new();
        let body = answer.body_mut().as_reader();
        let read = body.take(end - start + 1).read_to_end(&mut bytes);
        read.map_err(|e| format!("{host} stopped in the middle: {}", clean(&e.to_string())))?;
        let got = bytes.len() as u64;
        match place {
            Some((from, to, length)) if got == to - from => Ok(Part { bytes, length }),
            Some(_) => Err(format!("{host} did not give all of the part it promised; try again")),
            None if start == 0 && got <= end => Ok(Part { bytes, length: got }),
            None => Err(format!("{host} gives whole files only, and not just the start of one; download it first")),
        }
    }
}

fn changed() -> String {
    "the file was changed on the site while it was read; try again".into()
}

/// Where a part begins and ends, and the length of the file: `Content-Range: bytes 0-99/1234` is 0, 100 and 1234.
fn place(headers: &HeaderMap) -> Option<(u64, u64, u64)> {
    let text = headers.get(header::CONTENT_RANGE)?.to_str().ok()?;
    let (range, length) = text.strip_prefix("bytes ")?.split_once('/')?;
    let (from, last) = range.split_once('-')?;
    let (from, last, length): (u64, u64, u64) =
        (from.trim().parse().ok()?, last.trim().parse().ok()?, length.trim().parse().ok()?);
    (from <= last && last < length).then_some((from, last + 1, length))
}

/// What a site's refusal means.
fn refused(host: &str, status: StatusCode) -> String {
    match status.as_u16() {
        // Hugging Face says 401 for a repository that does not exist too, so that nobody learns of private ones.
        401 | 403 => format!(
            "{host} does not give it to everyone (answer {}): it may be private, or need you to log in or accept its terms, \
             which tenskit cannot do; or there is no such file",
            status.as_u16()
        ),
        404 | 410 => format!("there is no such file on {host}"),
        416 => format!("the file on {host} is empty"),
        429 => format!("{host} has had too many requests from here; try again later"),
        other => format!("{host} did not give the file (answer {other})"),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    use super::*;

    /// How the site of a test answers.
    #[derive(Clone, Copy, PartialEq)]
    enum Manner {
        Good,
        /// Gives the whole file whatever is asked for.
        WholeOnly,
        /// Has another version of the file each time.
        Changing,
        /// Ends the connection before all of a part is sent.
        Short,
        Status(u16),
        /// Sends the first request to another path.
        PassesOn,
    }

    /// Reads the header of `file` from a site on this machine. Also gives the parts that were asked for.
    fn visit(file: &[u8], manner: Manner) -> (Result<(FileHeader, u64), String>, Vec<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let asked = Mutex::new(Vec::new());
        let result = std::thread::scope(|scope| {
            scope.spawn(|| {
                for connection in listener.incoming() {
                    let mut connection = connection.unwrap();
                    let lines: Vec<String> = BufReader::new(&connection)
                        .lines()
                        .map_while(Result::ok)
                        .take_while(|line| !line.is_empty())
                        .map(|line| line.to_lowercase())
                        .collect();
                    if lines[0].contains("/stop") {
                        return;
                    }
                    let range = lines.iter().find_map(|line| line.strip_prefix("range: bytes=")).unwrap().to_string();
                    let (from, last) = range.split_once('-').unwrap();
                    let from: usize = from.parse().unwrap();
                    let end = (last.parse::<usize>().unwrap() + 1).min(file.len());
                    let visits = {
                        let mut asked = asked.lock().unwrap();
                        asked.push(range.clone());
                        asked.len()
                    };
                    let mut head = |status: &str, more: &str, length: usize| {
                        let head =
                            format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {length}\r\n{more}\r\n");
                        let _ = connection.write_all(head.as_bytes());
                    };
                    let body = match manner {
                        Manner::Status(code) => {
                            head(&format!("{code} No"), "", 0);
                            &[]
                        }
                        Manner::WholeOnly => {
                            head("200 OK", "", file.len());
                            file
                        }
                        Manner::PassesOn if lines[0].contains("/first") => {
                            head("302 Found", "Location: /second\r\n", 0);
                            &[]
                        }
                        _ => {
                            let version = if manner == Manner::Changing { visits } else { 0 };
                            let more = format!(
                                "ETag: \"{version}\"\r\nContent-Range: bytes {from}-{}/{}\r\n",
                                end - 1,
                                file.len()
                            );
                            head("206 Partial Content", &more, end - from);
                            &file[from..if manner == Manner::Short { end - 1 } else { end }]
                        }
                    };
                    let _ = connection.write_all(body);
                }
            });
            let url = format!("http://127.0.0.1:{port}/first");
            let site = Site { agent: agent(false), url: &url, host: "here".into(), etag: None };
            let result = site.header(Path::new("m"));
            let mut last = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
            last.write_all(b"GET /stop HTTP/1.1\r\n\r\n").unwrap();
            result
        });
        (result, asked.into_inner().unwrap())
    }

    /// A safetensors file whose header is `header` bytes long, with a little data.
    fn safetensors(header: usize) -> Vec<u8> {
        let mut json = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#.to_vec();
        json.resize(header, b' ');
        [&(header as u64).to_le_bytes()[..], &json, &[0; 8]].concat()
    }

    #[test]
    fn a_header_is_fetched_and_little_more() {
        let small = safetensors(100);
        let (found, asked) = visit(&small, Manner::Good);
        let (header, length) = found.unwrap();
        assert_eq!((header.tensors.len(), length, header.file_len()), (1, 116, 116));
        assert_eq!(asked, ["0-1048575"]);

        // A longer one: what is there already is not fetched again.
        let long = safetensors(3 << 20);
        let (found, asked) = visit(&long, Manner::Good);
        assert_eq!(found.unwrap().0.tensors[0].name, "a");
        assert_eq!(asked, ["0-1048575".to_string(), format!("1048576-{}", (3 << 20) + 7)]);
        assert_eq!(visit(&small, Manner::PassesOn).0.unwrap().1, 116);
        // A small file may as well come whole.
        assert_eq!(visit(&small, Manner::WholeOnly).0.unwrap().1, 116);
    }

    #[test]
    fn a_site_that_does_not_do_what_was_asked() {
        let long = safetensors(3 << 20);
        let says = |file: &[u8], manner, words: &str| {
            let error = visit(file, manner).0.unwrap_err();
            assert!(error.contains(words), "{words}: {error}");
        };
        says(&long, Manner::WholeOnly, "whole files only");
        says(&long, Manner::Changing, "changed on the site");
        says(&long, Manner::Short, "stopped in the middle");
        says(&long, Manner::Status(401), "does not give it to everyone (answer 401)");
        says(&long, Manner::Status(404), "no such file on here");
        says(&long, Manner::Status(500), "answer 500");
        says(b"<!DOCTYPE html><html>log in</html>", Manner::Good, "web page");
        // A length that is damaged does not make it fetch without end.
        let mut damaged = safetensors(3 << 20);
        damaged[..8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        let (found, asked) = visit(&damaged, Manner::Good);
        assert!(found.is_err() && asked.len() == 1, "{asked:?}");
    }

    #[test]
    fn only_https() {
        let address = Address { url: "http://127.0.0.1:9/m".into(), host: "here".into(), file: "m".into() };
        assert!(header(&address, Path::new("m")).unwrap_err().contains("https"));
    }
}
