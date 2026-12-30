//! # Text for people
//!
//! Sizes and counts in readable form, and text from model files made safe to show.
//!
//! A model file comes from the internet, and its names and values can hold anything: a terminal obeys some control
//! characters (they move the cursor, change the title, hide text), and a tab or a line break would break the one item
//! per line that scripts rely on. So nothing from a file is written before it has been through [`clean`] or
//! [`visible`].

use std::borrow::Cow;

/// Whether a character is shown as an escape: control characters, and the marks that make text run in the other
/// direction, which can make a name look like another.
fn unsafe_to_show(c: char) -> bool {
    c.is_control() || matches!(c, '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

fn escape(text: &str, keep: impl Fn(char) -> bool) -> Cow<'_, str> {
    if !text.chars().any(|c| unsafe_to_show(c) && !keep(c)) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if unsafe_to_show(c) && !keep(c) { out.extend(c.escape_default()) } else { out.push(c) }
    }
    Cow::Owned(out)
}

/// Text on one line: line breaks, tabs and every other control character become escapes such as `\n`.
pub fn clean(text: &str) -> Cow<'_, str> {
    escape(text, |_| false)
}

/// Text that may have several lines: line breaks and tabs stay, every other control character becomes an escape.
pub fn visible(text: &str) -> Cow<'_, str> {
    escape(text, |c| c == '\n' || c == '\t')
}

/// One item of a list, on one line. A backslash is doubled, so that a line break in the item (`\n`) cannot be
/// confused with a backslash and an `n`.
pub fn item(text: &str) -> String {
    clean(&text.replace('\\', "\\\\")).into_owned()
}

/// `text` cut to `max` characters, with `...` in place of the rest.
pub fn cut(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

/// Three significant figures: `8.00`, `76.2`, `762`.
fn three_figures(value: f64) -> String {
    // The limits are where rounding reaches the next power of ten, so that 9.996 is "10.0" and not "10.00".
    if value < 9.995 {
        format!("{value:.2}")
    } else if value < 99.95 {
        format!("{value:.1}")
    } else {
        format!("{value:.0}")
    }
}

/// A number of bytes in units of 1024: `762 MiB`.
pub fn size(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = "B";
    for next in ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"] {
        if value < 1023.5 {
            break;
        }
        value /= 1024.0;
        unit = next;
    }
    format!("{} {unit}", three_figures(value))
}

/// A count in units of 1000, as parameters are counted: `1.24B`, `262K`.
pub fn count(n: u64) -> String {
    if n < 1000 {
        return n.to_string();
    }
    let mut value = n as f64;
    let mut unit = "";
    for next in ["K", "M", "B", "T"] {
        if value < 999.5 {
            break;
        }
        value /= 1000.0;
        unit = next;
    }
    format!("{}{unit}", three_figures(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_counts() {
        assert_eq!(size(0), "0 B");
        assert_eq!(size(1023), "1023 B");
        assert_eq!(size(1024), "1.00 KiB");
        assert_eq!(size(8192), "8.00 KiB");
        assert_eq!(size(1024 * 1024 - 1), "1.00 MiB");
        assert_eq!(size(807_694_464), "770 MiB");
        assert_eq!(size(u64::MAX), "16.0 EiB");
        assert_eq!(count(999), "999");
        assert_eq!(count(999_999), "1.00M");
        assert_eq!(count(1_235_814_432), "1.24B");
        assert_eq!(count(9_996_000), "10.0M");
    }

    #[test]
    fn text_from_a_file_cannot_command_the_terminal() {
        assert_eq!(clean("a\u{1b}[2Jb\tc\nd"), "a\\u{1b}[2Jb\\tc\\nd");
        assert_eq!(visible("a\u{1b}]0;x\u{7}\n\tb"), "a\\u{1b}]0;x\\u{7}\n\tb");
        assert_eq!(clean("safe\u{202E}txet"), "safe\\u{202e}txet");
        assert_eq!(clean("caf\u{e9} \u{4f60}"), "caf\u{e9} \u{4f60}");
        assert_eq!(item("\\n"), "\\\\n");
        assert_eq!(item("\n"), "\\n");
    }

    #[test]
    fn long_text_is_cut_between_characters() {
        assert_eq!(cut("\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}", 4), "\u{e9}...");
        assert_eq!(cut("four", 4), "four");
    }
}
