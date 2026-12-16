//! Cutting text into the pieces the merges run inside: Qwen's variant of GPT-2's pattern.
//!
//! The reference tokenizer cuts with this regular expression, first alternative that matches wins:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! It is written out by hand here: the lookahead needs a backtracking engine otherwise, and each alternative
//! comes down to a run of one class of character. Letters and numbers are Unicode's general categories L and N
//! (not `char::is_alphabetic`, which also takes the vowel signs of Indic scripts, where the reference cuts).
//! The reference's tables are Unicode 16's: a letter or number encoded since is one here and a symbol there, which
//! moves a cut but, with no merge learnt across such a character, not the ids.

use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// What the pattern tells apart in a character.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    /// `\p{L}`.
    Letter,
    /// `\p{N}`.
    Number,
    /// `\r` or `\n`.
    Newline,
    /// The rest of `\s`.
    Space,
    /// Punctuation, symbols, marks, controls: `[^\s\p{L}\p{N}]`.
    Other,
}

fn class(c: char) -> Class {
    if c.is_ascii() {
        return match c {
            'a'..='z' | 'A'..='Z' => Class::Letter,
            '0'..='9' => Class::Number,
            '\r' | '\n' => Class::Newline,
            ' ' | '\t' | '\x0b' | '\x0c' => Class::Space,
            _ => Class::Other,
        };
    }
    match c.general_category_group() {
        GeneralCategoryGroup::Letter => Class::Letter,
        GeneralCategoryGroup::Number => Class::Number,
        _ if c.is_whitespace() => Class::Space,
        _ => Class::Other,
    }
}

/// The length in bytes of the run of `wanted` characters `text` starts with.
fn run(text: &str, wanted: impl Fn(Class) -> bool) -> usize {
    text.char_indices().find(|&(_, c)| !wanted(class(c))).map_or(text.len(), |(at, _)| at)
}

/// The length of the contraction ending (`s`, `t`, `re`, `ve`, `m`, `ll`, `d`, in either case) that `text`, what
/// follows an apostrophe, starts with. The long s counts as an s: the reference ignores case by Unicode's folding.
fn contraction(text: &str) -> Option<usize> {
    let mut chars = text.chars();
    let first = chars.next()?;
    if first == 'ſ' {
        return Some(first.len_utf8());
    }
    let second = chars.next().map(|c| c.to_ascii_lowercase());
    match (first.to_ascii_lowercase(), second) {
        ('s' | 't' | 'm' | 'd', _) => Some(1),
        ('r' | 'v', Some('e')) | ('l', Some('l')) => Some(2),
        _ => None,
    }
}

/// The length in bytes of the piece `text` starts with. `text` is not empty; its end is the end of the text the
/// pattern sees (an added token on either side is a boundary).
fn piece_len(text: &str) -> usize {
    let mut chars = text.chars();
    let Some(first) = chars.next() else { return 0 };
    let rest = chars.as_str();
    let kind = class(first);
    let is = |wanted: Class| move |c: Class| c == wanted;

    // 's, 't, 're, 've, 'm, 'll, 'd.
    if first == '\''
        && let Some(len) = contraction(rest)
    {
        return 1 + len;
    }
    // A word: letters, behind at most one character that is no letter, number or newline (the space before it).
    match kind {
        Class::Letter => return first.len_utf8() + run(rest, is(Class::Letter)),
        Class::Space | Class::Other => {
            let letters = run(rest, is(Class::Letter));
            if letters > 0 {
                return first.len_utf8() + letters;
            }
        }
        Class::Number | Class::Newline => {}
    }
    // Numbers go one character at a time.
    if kind == Class::Number {
        return first.len_utf8();
    }
    // Punctuation and symbols: a run of them, behind at most one space, with the newlines that follow.
    let symbols_at = match kind {
        Class::Other => Some(0),
        _ if first == ' ' && rest.chars().next().is_some_and(|c| class(c) == Class::Other) => Some(1),
        _ => None,
    };
    if let Some(at) = symbols_at {
        let end = at + run(&text[at..], is(Class::Other));
        return end + run(&text[end..], is(Class::Newline));
    }
    // What is left starts with white space.
    let blank = run(text, |c| matches!(c, Class::Space | Class::Newline));
    // Up to its last newline, when it has one.
    if let Some(newline) = text[..blank].rfind(['\r', '\n']) {
        return newline + 1;
    }
    // All of it at the end of the text; otherwise all but the last character, which goes with what follows.
    let last = text[..blank].chars().next_back().map_or(0, char::len_utf8);
    if blank == text.len() || blank == last { blank } else { blank - last }
}

/// The pieces of `text`, in order; together they are the whole of it.
pub(crate) fn pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (piece, after) = rest.split_at(piece_len(rest));
        rest = after;
        Some(piece)
    })
}

#[cfg(test)]
mod tests {
    use super::pieces;

    fn cut(text: &str) -> Vec<&str> {
        pieces(text).collect()
    }

    #[test]
    fn words_carry_the_space_before_them() {
        assert_eq!(cut("a red  fox"), ["a", " red", " ", " fox"]);
        assert_eq!(cut("tabs\tand\u{3000}wide"), ["tabs", "\tand", "\u{3000}wide"]);
        assert_eq!(cut("(yes) [no]"), ["(yes", ")", " [", "no", "]"]);
    }

    #[test]
    fn contractions_come_off_in_either_case() {
        assert_eq!(cut("don't WE'LL they'd"), ["don", "'t", " WE", "'LL", " they", "'d"]);
        assert_eq!(cut("'sample 'quoted'"), ["'s", "ample", " '", "quoted", "'"]);
    }

    #[test]
    fn numbers_go_one_by_one() {
        assert_eq!(cut("85mm 3.14 ½"), ["8", "5", "mm", " ", "3", ".", "1", "4", " ", "½"]);
    }

    #[test]
    fn symbols_take_the_newlines_after_them() {
        assert_eq!(cut("one.\n\ntwo... three"), ["one", ".\n\n", "two", "...", " three"]);
        assert_eq!(cut("a ,b"), ["a", " ,", "b"]);
    }

    #[test]
    fn white_space_ends_at_its_last_newline_or_leaves_one_for_the_word() {
        assert_eq!(cut("a \n  b"), ["a", " \n", " ", " b"]);
        assert_eq!(cut("a\r\n"), ["a", "\r\n"]);
        assert_eq!(cut("a   "), ["a", "   "]);
        assert_eq!(cut("   1"), ["  ", " ", "1"]);
    }

    #[test]
    fn vowel_signs_are_not_letters() {
        // Hindi: the reference cuts before each dependent vowel sign and virama (marks, not letters).
        assert_eq!(cut("हिन्दी"), ["ह", "िन", "्द", "ी"]);
    }
}
