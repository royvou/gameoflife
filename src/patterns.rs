//! Patterns and the Run Length Encoded (RLE) file format used by most Life software.
//!
//! Format reference: <https://conwaylife.com/wiki/Run_Length_Encoded>

use std::fmt::Write as _;

use crate::rules::Rule;

/// A finite set of live cells with a bounding box. `(0, 0)` is the top-left cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub cells: Vec<(u32, u32)>,
    /// Rule declared in the RLE header, if any.
    pub rule: Option<Rule>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RleError {
    Empty,
    UnexpectedChar(char),
    TooLarge,
}

impl std::fmt::Display for RleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "pattern contains no live cells"),
            Self::UnexpectedChar(c) => write!(f, "unexpected character '{c}' in RLE data"),
            Self::TooLarge => write!(f, "pattern is too large"),
        }
    }
}

impl std::error::Error for RleError {}

/// Patterns can never exceed the largest grid we support.
const MAX_EXTENT: u32 = 1 << 16;

impl Pattern {
    /// Builds a pattern from cells, normalising it so the bounding box starts at (0, 0).
    pub fn from_cells(
        name: impl Into<String>,
        cells: impl IntoIterator<Item = (u32, u32)>,
    ) -> Self {
        let mut cells: Vec<(u32, u32)> = cells.into_iter().collect();
        cells.sort_unstable_by_key(|&(x, y)| (y, x));
        cells.dedup();
        let (min_x, min_y, max_x, max_y) = cells
            .iter()
            .fold((u32::MAX, u32::MAX, 0, 0), |(ax, ay, bx, by), &(x, y)| {
                (ax.min(x), ay.min(y), bx.max(x), by.max(y))
            });
        let (width, height) = if cells.is_empty() {
            (0, 0)
        } else {
            for c in &mut cells {
                c.0 -= min_x;
                c.1 -= min_y;
            }
            (max_x - min_x + 1, max_y - min_y + 1)
        };
        Pattern {
            name: name.into(),
            width,
            height,
            cells,
            rule: None,
        }
    }

    /// Parses RLE text. Comment lines (`#...`) are read for a `#N` name.
    pub fn from_rle(text: &str) -> Result<Self, RleError> {
        let mut name = String::from("Imported pattern");
        let mut rule = None;
        let mut cells = Vec::new();
        let (mut x, mut y) = (0u32, 0u32);
        let mut run: u32 = 0;

        'lines: for line in text.lines() {
            let line = line.trim();
            if let Some(comment) = line.strip_prefix('#') {
                if let Some(n) = comment.strip_prefix('N') {
                    let n = n.trim();
                    if !n.is_empty() {
                        name = n.to_string();
                    }
                }
                continue;
            }
            if line.starts_with('x') && line.contains('=') {
                // Header: `x = 3, y = 3, rule = B3/S23`. Dimensions are recomputed from the data.
                if let Some(r) = line
                    .split(',')
                    .filter_map(|kv| kv.split_once('='))
                    .find(|(k, _)| k.trim() == "rule")
                {
                    rule = r.1.trim().parse().ok();
                }
                continue;
            }
            for c in line.chars() {
                match c {
                    '0'..='9' => {
                        run = run
                            .checked_mul(10)
                            .and_then(|r| r.checked_add(c as u32 - '0' as u32))
                            .filter(|&r| r <= MAX_EXTENT)
                            .ok_or(RleError::TooLarge)?;
                    }
                    'b' | '.' => {
                        x += run.max(1);
                        run = 0;
                    }
                    '$' => {
                        y += run.max(1);
                        x = 0;
                        run = 0;
                    }
                    '!' => break 'lines,
                    // Any other letter is a live state (multi-state RLE uses A-X / o).
                    c if c.is_ascii_alphabetic() => {
                        let n = run.max(1);
                        if x + n > MAX_EXTENT || y >= MAX_EXTENT {
                            return Err(RleError::TooLarge);
                        }
                        cells.extend((x..x + n).map(|cx| (cx, y)));
                        x += n;
                        run = 0;
                    }
                    c if c.is_whitespace() => {}
                    c => return Err(RleError::UnexpectedChar(c)),
                }
            }
        }

        if cells.is_empty() {
            return Err(RleError::Empty);
        }
        let mut p = Pattern::from_cells(name, cells);
        p.rule = rule;
        Ok(p)
    }

    /// Serialises to RLE, wrapping data lines at 70 characters as the format recommends.
    pub fn to_rle(&self, rule: Rule) -> String {
        let mut out = String::new();
        if !self.name.is_empty() {
            let _ = writeln!(out, "#N {}", self.name);
        }
        let _ = writeln!(
            out,
            "x = {}, y = {}, rule = {rule}",
            self.width, self.height
        );

        let mut tokens: Vec<String> = Vec::new();
        let push = |tokens: &mut Vec<String>, n: u32, tag: char| {
            tokens.push(if n == 1 {
                tag.to_string()
            } else {
                format!("{n}{tag}")
            });
        };

        let mut cells = self.cells.clone();
        cells.sort_unstable_by_key(|&(x, y)| (y, x));
        let mut row = 0u32;
        let mut i = 0;
        while i < cells.len() {
            let y = cells[i].1;
            if y > row {
                push(&mut tokens, y - row, '$');
                row = y;
            }
            let mut x = 0u32;
            while i < cells.len() && cells[i].1 == y {
                let start = cells[i].0;
                let mut end = start;
                i += 1;
                while i < cells.len() && cells[i].1 == y && cells[i].0 == end + 1 {
                    end += 1;
                    i += 1;
                }
                if start > x {
                    push(&mut tokens, start - x, 'b');
                }
                push(&mut tokens, end - start + 1, 'o');
                x = end + 1;
            }
        }
        tokens.push("!".into());

        let mut line_len = 0;
        for t in tokens {
            if line_len + t.len() > 70 {
                out.push('\n');
                line_len = 0;
            }
            line_len += t.len();
            out.push_str(&t);
        }
        out.push('\n');
        out
    }

    /// The pattern rotated 90° clockwise.
    pub fn rotated_cw(&self) -> Pattern {
        let h = self.height;
        Pattern {
            name: self.name.clone(),
            width: self.height,
            height: self.width,
            cells: self.cells.iter().map(|&(x, y)| (h - 1 - y, x)).collect(),
            rule: self.rule,
        }
    }

    /// The pattern mirrored left-to-right.
    pub fn flipped_h(&self) -> Pattern {
        let w = self.width;
        Pattern {
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            cells: self.cells.iter().map(|&(x, y)| (w - 1 - x, y)).collect(),
            rule: self.rule,
        }
    }
}

/// All patterns from the built-in [`library`](crate::library).
pub fn builtin_patterns() -> Vec<Pattern> {
    crate::library::LIBRARY
        .iter()
        .map(|e| e.pattern())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_glider() {
        let g = Pattern::from_rle("#N Glider\nx = 3, y = 3, rule = B3/S23\nbob$2bo$3o!").unwrap();
        assert_eq!(g.name, "Glider");
        assert_eq!((g.width, g.height), (3, 3));
        assert_eq!(g.cells, vec![(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)]);
        assert_eq!(g.rule, Some(Rule::CONWAY));
    }

    #[test]
    fn builtin_cell_counts() {
        let counts: Vec<(String, usize)> = builtin_patterns()
            .into_iter()
            .map(|p| (p.name, p.cells.len()))
            .collect();
        let expect = |name: &str, n: usize| {
            let (_, c) = counts.iter().find(|(nm, _)| nm == name).unwrap();
            assert_eq!(*c, n, "{name}");
        };
        expect("Glider", 5);
        expect("Lightweight spaceship", 9);
        expect("Pulsar", 48);
        expect("Gosper glider gun", 36);
        expect("Acorn", 7);
        expect("Diehard", 7);
        expect("Pentadecathlon", 12);
    }

    #[test]
    fn rle_round_trip() {
        for p in builtin_patterns() {
            let text = p.to_rle(Rule::CONWAY);
            let back = Pattern::from_rle(&text).unwrap();
            assert_eq!(back.cells, p.cells, "{}", p.name);
            assert_eq!((back.width, back.height), (p.width, p.height));
            assert_eq!(back.name, p.name);
        }
    }

    #[test]
    fn handles_multiline_and_blank_rows() {
        let p = Pattern::from_rle("o$\n\n3$o!").unwrap();
        assert_eq!(p.cells, vec![(0, 0), (0, 4)]);
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(Pattern::from_rle("x = 0, y = 0\n!"), Err(RleError::Empty));
        assert!(matches!(
            Pattern::from_rle("o%o!"),
            Err(RleError::UnexpectedChar('%'))
        ));
        assert_eq!(Pattern::from_rle("99999999o!"), Err(RleError::TooLarge));
    }

    #[test]
    fn rotation_and_flip() {
        let g = Pattern::from_rle("bob$2bo$3o!").unwrap();
        let r = g.rotated_cw();
        assert_eq!(r.cells.len(), 5);
        // Four rotations return the original set.
        let back = r.rotated_cw().rotated_cw().rotated_cw();
        let norm = |p: &Pattern| Pattern::from_cells("", p.cells.clone()).cells;
        assert_eq!(norm(&back), norm(&g));
        assert_eq!(norm(&g.flipped_h().flipped_h()), norm(&g));
    }
}
