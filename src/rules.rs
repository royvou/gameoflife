//! Life-like cellular automaton rules in `B/S` notation (for example `B3/S23`).

use std::fmt;
use std::str::FromStr;

/// A Life-like rule: a cell is born with a neighbour count whose bit is set in
/// `birth`, and survives with a neighbour count whose bit is set in `survive`.
///
/// Bit `n` (0..=8) corresponds to `n` live neighbours.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rule {
    pub birth: u16,
    pub survive: u16,
}

/// Well-known rules shown in the UI.
pub const PRESETS: &[(&str, &str)] = &[
    ("Conway's Life", "B3/S23"),
    ("HighLife", "B36/S23"),
    ("Day & Night", "B3678/S34678"),
    ("Seeds", "B2/S"),
    ("Life without Death", "B3/S012345678"),
    ("Maze", "B3/S12345"),
    ("Diamoeba", "B35678/S5678"),
    ("2x2", "B36/S125"),
    ("Morley", "B368/S245"),
    ("Anneal", "B4678/S35678"),
];

impl Rule {
    pub const CONWAY: Rule = Rule {
        birth: 1 << 3,
        survive: (1 << 2) | (1 << 3),
    };

    /// Next state for a cell, given whether it is alive and its live neighbour count.
    #[inline]
    pub fn next(self, alive: bool, neighbours: u32) -> bool {
        let mask = if alive { self.survive } else { self.birth };
        (mask >> neighbours) & 1 == 1
    }
}

impl Default for Rule {
    fn default() -> Self {
        Self::CONWAY
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleParseError {
    Format,
    InvalidDigit(char),
}

impl fmt::Display for RuleParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format => write!(f, "expected a rule like B3/S23 or 23/3"),
            Self::InvalidDigit(c) => write!(f, "invalid neighbour count '{c}' (must be 0-8)"),
        }
    }
}

impl std::error::Error for RuleParseError {}

fn parse_digits(s: &str) -> Result<u16, RuleParseError> {
    let mut mask = 0u16;
    for c in s.chars() {
        match c.to_digit(10) {
            Some(d) if d <= 8 => mask |= 1 << d,
            _ => return Err(RuleParseError::InvalidDigit(c)),
        }
    }
    Ok(mask)
}

impl FromStr for Rule {
    type Err = RuleParseError;

    /// Accepts `B3/S23` (any case, either order) and the legacy `S/B` form `23/3`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let (a, b) = s.split_once('/').ok_or(RuleParseError::Format)?;

        let tagged = |part: &str| -> Option<(char, String)> {
            let mut chars = part.chars();
            let tag = chars.next()?.to_ascii_uppercase();
            matches!(tag, 'B' | 'S').then(|| (tag, chars.collect()))
        };

        match (tagged(a), tagged(b)) {
            (Some((ta, da)), Some((tb, db))) if ta != tb => {
                let (birth, survive) = if ta == 'B' { (da, db) } else { (db, da) };
                Ok(Rule {
                    birth: parse_digits(&birth)?,
                    survive: parse_digits(&survive)?,
                })
            }
            (None, None) => Ok(Rule {
                // Legacy notation is survival/birth.
                survive: parse_digits(a)?,
                birth: parse_digits(b)?,
            }),
            _ => Err(RuleParseError::Format),
        }
    }
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = |mask: u16| -> String {
            (0..=8)
                .filter(|n| (mask >> n) & 1 == 1)
                .map(|n| char::from(b'0' + n as u8))
                .collect()
        };
        write!(f, "B{}/S{}", digits(self.birth), digits(self.survive))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_notation() {
        assert_eq!("B3/S23".parse::<Rule>().unwrap(), Rule::CONWAY);
        assert_eq!("b3/s23".parse::<Rule>().unwrap(), Rule::CONWAY);
        assert_eq!("S23/B3".parse::<Rule>().unwrap(), Rule::CONWAY);
        assert_eq!(" B3 / S23 ".parse::<Rule>().unwrap(), Rule::CONWAY);
    }

    #[test]
    fn parses_legacy_notation() {
        assert_eq!("23/3".parse::<Rule>().unwrap(), Rule::CONWAY);
    }

    #[test]
    fn parses_empty_survival() {
        let seeds: Rule = "B2/S".parse().unwrap();
        assert_eq!(seeds.birth, 1 << 2);
        assert_eq!(seeds.survive, 0);
    }

    #[test]
    fn rejects_invalid() {
        assert!("B9/S23".parse::<Rule>().is_err());
        assert!("B3S23".parse::<Rule>().is_err());
        assert!("B3/B23".parse::<Rule>().is_err());
        assert!("B3/23".parse::<Rule>().is_err());
    }

    #[test]
    fn display_round_trips() {
        for (_, text) in PRESETS {
            let rule: Rule = text.parse().unwrap();
            assert_eq!(rule.to_string(), *text);
            assert_eq!(rule.to_string().parse::<Rule>().unwrap(), rule);
        }
    }

    #[test]
    fn conway_transitions() {
        let r = Rule::CONWAY;
        assert!(r.next(false, 3));
        assert!(!r.next(false, 2));
        assert!(r.next(true, 2));
        assert!(r.next(true, 3));
        assert!(!r.next(true, 1));
        assert!(!r.next(true, 4));
    }
}
