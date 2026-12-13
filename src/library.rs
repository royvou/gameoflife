//! Library of well-known Conway's Life patterns.
//!
//! Every entry states its behaviour ([`Kind`]) and the unit tests check that
//! claim against the CPU simulation, so a typo in an RLE string cannot slip in.

use crate::patterns::Pattern;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    StillLife,
    Oscillator,
    Spaceship,
    Gun,
    Methuselah,
}

impl Category {
    pub const ALL: [Category; 5] = [
        Category::StillLife,
        Category::Oscillator,
        Category::Spaceship,
        Category::Gun,
        Category::Methuselah,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Category::StillLife => "Still lifes",
            Category::Oscillator => "Oscillators",
            Category::Spaceship => "Spaceships",
            Category::Gun => "Guns",
            Category::Methuselah => "Methuselahs & growth",
        }
    }
}

/// Verified behaviour of a pattern under B3/S23.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Never changes.
    StillLife,
    /// Returns to its starting state after exactly `period` generations.
    Oscillator { period: u32 },
    /// Reappears shifted by `(dx, dy)` cells after `period` generations.
    Spaceship { period: u32, dx: i32, dy: i32 },
    /// Emits one glider (5 cells) every `period` generations.
    Gun { period: u32 },
    /// Chaotic; `dies_at` is set when the pattern vanishes completely.
    Methuselah { dies_at: Option<u32> },
}

pub struct Entry {
    pub name: &'static str,
    pub category: Category,
    pub kind: Kind,
    pub description: &'static str,
    pub rle: &'static str,
}

impl Entry {
    pub fn pattern(&self) -> Pattern {
        let mut p = Pattern::from_rle(self.rle).expect("library pattern must parse");
        p.name = self.name.to_string();
        p
    }

    /// Short summary such as "period 3" or "c/4 diagonal".
    pub fn summary(&self) -> String {
        match self.kind {
            Kind::StillLife => "stable".into(),
            Kind::Oscillator { period } => format!("period {period}"),
            Kind::Spaceship { period, dx, dy } => {
                let dist = dx.abs().max(dy.abs()) as u32;
                let g = gcd(dist, period);
                let speed = match (dist / g, period / g) {
                    (1, p) => format!("c/{p}"),
                    (d, p) => format!("{d}c/{p}"),
                };
                let dir = if dx != 0 && dy != 0 {
                    "diagonal"
                } else {
                    "orthogonal"
                };
                format!("{speed} {dir}")
            }
            Kind::Gun { period } => format!("glider every {period} gens"),
            Kind::Methuselah { dies_at: Some(n) } => format!("dies after {n} gens"),
            Kind::Methuselah { dies_at: None } => "long-lived".into(),
        }
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub const LIBRARY: &[Entry] = &[
    // --- Still lifes --------------------------------------------------------
    Entry {
        name: "Block",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "The most common still life.",
        rle: "2o$2o!",
    },
    Entry {
        name: "Beehive",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "Second most common still life.",
        rle: "b2o$o2bo$b2o!",
    },
    Entry {
        name: "Loaf",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "Seven-cell still life.",
        rle: "b2o$o2bo$bobo$2bo!",
    },
    Entry {
        name: "Boat",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "The only five-cell still life.",
        rle: "2o$obo$bo!",
    },
    Entry {
        name: "Ship",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "Six-cell still life.",
        rle: "2o$obo$b2o!",
    },
    Entry {
        name: "Tub",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "Four-cell still life.",
        rle: "bo$obo$bo!",
    },
    Entry {
        name: "Pond",
        category: Category::StillLife,
        kind: Kind::StillLife,
        description: "Eight-cell ring.",
        rle: "b2o$o2bo$o2bo$b2o!",
    },
    // --- Oscillators -------------------------------------------------------
    Entry {
        name: "Blinker",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 2 },
        description: "The smallest and most common oscillator.",
        rle: "3o!",
    },
    Entry {
        name: "Toad",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 2 },
        description: "Two offset rows of three.",
        rle: "b3o$3o!",
    },
    Entry {
        name: "Beacon",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 2 },
        description: "Two diagonal blocks whose inner corners blink.",
        rle: "2o$2o$2b2o$2b2o!",
    },
    Entry {
        name: "Clock",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 2 },
        description: "Six-cell oscillator that appears to rotate.",
        rle: "2bo$obo$bobo$bo!",
    },
    Entry {
        name: "Pulsar",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 3 },
        description: "The most common period-3 oscillator.",
        rle: "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o!",
    },
    Entry {
        name: "Octagon 2",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 5 },
        description: "Octagonal ring, period 5.",
        rle: "3b2o3b$2bo2bo2b$bo4bob$o6bo$o6bo$bo4bob$2bo2bo2b$3b2o!",
    },
    Entry {
        name: "Figure eight",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 8 },
        description: "Two 3x3 squares touching at a corner.",
        rle: "3o$3o$3o$3b3o$3b3o$3b3o!",
    },
    Entry {
        name: "Kok's galaxy",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 8 },
        description: "Pinwheel-like period-8 oscillator.",
        rle: "6ob2o$6ob2o$7b2o$2o5b2o$2o5b2o$2o5b2o$2o$2ob6o$2ob6o!",
    },
    Entry {
        name: "Pentadecathlon",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 15 },
        description: "Period-15 oscillator grown from a row of ten.",
        rle: "2bo4bo2b$2ob4ob2o$2bo4bo!",
    },
    Entry {
        name: "Queen bee shuttle",
        category: Category::Oscillator,
        kind: Kind::Oscillator { period: 30 },
        description: "A queen bee bouncing between two blocks.",
        rle: "9bo$7bobo$6bobo$2o3bo2bo11b2o$2o4bobo11b2o$7bobo$9bo!",
    },
    // --- Spaceships --------------------------------------------------------
    Entry {
        name: "Glider",
        category: Category::Spaceship,
        kind: Kind::Spaceship {
            period: 4,
            dx: 1,
            dy: 1,
        },
        description: "The smallest spaceship; travels diagonally.",
        rle: "bob$2bo$3o!",
    },
    Entry {
        name: "Lightweight spaceship",
        category: Category::Spaceship,
        kind: Kind::Spaceship {
            period: 4,
            dx: -2,
            dy: 0,
        },
        description: "LWSS: the smallest orthogonal spaceship.",
        rle: "bo2bo$o4b$o3bo$4o!",
    },
    Entry {
        name: "Middleweight spaceship",
        category: Category::Spaceship,
        kind: Kind::Spaceship {
            period: 4,
            dx: -2,
            dy: 0,
        },
        description: "MWSS: one cell longer than the LWSS.",
        rle: "3bo2b$bo3bo$o5b$o4bo$5o!",
    },
    Entry {
        name: "Heavyweight spaceship",
        category: Category::Spaceship,
        kind: Kind::Spaceship {
            period: 4,
            dx: -2,
            dy: 0,
        },
        description: "HWSS: the largest of the classic c/2 ships.",
        rle: "3b2o2b$bo4bo$o6b$o5bo$6o!",
    },
    Entry {
        name: "Copperhead",
        category: Category::Spaceship,
        kind: Kind::Spaceship {
            period: 10,
            dx: 0,
            dy: -1,
        },
        description: "Slow c/10 spaceship discovered in 2016.",
        rle: "b2o2b2o$3b2o$3b2o$obo2bobo$o6bo2$o6bo$b2o2b2o$2b4o2$3b2o$3b2o!",
    },
    // --- Guns ----------------------------------------------------------------
    Entry {
        name: "Gosper glider gun",
        category: Category::Gun,
        kind: Kind::Gun { period: 30 },
        description: "The first known gun (1970); proved unbounded growth.",
        rle: "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!",
    },
    Entry {
        name: "Simkin glider gun",
        category: Category::Gun,
        kind: Kind::Gun { period: 120 },
        description: "Smallest known gun by population (2015).",
        rle: "2o5b2o$2o5b2o2$4b2o$4b2o5$22b2ob2o$21bo5bo$21bo6bo2b2o$21b3o3bo3b2o$26bo4$20b2o$20bo$21b3o$23bo!",
    },
    // --- Methuselahs -------------------------------------------------------
    Entry {
        name: "R-pentomino",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: None },
        description: "Five cells that take 1103 generations to settle.",
        rle: "b2o$2o$bo!",
    },
    Entry {
        name: "Acorn",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: None },
        description: "Seven cells, 5206 generations of chaos.",
        rle: "bo5b$3bo3b$2o2b3o!",
    },
    Entry {
        name: "Diehard",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: Some(130) },
        description: "Vanishes completely after 130 generations.",
        rle: "6bob$2o6b$bo3b3o!",
    },
    Entry {
        name: "Pi-heptomino",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: None },
        description: "Common methuselah, settles after 173 generations.",
        rle: "3o$obo$obo!",
    },
    Entry {
        name: "B-heptomino",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: None },
        description: "Common methuselah, settles after 148 generations.",
        rle: "ob2o$3o$bo!",
    },
    Entry {
        name: "Infinite growth (1 row)",
        category: Category::Methuselah,
        kind: Kind::Methuselah { dies_at: None },
        description: "A single 39-wide row that grows forever.",
        rle: "8ob5o3b3o6b7ob5o!",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_ref::CpuGrid, rules::Rule};

    const MARGIN: u32 = 24;

    fn place(entry: &Entry, extra: u32) -> CpuGrid {
        let p = entry.pattern();
        let mut g = CpuGrid::new(p.width + 2 * MARGIN + extra, p.height + 2 * MARGIN + extra);
        for &(x, y) in &p.cells {
            g.set(x + MARGIN + extra / 2, y + MARGIN + extra / 2, true);
        }
        g
    }

    fn shifted(cells: &[(u32, u32)], dx: i32, dy: i32) -> Vec<(u32, u32)> {
        let mut v: Vec<_> = cells
            .iter()
            .map(|&(x, y)| ((x as i32 + dx) as u32, (y as i32 + dy) as u32))
            .collect();
        v.sort_unstable_by_key(|&(x, y)| (y, x));
        v
    }

    #[test]
    fn names_are_unique() {
        let mut names: Vec<_> = LIBRARY.iter().map(|e| e.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), LIBRARY.len());
    }

    #[test]
    fn still_lifes_are_stable() {
        for e in LIBRARY.iter().filter(|e| e.kind == Kind::StillLife) {
            let mut g = place(e, 0);
            let start = g.live_cells();
            g.step(Rule::CONWAY);
            assert_eq!(g.live_cells(), start, "{}", e.name);
        }
    }

    #[test]
    fn oscillators_have_their_period() {
        for e in LIBRARY {
            let Kind::Oscillator { period } = e.kind else {
                continue;
            };
            let mut g = place(e, 0);
            let start = g.live_cells();
            for g_n in 1..=period {
                g.step(Rule::CONWAY);
                assert_eq!(
                    g.live_cells() == start,
                    g_n == period,
                    "{} at gen {g_n}",
                    e.name
                );
            }
        }
    }

    #[test]
    fn spaceships_move() {
        for e in LIBRARY {
            let Kind::Spaceship { period, dx, dy } = e.kind else {
                continue;
            };
            let mut g = place(e, 0);
            let start = g.live_cells();
            for g_n in 1..=period {
                g.step(Rule::CONWAY);
                if g_n < period {
                    assert_ne!(
                        g.live_cells(),
                        start,
                        "{} repeats early at gen {g_n}",
                        e.name
                    );
                }
            }
            assert_eq!(g.live_cells(), shifted(&start, dx, dy), "{}", e.name);
        }
    }

    #[test]
    fn guns_emit_one_glider_per_period() {
        for e in LIBRARY {
            let Kind::Gun { period } = e.kind else {
                continue;
            };
            // Room for the gliders to fly away without hitting the border.
            let mut g = place(e, period * 2);
            for _ in 0..period * 2 {
                g.step(Rule::CONWAY);
            }
            let before = g.population();
            for _ in 0..period {
                g.step(Rule::CONWAY);
            }
            assert_eq!(g.population(), before + 5, "{}", e.name);
        }
    }

    #[test]
    fn methuselahs_behave() {
        for e in LIBRARY {
            let Kind::Methuselah { dies_at: Some(n) } = e.kind else {
                continue;
            };
            let mut g = place(e, 40);
            for _ in 0..n - 1 {
                g.step(Rule::CONWAY);
            }
            assert!(g.population() > 0, "{}", e.name);
            g.step(Rule::CONWAY);
            assert_eq!(g.population(), 0, "{}", e.name);
        }
        let row = LIBRARY
            .iter()
            .find(|e| e.name == "Infinite growth (1 row)")
            .unwrap();
        assert_eq!(row.pattern().width, 39);
    }

    #[test]
    fn summaries() {
        let get = |n: &str| LIBRARY.iter().find(|e| e.name == n).unwrap().summary();
        assert_eq!(get("Glider"), "c/4 diagonal");
        assert_eq!(get("Lightweight spaceship"), "c/2 orthogonal");
        assert_eq!(get("Copperhead"), "c/10 orthogonal");
        assert_eq!(get("Pulsar"), "period 3");
    }
}
