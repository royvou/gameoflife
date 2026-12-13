//! A straightforward CPU implementation of the simulation.
//!
//! It mirrors the GPU compute shader exactly (including cell ages and the hard
//! border) and exists to verify the shader in tests.

use crate::{gpu::CellLayout, rules::Rule};

/// Cells store their age: `0` is dead, `n > 0` is alive for `n` generations
/// (saturating at [`MAX_AGE`], so an age fits in one byte on the GPU).
pub const MAX_AGE: u32 = 0xFF;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuGrid {
    pub width: u32,
    pub height: u32,
    pub cells: Vec<u32>,
}

impl CpuGrid {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            cells: vec![0; (width * height) as usize],
        }
    }

    /// Encodes the grid in a GPU layout (rows padded to whole words). The
    /// [`CellLayout::Bits`] layout keeps only alive/dead.
    pub fn to_packed(&self, layout: CellLayout) -> Vec<u32> {
        let wpr = layout.words_per_row(self.width);
        let per_word = layout.cells_per_word();
        let bits = layout.bits_per_cell();
        let mut out = vec![0u32; (wpr * self.height) as usize];
        for y in 0..self.height {
            for x in 0..self.width {
                let age = self.cells[self.index(x, y)];
                let value = match layout {
                    CellLayout::Ages => age.min(MAX_AGE),
                    CellLayout::Bits => u32::from(age > 0),
                };
                out[(y * wpr + x / per_word) as usize] |= value << ((x % per_word) * bits);
            }
        }
        out
    }

    /// Decodes a GPU layout produced by [`Self::to_packed`]. Live cells read
    /// from [`CellLayout::Bits`] get age 1.
    pub fn from_packed(layout: CellLayout, width: u32, height: u32, words: &[u32]) -> Self {
        let wpr = layout.words_per_row(width);
        let per_word = layout.cells_per_word();
        let bits = layout.bits_per_cell();
        let mask = (1u32 << bits) - 1;
        let mut grid = Self::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let i = grid.index(x, y);
                let word = words[(y * wpr + x / per_word) as usize];
                grid.cells[i] = (word >> ((x % per_word) * bits)) & mask;
            }
        }
        grid
    }

    /// The same board with every live cell at age 1 (what the bit layout keeps).
    pub fn alive_only(&self) -> Self {
        Self {
            cells: self.cells.iter().map(|&c| u32::from(c > 0)).collect(),
            ..self.clone()
        }
    }

    #[inline]
    pub fn index(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }

    #[inline]
    pub fn alive(&self, x: i64, y: i64) -> bool {
        // Hard border: everything outside the grid is permanently dead.
        x >= 0
            && y >= 0
            && x < self.width as i64
            && y < self.height as i64
            && self.cells[self.index(x as u32, y as u32)] > 0
    }

    pub fn set(&mut self, x: u32, y: u32, alive: bool) {
        let i = self.index(x, y);
        self.cells[i] = u32::from(alive);
    }

    pub fn population(&self) -> usize {
        self.cells.iter().filter(|&&c| c > 0).count()
    }

    pub fn live_cells(&self) -> Vec<(u32, u32)> {
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| (x, y)))
            .filter(|&(x, y)| self.cells[self.index(x, y)] > 0)
            .collect()
    }

    pub fn step(&mut self, rule: Rule) {
        let mut next = vec![0u32; self.cells.len()];
        let row_live: Vec<bool> = self
            .cells
            .chunks(self.width.max(1) as usize)
            .map(|r| r.iter().any(|&c| c > 0))
            .collect();
        // Rows with no live cell within one row stay dead (unless cells can be
        // born with 0 neighbours), which keeps big sparse test boards fast.
        let can_skip = !rule.next(false, 0);
        for y in 0..self.height as i64 {
            let near = |dy: i64| {
                usize::try_from(y + dy)
                    .ok()
                    .and_then(|r| row_live.get(r).copied())
                    .unwrap_or(false)
            };
            if can_skip && !near(-1) && !near(0) && !near(1) {
                continue;
            }
            for x in 0..self.width as i64 {
                let mut n = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx, dy) != (0, 0) && self.alive(x + dx, y + dy) {
                            n += 1;
                        }
                    }
                }
                let i = self.index(x as u32, y as u32);
                let age = self.cells[i];
                next[i] = if rule.next(age > 0, n) {
                    (age + 1).min(MAX_AGE)
                } else {
                    0
                };
            }
        }
        self.cells = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patterns::{Pattern, builtin_patterns};

    fn grid_with(pattern: &Pattern, w: u32, h: u32, ox: u32, oy: u32) -> CpuGrid {
        let mut g = CpuGrid::new(w, h);
        for &(x, y) in &pattern.cells {
            g.set(ox + x, oy + y, true);
        }
        g
    }

    fn builtin(name: &str) -> Pattern {
        builtin_patterns()
            .into_iter()
            .find(|p| p.name == name)
            .unwrap()
    }

    fn period(name: &str, p: u32) {
        let mut g = grid_with(&builtin(name), 40, 40, 12, 12);
        let start = g.live_cells();
        for i in 1..=p {
            g.step(Rule::CONWAY);
            assert_eq!(g.live_cells() == start, i == p, "{name} at generation {i}");
        }
    }

    #[test]
    fn oscillator_periods() {
        period("Blinker", 2);
        period("Pulsar", 3);
        period("Pentadecathlon", 15);
    }

    #[test]
    fn glider_translates() {
        let mut g = grid_with(&builtin("Glider"), 20, 20, 2, 2);
        let start = g.live_cells();
        for _ in 0..4 {
            g.step(Rule::CONWAY);
        }
        let moved: Vec<_> = start.iter().map(|&(x, y)| (x + 1, y + 1)).collect();
        assert_eq!(g.live_cells(), moved);
    }

    #[test]
    fn diehard_dies_after_130_generations() {
        let mut g = grid_with(&builtin("Diehard"), 80, 80, 36, 36);
        for _ in 0..129 {
            g.step(Rule::CONWAY);
        }
        assert!(g.population() > 0);
        g.step(Rule::CONWAY);
        assert_eq!(g.population(), 0);
    }

    #[test]
    fn hard_border_does_not_wrap() {
        // A glider flying into the bottom-right corner must not reappear top-left.
        let mut g = grid_with(&builtin("Glider"), 10, 10, 6, 6);
        for _ in 0..40 {
            g.step(Rule::CONWAY);
        }
        assert!(g.live_cells().iter().all(|&(x, y)| x >= 5 && y >= 5));
        // On the edge it collapses into a 2x2 block that sits in the corner.
        assert_eq!(g.live_cells(), vec![(8, 8), (9, 8), (8, 9), (9, 9)]);
    }

    #[test]
    fn ages_increase_and_reset() {
        let mut g = grid_with(&builtin("Blinker"), 5, 5, 1, 2);
        g.step(Rule::CONWAY);
        // Centre cell survives every generation; its age grows.
        assert_eq!(g.cells[g.index(2, 2)], 2);
        // Newborn cells start at age 1.
        assert_eq!(g.cells[g.index(2, 1)], 1);
        // Dead cells are 0.
        assert_eq!(g.cells[g.index(1, 2)], 0);
    }
}

#[cfg(test)]
mod packing_tests {
    use super::*;

    #[test]
    fn packed_round_trip() {
        let mut g = CpuGrid::new(9, 3);
        g.set(0, 0, true);
        g.set(8, 2, true);
        g.cells[4] = 200;
        let packed = g.to_packed(CellLayout::Ages);
        assert_eq!(packed.len(), 3 * 3);
        assert_eq!(CpuGrid::from_packed(CellLayout::Ages, 9, 3, &packed), g);

        let packed = g.to_packed(CellLayout::Bits);
        // Row 0 has cells 0 and 4, row 1 is empty, row 2 has cell 8.
        assert_eq!(packed, vec![1 | 1 << 4, 0, 1 << 8]);
        assert_eq!(
            CpuGrid::from_packed(CellLayout::Bits, 9, 3, &packed),
            g.alive_only()
        );
    }

    #[test]
    fn ages_cap_at_255() {
        let mut g = CpuGrid::new(4, 4);
        for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            g.set(x, y, true);
        }
        for _ in 0..300 {
            g.step(Rule::CONWAY);
        }
        assert_eq!(g.cells[g.index(1, 1)], MAX_AGE);
    }
}
