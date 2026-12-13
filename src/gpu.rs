//! GPU data layout and the per-frame command sequence.
//!
//! Everything here uses plain wgpu types so that the app (through Bevy) and the
//! GPU tests (through raw wgpu) run *exactly* the same command code. The
//! idle-region skipping in particular has invariants that span generations
//! and frames, so testing a re-implementation would not be good enough.
//!
//! # Buffers
//!
//! The board lives in two ping-ponged buffers, `front` and `back`. After every
//! frame the latest generation is in `front`. Cells are packed into `u32` words
//! in one of two [`CellLayout`]s.
//!
//! # Idle-region skipping
//!
//! The board is split into tiles of [`TILE_W`] words x [`CellLayout::tile_rows`]
//! rows (one workgroup each). Every step writes a flag word per tile: whether
//! its cells changed, and whether a change came within [`TEMPORAL_BLOCK`] cells
//! of each side or corner. A tile is computed only if it changed, or a
//! neighbour changed near their shared edge or corner; anything further away
//! cannot reach it within one dispatch. Otherwise its output equals its input,
//! and the destination buffer already holds that state (see the invariant on
//! [`encode_frame`]).
//!
//! With skipping on, a tiny `plan` kernel can list the tiles to compute so the
//! step is dispatched indirectly for those tiles only, instead of launching a
//! workgroup for every tile just to find out it has nothing to do.

use bytemuck::{Pod, Zeroable};

/// Words per tile row.
pub const TILE_W: u32 = 16;
/// Generations computed per dispatch by the temporally blocked bit kernel.
/// Must match `TB` in `life.wesl`.
pub const TEMPORAL_BLOCK: u32 = 4;
/// `Params::options` bit: skip tiles whose neighbourhood did not change.
pub const OPT_SKIP_IDLE: u32 = 1;
/// `Params::options` bit: step kernels read their tile from the plan's list.
pub const OPT_INDIRECT: u32 = 2;
/// Largest tile count of any supported board (8192² in the ages layout).
pub const MAX_TILES: u32 = 32768;
/// Bit boards with more cells than this use 64-row tiles instead of 16-row
/// ones: fewer, bigger workgroups that reuse more work per thread. Smaller
/// boards need the extra workgroups to keep the GPU busy.
pub const TALL_TILE_MIN_CELLS: u64 = 2048 * 2048;

/// How cells are packed into `u32` words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CellLayout {
    /// One byte per cell holding its age (0 = dead, saturating at 255).
    /// Four cells per word; byte `k` is column `4 * word + k`.
    #[default]
    Ages,
    /// One bit per cell (alive or dead). 32 cells per word; bit `k` is
    /// column `32 * word + k`. Updated with bit-parallel logic.
    Bits,
}

impl CellLayout {
    pub const fn bits_per_cell(self) -> u32 {
        match self {
            CellLayout::Ages => 8,
            CellLayout::Bits => 1,
        }
    }

    pub const fn cells_per_word(self) -> u32 {
        32 / self.bits_per_cell()
    }

    /// Rows per tile: 64 x 32 cells for ages; 512 x 16 cells for bits on
    /// boards up to [`TALL_TILE_MIN_CELLS`], 512 x 64 above (see
    /// [`Kernel::constants`]).
    /// Must match `AGES_ROWS` / `BITS_ROWS` in `life.wesl`.
    pub fn tile_rows(self, width: u32, height: u32) -> u32 {
        match self {
            CellLayout::Ages => 32,
            CellLayout::Bits if u64::from(width) * u64::from(height) > TALL_TILE_MIN_CELLS => 64,
            CellLayout::Bits => 16,
        }
    }

    pub fn words_per_row(self, width: u32) -> u32 {
        width.div_ceil(self.cells_per_word())
    }

    pub fn buffer_bytes(self, width: u32, height: u32) -> u64 {
        u64::from(self.words_per_row(width)) * u64::from(height) * 4
    }

    /// Tiles across and down the board.
    pub fn tiles(self, width: u32, height: u32) -> (u32, u32) {
        (
            self.words_per_row(width).div_ceil(TILE_W),
            height.div_ceil(self.tile_rows(width, height)),
        )
    }

    pub fn tile_count(self, width: u32, height: u32) -> u32 {
        let (x, y) = self.tiles(width, height);
        x * y
    }
}

/// Merges per-cell edits (`(cell index, alive)`, row-major) into per-word GPU
/// edits `[word, mask, value, 0]`, one entry per touched word, so the paint
/// shader never has two threads writing the same word. Later edits win.
pub fn pack_edits(
    layout: CellLayout,
    width: u32,
    edits: impl IntoIterator<Item = (u32, bool)>,
) -> Vec<[u32; 4]> {
    let wpr = layout.words_per_row(width);
    let per_word = layout.cells_per_word();
    let bits = layout.bits_per_cell();
    let cell_mask = if bits == 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    };
    let mut words: std::collections::BTreeMap<u32, (u32, u32)> = Default::default();
    for (index, alive) in edits {
        let (x, y) = (index % width, index / width);
        let shift = (x % per_word) * bits;
        let entry = words.entry(y * wpr + x / per_word).or_default();
        entry.0 |= cell_mask << shift;
        entry.1 = (entry.1 & !(cell_mask << shift)) | (u32::from(alive) << shift);
    }
    words
        .into_iter()
        .map(|(word, (mask, value))| [word, mask, value, 0])
        .collect()
}

/// Uniform block shared by all kernels. Must match `Params` in `life.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Params {
    pub width: u32,
    pub height: u32,
    pub birth: u32,
    pub survive: u32,
    pub edit_count: u32,
    pub seed: u32,
    pub density: u32,
    /// The rest are for the current layout.
    pub words_per_row: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_rows: u32,
    /// `OPT_*` bits; use [`FrameDesc::options`].
    pub options: u32,
}

impl Params {
    pub fn new(layout: CellLayout, width: u32, height: u32, rule: crate::rules::Rule) -> Self {
        let (tiles_x, tiles_y) = layout.tiles(width, height);
        Self {
            width,
            height,
            birth: rule.birth.into(),
            survive: rule.survive.into(),
            words_per_row: layout.words_per_row(width),
            tiles_x,
            tiles_y,
            tile_rows: layout.tile_rows(width, height),
            ..Default::default()
        }
    }
}

/// Cells of active work below which temporal blocking pays off.
const BLOCKING_MAX_WORK: f64 = (4096 * 4096) as f64;

/// Whether to run the bit layout in blocks of [`TEMPORAL_BLOCK`] generations.
///
/// Blocking trades some extra arithmetic (the overlapping borders of each
/// block) for 4x fewer dispatches and global-memory round trips. Measured on a
/// desktop GPU it wins clearly when little work is actually computed per
/// dispatch (small boards, or big boards that are mostly idle with skipping
/// on) and loses on large dense boards, which sit in L2 cache and are
/// compute-bound. `active_tiles` is the number of tiles that changed in the
/// last step, when skipping is on.
pub fn prefer_temporal_blocking(width: u32, height: u32, active_tiles: Option<u32>) -> bool {
    let cells = f64::from(width) * f64::from(height);
    let tiles = f64::from(CellLayout::Bits.tile_count(width, height).max(1));
    // A changed tile can also wake its neighbours.
    let share = active_tiles.map_or(1.0, |a| (f64::from(a) * 3.0 / tiles).min(1.0));
    cells * share <= BLOCKING_MAX_WORK
}

/// Whether to launch only the active tiles (with a `plan` pass per step)
/// rather than every tile, when skipping is on.
///
/// The plan pass costs an extra dispatch per step, while an idle tile in a
/// direct launch exits after reading a few flags. Measured on a desktop GPU,
/// indirect only wins with many tiles of which few are active (an 8192² Ages
/// board with a few gliders runs ~2.7x faster); otherwise direct is faster.
pub fn prefer_indirect(
    layout: CellLayout,
    width: u32,
    height: u32,
    active_tiles: Option<u32>,
) -> bool {
    let tiles = layout.tile_count(width, height);
    tiles >= INDIRECT_MIN_TILES && active_tiles.is_some_and(|a| a.saturating_mul(8) <= tiles)
}

/// Tile count from which indirect launches can pay off.
const INDIRECT_MIN_TILES: u32 = 8192;

/// The compute entry points in `life.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    StepAges,
    /// Bit kernels with 16-row tiles (small boards) ...
    StepBits,
    StepBitsBlocked,
    /// ... and with 64-row tiles (large boards).
    StepBitsTall,
    StepBitsBlockedTall,
    RandomizeAges,
    RandomizeBits,
    Paint,
    CountAges,
    CountBits,
    ToBits,
    ToAges,
    MarkAll,
    CountTiles,
    /// Uses [`PLAN_BINDINGS`] instead of [`BINDINGS`].
    Plan,
}

impl Kernel {
    pub const ALL: [Kernel; 15] = [
        Kernel::StepAges,
        Kernel::StepBits,
        Kernel::StepBitsBlocked,
        Kernel::StepBitsTall,
        Kernel::StepBitsBlockedTall,
        Kernel::RandomizeAges,
        Kernel::RandomizeBits,
        Kernel::Paint,
        Kernel::CountAges,
        Kernel::CountBits,
        Kernel::ToBits,
        Kernel::ToAges,
        Kernel::MarkAll,
        Kernel::CountTiles,
        Kernel::Plan,
    ];

    pub const fn entry_point(self) -> &'static str {
        match self {
            Kernel::StepAges => "step_ages",
            Kernel::StepBits | Kernel::StepBitsTall => "step_bits",
            Kernel::StepBitsBlocked | Kernel::StepBitsBlockedTall => "step_bits_blocked",
            Kernel::RandomizeAges => "randomize_ages",
            Kernel::RandomizeBits => "randomize_bits",
            Kernel::Paint => "paint",
            Kernel::CountAges => "count_ages",
            Kernel::CountBits => "count_bits",
            Kernel::ToBits => "to_bits",
            Kernel::ToAges => "to_ages",
            Kernel::MarkAll => "mark_all",
            Kernel::CountTiles => "count_tiles",
            Kernel::Plan => "plan",
        }
    }

    /// Pipeline-overridable constants to compile this kernel with.
    pub const fn constants(self) -> &'static [(&'static str, f64)] {
        match self {
            Kernel::StepBits | Kernel::StepBitsBlocked => &[("ROWS_PER_THREAD", 1.0)],
            Kernel::StepBitsTall | Kernel::StepBitsBlockedTall => &[("ROWS_PER_THREAD", 4.0)],
            _ => &[],
        }
    }
}

/// Compiled pipelines, indexed like [`Kernel::ALL`].
pub struct Kernels<'a>(pub [&'a wgpu::ComputePipeline; Kernel::ALL.len()]);

impl Kernels<'_> {
    fn get(&self, k: Kernel) -> &wgpu::ComputePipeline {
        self.0[k as usize]
    }
}

/// Bind group layout of every kernel except [`Kernel::Plan`] (all compute stage):
///
/// | binding | resource |
/// |---|---|
/// | 0 | `src` cells, read-only storage |
/// | 1 | `dst` cells, read-write storage |
/// | 2 | [`Params`] uniform |
/// | 3 | edits, read-only storage (`[word, mask, value, 0]`) |
/// | 4 | counters, read-write storage, 2 x `u32` (population, changed tiles) |
/// | 5 | tile flags in, read-only storage |
/// | 6 | tile flags out, read-write storage |
/// | 7 | active tile list, read-only storage ([`MAX_TILES`] x `u32`) |
pub const BINDINGS: u32 = 8;

/// Bind group layout of [`Kernel::Plan`]:
///
/// | binding | resource |
/// |---|---|
/// | 10 | [`Params`] uniform |
/// | 11 | tile flags in, read-only storage |
/// | 12 | tile flags out, read-write storage |
/// | 13 | active tile list, read-write storage |
/// | 14 | indirect arguments for this step, read-write storage (3 x `u32`) |
/// | 15 | indirect arguments for the next step, read-write storage |
pub const PLAN_BINDINGS: std::ops::Range<u32> = 10..16;

/// The buffers a frame touches. `flags[0]` is read by the first step of a frame.
pub struct FrameBuffers<'a> {
    pub front: &'a wgpu::Buffer,
    pub back: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    pub flags: [&'a wgpu::Buffer; 2],
    /// Indirect dispatch arguments, alternating per step. Usage must include
    /// `INDIRECT | STORAGE | COPY_DST`.
    pub args: [&'a wgpu::Buffer; 2],
}

/// Bind groups for one frame.
pub struct BindGroups<'a> {
    /// `[front -> back with flags 0 -> 1, back -> front with flags 1 -> 0]`,
    /// each with the tile list. Index 1 therefore writes into `front` and
    /// `flags[0]`.
    pub step: [&'a wgpu::BindGroup; 2],
    /// `[flags 0 -> 1 with args 0 (next: 1), flags 1 -> 0 with args 1 (next: 0)]`,
    /// matching `step`.
    pub plan: [&'a wgpu::BindGroup; 2],
}

/// What to do this frame, in this order: convert, clear, randomize, edit, step.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameDesc {
    pub width: u32,
    pub height: u32,
    /// Layout of the board after this frame.
    pub layout: CellLayout,
    /// Convert `front` from this layout into [`Self::layout`] first.
    pub convert_from: Option<CellLayout>,
    pub clear: bool,
    pub randomize: bool,
    pub edit_count: u32,
    /// Force every tile to be recomputed (e.g. after a rule change).
    pub mark_all: bool,
    pub steps: u32,
    /// Bits layout: run whole blocks of [`TEMPORAL_BLOCK`] generations per
    /// dispatch. See [`prefer_temporal_blocking`].
    pub temporal_blocking: bool,
    /// Skip tiles whose neighbourhood did not change.
    pub skip_idle: bool,
    /// With `skip_idle`: launch only the active tiles (indirect dispatch).
    pub indirect: bool,
}

impl FrameDesc {
    /// The `Params::options` the kernels need for this frame.
    pub fn options(&self) -> u32 {
        let mut options = 0;
        if self.skip_idle {
            options |= OPT_SKIP_IDLE;
            if self.indirect {
                options |= OPT_INDIRECT;
            }
        }
        options
    }
}

/// Records one frame of simulation work. `Params::options` must equal
/// [`FrameDesc::options`].
///
/// Invariant that makes skipping correct: whenever a tile is skipped in a
/// dispatch writing buffer X, X already holds that tile's current state. It
/// holds because a tile is only skipped when it did not change during the
/// previous dispatch, so it was either written to X two dispatches ago with
/// the same contents, or skipped then too (induction).
///
/// "Changed" means changed in *any* generation of a dispatch: a blinker is
/// identical after the 4 generations of a blocked dispatch but is not still,
/// and must not be skipped by a following single step. A skipped tile stays
/// correct because everything within 4 cells of it (its edge-band
/// neighbourhood) was still during the previous dispatch: with that, the
/// next 4 generations of the tile depend only on cells that have not changed,
/// so it stays still.
///
/// Anything that writes only `front` (clear, randomize, conversion, edits)
/// marks the affected tiles so they are recomputed into `back` next dispatch.
pub fn encode_frame(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &Kernels,
    buffers: &FrameBuffers,
    groups: &BindGroups,
    f: &FrameDesc,
) {
    let layout = f.layout;
    let words = layout.words_per_row(f.width);
    let cell_groups = (words.div_ceil(16), f.height.div_ceil(16));
    let tiles = layout.tiles(f.width, f.height);
    let tile_groups = (tiles.0 * tiles.1).div_ceil(64);
    debug_assert!(tiles.0 * tiles.1 <= MAX_TILES);
    let indirect = f.skip_idle && f.indirect;
    let mut mark_all = f.mark_all;

    if f.convert_from.is_some_and(|from| from != layout) {
        let kernel = match layout {
            CellLayout::Bits => Kernel::ToBits,
            CellLayout::Ages => Kernel::ToAges,
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("life convert"),
                ..Default::default()
            });
            pass.set_pipeline(kernels.get(kernel));
            pass.set_bind_group(0, groups.step[0], &[]);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
        }
        encoder.copy_buffer_to_buffer(buffers.back, 0, buffers.front, 0, None);
        mark_all = true;
    }

    if f.clear {
        encoder.clear_buffer(buffers.front, 0, None);
        mark_all = true;
    }
    if indirect && f.steps > 0 {
        // The plans keep the argument counters reset from then on.
        encoder.clear_buffer(buffers.args[0], 0, None);
        encoder.clear_buffer(buffers.args[1], 0, None);
    }

    let mut dispatches = 0u32;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("life simulation"),
            ..Default::default()
        });
        if f.randomize {
            let kernel = match layout {
                CellLayout::Ages => Kernel::RandomizeAges,
                CellLayout::Bits => Kernel::RandomizeBits,
            };
            pass.set_pipeline(kernels.get(kernel));
            pass.set_bind_group(0, groups.step[1], &[]);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
            mark_all = true;
        }
        if mark_all {
            pass.set_pipeline(kernels.get(Kernel::MarkAll));
            pass.set_bind_group(0, groups.step[1], &[]);
            pass.dispatch_workgroups(tile_groups, 1, 1);
        }
        if f.edit_count > 0 {
            pass.set_pipeline(kernels.get(Kernel::Paint));
            pass.set_bind_group(0, groups.step[1], &[]);
            pass.dispatch_workgroups(f.edit_count.div_ceil(64), 1, 1);
        }

        // Bits with blocking: as many 4-generation dispatches as fit, then singles.
        let (blocked, single) = match layout {
            CellLayout::Bits if f.temporal_blocking => {
                (f.steps / TEMPORAL_BLOCK, f.steps % TEMPORAL_BLOCK)
            }
            CellLayout::Bits | CellLayout::Ages => (0, f.steps),
        };
        let tall = layout.tile_rows(f.width, f.height) == 64;
        let (single_kernel, blocked_kernel) = match layout {
            CellLayout::Ages => (Kernel::StepAges, Kernel::StepBitsBlocked),
            CellLayout::Bits if tall => (Kernel::StepBitsTall, Kernel::StepBitsBlockedTall),
            CellLayout::Bits => (Kernel::StepBits, Kernel::StepBitsBlocked),
        };
        for (kernel, count) in [(blocked_kernel, blocked), (single_kernel, single)] {
            for _ in 0..count {
                let p = (dispatches % 2) as usize;
                if indirect {
                    pass.set_pipeline(kernels.get(Kernel::Plan));
                    pass.set_bind_group(0, groups.plan[p], &[]);
                    pass.dispatch_workgroups(tile_groups, 1, 1);
                    pass.set_pipeline(kernels.get(kernel));
                    pass.set_bind_group(0, groups.step[p], &[]);
                    pass.dispatch_workgroups_indirect(buffers.args[p], 0);
                } else {
                    pass.set_pipeline(kernels.get(kernel));
                    pass.set_bind_group(0, groups.step[p], &[]);
                    pass.dispatch_workgroups(tiles.0, tiles.1, 1);
                }
                dispatches += 1;
            }
        }
    }

    // An odd number of dispatches leaves the newest state in `back` and the
    // newest change flags in `flags[1]`; move both so the next frame starts
    // from `front` / `flags[0]` again.
    if dispatches % 2 == 1 {
        encoder.copy_buffer_to_buffer(buffers.back, 0, buffers.front, 0, None);
        encoder.copy_buffer_to_buffer(buffers.flags[1], 0, buffers.flags[0], 0, None);
    }

    encoder.clear_buffer(buffers.counters, 0, None);
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("life statistics"),
        ..Default::default()
    });
    let count = match layout {
        CellLayout::Ages => Kernel::CountAges,
        CellLayout::Bits => Kernel::CountBits,
    };
    pass.set_pipeline(kernels.get(count));
    pass.set_bind_group(0, groups.step[1], &[]);
    pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
    pass.set_pipeline(kernels.get(Kernel::CountTiles));
    pass.dispatch_workgroups(tile_groups, 1, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry() {
        assert_eq!(CellLayout::Ages.words_per_row(1024), 256);
        assert_eq!(CellLayout::Bits.words_per_row(1024), 32);
        assert_eq!(CellLayout::Bits.words_per_row(33), 2);
        assert_eq!(CellLayout::Ages.tiles(1024, 1024), (16, 32));
        assert_eq!(CellLayout::Bits.tiles(1024, 1024), (2, 64));
        assert_eq!(CellLayout::Bits.tiles(2048, 2048), (4, 128));
        assert_eq!(CellLayout::Bits.tiles(4096, 4096), (8, 64));
        assert_eq!(CellLayout::Bits.buffer_bytes(16384, 16384), 32 << 20);
        // The largest boards of each layout fit the tile list and the
        // 65 535-workgroup dispatch limit.
        assert_eq!(CellLayout::Ages.tile_count(8192, 8192), MAX_TILES);
        assert!(CellLayout::Bits.tile_count(16384, 16384) <= MAX_TILES);
    }

    #[test]
    fn options() {
        let mut f = FrameDesc {
            indirect: true,
            ..Default::default()
        };
        assert_eq!(f.options(), 0, "indirect needs skipping");
        f.skip_idle = true;
        assert_eq!(f.options(), OPT_SKIP_IDLE | OPT_INDIRECT);
    }

    #[test]
    fn blocking_heuristic() {
        // Small boards: always. Large dense boards: no. Large idle boards: yes.
        assert!(prefer_temporal_blocking(1024, 1024, None));
        assert!(!prefer_temporal_blocking(8192, 8192, None));
        let tiles = CellLayout::Bits.tile_count(8192, 8192);
        assert!(!prefer_temporal_blocking(8192, 8192, Some(tiles)));
        assert!(prefer_temporal_blocking(8192, 8192, Some(20)));
    }

    #[test]
    fn indirect_heuristic() {
        // Only big, mostly idle boards; unknown activity counts as busy.
        assert!(prefer_indirect(CellLayout::Ages, 8192, 8192, Some(40)));
        assert!(!prefer_indirect(CellLayout::Ages, 8192, 8192, None));
        assert!(!prefer_indirect(CellLayout::Ages, 8192, 8192, Some(20_000)));
        assert!(!prefer_indirect(CellLayout::Ages, 1024, 1024, Some(1)));
        assert!(!prefer_indirect(CellLayout::Bits, 8192, 8192, Some(40)));
    }

    #[test]
    fn edits_merge_per_word() {
        // Cells 1 and 2 share word 0; cell 5 is in word 1. Later edits win.
        let edits = pack_edits(
            CellLayout::Ages,
            8,
            [(1, true), (2, true), (5, false), (2, false)],
        );
        assert_eq!(
            edits,
            vec![[0, 0x00FF_FF00, 0x0000_0100, 0], [1, 0x0000_FF00, 0, 0]]
        );
        let edits = pack_edits(CellLayout::Bits, 64, [(1, true), (33, true), (2, false)]);
        assert_eq!(edits, vec![[0, 0b110, 0b010, 0], [1, 0b10, 0b10, 0]]);
    }
}
