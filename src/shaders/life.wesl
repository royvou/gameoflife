// Game of Life compute kernels.
//
// Plain WGSL only (no WESL imports), so the same source also runs under raw
// wgpu in the GPU tests. See `src/gpu.rs` for the layouts, the bindings and
// the order in which these kernels are dispatched each frame.
//
// Two cell layouts:
// * Ages: one byte per cell (its age, 0 = dead, saturating at 255), four
//   cells per word; byte k is column 4w + k.
// * Bits: one bit per cell, 32 cells per word; bit k is column 32w + k.
//   Updated with bit-sliced adders: 32 cells at once, no per-cell work.
//
// Step kernels work on tiles of TILE_W words x `params.tile_rows` rows (one
// workgroup each) and support idle-region skipping via per-tile flags that
// record whether a tile changed and whether the change touched its edges.

struct Params {
    width: u32,
    height: u32,
    // Bit n set => a dead cell with n neighbours is born.
    birth: u32,
    // Bit n set => a live cell with n neighbours survives.
    survive: u32,
    edit_count: u32,
    seed: u32,
    // A cell is alive after randomize when hash < density (out of 2^32).
    density: u32,
    // All of these are for the current layout.
    words_per_row: u32,
    tiles_x: u32,
    tiles_y: u32,
    tile_rows: u32,
    // OPT_* bits.
    options: u32,
}

// Replaces the bits selected by `mask` in word `word` with those in `value`.
struct Edit {
    word: u32,
    mask: u32,
    value: u32,
    _pad: u32,
}

// Bindings of every kernel except `plan`.
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> edits: array<Edit>;
// [0] = live cells, [1] = tiles that changed in the last step.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 2>;
@group(0) @binding(5) var<storage, read> flags_in: array<u32>;
// Atomic because `paint` can mark the same tile from several threads.
@group(0) @binding(6) var<storage, read_write> flags_out: array<atomic<u32>>;
// Tiles to compute, when dispatched indirectly (OPT_INDIRECT).
@group(0) @binding(7) var<storage, read> tile_list: array<u32>;

// Bindings of `plan`.
@group(0) @binding(10) var<uniform> plan_params: Params;
@group(0) @binding(11) var<storage, read> plan_flags_in: array<u32>;
@group(0) @binding(12) var<storage, read_write> plan_flags_out: array<u32>;
@group(0) @binding(13) var<storage, read_write> plan_list: array<u32>;
// Indirect dispatch arguments (x, y, z) for this step and for the next one.
@group(0) @binding(14) var<storage, read_write> args_this: array<atomic<u32>, 3>;
@group(0) @binding(15) var<storage, read_write> args_next: array<atomic<u32>, 3>;

const TILE_W: u32 = 16u;
// Tile width plus a one-word border on each side.
const APRON: u32 = 18u;
const MAX_AGE: u32 = 255u;
const AGES_ROWS: u32 = 32u;
// Bit tiles are 16 x ROWS_PER_THREAD rows: 16 rows on small boards (more
// workgroups to fill the GPU), 64 on large ones (less overlap and more
// reuse per thread). Set per pipeline; see `Kernel::constants` in gpu.rs.
override ROWS_PER_THREAD: u32 = 1u;
override BITS_ROWS: u32 = 16u * ROWS_PER_THREAD;

const OPT_SKIP_IDLE: u32 = 1u;
const OPT_INDIRECT: u32 = 2u;

// Generations per dispatch in `step_bits_blocked` (temporal blocking).
const TB: u32 = 4u;
override BLOCK_ROWS: u32 = BITS_ROWS + 2u * TB;
const BLOCK_STRIDE: u32 = 20u; // APRON + 2 zero columns
override BLOCK_HALF: u32 = BLOCK_STRIDE * BLOCK_ROWS;
// Rows per thread in the blocked kernel: 14 threads share each column.
override CHUNK_ROWS: u32 = (BLOCK_ROWS - 2u + 13u) / 14u;

// Tile flags. A change within EDGE cells of a side can affect the
// neighbouring tile within TB generations, so it wakes that neighbour.
const EDGE: u32 = 4u; // = TB
const F_ANY: u32 = 1u;
const F_LEFT: u32 = 2u;
const F_RIGHT: u32 = 4u;
const F_TOP: u32 = 8u;
const F_BOTTOM: u32 = 16u;
const F_TOP_LEFT: u32 = 32u;
const F_TOP_RIGHT: u32 = 64u;
const F_BOTTOM_LEFT: u32 = 128u;
const F_BOTTOM_RIGHT: u32 = 256u;
const F_ALL: u32 = 511u;

// Workgroup memory is NOT zero-initialised (Bevy turns that off for speed):
// every kernel initialises what it reads.
var<workgroup> ages_tile: array<u32, 612>; // APRON * (AGES_ROWS + 2)
// Sized for the tallest tiles.
var<workgroup> bits_tile: array<u32, 1188>; // APRON * (64 + 2)
// Two halves (ping-pong) of BLOCK_ROWS rows x (APRON + 2 padding) words.
var<workgroup> block: array<u32, 2880>; // 2 * BLOCK_STRIDE * (64 + 2 * TB)
var<workgroup> wg_active: u32;
var<workgroup> wg_changed: atomic<u32>;
var<workgroup> wg_population: atomic<u32>;

// ---------------------------------------------------------------------------
// Idle-region skipping
// ---------------------------------------------------------------------------

// Whether a tile must be computed, given its own flags and its neighbours'
// (l = left, r = right, u = up, d = down).
fn wakes(c: u32, l: u32, r: u32, u: u32, d: u32, ul: u32, ur: u32, dl: u32, dr: u32) -> bool {
    return (c & F_ANY) != 0u
        || (l & F_RIGHT) != 0u || (r & F_LEFT) != 0u
        || (u & F_BOTTOM) != 0u || (d & F_TOP) != 0u
        || (ul & F_BOTTOM_RIGHT) != 0u || (ur & F_BOTTOM_LEFT) != 0u
        || (dl & F_TOP_RIGHT) != 0u || (dr & F_TOP_LEFT) != 0u;
}

fn flag_in(x: i32, y: i32) -> u32 {
    if x < 0 || y < 0 || x >= i32(params.tiles_x) || y >= i32(params.tiles_y) {
        return 0u;
    }
    return flags_in[u32(y) * params.tiles_x + u32(x)];
}

fn needs_update(t: vec2<u32>) -> bool {
    let x = i32(t.x);
    let y = i32(t.y);
    return wakes(
        flag_in(x, y), flag_in(x - 1, y), flag_in(x + 1, y), flag_in(x, y - 1), flag_in(x, y + 1),
        flag_in(x - 1, y - 1), flag_in(x + 1, y - 1), flag_in(x - 1, y + 1), flag_in(x + 1, y + 1),
    );
}

// Flags for a change in a tile: at tile-local `row` of `rows`, touching the
// left / right edge band.
fn change_flags(left: bool, right: bool, row: u32, rows: u32) -> u32 {
    let top = row < EDGE;
    let bottom = row + EDGE >= rows;
    var f = F_ANY;
    if top {
        f |= F_TOP;
    }
    if bottom {
        f |= F_BOTTOM;
    }
    if left {
        f |= F_LEFT;
        if top {
            f |= F_TOP_LEFT;
        }
        if bottom {
            f |= F_BOTTOM_LEFT;
        }
    }
    if right {
        f |= F_RIGHT;
        if top {
            f |= F_TOP_RIGHT;
        }
        if bottom {
            f |= F_BOTTOM_RIGHT;
        }
    }
    return f;
}

// The tile this workgroup handles: from the active-tile list when dispatched
// indirectly, otherwise from the workgroup position.
fn tile_of(group: vec3<u32>) -> vec2<u32> {
    if (params.options & OPT_INDIRECT) != 0u {
        let t = tile_list[group.x];
        return vec2<u32>(t % params.tiles_x, t / params.tiles_x);
    }
    return group.xy;
}

// Shared prologue of the step kernels. Returns false (uniformly across the
// workgroup) when the tile can be skipped, after recording "unchanged".
fn begin_tile(t: vec2<u32>, local_index: u32) -> bool {
    if local_index == 0u {
        // Indirect dispatches only launch tiles that `plan` selected.
        let check = (params.options & (OPT_SKIP_IDLE | OPT_INDIRECT)) == OPT_SKIP_IDLE;
        wg_active = select(1u, select(0u, 1u, needs_update(t)), check);
        atomicStore(&wg_changed, 0u);
    }
    let run = workgroupUniformLoad(&wg_active);
    if run == 0u && local_index == 0u {
        atomicStore(&flags_out[t.y * params.tiles_x + t.x], 0u);
    }
    return run != 0u;
}

fn end_tile(t: vec2<u32>, local_index: u32, changed: u32) {
    if changed != 0u {
        atomicOr(&wg_changed, changed);
    }
    workgroupBarrier();
    if local_index == 0u {
        atomicStore(&flags_out[t.y * params.tiles_x + t.x], atomicLoad(&wg_changed));
    }
}

// Sets every tile flag so the next step recomputes the whole board.
@compute @workgroup_size(64)
fn mark_all(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < params.tiles_x * params.tiles_y {
        atomicStore(&flags_out[id.x], F_ALL);
    }
}

// Counts tiles that changed in the last step (for the UI).
@compute @workgroup_size(64)
fn count_tiles(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < params.tiles_x * params.tiles_y && (atomicLoad(&flags_out[id.x]) & F_ANY) != 0u {
        atomicAdd(&counters[1], 1u);
    }
}

fn plan_flag(x: i32, y: i32) -> u32 {
    if x < 0 || y < 0 || x >= i32(plan_params.tiles_x) || y >= i32(plan_params.tiles_y) {
        return 0u;
    }
    return plan_flags_in[u32(y) * plan_params.tiles_x + u32(x)];
}

// Before an indirect step: lists the tiles that need computing and builds the
// dispatch arguments; tiles left out get their "changed" flag cleared, as the
// step would have done. Also resets the next step's argument counter.
@compute @workgroup_size(64)
fn plan(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x == 0u {
        atomicStore(&args_next[0], 0u);
        atomicStore(&args_this[1], 1u);
        atomicStore(&args_this[2], 1u);
    }
    if id.x >= plan_params.tiles_x * plan_params.tiles_y {
        return;
    }
    let x = i32(id.x % plan_params.tiles_x);
    let y = i32(id.x / plan_params.tiles_x);
    let wake = wakes(
        plan_flag(x, y), plan_flag(x - 1, y), plan_flag(x + 1, y), plan_flag(x, y - 1), plan_flag(x, y + 1),
        plan_flag(x - 1, y - 1), plan_flag(x + 1, y - 1), plan_flag(x - 1, y + 1), plan_flag(x + 1, y + 1),
    );
    if wake {
        plan_list[atomicAdd(&args_this[0], 1u)] = id.x;
    } else {
        plan_flags_out[id.x] = 0u;
    }
}

// ---------------------------------------------------------------------------
// Ages layout (one byte per cell)
// ---------------------------------------------------------------------------

// Bit k set when byte k of `word` is non-zero (the cell is alive).
fn alive_mask(word: u32) -> u32 {
    // Fold each byte onto its lowest bit without crossing into the byte below.
    var b = word | (word >> 4u);
    b |= b >> 2u;
    b |= b >> 1u;
    return (b & 1u) | ((b >> 7u) & 2u) | ((b >> 14u) & 4u) | ((b >> 21u) & 8u);
}

// Alive mask of a word; hard border: everything outside the board is dead.
fn load_mask(wx: i32, y: i32) -> u32 {
    if wx < 0 || y < 0 || wx >= i32(params.words_per_row) || y >= i32(params.height) {
        return 0u;
    }
    return alive_mask(src[u32(y) * params.words_per_row + u32(wx)]);
}

// Six-bit window of a row: bit j is column 4w - 1 + j.
fn row_window(t: u32) -> u32 {
    return ((ages_tile[t - 1u] >> 3u) & 1u) | (ages_tile[t] << 1u) | ((ages_tile[t + 1u] & 1u) << 5u);
}

// One generation. Each thread updates two words (4 cells each), 16 rows apart.
@compute @workgroup_size(16, 16)
fn step_ages(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let t = tile_of(group);
    if !begin_tile(t, local_index) {
        return;
    }
    let origin = vec2<i32>(i32(t.x * TILE_W) - 1, i32(t.y * AGES_ROWS) - 1);
    for (var i = local_index; i < APRON * (AGES_ROWS + 2u); i += 256u) {
        ages_tile[i] = load_mask(origin.x + i32(i % APRON), origin.y + i32(i / APRON));
    }
    workgroupBarrier();

    var changed = 0u;
    let wx = t.x * TILE_W + local.x;
    for (var k = 0u; k < 2u; k++) {
        let row = local.y + 16u * k;
        let y = t.y * AGES_ROWS + row;
        if wx < params.words_per_row && y < params.height {
            let c = (row + 1u) * APRON + local.x + 1u;
            let above = row_window(c - APRON);
            let middle = row_window(c);
            let below = row_window(c + APRON);

            let index = y * params.words_per_row + wx;
            let ages = src[index];
            var out = 0u;
            for (var j = 0u; j < 4u; j++) {
                // Cells past the right edge (width not a multiple of 4) stay dead.
                if wx * 4u + j >= params.width {
                    break;
                }
                let neighbours = countOneBits((above >> j) & 7u)
                    + countOneBits((below >> j) & 7u)
                    + countOneBits((middle >> j) & 5u);
                let age = (ages >> (j * 8u)) & 0xFFu;
                let mask = select(params.birth, params.survive, age > 0u);
                if ((mask >> neighbours) & 1u) == 1u {
                    out |= min(age + 1u, MAX_AGE) << (j * 8u);
                }
            }
            dst[index] = out;
            if out != ages {
                // A word is 4 cells, all within the edge band.
                changed |= change_flags(local.x == 0u, local.x == TILE_W - 1u, row, AGES_ROWS);
            }
        }
    }
    end_tile(t, local_index, changed);
}

// PCG hash (Jarzynski & Olano, "Hash Functions for GPU Rendering", 2020).
fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn random_cell(x: u32, y: u32, seed: u32) -> bool {
    return x < params.width && pcg_hash((y * params.width + x) ^ seed) < params.density;
}

@compute @workgroup_size(16, 16)
fn randomize_ages(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.words_per_row || id.y >= params.height {
        return;
    }
    let seed = pcg_hash(params.seed);
    var out = 0u;
    for (var k = 0u; k < 4u; k++) {
        if random_cell(id.x * 4u + k, id.y, seed) {
            out |= 1u << (k * 8u);
        }
    }
    dst[id.y * params.words_per_row + id.x] = out;
}

// Population count with a per-workgroup reduction (one global atomic per group).
fn add_population(n: u32, local_index: u32) {
    if n > 0u {
        atomicAdd(&wg_population, n);
    }
    workgroupBarrier();
    if local_index == 0u {
        atomicAdd(&counters[0], atomicLoad(&wg_population));
    }
}

@compute @workgroup_size(16, 16)
fn count_ages(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    if local_index == 0u {
        atomicStore(&wg_population, 0u);
    }
    workgroupBarrier();
    var n = 0u;
    if id.x < params.words_per_row && id.y < params.height {
        n = countOneBits(alive_mask(dst[id.y * params.words_per_row + id.x]));
    }
    add_population(n, local_index);
}

// ---------------------------------------------------------------------------
// Bits layout (one bit per cell) — bitwise parallel bulk computation
// ---------------------------------------------------------------------------

// Bits of the last word in a row that lie on the board.
fn row_mask(wx: u32) -> u32 {
    let remaining = params.width - wx * 32u;
    return select((1u << remaining) - 1u, 0xFFFFFFFFu, remaining >= 32u);
}

fn load_bits(wx: i32, y: i32) -> u32 {
    if wx < 0 || y < 0 || wx >= i32(params.words_per_row) || y >= i32(params.height) {
        return 0u;
    }
    return src[u32(y) * params.words_per_row + u32(wx)];
}

// Per-lane sums over one row, for the 32 cells of a word: `full` counts the
// west, centre and east cells (0..3, two bit planes), `side` only west and
// east (0..2). Each row's sums are computed once and reused by the rows above
// and below.
struct RowSum {
    full0: u32,
    full1: u32,
    side0: u32,
    side1: u32,
    centre: u32,
}

// `l`, `c`, `r`: the words left of, at, and right of the cells.
fn row_sum(l: u32, c: u32, r: u32) -> RowSum {
    // West neighbour of bit k is bit k - 1 (the bit below it); east is k + 1.
    let w = (c << 1u) | (l >> 31u);
    let e = (c >> 1u) | (r << 31u);
    let we = w ^ e;
    return RowSum(we ^ c, (w & e) | (c & we), we, w & e, c);
}

// Lanes whose 4-bit count (bit planes t.x = 1s .. t.w = 8s) equals n.
fn count_is(t: vec4<u32>, n: u32) -> u32 {
    let want = (vec4<u32>(n) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    let m = select(~t, t, want == vec4<u32>(1u));
    return m.x & m.y & m.z & m.w;
}

// Next state of the 32 cells in the middle row.
fn next_word(a: RowSum, m: RowSum, b: RowSum) -> u32 {
    // Above + below, 0..6, with ripple-carry adders on bit planes.
    let s0 = a.full0 ^ b.full0;
    let k0 = a.full0 & b.full0;
    let x1 = a.full1 ^ b.full1;
    let s1 = x1 ^ k0;
    let s2 = (a.full1 & b.full1) | (k0 & x1);
    // + west and east in the middle row: 0..8.
    let t0 = s0 ^ m.side0;
    let k1 = s0 & m.side0;
    let u = s1 ^ m.side1;
    let t1 = u ^ k1;
    let k2 = (s1 & m.side1) | (k1 & u);
    let t = vec4<u32>(t0, t1, s2 ^ k2, s2 & k2);
    let alive = m.centre;

    // Conway (B3/S23): exactly 3, or exactly 2 and alive.
    if params.birth == 8u && params.survive == 12u {
        return t.y & ~t.z & ~t.w & (t.x | alive);
    }
    var out = 0u;
    let used = params.birth | params.survive;
    for (var n = 0u; n <= 8u; n++) {
        if ((used >> n) & 1u) == 0u {
            continue;
        }
        let born = select(0u, ~alive, ((params.birth >> n) & 1u) == 1u);
        let stays = select(0u, alive, ((params.survive >> n) & 1u) == 1u);
        out |= count_is(t, n) & (born | stays);
    }
    return out;
}

fn bits_row(row: u32, col: u32) -> RowSum {
    let c = row * APRON + col;
    return row_sum(bits_tile[c - 1u], bits_tile[c], bits_tile[c + 1u]);
}

// One generation. Each thread updates a column of ROWS_PER_THREAD words,
// sliding a 3-row window of row sums down it.
@compute @workgroup_size(16, 16)
fn step_bits(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let t = tile_of(group);
    if !begin_tile(t, local_index) {
        return;
    }
    let origin = vec2<i32>(i32(t.x * TILE_W) - 1, i32(t.y * BITS_ROWS) - 1);
    for (var i = local_index; i < APRON * (BITS_ROWS + 2u); i += 256u) {
        bits_tile[i] = load_bits(origin.x + i32(i % APRON), origin.y + i32(i / APRON));
    }
    workgroupBarrier();

    var changed = 0u;
    let col = local.x + 1u;
    let wx = t.x * TILE_W + local.x;
    let first = local.y * ROWS_PER_THREAD; // tile-local row; shared row first + 1
    var a = bits_row(first, col);
    var m = bits_row(first + 1u, col);
    for (var k = 0u; k < ROWS_PER_THREAD; k++) {
        let b = bits_row(first + 2u + k, col);
        let row = first + k;
        let y = t.y * BITS_ROWS + row;
        if wx < params.words_per_row && y < params.height {
            let out = next_word(a, m, b) & row_mask(wx);
            dst[y * params.words_per_row + wx] = out;
            let diff = out ^ m.centre;
            if diff != 0u {
                changed |= change_flags(
                    local.x == 0u && (diff & 0xFu) != 0u,
                    local.x == TILE_W - 1u && (diff & 0xF0000000u) != 0u,
                    row,
                    BITS_ROWS,
                );
            }
        }
        a = m;
        m = b;
    }
    end_tile(t, local_index, changed);
}

fn block_row(half: u32, col: u32, row: u32) -> RowSum {
    // Column -1 and APRON are zero padding at offsets 0 and APRON + 1.
    let c = half + row * BLOCK_STRIDE + col + 1u;
    return row_sum(block[c - 1u], block[c], block[c + 1u]);
}

// TB generations in one dispatch (temporal blocking). The workgroup loads its
// tile plus a border of 1 word (32 cells) horizontally and TB rows vertically
// into shared memory, runs TB generations there, then writes only the tile.
// Global memory is read and written once per TB generations instead of every
// one. Each generation computes a region one row shorter at each end (rows
// further out would need cells that were never loaded), so the TB rows of
// border are used up exactly. Cells outside the loaded columns count as
// dead; the errors this causes creep inwards one cell per generation and stay
// within the border word.
@compute @workgroup_size(16, 16)
fn step_bits_blocked(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let t = tile_of(group);
    if !begin_tile(t, local_index) {
        return;
    }
    let origin = vec2<i32>(i32(t.x * TILE_W) - 1, i32(t.y * BITS_ROWS) - i32(TB));
    for (var i = local_index; i < BLOCK_HALF; i += 256u) {
        let col = i32(i % BLOCK_STRIDE) - 1;
        let row = i32(i / BLOCK_STRIDE);
        var word = 0u;
        if col >= 0 && col < i32(APRON) {
            word = load_bits(origin.x + col, origin.y + row);
        }
        block[i] = word;
        block[BLOCK_HALF + i] = 0u;
    }
    workgroupBarrier();

    // 252 threads: 18 columns x 14 chunks of up to CHUNK_ROWS rows.
    let col = local_index % APRON;
    let chunk = local_index / APRON;
    var changed = 0u;
    for (var g = 0u; g < TB; g++) {
        let src_half = select(BLOCK_HALF, 0u, g % 2u == 0u);
        let dst_half = BLOCK_HALF - src_half;
        let row_begin = g + 1u + chunk * CHUNK_ROWS;
        let row_end = min(row_begin + CHUNK_ROWS, BLOCK_ROWS - 1u - g);
        if chunk < 14u && row_begin < row_end {
            var a = block_row(src_half, col, row_begin - 1u);
            var m = block_row(src_half, col, row_begin);
            for (var row = row_begin; row < row_end; row++) {
                let b = block_row(src_half, col, row + 1u);
                var out = next_word(a, m, b);
                // Hard border: cells off the board never come alive.
                let wx = origin.x + i32(col);
                let y = origin.y + i32(row);
                if wx < 0 || y < 0 || wx >= i32(params.words_per_row) || y >= i32(params.height) {
                    out = 0u;
                } else {
                    out &= row_mask(u32(wx));
                }
                // Flag changes inside the tile in *any* generation, so
                // "unchanged" always means "still", whatever kernel runs next.
                let diff = out ^ m.centre;
                if diff != 0u && row >= TB && row < TB + BITS_ROWS && col >= 1u && col <= TILE_W {
                    changed |= change_flags(
                        col == 1u && (diff & 0xFu) != 0u,
                        col == TILE_W && (diff & 0xF0000000u) != 0u,
                        row - TB,
                        BITS_ROWS,
                    );
                }
                block[dst_half + row * BLOCK_STRIDE + col + 1u] = out;
                a = m;
                m = b;
            }
        }
        workgroupBarrier();
    }

    // TB is even, so the result is back in the first half.
    let wx = t.x * TILE_W + local.x;
    for (var k = 0u; k < ROWS_PER_THREAD; k++) {
        let row = local.y * ROWS_PER_THREAD + k;
        let y = t.y * BITS_ROWS + row;
        if wx < params.words_per_row && y < params.height {
            dst[y * params.words_per_row + wx] = block[(row + TB) * BLOCK_STRIDE + local.x + 2u];
        }
    }
    end_tile(t, local_index, changed);
}

@compute @workgroup_size(16, 16)
fn randomize_bits(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.words_per_row || id.y >= params.height {
        return;
    }
    let seed = pcg_hash(params.seed);
    var out = 0u;
    for (var k = 0u; k < 32u; k++) {
        if random_cell(id.x * 32u + k, id.y, seed) {
            out |= 1u << k;
        }
    }
    dst[id.y * params.words_per_row + id.x] = out;
}

@compute @workgroup_size(16, 16)
fn count_bits(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    if local_index == 0u {
        atomicStore(&wg_population, 0u);
    }
    workgroupBarrier();
    var n = 0u;
    if id.x < params.words_per_row && id.y < params.height {
        n = countOneBits(dst[id.y * params.words_per_row + id.x]);
    }
    add_population(n, local_index);
}

// ---------------------------------------------------------------------------
// Shared
// ---------------------------------------------------------------------------

// Applies user edits (drawing, erasing, stamping) to `dst` and marks their
// tiles (and, conservatively, all their edges) as changed. The CPU merges
// edits per word, so threads never collide.
@compute @workgroup_size(64)
fn paint(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.edit_count {
        return;
    }
    let e = edits[id.x];
    if e.word < params.words_per_row * params.height {
        dst[e.word] = (dst[e.word] & ~e.mask) | (e.value & e.mask);
        let wx = e.word % params.words_per_row;
        let y = e.word / params.words_per_row;
        atomicStore(&flags_out[(y / params.tile_rows) * params.tiles_x + wx / TILE_W], F_ALL);
    }
}

// Ages layout in `src` -> Bits layout in `dst` (ages are dropped).
@compute @workgroup_size(16, 16)
fn to_bits(@builtin(global_invocation_id) id: vec3<u32>) {
    let bits_per_row = (params.width + 31u) / 32u;
    let ages_per_row = (params.width + 3u) / 4u;
    if id.x >= bits_per_row || id.y >= params.height {
        return;
    }
    var out = 0u;
    for (var k = 0u; k < 32u; k++) {
        let x = id.x * 32u + k;
        if x < params.width {
            let age = (src[id.y * ages_per_row + x / 4u] >> ((x % 4u) * 8u)) & 0xFFu;
            out |= select(0u, 1u << k, age > 0u);
        }
    }
    dst[id.y * bits_per_row + id.x] = out;
}

// Bits layout in `src` -> Ages layout in `dst` (live cells start at age 1).
@compute @workgroup_size(16, 16)
fn to_ages(@builtin(global_invocation_id) id: vec3<u32>) {
    let bits_per_row = (params.width + 31u) / 32u;
    let ages_per_row = (params.width + 3u) / 4u;
    if id.x >= ages_per_row || id.y >= params.height {
        return;
    }
    var out = 0u;
    for (var k = 0u; k < 4u; k++) {
        let x = id.x * 4u + k;
        if x < params.width {
            let bit = (src[id.y * bits_per_row + x / 32u] >> (x % 32u)) & 1u;
            out |= bit << (k * 8u);
        }
    }
    dst[id.y * ages_per_row + id.x] = out;
}
