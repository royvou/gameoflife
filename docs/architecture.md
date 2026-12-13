# Architecture

## Engines

The board lives in GPU buffers in one of two layouts, and the app can switch
between them at any time without losing the board:

- **Ages**: one byte per cell, holding how long the cell has lived (for colour
  by age). Boards up to 8192 × 8192.
- **Fast (1-bit)**: 32 cells per `u32`, updated together with bit-sliced
  adders (bitwise parallel bulk computation), with no per-cell work. Row sums
  are shared between neighbouring rows, and Conway's rule has its own
  shortcut. On small or mostly idle boards it runs 4 generations per GPU
  dispatch in shared memory (temporal blocking). Boards up to 16384 × 16384
  (268M cells).

Cells outside the board are always dead (a hard border), so nothing wraps
around.

## Frame flow

```
main world (per frame)                      render world (GPU)
──────────────────────                      ──────────────────
input + UI ──▶ SimFrame ──extract──▶ convert layout? → clear? → randomize?
  (steps, edits, clear,                    → paint edits (marks tiles)
   randomize, layout)                      → N × [plan active tiles →] step
                                             (front ⇄ back, tile flags ⇄)
                                           → count population + changed tiles
                                                ──readback──▶ stats
                                           grid material reads `front` ──▶ screen
```

The frame encoder (`gpu::encode_frame`) is plain wgpu, shared by the app and
the GPU tests, so the tests run exactly the app's command sequence. The board
is drawn straight from the simulation's buffer (zero-copy rendering).

The main world asks for a number of generations per frame from the speed
setting. An adaptive budget lowers it when frames get slow, so the UI stays
smooth on the largest boards.

## Idle-region skipping

Tiles are 64 × 32 cells for Ages, and 512 × 16 cells for Fast (512 × 64 on
boards over 2048², to cut per-tile overhead). Each step writes a flag word per
tile: whether anything changed, plus one bit per edge band and corner (4 cells
deep, the furthest a change can spread in one 4-generation block). A tile is
only computed if it changed itself or a neighbour changed on the side facing
it, so settled or empty areas cost almost nothing.

With indirect dispatch, a small `plan` kernel lists the tiles to compute and
writes the dispatch size for the step that follows, so idle tiles are not
launched at all. The app picks blocking and indirect dispatch per frame from
the last active-tile count (`gpu::prefer_temporal_blocking`,
`gpu::prefer_indirect`); see [performance](performance.md) for the numbers
behind those choices.

## Source layout

| Path | Purpose |
|---|---|
| `src/gpu.rs` | Cell layouts, kernel list, per-frame command encoding |
| `src/simulation.rs` | Bevy integration: buffers, pipelines, scheduling |
| `src/shaders/life.wesl` | Compute kernels: step (ages / bits / blocked bits), plan, randomize, paint, count, convert |
| `src/render.rs`, `src/shaders/grid.wesl` | Board material and fragment shader |
| `src/input.rs` | Camera and editing tools |
| `src/ui.rs` | egui control panel |
| `src/rules.rs`, `src/patterns.rs` | Rule parsing, RLE format |
| `src/library.rs` | Built-in pattern library, with behaviour tests |
| `src/cpu_ref.rs` | CPU reference implementation used by the tests |
| `src/capture.rs` | F12 screenshots and the `GOL_CAPTURE` smoke test |
| `src/app_icon.rs`, `build.rs` | Window icon; Windows executable icon and version info |
| `index.html` | Web page for the WebGPU build (Trunk) |
| `packaging/linux` | Desktop entry, AppStream metainfo, install script |
