<img src="assets/icon.svg" width="64" height="64" alt="">

# GameOfLife

Conway's Game of Life (and any other Life-like rule) running entirely on the
GPU, built with [Bevy](https://bevyengine.org) 0.20 and Rust 2024.

> **A practice project for AI-led development.** The code, tests and docs
> here were written by AI coding agents, with a human setting the goals,
> reviewing the results and steering the direction. It is an exercise in how
> far that workflow goes on a real, performance-sensitive program: planning,
> implementation, GPU optimisation, cross-model code review and verification
> against a reference implementation.

## Features

- **GPU simulation** with two engines, switchable at any time without losing
  the board:
  - **Ages**: one byte per cell, holding how long it has lived (for colour by
    age). Boards up to 8192 × 8192.
  - **Fast (1-bit)**: 32 cells per `u32`, updated together with bit-sliced
    adders (bitwise parallel bulk computation), with no per-cell work. Row
    sums are shared between neighbouring rows, and Conway's rule has its own
    shortcut. On small or mostly idle boards it runs 4 generations per GPU
    dispatch in shared memory (temporal blocking). Boards up to
    16384 × 16384 (268M cells).
- **Idle-region skipping**: the board is split into tiles. Each tile records
  which of its edges and corners changed, so a tile is only computed if it
  changed itself or a neighbour changed on the side facing it. Settled or
  empty areas cost almost nothing. On big, mostly idle boards only the active
  tiles are launched at all (indirect dispatch).
- **Adaptive speed**: up to 1,000,000 gen/s. The number of generations per
  frame (up to 16,384) is tuned automatically so the UI stays smooth even on
  the largest boards.
- **Hard border**: cells outside the board are always dead, so nothing wraps around.
- **Zero-copy rendering**: the board is drawn straight from the simulation's
  GPU buffer, with smooth zoom, grid lines when zoomed in, density shading
  when zoomed out, and colouring by cell age.
- **Any Life-like rule** in `B/S` notation (`B3/S23`, `B36/S23`, ...), with presets.
- **Pattern library**: 30 classic patterns (still lifes, oscillators,
  spaceships, guns, methuselahs) with previews and descriptions. Each one
  can be stamped, placed at the centre, or loaded onto a fresh board. Every
  entry's period or speed is checked by the test suite.
- **Editing**: draw, erase, or stamp patterns, which can be rotated or flipped.
- **RLE import/export**: paste RLE text, drop an `.rle` file on the window, or
  export the board to the clipboard.
- **Live stats**: generation, population (counted on the GPU), active share of
  the board, simulation speed and frame rate.
- Dark and light themes, an egui control panel, and F12 screenshots.

## Running

```sh
cargo run --release
```

Requires a GPU with Vulkan, DirectX 12 or Metal (Windows, Linux, macOS).

After the first build, `--release` rebuilds in seconds. For a shipping build
with whole-program optimisation (slow to build), use
`cargo build --profile dist`; the binary lands in `target/dist/`.

### Web

The web build runs on WebGPU (recent Chrome, Edge or Safari, or Firefox 141+).
There is no WebGL fallback, because the simulation needs compute shaders.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
trunk serve --release        # http://127.0.0.1:8080
trunk build --release        # static site in dist/
```

The `web` Cargo profile optimises for size: the bundle is about 18 MB, or
about 4.6 MB with brotli. Add `?pattern=Gosper glider gun` (any library
pattern name) to the URL to start with that pattern. On the web, F12
screenshots are downloaded, and dropping `.rle` files is not supported (paste
the RLE text instead).

### Desktop packaging

- **Windows**: `build.rs` embeds the icon and version information
  (product name, version, license) in `gameoflife.exe`. Release builds don't
  open a console window.
- **Linux**: `packaging/linux` has a desktop entry, AppStream metainfo and
  `install.sh`, which installs the `dist` binary, the desktop entry and the
  icons to `~/.local` (or `PREFIX=/usr/local`). The window's app ID,
  `io.github.royvou.gameoflife`, matches the desktop entry.
- Icons: `assets/icon.svg` is the source; `assets/icons/` holds the PNG sizes
  and the Windows `.ico` rendered from it.

## Controls

| Input | Action |
|---|---|
| Left mouse | Use tool (draw / erase / stamp) |
| Shift + left mouse | Erase |
| Right or middle drag, WASD / arrows | Pan |
| Mouse wheel, Q / E | Zoom |
| Space | Play / pause |
| N | Step one generation |
| + / - | Faster / slower |
| C / R | Clear / randomize |
| 1 / 2 / 3 | Draw / erase / stamp tool |
| T / Y | Rotate / flip stamp |
| [ / ] | Previous / next library pattern |
| F / G | Fit view / toggle grid lines |
| F12 | Save screenshot |

## How it works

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

The frame encoder (`gpu::encode_frame`) is plain wgpu, shared by the app
and the GPU tests, so the tests run exactly the app's command sequence.

Tiles are 64 × 32 cells for Ages, and 512 × 16 cells for Fast (512 × 64 on
boards over 2048², to cut per-tile overhead). Each step writes a flag word per
tile: whether anything changed, plus one bit per edge band and corner (4 cells
deep, the furthest a change can spread in one 4-generation block). With
indirect dispatch, a small `plan` kernel lists the tiles to compute and
writes the dispatch size for the step that follows. The app picks blocking
and indirect dispatch per frame from the last active-tile count
(`gpu::prefer_temporal_blocking`, `gpu::prefer_indirect`).

| Path | Purpose |
|---|---|
| `src/gpu.rs` | Cell layouts, kernel list, per-frame command encoding |
| `src/simulation.rs` | Bevy integration: buffers, pipelines, scheduling |
| `src/shaders/life.wesl` | Compute kernels: step (ages / bits / blocked bits), randomize, paint, count, convert |
| `src/render.rs`, `src/shaders/grid.wesl` | Board material and fragment shader |
| `src/input.rs` | Camera and editing tools |
| `src/app_icon.rs`, `build.rs` | Window icon; Windows executable icon and version info |
| `src/ui.rs` | egui control panel |
| `src/rules.rs`, `src/patterns.rs` | Rule parsing, RLE format |
| `src/library.rs` | Built-in pattern library, with behaviour tests |
| `src/cpu_ref.rs` | CPU reference implementation used by the tests |

## Testing

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

`tests/gpu_vs_cpu.rs` compiles the real compute shader with wgpu and runs it
on the GPU over many frames with uneven step counts. It checks that every cell
(including its age) and the population count match the CPU reference. It
covers both engines, with and without blocking, with skipping off, direct
and indirect. Further tests target the tile flags: sparks next to tile edges
and corners under fast-spreading rules (B1/S, B2/S), growth at the speed of
light into otherwise empty tiles at every block phase, gliders leaving tiles
in all directions, and edits on idle tiles. The spark and light-speed tests
also run on a board just over 2048², which uses the taller bit tiles. Others
cover B0 rules on empty boards, rule changes, layout conversion, and
randomize/clear. If no GPU adapter is available, it prints a notice and
passes.

For a smoke test of the whole app, `GOL_CAPTURE=shot.png cargo run` saves a
screenshot after 4 seconds and exits. `GOL_PATTERN="Gosper glider gun"` starts
on a fresh board with that library pattern.

### Performance

```sh
cargo test --release --test gpu_vs_cpu -- --ignored --nocapture
```

Generations per second on an RX 7900 XTX (Vulkan), 256 generations per frame:

| Board | Ages | Fast | Fast, 4 gens/dispatch |
|---|---|---|---|
| 512² random soup | 183,000 | 289,000 | **541,000** |
| 1024² random soup | 154,000 | 330,000 | **499,000** |
| 2048² random soup | 57,000 | 240,000 | **285,000** |
| 4096² random soup | 16,600 | 90,000 | **103,000** |
| 8192² random soup | 4,300 | **46,000** | 44,000 |
| 8192², 20 gliders, skipping off | 4,600 | 47,500 | 52,000 |
| 8192², 20 gliders, skipping on | 71,000 | 89,500 | **132,000** |

Skipping on uses the dispatch the app picks: indirect for Ages (32,768
tiles), direct for Fast (2,048 tiles). With few tiles, launching every tile
and letting idle ones exit early beats the extra `plan` pass per step.

Temporal blocking saves memory traffic but repeats about 40% of the work at
block edges. Large dense boards fit in this GPU's cache and are compute-bound,
so it only pays off when the active work is small.
