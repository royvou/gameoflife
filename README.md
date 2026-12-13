<img src="assets/icon.svg" width="64" height="64" alt="">

# GameOfLife

Conway's Game of Life (and any other Life-like rule) running entirely on the
GPU, built with [Bevy](https://bevyengine.org) 0.20 and Rust 2024. Runs on
Windows, Linux and macOS, and in the browser with WebGPU.

> **A practice project for AI-led development.** The code, tests and docs
> here were written by AI coding agents, with a human setting the goals,
> reviewing the results and steering the direction. It is an exercise in how
> far that workflow goes on a real, performance-sensitive program: planning,
> implementation, GPU optimisation, cross-model code review and verification
> against a reference implementation.

## Features

- **GPU simulation** with two engines: cell ages for colouring (up to
  8192²), or a bit-packed engine for speed (up to 16384²).
- **Fast**: idle areas are skipped, and small boards reach hundreds of
  thousands of generations per second, with the speed tuned so the UI stays
  smooth.
- **Any Life-like rule** in `B/S` notation (`B3/S23`, `B36/S23`, ...), with presets.
- **Pattern library**: 30 classic still lifes, oscillators, spaceships, guns
  and methuselahs, with previews and descriptions.
- **Editing**: draw, erase, or stamp patterns, which can be rotated or flipped.
- **RLE import/export**, live stats, dark and light themes, and screenshots.

## Getting started

```sh
cargo run --release
```

Requires a GPU with Vulkan, DirectX 12 or Metal. For the web version, Linux
build dependencies and release builds, see [building](docs/building.md).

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

## Documentation

- [Architecture](docs/architecture.md): engines, frame flow, idle-region
  skipping, source layout
- [Building and releasing](docs/building.md): build profiles, web build,
  packaging, CI and releases
- [Testing](docs/testing.md): GPU-vs-CPU tests, smoke test, benchmark
- [Performance](docs/performance.md): benchmark results and the choices
  behind them
