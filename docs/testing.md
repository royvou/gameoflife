# Testing

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -- -D warnings
cargo test
```

CI runs the same checks on every push and pull request (see
[building and releasing](building.md#continuous-integration)).

## GPU vs CPU

`tests/gpu_vs_cpu.rs` compiles the real compute shader with wgpu and runs it
on the GPU over many frames with uneven step counts. It checks that every cell
(including its age) and the population count match the CPU reference in
`src/cpu_ref.rs`. The device uses WebGPU's default limits, so passing tests
also mean the kernels fit in a browser.

It covers both engines, with and without temporal blocking, with skipping off,
direct and indirect. Further tests target the tile flags:

- sparks next to tile edges and corners under fast-spreading rules (B1/S, B2/S);
- growth at the speed of light into otherwise empty tiles, at every offset
  relative to the 4-generation blocks;
- gliders leaving tiles in all directions;
- edits on idle tiles.

The spark and light-speed tests also run on a board just over 2048², which
uses the taller bit tiles. Others cover B0 rules on empty boards, rule
changes, layout conversion, and randomize/clear. If no GPU adapter is
available, the GPU tests print a notice and pass; in CI they run on a
software Vulkan driver (lavapipe) on Linux.

The unit tests cover rule parsing, RLE, the pattern library (every entry's
period or speed), the CPU reference, frame encoding helpers and the step
queue.

## Smoke test

`GOL_CAPTURE=shot.png cargo run` saves a screenshot after 4 seconds and exits.
`GOL_PATTERN="Gosper glider gun"` starts on a fresh board with that library
pattern (on the web: `?pattern=Gosper glider gun`).

## Benchmark

```sh
cargo test --release --test gpu_vs_cpu -- --ignored --nocapture
```

Results are in [performance](performance.md).
