# Performance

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

The app tops out at 1,000,000 gen/s and 16,384 generations per frame; the
adaptive budget keeps frames smooth below that.
