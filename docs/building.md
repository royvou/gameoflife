# Building and releasing

## Desktop

```sh
cargo run --release
```

Requires a GPU with Vulkan, DirectX 12 or Metal (Windows, Linux, macOS). On
Linux, building needs `pkg-config` and the Wayland, X11 and xkbcommon
development packages (`libwayland-dev libx11-dev libxkbcommon-dev` on
Debian/Ubuntu).

| Profile | Use |
|---|---|
| `dev` | `cargo run`: our code at `opt-level = 1`, dependencies fully optimised |
| `release` | Everyday optimised builds; rebuilds in seconds after the first build |
| `dist` | Shipping builds: thin LTO, one codegen unit (slow to build); `target/dist/` |
| `web` | Size-optimised wasm for the web build (used by Trunk) |

On Windows, `.cargo/config.toml` links with `rust-lld`.

## Web

The web build runs on WebGPU (recent Chrome, Edge or Safari, or Firefox 141+).
There is no WebGL fallback, because the simulation needs compute shaders;
browsers without WebGPU get an explanation instead of a blank page.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
trunk serve --release        # http://127.0.0.1:8080
trunk build --release        # static site in dist/
```

The bundle is about 18 MB, or about 4.6 MB with brotli. Add
`?pattern=Gosper glider gun` (any library pattern name) to the URL to start
with that pattern. On the web, F12 screenshots are downloaded, and dropping
`.rle` files is not supported (paste the RLE text instead).

Local builds embed paths from the build machine (for panic locations), so
publish builds made by CI rather than local ones.

## Desktop packaging

- **Windows**: `build.rs` embeds the icon and version information (product
  name, version, license) in `gameoflife.exe`. Release builds don't open a
  console window.
- **Linux**: `packaging/linux` has a desktop entry, AppStream metainfo and
  `install.sh`. The script installs the binary, desktop entry and icons to
  `~/.local` (or `PREFIX=/usr/local`). It uses the `gameoflife` binary next to
  it in a release archive, or `target/dist/gameoflife` in a checkout. The
  window's app ID, `io.github.royvou.gameoflife`, matches the desktop entry.
- **Icons**: `assets/icon.svg` is the source; `assets/icons/` holds the PNG
  sizes and the Windows `.ico` rendered from it.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:

| Job | What it checks |
|---|---|
| Lint | `cargo fmt --check`, clippy for desktop and for `wasm32` |
| Test (Linux) | `cargo test`, with the GPU tests on lavapipe (software Vulkan) |
| Test (Windows) | `cargo test`, including the `build.rs` resources |
| Web | `trunk build --release` |

## Releases

`.github/workflows/release.yml` runs when a `v*` tag is pushed (or by hand
from the Actions tab):

1. Builds `dist` binaries for Windows and Linux (x86-64) and packages them:
   - `gameoflife-<version>-windows-x86_64.zip`: `gameoflife.exe` and the README;
   - `gameoflife-<version>-linux-x86_64.tar.gz`: the binary, icons, desktop
     entry, metainfo and `install.sh`.
2. Creates a GitHub release for the tag with both archives attached.
3. Builds the web version and deploys it to GitHub Pages.

To cut a release, bump `version` in `Cargo.toml` (and the `<releases>` entry
in the metainfo), then:

```sh
git tag v0.2.0
git push origin v0.2.0
```

GitHub Pages must be enabled once, under **Settings → Pages → Source: GitHub
Actions**. For a private repository this needs a paid GitHub plan, and the
published site is public.
