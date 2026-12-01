# limitless-tunnel

An endless "nested zoom" through a city street, in the spirit of the opening
shot of *Limitless*, built with [Bevy](https://bevyengine.org/).

The camera never moves. The picture grows out of the center of the frame
forever, like a 2D zoom into a photo, while new streets keep emerging from the
vanishing point.

## Running

```sh
cargo run --release
```

### In the browser

Every push to `master` is built for WebAssembly and published to GitHub Pages
by [`.github/workflows/pages.yml`](.github/workflows/pages.yml). To build the
same bundle locally:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <version of wasm-bindgen in Cargo.lock>
cargo build --profile web-release --target wasm32-unknown-unknown
wasm-bindgen --no-typescript --remove-name-section --remove-producers-section \
  --target web --out-dir dist \
  target/wasm32-unknown-unknown/web-release/limitless-tunnel.wasm
cp web/index.html dist/ && cp -r assets dist/
python3 -m http.server --directory dist 8000   # then open http://localhost:8000
```

## How it works

Scaling the scene **along the view axis only** moves every point's image
straight away from the center of the frame. That is an exact 2D zoom with no
parallax, unlike moving the camera forward, which looks like a dolly. Shrinking the scene in
depth by `exp(-k·t)` therefore gives an exponential zoom `S(t) = S₀·exp(k·t)`.

- **Levels.** The street is cut into blocks at its intersections. Each block
  fills a ×2 ring of the picture (depths `[D, 2D]`), the next block fills
  `[2D, 4D]`, and so on into the vanishing point. Widths and heights are never
  touched, so the road and sidewalks run straight through every seam.
- **Endless.** A block that has passed the camera is dropped and a new one is
  appended far away. Positions are recomputed every frame from a single
  bounded number, so nothing drifts however long it runs.
- **Cheap.** Meshes are streamed in per block once they would cover about a
  pixel, so distant blocks cost almost nothing.
- **Sharp.** Mipmaps are generated at load time and anisotropic filtering is
  enabled, so surfaces seen at grazing angles stay stable.

See [`src/nested_zoom.rs`](src/nested_zoom.rs) for the details.

## Tuning

| Constant | File | Meaning |
| --- | --- | --- |
| `ZOOM_RATE` | `src/nested_zoom.rs` | Zoom speed `k` in 1/s. At `0.6` the picture doubles about every 1.15 s. Negative values zoom out. |
| `CAMERA_FOV_DEGREES` | `src/main.rs` | Vertical field of view. |
| `HAZE_COLOR`, `SKY_ZENITH_COLOR` | `src/main.rs` | Sky and haze at the horizon (also the fog color). |
| `FOG_VISIBILITY` | `src/main.rs` | Distance at which the haze swallows the street. |

## License

The source code is licensed under the **GNU General Public License v3.0**, see
[`LICENSE`](LICENSE).

The 3D model in `assets/model.glb` is **not** covered by the GPL. It is
**"CCity Building Set 1"** by **[Neberkenezer](https://sketchfab.com/neberkenezer)**
([source](https://sketchfab.com/3d-models/ccity-building-set-1-a2d5c7bfcc2148fb8994864c43dfcc97)),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See
[`assets/LICENSE.md`](assets/LICENSE.md).
