# GStreamer

Standalone 3D Gaussian Splatting viewer app, extracted from the
`3d-gaussian-streaming` client. A Metal FPS benchmark comparing a baseline
tile renderer (Standard Gaussian Splatting) against the half-fused GStreamer
renderer on the same scene and camera.

Multiplatform Xcode app target: macOS, iOS, visionOS.

## Building

```sh
xcodebuild -project GStreamer.xcodeproj -scheme GStreamer -destination 'platform=macOS' build
```

or open `GStreamer.xcodeproj` in Xcode and run the `GStreamer` scheme.

## Data

The datasets are not committed. The app bundles `GStreamer/gsdata/` as a
resource and loads from it at runtime. Place these files there before running:

- `gsdata/stgs/coffee_martini/frame-0-50.ply`: the scene (both modes)
- `gsdata/stgs/coffee_martini/mlp1.bin`, `mlp2.bin`: MLP weights (GStreamer mode)

`gsdata/stgs/coreml_mlmodel.mlmodel` is committed because its generated class
is referenced from code and compiled into the app.

## Layout

- `GStreamer/GaussianViewerApp.swift`, `GStreamer/ViewerContentView.swift` — app
  shell: SwiftUI entry point and the renderer-switching Metal view.
- `GStreamer/Renderer/`: `BaseRenderer` plus the two modes,
  `SpaceTimeTileRenderer` (Standard Gaussian Splatting) and
  `SpaceTimeSortedTileHalfFusedRenderer` (GStreamer).
- `GStreamer/RadixSort/`, `GStreamer/Shaders.metal` — GPU kernels.
- `GStreamer/Utils/`, scene/model sources — shared support code.

## License

MIT. See [LICENSE](LICENSE). `GStreamer/Utils/happly.h` is
[happly](https://github.com/nmwsharp/happly) (MIT).
