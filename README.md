# GStreamer

Standalone 3D Gaussian Splatting viewer app, extracted from the
`3d-gaussian-streaming` client. A Metal renderer with a runtime mode switch
between the baseline tile renderer and the half-fused renderer, sharing one
camera so the viewpoint survives switches.

Multiplatform Xcode app target: macOS, iOS, visionOS.

## Building

```sh
xcodebuild -project GStreamer.xcodeproj -scheme GStreamer -destination 'platform=macOS' build
```

or open `GStreamer.xcodeproj` in Xcode and run the `GStreamer` scheme.

## Data

The `GStreamer/gsdata/` datasets are not committed (~380MB); the app bundles
that folder as a resource and loads scenes from it at runtime. Place the
datasets there before running:

- `gsdata/orig/coffee_martini.ply` — Rasterizer, TileRenderer, SortedTileRenderer
- `gsdata/stgs/coffee_martini/frame-0-50.ply` — SpaceTimeTileRenderer (the
  "Baseline" mode), SpaceTimeSortedTileRenderer, SpaceTimeSortedTileHalfRenderer
- `gsdata/experiment/flame_salmon_1/0_50/lod_5/{point_cloud.ply, mlp1.bin, mlp2.bin}`
  — SpaceTimeSortedTileFusedRenderer and SpaceTimeSortedTileHalfFusedRenderer
  (the "Half-Fused" mode)

Only `gsdata/stgs/coreml_mlmodel.mlmodel` is committed, since its generated
class is referenced from code and it is compiled into the app.

## Layout

- `GStreamer/GaussianViewerApp.swift`, `GStreamer/ViewerContentView.swift` — app
  shell: SwiftUI entry point and the renderer-switching Metal view.
- `GStreamer/Renderer/` — the renderer hierarchy (`BaseRenderer` and variants),
  interchangeable `MTKView` delegates.
- `GStreamer/Compression/` — GROOT/RAHT/RLGR decoders.
- `GStreamer/RadixSort/`, `GStreamer/Shaders.metal` — GPU kernels.
- `GStreamer/Utils/`, scene/model sources — shared support code.
