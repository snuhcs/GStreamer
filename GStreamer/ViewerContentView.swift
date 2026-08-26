//
//  ViewerContentView.swift
//  gaussian-viewer
//
//  Three-screen benchmark flow:
//    1. selection — pick Standard Gaussian Splatting or GStreamer (nothing renders)
//    2. rendering — the chosen renderer draws exactly 50 timed frames
//    3. results   — per-frame FPS for all 50 frames plus the average,
//                   with a button back to the selection screen
//
//  A single MetalView is created once and reused across runs so cached
//  renderers stay bound to a live view; the camera is shared between
//  renderers so the viewpoint survives mode switches.
//

import SwiftUI
import MetalKit

#if os(macOS)
public typealias ViewRepresentable = NSViewRepresentable
#elseif os(iOS)
public typealias ViewRepresentable = UIViewRepresentable
#endif

enum RendererMode: String, CaseIterable, Identifiable {
    case baseline = "Standard Gaussian Splatting"
    case halfFused = "GStreamer"
    var id: Self { self }

    var version: String {
        switch self {
        case .baseline: return "v2024.10.30"
        case .halfFused: return "v2026.08.26"
        }
    }
}

enum AppScreen {
    case selection
    case rendering
    case results
}

final class BenchmarkManager: ObservableObject {
    static let frameTarget = 50
    // frames rendered and discarded before timing starts, so first-frame
    // stalls (pipeline warm-up, caches) don't skew the results
    static let warmupFrames = 5

    @Published var screen: AppScreen = .selection
    @Published private(set) var selectedMode: RendererMode = .baseline
    @Published private(set) var frameFPS: [Double] = []
    @Published private(set) var warmupRemaining = 0

    var averageFPS: Double {
        frameFPS.isEmpty ? 0 : frameFPS.reduce(0, +) / Double(frameFPS.count)
    }

    private var renderers: [RendererMode: BaseRenderer] = [:]

    // Original camera pose, captured from the first renderer right after
    // construction (before any gestures move it); restored at the start of
    // every benchmark run.
    private struct CameraPose {
        let position: SIMD3<Float>
        let rot0: SIMD3<Float>
        let rot1: SIMD3<Float>
        let rot2: SIMD3<Float>
    }
    private var initialPose: CameraPose?

    // Created once and kept alive across screen transitions; renderers hold
    // pipeline state tied to this view, so it must never be recreated.
    lazy var metalView: MetalView = {
        let view = MetalView()
        if let device = MTLCreateSystemDefaultDevice() {
            view.device = device
        }
        view.preferredFramesPerSecond = 60
        view.framebufferOnly = false
        view.drawableSize = view.frame.size
        view.isPaused = true
        return view
    }()

    func start(_ mode: RendererMode) {
        selectedMode = mode
        frameFPS = []
        warmupRemaining = Self.warmupFrames
        screen = .rendering

        let view = metalView
        view.isPaused = true

        let previous = view.delegate as? BaseRenderer

        let renderer: BaseRenderer
        if let cached = renderers[mode] {
            renderer = cached
        } else {
            // first construction of this mode: loads the scene and compiles
            // pipelines — takes a couple of seconds, paid once per mode
            switch mode {
            case .baseline: renderer = SpaceTimeTileRenderer()
            case .halfFused: renderer = SpaceTimeSortedTileHalfFusedRenderer()
            }
            renderer.setView(view)
            renderers[mode] = renderer
        }

        // share the outgoing renderer's Camera so the viewpoint is preserved
        if let previous, previous !== renderer {
            renderer.camera = previous.camera
        }

        // every run starts from the original view direction
        if initialPose == nil, let camera = renderer.camera {
            initialPose = CameraPose(position: camera.position,
                                     rot0: camera.rot0,
                                     rot1: camera.rot1,
                                     rot2: camera.rot2)
        }
        if let pose = initialPose, let camera = renderer.camera {
            camera.position = pose.position
            camera.rot0 = pose.rot0
            camera.rot1 = pose.rot1
            camera.rot2 = pose.rot2
        }

        view.delegate = renderer

        view.resetFrameTiming()
        view.onFramePresented = { [weak self] interval in
            guard let self, interval > 0 else { return }
            if self.warmupRemaining > 0 {
                self.warmupRemaining -= 1
                return
            }
            self.frameFPS.append(1.0 / interval)
            if self.frameFPS.count >= Self.frameTarget {
                self.metalView.isPaused = true
                self.metalView.onFramePresented = nil
                self.screen = .results
            }
        }
        view.isPaused = false
    }

    func backToSelection() {
        metalView.onFramePresented = nil
        metalView.isPaused = true
        frameFPS = []
        screen = .selection
    }
}

struct MetalViewRepresentable: ViewRepresentable {
    let manager: BenchmarkManager

    #if os(macOS)
    func makeNSView(context: Context) -> MetalView { manager.metalView }
    func updateNSView(_ nsView: MetalView, context: Context) {}
    #elseif os(iOS)
    func makeUIView(context: Context) -> MetalView { manager.metalView }
    func updateUIView(_ uiView: MetalView, context: Context) {}
    #endif
}

struct ViewerContentView: View {
    @StateObject private var manager = BenchmarkManager()

    var body: some View {
        switch manager.screen {
        case .selection:
            SelectionScreen(manager: manager)
        case .rendering:
            RenderingScreen(manager: manager)
        case .results:
            ResultsScreen(manager: manager)
        }
    }
}

struct SelectionScreen: View {
    @ObservedObject var manager: BenchmarkManager

    var body: some View {
        VStack(spacing: 24) {
            Spacer()

            Text("Select Rendering Mode")
                .font(.title.bold())

            Text("Renders \(BenchmarkManager.frameTarget) frames and reports per-frame FPS.")
                .font(.subheadline)
                .foregroundStyle(.secondary)

            ForEach(RendererMode.allCases) { mode in
                Button {
                    manager.start(mode)
                } label: {
                    Text(mode.rawValue)
                        .font(.headline)
                        .frame(maxWidth: 320)
                        .padding(.vertical, 16)
                }
                .buttonStyle(.borderedProminent)
            }

            Spacer()
        }
        .padding()
    }
}

struct RenderingScreen: View {
    @ObservedObject var manager: BenchmarkManager

    var body: some View {
        ZStack(alignment: .top) {
            MetalViewRepresentable(manager: manager)
                .ignoresSafeArea()

            VStack(spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(manager.selectedMode.rawValue)
                        .font(.headline)
                    Text(manager.selectedMode.version)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text(manager.warmupRemaining > 0
                     ? "Warming up…"
                     : "Frame \(min(manager.frameFPS.count + 1, BenchmarkManager.frameTarget)) / \(BenchmarkManager.frameTarget)")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .padding(10)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
            .padding(.top, 12)
        }
    }
}

struct ResultsScreen: View {
    @ObservedObject var manager: BenchmarkManager

    var body: some View {
        VStack(spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(manager.selectedMode.rawValue)
                    .font(.headline)
                Text(manager.selectedMode.version)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.top, 4)

            HStack {
                Text("Average FPS")
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.1f", manager.averageFPS))
                    .bold()
            }
            .font(.subheadline.monospacedDigit())
            .padding(.vertical, 8)
            .padding(.horizontal, 12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))

            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(Array(manager.frameFPS.enumerated()), id: \.offset) { index, fps in
                        HStack {
                            Text("Frame \(index + 1)")
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(String(format: "%.1f FPS", fps))
                        }
                        .font(.footnote.monospacedDigit())
                        .padding(.vertical, 3)
                        .padding(.horizontal, 12)
                        .background(index.isMultiple(of: 2) ? Color.clear : Color.primary.opacity(0.05))
                    }
                }
            }
            .frame(maxHeight: .infinity)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))

            Button {
                manager.backToSelection()
            } label: {
                Text("Back to Mode Selection")
                    .font(.subheadline.bold())
                    .frame(maxWidth: 320)
                    .padding(.vertical, 8)
            }
            .buttonStyle(.borderedProminent)
            .padding(.bottom, 4)
        }
        .padding()
    }
}
