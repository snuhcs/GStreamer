//
//  ViewerContentView.swift
//  gaussian-viewer
//
//  Metal view plus a segmented control that switches the active renderer at
//  runtime. Renderers are cached after first construction, share one Camera
//  instance (so the viewpoint survives switches), and are swapped between
//  frames by replacing the MTKView delegate.
//

import SwiftUI
import MetalKit

#if os(macOS)
public typealias ViewRepresentable = NSViewRepresentable
#elseif os(iOS)
public typealias ViewRepresentable = UIViewRepresentable
#endif

enum RendererMode: String, CaseIterable, Identifiable {
    case baseline = "Baseline"
    case halfFused = "Half-Fused"
    var id: Self { self }
}

final class RendererManager: ObservableObject {
    @Published var mode: RendererMode = .baseline {
        didSet { if mode != oldValue { apply() } }
    }
    @Published private(set) var isLoading = false

    private var renderers: [RendererMode: BaseRenderer] = [:]
    private weak var view: MetalView?

    func attach(_ view: MetalView) {
        self.view = view
        apply()
    }

    private func makeRenderer(for mode: RendererMode) -> BaseRenderer {
        switch mode {
        case .baseline: return SpaceTimeTileRenderer()
        case .halfFused: return SpaceTimeSortedTileHalfFusedRenderer()
        }
    }

    private func apply() {
        guard let view else { return }
        view.isPaused = true
        defer { view.isPaused = false }

        let previous = view.delegate as? BaseRenderer

        let renderer: BaseRenderer
        if let cached = renderers[mode] {
            renderer = cached
        } else {
            // first construction of this mode: loads the scene, compiles
            // pipelines (and the CoreML model for the baseline) — takes a
            // couple of seconds, paid once per mode
            isLoading = true
            renderer = makeRenderer(for: mode)
            renderer.setView(view)
            renderers[mode] = renderer
            isLoading = false
        }

        // share the outgoing renderer's Camera so the viewpoint is preserved
        if let previous, previous !== renderer {
            renderer.camera = previous.camera
        }

        view.delegate = renderer
    }
}

struct MetalViewRepresentable: ViewRepresentable {
    let manager: RendererManager

    private func makeView() -> MetalView {
        let mtkView = MetalView()
        if let device = MTLCreateSystemDefaultDevice() {
            mtkView.device = device
        }
        mtkView.preferredFramesPerSecond = 60
        mtkView.framebufferOnly = false
        mtkView.drawableSize = mtkView.frame.size
        manager.attach(mtkView)
        return mtkView
    }

    #if os(macOS)
    func makeNSView(context: Context) -> MetalView { makeView() }
    func updateNSView(_ nsView: MetalView, context: Context) {}
    #elseif os(iOS)
    func makeUIView(context: Context) -> MetalView { makeView() }
    func updateUIView(_ uiView: MetalView, context: Context) {}
    #endif
}

struct ViewerContentView: View {
    @StateObject private var manager = RendererManager()

    var body: some View {
        ZStack(alignment: .top) {
            MetalViewRepresentable(manager: manager)
                .ignoresSafeArea()

            Picker("Renderer", selection: $manager.mode) {
                ForEach(RendererMode.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 320)
            .padding(10)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
            .padding(.top, 12)
        }
    }
}
