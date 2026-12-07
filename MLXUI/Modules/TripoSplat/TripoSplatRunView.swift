import AppKit
import SceneKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor @Observable final class TripoSplatRunModel {
    private(set) var image: CGImage?
    private(set) var filename: String?
    private(set) var result: Data?
    private(set) var resultName = "Reconstruction"
    private(set) var progress: Double = 0
    private(set) var running = false
    var errorText: String?
    private var task: Task<Void, Never>?

    func choose(_ url: URL) {
        guard !running else { return }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            image = try TripoSplatImage.readImage(url)
            filename = url.lastPathComponent
            errorText = nil
        } catch { errorText = error.localizedDescription }
    }

    @discardableResult func start(stage: any PipelineStage) -> Task<Void, Never>? {
        guard !running, let image, let filename else { return nil }
        running = true
        progress = 0
        errorText = nil
        let input = Media.image(ImageMedia(cgImage: image))
        task = Task {
            defer { running = false; task = nil }
            do {
                let output = try await MLXErrorGuard.guardedRun {
                    try await stage.run(input) { value in
                        Task { @MainActor in if self.running { self.progress = max(self.progress, value) } }
                    }
                }
                try Task.checkCancellation()
                guard case .splat(let data) = output, !data.isEmpty, data.count.isMultiple(of: 32) else {
                    throw TripoSplatDecoder.InvalidInput(message: "The runner returned an incomplete splat")
                }
                result = data
                resultName = (filename as NSString).deletingPathExtension
            } catch {
                if !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
        }
        return task
    }

    func cancel() { task?.cancel() }

    func save(to url: URL) throws {
        guard let result else { throw CocoaError(.fileNoSuchFile) }
        try result.write(to: url, options: .atomic)
    }
}

struct TripoSplatRunView: View {
    let stage: any PipelineStage
    @State private var model = TripoSplatRunModel()
    @State private var importing = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("TripoSplat").font(.title2.bold())
            HStack {
                Button("Choose image…") { importing = true }.disabled(model.running)
                if let filename = model.filename { Text(filename).lineLimit(1) }
                Spacer()
                if model.running { Button("Cancel") { model.cancel() } }
                else { Button("Reconstruct") { model.start(stage: stage) }.disabled(model.image == nil) }
            }
            if model.running { ProgressView(value: model.progress) }
            if let error = model.errorText { RunErrorBar(message: error) }
            HStack {
                if let image = model.image {
                    Image(decorative: image, scale: 1).resizable().scaledToFit().frame(maxWidth: 200)
                }
                if let data = model.result { TripoSplatPreview(data: data) }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack {
                if let result = model.result { Text("\(result.count / 32) Gaussians").foregroundStyle(.secondary) }
                Spacer()
                Button("Save .splat…") {
                    let panel = NSSavePanel()
                    panel.nameFieldStringValue = model.resultName + ".splat"
                    if panel.runModal() == .OK, let url = panel.url {
                        do { try model.save(to: url) } catch { model.errorText = error.localizedDescription }
                    }
                }.disabled(model.result == nil)
                Button("Close") { model.cancel(); dismiss() }
            }
        }
        .padding(18).frame(width: 740, height: 540)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.image]) { selection in
            if case .success(let url) = selection { model.choose(url) }
        }
        .onDisappear { model.cancel() }
    }
}

struct TripoSplatPreview: NSViewRepresentable {
    let data: Data
    final class Coordinator { var data: Data? }
    func makeCoordinator() -> Coordinator { Coordinator() }
    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.allowsCameraControl = true
        view.backgroundColor = .black
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
        guard context.coordinator.data != data else { return }
        context.coordinator.data = data
        view.scene = Self.scene(data)
    }

    static func scene(_ data: Data) -> SCNScene {
        let count = data.count / 32
        let points = SCNGeometrySource(data: data, semantic: .vertex, vectorCount: count, usesFloatComponents: true,
                                       componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 32)
        // SceneKit consumes floating-point vertex colors in the unit interval.
        let rgba: [SIMD4<Float>] = data.withUnsafeBytes { bytes in
            (0..<count).map { index in
                let offset = index * 32 + 24
                return SIMD4(Float(bytes[offset]), Float(bytes[offset + 1]),
                             Float(bytes[offset + 2]), Float(bytes[offset + 3])) / 255
            }
        }
        let colors = SCNGeometrySource(data: rgba.withUnsafeBytes { Data($0) }, semantic: .color,
                                       vectorCount: count, usesFloatComponents: true, componentsPerVector: 4,
                                       bytesPerComponent: 4, dataOffset: 0, dataStride: MemoryLayout<SIMD4<Float>>.stride)
        let element = SCNGeometryElement(data: nil, primitiveType: .point, primitiveCount: count, bytesPerIndex: 4)
        element.pointSize = 2
        element.minimumPointScreenSpaceRadius = 1
        element.maximumPointScreenSpaceRadius = 3
        let geometry = SCNGeometry(sources: [points, colors], elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        geometry.materials = [material]
        let scene = SCNScene()
        scene.rootNode.addChildNode(SCNNode(geometry: geometry))
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.position = SCNVector3(0.75, 0.55, 1.4)
        camera.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(camera)
        return scene
    }
}
