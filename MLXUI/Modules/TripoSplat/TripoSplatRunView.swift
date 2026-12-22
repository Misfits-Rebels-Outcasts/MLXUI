import AppKit
import SceneKit
import SwiftUI
import UniformTypeIdentifiers

/// The bundled example (TS-S): a project-generated photo and the first `recordCount` records of its reconstruction.
nonisolated enum TripoSplatSample {
    static let imageResource = "TripoSplatSample"
    static let splatResource = "TripoSplatSample"
    /// What the sample shows, for the file name line ("Sample: <subject>").
    static let subject = "potted succulent"
    static let recordCount = 65_536
    static var imageURL: URL? { RuntimeResources.url(forResource: imageResource, withExtension: "png") }
    static var splatURL: URL? { RuntimeResources.url(forResource: splatResource, withExtension: "splat") }
}

nonisolated enum TripoSplatRunError: LocalizedError {
    case exampleNotSaveable
    var errorDescription: String? { "Save is available for results you make." }
}

@MainActor @Observable final class TripoSplatRunModel {
    private(set) var image: CGImage?
    private(set) var filename: String?
    private(set) var result: Data?
    private(set) var resultName = "Reconstruction"
    /// True while `result` is the bundled, precomputed example rather than something the user made.
    private(set) var isExample = false
    private var imageIsSample = false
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
            imageIsSample = false
            errorText = nil
            if isExample { result = nil; isExample = false; resultName = "Reconstruction" }
        } catch { errorText = error.localizedDescription }
    }

    /// Loads the bundled photo and its precomputed result. A missing or unreadable asset is an error line, never a crash.
    func useSample(imageURL: URL? = TripoSplatSample.imageURL, splatURL: URL? = TripoSplatSample.splatURL) {
        guard !running else { return }
        guard let imageURL, let splatURL else {
            errorText = "The sample is missing from the app bundle."
            return
        }
        do {
            let picture = try TripoSplatImage.readImage(imageURL)
            let data = try Data(contentsOf: splatURL)
            guard !data.isEmpty, data.count.isMultiple(of: 32) else {
                throw TripoSplatDecoder.InvalidInput(message: "The bundled sample splat is incomplete")
            }
            image = picture
            filename = "Sample: \(TripoSplatSample.subject)"
            imageIsSample = true
            result = data
            resultName = TripoSplatSample.imageResource
            isExample = true
            errorText = nil
        } catch { errorText = "Could not load the sample. " + error.localizedDescription }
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
                isExample = false
                resultName = imageIsSample ? TripoSplatSample.imageResource : (filename as NSString).deletingPathExtension
            } catch {
                if !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
        }
        return task
    }

    func cancel() { task?.cancel() }

    func save(to url: URL) throws {
        guard !isExample else { throw TripoSplatRunError.exampleNotSaveable }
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
            Text("Turns one photo of an object into a 3D model you can rotate. Works best with a single object on a plain background.")
                .foregroundStyle(.secondary)
            HStack {
                Button("Choose image…") { importing = true }.disabled(model.running)
                Button("Use Sample Image") { model.useSample() }.disabled(model.running)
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
            if model.isExample {
                Text("Example result, made in advance. Press Reconstruct to make it yourself (about 6–7 minutes on an M3).")
                    .font(.callout).foregroundStyle(.secondary)
            }
            HStack {
                if let result = model.result {
                    Text(model.isExample ? "Example: \((result.count / 32).formatted()) Gaussians (preview)" : "\(result.count / 32) Gaussians")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Save .splat…") {
                    let panel = NSSavePanel()
                    panel.nameFieldStringValue = model.resultName + ".splat"
                    if panel.runModal() == .OK, let url = panel.url {
                        do { try model.save(to: url) } catch { model.errorText = error.localizedDescription }
                    }
                }.disabled(model.result == nil || model.isExample).help(model.isExample ? "Save is available for results you make." : "")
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
        let splat = SCNNode(geometry: geometry)
        // Splat coordinates are Y-down and an object's front faces -Z (measured on three reconstructions); SceneKit is
        // Y-up with the camera on +Z. A half turn about X stands the object upright and turns its front to the camera.
        splat.transform = SCNMatrix4MakeRotation(.pi, 1, 0, 0)
        scene.rootNode.addChildNode(splat)
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.position = SCNVector3(0.75, 0.55, 1.4)
        camera.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(camera)
        return scene
    }
}
