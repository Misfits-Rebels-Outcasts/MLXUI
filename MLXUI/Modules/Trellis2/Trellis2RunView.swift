import SceneKit
import SwiftUI
import UniformTypeIdentifiers

/// The bundled sample: the project-generated car (FLUX.2 Klein, TS-S1) with its background removed, so the run uses the
/// image's own alpha. No precomputed result ships: a GLB is about 12 MB.
nonisolated enum Trellis2Sample {
    static let imageResource = "Trellis2Sample"
    static let subject = "flowered mug"
    static var imageURL: URL? { RuntimeResources.url(forResource: imageResource, withExtension: "png") }
}

nonisolated extension UTType {
    /// Binary glTF. The system may not declare it, so the type is built from the extension.
    static var glb: UTType { UTType(filenameExtension: "glb", conformingTo: .data) ?? .data }
}

/// The GLB handed to `fileExporter`.
nonisolated struct Trellis2GLBDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.glb]
    var data: Data
    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents else { throw CocoaError(.fileReadCorruptFile) }
        self.data = data
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: data) }
}

@MainActor @Observable final class Trellis2RunModel {
    private(set) var image: CGImage?
    private(set) var filename: String?
    private(set) var output: Trellis2Engine.Output?
    private(set) var resultName = "TRELLIS2"
    private(set) var step: Trellis2Engine.Step?
    private(set) var progress: Double = 0
    private(set) var startedAt: Date?
    private(set) var finishedSeconds: Double?
    private(set) var running = false
    var errorText: String?
    private var imageIsSample = false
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
        } catch { errorText = error.localizedDescription }
    }

    /// A missing or unreadable asset is an error line, never a crash.
    func useSample(imageURL: URL? = Trellis2Sample.imageURL) {
        guard !running else { return }
        guard let imageURL else { errorText = "The sample is missing from the app bundle."; return }
        do {
            image = try TripoSplatImage.readImage(imageURL)
            filename = "Sample: \(Trellis2Sample.subject)"
            imageIsSample = true
            errorText = nil
        } catch { errorText = "Could not load the sample. " + error.localizedDescription }
    }

    @discardableResult func start(stage: Trellis2Stage) -> Task<Void, Never>? {
        guard !running, let image, let filename else { return nil }
        running = true
        progress = 0
        step = .prepare
        startedAt = Date()
        finishedSeconds = nil
        errorText = nil
        let input = ImageMedia(cgImage: image)
        let name = imageIsSample ? Trellis2Sample.imageResource : (filename as NSString).deletingPathExtension
        task = Task {
            defer { running = false; task = nil }
            do {
                // SC-7 (gate F): this run calls its engine itself, so it asks here.
                try RunAdmission.check(.runWindow)
                let result = try await MLXErrorGuard.guardedRun {
                    try await MemoryBudget.RunWindowScope.$holder.withValue(.runWindow) {
                        try await stage.generate(input) { step, fraction in
                            Task { @MainActor in
                                guard self.running else { return }
                                self.step = step
                                self.progress = max(self.progress, step.overall(fraction))
                            }
                        }
                    }
                }
                try Task.checkCancellation()
                guard result.glb.prefix(4) == Data("glTF".utf8) else {
                    throw StageError.engineFailure(stage: "TRELLIS.2", underlying: CocoaError(.fileWriteUnknown))
                }
                output = result
                resultName = name
                finishedSeconds = startedAt.map { Date().timeIntervalSince($0) }
            } catch {
                if !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
        }
        return task
    }

    func cancel() { task?.cancel() }

    var document: Trellis2GLBDocument? { output.map { Trellis2GLBDocument(data: $0.glb) } }

    static func elapsed(_ seconds: Double) -> String {
        let total = Int(seconds.rounded(.down))
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

struct Trellis2RunView: View {
    /// nil when no stage could be built; Generate is then disabled.
    let stage: Trellis2Stage?
    @State private var model = Trellis2RunModel()
    @State private var importing = false
    @State private var exporting = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("TRELLIS.2").font(.title2.bold())
            Text("Turns one photo of an object into a textured 3D mesh (GLB). Works best with a single object on a plain or transparent background. A run takes several minutes.")
                .foregroundStyle(.secondary)
            HStack {
                Button("Choose image…") { importing = true }.disabled(model.running)
                Button("Use Sample Image") { model.useSample() }.disabled(model.running)
                if let filename = model.filename { Text(filename).lineLimit(1) }
                Spacer()
                if model.running { Button("Cancel") { model.cancel() } }
                else {
                    Button("Generate") { if let stage { model.start(stage: stage) } }
                        .disabled(model.image == nil || stage == nil)
                }
            }
            if model.running, let started = model.startedAt {
                TimelineView(.periodic(from: started, by: 1)) { context in
                    VStack(alignment: .leading, spacing: 4) {
                        ProgressView(value: model.progress)
                        Text("\(model.step?.label ?? "Starting") · \(Trellis2RunModel.elapsed(context.date.timeIntervalSince(started)))")
                            .font(.callout).foregroundStyle(.secondary).monospacedDigit()
                    }
                }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            HStack {
                if let image = model.image {
                    Image(decorative: image, scale: 1).resizable().scaledToFit().frame(maxWidth: 200)
                }
                if let output = model.output { Trellis2Preview(output: output) }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack {
                if let output = model.output {
                    Text("\(output.mesh.faceCount.formatted()) faces · \(output.texture.size)² textures"
                         + (model.finishedSeconds.map { " · made in \(Trellis2RunModel.elapsed($0))" } ?? ""))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Export .glb…") { exporting = true }.disabled(model.output == nil)
                Button("Close") { model.cancel(); dismiss() }
            }
        }
        .padding(18).frame(width: 760, height: 560)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.image]) { selection in
            if case .success(let url) = selection { model.choose(url) }
        }
        .fileExporter(isPresented: $exporting, document: model.document, contentType: .glb,
                      defaultFilename: model.resultName + ".glb") { result in
            if case .failure(let error) = result { model.errorText = error.localizedDescription }
        }
        .onDisappear { model.cancel() }
    }
}

/// An orbit preview from the in-memory mesh and textures (SceneKit has no GLB reader).
struct Trellis2Preview: View {
    let output: Trellis2Engine.Output
    @State private var scene: SCNScene?

    var body: some View {
        SceneView(scene: scene, options: [.allowsCameraControl, .autoenablesDefaultLighting])
            .background(Color.black)
            .task(id: output.glb.count) { scene = Self.scene(output) }
    }

    static func image(_ bytes: [UInt8], size: Int, channels: Int) -> CGImage? {
        guard size > 0, bytes.count == size * size * channels else { return nil }
        let rgba: [UInt8] = channels == 4 ? bytes : (0..<(size * size)).flatMap {
            [bytes[$0 * channels], bytes[$0 * channels + 1], bytes[$0 * channels + 2], 255]
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: size * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: provider,
                       decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// One channel of the packed metallic/roughness texture as a grey image (glTF: G roughness, B metallic).
    static func channel(_ texture: Trellis2Texture.Baked, _ index: Int) -> CGImage? {
        let grey = Trellis2Texture.channels(texture.metallicRoughness, stride: 3, of: index..<(index + 1))
        return image(grey.flatMap { [$0, $0, $0, 255] }, size: texture.size, channels: 4)
    }

    static func scene(_ output: Trellis2Engine.Output) -> SCNScene {
        let scene = SCNScene()
        let mesh = output.mesh
        guard mesh.vertexCount > 0, mesh.faceCount > 0, mesh.uvs.count == mesh.vertexCount * 2 else { return scene }
        let positions = Trellis2Texture.yUp(mesh.vertices)
        let vertices = SCNGeometrySource(data: positions.withUnsafeBytes { Data($0) }, semantic: .vertex,
                                         vectorCount: mesh.vertexCount, usesFloatComponents: true, componentsPerVector: 3,
                                         bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        let uvs = SCNGeometrySource(data: mesh.uvs.withUnsafeBytes { Data($0) }, semantic: .texcoord,
                                    vectorCount: mesh.vertexCount, usesFloatComponents: true, componentsPerVector: 2,
                                    bytesPerComponent: 4, dataOffset: 0, dataStride: 8)
        let element = SCNGeometryElement(data: mesh.faces.withUnsafeBytes { Data($0) }, primitiveType: .triangles,
                                         primitiveCount: mesh.faceCount, bytesPerIndex: 4)
        // Normals from the triangles, so lighting shows the shape.
        let geometry = SCNGeometry(sources: [vertices, uvs, normals(positions, faces: mesh.faces)], elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.diffuse.contents = image(output.texture.baseColor, size: output.texture.size, channels: 4)
        material.roughness.contents = channel(output.texture, 1)
        material.metalness.contents = channel(output.texture, 2)
        material.isDoubleSided = true
        geometry.materials = [material]
        scene.rootNode.addChildNode(SCNNode(geometry: geometry))
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.zNear = 0.01
        camera.position = SCNVector3(0.9, 0.6, 1.4)
        camera.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(camera)
        return scene
    }

    static func normals(_ positions: [Float], faces: [Int32]) -> SCNGeometrySource {
        var sums = [SIMD3<Float>](repeating: .zero, count: positions.count / 3)
        func point(_ i: Int32) -> SIMD3<Float> {
            let k = Int(i) * 3
            return SIMD3(positions[k], positions[k + 1], positions[k + 2])
        }
        for f in stride(from: 0, to: faces.count, by: 3) {
            let (a, b, c) = (faces[f], faces[f + 1], faces[f + 2])
            let n = simd_cross(point(b) - point(a), point(c) - point(a))
            sums[Int(a)] += n; sums[Int(b)] += n; sums[Int(c)] += n
        }
        let unit = sums.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3<Float>(0, 1, 0) }
        let flat = unit.flatMap { [$0.x, $0.y, $0.z] }
        return SCNGeometrySource(data: flat.withUnsafeBytes { Data($0) }, semantic: .normal, vectorCount: unit.count,
                                 usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: 4,
                                 dataOffset: 0, dataStride: 12)
    }
}

struct Trellis2UI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { Trellis2SDK().claim(model) }
    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(Trellis2RunView(stage: Self.runStage(for: model, from: stage)))
    }

    /// AM-T: the Run sheet hands every run view a `LeasingStage`, which a `Trellis2Stage` cast never matches, so Generate
    /// stayed disabled in the app. The window needs the stage itself for its step progress and preview. That is safe
    /// to build here: the stage holds nothing between runs and books its own memory for each run (`StageBooksOwnWeights`,
    /// so the lease would book 0 anyway).
    static func runStage(for model: ModelEntry, from stage: any PipelineStage) -> Trellis2Stage? {
        if let own = stage as? Trellis2Stage { return own }
        return (try? Trellis2SDK().makeStage(for: model, config: .default)) as? Trellis2Stage
    }
}

/// AM-T: the stage books its whole run on `MemoryBudget` itself, so a lease (Run sheet or flow row) books 0 for it
/// instead of the catalog's `ramGB` on top, which on an 18 GB Mac added up to more than the budget.
extension Trellis2SDK: StageBooksOwnWeights {}

enum Trellis2Module: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "trellis2", displayName: "TRELLIS.2", modalities: ["image", "file"], modelTypes: [.mesh],
        backingPackage: "TRELLIS.2 (Swift MLX port) + vendored SpatialKit", packageLicense: "MIT / DINOv3",
        maintainers: ["Microsoft"], notes: "Reconstruct one foreground object as a textured GLB mesh.")
    static func register(into registry: ModelRegistry) {
        registry.add(sdk: Trellis2SDK(), ui: Trellis2UI(), descriptor: descriptor)
    }
}
