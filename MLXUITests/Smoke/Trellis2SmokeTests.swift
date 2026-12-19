import AppKit
import Foundation
import ImageIO
import MLX
import SceneKit
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM-T: the Run window on a cut-out photo and an opaque one, the `Reconstruct Mesh` row, and the memory each
/// takes. Real weights; run by `RSI/evals/model-smoke.sh`. A Debug run takes about 28 minutes per photo.
@Suite(.enabled(if: ModelSmoke.enabled("appautomaton/trellis2-mlx-8bit")), .serialized)
@MainActor
struct Trellis2SmokeTests {
    fileprivate static let inputs = ModelSmoke.repoRoot.appendingPathComponent("RSI/trellis2-reference/preprocess")

    @Test func reconstructInRunAndWorkflow() async throws {
        let repo = Trellis2Checkpoint.repository
        let directory = try await ModelSmoke.checkpoint(for: repo)
        try ModelFileSelector.validatePinnedLayout(Trellis2Checkpoint.components, in: directory)
        let entry = try ModelSmoke.catalogEntry(repo)
        let settings = Trellis2Engine.Settings()
        let stage = Trellis2Stage(directory: directory, settings: settings)
        let out = try #require(ModelSmoke.out)

        // 1. The Run window on the cut-out car (alpha path): load and first run.
        let car = Self.inputs.appendingPathComponent("car-alpha.png")
        let carRun = try await run(stage, on: car, phase: "TRELLIS.2 load + first run (car, alpha)")
        try check(carRun.glb, label: "car-run", target: settings.faceTarget, textureSize: settings.textureSize)
        let carURL = try ModelSmoke.artifact("AM-T-review", "car.glb", data: carRun.glb,
                                             judge: "Open in Preview or Reality Composer: wheels, windows and the red body.")
        ModelSmoke.check("AM-T", "run-export", try Data(contentsOf: carURL) == carRun.glb)
        if let png = orbit(carRun) {
            _ = try ModelSmoke.artifact("AM-T-review", "car-orbit.png", data: png,
                                        judge: "Four sides of the car: shape, colour and no holes or stray pieces.")
        }

        // 2. The one-row flow, same photo and seed: the same GLB as the Run window.
        let exec = RealExecutor(workspace: FlowWorkspace(root: out), flowID: "trellis2-smoke", blobDirectory: out,
                                makeModelStage: { model, config in
                                    // As `AppFlowExecutorFactory`: the SDK books its own weights, so the lease books 0.
                                    try await EngineCache.shared.leasedStage(for: model, config: config, booksWeights: false) { model, config in
                                        let made = try Trellis2SDK().makeStage(for: model, config: config)
                                        guard let made = made as? Trellis2Stage else { throw CocoaError(.featureUnsupported) }
                                        return Trellis2Stage(directory: directory, settings: made.settings)
                                    }
                                }, installedModelIDs: [entry.id], catalog: [entry])
        let output = try await ModelSmoke.measure("TRELLIS.2 workflow row (car, seed 42)") {
            try await exec.execute(path: "1", row: Row(task: "Reconstruct Mesh", model: "TRELLIS.2", settings: "seed=42"),
                inputs: [Asset(items: [Item(kind: .image, value: nil, path: car, sourceText: nil)])])
        }
        let item = try #require(output.items.first)
        let file = try #require(item.path)
        let flowGLB = try Data(contentsOf: file)
        ModelSmoke.check("AM-T", "workflow-export", item.kind == Kind.file && file.pathExtension == "glb")
        try check(flowGLB, label: "workflow", target: settings.faceTarget, textureSize: settings.textureSize)
        ModelSmoke.check("AM-T", "same-seed-identical", flowGLB == carRun.glb,
                         "Run \(carRun.glb.count) B, flow \(flowGLB.count) B")

    }

    fileprivate func run(_ stage: Trellis2Stage, on url: URL, phase: String) async throws -> Trellis2Engine.Output {
        let model = Trellis2RunModel()
        model.choose(url)
        try #require(model.image != nil, "could not read \(url.lastPathComponent)")
        try await ModelSmoke.measure(phase) {
            let task = try #require(model.start(stage: stage))
            await task.value
        }
        try #require(model.errorText == nil, "\(model.errorText ?? "")")
        ModelSmoke.info("AM-T", phase + " seconds", String(format: "%.0f", model.finishedSeconds ?? -1))
        return try #require(model.output)
    }

    /// GLB parses, one mesh, faces within 1 % of the target, two square textures of the asked size, a box with depth on
    /// every axis.
    fileprivate func check(_ glb: Data, label: String, target: Int, textureSize: Int) throws {
        let bytes = [UInt8](glb)
        func word(_ at: Int) -> Int {
            Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24
        }
        guard bytes.count > 28, word(0) == 0x4654_6C67, word(4) == 2,
              let json = try JSONSerialization.jsonObject(with: Data(bytes[20..<(20 + word(12))])) as? [String: Any],
              let accessors = json["accessors"] as? [[String: Any]], let views = json["bufferViews"] as? [[String: Any]],
              let meshes = json["meshes"] as? [[String: Any]] else {
            ModelSmoke.check("AM-T", label + "-parses", false); return
        }
        ModelSmoke.check("AM-T", label + "-parses", true)
        let binStart = 20 + word(12) + 8
        var faces = 0
        var low = [Double](repeating: .infinity, count: 3), high = [Double](repeating: -.infinity, count: 3)
        for primitive in meshes.flatMap({ $0["primitives"] as? [[String: Any]] ?? [] }) {
            if let p = (primitive["attributes"] as? [String: Int])?["POSITION"],
               let a = accessors[p]["min"] as? [Double], let b = accessors[p]["max"] as? [Double] {
                for axis in 0..<3 { low[axis] = min(low[axis], a[axis]); high[axis] = max(high[axis], b[axis]) }
            }
            if let i = primitive["indices"] as? Int, let count = accessors[i]["count"] as? Int { faces += count / 3 }
        }
        ModelSmoke.check("AM-T", label + "-one-mesh", meshes.count == 1, "\(meshes.count) meshes")
        ModelSmoke.check("AM-T", label + "-faces", abs(faces - target) * 100 <= target, "\(faces) faces, target \(target)")
        let spans = zip(high, low).map(-)
        ModelSmoke.check("AM-T", label + "-bounds", spans.allSatisfy { $0.isFinite && $0 > 0.01 }, "spans \(spans)")
        var sizes: [String] = []
        for image in json["images"] as? [[String: Any]] ?? [] {
            guard let v = image["bufferView"] as? Int, let length = views[v]["byteLength"] as? Int else { continue }
            let offset = binStart + (views[v]["byteOffset"] as? Int ?? 0)
            guard offset + length <= bytes.count,
                  let source = CGImageSourceCreateWithData(Data(bytes[offset..<(offset + length)]) as CFData, nil),
                  let picture = CGImageSourceCreateImageAtIndex(source, 0, nil) else { sizes.append("unreadable"); continue }
            sizes.append("\(picture.width)x\(picture.height)")
        }
        ModelSmoke.check("AM-T", label + "-textures", sizes == ["\(textureSize)x\(textureSize)", "\(textureSize)x\(textureSize)"],
                         sizes.joined(separator: ", "))
    }

    /// Four snapshots of the Run window's preview, a quarter turn apart, side by side.
    fileprivate func orbit(_ output: Trellis2Engine.Output) -> Data? {
        let side = 480
        let view = SCNView(frame: NSRect(x: 0, y: 0, width: side, height: side))
        view.backgroundColor = .darkGray
        let scene = Trellis2Preview.scene(output)
        view.scene = scene
        view.autoenablesDefaultLighting = true
        guard let context = CGContext(data: nil, width: side * 4, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        for turn in 0..<4 {
            for node in scene.rootNode.childNodes where node.geometry != nil {
                node.eulerAngles.y = CGFloat(Double(turn) * .pi / 2)
            }
            guard let picture = view.snapshot().cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
            context.draw(picture, in: CGRect(x: turn * side, y: 0, width: side, height: side))
        }
        guard let whole = context.makeImage() else { return nil }
        return NSBitmapImageRep(cgImage: whole).representation(using: .png, properties: [:])
    }

    fileprivate static func enlarged(_ url: URL, to side: Int) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let picture = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.setFillColor(gray: 0.9, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: side, height: side))
        context.interpolationQuality = .high
        context.draw(picture, in: CGRect(x: 0, y: 0, width: side, height: side))
        return context.makeImage()
    }
}

@Suite(.enabled(if: ModelSmoke.enabled("appautomaton/trellis2-mlx-8bit")), .serialized)
@MainActor
struct Trellis2OpaqueSmokeTests {
    private let smoke = Trellis2SmokeTests()

    /// The opaque photo and the worst input, apart from the car in its own suite so a cut-off run can resume here (AM-T: two runs were
    /// stopped by session restarts after the car, about 55 minutes in).
    @Test func reconstructAnOpaquePhoto() async throws {
        let directory = try await ModelSmoke.checkpoint(for: Trellis2Checkpoint.repository)
        try ModelFileSelector.validatePinnedLayout(Trellis2Checkpoint.components, in: directory)
        let settings = Trellis2Engine.Settings()
        let stage = Trellis2Stage(directory: directory, settings: settings)

        // 3. The Run window on the opaque mug: background removal (BiRefNet) runs first.
        let mug = Trellis2SmokeTests.inputs.appendingPathComponent("mug-input.png")
        let prepared = try await ServeMLXMemory.shared.scoped { try Trellis2Image.prepare(mug, matteDirectory: directory) }
        ModelSmoke.check("AM-T", "opaque-path", !prepared.hadAlpha, "crop \(prepared.cropWidth)x\(prepared.cropHeight)")
        let mugRun = try await smoke.run(stage, on: mug, phase: "TRELLIS.2 opaque photo (mug, background removal)")
        try smoke.check(mugRun.glb, label: "mug-run", target: settings.faceTarget, textureSize: settings.textureSize)
        _ = try ModelSmoke.artifact("AM-T-review", "mug.glb", data: mugRun.glb,
                                    judge: "The handle is there and the mug is closed at the bottom.")
        if let png = smoke.orbit(mugRun) {
            _ = try ModelSmoke.artifact("AM-T-review", "mug-orbit.png", data: png,
                                        judge: "Four sides of the mug: handle, rim, no leftover background.")
        }

        // 4. Worst input the Run window takes: any size is accepted and scaled down in preparation, so the largest
        // memory is the background removal on a big opaque photo; the generation after it is the same 512 pipeline.
        let large = try #require(Trellis2SmokeTests.enlarged(Trellis2SmokeTests.inputs.appendingPathComponent("car-large-input.png"), to: 4096))
        _ = try await ModelSmoke.measure("TRELLIS.2 worst input preparation (4096 x 4096 opaque)") {
            try await ServeMLXMemory.shared.scoped { try Trellis2Image.prepare(large, matteDirectory: directory) }
        }
    }
}
