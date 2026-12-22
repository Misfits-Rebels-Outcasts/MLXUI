import AppKit
import Foundation
import MLX
import SceneKit
import Testing
@testable import MLXUIKit

@Suite(.enabled(if: ModelSmoke.enabled("mlx-community/tripo_splat_mlx")), .serialized)
@MainActor
struct TripoSplatSmokeTests {
    @Test func reconstructInRunAndWorkflow() async throws {
        let repo = TripoSplatCheckpoint.repository
        let directory = try await ModelSmoke.checkpoint(for: repo)
        try ModelFileSelector.validatePinnedLayout(TripoSplatCheckpoint.components, in: directory)
        let fixture = ModelSmoke.repoRoot.appendingPathComponent("Fixtures/TripoSplat/cube.png")
        let stage = TripoSplatStage(directory: directory, seed: 42)
        let entry = try ModelSmoke.catalogEntry(repo)
        let runStage = LeasingStage(model: entry, config: .default, probe: stage, perRun: true)
        let run = TripoSplatRunModel()
        run.choose(fixture)
        try await ModelSmoke.measure("TripoSplat Run") {
            let task = try #require(run.start(stage: runStage))
            await task.value
            try #require(run.errorText == nil)
        }
        let data = try #require(run.result)
        let out = try #require(ModelSmoke.out)
        let url = out.appendingPathComponent("run-cube.splat")
        try run.save(to: url)
        ModelSmoke.check("AM-T", "run-export", try Data(contentsOf: url) == data && data.count == 262144 * 32)
        try checkGeometry(at: url, label: "run")
        _ = try ModelSmoke.artifact("AM-T-review", "cube.splat", data: data, judge: "Orbit the cube and inspect its silhouette and face colors.")
        let renderer = SCNView(frame: NSRect(x: 0, y: 0, width: 640, height: 480))
        renderer.backgroundColor = .black
        renderer.scene = TripoSplatPreview.scene(data)
        if let tiff = renderer.snapshot().tiffRepresentation, let image = NSBitmapImageRep(data: tiff),
           let png = image.representation(using: .png, properties: [:]) {
            _ = try ModelSmoke.artifact("AM-T-review", "orbit-preview.png", data: png, judge: "Compare the colored faces with cube.png.")
        }
        let exec = RealExecutor(workspace: FlowWorkspace(root: out), flowID: "tripo-smoke", blobDirectory: out,
                                makeModelStage: { model, config in
                                    try await EngineCache.shared.leasedStage(for: model, config: config) { _, _ in stage }
                                }, installedModelIDs: [entry.id], catalog: [entry])
        let output = try await ModelSmoke.measure("TripoSplat workflow") {
            try await exec.execute(path: "1", row: Row(task: "Reconstruct Splat", model: "TripoSplat"),
                inputs: [Asset(items: [Item(kind: .image, value: nil, path: fixture, sourceText: nil)])])
        }
        let item = try #require(output.items.first)
        let file = try #require(item.path)
        let workflowData = try Data(contentsOf: file)
        ModelSmoke.check("AM-T", "workflow-export", item.kind == .file && file.pathExtension == "splat" && workflowData.count == data.count)
        try checkGeometry(at: file, label: "workflow")
        _ = try ModelSmoke.artifact("AM-T-review", "workflow-cube.splat", data: workflowData)
        let opaque = ModelSmoke.repoRoot.appendingPathComponent("Fixtures/TripoSplat/opaque-cube.png")
        let canvas = try await ModelSmoke.measure("TripoSplat opaque preparation") {
            try await ServeMLXMemory.shared.scoped {
                try TripoSplatImage.prepare(opaque, matteDirectory: directory)
            }
        }
        let pixels = try MLXErrorGuard.read(canvas, as: Float.self)
        ModelSmoke.check("AM-T", "opaque-mask", pixels.contains(0) && pixels.contains(where: { $0 > 0.5 }))
        let width = canvas.dim(2), height = canvas.dim(1)
        let bitmap = try #require(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
            bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: width * 3, bitsPerPixel: 24))
        let destination = try #require(bitmap.bitmapData)
        for (index, pixel) in pixels.enumerated() {
            destination[index] = UInt8(clamping: Int((pixel * 255).rounded()))
        }
        let prepared = try #require(bitmap.representation(using: .png, properties: [:]))
        _ = try ModelSmoke.artifact("AM-T-review", "opaque-prepared.png", data: prepared,
                                    judge: "Inspect the black background and cube edges for remnants of the gray backdrop.")
    }

    private func checkGeometry(at url: URL, label: String) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        try #require(data.count == 262144 * 32)
        var low = Array(repeating: Float.infinity, count: 3)
        var high = Array(repeating: -Float.infinity, count: 3)
        var valid = true
        var colored = 0
        data.withUnsafeBytes { buffer in
            for offset in stride(from: 0, to: buffer.count, by: 32) {
                for axis in 0..<3 {
                    let position = buffer.loadUnaligned(fromByteOffset: offset + axis * 4, as: Float.self)
                    let scale = buffer.loadUnaligned(fromByteOffset: offset + 12 + axis * 4, as: Float.self)
                    valid = valid && position.isFinite && scale.isFinite && scale > 0
                    low[axis] = min(low[axis], position)
                    high[axis] = max(high[axis], position)
                }
                if buffer[offset + 27] > 0 && buffer[offset + 24...offset + 26].contains(where: { $0 > 0 }) {
                    colored += 1
                }
            }
        }
        let spans = zip(high, low).map(-)
        ModelSmoke.check("AM-T", label + "-geometry", valid && colored > 0 && spans.allSatisfy { $0 > 0 },
                         "Visible colored records: \(colored), XYZ spans: \(spans)")
    }
}
