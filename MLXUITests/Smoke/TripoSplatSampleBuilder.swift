import AppKit
import Foundation
import ImageIO
import SceneKit
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

// TS-S1: builds the candidates for the bundled TripoSplat sample. Opt-in, real weights, unsandboxed host.
// Phase `generate` makes three 1024 x 1024 candidates with FLUX.2 Klein 4B; phase `reconstruct` runs TripoSplat
// (seed 42) on each, keeps the first 65,536 records, and renders orbit snapshots of the full and reduced splats.
//   TEST_RUNNER_TS_SAMPLE_PHASE=generate|reconstruct  TEST_RUNNER_TS_SAMPLE_OUT=<dir>
//   TEST_RUNNER_TS_KLEIN_DIR=<Klein checkpoint>  TEST_RUNNER_TS_PAYLOAD_DIR=<TripoSplat payload>
enum TripoSplatSampleBuilder {
    nonisolated static let env = ProcessInfo.processInfo.environment
    nonisolated static let phase = env["TS_SAMPLE_PHASE"] ?? ""
    nonisolated static let out = env["TS_SAMPLE_OUT"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    nonisolated static let enabled = out != nil && !phase.isEmpty
    nonisolated static let keptRecords = 65_536

    nonisolated static let candidates: [(name: String, prompt: String, seed: UInt64)] = [
        ("mug", "a hand-painted ceramic coffee mug with a colourful floral pattern in red, blue and yellow, a single object centred on a plain light grey background, soft studio light, product photo", 11),
        ("car", "a wooden toy car with a red body, a blue roof and yellow wheels, a single object centred on a plain light grey background, soft studio light, product photo", 22),
        ("succulent", "a green succulent plant with a pink-tipped leaves in a small terracotta pot with a white painted stripe, a single object centred on a plain light grey background, soft studio light, product photo", 33),
    ]

    static func png(_ image: CGImage, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { throw CocoaError(.fileWriteUnknown) }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
    }

    @MainActor static func orbit(_ data: Data, prefix: String, in dir: URL) throws {
        for (index, degrees) in [0.0, 120, 240].enumerated() {
            let view = SCNView(frame: NSRect(x: 0, y: 0, width: 640, height: 480))
            view.backgroundColor = .black
            let scene = TripoSplatPreview.scene(data)
            if let node = scene.rootNode.childNodes.first(where: { $0.geometry != nil }) {
                node.transform = SCNMatrix4Rotate(node.transform, CGFloat(degrees * .pi / 180), 0, 1, 0)
            }
            view.scene = scene
            guard let tiff = view.snapshot().tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
                  let bytes = rep.representation(using: .png, properties: [:]) else { continue }
            try bytes.write(to: dir.appendingPathComponent("\(prefix)-orbit-\(index).png"))
        }
    }
}

@Suite(.enabled(if: TripoSplatSampleBuilder.enabled), .serialized)
@MainActor
struct TripoSplatSampleBuilderTests {
    @Test func generate() async throws {
        guard TripoSplatSampleBuilder.phase == "generate" else { return }
        let out = try #require(TripoSplatSampleBuilder.out)
        let klein = URL(fileURLWithPath: try #require(TripoSplatSampleBuilder.env["TS_KLEIN_DIR"]))
        var log: [String] = []
        for candidate in TripoSplatSampleBuilder.candidates {
            let settings = Flux2KleinRunSettings(width: 1024, height: 1024, steps: 4, seed: candidate.seed, quantize: 8)
            let stage = Flux2KleinStage(id: "flux2klein.sample", name: "FLUX.2 Klein 4B", settings: settings) { observer in
                Flux2KleinEngine(stages: Flux2KleinInstalledStages(modelDirectory: klein), observer: observer)
            }
            let started = Date()
            let media = try await stage.run(.text(candidate.prompt)) { _ in }
            guard case .image(let image) = media else { Issue.record("not an image"); continue }
            try TripoSplatSampleBuilder.png(image.cgImage, to: out.appendingPathComponent("inputs/\(candidate.name).png"))
            log.append("\(candidate.name)\tseed \(candidate.seed)\t\(Int(Date().timeIntervalSince(started))) s\t\(candidate.prompt)")
            print("GENERATED|\(candidate.name)|\(candidate.seed)")
        }
        try log.joined(separator: "\n").write(to: out.appendingPathComponent("generation.tsv"), atomically: true, encoding: .utf8)
    }

    /// Re-renders the orbit snapshots from the splats already on disk (after a preview change).
    @Test func render() async throws {
        guard TripoSplatSampleBuilder.phase == "render" else { return }
        let out = try #require(TripoSplatSampleBuilder.out)
        let dir = out.appendingPathComponent("splats", isDirectory: true)
        for candidate in TripoSplatSampleBuilder.candidates {
            for kind in ["full", "reduced"] {
                let data = try Data(contentsOf: dir.appendingPathComponent("\(candidate.name).\(kind).splat"))
                try TripoSplatSampleBuilder.orbit(data, prefix: "\(candidate.name)-\(kind)", in: dir)
            }
        }
    }

    /// Smoke row 159 without the window: the Run model on the bundled sample, the real engine, save and reopen.
    @Test func smokeRunOnTheSample() async throws {
        guard TripoSplatSampleBuilder.phase == "smoke" else { return }
        let out = try #require(TripoSplatSampleBuilder.out)
        let payload = URL(fileURLWithPath: try #require(TripoSplatSampleBuilder.env["TS_PAYLOAD_DIR"]))
        let samples = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI/Resources/Samples")
        let model = TripoSplatRunModel()
        model.useSample(imageURL: samples.appendingPathComponent("TripoSplatSample.png"),
                        splatURL: samples.appendingPathComponent("TripoSplatSample.splat"))
        let example = try #require(model.result)
        func line(_ name: String, _ ok: Bool, _ detail: String = "") { print("SMOKE|159|\(name)|\(ok ? "PASS" : "FAIL")|\(detail)"); #expect(ok, Comment(rawValue: name)) }
        line("example-at-once", model.isExample && example.count == 65_536 * 32 && model.filename == "Sample: potted succulent" && model.errorText == nil)
        let stage = TripoSplatStage(directory: payload, seed: 42)
        let cancelled = try #require(model.start(stage: stage))
        try await Task.sleep(for: .seconds(20))
        model.cancel()
        await cancelled.value
        line("cancel-keeps-example", model.isExample && model.result == example && !model.running)
        let started = Date()
        let run = try #require(model.start(stage: stage))
        await run.value
        let seconds = Int(Date().timeIntervalSince(started))
        let made = try #require(model.result)
        line("real-result-replaces-example", !model.isExample && made.count == 262_144 * 32 && made != example && model.errorText == nil, "\(seconds) s, \(made.count / 32) records")
        let url = out.appendingPathComponent("smoke-saved.splat")
        try model.save(to: url)
        let reopened = try Data(contentsOf: url)
        line("saved-file-reopens", reopened == made && reopened.count.isMultiple(of: 32) && TripoSplatPreview.scene(reopened).rootNode.childNodes.contains { $0.geometry != nil }, "\(reopened.count) bytes")
    }

    @Test func reconstruct() async throws {
        guard TripoSplatSampleBuilder.phase == "reconstruct" else { return }
        let out = try #require(TripoSplatSampleBuilder.out)
        let payload = URL(fileURLWithPath: try #require(TripoSplatSampleBuilder.env["TS_PAYLOAD_DIR"]))
        let only = TripoSplatSampleBuilder.env["TS_ONLY"]
        var log: [String] = []
        for candidate in TripoSplatSampleBuilder.candidates where only == nil || only == candidate.name {
            let input = out.appendingPathComponent("inputs/\(candidate.name).png")
            let image = try TripoSplatImage.readImage(input)
            let stage = TripoSplatStage(directory: payload, seed: 42)
            let started = Date()
            let media = try await stage.run(.image(ImageMedia(cgImage: image))) { _ in }
            let seconds = Int(Date().timeIntervalSince(started))
            guard case .splat(let data) = media else { Issue.record("not a splat"); continue }
            let dir = out.appendingPathComponent("splats", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let reduced = Data(data.prefix(TripoSplatSampleBuilder.keptRecords * 32))
            try data.write(to: dir.appendingPathComponent("\(candidate.name).full.splat"))
            try reduced.write(to: dir.appendingPathComponent("\(candidate.name).reduced.splat"))
            try TripoSplatSampleBuilder.orbit(data, prefix: candidate.name + "-full", in: dir)
            try TripoSplatSampleBuilder.orbit(reduced, prefix: candidate.name + "-reduced", in: dir)
            log.append("\(candidate.name)\t\(seconds) s\t\(data.count / 32) records")
            print("RECONSTRUCTED|\(candidate.name)|\(seconds)")
            try log.joined(separator: "\n").write(to: out.appendingPathComponent("reconstruction-\(only ?? "all").tsv"), atomically: true, encoding: .utf8)
        }
    }
}
