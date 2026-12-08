import AppKit
import ImageIO
import MLXLMCommon
import Testing
@testable import MLXUI

@Suite(.enabled(if: ModelSmoke.enabled(Qwen35VisionTests.hfID)))
@MainActor
struct Qwen35VisionSmokeTests {
    private let row = "Qwen35Vision"
    private let colorQuestion = "What color is the circle? Answer with one word."
    private let shapeQuestion = "What shape is centered in the image? Answer with one word."
    private let screenshotQuestion = "Does this screenshot show a settings page or a photo gallery? Reply with settings or gallery."
    private let screenshotReadingQuestion = "What word appears below Settings? Reply with the word only."

    @Test func installRunWorkflowAndAttachedImageTool() async throws {
        let entry = try ModelSmoke.catalogEntry(Qwen35VisionTests.hfID)
        let directory = try await ModelSmoke.checkpoint(for: entry.hfModelId)
        let files = try #require(ModelFileSelector.pinnedComponents(for: entry.hfModelId))
        try ModelFileSelector.validatePinnedLayout(files, in: directory)
        ModelSmoke.check(row, "pinned-install", true, "\(files.count) files")
        let base = try #require(ModelSmoke.out)
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        try workspace.prepare(flowID: row, sourceDir: nil, bundledAssets: [])
        let flowDir = workspace.directory(for: row)
        let executor = Self.executor(entry: entry, directory: directory, workspace: workspace, flowID: row,
                                     blobs: base.appendingPathComponent("blobs"))
        // A 1024 × 1024 fixture exercises the existing image pixel limit.
        let shape = try fixture(screenshot: false)
        let screenshotURL = flowDir.appendingPathComponent("settings.png")
        try writePNG(fixture(screenshot: true), to: screenshotURL)
        let run = ImageQARunModel()
        let answer = try await ModelSmoke.measure("Run UI · 1 MP") {
            run.start(image: shape, stage: Self.stage(directory: directory, prompt: colorQuestion, maxTokens: 512))
            while run.isRunning { try await Task.sleep(for: .milliseconds(20)) }
            return try #require(run.answer, "\(run.errorText ?? "No answer")")
        }
        ModelSmoke.check(row, "run-color", answer.localizedCaseInsensitiveContains("red"), answer)
        let shapeAnswer = try await VLMEngine.generate(prompt: shapeQuestion, image: shape, modelDir: directory,
                                                       maxTokens: 512, sampling: Self.greedy)
        ModelSmoke.check(row, "run-shape", shapeAnswer.localizedCaseInsensitiveContains("circle"), shapeAnswer)

        let flow = try CatParser.parse("""
            mlxflow 0.8
            1. Read Image       settings.png
            2. Describe Image   \(Qwen35VisionTests.display); "\(screenshotQuestion)"
            3. Save Text        answer.txt
            """)
        _ = try await ModelSmoke.measure("Describe Image workflow") {
            try await FlowInterpreter.run(flow, executor: executor)
        }
        let saved = try String(contentsOf: flowDir.appendingPathComponent("answer.txt"), encoding: .utf8)
        ModelSmoke.check(row, "workflow-screenshot", saved.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "settings", saved)

        let assetStore = ChatAssetStore(conversationID: UUID(), in: base.appendingPathComponent("chats"))
        let attachment = try assetStore.importFile(screenshotURL, kind: "image")
        let spec = try #require(ModelToolSpec.all.first { $0.name == "describe_image" })
        let installed = Self.runtime(entry: entry, installed: true, directory: directory, workspace: workspace)
        let cold = Self.runtime(entry: entry, installed: false, directory: directory, workspace: workspace)
        let runner = ModelToolRunner(spec: spec, runtime: cold)
        let arguments: [String: JSONValue] = ["asset": .string(attachment.handle), "question": .string(screenshotQuestion)]
        let declined = await ModelToolHost.$current.withValue(ModelToolHost(assets: assetStore)) {
            await runner.run(arguments: arguments)
        }
        ModelSmoke.check(row, "chat-install-declined", declined.hasPrefix(ModelToolHost.declineSentencePrefix), declined)

        let host = ModelToolHost(assets: assetStore, installRequest: { need in
            need.modelID == entry.id && need.toolName == spec.name
        }, refreshRuntime: { installed })
        let result = try await ModelSmoke.measure("Home Chat attached screenshot") {
            await ModelToolHost.$current.withValue(host) { await runner.run(arguments: arguments) }
        }
        let record = try #require(assetStore.allRecords.last)
        let attachedAnswer = try String(contentsOf: assetStore.url(for: record), encoding: .utf8)
        ModelSmoke.check(row, "chat-model-and-answer",
                         record.provenance.model == Qwen35VisionTests.display
                             && record.provenance.inputs == [attachment.handle]
                             && attachedAnswer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "settings", result)
        try writePNG(shape, to: base.appendingPathComponent("shape.png"))
        try ModelSmoke.artifact(row, "settings.png", copying: screenshotURL, judge: "Compare this screenshot with the workflow and Home Chat answers.")
        try ModelSmoke.artifact(row, "answers.txt", text: "Color: \(answer)\nShape: \(shapeAnswer)\nWorkflow: \(saved)\nHome Chat: \(result)",
                                judge: "Check the color, shape and screenshot answers against the fixtures.")
        if ModelSmoke.mayInstall {
            try await compareWithLFM(directory: directory, screenshotURL: screenshotURL)
        }
    }

    private func compareWithLFM(directory: URL, screenshotURL: URL) async throws {
        let baselineID = "mlx-community/LFM2-VL-1.6B-4bit"
        let baseline = try await ModelSmoke.checkpoint(for: baselineID)
        let photoURL = ModelSmoke.repoRoot.appendingPathComponent("MLXUI/Resources/BasicGallery/10-DescribePhoto/10-DescribePhoto-photo.jpg")
        let photo = try #require(ImageLoader.decodedCGImage(from: Data(contentsOf: photoURL)))
        let screenshot = try #require(ImageLoader.decodedCGImage(from: Data(contentsOf: screenshotURL)))
        let cases = [
            (image: photo, question: "What animal is in the photo? Answer with one word."),
            (image: screenshot, question: screenshotQuestion),
            (image: screenshot, question: screenshotReadingQuestion),
        ]
        _ = await ModelContainerPool.vlm.evict(directory: directory)
        var results: [String] = []
        for (name, checkpoint) in [("Qwen3.5 0.8B Vision", directory), ("LFM2-VL 1.6B", baseline)] {
            for fixture in cases {
                let start = ContinuousClock.now
                let answer = try await ModelSmoke.measure("\(name) · \(fixture.question)") {
                    try await VLMEngine.generate(prompt: fixture.question, image: fixture.image, modelDir: checkpoint,
                                                 maxTokens: 64, sampling: Self.greedy)
                }
                let elapsed = start.duration(to: .now)
                results.append("\(name) · \(elapsed)\n\(fixture.question)\n\(answer)")
            }
            _ = await ModelContainerPool.vlm.evict(directory: checkpoint)
        }
        try ModelSmoke.artifact(row, "comparison-photo.jpg", copying: photoURL, judge: "Compare the two models' photo answers with this image.")
        try ModelSmoke.artifact(row, "comparison.txt", text: results.joined(separator: "\n\n"),
                                judge: "Compare the photo and screenshot answers and wall time for the two checkpoints.")
    }

    nonisolated private static let greedy = ChatGenerationSettings(temperature: 0)

    nonisolated private static func stage(directory: URL, prompt: String, maxTokens: Int) -> VLMStage {
        VLMStage(modelID: "mlx-community--Qwen3.5-0.8B-4bit", hfModelID: Qwen35VisionTests.hfID,
                 prompt: prompt, maxTokens: maxTokens, sampling: greedy, modelDirectory: directory)
    }

    nonisolated private static func executor(entry: ModelEntry, directory: URL, workspace: FlowWorkspace,
                                            flowID: String, blobs: URL) -> RealExecutor {
        RealExecutor(workspace: workspace, flowID: flowID, blobDirectory: blobs, makeModelStage: { model, config in
            guard model.hfModelId == entry.hfModelId else {
                throw StageError.unsupportedModel(id: model.id, kind: model.runnerKind)
            }
            return stage(directory: directory, prompt: config.prompt ?? VLMSDK.defaultPrompt, maxTokens: config.maxTokens)
        }, installedModelIDs: [entry.id], catalog: [entry])
    }

    private static func runtime(entry: ModelEntry, installed: Bool, directory: URL, workspace: FlowWorkspace) -> ModelToolRuntime {
        ModelToolRuntime(catalog: [entry], installedModelIDs: installed ? [entry.id] : [],
                         claimableModelIDs: [entry.id], totalRAMGB: 19) { blobs, _ in
            executor(entry: entry, directory: directory, workspace: workspace, flowID: "Qwen35Vision", blobs: blobs)
        }
    }

    private func fixture(screenshot: Bool) throws -> CGImage {
        let size = screenshot ? 512 : 1024
        let image = NSImage(size: NSSize(width: size, height: size), flipped: false) { rect in
            NSColor.white.setFill()
            NSBezierPath(rect: rect).fill()
            if screenshot {
                NSColor(calibratedWhite: 0.92, alpha: 1).setFill()
                NSBezierPath(rect: CGRect(x: 0, y: 370, width: 512, height: 142)).fill()
                let title: [NSAttributedString.Key: Any] = [.font: NSFont.boldSystemFont(ofSize: 50), .foregroundColor: NSColor.black]
                let option: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 60), .foregroundColor: NSColor.black]
                ("Settings" as NSString).draw(at: CGPoint(x: 52, y: 405), withAttributes: title)
                ("Display" as NSString).draw(at: CGPoint(x: 52, y: 270), withAttributes: option)
            } else {
                NSColor.red.setFill()
                NSBezierPath(ovalIn: rect.insetBy(dx: 260, dy: 260)).fill()
            }
            return true
        }
        let data = try #require(image.tiffRepresentation)
        return try #require(ImageLoader.decodedCGImage(from: data))
    }

    private func writePNG(_ image: CGImage, to url: URL) throws {
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))
    }
}
