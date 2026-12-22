import Foundation
import MLXLMCommon
import Testing
@testable import MLXUIKit

@Suite(.enabled(if: ModelSmoke.enabled(VoxCPM2Checkpoint.repository)))
@MainActor
struct VoxCPM2SmokeTests {
    private let row = "VoxCPM2"
    private let english = "Élodie and Jürgen will meet in Strasbourg on December ninth, at a quarter past three."
    private let examples = [
        (code: "de", text: "Jürgen fährt am 9. Dezember um 15 Uhr nach Köln. Die Fahrkarte kostet 23 Euro."),
        (code: "fr", text: "Élodie rejoint François à Lyon le 9 décembre à 15 heures. Le billet coûte 23 euros."),
    ]

    @Test func installRunWorkflowAndHomeChat() async throws {
        let entry = try ModelSmoke.catalogEntry(VoxCPM2Checkpoint.repository)
        let dir = try await ModelSmoke.checkpoint(for: entry.hfModelId)
        let files = VoxCPM2Checkpoint.components
        try ModelFileSelector.validatePinnedLayout(files, in: dir)
        ModelSmoke.check(row, "complete-pinned-payload", true, "\(files.count) files")
        if ModelSmoke.weights == nil {
            let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
            ModelSmoke.check(row, "install-marker-and-no-demo-audio",
                             names.contains(".installed") && !names.contains { $0.hasSuffix(".wav") })
        }

        let out = try #require(ModelSmoke.out)
        let start = ContinuousClock.now
        let run = TTSRunModel()
        let probe = MLXAudioTTSSDK().makeStage(for: entry, config: .default, directory: dir)
        let stage = LeasingStage(model: entry, config: .default, probe: probe, perRun: true)
        let audio = try await ModelSmoke.measure("Run UI: English cold load") {
            run.synthesize(text: english, stage: stage)
            while run.isRunning { try await Task.sleep(for: .milliseconds(50)) }
            return try #require(run.buffer, "\(run.errorText ?? "No synthesized audio")")
        }
        ModelSmoke.info(row, "VoxCPM2-English-elapsed", "\(start.duration(to: .now))")
        checkAudio(audio, name: "run-english", text: english)
        let artifact = try ModelSmoke.artifact(row, "english.wav", data: AudioWriter.wavData(audio),
                                               judge: "Check pacing and the pronunciation of Élodie, Jürgen, Strasbourg, and the date.")
        let decoded = try AudioFileReader.read(artifact)
        ModelSmoke.check(row, "run-english-export", decoded.sampleRate == 48_000 && decoded.samples.count == audio.samples.count)

        let workspace = FlowWorkspace(root: out.appendingPathComponent("flows"))
        try workspace.prepare(flowID: row, sourceDir: nil, bundledAssets: [])
        let flowDir = workspace.directory(for: row)
        let kokoro = try ModelSmoke.catalogEntry("mlx-community/Kokoro-82M-bf16")
        let textFile = flowDir.appendingPathComponent("source.txt")
        let translatorID = "mlx-community/translategemma-4b-it-4bit"
        let translator = try ModelSmoke.catalogEntry(translatorID)
        let translatorDir = ModelSmoke.mayInstall ? try await ModelSmoke.checkpoint(for: translatorID) : nil
        let catalog = translatorDir == nil ? [entry] : [entry, translator]
        let executor = Self.executor(entry: entry, directory: dir, workspace: workspace, flowID: row,
                                     blobs: out.appendingPathComponent("blobs"), catalog: catalog, translatorDir: translatorDir)
        let cached = CachingExecutor(inner: executor, store: FlowCacheStore(root: out.appendingPathComponent("cache")),
                                     cacheTier: "real", catalog: catalog, runSeed: 7, workspace: workspace, flowID: row)

        for example in examples {
            let translation = translatorDir == nil ? "" : "2. Translate TranslateGemma 4B; to=\(example.code)\n"
            let speakRow = translatorDir == nil ? 2 : 3
            try (translatorDir == nil ? example.text : english).write(to: textFile, atomically: true, encoding: .utf8)
            let flow = try CatParser.parse("""
                mlxflow 0.8
                1. Read Text source.txt
                \(translation)\(speakRow). Speak \(VoxCPM2CatalogTests.display)
                \(speakRow + 1). Save Audio \(example.code).wav
                """)
            let firstRun = try await FlowInterpreter.run(flow, executor: cached)
            let failures = firstRun.filter { $0.kind == .rowFailed }
            ModelSmoke.check(row, "workflow-\(example.code)-rows", failures.isEmpty,
                             failures.map { $0.error ?? $0.message ?? $0.path }.joined(separator: " / "))
            let spoken = translatorDir == nil ? example.text : try #require(
                firstRun.first { $0.path == "2" && $0.kind == .rowCompleted }?.output?.items.first?.value
            )
            let file = flowDir.appendingPathComponent("\(example.code).wav")
            let first = try Data(contentsOf: file)
            let repeatRun = try await FlowInterpreter.run(flow, executor: cached)
            let second = try Data(contentsOf: file)
            ModelSmoke.check(row, "workflow-\(example.code)-cache",
                             repeatRun.contains { $0.kind == .cacheHit && $0.path == String(speakRow) }
                                && second == first)
            checkAudio(try AudioFileReader.read(file), name: "workflow-\(example.code)", text: spoken)
            try ModelSmoke.artifact(row, "workflow-\(example.code).txt", text: spoken,
                                    judge: "Compare the narration with this text.")
            try ModelSmoke.artifact(row, "workflow-\(example.code).wav", copying: file,
                                    judge: "Check the translated narration for natural pacing and complete pronunciation.")
        }
        if let translatorDir {
            _ = await ModelContainerPool.shared.evict(directory: translatorDir)
        } else {
            ModelSmoke.info(row, "live-translation", "Skipped with external weights; used fixed translated text.")
        }

        let assets = ChatAssetStore(conversationID: UUID(), in: out.appendingPathComponent("chat"))
        let spec = try #require(ModelToolSpec.spec(named: "speak"))
        let ids: Set<String> = [kokoro.id, entry.id]
        let runtime = ModelToolRuntime(catalog: [kokoro, entry], installedModelIDs: [], claimableModelIDs: ids,
                                       totalRAMGB: 19) { _, _ in
            fatalError("Cold Home Chat must wait for install approval")
        }
        let installed = ModelToolRuntime(catalog: [kokoro, entry], installedModelIDs: [entry.id], claimableModelIDs: ids,
                                         totalRAMGB: 19) { blobs, _ in
            Self.executor(entry: entry, directory: dir, workspace: workspace, flowID: "VoxCPM2",
                          blobs: blobs, catalog: [entry])
        }
        let first = try assets.addText(examples[0].text, name: "German")
        let declined = await ModelToolHost.$current.withValue(ModelToolHost(assets: assets)) {
            await ModelToolRunner(spec: spec, runtime: runtime).run(arguments: ["asset": .string(first.handle)])
        }
        ModelSmoke.check(row, "chat-install-declined", declined.hasPrefix(ModelToolHost.declineSentencePrefix), declined)
        for example in examples {
            let input = try assets.addText(example.text, name: example.code)
            let host = ModelToolHost(assets: assets, installRequest: { need in
                need.modelID == kokoro.id && need.alternatives.contains { $0.id == entry.id }
            }, refreshRuntime: { installed })
            let result = await ModelToolHost.$current.withValue(host) {
                await ModelToolRunner(spec: spec, runtime: runtime).run(arguments: [
                    "asset": .string(input.handle), "voice": .string("af_heart"),
                ])
            }
            let record = try #require(assets.allRecords.last)
            ModelSmoke.check(row, "chat-\(example.code)-model-and-input",
                             record.kind == "audio" && record.provenance.model == VoxCPM2CatalogTests.display
                                && record.provenance.inputs == [input.handle], result)
            let file = assets.url(for: record)
            checkAudio(try AudioFileReader.read(file), name: "chat-\(example.code)", text: example.text)
            try ModelSmoke.artifact(row, "chat-\(example.code).wav", copying: file,
                                    judge: "Compare against the input. Check names, accented letters, dates and numbers.")
        }

        let passage = [english, examples[0].text, examples[1].text].joined(separator: " ")
        let long = Array(repeating: passage, count: 10).joined(separator: " ")
        let result = try await ModelSmoke.measure("Long narration (~400 words)") {
            try await MLXErrorGuard.guardedRun { try await stage.run(.text(long)) { _ in } }
        }
        guard case .audio(let longAudio) = result else { Issue.record("Expected narration audio"); return }
        checkAudio(longAudio, name: "long-run", text: long)
        try ModelSmoke.artifact(row, "long.wav", data: AudioWriter.wavData(longAudio),
                                judge: "Check that narration reaches the final French sentence.")

        if ModelSmoke.mayInstall {
            let kokoroDir = try await ModelSmoke.checkpoint(for: kokoro.hfModelId)
            let probe = TTSStage(id: kokoro.id, name: kokoro.displayName) { text in
                try await KokoroEngine.synthesize(text, modelDirectory: kokoroDir)
            }
            let stage = LeasingStage(model: kokoro, config: .default, probe: probe, perRun: true)
            let start = ContinuousClock.now
            let result = try await ModelSmoke.measure("Kokoro baseline: English cold load") {
                try await MLXErrorGuard.guardedRun { try await stage.run(.text(english)) { _ in } }
            }
            ModelSmoke.info(row, "Kokoro-English-elapsed", "\(start.duration(to: .now))")
            guard case .audio(let baseline) = result else { Issue.record("Expected Kokoro audio"); return }
            ModelSmoke.check(row, "kokoro-baseline", !baseline.samples.isEmpty)
            try ModelSmoke.artifact(row, "kokoro-english.wav", data: AudioWriter.wavData(baseline),
                                    judge: "Compare the English narration with VoxCPM2 reading the same sentence.")
        }
    }

    private func checkAudio(_ audio: AudioBuffer, name: String, text: String) {
        let duration = Double(audio.samples.count) / 48_000
        let rms = sqrt(audio.samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(1, audio.samples.count)))
        let peak = audio.samples.reduce(Float.zero) { max($0, abs($1)) }
        ModelSmoke.check(row, "\(name)-48k-finite-non-silent", audio.sampleRate == 48_000
                         && audio.samples.allSatisfy(\.isFinite) && rms > 0.01 && peak < 1,
                         "\(audio.sampleRate) Hz, \(duration) s, RMS \(rms), peak \(peak)")
        ModelSmoke.check(row, "\(name)-duration", (0.04...0.25).contains(duration / Double(text.count)), "\(duration) s")
    }

    nonisolated private static func executor(entry: ModelEntry, directory: URL, workspace: FlowWorkspace,
                                            flowID: String, blobs: URL, catalog: [ModelEntry],
                                            translatorDir: URL? = nil) -> RealExecutor {
        RealExecutor(workspace: workspace, flowID: flowID, blobDirectory: blobs, makeModelStage: { model, config in
            if model.id == entry.id {
                return MLXAudioTTSSDK().makeStage(for: model, config: config, directory: directory)
            }
            if model.runnerKind == .translate, let translatorDir,
               let source = config.sourceLanguage, let target = config.targetLanguage {
                return TranslateGemmaStage(modelDirectory: translatorDir, id: model.id, name: model.displayName,
                                           sourceCode: source, targetCode: target)
            }
            throw StageError.unsupportedModel(id: model.id, kind: model.runnerKind)
        }, installedModelIDs: Set(catalog.map(\.id)), catalog: catalog)
    }
}
