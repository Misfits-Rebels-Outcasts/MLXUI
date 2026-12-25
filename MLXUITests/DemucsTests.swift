import AVFoundation
import Foundation
import Testing
@testable import MLXUIKit

/// HTDemucs without its weights: cutting a song up and putting it together again, the files, the screen's model, and who claims it.
@MainActor
struct DemucsTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == DemucsCheckpoint.repository })
    }

    /// A stereo song with a different tone on each side.
    private func song(samples: Int, rate: Double = 44_100, channels: AVAudioChannelCount = 2) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("song-\(UUID().uuidString).wav")
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples)))
        buffer.frameLength = AVAudioFrameCount(samples)
        let data = try #require(buffer.floatChannelData)
        for c in 0 ..< Int(channels) { for n in 0 ..< samples { data[c][n] = Float(0.4 * sin(2 * Double.pi * Double(220 + 110 * c) * Double(n) / rate)) } }
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
        return url
    }

    private func samples(_ url: URL) throws -> [[Float]] {
        let file = try AVAudioFile(forReading: url)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let data = try #require(buffer.floatChannelData)
        return (0 ..< Int(file.processingFormat.channelCount)).map { Array(UnsafeBufferPointer(start: data[$0], count: Int(buffer.frameLength))) }
    }

    // MARK: Pieces

    @Test func thePiecesCoverTheSong() {
        let length = DemucsNetwork.length, step = DemucsEngine.step
        #expect(DemucsEngine.starts(samples: 10) == [0])
        #expect(DemucsEngine.starts(samples: length) == [0])
        #expect(DemucsEngine.starts(samples: length + 1) == [0, 1])
        #expect(DemucsEngine.starts(samples: length + step) == [0, step])
        #expect(DemucsEngine.starts(samples: length + step + 5) == [0, step, step + 5])
    }

    /// With a stand-in that calls 30% of everything singing, the two files must be 30% and 70% of the song, at every length.
    @Test(arguments: [20_000, DemucsNetwork.length, DemucsNetwork.length + 7, 900_001])
    func theTwoFilesAddUpToTheSong(count: Int) async throws {
        let url = try song(samples: count), tracks = DemucsTracks.temporary()
        defer { try? FileManager.default.removeItem(at: url); try? FileManager.default.removeItem(at: tracks.folder) }
        // An average of 0, so 30% of the evened-out song is 30% of the song.
        let level = DemucsEngine.Level(samples: try await DemucsEngine.measure(url).samples, mean: 0, spread: 0.3)
        #expect(level.samples == count)
        var pieces = 0
        try await DemucsEngine.split(url, level: level, into: tracks, progress: { _ in }) { piece in
            pieces += 1
            #expect(piece.count == DemucsNetwork.length * 2)
            return piece.map { $0 * 0.3 }
        }
        #expect(pieces == DemucsEngine.starts(samples: count).count)
        let original = try samples(url), vocals = try samples(tracks.vocals), rest = try samples(tracks.instrumental)
        #expect(vocals.map(\.count) == [count, count] && rest.map(\.count) == [count, count])
        for side in 0 ..< 2 {
            var worst: Float = 0
            for n in 0 ..< count { worst = max(worst, abs(vocals[side][n] - original[side][n] * 0.3), abs(rest[side][n] - original[side][n] * 0.7)) }
            #expect(worst < 1e-3, "side \(side): \(worst)")
        }
    }

    @Test func otherRatesAndOneChannelAreTaken() async throws {
        let url = try song(samples: 48_000, rate: 48_000, channels: 1)
        defer { try? FileManager.default.removeItem(at: url) }
        let level = try await DemucsEngine.measure(url)
        #expect(abs(level.samples - 44_100) < 100)
        #expect(abs(level.spread - 0.283) < 0.01 && abs(level.mean) < 0.01)
    }

    @Test func problemsAreSaidPlainly() async throws {
        let nowhere = URL(fileURLWithPath: "/nowhere")
        await #expect(throws: DemucsError.notInstalled) {
            try await DemucsEngine.split(nowhere, into: .temporary(), modelDirectory: nowhere)
        }
        let text = FileManager.default.temporaryDirectory.appendingPathComponent("notes-\(UUID().uuidString).txt")
        try Data("Hello".utf8).write(to: text)
        defer { try? FileManager.default.removeItem(at: text) }
        await #expect(throws: DemucsError.self) { _ = try await DemucsEngine.measure(text) }
        #expect(DemucsError.tooLong(minutes: 45).errorDescription == "This recording is 45 minutes long. The limit is 30 minutes.")
    }

    @Test func aFailedRunLeavesNoFiles() async throws {
        let folder = Folder()
        let stage = DemucsStage(modelID: "x") { _, tracks, _ in
            try FileManager.default.createDirectory(at: tracks.folder, withIntermediateDirectories: true)
            folder.url = tracks.folder
            throw DemucsError.noAudio
        }
        await #expect(throws: DemucsError.noAudio) { try await stage.run(.text("/song.wav")) { _ in } }
        #expect(!FileManager.default.fileExists(atPath: try #require(folder.url).path))
    }

    private final class Folder: @unchecked Sendable { var url: URL? }

    // MARK: Screen

    @Test func splitListenAndLeave() async throws {
        let url = try song(samples: 4_410)
        defer { try? FileManager.default.removeItem(at: url) }
        let stage = DemucsStage(modelID: "x") { song, tracks, progress in
            try FileManager.default.createDirectory(at: tracks.folder, withIntermediateDirectories: true)
            for file in [tracks.vocals, tracks.instrumental] { try FileManager.default.copyItem(at: song, to: file) }
            progress(1)
        }
        let model = DemucsRunModel()
        #expect(model.start(stage: stage) == nil, "no song yet")
        model.choose(url)
        #expect(model.file(.song) == url && model.file(.vocals) == nil)
        await model.start(stage: stage)?.value
        let tracks = try #require(model.tracks, "\(model.errorText ?? "")")
        #expect(!model.isRunning && model.file(.instrumental) == tracks.instrumental)
        #expect(model.savedName(.vocals) == url.deletingPathExtension().lastPathComponent + " vocals")
        model.close()
        #expect(model.song == nil && model.tracks == nil && !FileManager.default.fileExists(atPath: tracks.folder.path))
    }

    // MARK: The `Isolate Vocals` row

    private func executor(_ base: URL, _ folder: Folder = Folder(), model: String = DemucsCheckpoint.repository) throws -> RealExecutor {
        let entry = try #require(try catalog().first { $0.hfModelId == model })
        return RealExecutor(workspace: FlowWorkspace(root: base.appendingPathComponent("flows")), flowID: "song",
                            blobDirectory: base.appendingPathComponent("blobs"), makeModelStage: { _, _ in
            DemucsStage(modelID: "x") { song, tracks, _ in
                folder.url = tracks.folder
                try FileManager.default.createDirectory(at: tracks.folder, withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: song, to: tracks.vocals)
                try Data("the music".utf8).write(to: tracks.instrumental)
            }
        }, installedModelIDs: [entry.id], catalog: [entry])
    }

    private func audio(_ url: URL) -> Asset { Asset(items: [Item(kind: .audio, value: nil, path: url, sourceText: nil)]) }

    @Test func theRowGivesOnlyTheSingingInStereo() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("isolate-\(UUID().uuidString)")
        let url = try song(samples: 4_410), folder = Folder()
        defer { try? FileManager.default.removeItem(at: url); try? FileManager.default.removeItem(at: base) }
        let row = Row(task: "Isolate Vocals", model: DemucsCheckpoint.display, settings: nil)
        let output = try await executor(base, folder).execute(path: "2", row: row, inputs: [audio(url)])
        #expect(output.items.count == 1 && output.items.first?.kind == .audio)
        let vocals = try #require(output.items.first?.path)
        #expect(vocals.path.hasPrefix(base.appendingPathComponent("blobs").path))
        #expect(try samples(vocals) == samples(url), "both sides, untouched")
        #expect(!FileManager.default.fileExists(atPath: try #require(folder.url).path), "the music is thrown away")
    }

    @Test func theRowSaysWhatItCannotDo() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("isolate-\(UUID().uuidString)")
        let url = try song(samples: 4_410)
        defer { try? FileManager.default.removeItem(at: url); try? FileManager.default.removeItem(at: base) }
        let words = Asset(items: [Item(kind: .text, value: "la la", path: nil, sourceText: nil)])
        func refusal(_ settings: String?, _ inputs: [Asset]) async throws -> String {
            do {
                _ = try await executor(base).execute(path: "2", row: Row(task: "Isolate Vocals", model: DemucsCheckpoint.display, settings: settings), inputs: inputs)
                return ""
            } catch { return "\(error)" }
        }
        #expect(try await refusal("stem=drums", [audio(url)]).contains("Isolate Vocals doesn't take settings"))
        #expect(try await refusal("stem=drums", [audio(url)]).contains("`stem=`"))
        #expect(try await !refusal(nil, [words]).isEmpty)
        #expect(try await !refusal(nil, [audio(url), audio(url)]).isEmpty)
        #expect(try await !refusal(nil, []).isEmpty)
        // Pinned by hand in a `.cat`: it is the same kind of model, but its stage takes something else.
        do {
            _ = try await executor(base, model: "mlx-community/sam-audio-base")
                .execute(path: "2", row: Row(task: "Isolate Vocals", model: "mlx-community/sam-audio-base", settings: nil), inputs: [audio(url)])
            Issue.record("SAM-Audio ran")
        } catch { #expect("\(error)".contains("can't isolate vocals; use HTDemucs v4 Vocals"), "\(error)") }
    }

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Isolate Vocals"))
        #expect(task.accepts == .single(.audio) && task.gives == .single(.audio) && task.refName == IsolateVocalsRow.refName)
        #expect(TaskFamilies.family(of: "Isolate Vocals") == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Isolate Vocals"), "\(task)")
            if task == "Isolate Vocals" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Isolate Vocals", catalog: catalog, claimableModelIDs: ids) == DemucsCheckpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(DemucsCheckpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "htdemucs-vocals.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Isolate Vocals"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Audio   song.mp3\n2. Isolate Vocals   HTDemucs v4 Vocals\n3. Save Audio   vocals.wav\n")
        #expect(doc.rows.map(\.task) == ["Read Audio", "Isolate Vocals", "Save Audio"] && doc.rows[1].model == DemucsCheckpoint.display)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == DemucsCheckpoint.family && entry.displayName == DemucsCheckpoint.display)
        #expect(entry.runnerKind == .separate && entry.license == "mit")
        #expect(abs(Double(DemucsCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == [DemucsCheckpoint.weights])
        #expect(EngineCache.shared.footprint(of: entry) == DemucsCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(DemucsCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "demucs")
        for other in try catalog() where other.hfModelId != DemucsCheckpoint.repository {
            #expect(DemucsSDK().claim(other) == .no, "\(other.displayName)")
        }
    }
}
