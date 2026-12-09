import Testing
import Foundation
@testable import MLXUIKit

/// FX-6 (SH-F43): a Kokoro voice of another language would make mlx-audio-swift download that language's speech files from
/// huggingface.co the first time it is used. `KokoroEngine.synthesize` refuses such a voice by name before anything else, and the
/// Run screen lists only English voices. No model loads, nothing touches the package's cache folder, and no request is made.
struct KokoroEnglishVoicesTests {

    private func emptyModelDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("fx6-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func sentence(_ voice: String) -> String {
        "The voice \"\(voice)\" isn't English: only English voices run in this app, because the other languages' speech files "
            + "would be downloaded when the row runs."
    }

    // MARK: - refusal(forVoice:)

    @Test(arguments: ["ef_dora", "ff_siwis", "hf_alpha", "if_sara", "jf_alpha", "pf_dora", "zf_xiaobei"])
    func aVoiceOfAnotherLanguageIsRefusedByName(voice: String) {
        #expect(KokoroEngine.refusal(forVoice: voice) == sentence(voice))
    }

    @Test(arguments: ["af_heart", "af_bella", "am_adam", "bf_emma", "bm_george"])
    func anEnglishVoiceIsNotRefused(voice: String) {
        #expect(KokoroEngine.refusal(forVoice: voice) == nil)
    }

    /// The package maps only the lower-case first letters; a voice it maps to nothing has no language, so it downloads nothing
    /// and stays allowed (the model then fails on a voice file it doesn't have).
    @Test(arguments: ["xx_test", "Af_heart", "Ff_siwis", "", "_x", "9"])
    func aVoiceWithNoMappedFirstLetterIsNotRefused(voice: String) {
        #expect(KokoroEngine.refusal(forVoice: voice) == nil)
    }

    // MARK: - the order inside synthesize

    @Test func synthesizeRefusesAFrenchVoiceBeforeLookingForTheInstalledFiles() async throws {
        let directory = try emptyModelDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        do {
            _ = try await KokoroEngine.synthesize("Bonjour", voice: "ff_siwis", modelDirectory: directory)
            Issue.record("expected a refusal")
        } catch {
            #expect(String(describing: error) == sentence("ff_siwis"), "\(error)")
            #expect((error as? KokoroG2PCache.G2PError) == nil)
        }
    }

    @Test func synthesizeStillReachesTheInstallCheckForAnEnglishVoice() async throws {
        let directory = try emptyModelDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        for voice in ["af_heart", "xx_test"] {
            do {
                _ = try await KokoroEngine.synthesize("Guten Tag", voice: voice, modelDirectory: directory)
                Issue.record("expected the install check to fail for \(voice)")
            } catch let error as KokoroG2PCache.G2PError {
                #expect(error == .notInstalled, "\(voice)")
            }
        }
    }

    // MARK: - the Run screen's list

    @Test func theFilterKeepsEnglishVoicesAndDropsTheRest() {
        let names = ["af_heart", "bm_george", "ef_dora", "ff_siwis", "jf_alpha", "zf_xiaobei", "am_adam"]
        #expect(KokoroEngine.englishVoices(names) == ["af_heart", "bm_george", "am_adam"])
        #expect(KokoroEngine.englishVoices([]) == [])
        #expect(KokoroEngine.englishVoices(["ef_dora"]) == [])
    }

    @Test func theListingHelperAndTheFilterTogetherGiveSortedEnglishVoices() {
        let files = ["jf_alpha.safetensors", "bm_george.safetensors", "af_heart.safetensors", "ff_siwis.safetensors", "README.md"]
        #expect(KokoroEngine.englishVoices(KokoroEngine.voiceNames(inDirectoryContents: files)) == ["af_heart", "bm_george"])
    }

    @Test func theCuratedManifestsFiveVoicesAllPassAndTheDefaultIsAmongThem() throws {
        let manifest = try #require(CuratedManifest.installedManifests().first { $0.display == "Kokoro 82M" })
        let listed = try #require(manifest.settings["voice"]?.values)
        #expect(listed.count == 5)
        #expect(KokoroEngine.englishVoices(listed) == listed)
        #expect(listed.contains(KokoroEngine.defaultVoice))
        #expect(KokoroEngine.refusal(forVoice: KokoroEngine.defaultVoice) == nil)
    }

    // MARK: - what a flow row does with such a voice today

    private func executor() -> RealExecutor {
        RealExecutor(
            workspace: FlowWorkspace(root: FileManager.default.temporaryDirectory),
            flowID: "fx6",
            blobDirectory: FileManager.default.temporaryDirectory,
            makeModelStage: { _, _ in throw FlowError.stageFailure(row: "fx6", message: "no model is loaded here") },
            installedModelIDs: [],
            catalog: [])
    }

    /// Pinned as it is: the check and the row's setting reader accept a voice the manifest's list doesn't name, so the refusal
    /// comes only when the row runs (`synthesize`), by name.
    @Test func aFlowRowNamingAFrenchVoiceChecksAndReadsLikeAnyOtherAndIsRefusedWhenItRuns() throws {
        func codes(_ voice: String) throws -> [String] {
            let source = "mlxflow 0.8\n1. Template \"Bonjour\"\n2. Speak   Kokoro 82M   voice=\(voice)\n"
            return FlowValidator.checkFlow(try CatParser.parseForValidation(source),
                                           registry: CuratedManifest.installedFlowRegistry()).map(\.code)
        }
        #expect(try codes("ff_siwis") == codes("af_heart"))
        let desc = try #require(TaskCatalog.get("Speak"))
        let config = try executor().stageConfig(for: desc, row: Row(task: "Speak", model: "Kokoro 82M", settings: "voice=ff_siwis"))
        #expect(config.voice == "ff_siwis")
    }
}
