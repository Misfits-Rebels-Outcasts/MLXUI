import Testing
import Foundation
@testable import MLXUIKit

/// MP2-1: the Parakeet TDT 0.6B v3 catalog entry. The module lands in MP2-3; until then this
/// pins the entry's facts (from the pinned HF files, RSI/notes/modelpack/hf/) and proves its
/// `family` string collides with none of the existing ASR family checks (readme T3).
@MainActor
struct ParakeetCatalogTests {

    private func parakeet() throws -> ModelEntry {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .deletingLastPathComponent()   // repo root
        let data = try Data(contentsOf: repoRoot.appendingPathComponent("MLXUI/Resources/browser.json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: data)
        let asr = try #require(catalog.domains.first { $0.id == "asr" })
        return try #require(asr.allModels.first { $0.hfModelId == "mlx-community/parakeet-tdt-0.6b-v3" })
    }

    @Test func entryFactsMatchThePinnedRepo() throws {
        let e = try parakeet()
        #expect(e.id == "mlx-community--parakeet-tdt-0.6b-v3")
        #expect(e.modelType == .asr)
        #expect(e.source == .mlx)
        #expect(e.license == "cc-by-4.0")
        #expect(e.downloadSizeGB == 2.51)
        // MP2-R-FIX-1 (owner rulings AF and AI, 2026-10-24): ramGB is the measured in-app peak (6.10 GiB = 6.55 GB), replacing
        // MP-0 G's download × 1.5 estimate (3.77) for this entry only; the description cites the measurement.
        #expect(e.ramGB == 6.6)
        #expect((e.description ?? "").contains("in-app peak 6.10 GiB (6.55 GB)"))
        #expect(e.languages?.count == 25)
    }

    @Test func isTheLastEntryInTheAsrLeaf() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: repoRoot.appendingPathComponent("MLXUI/Resources/browser.json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: data)
        let asr = try #require(catalog.domains.first { $0.id == "asr" })
        // MP3-1: Qwen3-ASR was appended after it (each phase appends last), so Parakeet was second to last.
        // MT-1 appended MOSS Transcribe after both.
        // Implementer's call, pending owner confirmation: the assertion follows the append, as the count guards do.
        // Cohere Transcribe 2 Nano was appended after those.
        #expect(asr.allModels.dropLast(3).last?.hfModelId == "mlx-community/parakeet-tdt-0.6b-v3")
    }

    @Test func familyCollidesWithNeitherWhisperNorVoxtral() throws {
        let e = try parakeet()
        let family = e.family.lowercased()
        #expect(!family.contains("whisper"))
        #expect(!family.contains("voxtral"))
        #expect(WhisperSDK().claim(e) == .no)
        #expect(MLXWhisperSDK().claim(e) == .no)
        #expect(VoxtralSDK().claim(e) == .no)
    }

    // MP2-2: display name (owner ruling L, 2026-10-24) and NVIDIA / CC-BY-4.0 attribution (MP-0 H).
    @Test func displayNameAndAttribution() throws {
        let e = try parakeet()
        #expect(e.displayName == "Parakeet TDT 0.6B v3")
        let description = e.description ?? ""
        #expect(description.contains("Original model by NVIDIA, licensed under"))
        #expect(description.contains("CC-BY-4.0"))
        #expect(description.contains("nvidia/parakeet-tdt-0.6b-v3"))
        #expect(description.contains("RAM figure is measured: in-app peak 6.10 GiB (6.55 GB), MLXUI-Direct, 588 s clip, 120 s chunks, 2026-10-24"))
        #expect(description.contains("Timestamps"))
    }

    // MP2-2-FIX-1 (owner ruling N, 2026-10-24): ASRStage returns `.text` only, so the card
    // doesn't promise timestamps in the app.
    @Test func cardDoesNotPromiseTimestampsInTheApp() throws {
        let e = try parakeet()
        #expect(!(e.summary ?? "").lowercased().contains("timestamp"))
        #expect((e.description ?? "").contains("MLXUI shows the transcript text."))
    }
}
