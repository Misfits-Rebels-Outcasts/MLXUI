import Foundation
import Testing
@testable import MLXUIKit

/// The Prompt Injection Guard card and its pinned download (`Horizon-Labs/prompt-injection-guard-small` @ e06f962).
@MainActor
struct InjectionGuardCatalogTests {
    private func catalog() throws -> BrowserData {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(
            BrowserData.self, from: Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json")))
    }

    private func entry() throws -> ModelEntry {
        try #require(catalog().domains.flatMap(\.allModels).first { $0.hfModelId == InjectionGuardCheckpoint.repository })
    }

    @Test func entryFactsMatchTheRepo() throws {
        let e = try entry()
        #expect(e.id == "Horizon-Labs--prompt-injection-guard-small")
        #expect(e.displayName == InjectionGuardCheckpoint.display)
        #expect(e.family == InjectionGuardCheckpoint.family)
        #expect(e.modelType == .decision)
        #expect(e.source == .mlx)
        #expect(e.paramSize == "0.14B")
        #expect(e.contextWindow == 8_192)
        #expect(e.downloadSizeGB == 0.6)
        #expect(e.architecture == "ModernBertForSequenceClassification")
        #expect(DataNormalizer.normalizeLicense(e.license) == "Apache 2.0")
        #expect(e.speedTokensPerSec == nil && e.benchmarks == nil, "nothing invented for a one-pass classifier")
        #expect(e.languages?.contains("German") == true && e.languages?.contains("French") == true)
        #expect(e.variants?.count == 1)
        #expect(e.variants?.first?.quantization == "fp32")
        #expect(e.variants?.first?.qualityPercent == 100)
        #expect(e.variants?.first?.ramGB == e.ramGB)
    }

    @Test func aboutTextStatesTheLimits() throws {
        let e = try entry()
        let about = try #require(e.description)
        #expect(about.contains("not a guarantee"))
        #expect(about.contains("misses"))
        #expect(about.contains("tool documentation"))
        #expect(about.contains("does not read a question"))
        #expect(about.contains("MIT"), "the base model's licence is named")
        for claim in ["chat with", "tool calling", "blocks all", "guarantees"] {
            #expect(!about.lowercased().contains(claim), "\(claim)")
        }
    }

    @Test func onlyThePinnedFilesDownload() throws {
        let pins = try #require(ModelFileSelector.pinnedComponents(for: InjectionGuardCheckpoint.repository))
        #expect(pins.map(\.path).sorted() == ["config.json", "model.safetensors", "special_tokens_map.json",
                                              "tokenizer.json", "tokenizer_config.json"])
        #expect(pins.allSatisfy { $0.revision == InjectionGuardCheckpoint.revision && $0.sha256.count == 64 })
        #expect(pins.reduce(0) { $0 + $1.bytes } == 597_020_594)
        #expect(try abs(entry().downloadSizeGB * 1e9 - 597_020_594) < 0.005e9)
    }
}
