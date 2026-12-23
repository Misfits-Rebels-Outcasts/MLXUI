import Testing
import Foundation
@testable import MLXUIKit

/// CF-2 (`RSI/DelegateClefBacklog.md`) — the `mlx-community/clef-flash-4bit` catalog entry and its
/// gap flag. No runner exists until CF-5b, so nothing may claim the entry yet: Clef shares
/// `RunnerKind.decision` + `source: .mlx` with Laya and CLM, and only their `family ==` guards keep
/// either SDK from loading Clef's weights through the wrong engine.
///
/// `@MainActor` for the same reason `CatFlowChatModuleTests` is: the bundled `BrowserData`
/// conformance to `Decodable` is main-actor isolated under this project's
/// `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`, so decoding it from a nonisolated test warns
/// (and is an error in Swift 6 language mode).
@MainActor
struct ClefCatalogTests {
    private func clefEntry() -> ModelEntry {
        makeEntry(
            id: "mlx-community--clef-flash-4bit", family: "Clef", displayName: "Clef Flash",
            modelType: .decision, source: .mlx, ramGB: 9.32, downloadSizeGB: 6.21,
            hfRepo: "mlx-community", hfModelId: "mlx-community/clef-flash-4bit",
            contextWindow: 8192)
    }

    private func layaEntry() -> ModelEntry {
        makeEntry(
            id: "aac6fef--laya-mlx", family: "Laya", displayName: "Laya 0.4B",
            modelType: .decision, source: .mlx, ramGB: 1.3, downloadSizeGB: 0.85,
            hfRepo: "aac6fef", hfModelId: "aac6fef/laya-mlx")
    }

    private func clmEntry() -> ModelEntry {
        makeEntry(
            id: "RealityCat--CLM-v0.1-8B-MLX-8bit", family: "CLM", displayName: "CLM 8B",
            modelType: .decision, source: .mlx, ramGB: 12.2, downloadSizeGB: 8.12,
            hfRepo: "RealityCat", hfModelId: "RealityCat/CLM-v0.1-8B-MLX-8bit")
    }

    // MARK: - Bundled-catalog helpers

    /// The shipped `browser.json`, decoded. `scripts/` and `catalog-audit/` are gitignored like
    /// `RSI/`, so the tests read the file the app bundles, by repo-relative path (the same
    /// convention `CatFlowChatModuleTests` uses).
    private func bundledBrowserData() throws -> BrowserData {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .deletingLastPathComponent()   // repo root
        let data = try Data(contentsOf: repoRoot.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data)
    }

    private func bundledCatalog() throws -> [ModelEntry] {
        try bundledBrowserData().domains.flatMap(\.allModels)
    }

    private func bundledClefEntry() throws -> ModelEntry {
        try #require(bundledCatalog().first { $0.hfModelId == "mlx-community/clef-flash-4bit" },
                     "the shipped browser.json has no Clef Flash entry")
    }

    /// Shape of `RoutingTests.clmCatalogEntryDecodes`, with the CF-1 numbers
    /// (`RSI/journal/2026-490` §0: 11 files = 6,213,884,601 B → 6.21 GB; × 1.5 → 9.32 GB;
    /// `total_parameters` 9,409,813,744 from `Cloudflare/clef-flash`'s index → 9.4).
    @Test func clefCatalogEntryDecodes() throws {
        let json = """
        {
            "id": "mlx-community--clef-flash-4bit",
            "family": "Clef",
            "displayName": "Clef Flash",
            "paramSize": "9B",
            "paramCountB": 9.4,
            "modelType": "decision",
            "source": "mlx",
            "format": "mlx-4bit",
            "platforms": ["macOS 13+"],
            "minMacOSVersion": "13.0",
            "hfRepo": "mlx-community",
            "hfModelId": "mlx-community/clef-flash-4bit",
            "ramGB": 9.32,
            "downloadSizeGB": 6.21,
            "contextWindow": 8192,
            "license": "apache-2.0",
            "variants": [
                {
                    "quantization": "4-bit",
                    "format": "mlx-4bit",
                    "ramGB": 9.32,
                    "downloadSizeGB": 6.21,
                    "qualityPercent": 90,
                    "hfModelId": "mlx-community/clef-flash-4bit",
                    "recommended": true
                }
            ]
        }
        """
        let entry = try JSONDecoder().decode(ModelEntry.self, from: Data(json.utf8))
        #expect(entry.modelType == .decision)
        #expect(entry.runnerKind == .decision)
        #expect(entry.source == .mlx)
        #expect(entry.family == "Clef")
        #expect(entry.paramCountB == 9.4)
        #expect(entry.ramGB == 9.32)
        #expect(entry.downloadSizeGB == 6.21)
        #expect(entry.contextWindow == 8192)
    }

    /// The entry really is in the bundled catalog's `decision` domain, after Laya and CLM.
    @Test func clefIsInTheBundledDecisionDomain() throws {
        let catalog = try bundledBrowserData()
        let decision = try #require(catalog.domains.first { $0.id == "decision" })
        let ids = decision.allModels.map(\.id)
        #expect(ids == ["aac6fef--laya-mlx", "RealityCat--CLM-v0.1-8B-MLX-8bit", "mlx-community--clef-flash-4bit",
                        "Horizon-Labs--prompt-injection-guard-small", "Crabster2000--pplx-decider-flash-v1.3-mlx-4bit"])
        let clef = try #require(decision.allModels.first { $0.family == "Clef" })
        #expect(clef.family == "Clef")
        #expect(clef.displayName == "Clef Flash")
        #expect(clef.hfModelId == "mlx-community/clef-flash-4bit")
        #expect(clef.modelType == .decision)
        #expect(clef.format == "mlx-4bit")
        // rule 12 provenance, all from `RSI/notes/clef/hf/` @ `b5adbe2c…` (journal 2026-490 §0):
        // the CF-4 file set is 6,213,884,601 B → 6.21 GB, and 1.5× gives 9.32 GB. `paramCountB`
        // comes from the base repo's index (`Cloudflare/clef-flash` @ `8b2e5fd1…`,
        // `metadata.total_parameters` 9,409,813,744).
        #expect(clef.paramCountB == 9.4)
        #expect(clef.ramGB == 9.32)
        #expect(clef.downloadSizeGB == 6.21)
        #expect(clef.license == "apache-2.0")
        #expect(clef.minMacOSVersion == "13.0")
        #expect(clef.platforms == ["macOS 13+"])
        let variant = try #require(clef.variants?.first)
        #expect(variant.recommended == true)
        #expect(variant.ramGB == 9.32)
        #expect(variant.downloadSizeGB == 6.21)
        #expect(variant.hfModelId == "mlx-community/clef-flash-4bit")
        // Owner ruling 2026-10-17 ("go with 98", `RSI/DelegateClefBacklog.md` §Status), replacing
        // CF-2's 90: the conversion's own sampled Decision Index puts this 4-bit card at 54.65
        // against 55.63 for bf16 on the same rows — 54.65 / 55.63 = 98.2 % → 98. The value is
        // informational: `qualityPercent` is declared, compared and hashed in `ModelEntry` and read
        // by no view, so this changes no behaviour.
        #expect(variant.qualityPercent == 98)
    }

    /// CF-3's done-when, as a test. `ModelDetailView` always prints `formattedDownloads()` — a "—"
    /// when `communityDownloads` is nil — and `ComparisonTableView` renders both Speed and Downloads
    /// as "—"; so every metadata field is pinned here, together with the three nulls the plan
    /// sanctions (speed, benchmarks, and `languages` per CF-A0 #4).
    @Test func clefEntryCarriesItsCuratedMetadataAndNoUnsanctionedDash() throws {
        let clef = try bundledClefEntry()
        // The fields the two views render, asserted before any `#require`, so a missing catalog
        // field reports every consequence at once instead of aborting on the first.
        #expect(clef.descriptionSource == "curated")
        #expect(clef.architecture == "Qwen3.5-9B backbone (4-bit, text path) + Clef joint schema head")
        #expect(clef.taskTags == ["text-classification"])
        // Presence and shape, never the live values: `scripts/regenerate_catalog.py:237,242–243`
        // rewrites `lastUpdated` / `communityDownloads` / `communityLikes` from the HF API on every
        // regeneration, so pinning them here would redden this suite for no product reason
        // (CF-3-FIX-1, Review CF-3 item 4). CF-3's values — 6039 / 29 / 2026-10-08, from
        // `RSI/notes/clef/hf/mlx-community_clef-flash-4bit/api-model.json` — are in journal `2026-492`.
        #expect((clef.communityDownloads ?? 0) > 0)   // else ModelDetailView and the comparison print "—"
        #expect(clef.communityLikes != nil)
        let dayFormatter = DateFormatter()
        dayFormatter.locale = Locale(identifier: "en_US_POSIX")
        dayFormatter.dateFormat = "yyyy-MM-dd"
        dayFormatter.isLenient = false
        #expect(dayFormatter.date(from: "not-a-date") == nil, "the yyyy-MM-dd check must have teeth")
        #expect(clef.lastUpdated.flatMap { dayFormatter.date(from: $0) } != nil,
                "lastUpdated must be a yyyy-MM-dd date, was \(clef.lastUpdated ?? "nil")")
        // Sanctioned nulls.
        #expect(clef.speedTokensPerSec == nil)     // prefill is not a generation rate (CF-3)
        #expect(clef.benchmarks == nil)            // the catalog has no quality table for it (CF-3)
        #expect(clef.languages == nil)             // neither card lists a language (CF-A0 #4)
        let summary = try #require(clef.summary)
        #expect(summary.contains("8,192-token context"))
        let description = try #require(clef.description)
        #expect(description.hasPrefix("# Clef Flash"))
        // CF-3-FIX-1 item 3: the summary must not lead with the joint claim — MLXUI asks one question
        // per call, so joint scoring is the model's design, not what a user of this app gets.
        let summaryLead = summary.split(separator: ".").first.map(String.init) ?? ""
        #expect(!summaryLead.lowercased().contains("joint"))
        #expect(summaryLead.contains("one question per call"))
        // CF-3's contract, verbatim, plus every content item it asks the description to carry.
        #expect(description.contains("It never generates text"))
        #expect(description.contains("8,192-token context"))
        #expect(description.contains("wording of the question"))
        #expect(description.contains("Cloudflare") && description.contains("Qwen"))
        #expect(description.contains("Laya 0.4B") && description.contains("CLM 8B"))
        // Gate F2: the card now advertises the cap and the peaks measured at it.
        #expect(description.contains("8.6 GB") && description.contains("15 GB"))   // the 16 GB floor
        #expect(description.contains("Text only in this version"))                  // gate A1
        #expect(description.contains("b5adbe2c"))                                   // Qwen3.8 T5
        // CF-3-FIX-1 items 1–3 (Review CF-3): the Decision Index run is the conversion's, the
        // unsourced language clause is gone, and the joint sentence carries MLXUI's scope.
        #expect(description.contains("The conversion's sampled Decision Index run"))
        #expect(!description.contains("Cloudflare's sampled"))
        #expect(!description.contains("benchmarks are English"))
        #expect(description.contains("asks it one question per call"))
    }

    /// The gap's whole purpose, and the reason CF-2 is safe before CF-8: Browse lists the card,
    /// but no flow row offers it. `TaskModels.derivedModels` filters on `ModelSupport`
    /// (`FlowKit/TaskModels.swift:386`), so this holds even for a model the registry claims —
    /// which Clef is not (`noModuleClaimsClef`), so it is doubly excluded today.
    /// **CF-7 — the window is closed.** CF-5b pinned the open state (Clef offered by the pools, no
    /// `DecisionEngine` claiming the family). With `ClefDecisionEngine`, `"Clef"` in
    /// `decisionEngineFamilies` and a `case "Clef":` in `runDecisionDecider`, the offer and the
    /// service are the same thing — Review CF-2 note 2 asked for this flip.
    @Test func clefIsOfferedByClassifyGateAndScoreAndServedByTheExecutorNow() throws {
        let catalog = try bundledCatalog()
        let claimable = Set(catalog.map(\.id))
        for task in ["Classify", "Gate", "Score"] {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
            #expect(pool.contains { $0.modelEntry?.hfModelId == "aac6fef/laya-mlx" },
                    "\(task)'s pool must be non-empty — otherwise this test proves nothing")
            #expect(pool.contains { $0.modelEntry?.id == "mlx-community--clef-flash-4bit" },
                    "\(task) must offer Clef Flash")
        }
        // The other half of the old window: the family is served now.
        #expect(RealExecutor.decisionEngineFamilies.contains("Clef"),
                "CF-7 adds the conformer; the window must be closed")
        let clef = try #require(catalog.first { $0.id == "mlx-community--clef-flash-4bit" })
        let row = Row(id: UUID(), task: "Classify", model: clef.displayName, settings: "x", tags: ["a", "b"])
        #expect(RealExecutor.decisionEngineBoundModel(for: row, catalog: catalog)?.id == clef.id,
                "a row naming Clef Flash must resolve to a served decider")
    }


    /// CF-5b removed CF-2's `ModelSupport` gap: the runner exists, so nothing excludes the entry.
    @Test func clefHasNoSupportGap() {
        #expect(ModelSupport.unsupportedReason(for: clefEntry()) == nil)
        #expect(ModelSupport.unsupportedReason(for: layaEntry()) == nil)
        #expect(ModelSupport.unsupportedReason(for: clmEntry()) == nil)
    }

    /// CF-5b: `ClefSDK` claims the entry by family, so the registry resolves it — while Laya's and
    /// CLM's own guards still refuse it (the family discriminant does the work, as it does for CLM).
    @Test func clefModuleClaimsClef() {
        #expect(LayaSDK().claim(clefEntry()) == .no)
        #expect(LayaUI().claim(clefEntry()) == .no)
        #expect(CLMSDK().claim(clefEntry()) == .no)
        #expect(CLMUI().claim(clefEntry()) == .no)
        #expect(ClefSDK().claim(clefEntry()) == .exact)
        #expect(ClefUI().claim(clefEntry()) == .exact)
        // …and it is not a grab-all: the other deciders keep their own entries.
        #expect(ClefSDK().claim(layaEntry()) == .no)
        #expect(ClefSDK().claim(clmEntry()) == .no)

        let registry = ModelRegistry()
        for module in installedModules {
            module.register(into: registry)
        }
        #expect(registry.bestModule(for: clefEntry())?.descriptor.id == "clef")
        #expect(registry.bestModule(for: layaEntry())?.descriptor.id == "laya")
        #expect(registry.bestModule(for: clmEntry())?.descriptor.id == "clm")
    }
}
