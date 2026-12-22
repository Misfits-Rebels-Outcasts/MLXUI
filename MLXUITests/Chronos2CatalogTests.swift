import Testing
import Foundation
@testable import MLXUIKit

/// CH-1 + CH-2 for GitHub issue #15: the Chronos-2 catalog entry, the new `forecast` kind, the pinned HF file list and
/// the download selection. Facts come from the official `amazon/chronos-2` repo at revision
/// `29ec3766d36d6f73f0696f85560a422f50e8498c` (HF API model/tree + the model card, fetched 2026-12-01; see
/// `Fixtures/Chronos2/repo-files-Chronos2.json`).
///
/// CH-1 added the `forecast` kind and the entry; CH-2 pins every fact the model page and Compare render, the About
/// text's contract, Trap 9 (what downloads) and Trap 10 (the licence-bearing repo, asserted exactly).
@MainActor
struct Chronos2CatalogTests {

    private static let hfID = "amazon/chronos-2"
    private static let cardID = "amazon--chronos-2"
    private static let revision = "29ec3766d36d6f73f0696f85560a422f50e8498c"

    private static var fixtureDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .appendingPathComponent("Fixtures/Chronos2")
    }

    private func catalog() throws -> BrowserData {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXUITests
            .deletingLastPathComponent()   // repo root
        let data = try Data(contentsOf: repoRoot.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data)
    }

    private func chronos() throws -> ModelEntry {
        let all = try catalog().domains.flatMap { $0.allModels }
        return try #require(all.first { $0.hfModelId == Self.hfID })
    }

    /// The pinned HF listing, as `{path, size}` pairs. The fixture is the authority for the file facts (Trap 9), and it
    /// also carries the exact repository id Trap 10 pins.
    ///
    /// The basename has the model suffix because `MLXUITests/Fixtures/**` is copied **flat** into the test bundle: a second
    /// `repo-files.json` would make "Multiple commands produce …/repo-files.json" and fail the test target's build. This is
    /// the same rename `Fixtures/ForcedAligner/repo-files-ForcedAligner.json` and `Fixtures/PrivacyFilter/privacy-repo-files.json`
    /// already carry (implementer's call forced by the build; the ticket named the file `repo-files.json`).
    private func repoFiles() throws -> [[String: Any]] {
        let url = Self.fixtureDirectory.appendingPathComponent("repo-files-Chronos2.json")
        let object = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        #expect(object["repository"] as? String == Self.hfID, "the pinned file-list fixture is the official repo")
        #expect(object["revision"] as? String == Self.revision)
        return try #require(object["files"] as? [[String: Any]])
    }

    private func fileSize(_ files: [[String: Any]], _ name: String) -> Int? {
        files.first { $0["path"] as? String == name }?["size"] as? Int
    }

    // MARK: - The catalog entry (the model page and Compare)

    @Test func loadBrowserDataDecodesWithTheNewEntry() throws {
        let state = AppState()
        state.loadBrowserData()
        #expect(state.loadError == nil, "browser.json must decode: \(state.loadError ?? "")")
        let data = try #require(state.browserData)
        #expect(data.domains.flatMap { $0.allModels }.contains { $0.hfModelId == Self.hfID })
    }

    @Test func entryFactsMatchTheRepo() throws {
        // Trap 10 — the licence lookalikes: several other time-series models, including TimesFM 3.0, have non-commercial
        // weights. This entry must be the official Amazon repo and nothing else, at the pinned revision.
        let files = try repoFiles()
        #expect(fileSize(files, "model.safetensors") == 477_930_472,
                "the fixture pins the pinned revision's checkpoint size")

        let e = try chronos()
        #expect(e.id == Self.cardID)
        #expect(e.hfModelId == "amazon/chronos-2",
                "Trap 10: the exact Apache-2.0 Amazon repo, never a third-party conversion or a non-commercial lookalike")
        #expect(e.hfRepo == "amazon")
        #expect(e.displayName == "Chronos-2")
        #expect(e.family == "chronos-2")
        #expect(e.modelType == .forecast)
        #expect(e.source == .mlx)
        #expect(e.format == "mlx-fp32")
        #expect(e.platforms == ["macOS 14+"])
        #expect(e.minMacOSVersion == "14.0")
        // 120 M parameters, round to the card's 0.12B (as the catalog displays other small models).
        #expect(e.paramCountB == 0.12)
        #expect(e.paramSize == "0.12B")
        #expect(e.architecture == "Chronos2Model")
        // 477,930,472 B of weights + config.json 1,067 B = 0.478 GB, rounded to the catalog's 2 dp.
        #expect(e.downloadSizeGB == 0.48)
        // Provisional: 0.48 GB of weights × 1.5 (CH-8 measures the real peak and the maintainers set the final figure).
        #expect(e.ramGB == 0.72)
        #expect(e.contextWindow == nil, "a forecaster has a series context (8,192 values), not a token window")
        // Decision 10: the card's licence spelling in the catalog is "apache-2.0".
        #expect(e.license == "apache-2.0")
        #expect(DataNormalizer.normalizeLicense(e.license) == "Apache 2.0")
        #expect(e.licenseUrl == "https://huggingface.co/amazon/chronos-2")
        // Speed is meaningless for a one-pass quantile regressor — null, not invented.
        #expect(e.speedTokensPerSec == nil)
        #expect(e.speedHardware == nil)
        #expect(e.speedEstimated == nil)
        // Decision 1: fp32 as shipped, one variant, no quantization.
        #expect(e.variants?.count == 1)
        let variant = try #require(e.variants?.first)
        #expect(variant.quantization == "fp32")
        #expect(variant.format == "mlx-fp32")
        #expect(variant.hfModelId == Self.hfID, "the variant is the official repo")
        #expect(variant.ramGB == e.ramGB)
        #expect(variant.downloadSizeGB == e.downloadSizeGB)
        #expect(variant.qualityPercent == 100, "fp32 as published: no quantisation loss to report")
        #expect(variant.recommended == true)
    }

    @Test func kindRoutesToForecast() throws {
        let e = try chronos()
        #expect(e.runnerKind == .forecast)
        #expect(ModelType.forecast.rawValue == "forecast")
        #expect(RunnerKind.forecast.rawValue == "forecast")
        #expect(ModelType.forecast.sfSymbol == "chart.line.uptrend.xyaxis")   // owner decision 3
        // The nonisolated mirror `MLXTools` keeps must agree with `ModelEntry.runnerKind` (MC2's precedent).
        #expect(InstalledModelIndex.kind(modelType: e.modelType.rawValue, family: e.family) == .forecast)
        // Trap 11: the family, not the architecture (`model_type` is `t5` on the card) — no mislabel override needed.
        #expect(e.family == "chronos-2")
        #expect(ModelSupport.unsupportedReason(for: e) == nil)
    }

    /// Owner decision 3: a Browse leaf of its own — "Time Series Forecasting" (domain id `forecast`) at the **end** of
    /// the Infrastructure section, after PII Redaction — so it never appears under Chat & Text or another leaf.
    @Test func livesInItsOwnLeafAtTheEndOfInfrastructure() throws {
        let data = try catalog()
        let leaf = try #require(data.domains.first { $0.id == "forecast" })
        #expect(leaf.name == "Time Series Forecasting")
        #expect(leaf.sfSymbol == "chart.line.uptrend.xyaxis")
        #expect(leaf.children == nil)
        #expect(leaf.allModels.map(\.hfModelId) == [Self.hfID])
        #expect(data.domains.last?.id == "forecast", "appended last in the domain list (issue trap 12: append, don't reorder)")
        let section = try #require(data.sidebarSections.first { $0.id == "infrastructure" })
        #expect(section.domainIds.contains("forecast"))
        #expect(section.domainIds.last == "forecast", "owner decision 3: at the end of the Infrastructure section")
        #expect(data.sidebarSections.filter { $0.domainIds.contains("forecast") }.map(\.id) == ["infrastructure"])
        let indexed = try #require(data.domainIndex["forecast"])
        #expect(indexed.icon == "chart.line.uptrend.xyaxis")
        #expect(indexed.description == "Time Series Forecasting")
        // The neighbouring Infrastructure leaves are untouched.
        for id in ["embedding", "rerank", "redact"] {
            let other = try #require(data.domains.first { $0.id == id })
            #expect(!other.allModels.contains { $0.hfModelId == Self.hfID })
        }
    }

    /// Every field `ModelDetailView` and `ComparisonTableView` render, pinned so the only dashes are the sanctioned
    /// nulls: Speed (not a token generator), Context (a series forecaster, not a token window), benchmarks (the card's
    /// leaderboard links are not quality scores) and languages (time series, not text).
    @Test func metadataRendersWithOnlySanctionedDashes() throws {
        let e = try chronos()
        #expect(e.descriptionSource == Self.hfID)
        #expect(e.taskTags == ["time-series-forecasting", "forecasting", "zero-shot"])
        #expect(e.lastUpdated == "2026-06-05")   // the pinned revision's HF lastModified (2026-06-05T11:55:42Z)
        #expect(e.communityDownloads == 10_676_404)
        #expect(e.communityLikes == 596)
        #expect(e.formattedDownloads() == "10.7M")
        #expect(e.contextWindow == nil)
        #expect(e.benchmarks == nil)
        #expect(e.qualityScore == nil)
        #expect(e.languages == nil)
        #expect(DataNormalizer.downloadSize(gb: e.downloadSizeGB) == "0.5 GB")
        #expect(!e.paramSize.isEmpty)
        #expect(e.summary?.isEmpty == false)
        let day = DateFormatter()
        day.locale = Locale(identifier: "en_US_POSIX")
        day.dateFormat = "yyyy-MM-dd"
        day.isLenient = false
        #expect(e.lastUpdated.flatMap { day.date(from: $0) } != nil)
    }

    /// What it does (one column, from its own history, quantiles), what a quantile and the band mean, the 8,192 / 1,024
    /// limits, the v1 scope, the RAM note and the attribution. **No** accuracy claim the ticket bans: the About text
    /// makes no SOTA/outperforms/benchmark claim (implementer's call: the card does make a SOTA claim; the ticket's CH-2
    /// says not to repeat any).
    @Test func descriptionStatesTheContractTheLimitsAndTheLicence() throws {
        let e = try chronos()
        let d = try #require(e.description)
        #expect(d.contains("one column"))
        #expect(d.contains("from its own history"))
        #expect(d.contains("history"))
        #expect(d.contains("quantile"))
        #expect(d.localizedCaseInsensitiveContains("forecast"))
        #expect(d.contains("8,192"))
        #expect(d.contains("1,024"))
        #expect(d.contains("p10") && d.contains("p50") && d.contains("p90"))
        #expect(d.localizedCaseInsensitiveContains("zero-shot"))
        #expect(d.localizedCaseInsensitiveContains("deterministic"))
        #expect(d.localizedCaseInsensitiveContains("no covariates") || d.contains("no covariates"))
        #expect(d.contains("Apache-2.0"))
        #expect(d.contains("Amazon"))
        #expect(d.contains("https://huggingface.co/amazon/chronos-2"))
        // No quality claim the card's own leaderboard numbers would tempt, and none this port can support.
        for banned in ["state-of-the-art", "SOTA", "outperforms", "best-in-class", "most accurate",
                       "highest accuracy", "accuracy of", "F1 score", "benchmark"] {
            #expect(!d.localizedCaseInsensitiveContains(banned), "unsupported claim: \(banned)")
        }
        let summary = try #require(e.summary)
        #expect(summary.localizedCaseInsensitiveContains("Chronos-2"))
        #expect(summary.contains("one column"))
        #expect(!summary.localizedCaseInsensitiveContains("state-of-the-art"))
    }

    /// CH-1: `ramGB` is provisional — 1.5 × the 0.48 GB of weights — and CH-8 / the maintainers replace it with a measured
    /// peak. The About text says so plainly, and `ModelLoadProfile`'s provisional row is the conservative default (files
    /// × 1.10, floored by ramGB), never a made-up measurement.
    @Test func ramGBIsProvisionalAtOneAndAHalfTimesTheWeights() throws {
        let e = try chronos()
        #expect(e.ramGB == 0.72)
        #expect(e.variants?.first?.ramGB == 0.72)
        let d = try #require(e.description)
        #expect(d.contains("provisional"))
        #expect(d.contains("0.48"))
        #expect(d.contains("1.5"))
        #expect(d.contains("0.72"))
        #expect(d.localizedCaseInsensitiveContains("pending a measured peak"))
        // CH-8 measured the real peak and replaced the provisional row: the booking is the measured per-call working
        // set, never under the highest peak. The catalog `ramGB` above is still provisional (the maintainers set it).
        let row = ModelLoadProfile.entry(for: .forecast)
        #expect(row.factor == ModelWeightCharge.loadFactor)
        #expect(row.measured, "CH-8 booked the measured working set")
        #expect(row.workingSetBytes == 900_000_000)
        let booked = ModelWeightCharge.charge(onDiskBytes: 477_930_472) + row.workingSetBytes
        #expect(booked >= 1_401_000_000, "the booking is never under the 1.401 GB measured peak")
    }

    // MARK: - Download selection (Trap 9)

    /// Trap 9: the repo also ships a `README.md` and `.gitattributes`; anything not `*.safetensors` and not a known
    /// metadata name is silently skipped. The loader reads the checkpoint and `config.json`, so the install must take
    /// exactly those two files.
    @Test func selectorTakesOnlyTheWeightsAndTheConfig() throws {
        let files = try repoFiles()
        let siblings = files.compactMap { $0["path"] as? String }
        #expect(siblings == [".gitattributes", "README.md", "config.json", "model.safetensors"])
        let selected = ModelFileSelector.filesToDownload(siblings: siblings)
        #expect(Set(selected) == ["config.json", "model.safetensors"])
        #expect(!selected.contains("README.md"))
        #expect(!selected.contains(".gitattributes"))
        #expect(fileSize(files, "model.safetensors") == 477_930_472)
    }

    /// The catalog's `downloadSizeGB` is the pinned listing's own bytes for the selected files (decimal GB, the
    /// catalog's convention), so the displayed size matches what the install actually fetches.
    @Test func downloadSizeIsTheSelectedFilesByteTotal() throws {
        let files = try repoFiles()
        let byPath = Dictionary(uniqueKeysWithValues: files.compactMap { file -> (String, Int64)? in
            guard let path = file["path"] as? String, let size = file["size"] as? Int64 else { return nil }
            return (path, size)
        })
        let selected = ModelFileSelector.filesToDownload(siblings: files.compactMap { $0["path"] as? String })
        let selectedBytes = selected.reduce(Int64(0)) { $0 + (byPath[$1] ?? 0) }
        let gigabytes = Double(selectedBytes) / 1_000_000_000.0
        let rounded = (gigabytes * 100).rounded() / 100
        let e = try chronos()
        #expect(rounded == e.downloadSizeGB, "catalog \(e.downloadSizeGB) vs selected files \(rounded) GB")
    }

    // MARK: - Legacy seams

    /// The legacy `StageFactory` seam refuses `.forecast` by kind (CH-7's module SDK is what will run it), and nothing
    /// flags the model as having no MLX runner.
    @Test func stageFactoryRefusesTheKindExplicitly() throws {
        let e = try chronos()
        #expect(ModelSupport.unsupportedReason(for: e) == nil)
        #expect(throws: StageError.self) {
            _ = try StageFactory.make(for: e, installedModelIDs: [e.id], availableRAMGB: 16)
        }
    }
}
