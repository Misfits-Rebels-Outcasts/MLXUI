import Testing
import Foundation
import SwiftUI
import AppKit
import MLX
@testable import MLXUIKit

/// CH-7 (GitHub issue #15) — the PR's Before/After UI evidence, captured from the app's **real views** offscreen.
///
/// The render method is `NSHostingView.cacheDisplay` (the `DepthAnythingScreenRenderTests` /
/// `TranslateGemmaScreenRenderTests` convention): there is no screen capture on this machine, and `ImageRenderer` can miss
/// AppKit-backed and lazy content. Set `MLXUI_TEST_CHRONOS_SHOTS` (or `TEST_RUNNER_MLXUI_TEST_CHRONOS_SHOTS`) to a
/// directory to write the PNGs the PR attaches; with neither set they go to
/// `NSTemporaryDirectory() + "mlxui-chronos-shots"` and the path is printed, so a plain test run still produces the
/// evidence. The PNGs are never committed.
///
/// **Before/after.** `MLXUI/Views/` is unchanged between `origin/main` and this branch (`git diff origin/main --
/// MLXUI/Views` is empty), so the Browse captures differ only by the catalog held in the `AppState`: *after* is this
/// branch's bundled catalog (the `forecast` domain + the Chronos-2 card under Infrastructure), *before* is `main`'s
/// catalog (`git show origin/main:MLXUI/Resources/browser.json`, saved at `/private/tmp/chronos-baseline-browser.json`
/// by the Lead; override with `MLXUI_TEST_CHRONOS_BASELINE_CATALOG`). The Run screen has **no before**: Chronos-2, the
/// `forecast` kind and the Forecast screen do not exist on `main` — exactly Depth Anything's "no such screen" argument.
///
/// **No weights.** The Forecast screens are populated through the run model's stub engine step: the checked-in fixture
/// series build the CSVs, the checked-in CH-3 quantiles fill the chart for fixtures (a) and (b), and a small synthetic
/// band fills the public dataset — the point of the capture is the real view (history + median + shaded band + table +
/// Export button + caption), not a parity claim.
@Suite(.serialized)
@MainActor
struct Chronos2ScreenRenderTests {

    // MARK: - Output and inputs (environment)

    /// `MLXUI_TEST_CHRONOS_SHOTS` names the PR's screenshot folder; with neither name set the captures go to a temp
    /// folder and the path is printed, so the evidence is still producible from a plain test run.
    nonisolated static var shotDirectory: String {
        if let dir = ProcessInfo.processInfo.environment["MLXUI_TEST_CHRONOS_SHOTS"]
            ?? ProcessInfo.processInfo.environment["TEST_RUNNER_MLXUI_TEST_CHRONOS_SHOTS"] { return dir }
        return NSTemporaryDirectory() + "mlxui-chronos-shots"
    }

    /// `origin/main`'s bundled catalog. The default is the file the Lead saved; a `nil` result (absent) skips the
    /// *before* capture — the same gate `DepthAnythingScreenRenderTests` uses for its baseline catalog.
    nonisolated static var baselineCatalogURL: URL? {
        let raw = ProcessInfo.processInfo.environment["MLXUI_TEST_CHRONOS_BASELINE_CATALOG"]
            ?? ProcessInfo.processInfo.environment["TEST_RUNNER_MLXUI_TEST_CHRONOS_BASELINE_CATALOG"]
            ?? "/private/tmp/chronos-baseline-browser.json"
        let url = URL(fileURLWithPath: raw)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// The public dataset for the third Run-screen capture (R datasets — AirPassengers, Box & Jenkins, public domain).
    nonisolated static var airPassengersURL: URL? {
        let raw = ProcessInfo.processInfo.environment["MLXUI_TEST_CHRONOS_AIRPASSENGERS"]
            ?? ProcessInfo.processInfo.environment["TEST_RUNNER_MLXUI_TEST_CHRONOS_AIRPASSENGERS"]
            ?? "/private/tmp/airpassengers.csv"
        let url = URL(fileURLWithPath: raw)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    // MARK: - Rendering (the repo's offscreen convention)

    /// Render through AppKit's own drawing path (`NSHostingView.cacheDisplay`, `TranslateGemmaScreenRenderTests` /
    /// `DepthAnythingScreenRenderTests`): no window, no screen capture, no `ImageRenderer` placeholders.
    private func render<V: View>(_ view: V, width: CGFloat, height: CGFloat,
                                 scheme: ColorScheme = .light) -> NSImage? {
        let host = NSHostingView(rootView:
            view
                .frame(width: width, height: height)
                .background(Color(nsColor: .windowBackgroundColor))
                .environment(\.colorScheme, scheme))
        host.frame = NSRect(x: 0, y: 0, width: width, height: height)
        host.layoutSubtreeIfNeeded()
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return nil }
        host.cacheDisplay(in: host.bounds, to: rep)
        let image = NSImage(size: host.bounds.size)
        image.addRepresentation(rep)
        return image
    }

    @discardableResult
    private func save(_ image: NSImage?, _ name: String) -> URL? {
        guard let image,
              let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { return nil }
        // The test host may not be able to write an arbitrary host folder (a sandboxed run), so try the requested
        // folder first and fall back to the host's own temporary directory; the printed path says which one was used
        // (the `DepthAnythingScreenRenderTests` fallback).
        for directory in [Self.shotDirectory, NSTemporaryDirectory() + "mlxui-chronos-shots"] {
            try? FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
            let url = URL(fileURLWithPath: directory).appendingPathComponent("\(name).png")
            if (try? png.write(to: url)) != nil {
                print("CHRONOS SHOT \(url.path) (\(png.count) bytes)")
                return url
            }
        }
        return nil
    }

    /// Save and check the PNG is real evidence (a blank or failed host render is a few hundred bytes).
    private func evidence(_ image: NSImage?, _ name: String) throws -> URL {
        let url = try #require(save(image, name), "could not render or save \(name).png")
        let size = (try? Data(contentsOf: url).count) ?? 0
        #expect(size > 20_000, "\(name).png must be real UI evidence, not a blank render (\(size) bytes)")
        return url
    }

    // MARK: - The app's data and state

    private func bundledCatalog() throws -> BrowserData {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(
            BrowserData.self, from: Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json")))
    }

    private func chronosEntry(in catalog: BrowserData) throws -> ModelEntry {
        let all = catalog.domains.flatMap { $0.allModels }
        return try #require(all.first { $0.hfModelId == "amazon/chronos-2" })
    }

    private func state(catalog: BrowserData? = nil, section: String? = nil) -> AppState {
        let state = AppState()
        state.loadBrowserData()
        if let catalog { state.browserData = catalog }
        if let section { state.selectedSection = .browse(section) }
        return state
    }

    // MARK: - Browse and model detail (before/after)

    @Test func afterBrowseInfrastructureShowsTheForecastLeafAndCard() throws {
        let catalog = try bundledCatalog()
        let state = state(catalog: catalog, section: "infrastructure")
        let image = render(BrowseView().environment(state), width: 1_100, height: 1_500)
        try evidence(image, "after-browse-infrastructure")

        let section = try #require(catalog.sidebarSections.first { $0.id == "infrastructure" })
        #expect(section.domainIds.contains("forecast"), "the forecast leaf is in the Infrastructure section")
        let leaf = try #require(catalog.domains.first { $0.id == "forecast" })
        #expect(leaf.name == "Time Series Forecasting")
        #expect(leaf.models?.contains { $0.hfModelId == "amazon/chronos-2" } == true)
    }

    @Test(.enabled(if: Chronos2ScreenRenderTests.baselineCatalogURL != nil,
                   "needs origin/main's browser.json (set MLXUI_TEST_CHRONOS_BASELINE_CATALOG)"))
    func beforeBrowseInfrastructureHasNoForecastLeaf() throws {
        let url = try #require(Self.baselineCatalogURL)
        let baseline = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let state = state(catalog: baseline, section: "infrastructure")
        let image = render(BrowseView().environment(state), width: 1_100, height: 1_500)
        try evidence(image, "before-browse-infrastructure")

        let section = try #require(baseline.sidebarSections.first { $0.id == "infrastructure" })
        #expect(section.domainIds.contains("forecast") == false, "main has no forecast leaf")
        #expect(baseline.domains.contains { $0.id == "forecast" } == false)
    }

    @Test func afterModelDetailShowsTheFactsAndTheAttribution() throws {
        let catalog = try bundledCatalog()
        let entry = try chronosEntry(in: catalog)
        let state = state(catalog: catalog)
        state.installedModelIDs = [entry.id]   // the Installed/Run state, so the page shows its action
        let image = render(ModelDetailView(model: entry).environment(state), width: 1_000, height: 1_400)
        try evidence(image, "after-model-detail")

        #expect(entry.license == "apache-2.0")
        #expect(entry.licenseUrl == "https://huggingface.co/amazon/chronos-2")
        #expect(DataNormalizer.normalizeLicense(entry.license) == "Apache 2.0")
    }

    // MARK: - The Run screen (after only — there is no such screen on main)

    private func runScreen(_ model: ForecastRunModel) -> Chronos2RunView {
        Chronos2RunView(
            modelDisplayName: "Chronos-2",
            license: "apache-2.0",
            licenseURL: "https://huggingface.co/amazon/chronos-2",
            modelID: "amazon--chronos-2",
            handedStage: Chronos2Stage(modelDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("chronos-render-probe")),
            model: model)
    }

    private func renderRun(_ model: ForecastRunModel, _ name: String) throws {
        let image = render(runScreen(model), width: 1_000, height: 1_400)
        try evidence(image, name)
    }

    private func populatedRunModel(csv: URL, target: String, timeColumn: String?, horizon: Int,
                                   band: ForecastBand,
                                   step: @escaping ForecastRunModel.Step) async -> ForecastRunModel {
        let model = ForecastRunModel(
            modelID: "amazon--chronos-2", displayName: "Chronos-2",
            modelDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("chronos-render-no-model-\(UUID().uuidString)"))
        model.step = step
        model.open(csv)
        model.selectTarget(target)
        if let timeColumn { model.selectTime(timeColumn) }
        model.setHorizon(horizon)
        model.selectBand(band)
        await model.runToCompletion()
        #expect(model.hasResult, "the stub run must populate the screen (\(model.errorMessage ?? "no error"))")
        return model
    }

    @Test func afterRunScreenWithFixtureA() async throws {
        let csv = try fixtureCSV()
        let model = await populatedRunModel(
            csv: csv, target: "sales", timeColumn: "month", horizon: 12, band: .p10p90,
            step: referenceQuantilesStep(file: "a_h12_quantiles.f32", horizon: 12))
        try renderRun(model, "after-run-fixture-a-h12")
        #expect(model.targetColumn == "sales")
        #expect(model.tableColumns == ["month", "p10", "p50", "p90"])
        #expect(model.chartData?.history.count == 36)
        #expect(model.chartData?.median.count == 12)
        #expect(model.tableRows.count == 12)
    }

    @Test func afterRunScreenWithFixtureB() async throws {
        let csv = try fixtureBCSV()
        let model = await populatedRunModel(
            csv: csv, target: "orders", timeColumn: "day", horizon: 64, band: .p10p90,
            step: referenceQuantilesStep(file: "b_h64_quantiles.f32", horizon: 64))
        try renderRun(model, "after-run-fixture-b-h64")
        #expect(model.targetColumn == "orders")
        #expect(model.tableColumns == ["day", "p10", "p50", "p90"])
        #expect(model.chartData?.history.count == 500)
        #expect(model.chartData?.median.count == 64)
        #expect(model.tableRows.count == 64)
    }

    @Test(.enabled(if: Chronos2ScreenRenderTests.airPassengersURL != nil,
                   "needs the public AirPassengers CSV (set MLXUI_TEST_CHRONOS_AIRPASSENGERS)"))
    func afterRunScreenWithThePublicAirPassengersDataset() async throws {
        let csv = try #require(Self.airPassengersURL)
        let model = await populatedRunModel(
            csv: csv, target: "Passengers", timeColumn: "Month", horizon: 24, band: .p5p95,
            step: syntheticBandStep())
        try renderRun(model, "after-run-airpassengers-h24")
        #expect(model.targetColumn == "Passengers")
        #expect(model.tableColumns == ["Month", "p5", "p50", "p95"])
        #expect(model.chartData?.history.count == 144)
        #expect(model.chartData?.median.count == 24)
        #expect(model.tableRows.count == 24)
    }

    // MARK: - Fixture CSVs and the stub quantiles

    private func write(_ text: String, name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-render-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(name)
        try text.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    /// Fixture (a): 36 monthly values (`month`/`sales`), the series the CH-3 fixture was generated from.
    private func fixtureCSV() throws -> URL {
        let (context, _) = try Chronos2Fixtures.input("a")
        let values = try MLXErrorGuard.read(context, as: Float.self)
        var lines = ["month,sales"]
        lines.reserveCapacity(values.count + 1)
        for (index, value) in values.enumerated() {
            let year = 2024 + index / 12
            let month = index % 12 + 1
            lines.append(String(format: "%04d-%02d,%.4f", year, month, value))
        }
        return try write(lines.joined(separator: "\n") + "\n", name: "fixture-a.csv")
    }

    /// Fixture (b): 500 daily values (`day`/`orders`).
    private func fixtureBCSV() throws -> URL {
        let (context, _) = try Chronos2Fixtures.input("b")
        let values = try MLXErrorGuard.read(context, as: Float.self)
        var lines = ["day,orders"]
        lines.reserveCapacity(values.count + 1)
        for (index, value) in values.enumerated() {
            lines.append(String(format: "%d,%.4f", index + 1, value))
        }
        return try write(lines.joined(separator: "\n") + "\n", name: "fixture-b.csv")
    }

    /// The checked-in CH-3 quantiles for a case, `[21, horizon]` level-major in the file, as
    /// `[horizon][21]` for `Chronos2Forecast`. The stub's request has exactly the fixture's horizon.
    private func referenceQuantilesStep(file: String, horizon: Int) -> ForecastRunModel.Step {
        { request, _ in
            let levels = ForecastRequest.modelQuantileLevels
            let reference = (try? Chronos2Fixtures.floats(file)) ?? []
            let quantiles: [[Double]]
            if reference.count == levels.count * request.horizon {
                quantiles = (0 ..< request.horizon).map { step in
                    (0 ..< levels.count).map { level in
                        Double(reference[level * request.horizon + step])
                    }
                }
            } else {
                // Only reachable if the checked-in fixture moved; keep the capture reproducible with a plain band.
                quantiles = (0 ..< request.horizon).map { step in
                    levels.enumerated().map { index, _ in Double(index) + Double(step) }
                }
            }
            return Chronos2Forecast(
                history: request.values, quantiles: quantiles, horizon: request.horizon,
                quantileLevels: levels, droppedPointCount: request.droppedPointCount)
        }
    }

    /// A small synthetic band for the public dataset (there is no checked-in reference forecast for it): a median that
    /// continues the last value's drift and a band that widens with the horizon.
    private func syntheticBandStep() -> ForecastRunModel.Step {
        { request, _ in
            let observed = request.values.compactMap { $0 }
            let last = observed.last ?? 0
            let mean = observed.isEmpty ? 0 : observed.reduce(0, +) / Double(observed.count)
            let variance = observed.isEmpty ? 0
                : observed.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(observed.count)
            let standardDeviation = max(variance.squareRoot(), abs(mean) * 0.005 + 1e-9)
            let levels = ForecastRequest.modelQuantileLevels
            let quantiles = (0 ..< request.horizon).map { step -> [Double] in
                let median = last + (last - mean) * 0.05 * Double(step + 1)
                let spread = standardDeviation * (1.0 + 0.12 * Double(step + 1))
                return levels.map { level in median + (level - 0.5) * 2 * spread }
            }
            return Chronos2Forecast(
                history: request.values, quantiles: quantiles, horizon: request.horizon,
                quantileLevels: levels, droppedPointCount: request.droppedPointCount)
        }
    }
}
