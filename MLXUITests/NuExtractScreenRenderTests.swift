import AppKit
import SwiftUI
import Testing
@testable import MLXUIKit

/// Draws the Extract screen offscreen (no window, no weights) and saves it for a look. Set `MLXUI_TEST_NUEXTRACT_SHOTS` to
/// choose the folder.
@MainActor
struct NuExtractScreenRenderTests {
    private func render(_ model: NuExtractRunModel, _ name: String, scheme: ColorScheme = .light) throws {
        let state = AppState()
        state.loadBrowserData()
        let entry = try #require(state.browserData?.domains.flatMap { $0.allModels }.first { $0.family == "nuextract" })
        let stage = try NuExtractSDK().makeStage(for: entry, config: .default)
        let size = NSRect(x: 0, y: 0, width: 900, height: 700)
        let host = NSHostingView(rootView: NuExtractRunView(entry: entry, handedStage: stage, model: model)
            .background(Color(nsColor: .windowBackgroundColor)).environment(\.colorScheme, scheme))
        host.frame = size
        host.layoutSubtreeIfNeeded()
        let rep = try #require(host.bitmapImageRepForCachingDisplay(in: size))
        host.cacheDisplay(in: size, to: rep)
        let png = try #require(rep.representation(using: .png, properties: [:]))
        let env = ProcessInfo.processInfo.environment
        let folder = URL(fileURLWithPath: env["MLXUI_TEST_NUEXTRACT_SHOTS"] ?? NSTemporaryDirectory() + "nuextract-shots")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try png.write(to: folder.appendingPathComponent("\(name).png"))
        #expect(png.count > 20_000, "\(name) is blank")
    }

    @Test func drawsTheScreen() async throws {
        try render(NuExtractRunModel(), "empty")

        let model = NuExtractRunModel()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("invoice-\(UUID().uuidString).png")
        let drawn = try #require(NuExtractSamples.invoicePage())
        try #require(PNGEncoder.pngData(from: drawn)).write(to: url)
        model.choose(url)
        await model.settle()
        model.start { config in
            NuExtractStage(id: "s", name: "s", template: config.extractionTemplate) { _ in
                .init(json: "{\n  \"invoice_number\": \"HOS-2026-00417\",\n  \"total\": 2032.40\n}", promptTokens: 1, generatedTokens: 1)
            }
        }
        await model.settle()
        #expect(model.result != nil)
        try render(model, "finished")
        try render(model, "finished-dark", scheme: .dark)

        let failed = NuExtractRunModel()
        failed.source = .text
        failed.text = "Rechnung 7"
        failed.template = "{"
        failed.start { _ in NuExtractStage(id: "s", name: "s", template: nil) { _ in throw NuExtractError.missingTemplate } }
        try render(failed, "broken-template")
    }
}
