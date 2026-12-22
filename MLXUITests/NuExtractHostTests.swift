import Foundation
import Testing
@testable import MLXUIKit

/// The host entry point with a caller-supplied template, called as an embedding app calls it. The model isn't installed in a
/// test host, so these cover everything up to the load; the run itself is the same stage the row and the screen use.
@MainActor
struct NuExtractHostTests {
    private let template = #"{"invoice_number": "verbatim-string"}"#

    @Test func aHostPassesAPageAndATemplate() async throws {
        let runtime = MLXUIRuntime()
        let page = try #require(NuExtractSamples.invoicePage())
        let id = "numind--NuExtract3-mlx-nvfp4"
        #expect(runtime.models().contains { $0.id == id && $0.capability == "extract" })
        guard runtime.models().first(where: { $0.id == id })?.isInstalled == false else { return }
        do {
            _ = try await runtime.run(id, input: .image(page), template: template, instructions: "Dates as year-month-day")
            Issue.record("ran without being installed")
        } catch HostRuntimeError.needsInstallation(let name) {
            #expect(name == "NuExtract3")
        }
    }

    @Test func aBadTemplateOrAnotherModelIsRefused() async throws {
        let runtime = MLXUIRuntime()
        await #expect(throws: NuExtractError.invalidTemplate) {
            try await runtime.run("numind--NuExtract3-mlx-nvfp4", input: .text("x"), template: "not json")
        }
        let other = try #require(runtime.models().first { $0.capability == "llm" })
        await #expect(throws: NuExtractError.notAnExtractionModel(other.name)) {
            try await runtime.run(other.id, input: .text("x"), template: template)
        }
    }

    /// The home folder a real-weights run was started with (`CFFIXED_USER_HOME`), holding only an installed NuExtract3, so
    /// the person's own models are never touched.
    nonisolated static let home = NuExtractSamples.env["MLXUI_TEST_NUEXTRACT_HOME"]

    @Test(.enabled(if: home != nil, "needs a scratch home with NuExtract3 installed"))
    func aHostExtractsFromTextAndAPageOnRealWeights() async throws {
        let home = try #require(Self.home)
        try #require(ModelStore.shared.baseDirectory.path.hasPrefix(home), "not the scratch home: \(ModelStore.shared.baseDirectory.path)")
        let runtime = MLXUIRuntime()
        let id = "numind--NuExtract3-mlx-nvfp4"
        #expect(runtime.models().first { $0.id == id }?.isInstalled == true)
        let page = try #require(NuExtractSamples.invoicePage())
        for (label, input) in [("text", HostInput.text(NuExtractSamples.invoiceText)), ("image", .image(page))] {
            let output = try await runtime.run(id, input: input, template: NuExtractSamples.template)
            guard case .text(let json) = output else { Issue.record("\(label): not text"); continue }
            NuExtractSamples.report("NUEXTRACT host \(label): \(json)")
            #expect(NuExtractSamples.wrongFields(in: json).isEmpty, "\(label)")
        }
    }
}
