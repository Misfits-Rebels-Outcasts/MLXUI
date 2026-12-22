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
}
