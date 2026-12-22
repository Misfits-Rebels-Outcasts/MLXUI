import CryptoKit
import Foundation
import Jinja
import MLXLMCommon
import MLXVLM
import Testing
@testable import MLXUIKit

/// The app's request, rendered by swift-jinja, equals Python jinja2's rendering of the pinned template byte for byte
/// (`Fixtures/NuExtract`). The messages come from the same generator the vision processor uses.
struct NuExtractTemplateTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/NuExtract")

    @Test func rendersThePythonGoldens() throws {
        let source = try String(contentsOf: Self.fixtures.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let data = try Data(contentsOf: Self.fixtures.appendingPathComponent("prompt_goldens.json"))
        let goldens = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let provenance = try #require(goldens["provenance"] as? [String: Any])
        let sha = SHA256.hash(data: Data(source.utf8)).map { String(format: "%02x", $0) }.joined()
        #expect(provenance["templateSHA256"] as? String == sha)
        #expect(NuExtractCheckpoint.components.first { $0.path == "chat_template.jinja" }?.sha256 == sha,
                "the fixture is the pinned checkpoint's template")

        let template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        let cases = try #require(goldens["cases"] as? [[String: Any]])
        #expect(cases.compactMap { $0["name"] as? String } == ["text", "image", "instructions", "non_ascii"])
        for golden in cases {
            let name = try #require(golden["name"] as? String)
            let context = try #require(golden["context"] as? [String: Any])
            let parts = try #require((context["messages"] as? [[String: Any]])?.first?["content"] as? [[String: Any]])
            let hasImage = parts.contains { $0["type"] as? String == "image" }
            let request = NuExtractEngine.Request(
                text: parts.compactMap { $0["text"] as? String }.first,
                image: hasImage ? try #require(NuExtractSamples.invoicePage()) : nil,
                template: try #require(context["template"] as? String), instructions: context["instructions"] as? String)
            let input = NuExtractEngine.userInput(for: request)
            #expect(input.images.count == (hasImage ? 1 : 0))
            var values: [String: Value] = ["messages": try Value(any: Qwen3VLMessageGenerator().generate(from: input)),
                                           "add_generation_prompt": true]
            for (key, value) in try #require(input.additionalContext) { values[key] = try Value(any: value) }
            #expect(try template.render(values) == golden["expected"] as? String, "\(name)")
        }
    }

    /// Blank instructions are left out rather than sent as an empty section, and thinking is always off.
    @Test func templateVariables() {
        let plain = NuExtractEngine.templateVariables(for: .init(text: "x", template: "{}", instructions: "  \n"))
        #expect(plain["instructions"] == nil)
        #expect(plain["enable_thinking"] as? Bool == false)
        #expect(plain["template"] as? String == "{}")
    }
}
