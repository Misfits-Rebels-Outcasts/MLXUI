import Foundation
import MLXLMCommon
import Testing
@testable import MLXUIKit

/// The recorded reference (`Fixtures/PromptInjectionGuard/make_guard_reference.py`, transformers on the pinned revision).
nonisolated struct InjectionGuardReference: Decodable, Sendable {
    struct Case: Decodable, Sendable, CustomTestStringConvertible {
        let name: String
        let text: String
        let ids: [Int]
        let windowLengths: [Int]
        let windowFirstContentIDs: [[Int]]
        let logits: [[Float]]
        let scores: [Double]
        let score: Double
        var testDescription: String { name }
    }
    let repository: String
    let revision: String
    let window: Int
    let stride: Int
    let cases: [Case]

    static let cases: [Case] = (try? load().cases) ?? []

    static func load() throws -> InjectionGuardReference {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/PromptInjectionGuard/guard-reference.json")
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    /// The real checkpoint, from `TEST_RUNNER_MLXUI_TEST_GUARD_DIR`. Tests that need it are skipped without it.
    static let checkpoint: URL? = ProcessInfo.processInfo.environment["MLXUI_TEST_GUARD_DIR"].map { URL(fileURLWithPath: $0) }
}

/// AM4a: the normalizer in `tokenizer.json` (terminal escapes, smuggled text, invisible characters) must give the same
/// token ids here as in the original. A difference would hide an instruction from the model.
struct InjectionGuardTokenizerRealTests {
    @Test func theReferenceIsTheOneThatShips() throws {
        let reference = try InjectionGuardReference.load()
        #expect(reference.repository == InjectionGuardCheckpoint.repository)
        #expect(reference.revision == InjectionGuardCheckpoint.revision)
        #expect(reference.cases.count == 26)
    }

    @Test(.enabled(if: InjectionGuardReference.checkpoint != nil, "needs the real checkpoint"))
    func tokenIDsMatchTheOriginal() async throws {
        let folder = try #require(InjectionGuardReference.checkpoint)
        let tokenizer = try await HFTokenizerLoader().load(from: folder)
        for item in try InjectionGuardReference.load().cases {
            let ids = tokenizer.encode(text: item.text, addSpecialTokens: true)
            #expect(ids == item.ids, "\(item.name): \(ids.prefix(40)) vs \(item.ids.prefix(40))")
        }
    }
}
