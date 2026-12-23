import AppKit
import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// Qwen3-VL Reranker 2B on the real checkpoint: install, tokens and scores against the official ones, ranking in three
/// languages over text and images, memory and Stop. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/Qwen3-VL-Reranker-2B-8bit --suite Qwen3VLRerankSmokeTests
///
/// `TEST_RUNNER_MLXUI_RERANK_DEMO_IMAGE` names a copy of the model card's demo.jpeg; without it the card's image scores are skipped.
@Suite(.enabled(if: ModelSmoke.enabled("mlx-community/Qwen3-VL-Reranker-2B-8bit"), "run through RSI/evals/model-smoke.sh"), .serialized)
@MainActor
struct Qwen3VLRerankSmokeTests {
    static let hfID = "mlx-community/Qwen3-VL-Reranker-2B-8bit"
    static let row = "VR-1"

    static func page(_ text: String, width: Int = 1_000, height: Int = 700) throws -> CGImage {
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(.white)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
        NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: CGFloat(height) / 18), .foregroundColor: NSColor.black,
        ]).draw(in: CGRect(x: width / 20, y: height / 20, width: width * 9 / 10, height: height * 9 / 10))
        NSGraphicsContext.restoreGraphicsState()
        return try #require(context.makeImage())
    }

    private func score(_ query: String, _ document: Qwen3VLRerankDocument, _ folder: URL) async throws -> Double {
        try await Qwen3VLRerankEngineCache.shared.score(query: query, document: document, directory: folder, holder: .runWindow)
    }

    @Test func a_installs() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        for component in Qwen3VLRerankCheckpoint.components {
            let path = folder.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
    }

    /// Runs first of the model checks, so the load is measured from nothing.
    @Test func b_memory() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        let query = "What was the total on the invoice?"
        ModelSmoke.check(Self.row, "memory.starts-empty", ModelSmoke.mlxMiB().active <= 64, "\(ModelSmoke.mlxMiB().active) MiB")
        _ = try await ModelSmoke.measure("load + one sentence") {
            try await self.score(query, .text("The total was 480 euros."), folder)
        }
        _ = try await ModelSmoke.measure("one sentence, loaded") {
            try await self.score(query, .text("The total was 480 euros."), folder)
        }
        let small = try Self.page("Invoice 4471\nTotal: 480 euros")
        _ = try await ModelSmoke.measure("1000 x 700 image") { try await self.score(query, .image(small), folder) }
        let large = try Self.page("Invoice 4471\nTotal: 480 euros", width: 4_096, height: 4_096)
        _ = try await ModelSmoke.measure("4096 x 4096 image") { try await self.score(query, .image(large), folder) }
        let long = String(repeating: "The river was calm, and we walked slowly along the bank. ", count: 620)
        _ = try await ModelSmoke.measure("text near 8,192 tokens") { try await self.score(query, .text(long), folder) }
        _ = try await ModelSmoke.measure("largest pair: big image and long caption") {
            try await self.score(query, Qwen3VLRerankDocument(text: String(long.prefix(28_000)), image: large), folder)
        }
        do {
            _ = try await score(query, .text(long + long), folder)
            ModelSmoke.check(Self.row, "limit.too-long-is-refused", false)
        } catch let error as Qwen3VLRerankError {
            ModelSmoke.check(Self.row, "limit.too-long-is-refused", true, error.errorDescription ?? "")
        }
    }

    @Test func c_officialTokensAndScores() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        let input = try await Qwen3VLRerankInput.load(from: folder)
        let golden = try Qwen3VLRerankTests.golden()
        for item in golden.cases where !item.hasImage {
            let ids = try input.prepare(query: item.query, document: .text(item.text ?? ""), instruction: item.instruction).tokenIDs
            ModelSmoke.check(Self.row, "tokens.\(item.name)", ids == item.tokenIDs, "\(ids.count) tokens")
        }

        // The model card's own example: scripts/qwen3_vl_reranker.py on the full-size model.
        let card = try #require(golden.cases.first { $0.name == "card-both" })
        var cases: [(String, Qwen3VLRerankDocument, Double)] = [("text", .text(card.text ?? ""), 0.8613)]
        if let path = ModelSmoke.value("MLXUI_RERANK_DEMO_IMAGE"),
           let image = ImageLoader.decodedCGImage(fromSecurityScoped: URL(fileURLWithPath: path)) {
            let prepared = try input.prepare(query: card.query, document: .image(image), instruction: card.instruction)
            ModelSmoke.info(Self.row, "card.image-tokens", "\(prepared.tokenIDs.count) tokens, \(image.width) x \(image.height)")
            cases += [("image", .image(image), 0.6757), ("both", Qwen3VLRerankDocument(text: card.text, image: image), 0.8125)]
        }
        let engine = try await Qwen3VLReranker.load(from: folder)
        var scores: [Double] = []
        for (name, document, official) in cases {
            let score = try engine.score(query: card.query, document: document, instruction: card.instruction)
            scores.append(score)
            ModelSmoke.check(Self.row, "card.\(name)", abs(score - official) <= 0.04,
                             String(format: "%.4f, official %.4f", score, official))
        }
        if scores.count == 3 {
            ModelSmoke.check(Self.row, "card.order", scores[0] > scores[2] && scores[2] > scores[1], "\(scores)")
        }
    }

    @Test func d_ranksTextAndImages() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        let sets: [(name: String, query: String, documents: [String])] = [
            ("english", "How do I reset my password?",
             ["Open Settings, choose Account, then Reset password. We'll email you a link.",
              "Our office is open from 9 to 5, Monday to Friday.", "Passwords need at least 12 characters."]),
            ("german", "Wann öffnet das Büro?",
             ["Das Büro öffnet montags bis freitags um neun Uhr.", "Das Büro hat zwölf Schreibtische.",
              "Der Zug nach Berlin fährt um acht Uhr ab."]),
            ("french", "Combien coûte l'abonnement ?",
             ["L'abonnement coûte douze euros par mois.", "L'abonnement peut être résilié à tout moment.",
              "Le musée est fermé le mardi."]),
            ("german-question-english-text", "Wie hoch war der Umsatz im dritten Quartal?",
             ["Revenue in the third quarter was 4.2 million euros.", "The third floor is closed for repairs.",
              "Costs fell slightly last year."]),
        ]
        for set in sets {
            var text: [Double] = [], images: [Double] = []
            for document in set.documents {
                text.append(try await score(set.query, .text(document), folder))
                images.append(try await score(set.query, .image(try Self.page(document)), folder))
            }
            let words = { (scores: [Double]) in scores.map { String(format: "%.3f", $0) }.joined(separator: ", ") }
            ModelSmoke.check(Self.row, "rank.\(set.name).text", text[0] == text.max(), words(text))
            ModelSmoke.check(Self.row, "rank.\(set.name).images", images[0] == images.max(), words(images))
        }
    }

    @Test func e_stopAndRepeat() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        let first = try await score("Where is the station?", .text("The station is next to the town hall."), folder)
        let second = try await score("Where is the station?", .text("The station is next to the town hall."), folder)
        ModelSmoke.check(Self.row, "repeat.same-score", first == second, "\(first)")

        let model = Qwen3VLRerankRunModel()
        model.passages = (0 ..< 60).map { "Passage \($0): " + String(repeating: "the train was late again. ", count: 40) }
            .joined(separator: "\n")
        let task = try #require(model.rank(directory: folder))
        try await Task.sleep(for: .seconds(2))
        let clock = ContinuousClock()
        let started = clock.now
        model.stop()
        await task.value
        ModelSmoke.check(Self.row, "stop.quick", clock.now - started < .seconds(3) && model.ranked.isEmpty, "\(clock.now - started)")

        model.passages = "The station is next to the town hall.\nLunch is at noon."
        model.query = "Where is the station?"
        await model.rank(directory: folder)?.value
        ModelSmoke.check(Self.row, "run-screen.ranks", model.ranked.count == 2 && model.ranked[0].score > model.ranked[1].score,
                         model.ranked.map { String(format: "%.3f", $0.score) }.joined(separator: ", "))
    }

    /// Two `Rerank` rows as a flow writes them: the row's name, query and `top_k`, through the app's own executor.
    @Test func f_rerankRow() async throws {
        let folder = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("rerank-smoke-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        let executor = RealExecutor(
            workspace: FlowWorkspace(root: base.appendingPathComponent("flows")), flowID: "f",
            blobDirectory: base.appendingPathComponent("blobs"),
            makeModelStage: { model, _ in
                RerankScoringStage(id: model.id, name: model.displayName) { combined in
                    let parts = combined.split(separator: "\n", maxSplits: 1).map(String.init)
                    return String(try await Qwen3VLRerankEngineCache.shared.score(
                        query: parts[0], document: .text(parts[1]), directory: folder, holder: .flow))
                }
            },
            installedModelIDs: [entry.id], catalog: [entry])
        for (name, query, texts) in [
            ("german", "Wann öffnet das Büro?",
             ["Der Zug nach Berlin fährt um acht Uhr ab.", "Das Büro hat zwölf Schreibtische.", "Das Büro öffnet montags um neun Uhr."]),
            ("french", "Combien coûte l'abonnement ?",
             ["Le musée est fermé le mardi.", "L'abonnement coûte douze euros par mois.", "L'abonnement peut être résilié à tout moment."]),
        ] {
            let row = Row(id: UUID(), task: "Rerank", model: Qwen3VLRerankCheckpoint.display, settings: "query=\"\(query)\"; top_k=2", tags: [])
            let input = Asset(items: texts.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
            let output = try await executor.execute(
                path: "1", row: row, inputs: [input], transcript: nil, context: nil, usedFlowContent: nil)
            let best = name == "german" ? texts[2] : texts[1]
            ModelSmoke.check(Self.row, "rerank-row.\(name)", output.items.count == 2 && output.items.first?.value == best,
                             output.items.compactMap(\.value).joined(separator: " | "))
        }
    }
}
