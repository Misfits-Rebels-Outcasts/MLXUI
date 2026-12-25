import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// BGE-M3's batch, what happens to vectors saved before its fix, and (with `TEST_RUNNER_MLXUI_TEST_BGE_M3_DIR`) the real model.
@Suite(.serialized) struct BGEM3Tests {
    @Test func everyTextKeepsItsEndMarkerAndShortOnesArePadded() throws {
        let batch = EmbeddingEngine.xlmRobertaBatch([[0, 9, 2], [0, 7, 8, 9, 2]])
        #expect(try MLXErrorGuard.read(batch.ids.reshaped(-1), as: Int.self) == [0, 9, 2, 1, 1, 0, 7, 8, 9, 2])
        #expect(try MLXErrorGuard.read(batch.mask.reshaped(-1), as: Bool.self) == [true, true, true, false, false, true, true, true, true, true])
    }

    @Test func aTextPastTheLimitStillEndsWithItsMarker() throws {
        let batch = EmbeddingEngine.xlmRobertaBatch([[0] + Array(repeating: 5, count: 9_000) + [2]])
        #expect(batch.ids.shape == [1, 8_192])
        #expect(try MLXErrorGuard.read(batch.ids[0, 8_190...], as: Int.self) == [5, 2])
    }

    @Test func onlyBGEM3sSavedVectorsAreOutdated() throws {
        #expect(EmbeddingEngine.vectorRevision(of: "mlx-community/bge-m3-mlx-fp16") == 2)
        #expect(EmbeddingEngine.vectorRevision(of: "mlx-community--bge-m3-mlx-fp16") == 2)
        #expect(EmbeddingEngine.vectorRevision(of: "mlx-community/all-MiniLM-L6-v2-4bit") == 1)
        // As saved by earlier versions: no revision.
        func old(_ model: String) throws -> SemanticIndex {
            try JSONDecoder().decode(SemanticIndex.self, from: Data(#"{"modelID":"\#(model)","entries":[]}"#.utf8))
        }
        #expect(try old("mlx-community--bge-m3-mlx-fp16").isOutdated)
        #expect(try !old("mlx-community--all-MiniLM-L6-v2-4bit").isOutdated)
        #expect(!SemanticIndex(modelID: "mlx-community--bge-m3-mlx-fp16", entries: [], revision: 2).isOutdated)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXUI_TEST_BGE_M3_DIR"] != nil))
    func theRealModelMatchesQuestionsToPassages() async throws {
        let folder = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["MLXUI_TEST_BGE_M3_DIR"]))
        let texts = ["The invoice is due on 30 June and can be paid by bank transfer.", "Bees collect nectar and turn it into honey in the hive.",
                     "Der Zug nach Hamburg fährt um 9 Uhr von Gleis 4 ab.", "La bibliothèque est fermée le lundi et les jours fériés, mais ouverte tard le jeudi soir."]
        let questions = ["When do I have to pay the bill?", "How is honey made?", "Von welchem Gleis fährt der Zug?", "Quel jour la bibliothèque est-elle fermée ?"]
        let vectors = try await EmbeddingEngine.embed(texts + questions, modelDirectory: folder)
        for index in questions.indices {
            let scores = texts.indices.map { ModelSmoke.cosine(vectors[4 + index], vectors[$0]) }
            #expect(scores.indices.max { scores[$0] < scores[$1] } == index, "\(questions[index]) \(scores)")
        }
        // A text's vector doesn't depend on what it's batched with.
        let alone = try await EmbeddingEngine.embed([questions[1]], modelDirectory: folder)
        #expect(ModelSmoke.cosine(alone[0], vectors[5]) > 0.999)
        print("SPIKE|bge-m3 passed with \(vectors[0].count) numbers a text")
    }
}
