import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

// PA-5 — presence penalty end to end, the model-card defaults layer, and the Qwen3.5 0.8B Vision stage's sampling.

struct PresencePenaltyCardDefaultsTests {
    private func parse(_ json: String) -> ModelGenerationDefaults { ModelGenerationDefaults.parse(Data(json.utf8)) }
    private let qwen = Qwen35VisionCheckpoint.repository

    // MARK: presence penalty

    @Test func presencePenaltyParsesAndClamps() {
        #expect(parse(#"{"presence_penalty": 1.5}"#).presencePenalty == 1.5)
        #expect(parse(#"{"presence_penalty": 3}"#).presencePenalty == 2)
        #expect(parse(#"{"presence_penalty": -1}"#).presencePenalty == 0)
        #expect(parse(#"{"presence_penalty": true}"#).presencePenalty == nil)
        #expect(parse(#"{"presence_penalty": "1.5"}"#).presencePenalty == nil)
        #expect(parse("{}").presencePenalty == nil)
    }

    @Test func presencePenaltyReachesGenerateParametersAndNoneIsUnchanged() {
        let today = GenerateParameters(maxTokens: 2048, temperature: 0.7)
        let none = ChatGenerationSettings.none.applied(to: ChatGenerationSettings.chatBase)
        #expect(none.presencePenalty == today.presencePenalty)
        #expect(none.presencePenalty == nil)
        #expect(none.presenceContextSize == today.presenceContextSize)
        #expect(none.repetitionPenalty == today.repetitionPenalty && none.topK == today.topK && none.topP == today.topP)
        #expect(none.minP == today.minP && none.seed == today.seed && none.maxTokens == today.maxTokens)
        #expect(none.temperature == today.temperature)
        let set = ChatGenerationSettings(presencePenalty: 1.5).applied(to: ChatGenerationSettings.chatBase)
        #expect(set.presencePenalty == 1.5)
        #expect(set.presenceContextSize == today.presenceContextSize)
        #expect(set.temperature == today.temperature && set.maxTokens == today.maxTokens)
    }

    @Test func oldStoredJSONWithoutThePresenceKeyStillDecodes() throws {
        let old = #"{"temperature":0.2,"topP":0.5,"seed":7,"maxTokens":100}"#
        let decoded = try JSONDecoder().decode(ChatGenerationSettings.self, from: Data(old.utf8))
        #expect(decoded == ChatGenerationSettings(temperature: 0.2, topP: 0.5, seed: 7, maxTokens: 100))
        #expect(decoded.presencePenalty == nil)
        let round = ChatGenerationSettings(presencePenalty: 1.5)
        #expect(try JSONDecoder().decode(ChatGenerationSettings.self, from: JSONEncoder().encode(round)) == round)
    }

    // MARK: card layer and resolution order

    @Test func cardTableHasOneEntry() {
        let card = ModelGenerationDefaults.cardDefaults(forRepository: qwen)
        #expect(card == ModelGenerationDefaults(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 1.5))
        #expect(ModelGenerationDefaults.cardDefaults(forRepository: "mlx-community/LFM2-VL-1.6B-4bit") == nil)
        #expect(ModelGenerationDefaults.cardDefaults(forRepository: "mlx-community/gemma-4-e4b-it-4bit") == nil)
        #expect(ModelGenerationDefaults.cardDefaults(forRepository: InklingEngine.repository) == nil)
    }

    @Test func resolutionOrderIsStoredThenFileThenCard() {
        let card = ModelGenerationDefaults.cardDefaults(forRepository: qwen)
        // no file, nothing stored -> the card
        let fromCard = GenerationSettingsStore.resolve(stored: .none, modelDefaults: ModelGenerationDefaults(), cardDefaults: card)
        #expect(fromCard == ChatGenerationSettings(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 1.5))
        // stored beats the card, per field
        let stored = GenerationSettingsStore.resolve(stored: ChatGenerationSettings(topP: 0.5, presencePenalty: 0),
                                                     modelDefaults: ModelGenerationDefaults(), cardDefaults: card)
        #expect(stored.topP == 0.5 && stored.presencePenalty == 0 && stored.temperature == 0.7 && stored.topK == 20)
        // a file that says anything about sampling beats the card entirely (no per-field mixing)
        let file = ModelGenerationDefaults(temperature: 0.6)
        let fromFile = GenerationSettingsStore.resolve(stored: .none, modelDefaults: file, cardDefaults: card)
        #expect(fromFile == ChatGenerationSettings(temperature: 0.6))
        // a file with no sampling keys says nothing, so the card applies
        let eosOnly = ModelGenerationDefaults.parse(Data(#"{"eos_token_id": 2}"#.utf8))
        #expect(GenerationSettingsStore.resolve(stored: .none, modelDefaults: eosOnly, cardDefaults: card).presencePenalty == 1.5)
        // no card -> exactly today's two layers
        #expect(GenerationSettingsStore.resolve(stored: .none, modelDefaults: ModelGenerationDefaults()) == .none)
        #expect(GenerationSettingsStore.defaultsLayer(file: file, card: card).isCard == false)
        #expect(GenerationSettingsStore.defaultsLayer(file: ModelGenerationDefaults(), card: card).isCard)
    }

    @Test func effectiveUsesTheCardOnlyForAKnownRepoWithoutAFile() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa5-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "pa5-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let store = GenerationSettingsStore(defaults: defaults)
        #expect(store.effective(modelID: "m", directory: dir, hfModelID: qwen).presencePenalty == 1.5)
        #expect(store.effective(modelID: "m", directory: dir, hfModelID: "mlx-community/LFM2-VL-1.6B-4bit") == .none)
        #expect(store.effective(modelID: "m", directory: dir) == .none)
        try Data(#"{"top_p": 0.9}"#.utf8).write(to: dir.appendingPathComponent("generation_config.json"))
        #expect(store.effective(modelID: "m", directory: dir, hfModelID: qwen) == ChatGenerationSettings(topP: 0.9))
    }

    // MARK: VLMStage sampling

    @Test func qwenVisionRowsUseTheCardValuesAndCapAt512() {
        let row = VLMStage.effectiveSampling(hfModelID: qwen, sampling: nil, maxTokens: 4096)
        #expect(row == ChatGenerationSettings(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 1.5, maxTokens: 512))
        let small = VLMStage.effectiveSampling(hfModelID: qwen, sampling: nil, maxTokens: 64)
        #expect(small?.maxTokens == 64)
        // the caller's non-nil fields win; the cap still holds
        let caller = VLMStage.effectiveSampling(hfModelID: qwen, sampling: ChatGenerationSettings(temperature: 0, presencePenalty: 0, maxTokens: 9000),
                                                maxTokens: 512)
        #expect(caller == ChatGenerationSettings(temperature: 0, topP: 0.8, topK: 20, presencePenalty: 0, maxTokens: 512))
        // the parameters the engine builds from it
        let p = row?.applied(to: GenerateParameters(maxTokens: 4096))
        #expect(p?.temperature == 0.7 && p?.topP == 0.8 && p?.topK == 20 && p?.presencePenalty == 1.5 && p?.maxTokens == 512)
    }

    @Test func otherModelsKeepExactlyTheCallersSampling() {
        for repo in ["mlx-community/LFM2-VL-1.6B-4bit", "mlx-community/gemma-4-e4b-it-4bit", InklingEngine.repository] {
            #expect(VLMStage.effectiveSampling(hfModelID: repo, sampling: nil, maxTokens: 512) == nil)
            let given = ChatGenerationSettings(temperature: 0.3, maxTokens: 2000)
            #expect(VLMStage.effectiveSampling(hfModelID: repo, sampling: given, maxTokens: 512) == given)
            #expect(VLMStage.effectiveSampling(hfModelID: repo, sampling: .none, maxTokens: 512) == .none)
        }
    }
}
