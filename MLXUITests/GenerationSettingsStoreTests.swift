import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

// PA-2 — persistence, resolution order and field parsing for the Generation section.

struct GenerationSettingsStoreTests {
    private func makeStore() -> GenerationSettingsStore {
        let suite = "pa2-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defaults.removePersistentDomain(forName: suite)
        return GenerationSettingsStore(defaults: defaults)
    }

    @Test func roundTripsAndResets() {
        let store = makeStore()
        #expect(store.load(modelID: "m") == .none)
        let s = ChatGenerationSettings(temperature: 0.2, topP: 0.5, topK: 10, minP: 0.1,
                                       repetitionPenalty: 1.2, seed: 18_446_744_073_709_551_615, maxTokens: 100)
        store.save(s, modelID: "m")
        #expect(store.load(modelID: "m") == s)
        store.reset(modelID: "m")
        #expect(store.load(modelID: "m") == .none)
    }

    @Test func modelsAreIsolated() {
        let store = makeStore()
        store.save(ChatGenerationSettings(topP: 0.3), modelID: "a")
        store.save(ChatGenerationSettings(topP: 0.9), modelID: "b")
        #expect(store.load(modelID: "a").topP == 0.3)
        #expect(store.load(modelID: "b").topP == 0.9)
        store.reset(modelID: "a")
        #expect(store.load(modelID: "b").topP == 0.9)
    }

    @Test func savingNoneRemovesTheEntry() {
        let store = makeStore()
        store.save(ChatGenerationSettings(topP: 0.3), modelID: "a")
        store.save(.none, modelID: "a")
        #expect(store.load(modelID: "a") == .none)
    }

    @Test func resolutionOrderIsStoredThenModelDefault() {
        let defaults = ModelGenerationDefaults(temperature: 0.6, topP: 0.95, topK: 20)
        let r = GenerationSettingsStore.resolve(stored: ChatGenerationSettings(topP: 0.5, seed: 7), modelDefaults: defaults)
        #expect(r.temperature == 0.6)      // model default
        #expect(r.topP == 0.5)             // stored wins
        #expect(r.topK == 20)
        #expect(r.seed == 7)
        #expect(r.minP == nil)             // built-in stays nil: the engine's base applies
    }

    @Test func nothingStoredAndNoFileIsToday() {
        #expect(GenerationSettingsStore.resolve(stored: .none, modelDefaults: ModelGenerationDefaults()) == .none)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa2-\(UUID().uuidString)")
        let effective = makeStore().effective(modelID: "none", directory: dir)
        #expect(effective == .none)
        #expect(effective.applied(to: ChatGenerationSettings.chatBase).temperature == 0.7)
        #expect(effective.applied(to: ChatGenerationSettings.chatBase).maxTokens == 2048)
    }

    @Test func firstTurnUsesTheRepoDefaultNotSeven() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"temperature": 0.6, "top_k": 20, "top_p": 0.95}"#.utf8)
            .write(to: dir.appendingPathComponent("generation_config.json"))
        let p = makeStore().effective(modelID: "fresh", directory: dir).applied(to: ChatGenerationSettings.chatBase)
        #expect(p.temperature == 0.6)
        #expect(p.topK == 20)
        #expect(p.topP == 0.95)
    }

    @Test func repetitionPenaltyAtOrBelowOneIsOff() {
        for value: Float in [1.0, 0.5] {
            let fromRepo = GenerationSettingsStore.resolve(
                stored: .none, modelDefaults: ModelGenerationDefaults(repetitionPenalty: value))
            #expect(fromRepo.repetitionPenalty == nil)
            let fromStore = GenerationSettingsStore.resolve(
                stored: ChatGenerationSettings(repetitionPenalty: value), modelDefaults: ModelGenerationDefaults())
            #expect(fromStore.repetitionPenalty == nil)
        }
        #expect(GenerationSettingsStore.resolve(stored: ChatGenerationSettings(repetitionPenalty: 1.1),
                                                modelDefaults: ModelGenerationDefaults()).repetitionPenalty == 1.1)
    }

    @Test func storedValuesAreClamped() {
        let r = GenerationSettingsStore.resolve(
            stored: ChatGenerationSettings(temperature: 9, topP: 5, topK: 999, minP: -1, maxTokens: 0),
            modelDefaults: ModelGenerationDefaults())
        #expect(r.temperature == 2)
        #expect(r.topP == 1)
        #expect(r.topK == 200)
        #expect(r.minP == 0)
        #expect(r.maxTokens == 1)
    }

    @Test func builtInLabelsComeFromTheEngineBases() {
        #expect(GenerationKind.chat.builtIn.temperature == 0.7)
        #expect(GenerationKind.chat.builtIn.maxTokens == 2048)
        #expect(GenerationKind.vlm.builtIn.temperature == GenerateParameters(maxTokens: 1).temperature)
        #expect(GenerationKind.vlm.builtIn.maxTokens == VLMStage.defaultMaxTokens)
    }

    @Test func seedParsing() {
        #expect(GenerationFieldParsing.seed("") == nil)
        #expect(GenerationFieldParsing.seed("42") == 42)
        #expect(GenerationFieldParsing.seed("18446744073709551615") == UInt64.max)
        #expect(GenerationFieldParsing.seed("18446744073709551616") == nil)   // overflow
        #expect(GenerationFieldParsing.seed("12a") == nil)
        #expect(GenerationFieldParsing.seed("-3") == nil)
        #expect(GenerationFieldParsing.digitsOnly("1a2-3") == "123")
    }

    @Test func typedValuesAreClamped() {
        #expect(GenerationFieldParsing.float("", GenerationLimits.temperature) == nil)
        #expect(GenerationFieldParsing.float("abc", GenerationLimits.temperature) == nil)
        #expect(GenerationFieldParsing.float("nan", GenerationLimits.temperature) == nil)
        #expect(GenerationFieldParsing.float("5", GenerationLimits.temperature) == 2)
        #expect(GenerationFieldParsing.float("0", GenerationLimits.topP) == 0.01)
        #expect(GenerationFieldParsing.int("9999", GenerationLimits.topK) == 200)
        #expect(GenerationFieldParsing.int("0", GenerationLimits.maxTokens) == 1)
        #expect(GenerationFieldParsing.int("", GenerationLimits.maxTokens) == nil)
    }

    @Test @MainActor func onlyTheBenchSurfaceGetsGenerationSettings() throws {
        let store = makeStore()
        store.save(ChatGenerationSettings(temperature: 0.1, seed: 5), modelID: "m")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("pa2-\(UUID().uuidString)")
        #expect(ChatController.effectiveGeneration(for: .bench, modelID: "m", directory: dir, store: store).seed == 5)
        #expect(ChatController.effectiveGeneration(for: .page, modelID: "m", directory: dir, store: store) == .none)
    }
}
