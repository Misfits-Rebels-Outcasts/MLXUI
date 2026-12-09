import Testing
import Foundation
@testable import MLXUIKit

// PA-3b — MusicGen sampling: constants, resolution, persistence.

struct MusicGenSamplingTests {
    @Test func noSettingsResolveToTheEngineConstants() {
        let r = MusicGenSampling.none.resolved
        #expect(r.topK == 250)
        #expect(r.temperature == 1.0)
        #expect(r.guidanceScale == 3.0)
        #expect(r.topK == MusicGenDefaults.topK)
    }

    @Test func aSetValueChangesOnlyItself() {
        let r = MusicGenSampling(temperature: 0.5).resolved
        #expect(r.temperature == 0.5)
        #expect(r.topK == 250)
        #expect(r.guidanceScale == 3.0)
    }

    @Test func resolvedValuesStayInsideTheRanges() {
        let lo = MusicGenSampling(temperature: 0, topK: 0, guidanceScale: 0).resolved
        #expect(lo.temperature == 0.1)
        #expect(lo.topK == 1)
        #expect(lo.guidanceScale == 1)
        let hi = MusicGenSampling(temperature: 9, topK: 99999, guidanceScale: 99).resolved
        #expect(hi.temperature == 2)
        #expect(hi.topK == 2000)
        #expect(hi.guidanceScale == 10)
    }

    @Test func persistenceUsesTheMusicPrefixAndResets() {
        let suite = "pa3b-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defer { defaults.removePersistentDomain(forName: suite) }
        let store = MusicGenSamplingStore(defaults: defaults)
        #expect(store.load(modelID: "m") == .none)
        let s = MusicGenSampling(temperature: 0.8, topK: 40, guidanceScale: 5)
        store.save(s, modelID: "m")
        #expect(store.load(modelID: "m") == s)
        #expect(store.load(modelID: "other") == .none)
        #expect(defaults.data(forKey: "generation.music.m") != nil)
        store.reset(modelID: "m")
        #expect(store.load(modelID: "m") == .none)
    }

    @Test func topKFieldIsWholeNumbersOnly() {
        #expect(GenerationFieldParsing.int("12", MusicGenDefaults.topKRange) == 12)
        #expect(GenerationFieldParsing.int("5000", MusicGenDefaults.topKRange) == 2000)
        #expect(GenerationFieldParsing.digitsOnly("1.5") == "15")
    }
}
