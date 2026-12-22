import Testing
import Foundation
@testable import MLXUIKit

// PA-3c — the Wan video Run UI's seed field.

struct WanSeedFieldTests {
    @Test func blankOrInvalidTextIsTodaysRandomCall() {
        #expect(WanSeedField.seed(from: "") == nil)
        #expect(WanSeedField.seed(from: "  ") == nil)
        #expect(WanSeedField.seed(from: "abc") == nil)
        #expect(WanSeedField.seed(from: "-1") == nil)
        #expect(WanSeedField.seed(from: "18446744073709551616") == nil)
    }

    @Test func digitsParse() {
        #expect(WanSeedField.seed(from: "42") == 42)
        #expect(WanSeedField.seed(from: "18446744073709551615") == UInt64.max)
        #expect(WanSeedField.text(42) == "42")
        #expect(WanSeedField.text(nil) == "")
    }

    @Test func persistsPerModelUnderTheVideoPrefix() {
        let suite = "pa3c-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defer { defaults.removePersistentDomain(forName: suite) }
        let store = WanSeedField.store(defaults: defaults)
        store.save(ChatGenerationSettings(seed: 7), modelID: "wan-a")
        store.save(ChatGenerationSettings(seed: 9), modelID: "wan-b")
        #expect(store.load(modelID: "wan-a").seed == 7)
        #expect(store.load(modelID: "wan-b").seed == 9)
        #expect(defaults.data(forKey: "generation.video.wan-a") != nil)
        // A blank field saves `.none`, which removes the entry (back to random).
        store.save(ChatGenerationSettings(seed: WanSeedField.seed(from: "")), modelID: "wan-a")
        #expect(store.load(modelID: "wan-a") == .none)
        #expect(defaults.data(forKey: "generation.video.wan-a") == nil)
    }
}
