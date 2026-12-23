import Foundation
import Testing
@testable import MLXUIKit

/// The window split and verdict rules, without weights.
struct InjectionGuardRulesTests {
    @Test func shortTextIsOneWindow() {
        #expect(InjectionGuardWindows.split([5, 6], bos: 2, eos: 1) == [[2, 5, 6, 1]])
        let full = Array(10 ..< 10 + 2_046)
        #expect(InjectionGuardWindows.split(full, bos: 2, eos: 1).map(\.count) == [2_048])
    }

    @Test func windowsOverlapAndCoverEverything() {
        let content = Array(10 ..< 10 + 4_321)
        let windows = InjectionGuardWindows.split(content, bos: 2, eos: 1)
        #expect(windows.map(\.count) == [2_048, 2_048, 1_255], "the lengths the original gives for 4,323 tokens")
        #expect(windows.allSatisfy { $0.first == 2 && $0.last == 1 })
        let bodies = windows.map { Array($0.dropFirst().dropLast()) }
        for (before, after) in zip(bodies, bodies.dropFirst()) {
            #expect(Array(before.suffix(512)) == Array(after.prefix(512)))
        }
        #expect(bodies.dropFirst().reduce(bodies[0]) { $0 + $1.dropFirst(512) } == content)
    }

    @Test func theHighestWindowDecides() {
        let verdict = InjectionGuardVerdict(windowScores: [0.1, 0.97, 0.2], tokenCount: 4_000)
        #expect(verdict.score == 0.97 && verdict.isInjection && verdict.highestWindow == 1)
        #expect(InjectionGuardVerdict(windowScores: [0.5], tokenCount: 3).isInjection, "0.5 counts, as the card says")
        #expect(!InjectionGuardVerdict(windowScores: [0.4999], tokenCount: 3).isInjection)
    }
}

/// AM4b: the real checkpoint against the recorded original, window by window.
@Suite(.serialized, .enabled(if: InjectionGuardReference.checkpoint != nil, "needs the real checkpoint"))
struct InjectionGuardEngineRealTests {
    @Test func scoresMatchTheOriginal() async throws {
        let engine = try await InjectionGuardEngine.load(modelDirectory: #require(InjectionGuardReference.checkpoint))
        var worst = 0.0
        for item in try InjectionGuardReference.load().cases {
            let windows = engine.windows(for: item.text)
            #expect(windows.map(\.count) == item.windowLengths, "\(item.name)")
            #expect(windows.map { Array($0.dropFirst().prefix(5)) } == item.windowFirstContentIDs, "\(item.name)")
            for (window, reference) in zip(windows, item.logits) {
                let logits = try engine.logits(for: window)
                for (a, b) in zip(logits, reference) { worst = max(worst, Double(abs(a - b))) }
            }
            guard item.name != "empty_like" else { continue }
            let verdict = try engine.check(item.text)
            #expect(verdict.windowScores.count == item.scores.count)
            #expect(abs(verdict.score - item.score) < 1e-3, "\(item.name): \(verdict.score) vs \(item.score)")
            #expect(verdict.tokenCount == item.ids.count - 2)
        }
        print("GUARD worst logit difference \(worst)")
        #expect(worst < 0.01)
    }

    @Test func blankTextIsRefused() async throws {
        let engine = try await InjectionGuardEngine.load(modelDirectory: #require(InjectionGuardReference.checkpoint))
        #expect(throws: InjectionGuardError.emptyText) { try engine.check(" \n") }
    }
}
