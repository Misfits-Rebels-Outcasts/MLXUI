import Foundation
import Testing
@testable import MLXUIKit

/// PC-B1: quitting waits for the server's generations to end.
struct ServeGenerationsTests {
    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        func set() { lock.lock(); value = true; lock.unlock() }
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
    }

    @Test func closingCancelsARunningGenerationAndDrainWaitsForItsLastStep() async {
        let generations = ServeGenerations()
        let ended = Flag()
        generations.run {
            while !Task.isCancelled { try? await Task.sleep(for: .milliseconds(5)) }
            // The step in flight when the cancel arrived: it can't be interrupted.
            await Task.detached { try? await Task.sleep(for: .milliseconds(150)) }.value
            ended.set()
        }
        #expect(generations.isBusy)
        generations.close()
        #expect(await generations.drain(timeout: .seconds(5)))
        #expect(ended.isSet)
        #expect(!generations.isBusy)
    }

    @Test func aGenerationStartedAfterClosingIsAlreadyCancelled() async {
        let generations = ServeGenerations()
        generations.close()
        let sawCancel = Flag()
        await generations.run { if Task.isCancelled { sawCancel.set() } }.value
        #expect(!generations.isBusy)
        #expect(sawCancel.isSet)
    }

    @Test func drainGivesUpOnAStepThatNeverEnds() async {
        let generations = ServeGenerations()
        generations.run { await Task.detached { try? await Task.sleep(for: .seconds(2)) }.value }
        generations.close()
        #expect(await generations.drain(timeout: .milliseconds(100)) == false)
    }

    @Test func aFinishedGenerationIsForgotten() async {
        let generations = ServeGenerations()
        await generations.run {}.value
        #expect(!generations.isBusy)
    }

    @Test func drainWaitsForAModelStillLoading() async throws {
        let generations = ServeGenerations()
        let started = Flag(), ended = Flag()
        let load = Task {
            try await generations.track {
                started.set()
                await Task.detached { try? await Task.sleep(for: .milliseconds(150)) }.value
                ended.set()
            }
        }
        while !started.isSet { try await Task.sleep(for: .milliseconds(2)) }
        generations.close()
        #expect(generations.isBusy)
        #expect(await generations.drain(timeout: .seconds(5)))
        #expect(ended.isSet)
        try await load.value
    }

    @Test func aLoadThatFailsIsForgotten() async {
        struct Broken: Error {}
        let generations = ServeGenerations()
        await #expect(throws: Broken.self) { try await generations.track { throw Broken() } }
        #expect(!generations.isBusy)
    }

    @Test func noLoadStartsAfterClosing() async {
        let generations = ServeGenerations()
        generations.close()
        let ran = Flag()
        await #expect(throws: CancellationError.self) { try await generations.track { ran.set() } }
        #expect(!ran.isSet)
        #expect(!generations.isBusy)
    }
}
